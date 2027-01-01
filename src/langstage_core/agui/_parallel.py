"""Model calls that stream at the same time (gh #295).

Two branches of a graph, or two subagents called in one step, stream their tokens
interleaved. ``ag-ui-langgraph`` keeps one message in progress per run, so both wrote into
the same message: the text came out scrambled word by word, and so did tool arguments.

- :class:`ModelCallState` gives each model call its own message in progress, so every
  message keeps its own id, text and tool arguments on every wire.
- :func:`one_message_at_a_time` puts overlapping messages one after the other for the
  in-process wires, whose consumers print text in the order it arrives.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

_MISSING: Any = object()

# What the adapter remembers about the message, or reasoning, it is streaming right now.
# ``reasoning_process`` is the older spelling (ag-ui-langgraph 0.0.41).
_PER_CALL_KEYS = (
    "reasoning_process",
    "reasoning_processes",
    "pending_reasoning_ids",
    "current_text_message_ids",
    "current_text_message_nodes",
)
_MODEL_EVENTS = ("on_chat_model_stream", "on_chat_model_end")
_CALLS = "_langstage_model_calls"


def _node_scope(event: dict) -> Any:
    """The running node an event belongs to: its checkpoint namespace, unique per task."""
    return (event.get("metadata") or {}).get("langgraph_checkpoint_ns")


def is_node_end(event: dict) -> bool:
    """Whether ``event`` is a graph node finishing, not a chain inside it."""
    node = (event.get("metadata") or {}).get("langgraph_node")
    return event.get("event") == "on_chain_end" and bool(node) and event.get("name") == node


class ModelCallState:
    """Swaps one model call's streaming state into the adapter while it handles one of
    that call's events. Used as a context manager around the adapter's own handler."""

    def __init__(self, agent: Any, event: dict) -> None:
        self._agent = agent
        self._run = getattr(agent, "active_run", None)
        self._event = event
        self._call_id = event.get("run_id")
        self._active = (
            event.get("event") in _MODEL_EVENTS
            and self._call_id is not None
            and isinstance(self._run, dict)
        )

    def __enter__(self) -> ModelCallState:
        if self._active:
            calls = self._run.setdefault(_CALLS, {})
            self._call = calls.setdefault(
                self._call_id, {"slot": None, "state": {}, "scope": _node_scope(self._event)}
            )
            self._slot_key = self._run.get("id")
            self._agent.messages_in_process.pop(self._slot_key, None)
            if self._call["slot"]:
                self._agent.messages_in_process[self._slot_key] = self._call["slot"]
            self._outer = {k: self._run.pop(k, _MISSING) for k in _PER_CALL_KEYS}
            self._run.update(self._call["state"])
            for key in _PER_CALL_KEYS:
                # Keys the adapter sets up once per run and then indexes directly.
                if self._outer[key] is not _MISSING and key not in self._run:
                    self._run[key] = {} if isinstance(self._outer[key], dict) and key != (
                        "reasoning_process") else None
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if not self._active:
            return
        self._call["slot"] = self._agent.messages_in_process.get(self._slot_key)
        self._call["state"] = {k: self._run.pop(k) for k in _PER_CALL_KEYS if k in self._run}
        self._run.update({k: v for k, v in self._outer.items() if v is not _MISSING})
        if self._event.get("event") == "on_chat_model_end":
            self._run[_CALLS].pop(self._call_id, None)
        _show_open_messages(self._agent, self._run, self._slot_key)


def _open_entry(slot: Any) -> dict | None:
    """The open message in a slot: the slot itself, or one lane of it (newer adapters)."""
    if not slot:
        return None
    if "id" in slot or "tool_call_id" in slot:
        return slot
    return next((v for v in slot.values() if v), None)


def _show_open_messages(agent: Any, run: dict, slot_key: Any) -> None:
    """Between model events, let the adapter see that messages are still open: it holds
    back state snapshots until none is."""
    found = {k: _open_entry(c["slot"]) for k, c in run.get(_CALLS, {}).items()}
    found = {k: v for k, v in found.items() if v}
    if hasattr(agent, "_current_lane"):
        agent.messages_in_process[slot_key] = {f"model:{k}": v for k, v in found.items()}
    else:
        agent.messages_in_process[slot_key] = next(iter(found.values()), None)


def close_unfinished(agent: Any, event: dict) -> list:
    """End events for messages a finished node left open.

    A model call that fails partway and is retried, or replaced by a fallback, never
    reports its end. Without this its message would stay open for the rest of the run.
    """
    run = getattr(agent, "active_run", None)
    calls = run.get(_CALLS) if isinstance(run, dict) else None
    scope = _node_scope(event)
    if not calls or scope is None:
        return []
    from ag_ui.core import EventType, TextMessageEndEvent, ToolCallEndEvent

    out: list = []
    for call_id in [k for k, c in calls.items() if c["scope"] == scope]:
        entry = _open_entry(calls.pop(call_id)["slot"])
        if not entry:
            continue
        if entry.get("tool_call_id"):
            out.append(ToolCallEndEvent(
                type=EventType.TOOL_CALL_END, tool_call_id=entry["tool_call_id"]))
        elif entry.get("id"):
            out.append(TextMessageEndEvent(
                type=EventType.TEXT_MESSAGE_END, message_id=entry["id"]))
    _show_open_messages(agent, run, run.get("id"))
    return out


class _Message:
    """One text or reasoning message on its way out."""

    def __init__(self, call_id: Any, scope: Any) -> None:
        self.call_id = call_id
        self.scope = scope
        self.held: list = []
        self.ended = False


_STARTS = ("TextMessageStartEvent", "ReasoningMessageStartEvent")
_DELTAS = ("TextMessageContentEvent", "ReasoningMessageContentEvent")
_ENDS = ("TextMessageEndEvent", "ReasoningMessageEndEvent")
_FLUSH_FIRST = ("RunErrorEvent", "RunFinishedEvent")


async def one_message_at_a_time(
    events: AsyncIterator[Any],
    ids_of: Any = lambda mid: (mid,),
    running: Any = lambda: False,
) -> AsyncIterator[Any]:
    """Send overlapping messages one after the other, in the order they started.

    The first message streams live. One that starts before it ends waits, then goes out,
    and streams live from there if it is still running. Nothing else waits: tool calls,
    results and progress pass straight through, except that a message goes out before
    its own tool call, and everything goes out before an approval or the end of the turn.

    ``ids_of`` maps a message id to every id its model call used. ``running`` says whether
    the graph is still going: a messages snapshot ends the turn only when it isn't (one is
    also sent each time a different subgraph starts to stream, gh #299).
    """
    open_: dict[Any, _Message] = {}  # by (kind, id), in the order they started
    call_id: Any = None
    scope: Any = None

    def ready(everything: bool = False) -> list:
        out: list = []
        for key in list(open_):
            msg = open_[key]
            out += msg.held
            msg.held = []
            if msg.ended or everything:
                del open_[key]
            else:
                break
        return out

    try:
        async for ev in events:
            t = type(ev).__name__
            if t in _STARTS or t in _DELTAS or t in _ENDS:
                key = (t[0], getattr(ev, "message_id", None))
                msg = open_.get(key)
                if msg is None:
                    if t not in _STARTS:
                        yield ev
                        continue
                    msg = open_[key] = _Message(call_id, scope)
                msg.held.append(ev)
                msg.ended = msg.ended or t in _ENDS
                if next(iter(open_)) == key:
                    for out in ready():
                        yield out
                continue
            if t == "RawEvent":
                raw = getattr(ev, "event", None)
                raw = raw if isinstance(raw, dict) else {}
                kind = raw.get("event")
                if kind == "on_chat_model_stream":
                    call_id, scope = raw.get("run_id"), _node_scope(raw)
                elif kind == "on_chat_model_end" or is_node_end(raw):
                    # Not every message gets an end event; its model call, or its node,
                    # finishing is one.
                    for msg in open_.values():
                        if msg.call_id is not None and (
                            msg.call_id == raw.get("run_id")
                            or (kind == "on_chain_end" and msg.scope == _node_scope(raw))
                        ):
                            msg.ended = True
                    yield ev
                    for out in ready():
                        yield out
                    continue
            elif t == "ToolCallStartEvent" and len(open_) > 1:
                parent = getattr(ev, "parent_message_id", None)
                own = set(ids_of(parent) or ()) | {parent}
                for (_, mid), msg in open_.items():
                    if msg.held and mid in own:
                        for out in msg.held:
                            yield out
                        msg.held = []
            elif t in _FLUSH_FIRST or (t == "MessagesSnapshotEvent" and not running()) or (
                t == "CustomEvent" and getattr(ev, "name", None) == "on_interrupt"
            ):
                for out in ready(everything=True):
                    yield out
            yield ev
    except Exception:
        # A node raised: what the branches had said comes before the error.
        for out in ready(everything=True):
            yield out
        raise
    for out in ready(everything=True):
        yield out
