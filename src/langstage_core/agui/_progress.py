"""Progress updates an agent sends about its own work (gh #282).

LangGraph gives a tool or node two ways to say what it is doing while it runs:
``get_stream_writer()`` and ``(a)dispatch_custom_event(name, data)``. The adapter turns
the second into a ``CustomEvent``; it never asks LangGraph for the first. This module
asks for it, hands it to the adapter as the same kind of event, and maps both to one
``progress`` frame.
"""

from __future__ import annotations

import json
from typing import Any

# The name a ``get_stream_writer()`` update carries (LangGraph's name for its stream
# mode): the writer has no name of its own.
WRITER_NAME = "custom"

# Dict keys tried, in order, for the line a surface shows.
_TEXT_KEYS = ("progress", "text", "message", "status")
_MAX_TEXT = 200

# ``CustomEvent`` names that are not the agent reporting progress: the pause itself, and
# the ones ag-ui-langgraph acts on (it turns them into messages, tool calls and state).
_NOT_PROGRESS = frozenset({
    "on_interrupt",
    "PredictState",
    "exit",
    "manually_emit_message",
    "manually_emit_tool_call",
    "manually_emit_state",
})


def json_safe(data: Any) -> Any:
    """``data`` ready for JSON; what JSON can't hold becomes its ``str()``."""
    try:
        return json.loads(json.dumps(data, default=str))
    except (TypeError, ValueError, RecursionError):
        return str(data)


def progress_text(data: Any) -> str:
    """One short line for ``data``: the string itself, or a dict's ``progress`` /
    ``text`` / ``message`` / ``status`` string, else compact JSON.

    Control and other non-printing characters become spaces, so a surface can write the
    line to a terminal as it is.
    """
    text = data if isinstance(data, str) else None
    if isinstance(data, dict):
        text = next((data[k] for k in _TEXT_KEYS
                     if isinstance(data.get(k), str) and data[k].strip()), None)
    if text is None:
        text = json.dumps(data, ensure_ascii=False, default=str)
    # Only the start can be shown; don't walk a payload of megabytes for it.
    text = text[: _MAX_TEXT * 10]
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text if len(text) <= _MAX_TEXT else text[: _MAX_TEXT - 1].rstrip() + "…"


def progress_fields(ev: Any, current_node: str) -> dict | None:
    """The ``name`` / ``data`` / ``text`` / ``node`` of a progress ``CustomEvent``, or None
    when ``ev`` is one of the adapter's own."""
    name = getattr(ev, "name", None)
    if not isinstance(name, str) or name in _NOT_PROGRESS:
        return None
    raw = getattr(ev, "raw_event", None)
    meta = raw.get("metadata") if isinstance(raw, dict) else None
    node = meta.get("langgraph_node") if isinstance(meta, dict) else None
    data = json_safe(getattr(ev, "value", None))
    return {"name": name, "data": data, "text": progress_text(data),
            "node": node or current_node}


def add_custom_mode(kwargs: dict, graph: Any) -> bool:
    """Ask ``astream_events`` for the ``custom`` stream mode too, in place.

    True when that changes the shape of the graph's own chunks, which :func:`unwrap`
    then restores. A graph that isn't a LangGraph ``Pregel`` is left alone.
    """
    mode = kwargs.get("stream_mode") or getattr(graph, "stream_mode", None)
    if not isinstance(mode, str) or mode == "custom":
        return False  # several modes already (or unknown): keep what the graph asked for
    kwargs["stream_mode"] = [mode, "custom"]
    return True


async def unwrap(stream: Any):
    """Undo :func:`add_custom_mode` for whoever reads the events.

    With two stream modes every chunk of the graph's own ``on_chain_stream`` gains the
    mode's name. Strip it, so readers see the chunk they always have, and turn a
    ``custom`` chunk into the ``on_custom_event`` a dispatched update already is.
    """
    root = None
    try:
        async for event in stream:
            if root is None and isinstance(event, dict):
                root = event.get("run_id")
            if (
                isinstance(event, dict)
                and event.get("event") == "on_chain_stream"
                and event.get("run_id") == root
            ):
                data = event.get("data") or {}
                chunk = data.get("chunk")
                if isinstance(chunk, tuple) and len(chunk) in (2, 3):
                    *namespace, mode, payload = chunk
                    if mode == "custom":
                        event = {**event, "event": "on_custom_event", "name": WRITER_NAME,
                                 "data": json_safe(payload)}
                    else:
                        event = {**event, "data": {
                            **data, "chunk": (namespace[0], payload) if namespace else payload}}
            yield event
    finally:
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()
