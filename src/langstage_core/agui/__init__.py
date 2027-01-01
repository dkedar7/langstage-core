"""Serve any LangGraph agent over the **AG-UI** protocol.

AG-UI (Agent-User Interaction Protocol) is the event-based wire format for
streaming rich agent interactions — text, tool calls, reasoning, state, and
human-in-the-loop interrupts — to frontends. This module is the LangStage
family's blessed bridge to it: the host layer (``load_agent_spec`` +
``HostConfig``) resolves *which* agent to run, and the official, MIT-licensed
``ag-ui-langgraph`` adapter owns the wire. The result is that every surface's
agent is reachable from any AG-UI client without each surface reimplementing a
protocol.

See ``docs/adr/0001-adopt-ag-ui-for-the-wire.md`` for the rationale.

Requires the ``agui`` extra::

    pip install "langstage-core[agui]"

Quick start::

    # Serve any agent spec over AG-UI:
    langstage-agui --agent my_agent.py:graph

    # Or in code:
    from langstage_core.agui import build_app
    app = build_app(my_compiled_graph)   # an ASGI app; run with uvicorn
"""
# NB: intentionally NOT `from __future__ import annotations`. The resilient
# endpoint below needs real (non-string) annotations so FastAPI can resolve
# RunAgentInput as the request body; PEP 604 unions work natively on >=3.11.
import logging
import sys
from typing import Any

__all__ = [
    "build_agent",
    "add_agui_endpoint",
    "build_app",
    "serve",
    "ensure_available",
    "iter_event_frames",
    "iter_chunk_frames",
    "collect_event_frames",
    "collect_chunk_frames",
    "run_turn",
    "TurnResult",
    "verify",
    "averify",
    "VerifyResult",
    "DEFAULT_AGENT_NAME",
]

from ..keyhint import describe_error, with_key_hint  # noqa: E402
from ..resume import plain_answer_hint  # noqa: E402
from ._parallel import (  # noqa: E402
    ModelCallState,
    close_unfinished,
    is_node_end,
    one_message_at_a_time,
)
from ._progress import add_custom_mode, progress_fields, unwrap  # noqa: E402
from ._turns import TurnGate, one_turn  # noqa: E402


def _hinted(message):
    """A RUN_ERROR message with the missing-key hint appended (gh #253); non-strings pass through."""
    return with_key_hint(message) if isinstance(message, str) else message

DEFAULT_AGENT_NAME = "LangStage Agent"

_IMPORT_HINT = (
    "AG-UI support needs the 'agui' extra: "
    'pip install "langstage-core[agui]"'
)


def normalize_endpoint_path(path: str | None) -> str:
    """Return the endpoint path as a route Starlette can match.

    ``"agui"``, ``"/agui/"``, ``"//agui"`` and ``" /agui "`` all become ``"/agui"``;
    ``""`` and ``None`` become ``"/"``. A path that can't be a plain route (spaces,
    ``?``, ``#``, ``{param}``, ``.``/``..`` segments) raises ``ValueError``. A path
    without its leading slash used to register a route no request could reach,
    behind a success banner (gh #219).
    """
    raw = (path or "").strip()
    segments = [seg for seg in raw.split("/") if seg]
    for seg in segments:
        if seg in (".", "..") or any(ch.isspace() or ch in "?#{}" for ch in seg):
            raise ValueError(
                f"invalid endpoint path {path!r}: use a plain path like '/' or '/agui'"
            )
    return "/" + "/".join(segments)


def ensure_available() -> None:
    """Raise the agui-extra ``RuntimeError`` if the AG-UI server deps are missing.

    Lets a caller fail fast with the clean install hint *before* any user-facing
    output (e.g. a "Serving … at <url>" banner), instead of mid-serve.
    """
    try:
        import ag_ui_langgraph  # noqa: F401
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError as e:  # pragma: no cover - only without the [agui] extra
        raise RuntimeError(_IMPORT_HINT) from e


def _quiet_adapter_deprecations() -> None:
    """Keep deprecation warnings raised inside ``ag_ui_langgraph`` off the user's stderr.

    The adapter calls LangChain/LangGraph APIs that upstream has deprecated (langchain
    1.7's ``internal_call_metadata()``, langgraph's ``get_config_jsonschema``), so the
    first turn of every process printed a warning naming code the user never wrote
    (gh #270). Scoped to deprecations attributed to the adapter's own modules: a
    deprecation in the user's agent code still shows. Re-applied on each
    :func:`build_agent` so it stays ahead of LangChain's own "default" filter, which
    ``langchain_core`` installs at import.
    """
    import warnings

    warnings.filterwarnings(
        "ignore", category=DeprecationWarning, module=r"ag_ui_langgraph(\.|$)"
    )


def _is_langgraph_agent(obj: Any) -> bool:
    """True if obj is already an ``ag_ui_langgraph.LangGraphAgent`` (has the
    adapter contract), so callers may pass a prebuilt agent through."""
    return hasattr(obj, "clone") and hasattr(obj, "run") and hasattr(obj, "name")


def _schema_keys_without_pydantic(graph: Any, constant_keys: list) -> dict:
    """Schema keys read straight off the graph's state classes (their annotations),
    for when ag-ui's pydantic JSON-schema introspection can't build a schema.

    The case that motivates it (gh langstage#166): a state declared with the stdlib
    ``typing.TypedDict`` on Python < 3.12. LangGraph runs it fine, but
    ``graph.get_input_jsonschema()`` goes through ``pydantic.TypeAdapter``, which raises
    ``PydanticUserError`` ("use typing_extensions.TypedDict") — a ``RuntimeError``
    subclass that ag-ui-langgraph's ``get_schema_keys`` fallback doesn't catch, so
    EVERY turn errored before the graph ran. A TypedDict's keys are simply its
    annotations, so read them directly.
    """
    builder = getattr(graph, "builder", None)

    def keys(attr: str) -> list:
        schema = getattr(builder, attr, None) or getattr(builder, "state_schema", None)
        try:
            names = list(getattr(schema, "__annotations__", {}) or {})
        except Exception:  # pragma: no cover - defensive
            names = []
        return [*names, *[k for k in constant_keys if k not in names]]

    try:
        config_schema = graph.get_config_jsonschema()
        config_keys = list(config_schema.get("properties", {}))
    except Exception:  # noqa: BLE001 - the config schema is optional here
        config_keys = []
    return {
        "input": keys("input_schema"),
        "output": keys("output_schema"),
        "config": config_keys,
        "context": [],
    }


_AGENT_CLASSES: dict = {}

# LangGraph's own `configurable` keys. ag-ui-langgraph copies all of `configurable` into
# the run `context`; these belong to the checkpointer (they still reach it via `config`).
_CONFIGURABLE_INTERNAL = frozenset({"thread_id", "checkpoint_ns", "checkpoint_id", "checkpoint_map", "run_id"})


def _context_keys(schema: Any) -> set[str] | None:
    """The field names a ``context_schema`` declares, or None when they can't be read."""
    import dataclasses

    if dataclasses.is_dataclass(schema):
        return {f.name for f in dataclasses.fields(schema) if f.init}
    fields = getattr(schema, "model_fields", None)  # pydantic v2
    if isinstance(fields, dict):
        return set(fields)
    if hasattr(schema, "__required_keys__"):  # TypedDict
        return set(schema.__required_keys__) | set(schema.__optional_keys__)
    return None


def _run_context(graph: Any, context: Any) -> Any:
    """Narrow the context ag-ui-langgraph builds from ``configurable`` (gh #217).

    A graph with a ``context_schema`` gets only the keys it declares (a dataclass
    rejects any other keyword, and a TypedDict or pydantic schema would carry
    ``thread_id``). Otherwise the LangGraph-internal keys are dropped and the rest of
    ``[configurable]`` is kept, as before.
    """
    if not isinstance(context, dict):
        return context
    keys = _context_keys(getattr(graph, "context_schema", None))
    if keys is not None:
        return {k: v for k, v in context.items() if k in keys}
    return {k: v for k, v in context.items() if k not in _CONFIGURABLE_INTERNAL and not k.startswith("__")}


def _is_nostream(raw: dict) -> bool:
    """Whether a raw model event is from a call tagged ``nostream`` (LangGraph's opt-out)."""
    return "nostream" in (raw.get("tags") or ())


def _agent_class(base: Any) -> Any:
    """The ``LangGraphAgent`` subclass :func:`build_agent` instantiates (cached per base).

    Its first override degrades ag-ui's schema introspection instead of failing the turn
    when pydantic can't build a JSON schema for the graph's state (e.g. a stdlib
    ``typing.TypedDict`` on Python 3.11, gh langstage#166). ``clone()`` rebuilds via
    ``type(self)``, so every per-run clone keeps the override.
    """
    cls = _AGENT_CLASSES.get(base)
    if cls is None:

        class LangStageGraphAgent(base):  # type: ignore[misc, valid-type]
            def get_schema_keys(self, config):
                try:
                    return super().get_schema_keys(config)
                except Exception as exc:
                    try:
                        from pydantic.errors import PydanticErrorMixin
                    except ImportError:  # pragma: no cover - pydantic is always present
                        raise exc from None
                    if not isinstance(exc, PydanticErrorMixin):
                        raise
                    return _schema_keys_without_pydantic(
                        self.graph, list(getattr(self, "constant_schema_keys", ["messages", "tools"]))
                    )

            def get_stream_kwargs(self, *args, **kwargs):
                out = super().get_stream_kwargs(*args, **kwargs)
                if getattr(self, "_langstage_continue", False) and isinstance(
                    out.get("input"), dict
                ):
                    # Continue a run that stopped partway (TaskRunner.retry, gh #249):
                    # no new input, so LangGraph picks up at the checkpoint's ``next``
                    # node instead of starting over from START. Only the plain-state
                    # input is swapped; a resume ``Command`` is never touched.
                    out["input"] = None
                if "context" in out:
                    context = _run_context(self.graph, out["context"])
                    if context:
                        out["context"] = context
                    else:
                        del out["context"]
                # get_stream_writer() updates too, not only dispatched ones (gh #282).
                self._langstage_unwrap = add_custom_mode(out, self.graph)
                return out

            async def prepare_stream(self, *args, **kwargs):
                self._langstage_unwrap = False
                prepared = await super().prepare_stream(*args, **kwargs)
                if self._langstage_unwrap and prepared.get("stream") is not None:
                    prepared["stream"] = unwrap(prepared["stream"])
                return prepared

            async def _handle_single_event(self, event, state):
                # A model tagged ``nostream`` is a node's own call (a router, a
                # classifier): LangGraph leaves its tokens out of ``stream_mode=
                # "messages"``, but the adapter sent them as the reply (gh #292). If the
                # node returns the message, _TurnStream sends it whole. Usage is still
                # counted, from the call's end event.
                if event.get("event") == "on_chat_model_stream" and _is_nostream(event):
                    return
                if is_node_end(event):
                    for end in close_unfinished(self, event):
                        yield end
                # Each model call has its own message in progress, so calls that stream
                # at the same time don't write into one another's (gh #295).
                with ModelCallState(self, event):
                    async for out in super()._handle_single_event(event, state):
                        yield out

            def _build_command_from_agui_resume(self, entries, *, open_interrupts=None):
                # Several pending interrupts (parallel branches, gh #278): answer them
                # with LangGraph's own ``Command(resume={interrupt_id: payload})``. The
                # adapter's default multi-entry form is a sentinel map that a plain
                # ``interrupt()`` can't read, so LangGraph refused every answer.
                open_ids = {getattr(i, "id", None) for i in open_interrupts or ()} - {None}
                if (
                    entries
                    and (len(entries) > 1 or len(open_ids) > 1)
                    and all(
                        getattr(e, "status", None) == "resolved"
                        and getattr(e, "interrupt_id", None) in open_ids
                        for e in entries
                    )
                ):
                    from langgraph.types import Command

                    return Command(resume={e.interrupt_id: e.payload for e in entries})
                return super()._build_command_from_agui_resume(
                    entries, open_interrupts=open_interrupts
                )

            _langstage_resume_map = True

        LangStageGraphAgent.__qualname__ = LangStageGraphAgent.__name__
        cls = _AGENT_CLASSES[base] = LangStageGraphAgent
    return cls


def build_agent(
    graph: Any,
    *,
    name: str = DEFAULT_AGENT_NAME,
    description: str | None = None,
    config: Any = None,
) -> Any:
    """Wrap a compiled LangGraph graph in an ``ag-ui-langgraph`` ``LangGraphAgent``.

    Args:
        graph: A compiled LangGraph graph (``CompiledStateGraph``). Its state
            must include a ``messages`` key (the AG-UI adapter's only schema
            requirement) — true for ``MessagesState`` and deepagents graphs.
        name: Display name surfaced to AG-UI clients.
        description: Optional human description.
        config: Optional ``RunnableConfig`` / dict forwarded to the graph.

    Returns:
        A ``LangGraphAgent`` ready to attach to an ASGI app.

    Raises:
        RuntimeError: if the ``agui`` extra is not installed.
    """
    try:
        from ag_ui_langgraph import LangGraphAgent
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(_IMPORT_HINT) from e
    _quiet_adapter_deprecations()
    # Accept the library's headline input form — a `module:attr` / `path/to/file.py:attr`
    # spec string — not just a compiled graph, so the Python one-shot surface matches
    # the CLI (`langstage-agui --agent my_agent.py:graph`). Passing a spec used to fail
    # with a cryptic leaked-LangGraph `AttributeError: 'str' object has no attribute
    # 'nodes'`; now it resolves through the same load_agent_spec() the CLI uses. Because
    # run_turn / verify / collect_* all route a non-agent through build_agent, they
    # inherit spec support from this one point. (gh #112)
    if isinstance(graph, str):
        from ..host import load_agent_spec

        graph = load_agent_spec(graph)
    # Validate we actually hold a COMPILED LangGraph graph before handing it to the
    # adapter. A compiled graph exposes ``aget_state`` (the adapter calls it); an
    # uncompiled ``StateGraph``, a ``dict``, ``None``, or a bare function do not — and
    # passing one used to reach ``LangGraphAgent(...)`` / ``graph.run()`` and surface a
    # cryptic leaked-LangGraph ``AttributeError`` ('X' object has no attribute 'nodes'/
    # 'run'/'aget_state') to the user. Fail fast with an actionable message instead —
    # the same DX fix gh #112 (spec strings) and gh #100 made elsewhere, here for the
    # wrong-type / forgot-to-``.compile()`` cases (gh langstage-jupyter #92).
    if not hasattr(graph, "aget_state"):
        if hasattr(graph, "compile") and hasattr(graph, "add_node"):
            raise TypeError(
                "build_agent expected a compiled LangGraph graph, but got an "
                "uncompiled StateGraph; call .compile() on it first."
            )
        raise TypeError(
            "build_agent expected a compiled LangGraph graph (CompiledStateGraph) "
            f"or an agent spec string, but got {type(graph).__name__}."
        )
    # AG-UI requires threaded state — the adapter calls graph.aget_state() and
    # supports interrupts/resume, both of which need a checkpointer. Many user
    # graphs are compiled without one (and would otherwise hard-crash with
    # "No checkpointer set"), so attach an in-memory default when absent.
    #
    # The saver goes on a COPY of the graph, never on the caller's object: assigning
    # ``graph.checkpointer`` in place meant the next ``run_turn(graph, ...)`` /
    # ``collect_*(graph, ...)`` found a checkpointer already attached and silently
    # resumed the previous call's thread, so "one-shot" calls accumulated state
    # (gh #163). Each build_agent(graph) now owns a fresh in-memory saver — build the
    # agent once and reuse it (the documented pattern) to keep state across turns. A
    # graph compiled WITH a checkpointer is used as-is (its state stays shared).
    if getattr(graph, "checkpointer", None) is None:
        try:
            from langgraph.checkpoint.memory import InMemorySaver

            saver = InMemorySaver()
            try:
                graph = graph.copy(update={"checkpointer": saver})
            except Exception:  # pragma: no cover - a graph-like without Pregel.copy()
                graph.checkpointer = saver
        except Exception:  # pragma: no cover - best-effort; LangGraphAgent will surface real issues
            pass
    # The adapter builds each run's config with ensure_config(), which stamps LangGraph's
    # default recursion_limit=25, and a passed config overrides the graph's own default.
    # So a limit set with graph.with_config(recursion_limit=...) was ignored, and so was
    # deepagents' built-in 1000: every agent stopped after 25 steps. Carry the graph's
    # limit into the adapter's config unless the caller set one.
    graph_limit = (getattr(graph, "config", None) or {}).get("recursion_limit")
    if graph_limit is not None and "recursion_limit" not in (config or {}):
        config = {**(config or {}), "recursion_limit": graph_limit}
    return _agent_class(LangGraphAgent)(
        name=name, graph=graph, description=description, config=config
    )


def add_agui_endpoint(
    app: Any,
    graph: Any,
    *,
    path: str = "/",
    name: str = DEFAULT_AGENT_NAME,
    description: str | None = None,
    config: Any = None,
) -> Any:
    """Attach an AG-UI endpoint for ``graph`` to an existing FastAPI ``app``.

    ``graph`` may be a compiled graph or an already-built ``LangGraphAgent``.
    Returns the same ``app`` for chaining.

    The endpoint is *resilient*: if the agent raises mid-run, a terminal
    ``RUN_ERROR`` event is emitted and the stream closes cleanly, rather than
    crashing the connection with an unhandled 500 (the bare upstream adapter
    lets node exceptions propagate). Each request runs on its own cloned agent.
    """
    try:
        from ag_ui.core import EventType, RunAgentInput, RunErrorEvent
        from ag_ui.encoder import EventEncoder
        from fastapi import Request
        from fastapi.responses import StreamingResponse
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(_IMPORT_HINT) from e

    path = normalize_endpoint_path(path)
    agent = graph if _is_langgraph_agent(graph) else build_agent(
        graph, name=name, description=description, config=config
    )

    @app.post(path)
    async def _run(input_data: RunAgentInput, request: Request):
        accept = request.headers.get("accept")
        try:
            encoder = EventEncoder(accept=accept)
        except TypeError:  # pragma: no cover - older SDKs without the accept kwarg
            encoder = EventEncoder()
        media_type = getattr(encoder, "get_content_type", lambda: "text/event-stream")()
        run_agent = agent.clone()

        async def gen():
            gate = TurnGate()
            try:
                # Refuse a decision the pending approval would reject, before the
                # graph sees it, and unstick a thread an earlier one left (gh #227).
                has_resume, payload, single = _served_resume(input_data)
                # One turn at a time per thread; an answer to an approval that is
                # already being carried out is refused (gh #281).
                await gate.enter(run_agent, input_data.thread_id, resuming=has_resume)
                if has_resume:
                    await _check_resume(
                        run_agent, input_data.thread_id, payload, validate=single
                    )
                # _TurnStream: a node that returns a finished (non-token-streamed)
                # AIMessage used to reach a served client ONLY inside the closing
                # MESSAGES_SNAPSHOT (zero TEXT_MESSAGE_* events), while the in-process
                # iter_* wires streamed it as content. The same step-level
                # reconstruction now feeds both, so served and in-process agree (gh #140).
                async for ev in _TurnStream(run_agent, input_data).events():
                    if getattr(ev, "name", None) == "on_interrupt" or (
                        type(ev).__name__ in ("RunFinishedEvent", "RunErrorEvent")
                    ):
                        gate.release()  # paused or over: the client may answer now
                    # run() yields SSE-encoded strings; encode objects defensively.
                    yield ev if isinstance(ev, (str, bytes)) else encoder.encode(ev)
            except Exception as exc:  # noqa: BLE001 - surfaced to the client as RUN_ERROR
                gate.release()
                yield encoder.encode(
                    RunErrorEvent(
                        type=EventType.RUN_ERROR,
                        message=describe_error(exc),
                    )
                )
            finally:
                gate.release(abandoned=True)

        return StreamingResponse(gen(), media_type=media_type)

    @app.get(path)
    async def _health():
        return {"status": "ok", "agent": {"name": getattr(agent, "name", name)}}

    return app


#: ``cors_origins="loopback"``: any http(s) origin on this machine, any port.
LOOPBACK_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"


def _cors_kwargs(cors_origins: Any) -> dict | None:
    """``CORSMiddleware`` kwargs for ``cors_origins``, or ``None`` for no CORS (gh #162).

    ``None`` / ``False`` / empty: no CORS headers at all (same-origin only, the
    default). ``"loopback"`` / ``True``: any ``localhost`` / ``127.0.0.1`` / ``[::1]``
    origin on any port (a local dev frontend such as ``http://localhost:5173``).
    Otherwise an explicit allowlist: a list of origins, or one comma-separated string.
    ``"*"`` is honored only when passed explicitly; it is never a default.
    """
    if cors_origins is None or cors_origins is False:
        return None
    if cors_origins is True:
        cors_origins = "loopback"
    if isinstance(cors_origins, str):
        cors_origins = [o for o in (x.strip() for x in cors_origins.split(",")) if o]
    origins = [str(o).strip().rstrip("/") for o in cors_origins if str(o).strip()]
    if not origins:
        return None
    base = {"allow_methods": ["GET", "POST", "OPTIONS"], "allow_headers": ["*"],
            "allow_credentials": False}
    regex = None
    if "loopback" in origins:
        origins = [o for o in origins if o != "loopback"]
        regex = LOOPBACK_ORIGIN_REGEX
    return {**base, "allow_origins": origins, "allow_origin_regex": regex}


def build_app(
    graph: Any,
    *,
    path: str = "/",
    name: str = DEFAULT_AGENT_NAME,
    description: str | None = None,
    config: Any = None,
    title: str | None = None,
    cors_origins: Any = None,
) -> Any:
    """Build a standalone FastAPI ASGI app exposing ``graph`` over AG-UI.

    Run it with any ASGI server, e.g. ``uvicorn.run(app, ...)`` — or just use
    :func:`serve`.

    ``cors_origins`` opts in to CORS for a browser frontend on another origin
    (gh #162). Off by default. ``"loopback"`` allows any localhost origin, a list (or a
    comma-separated string) allows exactly those origins, and ``"*"`` is honored only
    when passed explicitly.
    """
    try:
        from fastapi import FastAPI
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(_IMPORT_HINT) from e
    app = FastAPI(title=title or name)
    cors = _cors_kwargs(cors_origins)
    if cors is not None:
        from starlette.middleware.cors import CORSMiddleware

        app.add_middleware(CORSMiddleware, **cors)
    add_agui_endpoint(app, graph, path=path, name=name, description=description, config=config)
    return app


def _bind_socket(host: str, port: int) -> Any:
    """Bind a TCP listening socket on ``(host, port)``, raising ``OSError`` on failure.

    Mirrors uvicorn's own ``Config.bind_socket`` (IPv6 when the host contains ``:``),
    except that a bind failure RAISES instead of uvicorn's log-and-``sys.exit`` — so a
    caller can bind first, and only announce "Serving … at <url>" once the port is
    actually held (gh #143). ``SO_REUSEADDR`` is set off Windows only: there it would
    let a second server silently share an in-use port instead of failing.
    """
    import socket
    import sys

    family = socket.AF_INET6 if host and ":" in host else socket.AF_INET
    sock = socket.socket(family=family)
    try:
        if sys.platform != "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError:
        sock.close()
        raise
    sock.set_inheritable(True)
    return sock


def serve(
    spec_or_graph: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    path: str = "/",
    name: str = DEFAULT_AGENT_NAME,
    description: str | None = None,
    config: Any = None,
    sock: Any = None,
    cors_origins: Any = None,
) -> None:
    """Load an agent (if given a spec string) and serve it over AG-UI.

    ``spec_or_graph`` is either an agent spec string (``module:attr`` or
    ``path/to/file.py:attr`` — resolved via the host layer's
    :func:`~langstage_core.host.load_agent_spec`), an already
    compiled graph, or an agent :func:`build_agent` already built (served as-is; the
    CLI builds it first so a non-runnable object is reported before its banner,
    gh #247). Blocks running a uvicorn server.

    ``config`` is forwarded to :func:`build_agent` (e.g. ``{"configurable": {...}}``);
    ``langstage-agui`` passes the ``langstage.toml`` ``[configurable]`` table here
    (gh #170).

    The port is bound BEFORE uvicorn starts, so a port already in use raises a clean
    ``OSError`` here rather than uvicorn logging the bind error and exiting the
    process with code 3 (gh #143). Pass ``sock`` — an already-bound socket — to serve
    on it instead (the CLI binds first so its "Serving …" banner is never a false
    success); ``host`` / ``port`` are then only used for uvicorn's log line.

    ``cors_origins`` is forwarded to :func:`build_app` (opt-in CORS, gh #162).
    """
    if isinstance(spec_or_graph, str):
        from ..host import load_agent_spec  # the host layer feeds AG-UI

        graph = load_agent_spec(spec_or_graph)
    else:
        graph = spec_or_graph
    app = build_app(graph, path=path, name=name, description=description, config=config,
                    cors_origins=cors_origins)
    try:
        import uvicorn
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(_IMPORT_HINT) from e
    own_sock = sock is None
    if own_sock:
        sock = _bind_socket(host, port)
    try:
        uvicorn.Server(uvicorn.Config(app, host=host, port=port)).run(sockets=[sock])
    finally:
        if own_sock:
            sock.close()


_DEFAULT_DECISIONS = ["reject", "edit", "respond", "approve"]

# HumanInterrupt.config key -> the decision it permits (the deepagents / langchain
# HITL convention). Used to derive allowed_decisions from a HumanInterrupt list.
_CONFIG_DECISION = {
    "allow_accept": "approve",
    "allow_edit": "edit",
    "allow_respond": "respond",
    "allow_ignore": "reject",
}


def _normalize_interrupt(payload, default_decisions=_DEFAULT_DECISIONS):
    """Normalize a langgraph interrupt value to ``(action_requests, review_configs,
    allowed_decisions)``, tolerating the shapes real agents actually produce.

    The on_interrupt handler used to assume the value was a dict keyed
    ``action_requests``/``allowed_decisions`` and did ``payload.get(...)`` — which
    crashed on the **standard HumanInterrupt list** that deepagents / langchain HITL
    emit (``'list' object has no attribute 'get'``) and returned an empty
    ``action_requests`` for any other dict (gh langstage-vscode #40). Handled shapes:

    - a **list of HumanInterrupt dicts** —
      ``[{"action_request": {...}, "config": {...}, "description": ...}, ...]`` — the
      deepagents / langchain convention: each ``action_request`` becomes an action
      request, and ``config``'s ``allow_*`` flags derive the allowed decisions;
    - a dict **already keyed** ``action_requests`` (our own shape) — used as-is;
    - any other **plain dict** — treated as a single action request (so a
      ``interrupt({...})`` value surfaces instead of vanishing to ``[]``).
    """
    if isinstance(payload, list):
        action_requests = []
        allowed: set = set()
        for item in payload:
            if isinstance(item, dict):
                action_requests.append(item.get("action_request", item))
                cfg = item.get("config")
                if isinstance(cfg, dict):
                    allowed.update(
                        dec for key, dec in _CONFIG_DECISION.items() if cfg.get(key)
                    )
            else:
                action_requests.append(item)
        decisions = [d for d in default_decisions if d in allowed] or list(default_decisions)
        return action_requests, [], decisions
    if isinstance(payload, dict):
        if "action_requests" in payload:
            review_configs = payload.get("review_configs", []) or []
            decisions = payload.get("allowed_decisions")
            if decisions is None:
                # LangChain's HumanInTheLoopMiddleware (and deepagents on it) puts the
                # permitted verbs on each review_config, not at the top level — derive
                # the union from there instead of advertising all four (vscode #114).
                derived: list = []
                for rc in review_configs:
                    for d in (rc.get("allowed_decisions") if isinstance(rc, dict) else None) or []:
                        if d not in derived:
                            derived.append(d)
                decisions = (
                    [d for d in default_decisions if d in derived]
                    + [d for d in derived if d not in default_decisions]
                ) or list(default_decisions)
            return payload.get("action_requests", []), review_configs, decisions
        if payload:  # a plain dict interrupt value -> a single action request
            return [payload], [], list(default_decisions)
        return [], [], list(default_decisions)
    # A bare string / scalar — the canonical `interrupt("Approve deleting X?")` HITL
    # form — must surface as a single action request, not vanish to an empty list
    # that renders "(no action details provided)" and asks the human to approve
    # blind (gh langstage-cli #95). Renderers already handle a scalar request
    # (cli's format_interrupt_request returns str(action)); the bug was that this
    # normalizer dropped it before any renderer saw it.
    if payload is not None and payload != "":
        return [payload], [], list(default_decisions)
    return [], [], list(default_decisions)


def _truncate_result(result, max_result_len):
    """Cap a tool result at ``max_result_len``, appending the ``…(truncated)`` marker.

    The single implementation both ``iter_*`` mappings call, so the two counterparts
    can't drift on truncation the way they did before gh #102 (``iter_event_frames``
    capped; ``iter_chunk_frames`` — the CLI/Jupyter wire, where an unbounded blob is
    arguably *more* harmful — emitted the full result with no knob at all).

    Boundary: a result of exactly ``max_result_len`` or shorter is returned unchanged
    and unmarked; a longer one is sliced to ``max_result_len`` *and then* marked, so
    the yielded string is ``max_result_len`` + 12 characters.

    A non-``str`` result is passed through untouched rather than sliced. AG-UI types
    ``ToolCallResultEvent.content`` as ``str``, so this is defensive — but the chunk
    wire yields ``content`` as-is (only the event wire coerces with ``str()``), and
    slicing e.g. a dict a fake or future adapter produced would raise ``TypeError``.
    """
    if isinstance(result, str) and len(result) > max_result_len:
        return result[:max_result_len] + "…(truncated)"
    return result


async def _full_text_by_id(agent, thread_id):
    """Map ``message id -> full text`` (ALL text blocks joined) from the graph checkpoint.

    ag-ui's ``resolve_message_content`` flattens a multi-text-block ``AIMessage`` to
    only its FIRST text block (``ag_ui_langgraph/utils.py``), so the final
    ``MessagesSnapshotEvent`` that a non-streamed turn relies on carries a truncated
    assistant ``content`` — later text blocks vanish with no error, and the client shows
    a plausible-but-partial reply (gh langstage-vscode #75). We re-read the ORIGINAL
    LangChain messages from the graph's checkpoint and use ``message.text`` (which joins
    all ``text`` blocks like ``AIMessage.text``, and ignores reasoning/thinking blocks —
    those surface as separate ``reasoning`` frames, see :func:`_message_reasoning`).
    Best-effort: any failure
    (no ``.graph``, no checkpointer, an odd state schema) returns ``{}`` and the snapshot
    walk falls back to ag-ui's (possibly truncated) content — never fatal.
    """
    graph = getattr(agent, "graph", None)
    aget_state = getattr(graph, "aget_state", None)
    if aget_state is None:
        return {}
    try:
        state = await aget_state({"configurable": {"thread_id": thread_id}})
    except Exception:  # pragma: no cover - best-effort fidelity, never fatal
        return {}
    values = getattr(state, "values", None) or {}
    out: dict[str, str] = {}
    for m in values.get("messages", []) or []:
        mid = getattr(m, "id", None)
        if mid is None:
            continue
        text = getattr(m, "text", None)
        # langchain_core >=1.x exposes ``.text`` as a property returning a str (a
        # callable str subclass, for back-compat); older versions expose a ``.text()``
        # method. Read the property value; only CALL it when it isn't already a str (the
        # real-method case) — so we neither miss it nor trip the deprecation warning.
        if callable(text) and not isinstance(text, str):
            try:
                text = text()
            except Exception:  # pragma: no cover
                text = None
        if isinstance(text, str) and text:
            out[str(mid)] = str(text)
    return out


def _snapshot_items(messages, *, streamed_ids, tool_names, streamed_result_ids, step_nodes, current_node, full_text_by_id=None, reasoned_ids=None, sent_reasoning_ids=None):
    """Yield the not-yet-emitted items from a final ``MessagesSnapshotEvent``.

    Shared by both ``iter_*`` mappings so the two wires can't drift on snapshot
    handling. The snapshot branch used to yield **only** assistant text and drop
    every message with empty content, so a turn whose messages are produced
    *without token streaming* (a custom node calling ``model.invoke()``, a
    non-streaming provider, a rule-based node) surfaced no tool call and no tool
    result, and a tool-call-only ``AIMessage(content="", tool_calls=[...])``
    rendered as a completely empty turn while ``--verify`` reported success
    (gh #91). This walks assistant **and** tool messages and yields normalized
    items each wire renders in its own vocabulary:

      ``{"kind": "reasoning", "text", "node", "id", "message_id"}`` — a reasoning block not streamed
      ``{"kind": "content", "text", "node", "id"}``    — an assistant text message
      ``{"kind": "tool_call", "name", "args", "id", "message_id"}`` — a tool call not streamed
      ``{"kind": "tool_result", "name", "raw", "id", "message_id", "error"}`` — a result not streamed

    Within one assistant message its text is yielded BEFORE its tool calls, so a
    "narrate, then call a tool" message renders in causal order (gh langstage-cli #119).
    Its reasoning (``reasoning`` / ``thinking`` blocks) is yielded before both, the
    order a token-streamed model produces. A finished message used to lose its
    reasoning: only the streaming ``ReasoningMessageContentEvent`` ever became a
    ``reasoning`` frame (gh #245). The reasoning comes from the message's own
    ``reasoning`` attribute (a checkpoint message, see :func:`_as_snapshot_message`)
    or from the ag-ui ``role == "reasoning"`` messages that precede it in a
    ``MessagesSnapshotEvent``. It is yielded only when NO part of the message was
    streamed (its id, its tool calls) and its id is not in ``reasoned_ids``; a block
    whose own id is in ``sent_reasoning_ids`` (the ids of reasoning events already
    sent) is skipped too, which covers reasoning the adapter streamed for a subagent
    and then lists in the snapshot ahead of some other message.

    Dedup mirrors how a fully-streamed turn already emitted things during the run,
    so nothing double-renders: content by message id (``streamed_ids``), tool calls
    by ``tool_call_id`` (``tool_names`` is populated only on the streaming
    ``ToolCallStartEvent``), tool results by ``tool_call_id``
    (``streamed_result_ids``). A non-streaming turn streamed none of these, so the
    snapshot is the sole source and everything is emitted; a fully-streamed turn
    finds them all already emitted and yields nothing.
    """
    import json

    msgs = list(messages)
    last_user = max(
        (i for i, m in enumerate(msgs) if getattr(m, "role", None) in ("user", "human")),
        default=-1,
    )
    tail = msgs[last_user + 1:]
    # Node mapping aligns to assistant *content* messages only (gh #43), so keep the
    # index space the pre-#91 code used — interleaving tool messages must not shift it.
    content_msgs = [
        m for m in tail
        if getattr(m, "role", None) == "assistant" and getattr(m, "content", None)
    ]
    offset = max(0, len(content_msgs) - len(step_nodes))
    # Local name map so a tool result can still name its tool on a fully-snapshot turn,
    # where ToolCallStart never populated the shared tool_names.
    names = dict(tool_names)
    ci = 0
    held_reasoning: list = []
    for m in tail:
        role = getattr(m, "role", None)
        if role == "reasoning":
            # ag-ui puts a message's reasoning blocks in the snapshot as separate
            # messages, right before the assistant message that owns them.
            text = getattr(m, "content", None)
            if isinstance(text, str) and text:
                held_reasoning.append((getattr(m, "id", None), text))
            continue
        owned_reasoning, held_reasoning = held_reasoning, []
        if role == "assistant":
            mid = getattr(m, "id", None)
            reasoning = list(getattr(m, "reasoning", None) or ()) or owned_reasoning
            if sent_reasoning_ids:
                reasoning = [r for r in reasoning if r[0] not in sent_reasoning_ids]
            if (
                reasoning
                and mid not in streamed_ids
                and not (reasoned_ids and str(mid) in reasoned_ids)
                and not any(getattr(tc, "id", None) in tool_names
                            for tc in getattr(m, "tool_calls", None) or [])
            ):
                idx = ci - offset
                node = (step_nodes[idx]
                        if getattr(m, "content", None) and 0 <= idx < len(step_nodes)
                        else current_node)
                for rid, text in reasoning:
                    yield {"kind": "reasoning", "text": text, "node": node, "id": rid,
                           "message_id": mid}
            # In-message order: a message's own TEXT comes before its tool calls. The
            # #91 walk yielded the tool calls first, so a finished
            # ``AIMessage("Let me check the weather.", tool_calls=[...])`` rendered its
            # tool call BEFORE the narration that motivates it, and the tool result then
            # jammed onto the narration's line in the cli (gh langstage-cli #119).
            content = getattr(m, "content", None)
            if content:
                if mid not in streamed_ids:
                    idx = ci - offset
                    node = step_nodes[idx] if 0 <= idx < len(step_nodes) else current_node
                    # Prefer the ORIGINAL message's full text: ag-ui's
                    # resolve_message_content flattens a multi-text-block AIMessage to
                    # only its FIRST block, so the snapshot ``content`` silently drops
                    # later blocks (gh langstage-vscode #75). full_text_by_id carries the
                    # checkpoint message's joined ``.text`` keyed by id; fall back to
                    # ag-ui's content when absent (single-block, tool-only, or no state).
                    text = full_text_by_id.get(str(mid), content) if full_text_by_id else content
                    yield {"kind": "content", "text": text, "node": node, "id": mid}
                ci += 1
            for tc in getattr(m, "tool_calls", None) or []:
                tcid = getattr(tc, "id", None)
                fn = getattr(tc, "function", None)
                name = getattr(fn, "name", "tool") if fn is not None else "tool"
                if tcid is not None:
                    names.setdefault(tcid, name)
                if tcid in tool_names:
                    continue  # already emitted via streaming ToolCall events
                raw_args = (getattr(fn, "arguments", "") if fn is not None else "") or ""
                try:
                    args = json.loads(raw_args) if raw_args else {}
                except json.JSONDecodeError:
                    args = {"_raw": raw_args}
                yield {"kind": "tool_call", "name": name, "args": args, "id": tcid,
                       "message_id": mid}
        elif role == "tool":
            tcid = getattr(m, "tool_call_id", None)
            if tcid in streamed_result_ids:
                continue  # already emitted via the streaming ToolCallResultEvent
            yield {
                "kind": "tool_result",
                "name": names.get(tcid, "tool"),
                "raw": getattr(m, "content", "") or "",
                "id": tcid,
                "message_id": getattr(m, "id", None),
                "error": bool(getattr(m, "error", None)),
            }


def _message_text(m) -> str:
    """The joined text of a LangChain message (all ``text`` blocks, like ``AIMessage.text``).

    langchain_core >=1.x exposes ``.text`` as a property returning a str (a callable str
    subclass, for back-compat); older versions expose a ``.text()`` method. Read the
    property value; only CALL it when it isn't already a str. Falls back to a plain-str
    ``content``; returns ``""`` when there is no text.
    """
    text = getattr(m, "text", None)
    if callable(text) and not isinstance(text, str):
        try:
            text = text()
        except Exception:  # pragma: no cover
            text = None
    if isinstance(text, str):
        return str(text)
    content = getattr(m, "content", None)
    return content if isinstance(content, str) else ""


def _reasoning_block_text(block: dict) -> str:
    """The readable text of one reasoning content block, ``""`` when it has none.

    The shapes providers use: ``{"type": "thinking", "thinking": ...}`` (Anthropic),
    ``{"type": "reasoning", "reasoning": ...}`` (LangChain's standard block),
    ``{"type": "reasoning", "summary": [{"text": ...}]}`` (OpenAI Responses API) and
    ``{"type": "reasoning_content", "reasoning_content": {"text": ...}}`` (Bedrock
    Converse). A redacted or encrypted block has no text and is skipped.
    """
    kind = block.get("type")
    if kind == "thinking":
        val = block.get("thinking")
    elif kind == "reasoning":
        summary = block.get("summary")
        if isinstance(summary, list):
            parts = [part["text"] for part in summary
                     if isinstance(part, dict) and isinstance(part.get("text"), str)
                     and part["text"]]
            if parts:
                return "\n".join(parts)
        val = block.get("reasoning") or block.get("text")
    elif kind == "reasoning_content":
        inner = block.get("reasoning_content")
        val = inner.get("text") if isinstance(inner, dict) else inner
    else:
        return ""
    return val if isinstance(val, str) else ""


def _message_reasoning(m) -> list:
    """``[(reasoning id, text), ...]`` for a LangChain message's reasoning (gh #245).

    One entry per ``reasoning`` / ``thinking`` content block, else the
    ``additional_kwargs`` forms (``reasoning_content``: DeepSeek, Qwen, xAI and other
    OpenAI-compatible providers; ``reasoning``: the older OpenAI Responses shape).
    The id is the block's own, else ``<message id>-reasoning-<block index>``: the id
    ag-ui-langgraph gives the same block in its ``MessagesSnapshotEvent``, so an AG-UI
    client can match the two.
    """
    get = m.get if isinstance(m, dict) else (lambda key: getattr(m, key, None))
    mid = get("id")
    out: list = []
    content = get("content")
    if isinstance(content, list):
        for index, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            text = _reasoning_block_text(block)
            if text:
                out.append((str(block.get("id") or f"{mid}-reasoning-{index}"), text))
    if not out:
        extra = get("additional_kwargs")
        if isinstance(extra, dict):
            text = extra.get("reasoning_content")
            if not (isinstance(text, str) and text):
                legacy = extra.get("reasoning")
                text = (_reasoning_block_text({**legacy, "type": "reasoning"})
                        if isinstance(legacy, dict) else "")
            if text:
                out.append((f"{mid}-reasoning-0", text))
    return out


def _reasoning_events(reasoning_id: str, text: str) -> list:
    """The AG-UI events for one finished reasoning block, as a streamed one sends them."""
    try:
        from ag_ui.core import (
            EventType,
            ReasoningEndEvent,
            ReasoningMessageContentEvent,
            ReasoningMessageEndEvent,
            ReasoningMessageStartEvent,
            ReasoningStartEvent,
        )
    except ImportError:  # an ag-ui-protocol from before the Reasoning events
        try:
            from ag_ui.core import (
                EventType,
                ThinkingTextMessageContentEvent,
                ThinkingTextMessageEndEvent,
                ThinkingTextMessageStartEvent,
            )
        except ImportError:  # pragma: no cover
            return []
        return [
            ThinkingTextMessageStartEvent(type=EventType.THINKING_TEXT_MESSAGE_START),
            ThinkingTextMessageContentEvent(
                type=EventType.THINKING_TEXT_MESSAGE_CONTENT, delta=text),
            ThinkingTextMessageEndEvent(type=EventType.THINKING_TEXT_MESSAGE_END),
        ]
    return [
        ReasoningStartEvent(type=EventType.REASONING_START, message_id=reasoning_id),
        ReasoningMessageStartEvent(
            type=EventType.REASONING_MESSAGE_START, message_id=reasoning_id, role="reasoning"),
        ReasoningMessageContentEvent(
            type=EventType.REASONING_MESSAGE_CONTENT, message_id=reasoning_id, delta=text),
        ReasoningMessageEndEvent(
            type=EventType.REASONING_MESSAGE_END, message_id=reasoning_id),
        ReasoningEndEvent(type=EventType.REASONING_END, message_id=reasoning_id),
    ]


def _update_message(m):
    """A message from a step's ``updates`` payload as a LangChain message, or None.

    The adapter serializes them (``{"type": "ai", "id": ..., "tool_calls": ...}``).
    Only a message with an id is kept: the checkpoint stores it under that id, which
    is how _flush tells whether the checkpoint has caught up.
    """
    if isinstance(m, dict):
        if m.get("id") is None or m.get("type") not in ("ai", "tool", "human", "system"):
            return None
        try:
            from langchain_core.messages import messages_from_dict

            return messages_from_dict([{"type": m["type"], "data": m}])[0]
        except Exception:  # noqa: BLE001 - an odd payload; the checkpoint still has it
            return None
    if getattr(m, "id", None) is None or getattr(m, "type", None) not in ("ai", "tool", "human", "system"):
        return None
    return m


def _as_snapshot_message(m):
    """Adapt a checkpoint (LangChain) message to the attribute shape
    :func:`_snapshot_items` walks (the ag-ui ``MessagesSnapshotEvent`` message shape):
    ``role`` / ``id`` / ``content`` (+ ``tool_calls[*].id/.function.name/.arguments`` on
    an assistant message, ``tool_call_id`` / ``error`` on a tool message)."""
    import json
    from types import SimpleNamespace

    kind = getattr(m, "type", None)
    role = {"ai": "assistant", "AIMessageChunk": "assistant", "human": "user",
            "tool": "tool", "system": "system"}.get(kind, kind)
    mid = getattr(m, "id", None)
    out = SimpleNamespace(role=role, id=str(mid) if mid is not None else None,
                          content=_message_text(m))
    if role == "assistant":
        out.reasoning = _message_reasoning(m)
        calls = []
        for tc in getattr(m, "tool_calls", None) or []:
            tc = tc if isinstance(tc, dict) else {}
            try:
                arguments = json.dumps(tc.get("args") or {})
            except (TypeError, ValueError):
                arguments = json.dumps({"_raw": str(tc.get("args"))})
            calls.append(SimpleNamespace(
                id=tc.get("id"),
                function=SimpleNamespace(name=tc.get("name") or "tool", arguments=arguments),
            ))
        out.tool_calls = calls
    elif role == "tool":
        content = getattr(m, "content", "")
        out.content = content if isinstance(content, str) else (_message_text(m) or str(content))
        out.tool_call_id = getattr(m, "tool_call_id", None)
        out.error = getattr(m, "status", None) == "error"
    return out


# ag-ui-langgraph >= 0.0.46 catches an exception from the graph inside ``run()``, logs it
# with ``logger.exception("LangGraph run failed")`` and yields a RUN_ERROR that carries only
# ``str(exc)``. Before, the exception reached core, which reports it as the terminal
# ``error`` frame: ``Type: message``, plus the traceback under LANGSTAGE_DEBUG (gh #93,
# #132). So the frames lost the exception type and the debug traceback, and with no logging
# configured the log record printed a ~50-line traceback to stderr on every surface, debug
# or not (gh #195). For a run core is driving, this filter takes that record's exception for
# core to re-raise and drops the duplicate log. Records from any other run pass through.
#
# A run is matched by its ``RunAgentInput``, found in ``run()``'s frame on the stack, not by
# a context variable: consumers may resume the stream one step per task (the VS Code
# sidecar does, for cancellation), and a context variable set in one step isn't seen in the
# next.
_ACTIVE_RUNS: dict[int, list] = {}  # id(RunAgentInput) -> that run's captured exception
_RUN_FAILURE_LOGGER = "ag_ui_langgraph.agent"


class _CaptureRunFailure(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not _ACTIVE_RUNS or not record.exc_info or record.exc_info[1] is None:
            return True
        frame = sys._getframe(1)
        for _ in range(32):  # logging's own frames, then ag-ui-langgraph's run()
            if frame is None:
                break
            if frame.f_code.co_name == "run":
                slot = _ACTIVE_RUNS.get(id(frame.f_locals.get("input")))
                if slot is not None:
                    slot.append(record.exc_info[1])
                    return False
            frame = frame.f_back
        return True


def _install_run_failure_capture() -> None:
    logger = logging.getLogger(_RUN_FAILURE_LOGGER)
    if not any(isinstance(f, _CaptureRunFailure) for f in logger.filters):
        logger.addFilter(_CaptureRunFailure())


CANCELLED_TOOL_RESULT = (
    "No result: the turn ended before this tool returned one. It was stopped, or the tool failed."
)


def _is_resume_run(run_input) -> bool:
    """True when ``run_input`` answers an interrupt rather than starting a new turn."""
    if getattr(run_input, "resume", None):
        return True
    props = getattr(run_input, "forwarded_props", None)
    return isinstance(props, dict) and isinstance(props.get("command"), dict) and "resume" in props["command"]


async def _answer_cancelled_tool_calls(agent, thread_id) -> list:
    """Close tool calls a cancelled turn left unanswered, before the next turn (gh #237).

    Stopping a turn while a tool runs leaves the model's ``AIMessage`` (with
    ``tool_calls``) committed but no ``ToolMessage`` for it, so the next turn sends the
    model a tool call with no result, which providers reject. Before a NEW turn (never a
    resume), when the thread's latest ``AIMessage`` is followed only by tool results and
    some of its calls have none, this appends one ``ToolMessage`` per unanswered call
    (``status="error"``, :data:`CANCELLED_TOOL_RESULT`), so the history says the call was
    cancelled and the next model call is well-formed. Returns the ids it answered.

    Conservative by design, and best-effort (any failure leaves the thread untouched):

    - a thread paused on an interrupt is left alone: its unanswered calls are awaiting a
      human decision, not cancelled;
    - only a ``messages`` channel using LangGraph's ``add_messages`` reducer is written
      (``MessagesState``, ``create_agent``, deepagents), so the update appends;
    - idempotent: once every call has a result there is nothing to do. An agent that runs
      deepagents' ``PatchToolCallsMiddleware`` then finds no dangling call either, so no
      call is answered twice.
    """
    graph = getattr(agent, "graph", None)
    aget_state = getattr(graph, "aget_state", None)
    aupdate_state = getattr(graph, "aupdate_state", None)
    if aget_state is None or aupdate_state is None or thread_id is None:
        return []
    try:
        config = {"configurable": {"thread_id": thread_id}}
        state = await aget_state(config)
        if any(getattr(t, "interrupts", None) for t in getattr(state, "tasks", None) or ()):
            return []
        values = getattr(state, "values", None)
        msgs = values.get("messages") if isinstance(values, dict) else None
        if not isinstance(msgs, (list, tuple)) or not msgs:
            return []
        channel = (getattr(graph, "channels", None) or {}).get("messages")
        op = getattr(channel, "operator", None)
        if "add_messages" not in getattr(op, "__name__", ""):
            return []
        from langchain_core.messages import AIMessage, ToolMessage

        idx = next((i for i in range(len(msgs) - 1, -1, -1) if isinstance(msgs[i], AIMessage)), None)
        if idx is None or not all(isinstance(m, ToolMessage) for m in msgs[idx + 1:]):
            return []
        answered = {m.tool_call_id for m in msgs[idx + 1:]}
        missing = [tc for tc in msgs[idx].tool_calls or () if tc.get("id") and tc["id"] not in answered]
        if not missing:
            return []
        update = {"messages": [
            ToolMessage(content=CANCELLED_TOOL_RESULT, tool_call_id=tc["id"],
                        name=tc.get("name"), status="error")
            for tc in missing
        ]}
        try:
            await aupdate_state(config, update)
        except Exception:  # noqa: BLE001
            # LangGraph can't tell which node to attribute the write to (e.g. parallel
            # tool tasks, one committed): write it as an input update instead. The new
            # turn starts from START either way.
            await aupdate_state(config, update, as_node="__start__")
        return [tc["id"] for tc in missing]
    except Exception:  # noqa: BLE001 - best-effort; never fatal to the turn
        return []


def _start_chunk_args(ev) -> str:
    """The args carried by the chunk that started a tool call, or ``""`` (gh #259).

    ``ToolCallStartEvent`` keeps the model's stream event as ``raw_event``; its chunk's
    ``tool_call_chunks`` hold the call's name, id and, for models that send the whole
    call at once, all of its args. The chunk is matched by call id, else by name.
    """
    import json

    raw = getattr(ev, "raw_event", None)
    data = raw.get("data") if isinstance(raw, dict) else None
    chunk = data.get("chunk") if isinstance(data, dict) else None
    if chunk is None:
        return ""
    chunks = (chunk.get("tool_call_chunks") if isinstance(chunk, dict)
              else getattr(chunk, "tool_call_chunks", None)) or []
    chunks = [c for c in chunks if isinstance(c, dict)]
    match = ([c for c in chunks if c.get("id") == ev.tool_call_id]
             or [c for c in chunks if c.get("name") == ev.tool_call_name])
    if not match:
        return ""
    args = match[0].get("args")
    if isinstance(args, str):
        return args
    if isinstance(args, dict) and args:
        return json.dumps(args)
    return ""


class _TurnStream:
    """Drive ``agent.run(run_input)`` and surface **finished** messages as real AG-UI
    events at the step that produced them: the one place both ``iter_*`` wires and the
    served endpoint get their "non-token-streamed message" handling from.

    ag-ui-langgraph only emits ``TEXT_MESSAGE_*`` / ``TOOL_CALL_*`` for what a model
    *streams*. A node that returns a finished ``AIMessage`` (``model.invoke()``, a
    router, a canned reply, a forwarded sub-agent result) produced nothing until the
    closing ``MESSAGES_SNAPSHOT``. The in-process ``iter_*`` mappings patched that by
    walking the snapshot at the very end (gh #89/#91), which left four holes:

    - the **served** wire (``build_app`` / ``serve``) forwards upstream events verbatim, so
      a finished message emitted zero ``TEXT_MESSAGE_*`` events there (gh #140);
    - everything arrived at the END, so a finished ``AIMessage`` carrying text + a tool
      call rendered its text AFTER the tool had already run (gh langstage-cli #119);
    - when a later node errored, the snapshot never came, so content an earlier node had
      already produced and committed was dropped (gh langstage-vscode #105);
    - consecutive finished messages carried no message identity (gh langstage-vscode #108).

    So after every ``StepFinishedEvent`` (and before ``MESSAGES_SNAPSHOT`` /
    ``RUN_ERROR`` / an exception) this reads the thread's checkpoint (LangGraph has
    already committed a step's writes by the time the step finishes) and synthesizes
    ``TEXT_MESSAGE_START/CONTENT/END``, ``TOOL_CALL_START/ARGS/END`` and
    ``TOOL_CALL_RESULT`` for each message of THIS turn that was not already streamed,
    using the checkpoint's own message / tool-call ids (the same ids the final
    ``MESSAGES_SNAPSHOT`` carries). Messages already in the checkpoint before the run
    (history, or the pre-interrupt part of a resumed turn) are never re-emitted. An
    upstream ``TOOL_CALL_START/ARGS/END`` for a call already synthesized (a ``ToolNode``
    re-announces the call when the tool finishes) is suppressed, so a client never sees
    one tool call twice.

    Best-effort: an agent without a readable ``.graph`` checkpoint (a test double, an
    odd graph) makes this a transparent pass-through, and the end-of-turn snapshot walk
    in the ``iter_*`` mappings remains the fallback.
    """

    def __init__(self, agent, run_input):
        self.agent = agent
        self.run_input = run_input
        self.thread_id = getattr(run_input, "thread_id", None)
        self.text_ids: set = set()
        self.call_ids: set = set()
        self.result_ids: set = set()
        self._synth_text_ids: set = set()
        self._synth_call_ids: set = set()
        self._synth_result_ids: set = set()
        # tool_call_id -> the args recovered from its START chunk (gh #259), so a
        # later ag-ui-langgraph that forwards them itself isn't counted twice.
        self._seeded_args: dict = {}
        # tool_call_ids whose checkpoint ToolMessage has status="error". The AG-UI
        # ToolCallResultEvent has no status field, so the iter_* mappings read it here.
        self.errored_result_ids: set = set()
        self._pre_ids: set | None = None
        # Which node PRODUCED each message / tool call, from the step's own update
        # payload (gh #188). The checkpoint read in _flush can lag the step that wrote
        # it (an async/durable saver under durability="async"), so a message may surface
        # at a later step's flush; its frame must still name the node that made it,
        # not whichever step is current when the late read finally sees it.
        self._node_by_message: dict[str, str] = {}
        self._node_by_call: dict[str, str] = {}
        # The messages each top-level step returned, from its ``updates`` payload, by
        # id, until the checkpoint shows them (gh #273). Under an async saver the read
        # in _flush can miss the step that just finished, so a finished AIMessage's
        # tool calls surfaced only as the tools finished: in completion order, with no
        # running card. _flush adds these to what the checkpoint returns.
        self._update_messages: dict[str, Any] = {}
        # Every message id one model call streamed its chunks under, by the call's run
        # id (gh #242). One call is one message, but its chunks need not share an id.
        self._chunk_ids_by_run: dict[str, set] = {}
        self._ids_of_message: dict[str, set] = {}  # any of those ids -> all of them
        # Reasoning (gh #245). ``reasoned_ids``: assistant message ids whose reasoning
        # is already out, streamed by its model call or sent from the checkpoint.
        self.reasoned_ids: set = set()
        self._synth_reasoned: set = set()  # ...the ones sent from the checkpoint
        self.reasoning_event_ids: set = set()  # ids of the reasoning events sent so far
        self._reasoning_owner: dict[str, str] = {}  # reasoning event id -> message id
        self._reasoning_runs: set = set()  # model calls that streamed reasoning
        self._model_run: str | None = None  # the model call streaming right now
        self._model_message: str | None = None  # ...and the message it is streaming
        # How far the events read so far reach, to tell when the checkpoint is ahead of
        # them (gh #291): for each graph, by its checkpoint namespace ("" is the outer
        # one), the last step with a finished node; the node runs still open (run id ->
        # namespace, step); and the step of the outer checkpoint last read.
        self._read_steps: dict[str, int] = {}
        self._open_nodes: dict[str, tuple[str, int]] = {}
        self._checkpoint_step: int | None = None
        self._base_step = -1  # ...and when the turn began
        self._unread_ids: set = set()  # messages of subgraph steps not read yet (gh #300)
        # Whether the graph itself is still running, from its own start and end events.
        self.running = False

    def this_turn(self, messages) -> list:
        """``messages`` minus those already in the checkpoint before this run.

        The ``iter_*`` end-of-turn snapshot walk takes everything after the last user
        message, which on a resumed turn is still the original prompt, so it re-sent
        what the turn said before it paused. Dropping the pre-run ids keeps a resumed
        turn to its own messages; a new turn's user message isn't in the checkpoint
        yet, so it and everything after it stay. Without a readable checkpoint
        (``_pre_ids`` is None) nothing is dropped.
        """
        if not self._pre_ids:
            return list(messages)
        out: list = []
        # ag-ui's ``role == "reasoning"`` messages carry their own ids, never a
        # checkpoint id, and precede the assistant message that owns them. They go
        # with their owner: kept if it is kept, dropped if it is dropped, or a resumed
        # turn would hand its pre-pause reasoning to the first post-pause message.
        held: list = []
        for m in messages:
            if getattr(m, "role", None) == "reasoning":
                held.append(m)
                continue
            if str(getattr(m, "id", None)) not in self._pre_ids:
                out.extend(held)
                out.append(m)
            held = []
        return out

    def node_of_message(self, message_id, default: str) -> str:
        """The node that produced message ``message_id``, else ``default``."""
        if message_id is None:
            return default
        return self._node_by_message.get(str(message_id), default)

    def ids_of(self, message_id) -> set:
        """Every id the model call that streamed ``message_id`` used (gh #242)."""
        return self._ids_of_message.get(message_id) or set()

    def node_of_reasoning(self, reasoning_id, default: str) -> str:
        """The node whose message owns reasoning ``reasoning_id`` (one sent from the
        checkpoint), else ``default``."""
        owner = self._reasoning_owner.get(str(reasoning_id)) if reasoning_id is not None else None
        return self.node_of_message(owner, default)

    def node_of_call(self, tool_call_id, default: str) -> str:
        """The node whose message carried tool call ``tool_call_id``, else ``default``."""
        if tool_call_id is None:
            return default
        return self._node_by_call.get(str(tool_call_id), default)

    def _note_update(self, node, update) -> None:
        """Record the producing ``node`` for every message in one node's state update."""
        if not isinstance(node, str) or not node or node.startswith("__"):
            return
        for upd in update if isinstance(update, (list, tuple)) else (update,):
            msgs = upd.get("messages") if isinstance(upd, dict) else None
            if msgs is None:
                continue
            for m in msgs if isinstance(msgs, (list, tuple)) else (msgs,):
                get = m.get if isinstance(m, dict) else (lambda k, _m=m: getattr(_m, k, None))
                mid = get("id")
                if mid is not None:
                    self._node_by_message.setdefault(str(mid), node)
                for tc in get("tool_calls") or ():
                    tcid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                    if tcid is not None:
                        self._node_by_call.setdefault(str(tcid), node)

    def _keep_update_messages(self, node, update) -> None:
        """Keep the messages one top-level step returned, until the checkpoint has them."""
        if not isinstance(node, str) or not node or node.startswith("__"):
            return
        msgs = update.get("messages")
        for m in msgs if isinstance(msgs, (list, tuple)) else (msgs,):
            msg = _update_message(m)
            if msg is not None:
                self._update_messages.setdefault(str(msg.id), msg)

    def _on_raw(self, raw) -> None:
        """Read node attribution off the adapter's RawEvents (gh #188).

        Two payloads carry it, both before the step's ``StepFinishedEvent``: the node's
        own ``on_chain_end`` (``metadata.langgraph_node`` == the run's name; tool-call
        ids are set, message ids usually not yet) and the graph's ``updates`` stream
        chunk ``{node: update}`` (message ids as the checkpoint stores them).
        """
        if not isinstance(raw, dict):
            return
        kind = raw.get("event")
        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        node = meta.get("langgraph_node")
        if kind in ("on_chain_start", "on_chain_end") and raw.get("parent_ids") == []:
            self.running = kind == "on_chain_start"
        if node and raw.get("name") == node:
            self._note_progress(kind, raw.get("run_id"), meta)
        if kind in ("on_chat_model_stream", "on_chat_model_end"):
            self._note_model_ids(raw.get("run_id"), data.get("chunk"), data.get("output"))
            if kind == "on_chat_model_stream" and raw.get("run_id") is not None:
                # The adapter sends this RawEvent before the events it derives from
                # the chunk, so the reasoning events that follow belong to this call.
                self._model_run = str(raw["run_id"])
                chunk = data.get("chunk")
                chunk_id = chunk.get("id") if isinstance(chunk, dict) else getattr(chunk, "id", None)
                self._model_message = str(chunk_id) if chunk_id is not None else None
                if node and chunk_id is not None:
                    # Known now, not at the node's end: with parallel branches the
                    # current step can be another node's (gh #295).
                    self._node_by_message.setdefault(str(chunk_id), node)
                if _message_reasoning(data.get("chunk")) and not _is_nostream(raw):
                    self._reasoning_runs.add(self._model_run)
        elif kind == "on_chain_end" and node and raw.get("name") == node:
            self._note_update(node, data.get("output"))
        elif kind == "on_chain_stream" and not node:
            chunk = data.get("chunk")
            namespace: Any = ()
            # ``(namespace, {node: update})`` with subgraphs=True; a bare dict without.
            if isinstance(chunk, (list, tuple)) and len(chunk) == 2 and isinstance(chunk[1], dict):
                namespace, chunk = chunk
            if isinstance(chunk, dict):
                for name, update in chunk.items():
                    if isinstance(update, dict):
                        self._note_update(name, update)
                        if not namespace:  # a subgraph's own writes: see gh #240
                            self._keep_update_messages(name, update)

    def _note_progress(self, kind, run_id, meta) -> None:
        """Follow which steps the reader has seen start and finish (gh #291)."""
        step = meta.get("langgraph_step")
        # A node's namespace is its graph's, then "|", then its own; each graph counts
        # its own steps.
        graph = (meta.get("langgraph_checkpoint_ns") or "").rpartition("|")[0]
        if not isinstance(step, int) or run_id is None:
            return
        if kind == "on_chain_start":
            self._open_nodes[str(run_id)] = (graph, step)
        elif kind == "on_chain_end" and self._open_nodes.pop(str(run_id), None) is not None:
            self._read_steps[graph] = max(step, self._read_steps.get(graph, 0))

    def _checkpoint_is_ahead(self, graph: str = "", at: int | None = None) -> bool:
        """Whether a graph's checkpoint, at step ``at``, holds a step whose events haven't
        been read yet.

        The graph runs ahead of whoever reads it, always so with an async saver. What
        such a step wrote is not a finished message the stream missed: its own events
        are on their way, with the tool's artifact and timing, in the right order.
        """
        at = at if graph else self._checkpoint_step
        read = self._read_steps.get(graph)
        if at is None:
            return False
        if read is None:
            # Nothing finished yet, so whatever a step has saved this turn is still to be
            # read (gh #300).
            return bool(graph) or at > self._base_step
        return at > read or any(g == graph and step <= at for g, step in self._open_nodes.values())

    def _note_model_ids(self, run_id, *messages) -> None:
        """Record the id of a model call's chunk (or its finished message) under the
        call's ``run_id`` (gh #242)."""
        if run_id is None:
            return
        for m in messages:
            mid = m.get("id") if isinstance(m, dict) else getattr(m, "id", None)
            if isinstance(mid, str) and mid:
                ids = self._chunk_ids_by_run.setdefault(str(run_id), set())
                ids.add(mid)
                self._ids_of_message[mid] = ids

    def _sync_streamed_aliases(self) -> None:
        """Count a message as streamed under EVERY id its model call used.

        A streamed message is recognised in the checkpoint by its id. That holds when
        all of a call's chunks carry one id (Chat Completions: ``chatcmpl-…``). On the
        OpenAI Responses API only the first, empty chunk carries the provider's id
        (``resp_…``); the text chunks carry LangChain's run id (``lc_run--…``), which is
        the id ag-ui-langgraph opens the text message under, while the finished message
        in the checkpoint takes the provider's id. The two never matched, so the
        streamed message was taken for a finished one and sent a second time in full,
        after its own tool call (gh #242). Ids that came from one model call name one
        message: once text streamed under any of them, all of them are streamed.
        """
        for ids in self._chunk_ids_by_run.values():
            if len(ids) > 1 and not ids.isdisjoint(self.text_ids):
                self.text_ids |= ids
        # A message whose model call streamed its reasoning has it out already, under
        # every id that call used (gh #245).
        for run in self._reasoning_runs:
            self.reasoned_ids |= self._chunk_ids_by_run.get(run, set())

    def _reasoning_sent_from_checkpoint(self) -> bool:
        """Whether the model call streaming right now is a message whose reasoning was
        already sent whole from the checkpoint: the graph ran ahead of the reader, as
        in :meth:`_already_sent_from_checkpoint` (gh #242, #245)."""
        if not self._synth_reasoned or self._model_run is None:
            return False
        ids = self._chunk_ids_by_run.get(self._model_run)
        return bool(ids) and not ids.isdisjoint(self._synth_reasoned)

    def _already_sent_from_checkpoint(self, message_id) -> bool:
        """Whether this streamed message was already sent whole from the checkpoint.

        The graph can run ahead of whoever reads its events: a model call can finish and
        commit its message while an earlier step's events are still being read. The
        flush for that earlier step then finds the message in the checkpoint before any
        of its text events have been seen, and sends it as a finished message. Its
        streamed text events arrive afterwards and must not send it again, under its
        checkpoint id or any other id its model call used (gh #242). Tool calls and
        results are handled the same way (``_synth_call_ids`` / ``_synth_result_ids``).
        """
        if not self._synth_text_ids or message_id is None:
            return False
        ids = self._ids_of_message.get(message_id)
        if ids is None:
            return message_id in self._synth_text_ids
        return not ids.isdisjoint(self._synth_text_ids)

    async def _checkpoint_messages(self):
        graph = getattr(self.agent, "graph", None)
        aget_state = getattr(graph, "aget_state", None)
        if aget_state is None or self.thread_id is None:
            return None
        try:
            state = await self._read_state(
                aget_state, {"configurable": {"thread_id": self.thread_id}})
        except Exception:  # noqa: BLE001 - best-effort; never fatal to the turn
            return None
        step = (getattr(state, "metadata", None) or {}).get("step")
        self._checkpoint_step = step if isinstance(step, int) else None
        values = getattr(state, "values", None)
        if values is None:
            return []
        if not isinstance(values, dict):
            return None
        msgs = values.get("messages") or []
        if not isinstance(msgs, (list, tuple)):
            return None
        out = list(msgs)
        # A compiled graph added as a node (a supervisor / multi-agent shape) keeps its
        # intermediate writes under its own checkpoint namespace: the parent's state sees
        # them only when the whole subgraph node returns, and never if it raises. So a
        # finished message inside it surfaced after its own tool calls, and an error
        # inside it dropped everything it had said and done (gh #240). Append the
        # running subgraphs' messages (by id; the parent later carries the same ids).
        self._unread_ids = set()
        try:
            seen = {str(m.id) for m in out if getattr(m, "id", None) is not None}
            for sub in await self._subgraph_states(aget_state, state):
                sub_values = getattr(sub, "values", None)
                sub_msgs = sub_values.get("messages") if isinstance(sub_values, dict) else None
                if not isinstance(sub_msgs, (list, tuple)):
                    continue
                conf = (getattr(sub, "config", None) or {}).get("configurable") or {}
                unread = self._checkpoint_is_ahead(
                    conf.get("checkpoint_ns") or "",
                    (getattr(sub, "metadata", None) or {}).get("step"))
                for m in sub_msgs:
                    mid = getattr(m, "id", None)
                    if mid is None or str(mid) in seen:
                        continue
                    seen.add(str(mid))
                    out.append(m)
                    if unread:
                        self._unread_ids.add(str(mid))
        except Exception:  # noqa: BLE001 - best-effort
            pass
        return out

    @staticmethod
    async def _read_state(aget_state, config, *, subgraphs: bool = False):
        state = await aget_state(config, subgraphs=subgraphs) if subgraphs else await aget_state(config)
        # A read of the latest state also applies the running step's pending writes,
        # and that re-runs the messages reducer, which gives an id-less message
        # (a node returning ``AIMessage("...")``) a fresh uuid on EVERY read. A flush
        # that landed in that window synthesized the message under one id and the
        # next flush, reading the committed checkpoint, under another, so the served
        # wire streamed it twice (gh #229). Read the committed checkpoint instead:
        # its ids are the ones MESSAGES_SNAPSHOT carries.
        if any(getattr(t, "result", None) is not None for t in getattr(state, "tasks", ()) or ()):
            conf = dict((getattr(state, "config", None) or {}).get("configurable") or {})
            if conf.get("checkpoint_id"):
                state = (await aget_state({"configurable": conf}, subgraphs=subgraphs)
                         if subgraphs else await aget_state({"configurable": conf}))
        return state

    async def _subgraph_states(self, aget_state, state, depth: int = 0) -> list:
        """The committed states of subgraphs running under ``state``'s pending tasks,
        outermost first (gh #240). Only a task whose ``state`` is a config (a subgraph
        checkpoint namespace) is read; a plain node has none."""
        if depth > 8:
            return []
        out: list = []
        for task in getattr(state, "tasks", ()) or ():
            sub = getattr(task, "state", None)
            conf = (sub or {}).get("configurable") if isinstance(sub, dict) else None
            if not conf and sub is not None and not isinstance(sub, dict):
                conf = ((getattr(sub, "config", None) or {}).get("configurable") or None)
            if not conf or not conf.get("checkpoint_ns"):
                continue
            try:
                sub_state = await self._read_state(
                    aget_state, {"configurable": {
                        "thread_id": conf.get("thread_id", self.thread_id),
                        "checkpoint_ns": conf["checkpoint_ns"]}})
            except Exception:  # noqa: BLE001 - best-effort
                continue
            out.append(sub_state)
            out.extend(await self._subgraph_states(aget_state, sub_state, depth + 1))
        return out

    async def _flush(self, *, final: bool = False):
        """Send this turn's finished messages that weren't streamed. Unless ``final``, a
        message from a step the reader hasn't reached waits for that step (gh #291)."""
        self._sync_streamed_aliases()
        if self._pre_ids is None:
            return
        msgs = await self._checkpoint_messages()
        if msgs is None:
            return
        if self._update_messages:
            # What the finished steps returned that the checkpoint doesn't show yet: an
            # async saver's write can land after the step's StepFinishedEvent (gh #273).
            have = {str(m.id) for m in msgs if getattr(m, "id", None) is not None}
            for mid in [k for k in self._update_messages if k in have]:
                del self._update_messages[mid]
            msgs = list(msgs) + list(self._update_messages.values())
        if not msgs:
            return
        fresh = [
            m for m in msgs
            if getattr(m, "id", None) is not None and str(m.id) not in self._pre_ids
        ]
        if not final and self._checkpoint_is_ahead():
            # Every step already read has reported its messages (``_note_update``).
            fresh = [m for m in fresh if str(m.id) in self._node_by_message]
        if not final:
            fresh = [m for m in fresh
                     if str(m.id) not in self._unread_ids or str(m.id) in self._node_by_message]
        new = [_as_snapshot_message(m) for m in fresh]
        if not new:
            return
        import json

        from ag_ui.core import (
            EventType,
            TextMessageContentEvent,
            TextMessageEndEvent,
            TextMessageStartEvent,
            ToolCallArgsEvent,
            ToolCallEndEvent,
            ToolCallResultEvent,
            ToolCallStartEvent,
        )

        for item in _snapshot_items(
            new,
            streamed_ids=self.text_ids,
            tool_names=dict.fromkeys(self.call_ids, ""),
            streamed_result_ids=self.result_ids,
            step_nodes=[],
            current_node="",
            reasoned_ids=self.reasoned_ids,
        ):
            kind = item["kind"]
            if kind == "reasoning":
                # A finished message's reasoning, before its text and tool calls, as
                # a token-streamed model sends it (gh #245).
                owner, rid = item.get("message_id"), item["id"]
                if owner is None or rid is None or not item["text"]:
                    continue
                self.reasoned_ids.add(str(owner))
                self._synth_reasoned.add(str(owner))
                self._reasoning_owner[str(rid)] = str(owner)
                self.reasoning_event_ids.add(str(rid))
                for synth in _reasoning_events(str(rid), item["text"]):
                    yield synth
            elif kind == "content":
                mid = item["id"]
                if mid is None or not item["text"]:
                    continue
                self.text_ids.add(mid)
                self._synth_text_ids.add(mid)
                yield TextMessageStartEvent(
                    type=EventType.TEXT_MESSAGE_START, message_id=mid, role="assistant")
                yield TextMessageContentEvent(
                    type=EventType.TEXT_MESSAGE_CONTENT, message_id=mid, delta=item["text"])
                yield TextMessageEndEvent(type=EventType.TEXT_MESSAGE_END, message_id=mid)
            elif kind == "tool_call":
                tcid = item["id"]
                if tcid is None:
                    continue
                self.call_ids.add(tcid)
                self._synth_call_ids.add(tcid)
                yield ToolCallStartEvent(
                    type=EventType.TOOL_CALL_START, tool_call_id=tcid,
                    tool_call_name=item["name"], parent_message_id=item.get("message_id"))
                yield ToolCallArgsEvent(
                    type=EventType.TOOL_CALL_ARGS, tool_call_id=tcid,
                    delta=json.dumps(item["args"]))
                yield ToolCallEndEvent(type=EventType.TOOL_CALL_END, tool_call_id=tcid)
            elif kind == "tool_result":
                tcid = item["id"]
                if tcid is None:
                    continue
                self.result_ids.add(tcid)
                self._synth_result_ids.add(tcid)
                if item.get("error"):
                    self.errored_result_ids.add(tcid)
                yield ToolCallResultEvent(
                    type=EventType.TOOL_CALL_RESULT, message_id=item.get("message_id") or tcid,
                    tool_call_id=tcid, content=str(item["raw"]), role="tool")

    async def events(self):
        if not _is_resume_run(self.run_input):
            # A turn stopped mid-tool left calls without results (gh #237).
            await _answer_cancelled_tool_calls(self.agent, self.thread_id)
        base = await self._checkpoint_messages()
        if self._checkpoint_step is not None:
            self._base_step = self._checkpoint_step
        if base is not None:
            self._pre_ids = {str(m.id) for m in base if getattr(m, "id", None) is not None}
        _install_run_failure_capture()
        failure: list = []
        _ACTIVE_RUNS[id(self.run_input)] = failure
        try:
            async for ev in self.agent.run(self.run_input):
                t = type(ev).__name__
                if t == "RawEvent":
                    self._on_raw(getattr(ev, "event", None))
                elif t in ("StepFinishedEvent", "MessagesSnapshotEvent", "RunErrorEvent"):
                    # A snapshot ends the turn only once the graph has finished. The
                    # adapter also sends one each time a different subgraph starts to
                    # stream; taking that for the end sent a tool's result before its own
                    # events were read, so a finished call started again (gh #300).
                    final = t == "RunErrorEvent" or (
                        t == "MessagesSnapshotEvent" and not self.running)
                    async for synth in self._flush(final=final):
                        yield synth
                    if t == "RunErrorEvent" and failure:
                        # The graph raised and ag-ui-langgraph turned it into this event:
                        # raise the original, so every wire reports it as it did before
                        # 0.0.46 (see _CaptureRunFailure).
                        raise failure[0]
                elif t in ("TextMessageStartEvent", "TextMessageContentEvent",
                           "TextMessageEndEvent", "TextMessageChunkEvent"):
                    mid = getattr(ev, "message_id", None)
                    if self._already_sent_from_checkpoint(mid):
                        continue  # sent whole from the checkpoint; don't send it again
                    if mid is not None:
                        self.text_ids.add(mid)
                elif (t.startswith(("Reasoning", "Thinking"))
                      and t != "ReasoningEncryptedValueEvent"):
                    if self._reasoning_sent_from_checkpoint():
                        continue  # sent whole from the checkpoint; don't send it again
                    if getattr(ev, "message_id", None) is not None:
                        self.reasoning_event_ids.add(ev.message_id)
                        if self._model_message is not None:
                            self._reasoning_owner.setdefault(
                                str(ev.message_id), self._model_message)
                elif t in ("ToolCallStartEvent", "ToolCallArgsEvent", "ToolCallEndEvent",
                           "ToolCallChunkEvent"):
                    tcid = getattr(ev, "tool_call_id", None)
                    if tcid in self._synth_call_ids:
                        continue  # already announced from the checkpoint; don't repeat it
                    if tcid is not None and t in ("ToolCallStartEvent", "ToolCallChunkEvent"):
                        self.call_ids.add(tcid)
                    if t == "ToolCallArgsEvent" and tcid in self._seeded_args:
                        if getattr(ev, "delta", None) == self._seeded_args.pop(tcid):
                            continue  # the START chunk's args, already sent below
                    if t == "ToolCallStartEvent":
                        yield ev
                        # ag-ui-langgraph drops the args that arrive on the same chunk
                        # as the tool's name. A model that streams a whole call in one
                        # chunk (langchain-ollama) then reports no args at all (gh #259).
                        seed = _start_chunk_args(ev)
                        if seed:
                            from ag_ui.core import EventType, ToolCallArgsEvent

                            self._seeded_args[tcid] = seed
                            yield ToolCallArgsEvent(
                                type=EventType.TOOL_CALL_ARGS, tool_call_id=tcid, delta=seed)
                        continue
                elif t == "ToolCallResultEvent":
                    tcid = getattr(ev, "tool_call_id", None)
                    if tcid in self._synth_result_ids:
                        continue
                    if tcid is not None:
                        self.result_ids.add(tcid)
                yield ev
        except Exception:
            # A node raised mid-turn: surface what earlier nodes already produced and
            # committed before the error propagates (gh langstage-vscode #105).
            async for synth in self._flush(final=True):
                yield synth
            raise
        finally:
            _ACTIVE_RUNS.pop(id(self.run_input), None)


class _ToolTracker:
    """Per-turn tool bookkeeping shared by both ``iter_*`` mappings: which tool calls
    failed, and how long each ran.

    - **Error status** (gh #55, #168): the AG-UI ``ToolCallResultEvent`` drops the
      ToolMessage status, so a failed tool otherwise looks like a success. The adapter's
      ``on_tool_error`` RawEvent carries the ``tool_call_id`` (keyed precisely); a payload
      without it falls back to counting by tool name, as before.
    - **Duration** (gh langstage#160): ``on_tool_start`` then ``on_tool_end`` /
      ``on_tool_error`` RawEvents bracket the actual tool execution (keyed by run id; the
      end event carries the ``tool_call_id``). A tool invoked outside LangChain's tool
      runtime (a hand-written node returning a ``ToolMessage``) has no such events, so its
      ``duration_ms`` stays ``None`` rather than a made-up number.
    """

    def __init__(self):
        self._started: dict = {}
        self._duration_ms: dict = {}
        self._errored_ids: set = set()
        self._errored_names: dict = {}
        self._artifacts: dict = {}

    def artifact(self, tool_call_id):
        """The tool's ``artifact`` (``response_format="content_and_artifact"``), if any.

        Kept off the model's context by design, so the AG-UI result event never carries
        it; extractors get it when the text content has nothing to extract (gh langstage#260).
        """
        return self._artifacts.get(tool_call_id)

    def on_raw(self, raw) -> None:
        import time

        if not isinstance(raw, dict):
            return
        kind = raw.get("event")
        if kind not in ("on_tool_start", "on_tool_end", "on_tool_error"):
            return
        run_id = raw.get("run_id")
        if kind == "on_tool_start":
            if run_id is not None:
                self._started[run_id] = time.monotonic()
            return
        data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        tcid = data.get("tool_call_id")
        output = data.get("output")
        if tcid is None and output is not None:
            tcid = (output.get("tool_call_id") if isinstance(output, dict)
                    else getattr(output, "tool_call_id", None))
        started = self._started.pop(run_id, None) if run_id is not None else None
        artifact = (output.get("artifact") if isinstance(output, dict)
                    else getattr(output, "artifact", None))
        if tcid is not None and artifact is not None:
            self._artifacts[tcid] = artifact
        if tcid is not None and started is not None:
            self._duration_ms[tcid] = max(0, round((time.monotonic() - started) * 1000))
        status = (output.get("status") if isinstance(output, dict)
                  else getattr(output, "status", None))
        if kind == "on_tool_error" or status == "error":
            if tcid is not None:
                self._errored_ids.add(tcid)
            else:
                name = raw.get("name")
                if name:
                    self._errored_names[name] = self._errored_names.get(name, 0) + 1

    def result(self, tool_call_id, name, known_error: bool = False):
        """Return ``(is_error, duration_ms)`` for one tool result, consuming the bookkeeping."""
        is_error = known_error
        if tool_call_id in self._errored_ids:
            self._errored_ids.discard(tool_call_id)
            is_error = True
        elif not is_error and self._errored_names.get(name, 0) > 0:
            self._errored_names[name] -= 1
            is_error = True
        return is_error, self._duration_ms.pop(tool_call_id, None)


def _run_extractor(name, raw, capped, artifact, by_tool, default_extractor, shape_extractors):
    """``(extractor, data)`` for one successful tool result, else ``(None, None)``.

    The extractor registered for the tool's name wins. A tool without one is offered
    to the extractors that match by shape (``match_by_shape = True``, e.g.
    :class:`~langstage_core.extractors.builtins.DisplayInlineExtractor`), so a tool of
    any name that returns that shape gets its card, then to the ``"*"`` fallback.

    A structured extractor parses the full ``raw`` content; a display-passthrough one
    (``caps_content=True``, e.g. GenericToolExtractor) echoes content, so it gets the
    already-truncated ``capped`` result (gh #106). When the content has nothing to
    extract, a structured extractor gets the tool's ``artifact`` too: a
    ``content_and_artifact`` tool keeps its data there (gh langstage#260).
    """
    named = by_tool.get(name)
    candidates = [named] if named is not None else [*shape_extractors, default_extractor]
    for extractor in candidates:
        if extractor is None:
            continue
        passthrough = getattr(extractor, "caps_content", False)
        data = extractor.extract(capped if passthrough else raw)
        if data is None and artifact is not None and not passthrough:
            data = extractor.extract(artifact)
        if data is not None:
            return extractor, data
    return None, None


def _normalize_extractors(extractors) -> tuple:
    """Coerce the ``extractors=`` argument to a tuple (gh #178).

    ``None`` means "no extractors" (like the ``()`` default) and a single extractor (an
    object with ``tool_name`` + ``extract``) is wrapped, so neither natural input raises a
    raw ``'NoneType' object is not iterable`` out of library internals. Anything else
    that isn't iterable is a clear ``TypeError`` naming the argument.
    """
    if extractors is None:
        return ()
    if hasattr(extractors, "tool_name") and callable(getattr(extractors, "extract", None)):
        return (extractors,)
    try:
        return tuple(extractors)
    except TypeError:
        raise TypeError(
            "extractors= must be an iterable of ToolExtractor (or a single ToolExtractor, "
            f"or None); got {type(extractors).__name__}"
        ) from None


def _unwrap_resume(resume):
    """Return the raw resume payload, accepting either the payload OR a langgraph
    ``Command`` built by :func:`create_resume_input`.

    ``iter_event_frames`` / ``iter_chunk_frames`` hand ``resume`` to the adapter
    (``RunAgentInput.resume[]``, or the legacy ``forwarded_props.command.resume`` —
    see :func:`_resume_input_fields`), which turns it into ``Command(resume=...)``. But ``create_resume_input()`` *also* returns a
    ``Command``, so passing it straight through double-wrapped it — the graph's
    ``interrupt()`` then returned the inner ``Command`` instead of the decision and
    a realistic HITL node crashed with ``'Command' object is not subscriptable``
    (gh #82). If the caller already built a ``Command``, use its ``.resume`` value so
    both ``resume=create_resume_input(...)`` and a raw ``resume={"decisions": ...}``
    converge on the same single wrap.
    """
    if resume is None:
        return None
    try:
        from langgraph.types import Command
    except ImportError:  # pragma: no cover - langgraph is always present in practice
        return resume
    return resume.resume if isinstance(resume, Command) else resume


async def _pending_interrupts(agent, thread_id) -> list:
    """The thread's pending LangGraph ``Interrupt`` objects, read from the checkpoint.

    Best-effort, like :func:`_full_text_by_id`: an agent without a ``.graph`` (a test
    double), a graph without a checkpointer, or any read failure returns ``[]`` and the
    caller falls back to its pre-existing behavior — never fatal. Collects across ALL
    tasks (parallel branches can each hold an interrupt), mirroring the adapter.
    """
    graph = getattr(agent, "graph", None)
    aget_state = getattr(graph, "aget_state", None)
    if aget_state is None:
        return []
    try:
        state = await aget_state({"configurable": {"thread_id": thread_id}})
    except Exception:  # noqa: BLE001  # pragma: no cover - best-effort, never fatal
        return []
    out: list = []
    for task in getattr(state, "tasks", None) or ():
        out.extend(getattr(task, "interrupts", None) or ())
    return out


async def _checkpoint_tool_name(agent, thread_id, tool_call_id, cache: dict) -> str:
    """A tool call's name from the thread's checkpoint, else ``"tool"`` (gh #215).

    A resume run can finish a call that started in the interrupted turn (a HITL
    *reject* never re-emits its ToolCallStart), so this run's ``tool_names`` lacks it.
    Read once per run and best-effort, like :func:`_pending_interrupts`.
    """
    if "names" not in cache:
        names: dict = {}
        aget_state = getattr(getattr(agent, "graph", None), "aget_state", None)
        if aget_state is not None:
            try:
                state = await aget_state({"configurable": {"thread_id": thread_id}})
                values = getattr(state, "values", None)
                for m in (values.get("messages") if isinstance(values, dict) else None) or ():
                    for tc in getattr(m, "tool_calls", None) or ():
                        if isinstance(tc, dict) and tc.get("id") and tc.get("name"):
                            names[tc["id"]] = tc["name"]
                    tcid, name = getattr(m, "tool_call_id", None), getattr(m, "name", None)
                    if getattr(m, "type", None) == "tool" and tcid and name:
                        names.setdefault(tcid, name)
            except Exception:  # noqa: BLE001  # pragma: no cover - best-effort, never fatal
                pass
        cache["names"] = names
    return cache["names"].get(tool_call_id, "tool")


def _supports_agui_resume(agent) -> bool:
    """True when the installed AG-UI stack honors the standard ``RunAgentInput.resume[]``.

    Needs BOTH halves: the protocol's ``RunAgentInput`` must carry a ``resume`` field
    (ag-ui-protocol with ``ResumeEntry``) AND the adapter must read it —
    ``ag-ui-langgraph`` >= 0.0.43 converts it via ``_build_command_from_agui_resume``.
    An older adapter would silently ignore ``input.resume`` and drop the decision, so
    it keeps the legacy ``forwarded_props.command.resume`` wire (which it never
    deprecated). A test double without the hook likewise stays on the legacy wire.
    """
    try:
        from ag_ui.core.types import RunAgentInput
    except ImportError:  # pragma: no cover - only without the extra
        return False
    return "resume" in getattr(RunAgentInput, "model_fields", {}) and callable(
        getattr(agent, "_build_command_from_agui_resume", None)
    )


def _keyed_answers(resume, pending) -> dict | None:
    """``resume`` when it is a map keyed by pending interrupt ids, else ``None`` (gh #278).

    With several approvals pending (parallel branches), each is answered by its id:
    ``resume={interrupt_id: answer, ...}``, the ids being the ``interrupt_id`` of the
    ``interrupt`` frames. A partial map answers only those; the rest stay pending.
    """
    ids = {getattr(p, "id", None) for p in pending} - {None}
    if (
        isinstance(resume, dict)
        and resume
        and ids
        and all(isinstance(k, str) and k in ids for k in resume)
    ):
        return resume
    return None


async def _check_resume(agent, thread_id, resume, *, validate: bool = True) -> list:
    """Check a resume against the thread's pending approval, then unstick the thread.

    Returns the thread's pending ``Interrupt`` objects, read before anything changes.

    - **Validation:** when exactly one interrupt is pending and it is a
      HumanInTheLoopMiddleware request, ``resume`` must be an answer the middleware
      accepts (:func:`~langstage_core.resume.decision_problems`). With several pending
      (parallel branches), ``resume`` must be keyed by interrupt id and each answer is
      checked against its own request; an un-keyed answer is refused (gh #278). Otherwise
      :class:`~langstage_core.resume.InvalidDecisionError` is raised and nothing is
      sent or saved. A refused answer that reached the graph used to stay on the
      thread and be replayed on every later resume, so the approval could never be
      answered again (gh #227, cli #195).
    - **Recovery:** a thread already stuck that way (an interrupted task that failed
      on its last answer, e.g. under an older version) gets an empty state update,
      which drops the stale answer; the paused step runs again and takes this one.

    - **Nothing to resume:** a thread with no pending interrupt raises
      :class:`~langstage_core.resume.NothingToResumeError` (gh #266), whether or not it
      has a next step: after an errored turn ``next`` is the failed node, and resuming
      dropped the answer and ran that node again (gh #272). Retrying an errored turn is
      ``continue_run=True``.

    Best-effort like :func:`_pending_interrupts`: an agent without a ``.graph``, a
    graph without a checkpointer, or a failed read checks nothing.
    """
    graph = getattr(agent, "graph", None)
    aget_state = getattr(graph, "aget_state", None)
    if aget_state is None:
        return []
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state = await aget_state(config)
    except Exception:  # noqa: BLE001  # pragma: no cover - best-effort, never fatal
        return []
    tasks = getattr(state, "tasks", None) or ()
    pending = [i for t in tasks for i in (getattr(t, "interrupts", None) or ())]
    if not pending:
        # Nothing is paused: the approval was already answered (a double click, a
        # second tab, a retry), the thread is unknown (a restart dropped the in-memory
        # checkpoint), or its last run errored. Resuming would be a blank turn, run the
        # graph from START with no prompt (gh #266), or drop the answer and re-run the
        # failed node (gh #272), each reported as "complete".
        from ..resume import NothingToResumeError

        raise NothingToResumeError(
            f"nothing to resume: thread {thread_id!r} is not paused on an interrupt "
            "(it may already have been answered, or the server restarted). "
            "Send a new message instead."
        )
    if validate:
        from ..resume import InvalidDecisionError, decision_problems

        keyed = _keyed_answers(resume, pending)
        if keyed is not None:
            # Each answer is checked against its own approval (gh #278).
            values = {getattr(p, "id", None): getattr(p, "value", None) for p in pending}
            problems = [
                f"{iid}: {problem}" if len(pending) > 1 else problem
                for iid, answer in keyed.items()
                for problem in decision_problems(answer, values.get(iid))
            ]
        elif len(pending) == 1:
            problems = decision_problems(resume, getattr(pending[0], "value", None))
        else:
            # LangGraph can't tell which approval an un-keyed answer is for; it raised
            # "you must specify the interrupt id" and a TaskRunner task went to
            # `failed` (gh #278). Refuse it up front and name the ids to answer.
            ids = ", ".join(repr(getattr(p, "id", None)) for p in pending)
            raise InvalidDecisionError(
                f"thread {thread_id!r} is waiting on {len(pending)} approvals ({ids}); "
                "answer each one by its interrupt id: resume={interrupt_id: answer, ...}. "
                "Nothing was sent."
            )
        if problems:
            raise InvalidDecisionError(
                "; ".join(problems) + ". Nothing was sent; answer the approval again."
            )
    stuck = any(getattr(t, "interrupts", None) and getattr(t, "error", None) for t in tasks)
    if stuck and callable(getattr(graph, "aupdate_state", None)):
        try:
            await graph.aupdate_state(config, None)
        except Exception:  # noqa: BLE001  # pragma: no cover - leave the thread as it is
            pass
    return pending


def _served_resume(input_data) -> tuple:
    """``(has_resume, payload, single)`` for a served ``RunAgentInput`` (gh #227).

    The payload rides ``resume[]`` (one resolved entry is the plain answer the adapter
    hands the graph) or the legacy ``forwarded_props.command.resume``, whose string
    form the adapter JSON-decodes. ``single`` is False when several entries, or a
    cancelled one, make the graph's value something other than that payload.
    """
    import json

    entries = list(getattr(input_data, "resume", None) or ())
    if entries:
        if len(entries) == 1 and getattr(entries[0], "status", None) == "resolved":
            return True, getattr(entries[0], "payload", None), True
        return True, None, False
    command = (getattr(input_data, "forwarded_props", None) or {}).get("command")
    if isinstance(command, dict) and command.get("resume") is not None:
        payload = command["resume"]
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                pass
        return True, payload, True
    return False, None, False


async def _resume_input_fields(agent, thread_id, resume) -> dict:
    """The ``RunAgentInput`` kwargs that carry ``resume`` to the adapter (gh #144).

    Every resume used to ride ``forwarded_props.command.resume``, which
    ``ag-ui-langgraph`` >= 0.0.43 deprecates — it logs ``forwardedProps.command.resume
    is deprecated …`` (plus ``failed to parse legacy resume_input as JSON …`` for a
    plain-string answer) on EVERY documented resume, straight into the surfaces'
    user-visible output (cli #126/#137, vscode #103), and the legacy reader is slated
    for removal. On an adapter that supports it, the resume now rides the standard
    ``RunAgentInput.resume = [ResumeEntry(interrupt_id, "resolved", payload)]`` for the
    thread's pending interrupt; the adapter turns a single resolved entry into exactly
    the ``Command(resume=payload)`` the legacy wire built, so the graph sees the same
    value.

    The public ``resume=`` API is unchanged (raw payload or a ``create_resume_input``
    ``Command``, gh #82). The legacy wire also JSON-decoded a string payload; that is
    preserved here (a non-JSON string stays a string) so a ``'{"x": 1}'`` answer still
    arrives as a dict — just without the warning.

    Falls back to the legacy wire — unchanged behavior — when the stack predates
    ``resume[]``, or the thread has zero or several pending interrupts (a single
    ``ResumeEntry`` can only answer one; the adapter's multi-entry form is a sentinel
    map a plain ``interrupt()`` wouldn't understand).
    """
    if resume is None:
        return {"forwarded_props": {}}
    # Refuse an answer the pending approval would reject, and clear a refused one an
    # earlier resume left on the thread (gh #227). ``pending`` is read before clearing,
    # so the resume below still rides resume[] keyed by that interrupt.
    pending = await _check_resume(agent, thread_id, resume)
    keyed = _keyed_answers(resume, pending)
    if keyed is not None:
        return _keyed_resume_fields(agent, keyed, pending)
    if len(pending) == 1:
        resume = _plain_answer(resume, getattr(pending[0], "value", None))
    if isinstance(resume, dict) and isinstance(resume.get("decisions"), list):
        # One decision vocabulary (vscode #114 / #117, see langstage_core.resume): when
        # the thread is paused on a HumanInTheLoopMiddleware request (an
        # ``action_requests`` payload), a legacy alias (accept / ignore / response) is
        # rewritten to the canonical verb the middleware reads; it would otherwise
        # raise on it. Any other interrupt (a legacy HumanInterrupt list, a custom
        # ``interrupt(...)``) gets the payload verbatim: that graph reads its own words.
        from ..resume import canonicalize_resume, is_hitl_request_value

        if pending and all(is_hitl_request_value(getattr(p, "value", None)) for p in pending):
            resume = canonicalize_resume(resume)
    if _supports_agui_resume(agent):
        interrupt_id = getattr(pending[0], "id", None) if len(pending) == 1 else None
        if interrupt_id:
            from ag_ui.core.types import ResumeEntry

            payload = resume
            if isinstance(payload, str):
                import json

                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    pass  # a plain-text answer stays a string, as before
            return {
                "forwarded_props": {},
                "resume": [ResumeEntry(interrupt_id=interrupt_id, status="resolved", payload=payload)],
            }
    if isinstance(resume, str):
        import json

        # The legacy reader json.loads() a string payload and logs "failed to parse
        # resume_input as JSON" for plain text (cli #103/#137). Pre-encode a non-JSON
        # string so its json.loads() round-trips to the very same string — same value
        # reaches the graph, no warning. A valid-JSON string is left to decode as before.
        try:
            json.loads(resume)
        except json.JSONDecodeError:
            resume = json.dumps(resume)
    return {"forwarded_props": {"command": {"resume": resume}}}


def _plain_answer(resume, value):
    """``resume`` in the form ``interrupt(value)`` reads (gh langstage #276).

    A person's text is JSON-encoded here because the callers decode a string payload:
    a typed ``94110`` must arrive as that text, not a number. An answer the graph reads
    as a decision list goes on as a plain dict.
    """
    import json

    from ..resume import ReviewAnswer, answer_value

    answer = answer_value(resume, value)
    if isinstance(resume, ReviewAnswer) and answer is not resume:
        resume.sent_plain = True
        if isinstance(answer, str):
            return json.dumps(answer)
    return dict(answer) if isinstance(answer, ReviewAnswer) else answer


def _keyed_resume_fields(agent, keyed: dict, pending) -> dict:
    """``RunAgentInput`` kwargs for answers keyed by interrupt id (gh #278).

    Each answer gets the same treatment a single one does (legacy aliases rewritten
    for a HumanInTheLoopMiddleware request, a JSON string decoded). It rides one
    ``ResumeEntry`` per id, which :func:`build_agent`'s agent turns into LangGraph's
    ``Command(resume={interrupt_id: payload})``; any other agent gets that map on the
    legacy wire, which LangGraph reads the same way.
    """
    import json

    from ..resume import canonicalize_resume, is_hitl_request_value

    values = {getattr(p, "id", None): getattr(p, "value", None) for p in pending}
    answers = {}
    for iid, answer in keyed.items():
        answer = _plain_answer(answer, values.get(iid))
        if (
            isinstance(answer, dict)
            and isinstance(answer.get("decisions"), list)
            and is_hitl_request_value(values.get(iid))
        ):
            answer = canonicalize_resume(answer)
        if isinstance(answer, str):
            try:
                answer = json.loads(answer)
            except json.JSONDecodeError:
                pass  # a plain-text answer stays a string
        answers[iid] = answer
    if _supports_agui_resume(agent) and (
        len(answers) == 1 and len(values) == 1 or getattr(agent, "_langstage_resume_map", False)
    ):
        from ag_ui.core.types import ResumeEntry

        return {
            "forwarded_props": {},
            "resume": [
                ResumeEntry(interrupt_id=iid, status="resolved", payload=answer)
                for iid, answer in answers.items()
            ],
        }
    return {"forwarded_props": {"command": {"resume": answers}}}


def _interrupt_raw_value(ev, pending_by_id):
    """The ORIGINAL (un-sanitized) value of the interrupt an ``on_interrupt`` event
    reports, looked up by id in the thread's pending interrupts; ``None`` if unknown.

    ``ag-ui-langgraph`` >= 0.0.43 serializes the event value with ``make_json_safe``,
    which drops every dict key named ``config`` at any depth — so a standard
    HumanInterrupt's ``config`` (its ``allow_*`` flags) never reaches us, and
    ``allowed_decisions`` fell back to all four verbs for every interrupt, even an
    approve-only one (gh langstage-vscode #114). The checkpoint still holds the real
    value, so the decision set is derived from it.
    """
    raw = getattr(ev, "raw_event", None)
    iid = raw.get("id") if isinstance(raw, dict) else getattr(raw, "id", None)
    if iid is None:
        # Nothing to match on: only safe when exactly one interrupt is pending.
        if len(pending_by_id) == 1:
            return next(iter(pending_by_id.values()))
        return None
    return pending_by_id.get(iid)


async def _decode_interrupt(ev, agent, thread_id, cache: dict):
    """``(action_requests, review_configs, allowed_decisions, hitl, interrupt_id)`` for an
    ``on_interrupt`` event — the one decoder both ``iter_*`` wires share.

    ``hitl`` is True only when the source value is a HumanInTheLoopMiddleware request
    (the ``HITLRequest`` shape: ``action_requests`` and ``review_configs`` lists, each
    action named; gh #262). Every frame is normalized into that shape, so
    the frame alone can't tell a legacy ``HumanInterrupt`` list or a custom
    ``interrupt(...)`` apart from a middleware request; ``decision_problems`` reads
    this flag to check only what the middleware itself checks (gh #257).

    ``action_requests`` / ``review_configs`` come from the event's JSON-safe value (what
    a surface can serialize). ``allowed_decisions`` is re-derived from the checkpoint's
    original value when available, because the adapter strips a HumanInterrupt's
    ``config`` from the event (gh langstage-vscode #114). ``cache`` holds the pending
    interrupts across the run's events so the checkpoint is read once per run.
    """
    import json

    payload = getattr(ev, "value", None)
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            # A non-JSON string is the canonical `interrupt("Approve X?")` HITL form —
            # keep it as the string so _normalize_interrupt surfaces it as a single
            # action request, instead of dropping it to `{}` (which rendered "(no
            # action details provided)" and asked the human to approve blind). (cli #95)
            pass
    action_requests, review_configs, decisions = _normalize_interrupt(payload)
    if "pending" not in cache:
        cache["pending"] = {
            getattr(i, "id", None): getattr(i, "value", None)
            for i in await _pending_interrupts(agent, thread_id)
        }
    raw_value = _interrupt_raw_value(ev, cache["pending"])
    raw = getattr(ev, "raw_event", None)
    interrupt_id = raw.get("id") if isinstance(raw, dict) else getattr(raw, "id", None)
    if interrupt_id is None and len(cache["pending"]) == 1:
        interrupt_id = next(iter(cache["pending"]))
    if raw_value is not None:
        decisions = _normalize_interrupt(raw_value)[2]
    from ..resume import is_hitl_request_value

    source = raw_value if raw_value is not None else payload
    hitl = is_hitl_request_value(source)
    return action_requests, review_configs, decisions, hitl, interrupt_id


async def _dropped_marker(agent, thread_id, message, resume, continue_run) -> dict:
    """``{"message_dropped": True}`` when this turn's message won't reach the thread.

    A plain message sent while the thread is paused on an approval is not added to
    the thread: the adapter raises the pending interrupt again instead (gh #276). The
    ``interrupt`` frames and the terminal ``complete`` carry this marker so a caller
    can tell "your message was not sent; answer the approval first" from "the agent
    took your message and paused again". Empty otherwise, so frames are unchanged.
    """
    if resume is not None or continue_run or not (message or "").strip():
        return {}
    return {"message_dropped": True} if await _pending_interrupts(agent, thread_id) else {}


def _terminal_outcome(*, saw_interrupt: bool, saw_error: bool) -> str:
    """The single source of truth for a turn's typed terminal outcome (gh #110).

    Given whether the turn saw an ``error`` frame and/or a pending ``interrupt``
    frame by the time it terminated, return the outcome string the whole family
    agrees on:

    - ``"error"`` if an ``error`` frame fired — it wins even over a pending
      interrupt, because a turn that errors after pausing did **not** pause
      cleanly;
    - else ``"interrupted"`` if a ``complete`` frame arrived while an
      ``interrupt`` was pending (a HITL turn waiting on a decision);
    - else ``"complete"``.

    This is exactly the rule ``SessionAdapter._produce`` used to inline over the
    ``iter_event_frames`` stream (``adapters/session.py``) and that
    ``collect_event_frames`` / ``collect_chunk_frames`` — and every hand-rolled
    accumulator the issue counted (four in one session) — would otherwise
    re-implement and drift on. ``_produce`` and both collectors now call this, so
    the ``complete`` / ``interrupted`` / ``error`` state machine lives in one
    tested place. (``verify()``'s simpler pass/fail ``ok`` derives from it too;
    ``"cancelled"`` is orthogonal — a transport concern ``_produce`` sets on
    ``asyncio.CancelledError``, not part of this frame-driven rule.)
    """
    if saw_error:
        return "error"
    if saw_interrupt:
        return "interrupted"
    return "complete"


def _debug_enabled() -> bool:
    """The resolved ``debug`` setting; never raises (it runs while reporting an error)."""
    try:
        from ..host import HostConfig

        return bool(HostConfig.resolve().debug)
    except Exception:  # noqa: BLE001 - a config problem must not mask the agent's error
        import os

        return os.getenv("LANGSTAGE_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


def _debug_traceback_extra() -> dict:
    """When ``LANGSTAGE_DEBUG`` is enabled, carry the active exception's traceback in the
    terminal ``error`` frame so a surface's ``--traceback`` / debug mode can show WHERE the
    agent crashed, not just ``Type: message`` (gh langstage-vscode #83). Off by default —
    the frame is byte-identical unless debug is explicitly on, so normal output stays clean.

    "Enabled" is the RESOLVED ``debug`` (``HostConfig``: ``LANGSTAGE_DEBUG``, legacy
    ``DEEPAGENT_DEBUG``, or ``debug = true`` in ``langstage.toml``), not a raw read of
    the canonical env var — which silently ignored two of the three advertised ways to
    turn it on (gh #137). Resolved per call (only on the error path, so it's cheap) so a
    surface that sets ``LANGSTAGE_DEBUG`` at runtime (e.g. a ``--traceback`` flag) is
    still honored.
    """
    if _debug_enabled():
        import traceback

        tb = traceback.format_exc()
        if tb and tb.strip() != "NoneType: None":
            return {"traceback": tb}
    return {}


@one_turn(lambda message: {"type": "error", "error": message})
async def iter_event_frames(
    agent: Any,
    message: str,
    thread_id: str,
    *,
    resume: Any = None,
    max_result_len: int = 500,
    extractors: Any = (),
    state: Any = None,
    continue_run: bool = False,
    _gate: TurnGate,
):
    """Drive an ``ag-ui-langgraph`` agent in-process and yield ``event_to_dict``-
    shaped frames — the SAME wire vocabulary ``StreamParser`` + ``event_to_dict``
    emit (``content`` / ``tool_start`` / ``tool_end`` / ``interrupt`` /
    ``complete`` / ``error``), sourced from AG-UI events instead.

    This is the retirement path for surfaces on the ``event_to_dict`` wire (the
    vscode sidecar and the web ``SessionAdapter``): swap ``StreamParser`` for the
    in-process AG-UI adapter without changing what the client renders.

    Frame keys beyond the original vocabulary are additive: ``content`` frames carry
    ``message_id`` (a change of id is a message boundary), ``tool_end`` carries a real
    ``duration_ms`` when the tool ran through LangChain's tool runtime, and the terminal
    ``complete`` frame carries ``outcome`` (``"complete"`` / ``"interrupted"``). An
    ``error`` frame is terminal. A ``progress`` frame (``name`` / ``data`` / ``text`` /
    ``node``) is an update the agent sent about its own work, with LangGraph's
    ``get_stream_writer()`` or ``(a)dispatch_custom_event`` (gh #282): ``data`` as sent,
    ``text`` one line to show. A finished (non-token-streamed) message is emitted when
    its node finishes, text before its own tool calls (see :class:`_TurnStream`).

    ``agent`` is an already-built ``LangGraphAgent`` (see :func:`build_agent`).
    ``resume`` (a decision answering an interrupt) rides the standard
    ``RunAgentInput.resume[]`` -> LangGraph ``Command(resume=...)`` (gh #144; the legacy
    ``forwarded_props.command.resume`` only as a fallback — see
    :func:`_resume_input_fields`).

    ``extractors`` is an optional iterable of :class:`~langstage_core.extractors.base.ToolExtractor`
    (``tool_name`` / ``extracted_type`` / ``extract(content)``). After each tool
    result, the matching extractor (by tool name) runs; a non-None return emits an
    ``extraction`` frame identical to ``event_to_dict(ToolExtractedEvent)`` — the
    AG-UI home for domain callouts (e.g. hermes' skill/memory events). An extractor
    whose ``tool_name`` is the ``"*"`` sentinel (e.g.
    :class:`~langstage_core.GenericToolExtractor`) is used as the *fallback* for any
    tool without a specific extractor, so a generic tool-callout card can render
    without per-tool knowledge (gh #90).

    ``continue_run=True`` (``message`` and ``resume`` are ignored) continues a run that
    stopped partway, for example on an exception or a cancel: the graph gets no new
    input and resumes at the thread's last checkpoint, so finished nodes don't run
    again and no user message is added (gh #249). It needs an agent built by
    :func:`build_agent`; a thread paused on an interrupt re-raises that interrupt.
    """
    try:
        from ag_ui.core.types import RunAgentInput, UserMessage
    except ImportError as e:  # pragma: no cover - only without the extra
        raise RuntimeError(_IMPORT_HINT) from e
    import json
    import uuid

    # Dispatch extractors by tool name. An extractor whose tool_name is the "*"
    # sentinel (GenericToolExtractor) is the fallback, applied to any tool without a
    # dedicated extractor — otherwise "*" is just a dict key no real tool matches, so
    # the documented public fallback is dead code on the 1.0 wire (gh #90).
    extractors = _normalize_extractors(extractors)  # None / a single extractor (gh #178)
    by_tool = {e.tool_name: e for e in extractors if getattr(e, "tool_name", None) != "*"}
    default_extractor = next(
        (e for e in extractors if getattr(e, "tool_name", None) == "*"), None
    )
    # Offered a tool with no extractor of its own, before the "*" fallback (langstage#260).
    shape_extractors = [e for e in extractors if getattr(e, "match_by_shape", False)
                        and getattr(e, "tool_name", None) != "*"]
    resume = _unwrap_resume(resume)  # accept create_resume_input()'s Command too (gh #82)
    interrupt_cache: dict = {}  # pending interrupts, read once per run (vscode #114)
    name_cache: dict = {}  # names of calls started in an earlier turn (gh #215)

    streamed_text = False
    # Message ids already emitted token-by-token (from TextMessageContentEvent), so
    # the final snapshot can emit the assistant messages it did NOT stream without
    # duplicating the streamed ones. A mixed turn — an earlier node streams, a later
    # node returns a finished AIMessage — otherwise dropped the finished message,
    # because the whole snapshot was suppressed once anything streamed (gh #89).
    streamed_ids: set[str] = set()
    tool_args: dict[str, str] = {}
    tool_names: dict[str, str] = {}
    # Tool results already emitted via the streaming ToolCallResultEvent, so the
    # final snapshot re-emits only the results a non-streaming turn never streamed
    # (gh #91), the tool-frame counterpart of streamed_ids.
    streamed_result_ids: set[str] = set()
    # The langgraph node currently executing, from StepStartedEvent — so a
    # multi-node graph's frames carry the real node instead of a fixed "agent",
    # letting renderers separate one node's output from the next (gh #43).
    current_node = "agent"
    step_nodes: list[str] = []
    # Tool error status (gh #55) + duration (gh langstage#160), from the adapter's
    # on_tool_start / on_tool_end / on_tool_error RawEvents — shared with the chunk wire.
    tools = _ToolTracker()
    # An `interrupt` frame went out: the terminal `complete` then says so (gh #152).
    saw_interrupt = False
    dropped: dict = {}
    gate = _gate  # one turn at a time per thread (gh #281)

    try:
        # Accept a bare compiled graph, not just a prebuilt LangGraphAgent (gh #117):
        # anything that already exposes ``.run`` — a LangGraphAgent, or a test double —
        # is driven directly; a raw ``CompiledStateGraph`` / spec string (no ``.run``) is
        # auto-wrapped via build_agent, so ``iter_event_frames(compiled_graph, ...)``
        # streams — matching the collectors and the README's "Stream any CompiledGraph"
        # claim — instead of surfacing a cryptic ``'CompiledStateGraph' object has no
        # attribute 'run'`` error frame. A genuinely bad input makes build_agent raise a
        # clean TypeError -> a terminal ``error`` frame via the except below, never a
        # leaked AttributeError.
        agent = agent if hasattr(agent, "run") else build_agent(agent)
        # Clone per run: a LangGraphAgent keeps per-run state on the instance
        # (active_run), so two concurrent turns on one shared build_agent() agent —
        # the README's "build once, reuse per session" pattern — corrupted each other
        # (TypeError mid-stream). clone() keeps the graph + checkpointer (thread
        # state) but isolates the run, like build_app / SessionAdapter. (gh #165)
        agent = agent.clone() if hasattr(agent, "clone") else agent
        if continue_run:
            # Read by LangStageGraphAgent.get_stream_kwargs: stream with no input.
            agent._langstage_continue = True
            resume = None
        await gate.enter(agent, thread_id, resuming=resume is not None)
        # Built after the agent: the resume rides RunAgentInput.resume[] keyed by the
        # thread's pending interrupt id, read from the agent's checkpoint (gh #144).
        run_input = RunAgentInput(
            thread_id=thread_id,
            run_id=str(uuid.uuid4()),
            state=dict(state or {}),
            messages=(
                [] if continue_run
                else [UserMessage(id=str(uuid.uuid4()), role="user", content=message)]
            ),
            tools=[],
            context=[],
            **await _resume_input_fields(agent, thread_id, resume),
        )
        dropped = await _dropped_marker(agent, thread_id, message, resume, continue_run)
        # _TurnStream surfaces finished (non-token-streamed) messages as real AG-UI
        # events at the step that produced them — in message order, before a later
        # node can error — shared with iter_chunk_frames and the served endpoint
        # (gh #140, langstage-cli #119, langstage-vscode #105/#108).
        stream = _TurnStream(agent, run_input)
        async for ev in one_message_at_a_time(
            stream.events(), stream.ids_of, lambda: stream.running
        ):  # gh #295
            t = type(ev).__name__
            if t == "StepStartedEvent":
                step = getattr(ev, "step_name", None)
                if step:
                    current_node = step
                    step_nodes.append(step)
            elif t == "RawEvent":
                tools.on_raw(getattr(ev, "event", None) or {})
            elif t == "TextMessageContentEvent":
                streamed_text = True
                mid = getattr(ev, "message_id", None)
                if mid is not None:
                    streamed_ids.add(mid)
                # message_id: the AIMessage this delta belongs to. A change of id between
                # two content frames is a message boundary, e.g. two nodes' finished
                # replies, which consumers join with a paragraph break instead of gluing
                # them into one line (gh langstage-vscode #108).
                # node: the node that PRODUCED the message, which a late checkpoint
                # write can separate from the current step (gh #188).
                yield {"type": "content", "content": ev.delta, "role": "assistant",
                       "node": stream.node_of_message(mid, current_node), "message_id": mid}
            elif t in ("ReasoningMessageContentEvent", "ThinkingTextMessageContentEvent"):
                # Reasoning-model chain-of-thought (Anthropic extended thinking, o-series,
                # DeepSeek R1, Qwen, xAI, ...). Surface it as the advertised `reasoning`
                # frame so renderers can show/collapse the thinking separately from the
                # answer, instead of dropping it. Does NOT set streamed_text — reasoning
                # isn't the answer, so a reasoning-only turn still falls back to the final
                # snapshot for the reply. (gh #71)
                delta = getattr(ev, "delta", "")
                if delta:
                    # node: for a finished message's reasoning, the node that made the
                    # message, as for its content (gh #188, #245).
                    yield {"type": "reasoning", "content": delta,
                           "node": stream.node_of_reasoning(
                               getattr(ev, "message_id", None), current_node)}
            elif t == "ToolCallStartEvent":
                tool_names[ev.tool_call_id] = ev.tool_call_name
                tool_args[ev.tool_call_id] = ""
            elif t == "ToolCallArgsEvent":
                tool_args[ev.tool_call_id] = tool_args.get(ev.tool_call_id, "") + ev.delta
            elif t == "ToolCallEndEvent":
                raw = tool_args.pop(ev.tool_call_id, "")
                try:
                    args = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    args = {"_raw": raw}
                yield {
                    "type": "tool_start",
                    "id": ev.tool_call_id,
                    "name": tool_names.get(ev.tool_call_id, "tool"),
                    "args": args,
                    "node": stream.node_of_call(ev.tool_call_id, current_node),
                }
            elif t == "ToolCallResultEvent":
                streamed_result_ids.add(ev.tool_call_id)
                result = _truncate_result(str(getattr(ev, "content", "")), max_result_len)
                name = tool_names.get(ev.tool_call_id) or await _checkpoint_tool_name(
                    agent, thread_id, ev.tool_call_id, name_cache)
                is_error, duration_ms = tools.result(
                    ev.tool_call_id, name, ev.tool_call_id in stream.errored_result_ids
                )
                yield {
                    "type": "tool_end",
                    "id": ev.tool_call_id,
                    "name": name,
                    "result": result,
                    "status": "error" if is_error else "success",
                    "error_message": result if is_error else None,
                    "duration_ms": duration_ms,
                }
                # No extraction for a FAILED tool: the extractor would build a
                # success-shaped card out of the framework's error string, contradicting
                # the tool_end that just said status="error" (gh #177).
                extractor, data = (None, None) if is_error else _run_extractor(
                    name, getattr(ev, "content", ""), result, tools.artifact(ev.tool_call_id),
                    by_tool, default_extractor, shape_extractors)
                if data is not None:
                    yield {
                        "type": "extraction",
                        "tool_name": name,
                        "extracted_type": extractor.extracted_type,
                        "data": data,
                    }
            elif t == "CustomEvent" and getattr(ev, "name", None) == "on_interrupt":
                # Shared decoder: a string payload stays a single action request
                # (cli #95), the HumanInterrupt list is unwrapped (vscode #40), and
                # allowed_decisions honors the interrupt's own config (vscode #114).
                action_requests, review_configs, decisions, hitl, interrupt_id = await _decode_interrupt(
                    ev, agent, thread_id, interrupt_cache
                )
                saw_interrupt = True
                gate.release()  # paused: the consumer may answer from this frame on
                yield {
                    "type": "interrupt",
                    "action_requests": action_requests,
                    "review_configs": review_configs,
                    "allowed_decisions": decisions,
                    "hitl": hitl,
                    # Answer this approval by id when several are pending (gh #278).
                    "interrupt_id": interrupt_id,
                    **dropped,
                }
            elif t == "CustomEvent":
                # What the agent says it is doing, from get_stream_writer() or
                # (a)dispatch_custom_event (gh #282).
                fields = progress_fields(ev, current_node)
                if fields is not None:
                    yield {"type": "progress", **fields}
            elif t == "MessagesSnapshotEvent" and not stream.running:
                # The final snapshot carries every message the turn produced. Emit the
                # ones NOT already streamed — content, tool calls, AND tool results —
                # via the shared _snapshot_items walk, so a non-streaming turn renders
                # its tool call/result and a tool-call-only AIMessage isn't dropped
                # (gh #91), while a mixed turn still emits a later node's finished
                # AIMessage (gh #89) and a fully-streamed turn double-renders nothing.
                # full_text_by_id restores multi-text-block assistant content that the
                # ag-ui snapshot flattens to its first block (gh langstage-vscode #75).
                full_text_by_id = await _full_text_by_id(agent, thread_id)
                for item in _snapshot_items(
                    # Only this run's messages: a resumed turn already sent what it
                    # said before the pause.
                    stream.this_turn(ev.messages),
                    # | stream.text_ids: the other ids a streamed message's model
                    # call used, which the snapshot may carry instead (gh #242).
                    streamed_ids=streamed_ids | stream.text_ids,
                    tool_names=tool_names,
                    streamed_result_ids=streamed_result_ids,
                    step_nodes=step_nodes,
                    current_node=current_node,
                    full_text_by_id=full_text_by_id,
                    reasoned_ids=stream.reasoned_ids,
                    sent_reasoning_ids=stream.reasoning_event_ids,
                ):
                    if item["kind"] == "reasoning":
                        # Reasoning the checkpoint walk could not send (an agent with
                        # no readable checkpoint): the snapshot is its only source.
                        yield {"type": "reasoning", "content": item["text"],
                               "node": stream.node_of_message(item["message_id"], item["node"])}
                    elif item["kind"] == "content":
                        yield {"type": "content", "content": item["text"],
                               "role": "assistant",
                               "node": stream.node_of_message(item["id"], item["node"]),
                               "message_id": item["id"]}
                    elif item["kind"] == "tool_call":
                        # A snapshot tool call reconstructs the streaming tool_start;
                        # its result arrives as a separate tool message -> tool_end below.
                        yield {"type": "tool_start", "id": item["id"], "name": item["name"],
                               "args": item["args"],
                               "node": stream.node_of_call(item["id"], current_node)}
                    elif item["kind"] == "tool_result":
                        result = _truncate_result(str(item["raw"]), max_result_len)
                        is_error, duration_ms = tools.result(item["id"], item["name"], item["error"])
                        yield {"type": "tool_end", "id": item["id"], "name": item["name"],
                               "result": result, "status": "error" if is_error else "success",
                               "error_message": result if is_error else None,
                               "duration_ms": duration_ms}
                        extractor, data = (None, None) if is_error else _run_extractor(
                            item["name"], str(item["raw"]), result, tools.artifact(item["id"]),
                            by_tool, default_extractor, shape_extractors)
                        if data is not None:
                            yield {"type": "extraction", "tool_name": item["name"],
                                   "extracted_type": extractor.extracted_type, "data": data}
            elif t == "RunErrorEvent":
                gate.release()
                yield {"type": "error", "error": _hinted(getattr(ev, "message", "unknown error"))}
                return

    except Exception as exc:  # noqa: BLE001 — a node/graph exception during streaming surfaces
        # as the documented terminal `error` frame instead of propagating out of the iterator
        # and crashing the consumer's `async for` (gh #93). Same treatment build_app.gen() and
        # SessionAdapter already apply; the bare upstream adapter lets node exceptions propagate.
        gate.release()
        yield {"type": "error", "error": describe_error(exc) + plain_answer_hint(exc, resume),
               **_debug_traceback_extra()}
        return
    else:
        gate.release()
    finally:
        gate.release(abandoned=True)  # cancelled, or the consumer stopped reading early

    # The terminal frame names the outcome, so a paused HITL turn is distinguishable
    # from a normal finish without replaying the stream: "interrupted" when an
    # `interrupt` frame went out, else "complete". Additive — `type` is unchanged, and an
    # error turn still ends with its `error` frame and no `complete` (gh #152).
    yield {"type": "complete",
           "outcome": _terminal_outcome(saw_interrupt=saw_interrupt, saw_error=False),
           **dropped}


@one_turn(lambda message: {"status": "error", "error": message})
async def iter_chunk_frames(
    agent: Any,
    message: str,
    thread_id: str,
    *,
    resume: Any = None,
    max_result_len: int = 500,
    extractors: Any = (),
    state: Any = None,
    _gate: TurnGate,
):
    """Drive an ``ag-ui-langgraph`` agent in-process and yield ``status``-keyed
    chunk-dict frames. A ``streaming`` chunk carries exactly ONE payload key — branch on
    it, never assume ``chunk`` (gh #169):

    - ``{"status": "streaming", "chunk": str, "node", "message_id"}`` — assistant text;
      a change of ``message_id`` is a message boundary;
    - ``{"status": "streaming", "reasoning": str, "node"}`` — reasoning deltas;
    - ``{"status": "streaming", "tool_calls": [{"name", "args", "id"}]}``;
    - ``{"status": "streaming", "tool_result": str, "id", "name", "tool_status",
      "duration_ms"}`` — ``tool_status`` is ``"success"`` / ``"error"``;
    - ``{"status": "streaming", "extraction": {"tool_name", "extracted_type", "data"}}``
      (successful tool results only);
    - ``{"status": "streaming", "progress": data, "name", "text", "node"}`` — an update
      the agent sent about its own work (gh #282);

    then ``{"status": "interrupt", "interrupt": {...}}``, and exactly one terminal
    frame: ``{"status": "complete", "outcome": "complete" | "interrupted"}`` or
    ``{"status": "error", "error"}`` (nothing follows an error).

    The chunk-dict counterpart of :func:`iter_event_frames`: the render wire the cli and
    Jupyter loops consume. ``resume`` rides ``RunAgentInput.resume[]`` (gh #144); ``state``
    seeds the graph input (for agents whose input carries more than ``messages``).

    ``max_result_len`` caps each ``tool_result`` chunk exactly as it caps
    :func:`iter_event_frames`' ``tool_end`` frame — same default (500), same
    ``…(truncated)`` marker, one shared :func:`_truncate_result`. Before gh #102 this
    mapping had no such parameter and emitted the full result, so a tool returning a
    large blob (a file read, a search dump) flooded the terminal/notebook with no way
    to bound it — on the very wire the README assigns to the CLI and Jupyter surfaces.

    ``extractors`` is the same optional iterable of
    :class:`~langstage_core.extractors.base.ToolExtractor` that :func:`iter_event_frames`
    accepts — the README advertises it for *both* ``iter_*`` mappings, and the CLI/Jupyter
    surfaces are on this wire (gh #92). After each tool result the matching extractor (by
    tool name; an extractor whose ``tool_name`` is the ``"*"`` sentinel — e.g.
    :class:`~langstage_core.GenericToolExtractor` — is the fallback for any tool without a
    dedicated one) runs, and a non-None return emits an ``extraction`` chunk
    ``{"status": "streaming", "extraction": {"tool_name", "extracted_type", "data"}}`` — the
    chunk-wire home for the skill/memory/todo callouts the event wire's ``extraction`` frame
    carries.
    """
    try:
        from ag_ui.core.types import RunAgentInput, UserMessage
    except ImportError as e:  # pragma: no cover - only without the extra
        raise RuntimeError(_IMPORT_HINT) from e
    import json
    import uuid

    # Dispatch extractors by tool name, with a "*"-tool_name extractor
    # (GenericToolExtractor) as the fallback — the same scheme iter_event_frames uses,
    # so `extractors=[...]` behaves identically on both `iter_*` mappings (gh #90, #92).
    extractors = _normalize_extractors(extractors)  # None / a single extractor (gh #178)
    by_tool = {e.tool_name: e for e in extractors if getattr(e, "tool_name", None) != "*"}
    default_extractor = next(
        (e for e in extractors if getattr(e, "tool_name", None) == "*"), None
    )
    # Offered a tool with no extractor of its own, before the "*" fallback (langstage#260).
    shape_extractors = [e for e in extractors if getattr(e, "match_by_shape", False)
                        and getattr(e, "tool_name", None) != "*"]
    resume = _unwrap_resume(resume)  # accept create_resume_input()'s Command too (gh #82)
    interrupt_cache: dict = {}  # pending interrupts, read once per run (vscode #114)
    name_cache: dict = {}  # names of calls started in an earlier turn (gh #215)

    streamed_text = False
    # Message ids already streamed token-by-token, so the final snapshot can emit the
    # assistant messages it did NOT stream without duplicating them — the mixed-turn
    # fix (gh #89), see iter_event_frames for the full rationale.
    streamed_ids: set[str] = set()
    tool_buf: dict[str, dict[str, str]] = {}
    # tool_call_id -> tool name, retained past ToolCallEndEvent (which pops tool_buf) so
    # the later ToolCallResultEvent can dispatch the right extractor by name (gh #92).
    tool_names: dict[str, str] = {}
    # Tool results already streamed (ToolCallResultEvent), so the final snapshot
    # re-emits only what a non-streaming turn never streamed (gh #91).
    streamed_result_ids: set[str] = set()
    # The langgraph node currently executing (from StepStartedEvent) so a multi-node
    # graph's chunks carry the real node instead of a fixed "agent" — renderers use
    # it to separate one node's output from the next (gh #43).
    current_node = "agent"
    step_nodes: list[str] = []
    # Tool error status + duration, the same bookkeeping the event wire uses. The chunk
    # wire used to have none, so a failed tool rendered exactly like a success on the
    # CLI/Jupyter wire (gh #168).
    tools = _ToolTracker()
    saw_interrupt = False  # the terminal `complete` names the outcome (gh #152)
    dropped: dict = {}  # gh #276
    gate = _gate  # one turn at a time per thread (gh #281)

    try:
        # Auto-wrap a bare compiled graph, exactly as iter_event_frames does (gh #117):
        # drive anything with ``.run`` directly (a LangGraphAgent or a test double), else
        # build it — so ``iter_chunk_frames(compiled_graph, ...)`` streams instead of a
        # cryptic ``'CompiledStateGraph' object has no attribute 'run'`` error frame; a
        # bad input becomes a clean terminal ``error`` frame via the except below.
        agent = agent if hasattr(agent, "run") else build_agent(agent)
        agent = agent.clone() if hasattr(agent, "clone") else agent  # per-run isolation (gh #165)
        await gate.enter(agent, thread_id, resuming=resume is not None)
        run_input = RunAgentInput(
            thread_id=thread_id,
            run_id=str(uuid.uuid4()),
            state=dict(state or {}),
            messages=[UserMessage(id=str(uuid.uuid4()), role="user", content=message)],
            tools=[],
            context=[],
            **await _resume_input_fields(agent, thread_id, resume),  # gh #144
        )
        dropped = await _dropped_marker(agent, thread_id, message, resume, False)
        # Finished messages surface at the step that produced them (see _TurnStream;
        # gh #140, langstage-cli #119, langstage-vscode #105/#108).
        stream = _TurnStream(agent, run_input)
        async for ev in one_message_at_a_time(
            stream.events(), stream.ids_of, lambda: stream.running
        ):  # gh #295
            t = type(ev).__name__
            if t == "StepStartedEvent":
                step = getattr(ev, "step_name", None)
                if step:
                    current_node = step
                    step_nodes.append(step)
            elif t == "RawEvent":
                tools.on_raw(getattr(ev, "event", None) or {})
            elif t == "TextMessageContentEvent":
                streamed_text = True
                mid = getattr(ev, "message_id", None)
                if mid is not None:
                    streamed_ids.add(mid)
                # message_id marks message boundaries, as on the event wire (vscode #108).
                yield {"status": "streaming", "chunk": ev.delta,
                       "node": stream.node_of_message(mid, current_node), "message_id": mid}
            elif t in ("ReasoningMessageContentEvent", "ThinkingTextMessageContentEvent"):
                # Reasoning-model chain-of-thought on the chunk wire — a distinct
                # `reasoning` key (parallel to `chunk`) so renderers can style/collapse
                # it, rather than dropping it. Not the answer, so no streamed_text. (gh #71)
                delta = getattr(ev, "delta", "")
                if delta:
                    yield {"status": "streaming", "reasoning": delta,
                           "node": stream.node_of_reasoning(
                               getattr(ev, "message_id", None), current_node)}
            elif t == "ToolCallStartEvent":
                tool_buf[ev.tool_call_id] = {"name": ev.tool_call_name, "args": ""}
                tool_names[ev.tool_call_id] = ev.tool_call_name
            elif t == "ToolCallArgsEvent":
                tool_buf.setdefault(ev.tool_call_id, {"name": "tool", "args": ""})["args"] += ev.delta
            elif t == "ToolCallEndEvent":
                tc = tool_buf.pop(ev.tool_call_id, {"name": "tool", "args": ""})
                try:
                    args = json.loads(tc["args"]) if tc["args"] else {}
                except json.JSONDecodeError:
                    args = {"_raw": tc["args"]}
                # `id` carries the tool-call id the event wire's tool_start has always
                # carried, so collect_chunk_frames / `--json` no longer report `id: None`
                # and a tool_result can be correlated to its call (gh #149).
                yield {"status": "streaming",
                       "tool_calls": [{"name": tc["name"], "args": args, "id": ev.tool_call_id}]}
            elif t == "ToolCallResultEvent":
                # Cap the result the way the event wire has always capped its `tool_end`
                # frame (gh #102) — the CLI/Jupyter render loops read this chunk straight
                # to the terminal. A structured extractor below still sees the FULL
                # content (it parses a payload; truncation is a display concern); a
                # display-passthrough one is fed the capped result (gh #106).
                streamed_result_ids.add(ev.tool_call_id)
                result = _truncate_result(getattr(ev, "content", ""), max_result_len)
                name = tool_names.get(ev.tool_call_id) or await _checkpoint_tool_name(
                    agent, thread_id, ev.tool_call_id, name_cache)
                is_error, duration_ms = tools.result(
                    ev.tool_call_id, name, ev.tool_call_id in stream.errored_result_ids
                )
                # `tool_result` stays the (capped) result string; the sibling keys are
                # additive: `tool_status` ("success" | "error") mirrors the event wire's
                # tool_end `status` (gh #168), plus the call `id` / `name` / `duration_ms`.
                yield {"status": "streaming", "tool_result": result, "id": ev.tool_call_id,
                       "name": name, "tool_status": "error" if is_error else "success",
                       "duration_ms": duration_ms}
                # Run the matching extractor over the tool result and, on a non-None
                # return, emit an `extraction` chunk — parity with iter_event_frames'
                # `extraction` frame so the CLI/Jupyter surfaces can render the same
                # skill/memory/todo callouts (gh #92). Never for a failed tool (gh #177).
                extractor, data = (None, None) if is_error else _run_extractor(
                    name, getattr(ev, "content", ""), result, tools.artifact(ev.tool_call_id),
                    by_tool, default_extractor, shape_extractors)
                if data is not None:
                    yield {
                        "status": "streaming",
                        "extraction": {
                            "tool_name": name,
                            "extracted_type": extractor.extracted_type,
                            "data": data,
                        },
                    }
            elif t == "CustomEvent" and getattr(ev, "name", None) == "on_interrupt":
                # Normalize to a dict with action_requests so a chunk-wire consumer
                # (cli: interrupt_data.get("action_requests")) doesn't crash on the
                # standard HumanInterrupt *list* shape and gets a populated request (#40);
                # same shared decoder as the event wire (cli #95, vscode #114).
                action_requests, review_configs, decisions, hitl, interrupt_id = await _decode_interrupt(
                    ev, agent, thread_id, interrupt_cache
                )
                saw_interrupt = True
                gate.release()  # paused: the consumer may answer from this frame on
                yield {
                    "status": "interrupt",
                    "interrupt": {
                        "action_requests": action_requests,
                        "review_configs": review_configs,
                        "allowed_decisions": decisions,
                        "hitl": hitl,
                        "interrupt_id": interrupt_id,  # gh #278
                        **dropped,
                    },
                }
            elif t == "CustomEvent":
                fields = progress_fields(ev, current_node)  # gh #282
                if fields is not None:
                    yield {"status": "streaming", "progress": fields["data"],
                           "name": fields["name"], "text": fields["text"],
                           "node": fields["node"]}
            elif t == "MessagesSnapshotEvent" and not stream.running:
                # Emit the not-yet-streamed content, tool calls, AND tool results from
                # the final snapshot via the shared _snapshot_items walk. Before gh #91
                # this branch yielded only text and dropped empty-content messages, so a
                # non-streaming tool agent showed no tool call/result and a tool-call-only
                # AIMessage rendered empty. Still emits a later node's finished message
                # (gh #89) and double-renders nothing on a fully-streamed turn.
                # full_text_by_id restores multi-text-block assistant content that the
                # ag-ui snapshot flattens to its first block (gh langstage-vscode #75).
                full_text_by_id = await _full_text_by_id(agent, thread_id)
                for item in _snapshot_items(
                    # Only this run's messages: a resumed turn already sent what it
                    # said before the pause.
                    stream.this_turn(ev.messages),
                    # | stream.text_ids: the other ids a streamed message's model
                    # call used, which the snapshot may carry instead (gh #242).
                    streamed_ids=streamed_ids | stream.text_ids,
                    tool_names=tool_names,
                    streamed_result_ids=streamed_result_ids,
                    step_nodes=step_nodes,
                    current_node=current_node,
                    full_text_by_id=full_text_by_id,
                    reasoned_ids=stream.reasoned_ids,
                    sent_reasoning_ids=stream.reasoning_event_ids,
                ):
                    if item["kind"] == "reasoning":
                        yield {"status": "streaming", "reasoning": item["text"],
                               "node": stream.node_of_message(item["message_id"], item["node"])}
                    elif item["kind"] == "content":
                        yield {"status": "streaming", "chunk": item["text"],
                               "node": stream.node_of_message(item["id"], item["node"]),
                               "message_id": item["id"]}
                    elif item["kind"] == "tool_call":
                        yield {"status": "streaming",
                               "tool_calls": [{"name": item["name"], "args": item["args"],
                                               "id": item["id"]}]}
                    elif item["kind"] == "tool_result":
                        result = _truncate_result(item["raw"], max_result_len)
                        is_error, duration_ms = tools.result(item["id"], item["name"], item["error"])
                        yield {"status": "streaming", "tool_result": result, "id": item["id"],
                               "name": item["name"],
                               "tool_status": "error" if is_error else "success",
                               "duration_ms": duration_ms}
                        extractor, data = (None, None) if is_error else _run_extractor(
                            item["name"], item["raw"], result, tools.artifact(item["id"]),
                            by_tool, default_extractor, shape_extractors)
                        if data is not None:
                            yield {"status": "streaming",
                                   "extraction": {"tool_name": item["name"],
                                                  "extracted_type": extractor.extracted_type,
                                                  "data": data}}
            elif t == "RunErrorEvent":
                gate.release()
                yield {"status": "error", "error": _hinted(getattr(ev, "message", "unknown error"))}
                # Terminal, exactly like the event wire and the exception path below:
                # without this return a trailing `complete` followed the error (gh #161).
                return

    except Exception as exc:  # noqa: BLE001 — a node/graph exception during streaming surfaces
        # as the documented terminal `error` frame instead of propagating out of the iterator
        # and crashing the consumer's `async for` (gh #93). Same treatment build_app.gen() and
        # SessionAdapter already apply; the bare upstream adapter lets node exceptions propagate.
        gate.release()
        yield {"status": "error", "error": describe_error(exc) + plain_answer_hint(exc, resume),
               **_debug_traceback_extra()}
        return
    else:
        gate.release()
    finally:
        gate.release(abandoned=True)  # cancelled, or the consumer stopped reading early

    # Names the outcome ("interrupted" after an `interrupt` chunk, else "complete"),
    # mirroring the event wire's terminal frame (gh #152). Additive.
    yield {"status": "complete",
           "outcome": _terminal_outcome(saw_interrupt=saw_interrupt, saw_error=False),
           **dropped}


# Imported at the bottom so verify.py / collect.py can reference build_agent /
# iter_event_frames / _terminal_outcome as already-defined names (avoids a circular
# import). See ADR 0004.
from .collect import (  # noqa: E402,F401
    TurnResult,
    collect_chunk_frames,
    collect_event_frames,
    run_turn,
)
from .verify import VerifyResult, averify, verify  # noqa: E402,F401
