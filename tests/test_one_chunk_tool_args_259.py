"""Tool-call args survive a model that streams the call in one chunk (gh #259).

ag-ui-langgraph emits ``TOOL_CALL_START`` for the chunk carrying the tool's name
and never forwards that chunk's ``args``. ``langchain-ollama`` sends a whole call in
one chunk, so ``tool_start.args`` was ``{}``; a name chunk carrying part of the args
lost that part (``{"_raw": ", \\"b\\": 25}"}``). OpenAI and Anthropic send ``""``
on the name chunk, so they were never affected, and must stay that way.
"""

from __future__ import annotations

import pytest

pytest.importorskip("ag_ui_langgraph")

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.chat_models import agenerate_from_stream
from langchain_core.messages import AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGenerationChunk

from langstage_core.agui import build_agent, iter_chunk_frames, iter_event_frames

pytestmark = pytest.mark.asyncio


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


class Streamed(BaseChatModel):
    """Streams one ``add`` call as the given arg pieces; the first piece rides on the
    chunk that carries the name, the way the provider sends it."""

    pieces: list[str]

    @property
    def _llm_type(self) -> str:
        return "streamed"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, *a, **k):
        raise RuntimeError("streaming only")

    async def _astream(self, messages, stop=None, run_manager=None, **kw):
        if isinstance(messages[-1], ToolMessage):
            chunks = [AIMessageChunk(content=f"The answer is {messages[-1].content}.")]
        else:
            chunks = [AIMessageChunk(content="", tool_call_chunks=[
                {"name": "add", "args": self.pieces[0], "id": "call_1", "index": 0}])]
            chunks += [AIMessageChunk(content="", tool_call_chunks=[
                {"name": None, "args": p, "id": None, "index": 0}]) for p in self.pieces[1:]]
        for m in chunks:
            c = ChatGenerationChunk(message=m)
            if run_manager:
                await run_manager.on_llm_new_token(c.text, chunk=c)
            yield c

    async def _agenerate(self, messages, stop=None, run_manager=None, **kw):
        return await agenerate_from_stream(self._astream(messages, stop, run_manager, **kw))


class OneChunk(Streamed):
    """The issue's model: ``AIMessageChunk(tool_calls=[...])``, as langchain-ollama builds it."""

    pieces: list[str] = []

    async def _astream(self, messages, stop=None, run_manager=None, **kw):
        if isinstance(messages[-1], ToolMessage):
            m = AIMessageChunk(content=f"The answer is {messages[-1].content}.")
        else:
            m = AIMessageChunk(content="", tool_calls=[{"name": "add", "args": {"a": 17, "b": 25}, "id": "call_1"}])
        c = ChatGenerationChunk(message=m)
        if run_manager:
            await run_manager.on_llm_new_token(c.text, chunk=c)
        yield c


def _agent(model):
    return build_agent(create_agent(model, tools=[add]))


async def _tool_starts(model, thread):
    return [f async for f in iter_event_frames(_agent(model), "add", thread) if f["type"] == "tool_start"]


async def _chunk_calls(model, thread):
    calls = []
    async for c in iter_chunk_frames(_agent(model), "add", thread):
        calls += c.get("tool_calls") or []
    return calls


@pytest.mark.parametrize(
    "model",
    [
        OneChunk(),
        Streamed(pieces=['{"a": 17, "b": 25}']),  # whole args on the name chunk
        Streamed(pieces=['{"a": 17', ', "b": 25}']),  # part of them on it
        Streamed(pieces=["", '{"a": 17, ', '"b": 25}']),  # OpenAI / Anthropic shape
    ],
    ids=["ollama-one-chunk", "args-on-name-chunk", "split-args", "empty-name-chunk"],
)
async def test_event_wire_reports_the_args(model):
    (start,) = await _tool_starts(model, f"t-{id(model)}")
    assert start["name"] == "add"
    assert start["args"] == {"a": 17, "b": 25}


@pytest.mark.parametrize(
    "model",
    [OneChunk(), Streamed(pieces=['{"a": 17', ', "b": 25}']), Streamed(pieces=["", '{"a": 17, "b": 25}'])],
    ids=["ollama-one-chunk", "split-args", "empty-name-chunk"],
)
async def test_chunk_wire_reports_the_args(model):
    (call,) = await _chunk_calls(model, f"c-{id(model)}")
    assert call["args"] == {"a": 17, "b": 25}


async def test_the_turn_still_completes():
    frames = [f async for f in iter_event_frames(_agent(OneChunk()), "add", "done")]
    ends = [f for f in frames if f["type"] == "tool_end"]
    assert ends and "42" in str(ends[0].get("result"))
    text = "".join(f["content"] for f in frames if f["type"] == "content")
    assert "The answer is 42." in text


async def test_args_are_not_doubled_if_ag_ui_forwards_them_itself(monkeypatch):
    """A later ag-ui-langgraph may send the start chunk's args as their own event."""
    from ag_ui.core import EventType, ToolCallArgsEvent

    agent = _agent(OneChunk())
    upstream = type(agent).run
    forwarded = []

    async def run(self, run_input):
        async for ev in upstream(self, run_input):
            yield ev
            if type(ev).__name__ == "ToolCallStartEvent":
                forwarded.append(ev.tool_call_id)
                yield ToolCallArgsEvent(type=EventType.TOOL_CALL_ARGS, tool_call_id=ev.tool_call_id,
                                        delta='{"a": 17, "b": 25}')

    monkeypatch.setattr(type(agent), "run", run)
    (start,) = [f async for f in iter_event_frames(agent, "add", "fixed-upstream") if f["type"] == "tool_start"]
    assert forwarded == ["call_1"]
    assert start["args"] == {"a": 17, "b": 25}
