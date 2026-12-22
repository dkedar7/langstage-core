"""A finished AIMessage's tool calls start when its step ends, whatever the saver (gh #273).

Under an async SQLite checkpointer the checkpoint read after the requesting step's
StepFinishedEvent didn't show the step yet, so each ``tool_start`` came only when its
tool finished, paired with its ``tool_end``: completion order, and no running card.
The step's own ``updates`` payload now fills the gap until the checkpoint catches up.
"""
import time

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")
pytest.importorskip("langgraph.checkpoint.sqlite.aio", reason="needs langgraph-checkpoint-sqlite")

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from langstage_core.agui import iter_chunk_frames, iter_event_frames


@tool
def search(q: str) -> str:
    "search (slow)"
    time.sleep(0.4)
    return "hit"


@tool
def calculate(expr: str) -> str:
    "calc (fast)"
    return "42"


def _agent(state):
    if getattr(state["messages"][-1], "type", None) == "tool":
        return {"messages": [AIMessage(content="Done.")]}
    return {"messages": [AIMessage(content="Looking it up.", tool_calls=[
        {"name": "search", "args": {"q": "x"}, "id": "call_search"},
        {"name": "calculate", "args": {"expr": "6*7"}, "id": "call_calc"},
    ])]}


def _builder():
    b = StateGraph(MessagesState)
    b.add_node("agent", _agent)
    b.add_node("tools", ToolNode([search, calculate]))
    b.add_edge(START, "agent")
    b.add_conditional_edges(
        "agent", lambda s: "tools" if getattr(s["messages"][-1], "tool_calls", None) else END,
        {"tools": "tools", END: END})
    b.add_edge("tools", "agent")
    return b


async def _trace(graph, tid, iterate):
    seq = []
    async for f in iterate(graph, "go", tid):
        if f["type"] in ("tool_start", "tool_end"):
            seq.append(f'{f["type"]}:{f.get("name") or f.get("tool_call_id")}')
        elif f["type"] == "content" and f.get("content"):
            seq.append(f'content:{f["content"]}')
    return seq


EXPECTED = ["content:Looking it up.", "tool_start:search", "tool_start:calculate",
            "tool_end:calculate", "tool_end:search", "content:Done."]


@pytest.mark.parametrize("iterate", [iter_event_frames])
async def test_async_sqlite_starts_every_call_in_requested_order(tmp_path, iterate):
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "t.db")) as saver:
        seq = await _trace(_builder().compile(checkpointer=saver), "t1", iterate)
    assert seq == EXPECTED


@pytest.mark.parametrize("iterate", [iter_event_frames])
async def test_in_memory_saver_is_unchanged(iterate):
    seq = await _trace(_builder().compile(checkpointer=InMemorySaver()), "m1", iterate)
    assert seq == EXPECTED


async def test_each_frame_comes_once_and_a_second_turn_does_not_repeat_the_first(tmp_path):
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "t.db")) as saver:
        graph = _builder().compile(checkpointer=saver)
        first = [f async for f in iter_event_frames(graph, "go", "t2")]
        second = [f async for f in iter_event_frames(graph, "again", "t2")]
    for frames in (first, second):
        starts = [f["id"] for f in frames if f["type"] == "tool_start"]
        assert sorted(starts) == ["call_calc", "call_search"]
        texts = [f["content"] for f in frames if f["type"] == "content" and f.get("content")]
        assert texts == ["Looking it up.", "Done."]


async def test_chunk_frames_announce_calls_before_they_finish(tmp_path):
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "t.db")) as saver:
        graph = _builder().compile(checkpointer=saver)
        seq = []
        async for f in iter_chunk_frames(graph, "go", "c1"):
            seq += [f"call:{c['id']}" for c in f.get("tool_calls") or ()]
            if "tool_result" in f:
                seq.append(f"result:{f['id']}")
    assert seq == ["call:call_search", "call:call_calc", "result:call_calc", "result:call_search"]
