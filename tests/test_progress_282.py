"""What an agent says about its own work reaches both wires (gh #282)."""

import asyncio
import json

import pytest

pytest.importorskip("ag_ui_langgraph")

from langchain_core.callbacks import adispatch_custom_event, dispatch_custom_event  # noqa: E402
from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.config import get_stream_writer  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode  # noqa: E402
from langgraph.types import interrupt  # noqa: E402

from langstage_core.agui import (  # noqa: E402
    build_agent,
    build_app,
    collect_chunk_frames,
    collect_event_frames,
    iter_chunk_frames,
    iter_event_frames,
)
from langstage_core.agui._progress import progress_text  # noqa: E402


def _one_node(fn, name="work"):
    g = StateGraph(MessagesState)
    g.add_node(name, fn)
    g.add_edge(START, name)
    return g.compile()


async def _work(state):
    write = get_stream_writer()
    for i in range(1, 3):
        write({"progress": f"checked {i}/2"})
        await adispatch_custom_event("packages", {"text": f"dispatched {i}/2"})
    return {"messages": [AIMessage("all checked")]}


async def _events(graph, message="go", thread="t", **kw):
    return [f async for f in iter_event_frames(build_agent(graph), message, thread, **kw)]


async def _chunks(graph, message="go", thread="t", **kw):
    return [f async for f in iter_chunk_frames(build_agent(graph), message, thread, **kw)]


async def test_both_kinds_of_update_reach_the_event_wire():
    frames = await _events(_one_node(_work))
    progress = [f for f in frames if f["type"] == "progress"]
    assert {"type": "progress", "name": "custom", "data": {"progress": "checked 1/2"},
            "text": "checked 1/2", "node": "work"} in progress
    assert {"type": "progress", "name": "packages", "data": {"text": "dispatched 2/2"},
            "text": "dispatched 2/2", "node": "work"} in progress
    assert len(progress) == 4
    assert [f["type"] for f in frames][-2:] == ["content", "complete"]


async def test_the_chunk_wire_says_the_same():
    graph = _one_node(_work)
    events = [f for f in await _events(graph) if f["type"] == "progress"]
    chunks = [f for f in await _chunks(graph) if "progress" in f]
    assert [(c["name"], c["progress"], c["text"], c["node"]) for c in chunks] == [
        (e["name"], e["data"], e["text"], e["node"]) for e in events]
    assert {c["status"] for c in chunks} == {"streaming"}


async def test_updates_arrive_while_the_tool_is_still_running():
    go_on = asyncio.Event()

    async def slow(state):
        get_stream_writer()("halfway")
        await go_on.wait()
        return {"messages": [AIMessage("done")]}

    async with asyncio.timeout(20):
        async for f in iter_event_frames(build_agent(_one_node(slow)), "go", "t"):
            if f["type"] == "progress":
                assert f["text"] == "halfway"
                go_on.set()  # never reached if the update waited for the node to end


async def test_a_sync_tool_and_a_subgraph_can_report_too():
    @tool
    def scan() -> str:
        """Scan."""
        get_stream_writer()("scanning")
        dispatch_custom_event("scan", "still scanning")
        return "ok"

    def ask(state):
        if isinstance(state["messages"][-1], ToolMessage):
            return {"messages": [AIMessage("scanned")]}
        return {"messages": [AIMessage("", tool_calls=[{"name": "scan", "args": {}, "id": "c1"}])]}

    inner = StateGraph(MessagesState)
    inner.add_node("ask", ask)
    inner.add_node("tools", ToolNode([scan]))
    inner.add_node("answer", ask)
    inner.add_edge(START, "ask")
    inner.add_edge("ask", "tools")
    inner.add_edge("tools", "answer")
    for graph in (inner.compile(), _one_node(inner.compile(), "team")):
        frames = await _events(graph)
        assert {f["text"] for f in frames if f["type"] == "progress"} == {
            "scanning", "still scanning"}
        assert [f["type"] for f in frames if f["type"].startswith("tool")] == [
            "tool_start", "tool_end"]
        assert "".join(f["content"] for f in frames if f["type"] == "content") == "scanned"


async def test_a_turn_without_updates_is_unchanged_and_so_is_the_result():
    frames = await _events(_one_node(lambda s: {"messages": [AIMessage("hi")]}))
    assert [f["type"] for f in frames] == ["content", "complete"]
    for collect in (collect_event_frames, collect_chunk_frames):
        r = await collect(build_agent(_one_node(_work)), "go", "t")
        assert (r.text, r.outcome) == ("all checked", "complete")


async def test_an_approval_still_pauses_and_resumes_around_updates():
    def gate(state):
        get_stream_writer()("about to ask")
        answer = interrupt({"action_requests": [{"name": "pay", "args": {}}],
                            "review_configs": [{"action_name": "pay",
                                                "allowed_decisions": ["approve"]}]})
        return {"messages": [AIMessage(answer["decisions"][0]["type"])]}

    agent = build_agent(_one_node(gate))
    first = [f async for f in iter_event_frames(agent, "go", "t")]
    assert [f["type"] for f in first] == ["progress", "interrupt", "complete"]
    second = [f async for f in iter_event_frames(
        agent, "", "t", resume={"decisions": [{"type": "approve"}]})]
    assert [f["type"] for f in second] == ["progress", "content", "complete"]


async def test_updates_are_always_serializable():
    class Odd:
        def __str__(self):
            return "odd"

    async def work(state):
        write = get_stream_writer()
        write({"x": Odd(), "n": 1})
        write({("a", "b"): 1})
        return {"messages": [AIMessage("ok")]}

    frames = await _events(_one_node(work))
    json.dumps(frames)
    data = [f["data"] for f in frames if f["type"] == "progress"]
    assert data[0] == {"x": "odd", "n": 1}
    assert len(data) == 2
    assert frames[-1]["type"] == "complete"


async def test_the_adapters_own_events_are_not_progress():
    async def work(state):
        await adispatch_custom_event("manually_emit_message", {"message_id": "m1", "message": "hey"})
        await adispatch_custom_event("exit", {})
        return {}

    frames = await _events(_one_node(work))
    assert [f for f in frames if f["type"] == "progress"] == []
    assert "hey" in [f.get("content") for f in frames]


def test_the_served_endpoint_sends_them_as_custom_events():
    from fastapi.testclient import TestClient

    body = {"threadId": "t", "runId": "r", "state": {}, "tools": [], "context": [],
            "forwardedProps": {}, "messages": [{"id": "1", "role": "user", "content": "go"}]}
    with TestClient(build_app(_one_node(_work))) as client:
        text = client.post("/", json=body).text
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
    custom = [(e["name"], e["value"]) for e in events if e["type"] == "CUSTOM"]
    assert ("custom", {"progress": "checked 1/2"}) in custom
    assert ("packages", {"text": "dispatched 1/2"}) in custom
    assert events[-1]["type"] == "RUN_FINISHED"


@pytest.mark.parametrize("data, text", [
    ("plain", "plain"),
    ({"message": "from message", "n": 1}, "from message"),
    ({"progress": 0.5, "status": "halfway"}, "halfway"),
    ({"done": 3, "of": 9}, '{"done": 3, "of": 9}'),
    (7, "7"),
    (None, "null"),
    ("two\nlines \x1b[31mred", "two lines [31mred"),
    ("x" * 500, "x" * 199 + "…"),
])
def test_the_line_a_surface_shows(data, text):
    assert progress_text(data) == text


async def test_a_tasks_log_does_not_keep_them():
    from langstage_core.adapters.session import SessionAdapter
    from langstage_core.tasks import DONE, InMemoryTaskStore, TaskRunner

    store = InMemoryTaskStore()
    runner = TaskRunner(SessionAdapter(graph=_one_node(_work)), store)
    task_id = await runner.enqueue(title="t", prompt="go")
    await runner.start()
    try:
        async with asyncio.timeout(20):
            while (await store.get(task_id))["state"] != DONE:
                await asyncio.sleep(0.02)
    finally:
        await runner.shutdown()
    kinds = [e["type"] for e in await store.get_events(task_id)]
    assert "content" in kinds and "progress" not in kinds
