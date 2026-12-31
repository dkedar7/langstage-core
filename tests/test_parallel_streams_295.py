"""Branches that stream at the same time keep their own messages (gh #295)."""

import asyncio
import re

import pytest

pytest.importorskip("ag_ui_langgraph")

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage  # noqa: E402
from langchain_core.outputs import ChatGenerationChunk  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.types import interrupt  # noqa: E402

from langstage_core import InMemoryTaskStore, SessionAdapter, TaskRunner  # noqa: E402
from langstage_core.agui import (  # noqa: E402
    build_agent,
    collect_chunk_frames,
    collect_event_frames,
    iter_chunk_frames,
    iter_event_frames,
)

PROS = "Cheap, fast and quiet."
CONS = "Small battery, no warranty."


class Scripted(GenericFakeChatModel):
    """Streams the given chunks, one every few milliseconds."""

    chunks: list
    delay: float = 0.005

    async def _astream(self, *a, **k):
        mid = f"lc_run--{id(self)}"
        for c in self.chunks:
            await asyncio.sleep(self.delay)
            if isinstance(c, Exception):
                raise c
            chunk = c if isinstance(c, AIMessageChunk) else AIMessageChunk(content=c)
            yield ChatGenerationChunk(message=chunk.model_copy(update={"id": mid}))

    def _stream(self, *a, **k):
        raise NotImplementedError


def model(chunks, **kw):
    if isinstance(chunks, str):
        chunks = re.findall(r"\s*\S+", chunks)
    return Scripted(messages=iter([]), chunks=chunks, **kw)


def says(chunks, **kw):
    async def run(state):
        return {"messages": [await model(chunks, **kw).ainvoke("hi")]}

    return run


def fan(nodes, after=None):
    b = StateGraph(MessagesState)
    for name, fn in nodes.items():
        b.add_node(name, fn)
        b.add_edge(START, name)
    if after:
        b.add_node("after", after)
        b.add_edge(list(nodes), "after")
    return b.compile(checkpointer=InMemorySaver())


def args_chunks(tcid, *parts):
    out = [AIMessageChunk(content="", tool_call_chunks=[
        {"name": "pay", "args": "", "id": tcid, "index": 0}])]
    return out + [AIMessageChunk(content="", tool_call_chunks=[
        {"name": None, "args": p, "id": None, "index": 0}]) for p in parts]


async def frames_of(graph, wire=iter_event_frames, **kw):
    return [f async for f in wire(graph, "go", "t", **kw)]


@pytest.mark.parametrize("collect", [collect_event_frames, collect_chunk_frames])
def test_each_branch_keeps_its_text(collect):
    r = asyncio.run(collect(fan({"pros": says(PROS), "cons": says(CONS)}), "go", "t"))
    assert r.outcome == "complete"
    assert sorted(r.text.split("\n\n")) == sorted([PROS, CONS])


@pytest.mark.parametrize("wire,key", [(iter_event_frames, "content"), (iter_chunk_frames, "chunk")])
def test_frames_of_one_message_are_together_and_labelled(wire, key):
    frames = asyncio.run(frames_of(fan({"pros": says(PROS), "cons": says(CONS)}), wire))
    text = [(f["message_id"], f["node"], f[key]) for f in frames if f.get(key)]
    order = list(dict.fromkeys(mid for mid, _, _ in text))
    assert len(order) == 2
    assert [m for m, _, _ in text] == sorted((m for m, _, _ in text), key=order.index)
    by_node = {}
    for _, node, t in text:
        by_node[node] = by_node.get(node, "") + t
    assert by_node == {"pros": PROS, "cons": CONS}


def test_the_first_message_still_streams_live():
    graph = fan({"slow": says(PROS, delay=0.05), "quick": says(CONS)})

    async def go():
        n = 0
        async for f in iter_event_frames(graph, "go", "t"):
            if f["type"] == "content":
                n += 1
        return n

    assert asyncio.run(go()) == len(PROS.split()) + len(CONS.split())


@pytest.mark.parametrize("collect", [collect_event_frames, collect_chunk_frames])
def test_tool_arguments_are_not_merged(collect):
    async def results(state):
        return {"messages": [ToolMessage("ok", tool_call_id=c["id"])
                             for m in state["messages"] for c in getattr(m, "tool_calls", ())]}

    graph = fan({
        "a": says(args_chunks("call-a", '{"q": "al', "ice ", '100"}')),
        "b": says(args_chunks("call-b", '{"q": "b', "ob ", '7"}')),
    }, after=results)
    r = asyncio.run(collect(graph, "go", "t"))
    assert {c["id"]: c["args"] for c in r.tool_calls} == {
        "call-a": {"q": "alice 100"}, "call-b": {"q": "bob 7"}}


def test_text_goes_out_before_its_own_tool_call():
    graph = fan({
        "long": says(PROS * 3),
        "calls": says(["Paying ", "now.", *args_chunks("call-a", '{"q": 1}')]),
    })
    frames = asyncio.run(frames_of(graph))
    call = next(i for i, f in enumerate(frames) if f["type"] == "tool_start")
    before = "".join(f["content"] for f in frames[:call]
                     if f["type"] == "content" and f["node"] == "calls")
    assert before == "Paying now."


def test_reasoning_is_not_scrambled():
    def think(*words):
        return [AIMessageChunk(content="", additional_kwargs={"reasoning_content": w}) for w in words]

    graph = fan({
        "a": says([*think("one ", "two ", "three "), PROS]),
        "b": says([*think("uno ", "dos ", "tres "), CONS]),
    })
    r = asyncio.run(collect_event_frames(graph, "go", "t"))
    assert r.reasoning in ("one two three uno dos tres ", "uno dos tres one two three ")
    assert sorted(r.text.split("\n\n")) == sorted([PROS, CONS])


def test_parallel_subagents_in_tools():
    async def helpers(state):
        async def sub(text):
            g = StateGraph(MessagesState)
            g.add_node("model", says(text))
            g.add_edge(START, "model")
            return (await g.compile().ainvoke({"messages": [("user", "x")]}))["messages"][-1].text

        done = await asyncio.gather(sub(PROS), sub(CONS))
        return {"messages": [AIMessage(f"{len(done)} notes.", id="final")]}

    graph = fan({"helpers": helpers})
    r = asyncio.run(collect_event_frames(graph, "go", "t"))
    parts = r.text.split("\n\n")
    assert sorted(parts[:2]) == sorted([PROS, CONS]) and parts[2:] == ["2 notes."]


def test_task_result():
    async def go():
        store = InMemoryTaskStore()
        adapter = SessionAdapter(graph=fan({"pros": says(PROS), "cons": says(CONS)}))
        runner = TaskRunner(adapter, store)
        await runner.start()
        tid = await runner.enqueue(title="go", prompt="go")
        for _ in range(200):
            task = await store.get(tid)
            if task["state"] in ("done", "failed"):
                break
            await asyncio.sleep(0.02)
        await runner.shutdown()
        return task

    task = asyncio.run(go())
    assert sorted(task["result"].split("\n\n")) == sorted([PROS, CONS])


def test_an_approval_waits_for_the_other_branch_text():
    async def ask(state):
        interrupt("Send it?")

    frames = asyncio.run(frames_of(fan({"pros": says(PROS), "ask": ask})))
    kinds = [f["type"] for f in frames]
    assert "interrupt" in kinds
    assert "content" not in kinds[kinds.index("interrupt"):]
    assert "".join(f["content"] for f in frames if f["type"] == "content") == PROS


def test_a_failed_attempt_then_a_retry_leaves_nothing_open():
    async def retried(state):
        try:
            await model(["Par", "tial", RuntimeError("dropped")]).ainvoke("hi")
        except RuntimeError:
            pass
        return {"messages": [await model(CONS).ainvoke("hi")]}

    from ag_ui.core import RunAgentInput, UserMessage

    graph = fan({"retried": retried})

    async def served():
        run = RunAgentInput(thread_id="s", run_id="r", state={}, tools=[], context=[],
                            forwarded_props={},
                            messages=[UserMessage(id="u", role="user", content="go")])
        return [ev async for ev in build_agent(graph).run(run)]

    events = asyncio.run(served())
    ids = {k: [e.message_id for e in events if type(e).__name__ == f"TextMessage{k}Event"]
           for k in ("Start", "End")}
    assert len(ids["Start"]) == 2 and sorted(ids["Start"]) == sorted(ids["End"])
    r = asyncio.run(collect_event_frames(graph, "go", "t"))
    assert r.text == f"Partial\n\n{CONS}"


def test_the_served_wire_keeps_ids_apart():
    from ag_ui.core import RunAgentInput, UserMessage

    async def served():
        run = RunAgentInput(thread_id="s", run_id="r", state={}, tools=[], context=[],
                            forwarded_props={},
                            messages=[UserMessage(id="u", role="user", content="go")])
        agent = build_agent(fan({"pros": says(PROS), "cons": says(CONS)}))
        return [ev async for ev in agent.run(run)]

    by_id: dict = {}
    for ev in asyncio.run(served()):
        if type(ev).__name__ == "TextMessageContentEvent":
            by_id[ev.message_id] = by_id.get(ev.message_id, "") + ev.delta
    assert sorted(by_id.values()) == sorted([PROS, CONS])
