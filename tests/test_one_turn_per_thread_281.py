"""One turn at a time per thread (gh #281).

A second Approve that arrived while the first was still running found the approval
still pending in the checkpoint, so the approved step ran twice and both turns said
``complete``. Two messages sent together lost one from the history.
"""
import asyncio

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import interrupt

from langstage_core import NothingToResumeError
from langstage_core.adapters.session import SessionAdapter
from langstage_core.agui import (
    _turns,
    build_agent,
    build_app,
    collect_chunk_frames,
    collect_event_frames,
    iter_event_frames,
)

APPROVE = {"decisions": [{"type": "approve"}]}
REJECT = {"decisions": [{"type": "reject"}]}


def pay_graph(work_s=0.4):
    payments = []

    async def pay(state):
        if interrupt({"question": "Pay?", "allowed_decisions": ["approve", "reject"]})["decisions"][0]["type"] != "approve":
            return {"messages": [AIMessage("Not paid.")]}
        await asyncio.sleep(work_s)
        payments.append(1)
        return {"messages": [AIMessage("Paid.")]}

    g = StateGraph(MessagesState)
    g.add_node("pay", pay)
    g.add_edge(START, "pay")
    return g.compile(checkpointer=InMemorySaver()), payments


def echo_graph(work_s=0.15):
    async def echo(state):
        await asyncio.sleep(work_s)
        return {"messages": [AIMessage("re: " + state["messages"][-1].text)]}

    g = StateGraph(MessagesState)
    g.add_node("echo", echo)
    g.add_edge(START, "echo")
    return g.compile(checkpointer=InMemorySaver())


@pytest.fixture(autouse=True)
def nothing_left_behind():
    yield
    assert not any(threads for threads in _turns._TURNS.values())


@pytest.mark.parametrize("collect", [collect_event_frames, collect_chunk_frames])
@pytest.mark.parametrize("second", [APPROVE, REJECT])
@pytest.mark.parametrize("work_s", [0.4, 1.5])  # done within the wind-down, and not
async def test_a_second_answer_mid_run_is_refused(collect, second, work_s):
    graph, payments = pay_graph(work_s)
    agent = build_agent(graph)
    await collect(agent, "pay it", "t")

    async def later():
        await asyncio.sleep(0.1)
        return await collect(agent, "", "t", resume=second)

    first, again = await asyncio.gather(collect(agent, "", "t", resume=APPROVE), later())
    assert (first.outcome, first.text) == ("complete", "Paid.")
    assert again.outcome == "error" and again.error.startswith("NothingToResumeError")
    assert payments == [1]


async def test_two_served_approvals_pay_once():
    httpx = pytest.importorskip("httpx")
    graph, payments = pay_graph()
    app = build_app(graph)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    ) as client:

        async def post(delay=0.0, **extra):
            await asyncio.sleep(delay)
            body = {"threadId": "t", "runId": f"r{delay}", "state": {}, "tools": [],
                    "context": [], "forwardedProps": {},
                    "messages": [{"id": "u", "role": "user", "content": "pay"}], **extra}
            return (await client.post("/", json=body)).text

        await post()
        resume = {"forwardedProps": {"command": {"resume": APPROVE}}}
        first, again = await asyncio.gather(post(**resume), post(0.1, **resume))
    assert "RUN_FINISHED" in first and "RUN_ERROR" not in first
    assert "RUN_ERROR" in again and "NothingToResumeError" in again
    assert payments == [1]


async def test_session_adapter_keeps_the_first_answer_running():
    graph, payments = pay_graph()
    adapter = SessionAdapter(graph=graph)
    await adapter.submit_message("s", "pay").current_task
    session = adapter.submit_decisions("s", APPROVE["decisions"])
    with pytest.raises(NothingToResumeError):  # before the first has even started
        adapter.submit_decisions("s", APPROVE["decisions"])
    await asyncio.sleep(0.1)
    with pytest.raises(NothingToResumeError):
        adapter.submit_decisions("s", REJECT["decisions"])
    await session.current_task
    assert session.outcome == "complete" and payments == [1]


async def test_a_stopped_answer_can_be_given_again():
    graph, payments = pay_graph()
    adapter = SessionAdapter(graph=graph)
    await adapter.submit_message("s", "pay").current_task
    adapter.submit_decisions("s", APPROVE["decisions"])
    await asyncio.sleep(0.1)
    adapter.cancel("s")
    session = adapter.submit_decisions("s", APPROVE["decisions"])  # no pause in between
    await session.current_task
    assert session.outcome == "complete", session.error
    assert payments == [1]


@pytest.mark.parametrize("collect", [collect_event_frames, collect_chunk_frames])
async def test_messages_wait_their_turn(collect):
    agent = build_agent(echo_graph())
    results = await asyncio.gather(*(collect(agent, m, "t") for m in ("one", "two", "three")))
    assert [r.text for r in results] == ["re: one", "re: two", "re: three"]
    state = await agent.graph.aget_state({"configurable": {"thread_id": "t"}})
    assert [m.text for m in state.values["messages"]] == [
        "one", "re: one", "two", "re: two", "three", "re: three"]


async def test_other_threads_do_not_wait():
    agent = build_agent(echo_graph(0.5))
    loop = asyncio.get_running_loop()
    start = loop.time()
    await asyncio.gather(*(collect_event_frames(agent, "hi", f"t{i}") for i in range(6)))
    assert loop.time() - start < 2.5  # one after another: 3 s


async def test_an_answer_at_the_interrupt_frame_is_taken():
    graph, payments = pay_graph(0.05)
    agent = build_agent(graph)
    frames = iter_event_frames(agent, "pay it", "t")
    async for frame in frames:
        if frame["type"] == "interrupt":
            break  # and keep the generator open
    result = await asyncio.create_task(collect_event_frames(agent, "", "t", resume=APPROVE))
    assert result.text == "Paid." and payments == [1]
    await frames.aclose()


async def test_a_turn_left_unread_does_not_block_its_own_reader():
    agent = build_agent(echo_graph(0.01))
    frames = iter_event_frames(agent, "one", "t")
    await anext(frames)  # suspended mid-turn, never closed
    async with asyncio.timeout(5):
        assert (await collect_event_frames(agent, "two", "t")).text == "re: two"
    await frames.aclose()


async def test_a_turn_started_inside_a_turn_does_not_hang():
    inner = []

    async def node(state):
        if not inner:
            inner.append("started")
            inner.append((await collect_event_frames(agent, "again", "t")).outcome)
        return {"messages": [AIMessage("ok")]}

    g = StateGraph(MessagesState)
    g.add_node("node", node)
    g.add_edge(START, "node")
    agent = build_agent(g.compile(checkpointer=InMemorySaver()))
    async with asyncio.timeout(10):
        assert (await collect_event_frames(agent, "go", "t")).outcome == "complete"
    assert inner == ["started", "complete"]


async def test_a_cancelled_wait_leaves_the_queue():
    agent = build_agent(echo_graph(0.4))
    first = asyncio.create_task(collect_event_frames(agent, "one", "t"))
    await asyncio.sleep(0.1)
    waiting = asyncio.create_task(collect_event_frames(agent, "two", "t"))
    await asyncio.sleep(0.1)
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)
    assert (await first).text == "re: one"
    assert (await collect_event_frames(agent, "three", "t")).text == "re: three"


def test_turns_on_different_event_loops():
    import threading

    agent = build_agent(echo_graph(0.2))
    texts = []
    workers = [
        threading.Thread(
            target=lambda m=m: texts.append(asyncio.run(collect_event_frames(agent, m, "t")).text))
        for m in ("a", "b")
    ]
    for w in workers:
        w.start()
    for w in workers:
        w.join(20)
    assert sorted(texts) == ["re: a", "re: b"]
