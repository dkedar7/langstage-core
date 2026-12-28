"""A stream left unread but still referenced gives its thread up (gh #285).

Since 1.0.80 a turn held its thread until its generator was closed, so a ``break`` (or an
exception) in a notebook cell that had named the stream hung the next cell forever.
"""
import asyncio
import inspect
import threading
import time

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from langstage_core.agui import (
    _turns,
    build_agent,
    collect_chunk_frames,
    collect_event_frames,
    iter_chunk_frames,
    iter_event_frames,
)

WIRES = pytest.mark.parametrize(
    "stream, collect",
    [(iter_event_frames, collect_event_frames), (iter_chunk_frames, collect_chunk_frames)],
)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(_turns, "_PARKED_S", 0.3, raising=False)
    yield
    assert not any(threads for threads in _turns._TURNS.values())


def two_step_agent():
    """Says something, then works for a while: a reader can leave in between."""
    done = []

    async def one(state):
        return {"messages": [AIMessage("first")]}

    async def two(state):
        await asyncio.sleep(1.0)
        done.append(state["messages"][-2].text)
        return {"messages": [AIMessage("second")]}

    g = StateGraph(MessagesState)
    g.add_node("one", one)
    g.add_node("two", two)
    g.add_edge(START, "one")
    g.add_edge("one", "two")
    return build_agent(g.compile(checkpointer=InMemorySaver())), done


async def leave_unread(stream, agent):
    """In its own task, like a notebook cell or a request."""
    frames = stream(agent, "hello", "t")

    async def cell():
        async for _ in frames:
            break

    await asyncio.create_task(cell())
    return frames


@WIRES
async def test_the_next_message_goes_ahead(stream, collect):
    agent, done = two_step_agent()
    frames = await leave_unread(stream, agent)
    async with asyncio.timeout(10):
        result = await asyncio.create_task(collect(agent, "again", "t"))
    assert result.outcome == "complete" and result.text.endswith("second")
    assert done == ["again"]  # the unread turn was stopped, so the two never overlapped

    rest = [f async for f in frames]  # its reader comes back
    assert len(rest) == 1 and "left unread" in rest[0]["error"]


async def test_a_closed_stream_frees_the_thread_at_once(monkeypatch):
    monkeypatch.setattr(_turns, "_PARKED_S", 60, raising=False)
    agent, _ = two_step_agent()
    frames = await leave_unread(iter_event_frames, agent)
    await frames.aclose()
    async with asyncio.timeout(10):
        assert (await collect_event_frames(agent, "again", "t")).outcome == "complete"


async def test_a_turn_being_read_is_never_displaced():
    agent, done = two_step_agent()  # works 1 s between frames, longer than _PARKED_S
    first = asyncio.create_task(collect_event_frames(agent, "one", "t"))
    await asyncio.sleep(0.1)
    second = await asyncio.create_task(collect_event_frames(agent, "two", "t"))
    assert (await first).outcome == second.outcome == "complete"
    assert done == ["one", "two"]


async def test_a_slow_reader_with_nobody_waiting_keeps_its_turn():
    agent, _ = two_step_agent()
    kinds = []
    async for frame in iter_event_frames(agent, "hello", "t"):
        kinds.append(frame["type"])
        await asyncio.sleep(0.5)
    assert kinds[-1] == "complete" and "error" not in kinds


def test_a_stream_left_on_another_loop():
    agent, _ = two_step_agent()
    left, stop = threading.Event(), threading.Event()
    keep = []

    async def other():
        keep.append(await leave_unread(iter_event_frames, agent))
        left.set()
        while not stop.is_set():
            await asyncio.sleep(0.02)

    worker = threading.Thread(target=lambda: asyncio.run(other()))
    worker.start()
    try:
        assert left.wait(10)

        async def again():
            async with asyncio.timeout(10):
                return await collect_event_frames(agent, "again", "t")

        assert asyncio.run(again()).outcome == "complete"
    finally:
        stop.set()
        worker.join(10)


def test_a_stream_left_on_a_loop_that_no_longer_runs():
    agent, _ = two_step_agent()
    loop = asyncio.new_event_loop()
    frames = loop.run_until_complete(leave_unread(iter_event_frames, agent))
    time.sleep(0.4)

    async def again():
        async with asyncio.timeout(10):
            return await collect_event_frames(agent, "again", "t")

    assert asyncio.run(again()).outcome == "complete"
    loop.run_until_complete(frames.aclose())
    loop.close()


def test_the_gate_is_not_part_of_the_signature():
    for fn in (iter_event_frames, iter_chunk_frames):
        assert "_gate" not in inspect.signature(fn).parameters
        assert inspect.isasyncgenfunction(fn)
