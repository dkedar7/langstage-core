"""A graph's own ``interrupt({"action_requests": ...})`` is not a middleware request (gh #262).

Core decided "HumanInTheLoopMiddleware request" from the ``action_requests`` key alone,
so a custom interrupt with that key had its raw answers refused (InvalidDecisionError),
``accept`` rewritten to ``approve``, and ``TaskRunner.resume`` refused too. Only the
real ``HITLRequest`` shape (``action_requests`` + ``review_configs``, named actions) is
checked now. The bundled demo has that shape, so it is still checked.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("ag_ui_langgraph")

from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.types import interrupt  # noqa: E402

from langstage_core import SessionAdapter  # noqa: E402
from langstage_core.agui import build_agent, iter_event_frames  # noqa: E402
from langstage_core.resume import decision_problems, is_hitl_request_value  # noqa: E402
from langstage_core.tasks import REVIEW_NEEDED, InMemoryTaskStore, TaskRunner  # noqa: E402

_CUSTOM = {
    "action_requests": [{"action": "deploy", "args": {"env": "prod"}}],
    "allowed_decisions": ["approve", "reject"],
}
_MIDDLEWARE = {
    "action_requests": [{"name": "deploy", "args": {"env": "prod"}}],
    "review_configs": [{"action_name": "deploy", "allowed_decisions": ["approve", "reject"]}],
}


def _graph(value):
    def ask(state):
        answer = interrupt(value)
        return {"messages": [AIMessage(content=f"graph received: {answer!r}")]}

    g = StateGraph(MessagesState)
    g.add_node("ask", ask)
    g.add_edge(START, "ask")
    g.add_edge("ask", END)
    return g.compile(checkpointer=MemorySaver())


async def _frames(agent, text, tid, resume=None):
    return [f async for f in iter_event_frames(agent, text, tid, resume=resume)]


def _said(frames):
    return [(f["type"], f.get("content") or f.get("error")) for f in frames if f["type"] in ("content", "error")]


@pytest.mark.parametrize(
    "value",
    [
        _CUSTOM,
        {**_CUSTOM, "review_configs": []},  # named actions are part of the shape too
        {"action_requests": [{"name": "deploy"}]},  # no review_configs
        {"action_requests": "deploy", "review_configs": []},
    ],
)
def test_the_shape_test(value):
    assert not is_hitl_request_value(value)


def test_the_middleware_shape_still_counts():
    assert is_hitl_request_value(_MIDDLEWARE)
    from langstage_core.demo.tools import _INTERRUPT_REQUEST

    assert is_hitl_request_value(_INTERRUPT_REQUEST)


@pytest.mark.parametrize(
    "resume, received",
    [
        ("yes", "'yes'"),
        ({"decisions": [{"type": "accept"}]}, "{'decisions': [{'type': 'accept'}]}"),
        ({"ok": True}, "{'ok': True}"),
    ],
)
def test_a_custom_interrupt_gets_its_answer_verbatim(resume, received):
    async def go():
        agent = build_agent(_graph(_CUSTOM))
        first = await _frames(agent, "deploy", "t")
        (frame,) = [f for f in first if f["type"] == "interrupt"]
        assert frame["hitl"] is False
        return _said(await _frames(agent, "", "t", resume=resume))

    assert asyncio.run(go()) == [("content", f"graph received: {received}")]


def test_a_middleware_shaped_interrupt_is_still_checked_and_canonicalized():
    async def go():
        agent = build_agent(_graph(_MIDDLEWARE))
        first = await _frames(agent, "deploy", "t")
        (frame,) = [f for f in first if f["type"] == "interrupt"]
        assert frame["hitl"] is True
        refused = _said(await _frames(agent, "", "t", resume="yes"))
        ok = _said(await _frames(agent, "", "t", resume={"decisions": [{"type": "accept"}]}))
        return refused, ok

    refused, ok = asyncio.run(go())
    assert refused[0][0] == "error" and "InvalidDecisionError" in refused[0][1]
    assert ok == [("content", "graph received: {'decisions': [{'type': 'approve'}]}")]


def test_the_bundled_demo_approval_is_still_checked():
    from langstage_core.demo.tools import graph

    async def go():
        agent = build_agent(graph)
        first = await _frames(agent, "ask me", "d")
        (frame,) = [f for f in first if f["type"] == "interrupt"]
        assert frame["hitl"] is True
        assert frame["action_requests"][0]["name"] == "ask_user"
        assert frame["allowed_decisions"] == ["respond", "approve"]
        return _said(await _frames(agent, "", "d", resume={"decisions": [{"type": "respond"}]}))

    (said,) = asyncio.run(go())
    assert said[0] == "error" and "message" in said[1]


def test_task_runner_resumes_a_custom_interrupt():
    async def go():
        runner = TaskRunner(SessionAdapter(graph=_graph(_CUSTOM)), InMemoryTaskStore())
        await runner.start()
        try:
            tid = await runner.enqueue(title="t", prompt="deploy")
            for _ in range(200):
                if (await runner.store.get(tid))["state"] == REVIEW_NEEDED:
                    break
                await asyncio.sleep(0.05)
            task = await runner.store.get(tid)
            assert task["state"] == REVIEW_NEEDED
            assert decision_problems({"decisions": ["yes"]}, task.get("interrupt")) == []
            await runner.resume(tid, ["yes"])
        finally:
            await runner.shutdown()

    asyncio.run(go())
