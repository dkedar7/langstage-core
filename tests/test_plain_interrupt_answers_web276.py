"""A person's answer to a plain ``interrupt(...)`` arrives as a plain value (langstage #276).

LangGraph's documented approval is ``if interrupt(...):``. The surfaces resumed it with
``{"decisions": [{"type": "reject"}]}``, a truthy dict, so Reject ran the action.
"""
from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

from langstage_core import InMemoryTaskStore, SessionAdapter, TaskRunner, decisions_resume
from langstage_core.agui import build_agent, collect_chunk_frames, collect_event_frames
from langstage_core.resume import ReviewAnswer, answer_value, reads_decisions

APPROVE, REJECT = {"type": "approve"}, {"type": "reject", "message": "not now"}
QUESTION = {"question": "Do you want to proceed?", "details": "refund 40"}


def graph(value, *, fan_out=False):
    got = []

    def ask(state):
        answer = interrupt(value)
        got.append(answer)
        return {"messages": [AIMessage("ran" if answer else "cancelled")]}

    g = StateGraph(MessagesState)
    for name in ("a", "b") if fan_out else ("a",):
        g.add_node(name, ask)
        g.add_edge(START, name)
        g.add_edge(name, END)
    return build_agent(g.compile()), got


@pytest.mark.parametrize("value", ["Send the refund?", QUESTION, {"action": "send", "to": "a"}, 7])
@pytest.mark.parametrize("collect", [collect_event_frames, collect_chunk_frames])
@pytest.mark.parametrize("decision, expected", [(APPROVE, True), (REJECT, False)])
async def test_approve_and_reject_are_booleans(value, collect, decision, expected):
    agent, got = graph(value)
    await collect(agent, "go", thread_id="t")
    await collect(agent, "", thread_id="t", resume=decisions_resume([decision]))
    assert got == [expected] and got[0] is expected


@pytest.mark.parametrize(
    "typed, expected",
    [("Sam", "Sam"), ("94110", "94110"), ("true", "true"), ("null", "null"), ('"q"', '"q"'),
     ("[sic] yes", "[sic] yes"), ('{"a": 1}', {"a": 1}), ('["x"]', ["x"])],
)
async def test_respond_is_the_typed_text(typed, expected):
    agent, got = graph("What is your name?")
    await collect_event_frames(agent, "go", thread_id="t")
    answer = decisions_resume([{"type": "respond", "message": typed}])
    await collect_event_frames(agent, "", thread_id="t", resume=answer)
    assert got == [expected] and type(got[0]) is type(expected)


@pytest.mark.parametrize(
    "value",
    [
        {"action_requests": [{"name": "t", "args": {}}], "review_configs": []},
        {"action_requests": ["mine"]},
        {"question": "ok?", "allowed_decisions": ["approve", "reject"]},
        [{"action_request": {"action": "t", "args": {}}, "config": {"allow_accept": True}}],
    ],
)
def test_a_payload_in_decision_terms_keeps_the_envelope(value):
    assert reads_decisions(value)
    answer = decisions_resume([REJECT])
    assert answer_value(answer, value) == {"decisions": [REJECT]}


async def test_a_callers_own_payload_is_untouched():
    agent, got = graph("Send?")
    await collect_event_frames(agent, "go", thread_id="t")
    await collect_event_frames(agent, "", thread_id="t", resume={"decisions": [REJECT]})
    assert got == [{"decisions": [REJECT]}]


async def test_a_graph_that_reads_the_old_dict_is_told_what_changed():
    def ask(state):
        return {"messages": [AIMessage(interrupt("Send?")["decisions"][0]["type"])]}

    g = StateGraph(MessagesState)
    g.add_node("a", ask)
    g.add_edge(START, "a")
    agent = build_agent(g.compile())
    for collect in (collect_event_frames, collect_chunk_frames):
        thread = collect.__name__
        await collect(agent, "go", thread_id=thread)
        turn = await collect(agent, "", thread_id=thread, resume=decisions_resume([APPROVE]))
        assert turn.outcome == "error"
        assert "not subscriptable" in turn.error and "allowed_decisions" in turn.error


def test_other_verbs():
    def value(*decisions):
        return answer_value(decisions_resume(list(decisions)), "q")

    assert value({"type": "ignore"}) is False
    assert value({"type": "Accept"}) is True
    assert value(APPROVE, REJECT) is False
    assert value({"type": "edit", "edited_action": {"name": "x", "args": {"a": 2}}}) == {"a": 2}
    assert value({"type": "later"}) == {"decisions": [{"type": "later"}]}
    assert isinstance(decisions_resume({"decisions": [APPROVE]}), ReviewAnswer)


async def test_parallel_questions_each_get_their_own_value():
    agent, got = graph(QUESTION, fan_out=True)
    turn = await collect_event_frames(agent, "go", thread_id="t")
    ids = [i["interrupt_id"] for i in turn.interrupts]
    assert len(ids) == 2
    answers = decisions_resume(dict(zip(ids, ([APPROVE], [REJECT]))))
    await collect_event_frames(agent, "", thread_id="t", resume=answers)
    assert sorted(got) == [False, True]


async def test_session_adapter_reject_does_not_run_the_action():
    agent, got = graph("Send the refund?")
    adapter = SessionAdapter(graph=agent.graph)
    session = adapter.submit_message("s", "go")
    await session.current_task
    adapter.submit_decisions("s", [{"type": "reject"}])
    await session.current_task
    assert got == [False]


async def test_task_board_reject_does_not_run_the_action():
    agent, got = graph("Send the refund?")
    runner = TaskRunner(SessionAdapter(graph=agent.graph), InMemoryTaskStore(), poll_interval=0.05)
    await runner.start()
    try:
        task_id = await runner.enqueue(title="t", prompt="go")

        async def reach(state):
            for _ in range(200):
                task = await runner.store.get(task_id)
                if task["state"] == state:
                    return
                await asyncio.sleep(0.02)
            raise AssertionError(task)

        await reach("review_needed")
        assert await runner.resume(task_id, [{"type": "reject"}])
        await reach("done")
    finally:
        await runner.shutdown()
    assert got == [False]
