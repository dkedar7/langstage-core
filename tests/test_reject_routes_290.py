"""No route turns a person's "no", or an answer core can't read, into a yes (gh #290)."""
import asyncio

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

from langstage_core import (
    InMemoryTaskStore,
    SessionAdapter,
    TaskRunner,
    create_resume_input,
    decision_problems,
    decisions_resume,
    prepare_agent_input,
)
from langstage_core.agui import build_agent, collect_event_frames

REJECT = [{"type": "reject"}]
APPROVE = [{"type": "approve"}]
UNREADABLE = [[{"type": "deny"}], [{"type": "rejected"}], [], [{}], ["approve"],
              [{"type": "approve"}, {"type": "deny"}]]


def graph(value="Send the refund?", seen=None):
    def send(state):
        answer = interrupt(value)
        if seen is not None:
            seen.append(answer)
        return {"messages": [AIMessage("REFUND SENT" if answer else "cancelled")]}

    g = StateGraph(MessagesState)
    g.add_node("send", send)
    g.add_edge(START, "send")
    g.add_edge("send", END)
    return g.compile(checkpointer=InMemorySaver())


@pytest.mark.parametrize("build", [
    lambda d: create_resume_input(decisions=d),
    lambda d: prepare_agent_input(decisions=d),
    decisions_resume,
])
async def test_every_helper_carries_a_reject(build):
    agent = build_agent(graph())
    for decisions, text in ((REJECT, "cancelled"), (APPROVE, "REFUND SENT")):
        await collect_event_frames(agent, "go", thread_id=text)
        turn = await collect_event_frames(agent, "", thread_id=text, resume=build(decisions))
        assert (turn.outcome, turn.text) == ("complete", text)


@pytest.mark.parametrize("decisions", UNREADABLE)
async def test_an_unreadable_answer_is_refused_and_the_approval_stays(decisions):
    agent = build_agent(graph())
    await collect_event_frames(agent, "go", thread_id="t")
    refused = await collect_event_frames(agent, "", thread_id="t", resume=decisions_resume(decisions))
    assert refused.outcome == "error" and "InvalidDecisionError" in refused.error
    turn = await collect_event_frames(agent, "", thread_id="t", resume=decisions_resume(REJECT))
    assert turn.text == "cancelled"


@pytest.mark.parametrize("decisions", UNREADABLE)
async def test_a_task_waits_for_an_answer_it_can_read(decisions):
    runner = TaskRunner(SessionAdapter(graph=graph()), InMemoryTaskStore())
    await runner.start()

    async def until(tid, *states):
        while (task := await runner.store.get(tid))["state"] not in states:
            await asyncio.sleep(0.01)
        return task

    try:
        async with asyncio.timeout(20):
            tid = await runner.enqueue(title="t", prompt="go")
            await until(tid, "review_needed")
            await runner.resume(tid, decisions)
            task = await until(tid, "review_needed", "done", "failed")
            assert task["state"] == "review_needed" and task["interrupt"]
            assert "not a known decision" in task["error"] or "no decision" in task["error"]
            await runner.resume(tid, REJECT)
            assert (await until(tid, "done", "failed"))["result"] == "cancelled"
    finally:
        await runner.shutdown()


async def test_a_graph_that_reads_the_list_gets_a_plain_dict():
    seen = []
    agent = build_agent(graph({"question": "Send?", "allowed_decisions": ["approve", "later"]}, seen))
    await collect_event_frames(agent, "go", thread_id="t")
    answer = [{"type": "later"}]  # its own verb: never refused, never rewritten
    await collect_event_frames(agent, "", thread_id="t", resume=create_resume_input(decisions=answer))
    assert seen == [{"decisions": answer}] and type(seen[0]) is dict


def test_a_payload_you_wrote_yourself_is_not_checked():
    assert decision_problems({"decisions": [{"type": "deny"}]}, "Send?") == []
    assert decision_problems(decisions_resume([{"type": "deny"}]), "Send?")


@pytest.mark.parametrize("edit", [
    {"amount": 10}, {}, {"edited_action": {"amount": 10}}, {"edited_action": {"args": {}}}])
async def test_an_edit_without_its_values_is_not_a_yes(edit):
    """gh #301: the graph got True, so the action ran as it was first asked."""
    seen = []
    agent = build_agent(graph({"question": "Refund?", "amount": 129.5}, seen))
    await collect_event_frames(agent, "go", thread_id="t")
    refused = await collect_event_frames(
        agent, "", thread_id="t", resume=decisions_resume([{"type": "edit", **edit}]))
    assert refused.outcome == "error" and "edited_action" in refused.error and seen == []
    good = decisions_resume([{"type": "edit", "edited_action": {"args": {"amount": 10}}}])
    await collect_event_frames(agent, "", thread_id="t", resume=good)
    assert seen == [{"amount": 10}]
