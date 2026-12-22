"""A resume after an errored turn is refused, not a silent retry (gh #272).

The #266 guard let ``resume=`` through when the thread had a ``next`` step, and a
thread whose last run errored has one: the failed node. The answer (even a Reject)
was dropped, the failed node ran again, and the turn reported ``complete``.
Continuing an errored run is ``continue_run=True``, and that still works.
"""
import logging

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from langstage_core.agui import build_agent, collect_chunk_frames, collect_event_frames, iter_event_frames

APPROVE = {"decisions": [{"type": "approve"}]}
REJECT = {"decisions": [{"type": "reject", "message": "changed my mind"}]}


MODEL_CALLS: list = []


class FlakyModel(BaseChatModel):
    """Proposes a tool call; the call after the tool runs fails once (a provider 503)."""

    @property
    def _llm_type(self):
        return "flaky"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        MODEL_CALLS.append(1)
        if not isinstance(messages[-1], ToolMessage):
            msg = AIMessage(content="", tool_calls=[{"name": "send_email", "args": {"to": "a@b.c"}, "id": "c1"}])
        elif len(MODEL_CALLS) == 2:
            raise RuntimeError("503 from provider")
        else:
            msg = AIMessage(content=f"Sent. ({messages[-1].content})")
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture
def setup():
    runs = []

    def send_email(to: str) -> str:
        """Send an email."""
        runs.append(to)
        return f"email #{len(runs)} sent to {to}"

    MODEL_CALLS.clear()
    model = FlakyModel()
    graph = create_agent(model, tools=[send_email],
                         middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_email": True})])
    return build_agent(graph), model, runs


@pytest.mark.parametrize("collect", [collect_event_frames, collect_chunk_frames])
async def test_an_answer_after_an_errored_turn_is_refused(setup, collect, caplog):
    agent, model, runs = setup
    assert (await collect(agent, "email a@b.c", "s1")).outcome == "interrupted"
    failed = await collect(agent, "", "s1", resume=APPROVE)
    assert failed.outcome == "error" and "503" in failed.error
    state = await agent.graph.aget_state({"configurable": {"thread_id": "s1"}})
    assert state.next  # the failed node: what used to let the stale answer through
    caplog.set_level(logging.WARNING)
    stale = await collect(agent, "", "s1", resume=REJECT)
    assert stale.outcome == "error" and "nothing to resume" in stale.error
    assert stale.text == ""
    assert len(MODEL_CALLS) == 2 and runs == ["a@b.c"]  # nothing ran again
    assert "deprecated" not in caplog.text


async def test_continue_run_still_retries_the_errored_turn(setup):
    agent, model, runs = setup
    await collect_event_frames(agent, "email a@b.c", "s2")
    assert (await collect_event_frames(agent, "", "s2", resume=APPROVE)).outcome == "error"
    frames = [f async for f in iter_event_frames(agent, "", "s2", continue_run=True)]
    assert frames[-1] == {"type": "complete", "outcome": "complete"}
    assert "Sent." in "".join(f.get("content") or "" for f in frames if f["type"] == "content")
    assert runs == ["a@b.c"]  # the tool already ran; only the model call is retried


async def test_a_plain_graph_whose_node_failed_refuses_a_resume():
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, MessagesState, StateGraph

    calls = []

    def node(state):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return {"messages": [AIMessage(content="ran again")]}

    b = StateGraph(MessagesState)
    b.add_node("n", node)
    b.add_edge(START, "n")
    b.add_edge("n", END)
    agent = build_agent(b.compile(checkpointer=InMemorySaver()))
    assert (await collect_event_frames(agent, "go", "p1")).outcome == "error"
    r = await collect_event_frames(agent, "", "p1", resume="yes")
    assert r.outcome == "error" and "nothing to resume" in r.error
    assert len(calls) == 1
