"""A resume for a thread that isn't paused is refused, not reported complete (gh #266).

A double-clicked Approve, a second tab or a client retry resumed a thread that was
already answered: a blank ``complete`` turn. After a restart dropped the in-memory
checkpoint, the graph ran from START with no prompt. Both also printed the
deprecated-wire warning. Now both are an ``error`` frame / ``RUN_ERROR`` and the
graph doesn't run.
"""
import logging

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")

from langstage_core import InvalidDecisionError, NothingToResumeError
from langstage_core.agui import (
    build_agent,
    collect_chunk_frames,
    collect_event_frames,
)
from langstage_core.demo.tools import create_tool_demo_agent

APPROVE = {"decisions": [{"type": "approve"}]}


@pytest.fixture
def agent():
    return build_agent(create_tool_demo_agent())


def test_is_an_invalid_decision():
    assert issubclass(NothingToResumeError, InvalidDecisionError)


@pytest.mark.parametrize("collect", [collect_event_frames, collect_chunk_frames])
async def test_a_second_approve_is_refused(agent, collect):
    assert (await collect(agent, "ask me", "s1")).outcome == "interrupted"
    first = await collect(agent, "", "s1", resume=APPROVE)
    assert first.outcome == "complete" and "Resumed" in first.text
    again = await collect(agent, "", "s1", resume=APPROVE)
    assert again.outcome == "error"
    assert "nothing to resume" in again.error and "'s1'" in again.error
    assert again.text == ""


@pytest.mark.parametrize("collect", [collect_event_frames, collect_chunk_frames])
async def test_an_unknown_thread_does_not_run_the_graph(agent, collect, caplog):
    caplog.set_level(logging.WARNING)
    r = await collect(agent, "", "never-paused", resume=APPROVE)
    assert r.outcome == "error" and "nothing to resume" in r.error
    assert "You said" not in r.text
    assert "deprecated" not in caplog.text
    # Nothing was checkpointed for the thread.
    state = await agent.graph.aget_state({"configurable": {"thread_id": "never-paused"}})
    assert not state.values


async def test_a_paused_thread_still_resumes(agent):
    assert (await collect_event_frames(agent, "ask me", "s2")).outcome == "interrupted"
    r = await collect_event_frames(agent, "", "s2", resume=APPROVE)
    assert r.outcome == "complete" and "approve" in r.text


def test_served_endpoint_refuses(agent):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from langstage_core.agui import add_agui_endpoint

    app = FastAPI()
    add_agui_endpoint(app, agent)
    body = {
        "threadId": "fresh", "runId": "r1", "state": {}, "messages": [], "tools": [],
        "context": [],
        "forwardedProps": {"command": {"resume": '{"decisions":[{"type":"approve"}]}'}},
    }
    text = TestClient(app).post("/", json=body, headers={"accept": "text/event-stream"}).text
    assert "RUN_ERROR" in text and "nothing to resume" in text
    assert "You said" not in text
