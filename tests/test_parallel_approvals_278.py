"""Two parallel branches each pause for an approval (gh #278).

The interrupt frames carry no id, so the documented ``{"decisions": [...]}`` answer
always failed with LangGraph's "you must specify the interrupt id", and a TaskRunner
task looped between ``failed`` and ``review_needed`` showing only the last approval.
"""

import asyncio

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")
pytest.importorskip("langchain.agents.middleware")

from langchain.agents import create_agent  # noqa: E402
from langchain.agents.middleware import HumanInTheLoopMiddleware  # noqa: E402
from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402

from langstage_core import SessionAdapter  # noqa: E402
from langstage_core.agui import (  # noqa: E402
    build_agent,
    collect_chunk_frames,
    collect_event_frames,
    iter_event_frames,
)
from langstage_core.resume import InvalidDecisionError  # noqa: E402
from langstage_core.tasks import InMemoryTaskStore, TaskRunner  # noqa: E402

SENT: list = []


class Fake(BaseChatModel):
    """Keyless: asks to email ``who``, then reports the tool result."""

    who: str

    @property
    def _llm_type(self):
        return "fake"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        last = messages[-1]
        msg = AIMessage(last.content) if last.type == "tool" else AIMessage(
            "", tool_calls=[{"name": "send_email", "args": {"to": self.who}, "id": f"c-{self.who}"}]
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def send_email(to: str) -> str:
    """Send an email."""
    SENT.append(to)
    return f"sent to {to}"


def _graph():
    b = StateGraph(MessagesState)
    for who in ("alice", "bob"):
        worker = create_agent(
            Fake(who=who), tools=[send_email],
            middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_email": True})],
        )
        b.add_node(who, worker)
        b.add_edge(START, who)
        b.add_edge(who, END)
    return b.compile(checkpointer=InMemorySaver())


APPROVE = {"decisions": [{"type": "approve"}]}


@pytest.fixture(autouse=True)
def _clear():
    SENT.clear()


async def _pause(agent, thread):
    frames = [f async for f in iter_event_frames(agent, "email both", thread)]
    return [f for f in frames if f["type"] == "interrupt"]


def test_each_interrupt_frame_carries_its_id_and_a_keyed_answer_works(caplog):
    async def go():
        agent = build_agent(_graph())
        interrupts = await _pause(agent, "t1")
        ids = [f["interrupt_id"] for f in interrupts]
        assert len(ids) == 2 and all(ids) and len(set(ids)) == 2
        assert sorted(f["action_requests"][0]["args"]["to"] for f in interrupts) == ["alice", "bob"]
        caplog.clear()
        r = await collect_event_frames(agent, "", "t1", resume={i: APPROVE for i in ids})
        assert r.outcome == "complete", r.error
        assert sorted(SENT) == ["alice", "bob"]
        # Rides resume[] (one entry per id), not the deprecated legacy wire.
        assert "deprecated" not in caplog.text

    asyncio.run(go())


def test_chunk_wire_carries_ids_and_lists_every_interrupt():
    async def go():
        agent = build_agent(_graph())
        r = await collect_chunk_frames(agent, "email both", "t2")
        assert r.outcome == "interrupted"
        assert len(r.interrupts) == 2 and all(i["interrupt_id"] for i in r.interrupts)
        assert r.interrupt == r.interrupts[-1]

    asyncio.run(go())


def test_an_unkeyed_answer_is_refused_and_names_the_ids():
    async def go():
        agent = build_agent(_graph())
        ids = [f["interrupt_id"] for f in await _pause(agent, "t3")]
        r = await collect_event_frames(agent, "", "t3", resume=APPROVE)
        assert r.outcome == "error"
        assert r.error.startswith("InvalidDecisionError") and all(i in r.error for i in ids)
        assert SENT == []
        # Still answerable: nothing reached the graph.
        r = await collect_event_frames(agent, "", "t3", resume={i: APPROVE for i in ids})
        assert r.outcome == "complete" and sorted(SENT) == ["alice", "bob"]

    asyncio.run(go())


def test_each_keyed_answer_is_checked_against_its_own_request():
    async def go():
        agent = build_agent(_graph())
        ids = [f["interrupt_id"] for f in await _pause(agent, "t4")]
        bad = {ids[0]: APPROVE, ids[1]: {"decisions": [{"type": "approve"}] * 2}}
        r = await collect_event_frames(agent, "", "t4", resume=bad)
        assert r.outcome == "error" and ids[1] in r.error and SENT == []

    asyncio.run(go())


def test_a_partial_answer_leaves_the_other_approval_pending():
    async def go():
        agent = build_agent(_graph())
        ids = [f["interrupt_id"] for f in await _pause(agent, "t5")]
        r = await collect_event_frames(agent, "", "t5", resume={ids[0]: APPROVE})
        assert r.outcome == "interrupted"
        assert [i["interrupt_id"] for i in r.interrupts] == [ids[1]]
        assert len(SENT) == 1

    asyncio.run(go())


def test_task_runner_shows_every_approval_and_takes_keyed_decisions():
    async def go():
        runner = TaskRunner(SessionAdapter(graph=_graph()), InMemoryTaskStore())
        await runner.start()
        try:
            tid = await runner.enqueue(title="t", prompt="email both")

            async def settle():
                while (t := await runner.store.get(tid))["state"] in ("queued", "ongoing"):
                    await asyncio.sleep(0.02)
                return t

            t = await settle()
            assert t["state"] == "review_needed"
            assert sorted(i["action_requests"][0]["args"]["to"] for i in t["interrupt"]["interrupts"]) == ["alice", "bob"]
            with pytest.raises(InvalidDecisionError, match="2 approvals"):
                await runner.resume(tid, APPROVE["decisions"])
            assert (await runner.store.get(tid))["state"] == "review_needed"
            with pytest.raises(InvalidDecisionError, match="no pending approval"):
                await runner.resume(tid, {"nope": APPROVE["decisions"]})
            ok = await runner.resume(
                tid, {i["interrupt_id"]: APPROVE["decisions"] for i in t["interrupt"]["interrupts"]}
            )
            assert ok
            t = await settle()
            assert t["state"] == "done", t["error"]
            assert sorted(SENT) == ["alice", "bob"]
            assert t.get("interrupt") is None
        finally:
            await runner.shutdown()

    asyncio.run(go())


class _StrictStore(InMemoryTaskStore):
    """A store that, like the web stage's SQLite one, refuses unknown task fields."""

    # The columns the web stage's SqliteTaskStore has; a new task field breaks it.
    _FIELDS = {"task_id", "parent_id", "title", "prompt", "agent_spec", "state", "thread_id",
               "created_at", "started_at", "finished_at", "result", "artifacts", "error",
               "interrupt"}

    async def create(self, task):
        assert set(task) <= self._FIELDS, set(task) - self._FIELDS
        return await super().create(task)

    async def update(self, task_id, **fields):
        assert set(fields) <= self._FIELDS, set(fields) - self._FIELDS
        return await super().update(task_id, **fields)


def test_every_approval_fits_a_store_with_fixed_columns():
    async def go():
        runner = TaskRunner(SessionAdapter(graph=_graph()), _StrictStore())
        await runner.start()
        try:
            tid = await runner.enqueue(title="t", prompt="email both")
            while (t := await runner.store.get(tid))["state"] in ("queued", "ongoing"):
                await asyncio.sleep(0.02)
            assert t["state"] == "review_needed", t["error"]
            assert len(t["interrupt"]["interrupts"]) == 2
        finally:
            await runner.shutdown()

    asyncio.run(go())
