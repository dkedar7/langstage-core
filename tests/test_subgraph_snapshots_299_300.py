"""A snapshot sent while the graph is running doesn't end the turn (gh #299, #300).

With an agent added as a node, ag-ui-langgraph sends a messages snapshot each time a
different subgraph starts to stream. Core took each one for the end of the turn: it stopped
keeping parallel messages apart, and it sent results the checkpoint already had before their
own events, so an approved call was announced again after it had finished.
"""
import asyncio
import uuid

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")
pytest.importorskip("langchain.agents.middleware", reason="needs langchain")

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from langstage_core import decisions_resume
from langstage_core.agui import build_agent, iter_chunk_frames, iter_event_frames

REPLIES = {"pros": "Cheap, fast and quiet. ", "cons": "Small battery, no warranty. "}


class Talker(BaseChatModel):
    reply: str
    thinks: bool = False

    @property
    def _llm_type(self):
        return "talker"

    def _generate(self, *a, **k):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.reply))])

    async def _astream(self, *a, **k):
        for word in self.reply.split():
            await asyncio.sleep(0.005)
            extra = {"reasoning_content": word + " "} if self.thinks else {}
            yield ChatGenerationChunk(message=AIMessageChunk(
                "" if self.thinks else word + " ", additional_kwargs=extra))
        if self.thinks:
            yield ChatGenerationChunk(message=AIMessageChunk("done"))


class Mailer(BaseChatModel):

    @property
    def _llm_type(self):
        return "mailer"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        last = messages[-1]
        msg = AIMessage(last.content) if last.type == "tool" else AIMessage("", tool_calls=[
            {"name": "send_email", "args": {"to": "alice"}, "id": uuid.uuid4().hex}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def send_email(to: str) -> str:
    """Send an email."""
    return f"sent to {to}"


def fan(nodes, saver=None):
    b = StateGraph(MessagesState)
    for name, node in nodes.items():
        b.add_node(name, node)
        b.add_edge(START, name)
    return build_agent(b.compile(checkpointer=saver or InMemorySaver()))


@pytest.fixture(params=["memory", "sqlite"])
async def saver(request):
    if request.param == "memory":
        yield InMemorySaver()
    else:
        aio = pytest.importorskip("langgraph.checkpoint.sqlite.aio")
        async with aio.AsyncSqliteSaver.from_conn_string(":memory:") as s:
            yield s


@pytest.mark.parametrize("wire,key", [(iter_event_frames, "content"), (iter_chunk_frames, "chunk")])
async def test_parallel_agents_arrive_one_after_the_other(saver, wire, key):
    agent = fan({n: create_agent(Talker(reply=r), tools=[]) for n, r in REPLIES.items()}, saver)
    got = [(f["message_id"], f[key]) async for f in wire(agent, "x", "t") if f.get(key)]
    ids = list(dict.fromkeys(mid for mid, _ in got))
    assert len(ids) == 2 and [mid for mid, _ in got] == sorted((m for m, _ in got), key=ids.index)
    assert sorted("".join(t for m, t in got if m == mid) for mid in ids) == sorted(REPLIES.values())


@pytest.mark.parametrize("nodes", [1, 2])
async def test_an_approved_call_starts_once_and_then_ends(saver, nodes):
    agent = fan({f"mailer{i}": create_agent(
        Mailer(), tools=[send_email],
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_email": True})],
    ) for i in range(nodes)}, saver)
    for turn in range(3):
        asked = [f async for f in iter_event_frames(agent, "go", f"t{turn}") if f["type"] == "interrupt"]
        assert len(asked) == nodes
        answer = decisions_resume([{"type": "approve"}])
        resume = answer if nodes == 1 else {f["interrupt_id"]: answer for f in asked}
        got = [f async for f in iter_event_frames(agent, "", f"t{turn}", resume=resume)]
        calls: dict = {}
        for f in got:
            if f["type"].startswith("tool_"):
                calls.setdefault(f["id"], []).append(f["type"])
        assert calls and all(seq in (["tool_start", "tool_end"], ["tool_end"]) for seq in calls.values())
        assert all(f["duration_ms"] is not None for f in got if f["type"] == "tool_end")
        text = "".join(f["content"] for f in got if f["type"] == "content")
        assert text == "sent to alice" * nodes and got[-1]["type"] == "complete"


async def test_reasoning_is_labelled_with_the_node_that_thought_it():
    def node(reply):
        async def run(state):
            return {"messages": [await Talker(reply=reply, thinks=True).ainvoke("hi")]}
        return run

    agent = fan({n: node(r) for n, r in REPLIES.items()})
    thought: dict = {}
    async for f in iter_event_frames(agent, "x", "t"):
        if f["type"] == "reasoning":
            thought[f["node"]] = thought.get(f["node"], "") + f["content"]
    assert thought == REPLIES
