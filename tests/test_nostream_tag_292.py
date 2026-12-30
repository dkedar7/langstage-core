"""A model call tagged ``nostream`` isn't part of the reply, as in LangGraph (gh #292)."""
import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")

from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from langstage_core.agui import build_agent, collect_event_frames


def model(message, tags):
    message = message if isinstance(message, AIMessage) else AIMessage(message)
    return GenericFakeChatModel(messages=iter([message]), tags=tags)


class State(MessagesState):
    topic: str


async def reply(tags, *, keep=False):
    def classify(state):
        out = model("BILLING", tags).invoke("Classify")
        return {"messages": [out]} if keep else {"topic": out.content}

    def answer(state):
        return {"messages": [model("On its way.", []).invoke("Answer")]}

    g = StateGraph(State)
    g.add_node("classify", classify)
    g.add_node("answer", answer)
    g.add_edge(START, "classify")
    g.add_edge("classify", "answer")
    g.add_edge("answer", END)
    return (await collect_event_frames(build_agent(g.compile()), "where is it?", "t")).text


async def test_a_nostream_call_is_left_out():
    assert await reply(["nostream"]) == "On its way."


async def test_an_untagged_call_still_streams():
    assert "BILLING" in await reply([])


async def test_a_nostream_message_the_node_returns_is_sent_once():
    assert (await reply(["nostream"], keep=True)).count("BILLING") == 1
