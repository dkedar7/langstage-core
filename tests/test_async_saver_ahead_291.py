"""A checkpoint that is ahead of the reader doesn't replace the tool's own events (gh #291).

With an async SQLite saver the flush after an earlier step found the tool's result in the
checkpoint and sent it before the tool's events were read: no artifact, no duration, and on a
resumed turn a ``tool_start`` after its own ``tool_end``.
"""
import uuid

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")
pytest.importorskip("langgraph.checkpoint.sqlite.aio", reason="needs langgraph-checkpoint-sqlite")
pytest.importorskip("langchain.agents.middleware", reason="needs langchain")

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, TodoListMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from langstage_core import decisions_resume
from langstage_core.agui import build_agent, iter_event_frames


class Scripted(BaseChatModel):
    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        def call(name, **args):
            return {"name": name, "args": args, "id": uuid.uuid4().hex}

        if messages[-1].type == "tool":
            msg = AIMessage("done")
        elif "delete" in messages[-1].content:
            msg = AIMessage("", tool_calls=[
                call("write_todos", todos=[{"content": "Clean", "status": "in_progress"}]),
                call("delete_file", path="old.txt")])
        else:
            msg = AIMessage("", tool_calls=[call("show")])
        return ChatResult(generations=[ChatGeneration(message=msg)])


@tool(response_format="content_and_artifact")
def show():
    "Show a page."
    return "Displayed", {"html": "<h1>hi</h1>"}


@tool
def delete_file(path: str) -> str:
    "Delete a file."
    return f"deleted {path}"


class Html:
    tool_name = "show"
    extracted_type = "html"

    def extract(self, content):
        return content if isinstance(content, dict) else None


def agent(saver):
    return build_agent(create_agent(
        Scripted(), tools=[show, delete_file], checkpointer=saver,
        middleware=[TodoListMiddleware(), HumanInTheLoopMiddleware(interrupt_on={"delete_file": True})]))


@pytest.fixture(params=["memory", "sqlite"])
async def saver(request):
    if request.param == "memory":
        yield InMemorySaver()
    else:
        async with AsyncSqliteSaver.from_conn_string(":memory:") as s:
            yield s


async def frames(a, message, thread, **kw):
    return [f async for f in iter_event_frames(a, message, thread, **kw)]


async def test_a_tool_result_keeps_its_artifact_and_duration(saver):
    a = agent(saver)
    for i in range(3):
        got = await frames(a, "show it", f"t{i}", extractors=[Html()])
        assert [f["data"] for f in got if f["type"] == "extraction"] == [{"html": "<h1>hi</h1>"}]
        ends = [f for f in got if f["type"] == "tool_end"]
        assert len(ends) == 1 and ends[0]["duration_ms"] is not None
        assert "".join(f["content"] for f in got if f["type"] == "content") == "done"


async def test_no_call_starts_after_it_ended_on_reject(saver):
    a = agent(saver)
    for i in range(3):
        await frames(a, "delete it", f"t{i}")
        got = await frames(a, "", f"t{i}", resume=decisions_resume([{"type": "reject"}]))
        tools = [(f["type"], f["name"]) for f in got if f["type"].startswith("tool_")]
        assert tools == [("tool_end", "delete_file"),
                         ("tool_start", "write_todos"), ("tool_end", "write_todos")]
