"""Rich inline content reaches the extractor (gh langstage#260).

A ``content_and_artifact`` tool keeps its display data in the artifact (off the
model's context), and core passed only the text content to ``extract()``, so
``DisplayInlineExtractor`` never fired for the web stage's bundled ``display_inline``.
A tool of another name returning the display shape was ignored, too.
"""

import asyncio
import json

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")

from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode  # noqa: E402

from langstage_core import DisplayInlineExtractor, GenericToolExtractor  # noqa: E402
from langstage_core.agui import (  # noqa: E402
    build_agent,
    collect_chunk_frames,
    collect_event_frames,
)

SHAPE = {"type": "display_inline", "display_type": "html", "data": "<h1>HELLO</h1>",
         "title": "Bundled", "status": "success"}


@tool(response_format="content_and_artifact")
def display_inline(file_path: str):
    """Show a file inline."""
    return "Displayed html inline: Bundled", SHAPE


@tool
def my_chart(x: str) -> str:
    """Own tool that returns the display shape as JSON."""
    return json.dumps(SHAPE)


@tool
def plain(x: str) -> str:
    """Nothing to display."""
    return "just text"


def _graph(name):
    def call(s):
        return {"messages": [AIMessage("", tool_calls=[
            {"name": name, "args": {"file_path": "a.html"} if name == "display_inline" else {"x": "1"},
             "id": f"c{len(s['messages'])}"}])]}

    g = StateGraph(MessagesState)
    g.add_node("call", call)
    g.add_node("tools", ToolNode([display_inline, my_chart, plain]))
    g.add_node("say", lambda s: {"messages": [AIMessage("done")]})
    g.add_edge(START, "call")
    g.add_edge("call", "tools")
    g.add_edge("tools", "say")
    g.add_edge("say", END)
    return g.compile()


@pytest.mark.parametrize("collect", [collect_event_frames, collect_chunk_frames])
def test_artifact_of_a_content_and_artifact_tool_reaches_the_extractor(collect):
    r = asyncio.run(collect(build_agent(_graph("display_inline")), "go", "t",
                            extractors=[DisplayInlineExtractor()]))
    assert r.extractions == [{"tool_name": "display_inline", "extracted_type": "display_inline",
                              "data": SHAPE}]


@pytest.mark.parametrize("collect", [collect_event_frames, collect_chunk_frames])
def test_a_tool_of_another_name_returning_the_shape_gets_the_card(collect):
    r = asyncio.run(collect(build_agent(_graph("my_chart")), "go", "t",
                            extractors=[DisplayInlineExtractor(), GenericToolExtractor()]))
    assert [(e["tool_name"], e["extracted_type"]) for e in r.extractions] == [
        ("my_chart", "display_inline")]
    assert r.extractions[0]["data"] == SHAPE


def test_other_tools_still_fall_back_to_the_generic_extractor():
    r = asyncio.run(collect_event_frames(build_agent(_graph("plain")), "go", "t",
                                         extractors=[DisplayInlineExtractor(), GenericToolExtractor()]))
    assert [e["extracted_type"] for e in r.extractions] == [GenericToolExtractor.extracted_type]


def test_no_extractor_no_frame():
    r = asyncio.run(collect_event_frames(build_agent(_graph("display_inline")), "go", "t"))
    assert r.extractions == []
