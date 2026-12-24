"""A message sent while an approval is pending is flagged, not silently dropped (gh #276).

The adapter raises the pending interrupt again and never adds the message to the
thread. The frames now say so (``message_dropped: true`` on the ``interrupt`` and
``complete`` frames), so a caller can tell the user to answer the approval first.
"""

import asyncio

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")

from langstage_core.agui import (  # noqa: E402
    build_agent,
    collect_chunk_frames,
    collect_event_frames,
    iter_chunk_frames,
    iter_event_frames,
)
from langstage_core.demo.tools import create_tool_demo_agent  # noqa: E402


def test_event_wire_marks_a_message_sent_during_a_pending_approval():
    async def go():
        agent = build_agent(create_tool_demo_agent())
        first = [f async for f in iter_event_frames(agent, "ask me", "t1")]
        assert not any(f.get("message_dropped") for f in first)
        second = [f async for f in iter_event_frames(agent, "use staging instead", "t1")]
        kinds = {f["type"]: f for f in second}
        assert kinds["interrupt"]["message_dropped"] is True
        assert kinds["complete"] == {"type": "complete", "outcome": "interrupted",
                                     "message_dropped": True}
        r = await collect_event_frames(agent, "", "t1", resume={"decisions": [{"type": "approve"}]})
        assert r.outcome == "complete" and r.message_dropped is False

    asyncio.run(go())


def test_chunk_wire_and_collectors_mark_it_too():
    async def go():
        agent = build_agent(create_tool_demo_agent())
        r = await collect_chunk_frames(agent, "ask me", "t2")
        assert r.outcome == "interrupted" and r.message_dropped is False
        chunks = [c async for c in iter_chunk_frames(agent, "hello?", "t2")]
        assert chunks[-1] == {"status": "complete", "outcome": "interrupted", "message_dropped": True}
        assert any(c.get("interrupt", {}).get("message_dropped") for c in chunks)
        r = await collect_event_frames(agent, "still there?", "t2")
        assert r.message_dropped is True and r.outcome == "interrupted"

    asyncio.run(go())


def test_a_normal_turn_has_no_marker():
    async def go():
        agent = build_agent(create_tool_demo_agent())
        frames = [f async for f in iter_event_frames(agent, "hello", "t3")]
        assert not any("message_dropped" in f for f in frames)

    asyncio.run(go())
