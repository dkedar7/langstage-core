"""Tool arguments in the name-bearing model chunk must reach the live frame."""
import pytest
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.chat_models import agenerate_from_stream
from langchain_core.messages import AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGenerationChunk

from langstage_core.agui import iter_event_frames


@pytest.mark.parametrize("fragments", [('{"a":17,"b":25}',), ('{"a":17', ',"b":25}'), ('', '{"a":17,"b":25}')])
async def test_tool_args_including_initial_chunk(fragments):
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    class Model(BaseChatModel):
        @property
        def _llm_type(self):
            return "initial-tool-args-test"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, *args, **kwargs):
            raise NotImplementedError

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            return await agenerate_from_stream(self._astream(messages, stop=stop, **kwargs))

        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            if isinstance(messages[-1], ToolMessage):
                yield ChatGenerationChunk(message=AIMessageChunk(content=str(messages[-1].content)))
                return
            for i, args in enumerate(fragments):
                yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
                    {"name": "add" if i == 0 else None, "id": "call_one" if i == 0 else None,
                     "args": args, "index": 0}
                ]))

    graph = create_agent(Model(), tools=[add])
    frames = [f async for f in iter_event_frames(graph, "add", "initial-args")]
    calls = [f for f in frames if f["type"] == "tool_start"]
    assert [(c["name"], c["args"]) for c in calls] == [("add", {"a": 17, "b": 25})], frames
    assert any(f["type"] == "content" and "42" in f["content"] for f in frames)
