"""The README's first example runs as shown, and sends only what was approved."""

import asyncio
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")
pytest.importorskip("langchain.chat_models", reason="needs the 'real' extra")

from langchain_core.language_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.types import interrupt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "examples" / "overdue_reminders.py"


def run(tmp_path, *answers):
    env = {k: v for k, v in os.environ.items() if k != "MODEL"}
    done = subprocess.run(
        [sys.executable, str(SCRIPT)], input="\n".join(answers) + "\n", cwd=tmp_path,
        env={**env, "PYTHONIOENCODING": "utf-8"}, capture_output=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout, {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "outbox").iterdir()}


def test_the_readme_shows_what_it_prints(tmp_path):
    out, sent = run(tmp_path, "y", "n")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    [shown] = [b for b in re.findall(r"```text\n(.*?)```", readme, re.S) if "overdue" in b]
    # Typed answers aren't in the captured output.
    assert out.split() == re.sub(r"(text\]) [yn]$", r"\1", shown, flags=re.M).split()
    assert list(sent) == ["ap@acme.example.txt"]


def test_a_typed_text_replaces_the_draft(tmp_path):
    out, sent = run(tmp_path, "n", "Just a nudge.")
    assert out.rstrip().endswith("Sent: owner@cornercafe.example")
    assert sent["owner@cornercafe.example.txt"].endswith("\n\nJust a nudge.\n")


@pytest.fixture
def host(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    monkeypatch.delitem(sys.modules, "overdue_reminders", raising=False)
    monkeypatch.delenv("MODEL", raising=False)
    yield importlib.import_module("overdue_reminders")
    sys.modules.pop("overdue_reminders", None)


def test_the_loop_prints_streamed_text_as_text(host, capsys):
    # gh #304: readers are told to copy the loop, and their graph streams.
    model = GenericFakeChatModel(messages=iter([AIMessage("Hello from a model")]))
    builder = StateGraph(MessagesState)
    builder.add_node("chat", lambda state: {"messages": [model.invoke(state["messages"])]})
    builder.add_edge(START, "chat")
    host.graph = builder.compile()
    asyncio.run(host.main())
    assert capsys.readouterr().out == "Hello from a model\n"


def test_drafts_from_a_model_are_shown_once(host, capsys, monkeypatch, tmp_path):
    drafts = iter([AIMessage("First draft text"), AIMessage("Second draft text")])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL", "fake:model")
    monkeypatch.setattr(
        "langchain.chat_models.init_chat_model", lambda name: GenericFakeChatModel(messages=drafts))
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    asyncio.run(host.main())
    out = capsys.readouterr().out
    assert out.count("First draft text") == out.count("Second draft text") == 1
    assert out.count("draft") == 2


@pytest.mark.parametrize("typed, got", [("y", True), ("n", False), ("6", "6")])
def test_the_loop_answers_a_plain_question(host, capsys, monkeypatch, typed, got):
    asked = []
    builder = StateGraph(MessagesState)
    builder.add_node("ask", lambda state: {"messages": [AIMessage(f"got {interrupt('How many?')!r}")]})
    builder.add_edge(START, "ask")
    host.graph = builder.compile()
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or typed)
    asyncio.run(host.main())
    assert "How many?" in asked[0]
    assert f"got {got!r}" in capsys.readouterr().out
