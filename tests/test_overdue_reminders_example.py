"""The README's first example runs as shown, and sends only what was approved."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")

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
