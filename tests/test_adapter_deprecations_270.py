"""Upstream deprecations raised inside ag_ui_langgraph stay off the user's stderr (gh #270)."""

import subprocess
import sys
import warnings

import pytest

pytest.importorskip("ag_ui_langgraph")
pytest.importorskip("fastapi")

from langstage_core.agui import _quiet_adapter_deprecations, run_turn  # noqa: E402
from langstage_core.demo.tools import graph  # noqa: E402


def _warn_from(module: str) -> list:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        _quiet_adapter_deprecations()
        warnings.warn_explicit(
            "old API", DeprecationWarning, f"{module}.py", 1, module=module
        )
    return caught


def test_a_deprecation_from_the_adapter_is_hidden():
    assert _warn_from("ag_ui_langgraph.agent") == []
    assert _warn_from("ag_ui_langgraph") == []


def test_a_deprecation_from_the_users_code_still_shows():
    assert len(_warn_from("my_agent")) == 1
    assert len(_warn_from("ag_ui_langgraph_extra")) == 1


def test_a_demo_turn_emits_nothing_from_the_adapter():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        result = run_turn(graph, "hello")
    assert result.text
    leaked = [w for w in caught if "ag_ui_langgraph" in w.filename.replace("\\", "/")]
    assert leaked == [], [str(w.message) for w in leaked]


def test_a_fresh_process_turn_prints_no_adapter_warning():
    code = (
        "from langstage_core.agui import run_turn\n"
        "from langstage_core.demo.tools import graph\n"
        "print(run_turn(graph, 'hello').text)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ag_ui_langgraph" not in proc.stderr
    assert "DeprecationWarning" not in proc.stderr
