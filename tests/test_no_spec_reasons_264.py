"""``langstage-agui`` names a typo'd agent key instead of a bare "no agent spec" (gh #264).

``[agent] spce`` or a top-level ``spec`` in langstage.toml is ignored, so no spec
resolves. The error used to say "add [agent].spec to langstage.toml", the key the user
thinks they wrote. ``HostConfig.no_spec_reasons()`` names the key and the fix, and
``--verify`` / ``-m`` / serve print it.
"""

import pytest

from langstage_core.agui.__main__ import main
from langstage_core.host import HostConfig


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("LANGSTAGE_CONFIG_HOME", str(tmp_path / "empty_home"))
    for var in ("LANGSTAGE_AGENT_SPEC", "DEEPAGENT_AGENT_SPEC"):
        monkeypatch.delenv(var, raising=False)
    d = tmp_path / "p3"
    d.mkdir()
    monkeypatch.chdir(d)
    return d


@pytest.mark.parametrize(
    "toml,key,hint",
    [
        ('[agent]\nspce = "my_agent.py:graph"\n', "agent.spce", "agent.spec"),
        ('spec = "my_agent.py:graph"\n', "spec", "agent.spec"),
        ('[agents]\nspec = "my_agent.py:graph"\n', "agents.spec", "agent.spec"),
    ],
    ids=["typo", "top-level", "agents-table"],
)
@pytest.mark.parametrize("argv", [["--verify"], ["-m", "hi"], []], ids=["verify", "message", "serve"])
def test_the_error_names_the_key(project, capsys, toml, key, hint, argv):
    (project / "langstage.toml").write_text(toml, encoding="utf-8")
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert f"./langstage.toml has {key} (did you mean {hint}?)" in err
    assert "[agent] spec = " in err
    assert "or add [agent].spec to langstage.toml" not in err


def test_no_config_keeps_the_generic_error(project, capsys):
    assert main(["--verify"]) == 1
    assert "or add [agent].spec to langstage.toml" in capsys.readouterr().err


def test_an_unrelated_unknown_key_keeps_the_generic_error(project, capsys):
    (project / "langstage.toml").write_text('[server]\nprot = 8000\n', encoding="utf-8")
    assert main(["--verify"]) == 1
    assert "or add [agent].spec to langstage.toml" in capsys.readouterr().err


def test_no_reasons_once_a_spec_resolves(project):
    (project / "langstage.toml").write_text(
        '[agent]\nspec = "a.py:graph"\nspce = "b.py:graph"\n', encoding="utf-8"
    )
    assert HostConfig.resolve().no_spec_reasons() == []


def test_the_helper_is_shared(project):
    (project / "langstage.toml").write_text('[agent]\nspce = "x.py:graph"\n', encoding="utf-8")
    assert HostConfig.resolve().no_spec_reasons() == ["./langstage.toml has agent.spce (did you mean agent.spec?)"]
