"""``~/.deepagents/config.toml`` is Deep Agents Code's own config (gh #283).

LangStage read it as its legacy global config and told the user to rename it, which
loses their dcode settings.
"""
import pytest

from langstage_core.host import HostConfig
from langstage_core.host import config as core_config


@pytest.fixture
def home(tmp_path, monkeypatch):
    for var in ("LANGSTAGE_CONFIG_HOME", "DEEPAGENTS_CONFIG_HOME",
                "LANGSTAGE_SUPPRESS_LEGACY_NOTICE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(core_config, "GLOBAL_TOML", tmp_path / ".langstage" / "config.toml")
    monkeypatch.setattr(core_config, "LEGACY_GLOBAL_TOML", tmp_path / ".deepagents" / "config.toml")
    monkeypatch.setattr(core_config, "_warned_legacy_toml", set())
    (tmp_path / ".deepagents").mkdir()
    (tmp_path / "work").mkdir()
    return tmp_path


def resolve(home, text):
    (home / ".deepagents" / "config.toml").write_text(text, encoding="utf-8")
    return HostConfig.resolve(env={}, toml_start=home / "work")


@pytest.mark.parametrize("text", [
    '[models]\ndefault = "openai:gpt-4o-mini"\n\n[ui]\ntheme = "langchain-light"\ntitle = "x"\n',
    "not toml [",
])
def test_dcode_config_is_left_alone(home, capsys, text):
    cfg = resolve(home, text)
    assert cfg.title == HostConfig().title
    assert not cfg._toml_paths and not cfg.malformed_toml()
    assert capsys.readouterr().err == ""


def test_langstage_settings_left_there_get_one_note_to_copy(home, capsys):
    text = "[server]\nport = 9001\n"
    assert resolve(home, text).port == 8050
    resolve(home, text)
    err = capsys.readouterr().err
    assert err.count("is no longer read") == 1
    assert "copy your LangStage settings" in err and "rename" not in err


def test_no_note_once_the_new_file_exists(home, capsys):
    (home / ".langstage").mkdir()
    (home / ".langstage" / "config.toml").write_text("[server]\nport = 9002\n", encoding="utf-8")
    assert resolve(home, "[server]\nport = 9001\n").port == 9002
    assert capsys.readouterr().err == ""
