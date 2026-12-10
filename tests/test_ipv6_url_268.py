"""Served URLs bracket an IPv6 host (gh #268).

``langstage-agui --host ::1`` printed ``http://::1:8050/``, which isn't a valid URL.
"""
from urllib.parse import urlsplit

import pytest

from langstage_core.host import http_url


@pytest.mark.parametrize("host,expected", [
    ("::1", "http://[::1]:8050/"),
    ("::", "http://[::]:8050/"),
    ("fe80::1%eth0", "http://[fe80::1%eth0]:8050/"),
    ("[::1]", "http://[::1]:8050/"),
    ("127.0.0.1", "http://127.0.0.1:8050/"),
    ("localhost", "http://localhost:8050/"),
])
def test_http_url(host, expected):
    assert http_url(host, 8050) == expected


def test_path_and_port_parse():
    url = http_url("::1", 8141, "/agent")
    assert url == "http://[::1]:8141/agent"
    assert urlsplit(url).port == 8141 and urlsplit(url).hostname == "::1"
    assert http_url("localhost", 1, "agent") == "http://localhost:1/agent"


def test_cannot_serve_line_is_bracketed(tmp_path, monkeypatch, capsys):
    pytest.importorskip("ag_ui_langgraph", reason="needs the 'agui' extra")
    from langstage_core import agui
    from langstage_core.agui import __main__ as m

    monkeypatch.setenv("LANGSTAGE_CONFIG_HOME", str(tmp_path / "h"))
    monkeypatch.chdir(tmp_path)

    def boom(*a, **k):
        raise OSError("Address family not supported by protocol")

    monkeypatch.setattr(agui, "_bind_socket", boom)
    rc = m.main(["--demo", "--host", "::1", "--port", "8141"])
    err = capsys.readouterr().err
    assert rc != 0
    assert "http://[::1]:8141/" in err and "http://::1:" not in err
