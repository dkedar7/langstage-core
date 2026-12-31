"""agui CLI: --version and host/port consistency (dogfood cluster 3).

These paths return before importing the AG-UI server, so they don't need the
[agui] extra. Regression: `--show-config` advertised localhost:8050 while the
server actually bound 127.0.0.1:8000 — the shown config and the real bind
disagreed. host/port now come from the resolved HostConfig (CLI flags override),
so --show-config reflects exactly what serve() binds.
"""
import pytest

import langstage_core.agui as agui_pkg
from langstage_core.agui.__main__ import main


# A real compiled graph for the serve happy path: since gh #247 main() builds the agent
# before the banner, so a stand-in object (a dict, ``object()``) is refused there.
_COMPILED_GRAPH_MODULE = (
    "from langgraph.graph import StateGraph, MessagesState, START, END\n"
    "_g = StateGraph(MessagesState)\n"
    "_g.add_node('the_real_node', lambda s: {})\n"
    "_g.add_edge(START, 'the_real_node')\n"
    "_g.add_edge('the_real_node', END)\n"
    "graph = _g.compile()\n"
)


class _FakeSock:
    """Stands in for the pre-bound listening socket main() hands serve() (gh #143)."""

    closed = False

    def close(self):
        self.closed = True


def test_version_returns_zero_and_prints_pkg(capsys):
    rc = main(["--version"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "langstage-core" in out


def test_show_config_reflects_port_override(capsys):
    rc = main(["--port", "9123", "--host", "0.0.0.0", "--show-config"])
    assert rc == 0
    out = capsys.readouterr().out
    # The CLI flags appear as overrides — the same values serve() will bind.
    assert "9123" in out
    assert "0.0.0.0" in out
    assert "[override]" in out


def test_show_config_reflects_agent_override(capsys):
    # gh #60: --show-config resolved without the --agent override and reported
    # agent_spec = None while serve() honored the flag (advertised != honored).
    # --agent is now applied before the --show-config branch, so the shown config
    # matches the real run.
    rc = main(["--show-config", "--agent", "my_agent.py:graph"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "my_agent.py:graph" in out
    assert "[override]" in out


def test_show_config_default_host_port_present(capsys):
    rc = main(["--show-config"])
    assert rc == 0
    out = capsys.readouterr().out
    # host/port are shown (from HostConfig) — what the server will bind by default.
    assert "host" in out and "port" in out


def test_demo_show_config_resolves_echo_spec(capsys):
    # Bare --demo is unchanged: it serves the echo stub.
    rc = main(["--demo", "--show-config"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "langstage_core.demo.stub:graph" in out


def test_demo_tools_show_config_resolves_tools_spec(capsys):
    # gh #99: --demo=tools serves the rich-frame demo instead of the echo stub.
    rc = main(["--demo=tools", "--show-config"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "langstage_core.demo.tools:graph" in out


def test_demo_tools_is_still_mutually_exclusive_with_agent(capsys):
    rc = main(["--demo=tools", "--agent", "my_agent.py:graph"])
    assert rc == 64  # a usage error (ADR 0007)
    assert "mutually exclusive" in capsys.readouterr().err


def test_demo_rejects_unknown_value(capsys):
    # An unknown --demo value is an argparse usage error (SystemExit 64, ADR 0007), not a
    # silent fall-through.
    with pytest.raises(SystemExit) as exc:
        main(["--demo=bogus"])
    assert exc.value.code == 64


def test_show_config_omits_keys_the_server_ignores(capsys):
    # The AG-UI server consumes agent_spec/host/port and debug (it gates the error-frame
    # traceback, gh #137); workspace_root/title are inherited but inert on this surface,
    # so --show-config must not advertise them as rows (gh #39) -- only name them on the
    # "not used by this surface" line (gh #145).
    rc = main(["--show-config"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "agent_spec" in out and "host" in out and "port" in out
    assert "debug" in out and "LANGSTAGE_DEBUG" in out
    rows = [ln for ln in out.splitlines() if " = " in ln]
    for inert in ("workspace_root", "title"):
        assert not any(ln.split()[0] == inert for ln in rows), inert
    assert "LANGSTAGE_TITLE" not in out and "LANGSTAGE_WORKSPACE_ROOT" not in out


class TestInvalidSpecFailsBeforeBanner:
    """gh #100: an unloadable --agent spec printed the "Serving '<spec>' over AG-UI
    at <url>" success banner and *then* died with a raw traceback, because the spec
    was only loaded inside serve(). That is the exact fake-success-line-then-traceback
    failure the two sibling paths in the same function already avoid (the missing
    [agui] extra, and the no-spec-at-all `error: no agent spec ...` / exit 2). The
    spec now resolves before the banner: clean one-line `error: ...` on stderr,
    exit 2, no banner, no traceback.
    """

    @pytest.fixture
    def stub_serve(self, monkeypatch):
        """Neutralise the [agui]-extra gate and capture what serve() is handed.

        main() does `from . import ... ensure_available, serve` at call time, so
        patching the package attributes is what the CLI actually resolves.
        """
        calls: list = []
        monkeypatch.setattr(agui_pkg, "ensure_available", lambda: None)
        monkeypatch.setattr(agui_pkg, "serve", lambda graph, **kw: calls.append((graph, kw)))
        # gh #143: main() binds the port before the banner; hand it a dummy socket so
        # these tests never touch a real port.
        monkeypatch.setattr(agui_pkg, "_bind_socket", lambda host, port: _FakeSock())
        return calls

    @pytest.mark.parametrize(
        "spec, needle",
        [
            # The three variants from the issue, one per leaked exception type.
            ("myagent:graph", "No module named 'myagent'"),                    # ModuleNotFoundError
            ("langstage_core.demo.stub:not_a_real_attr", "not_a_real_attr"),   # AttributeError
            ("./no_such_file.py:graph", "Agent file not found"),               # FileNotFoundError
        ],
    )
    def test_unloadable_spec_is_a_clean_stderr_error(self, spec, needle, stub_serve, capsys):
        rc = main(["--agent", spec])
        captured = capsys.readouterr()

        assert rc == 1, "a load failure is a failure (ADR 0007)"
        assert "error: could not load agent" in captured.err
        assert needle in captured.err
        assert "Traceback" not in captured.err, "the raw traceback must not leak"
        # The regression itself: no fake success line claiming the server is up.
        assert "Serving" not in captured.out
        assert stub_serve == [], "serve() must not be reached with a bad spec"
        captured.err.encode("ascii")  # cp1252-safe

    def test_malformed_spec_without_attr_suffix_is_also_clean(self, stub_serve, capsys):
        # load_agent_spec raises ValueError (not Import/Attribute/OSError) when the
        # required ':attr' suffix is missing — same clean treatment, no traceback.
        rc = main(["--agent", "myagent"])
        captured = capsys.readouterr()
        assert rc == 1
        assert "error: could not load agent" in captured.err
        assert "Serving" not in captured.out
        assert stub_serve == []

    def test_valid_spec_still_prints_banner_and_serves_the_loaded_graph(
        self, stub_serve, tmp_path, capsys
    ):
        # The happy path must be untouched: banner still printed, server still started.
        pytest.importorskip("ag_ui_langgraph")
        agent = tmp_path / "good_agent.py"
        agent.write_text(_COMPILED_GRAPH_MODULE)
        spec = f"{agent}:graph"

        rc = main(["--agent", spec, "--port", "9111"])
        out = capsys.readouterr().out

        assert rc == 0
        assert f"Serving {spec!r} over AG-UI at" in out
        assert "9111" in out
        assert len(stub_serve) == 1
        served, kwargs = stub_serve[0]
        # serve() accepts a spec string, a loaded graph or a built agent; it is handed
        # the agent main() built from the already loaded graph, so the spec is not
        # resolved a second time. (Built before the banner since gh #247: an object
        # that isn't a runnable graph no longer gets this far.)
        assert not isinstance(served, str)
        assert agui_pkg._is_langgraph_agent(served)
        assert "the_real_node" in served.graph.nodes
        assert kwargs["port"] == 9111

    def test_spec_module_is_imported_exactly_once(self, stub_serve, tmp_path, capsys):
        """Pre-loading must not double-run the agent module's import side effects.

        A file-path spec gets a fresh unique module name per load, so loading twice
        would execute the module body twice — this pins that it happens once.
        """
        pytest.importorskip("ag_ui_langgraph")
        marker = tmp_path / "imports.log"
        agent = tmp_path / "side_effect_agent.py"
        agent.write_text(
            "from pathlib import Path\n"
            f"Path(r'{marker}').open('a').write('imported\\n')\n"
            + _COMPILED_GRAPH_MODULE
        )

        rc = main(["--agent", f"{agent}:graph"])
        capsys.readouterr()

        assert rc == 0
        assert marker.read_text().count("imported") == 1
        assert len(stub_serve) == 1


class TestMessage:
    """--message: one-shot 'run my prompt and print the reply' (gh #120).

    Uses the keyless tools demo, so these need the agui extra (skip without it).
    """

    def test_message_prints_reply_and_exits_zero(self, capsys):
        pytest.importorskip("ag_ui_langgraph")
        rc = main(["--demo=tools", "--message", "use a tool"])
        out = capsys.readouterr().out
        assert rc == 0
        assert out.strip(), "expected the reply text on stdout"

    def test_message_json_emits_typed_turnresult(self, capsys):
        pytest.importorskip("ag_ui_langgraph")
        import json

        rc = main(["--demo=tools", "-m", "use a tool", "--json"])
        out = capsys.readouterr().out
        assert rc == 0
        data = json.loads(out)
        assert data["outcome"] == "complete"
        assert data["interrupts"] == [] and data["message_dropped"] is False
        assert set(data) >= {
            "text", "outcome", "tool_calls", "extractions", "reasoning", "interrupt", "error",
        }
        assert data["tool_calls"] and data["tool_calls"][0]["name"] == "demo_lookup"

    def test_message_interrupt_exits_two(self, capsys):
        # A HITL turn that pauses -> outcome interrupted -> exit 2 (gh #120), the
        # 0/1/2 vocabulary --verify / no-spec use. "ask me" is the tools-demo trigger.
        pytest.importorskip("ag_ui_langgraph")
        import json

        rc = main(["--demo=tools", "-m", "ask me first", "--json"])
        data = json.loads(capsys.readouterr().out)
        assert data["outcome"] == "interrupted"
        assert rc == 2


class TestShowConfigJsonAndExitCodes:
    """gh #125 (--show-config --json) + #124 (load-fail exit code respects the command)."""

    def test_show_config_json_emits_config_dict(self, capsys):
        import json

        rc = main(["--demo=tools", "--show-config", "--json"])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert "config" in data and "toml" in data
        assert "unknown_keys" in data["toml"]
        assert data["demo"]["agent_spec"] == "langstage_core.demo.tools:graph"

    def test_load_failure_exit_code_respects_command(self, capsys):
        # gh #124: a failed load is "failed"/"error" (exit 1) under --verify / --message,
        # never 2 (which --message reads as interrupted); the serve path too (ADR 0007).
        assert main(["--agent", "/nope/x.py:graph", "--verify"]) == 1
        capsys.readouterr()
        assert main(["--agent", "/nope/x.py:graph", "-m", "hi"]) == 1
        capsys.readouterr()
        assert main(["--agent", "/nope/x.py:graph"]) == 1
        capsys.readouterr()


def test_missing_agui_extra_exit_code_respects_command(monkeypatch, capsys):
    # gh #134: a missing [agui] extra is a "can't run" failure — 1 under --verify /
    # --message (never 2, which --message reads as interrupted), 2 on the serve path,
    # like the agent-load-failure path (#124).
    import langstage_core.agui as agui_pkg

    def _raise():
        raise RuntimeError("AG-UI support needs the 'agui' extra")

    monkeypatch.setattr(agui_pkg, "ensure_available", _raise)
    assert main(["--demo", "--verify"]) == 1
    capsys.readouterr()
    assert main(["--demo", "-m", "hi"]) == 1
    capsys.readouterr()
    assert main(["--demo"]) == 1  # can't start is a failure on the serve path too (ADR 0007)
    capsys.readouterr()


def test_no_spec_and_usage_errors_exit_code_respects_command(monkeypatch, tmp_path, capsys):
    # gh #174: with no agent spec resolved, --verify / --message used to exit 2 — outside
    # --verify's 0/1 and, under --message, the code that means *interrupted*, so a CI gate
    # following the README passed a completely unconfigured agent as a benign HITL pause
    # (fail-open). It's a "can't run" failure -> 1 there, like a bad spec (#124) or a
    # missing extra (#134); the serve path keeps 2 (a can't-start usage error).
    # The --demo/--agent conflict gets the same command-aware treatment.
    monkeypatch.chdir(tmp_path)  # no langstage.toml here
    monkeypatch.delenv("LANGSTAGE_AGENT_SPEC", raising=False)
    monkeypatch.setenv("LANGSTAGE_CONFIG_HOME", str(tmp_path / "no-global"))
    assert main(["--verify"]) == 1
    assert "no agent spec" in capsys.readouterr().err
    assert main(["-m", "smoke"]) == 1
    assert "no agent spec" in capsys.readouterr().err
    assert main([]) == 1  # can't start is a failure on the serve path too (ADR 0007)
    capsys.readouterr()
    # The --demo/--agent conflict is a usage error on every command (ADR 0007).
    assert main(["--demo", "--agent", "x.py:g", "--verify"]) == 64
    capsys.readouterr()
    assert main(["--demo", "--agent", "x.py:g", "-m", "hi"]) == 64
    capsys.readouterr()

class TestNonRunnableAgentUnderMessage:
    """gh #180: an agent object that LOADS but isn't a runnable graph (forgot
    ``.compile()``, a factory function, any other attribute) — --verify reported it as a
    clean one-liner while -m dumped a raw traceback and -m --json printed no JSON."""

    @pytest.fixture
    def uncompiled(self, tmp_path):
        pytest.importorskip("ag_ui_langgraph")
        agent = tmp_path / "uncompiled_agent.py"
        agent.write_text(
            "from langgraph.graph import START, END, MessagesState, StateGraph\n"
            "graph = StateGraph(MessagesState)\n"
            "graph.add_node('a', lambda s: {'messages': []})\n"
            "graph.add_edge(START, 'a'); graph.add_edge('a', END)\n"
        )
        return f"{agent}:graph"

    def test_message_reports_a_clean_error_like_verify(self, uncompiled, capsys, monkeypatch):
        monkeypatch.delenv("LANGSTAGE_DEBUG", raising=False)
        assert main(["--agent", uncompiled, "--verify"]) == 1
        verify_err = capsys.readouterr().err
        rc = main(["--agent", uncompiled, "-m", "hi"])
        captured = capsys.readouterr()
        assert rc == 1
        assert "Traceback" not in captured.err
        assert "error: agent did not complete a turn: TypeError:" in captured.err
        assert "call .compile() on it first" in captured.err
        # the very same line --verify prints
        assert captured.err.strip() == verify_err.strip()

    def test_message_json_emits_a_typed_error_result(self, uncompiled, capsys, monkeypatch):
        import json

        monkeypatch.delenv("LANGSTAGE_DEBUG", raising=False)
        rc = main(["--agent", uncompiled, "-m", "hi", "--json"])
        captured = capsys.readouterr()
        assert rc == 1
        assert "Traceback" not in captured.err
        data = json.loads(captured.out)  # parseable, not empty
        assert data["outcome"] == "error"
        assert "call .compile() on it first" in data["error"]
        assert data["traceback"] is None  # only under LANGSTAGE_DEBUG
        assert set(data) >= {
            "text", "outcome", "tool_calls", "extractions", "reasoning", "interrupt", "error",
        }

    def test_debug_adds_the_traceback(self, uncompiled, capsys, monkeypatch):
        import json

        monkeypatch.setenv("LANGSTAGE_DEBUG", "1")
        assert main(["--agent", uncompiled, "-m", "hi", "--json"]) == 1
        data = json.loads(capsys.readouterr().out)
        assert "Traceback" in data["traceback"]


class TestPortInUseFailsBeforeBanner:
    """gh #143: a port already in use printed the "Serving … at <url>" success banner to
    stdout, THEN uvicorn logged the bind error and the process exited 3. Now: bind
    first, clean one-line stderr, the serve path's can't-start code 2, no banner."""

    def test_busy_port_is_a_clean_error_with_no_banner(self, monkeypatch, capsys):
        import socket

        served: list = []
        monkeypatch.setattr(agui_pkg, "ensure_available", lambda: None)
        monkeypatch.setattr(agui_pkg, "serve", lambda graph, **kw: served.append(kw))
        holder = socket.socket()
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        port = holder.getsockname()[1]
        try:
            rc = main(["--demo", "--host", "127.0.0.1", "--port", str(port)])
        finally:
            holder.close()
        captured = capsys.readouterr()
        assert rc == 1  # can't start (ADR 0007)
        assert "Serving" not in captured.out, "no false-green banner"
        assert f"error: cannot serve at http://127.0.0.1:{port}/" in captured.err
        assert "Traceback" not in captured.err
        assert served == [], "serve() must not be reached when the bind failed"

    def test_free_port_binds_then_announces_and_serves_on_that_socket(self, monkeypatch, capsys):
        seen: list = []
        monkeypatch.setattr(agui_pkg, "ensure_available", lambda: None)
        monkeypatch.setattr(
            agui_pkg, "serve", lambda graph, **kw: seen.append((kw["sock"], kw["sock"].getsockname()))
        )
        import socket

        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]  # a free port (--port 0 is a usage error, gh #210)
        probe.close()
        rc = main(["--demo", "--host", "127.0.0.1", "--port", str(port)])
        assert rc == 0
        assert "Serving" in capsys.readouterr().out
        sock, name = seen[0]
        assert name == ("127.0.0.1", port)  # serve() got the socket main() already bound
        assert sock.fileno() == -1  # ...and main() closed it once serve() returned

    def test_serve_raises_oserror_on_a_busy_port(self):
        """The library entry point binds first too: a clean OSError instead of
        uvicorn's log-and-sys.exit(3)."""
        import socket

        pytest.importorskip("uvicorn")
        from langstage_core.demo.stub import graph

        holder = socket.socket()
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        try:
            with pytest.raises(OSError):
                agui_pkg.serve(graph, host="127.0.0.1", port=holder.getsockname()[1])
        finally:
            holder.close()


class TestShowConfigNamesOmittedKeys:
    """gh #145: --show-config drops workspace_root/title (the agui surface ignores them,
    gh #39) but used to do so silently, while the README called it an "every key" audit."""

    def test_text_footer_names_the_omitted_keys(self, capsys, monkeypatch):
        monkeypatch.setenv("LANGSTAGE_TITLE", "MyApp")
        assert main(["--show-config"]) == 0
        out = capsys.readouterr().out
        assert "(not used by this surface, so not shown: workspace_root, title)" in out
        assert "MyApp" not in out

    def test_json_lists_omitted(self, capsys):
        import json

        assert main(["--show-config", "--json"]) == 0
        cd = json.loads(capsys.readouterr().out)
        assert cd["omitted"] == ["workspace_root", "title"]
        assert "workspace_root" not in cd["config"]

    def test_host_diagnostic_has_no_footer(self):
        from langstage_core.host import HostConfig

        described = HostConfig.resolve(env={}, use_toml=False).describe()
        assert "not used by this surface" not in described
        assert "omitted" not in HostConfig.resolve(env={}, use_toml=False).config_dict()


@pytest.mark.parametrize(
    "argv, clash",
    [
        (["--demo=tools", "--verify", "-m", "ask me"], "--verify and --message"),
        (["--demo", "--show-config", "-m", "hi"], "--show-config and --message"),
        (["--demo", "--show-config", "--verify"], "--show-config and --verify"),
    ],
)
def test_conflicting_modes_are_a_usage_error(argv, clash, capsys):
    # gh #205: the losing mode was dropped with exit 0. `--verify -m` passed the
    # keyless check without running the prompt (which here would pause, exit 2).
    assert main(argv) == 64
    err = capsys.readouterr().err
    assert clash in err and "mutually exclusive" in err


@pytest.mark.parametrize("argv", [["--demo", "--verify", "--json"], ["--demo", "--json"]])
def test_json_without_message_or_show_config_is_a_usage_error(argv, capsys, monkeypatch):
    # --verify --json printed human text; plain --json started a blocking server.
    monkeypatch.setattr(agui_pkg, "serve", lambda *a, **k: pytest.fail("must not serve"))
    assert main(argv) == 64
    assert "--json only applies to --message or --show-config" in capsys.readouterr().err


def test_json_still_works_with_message_and_show_config(capsys):
    pytest.importorskip("ag_ui_langgraph")
    import json

    assert main(["--demo", "--show-config", "--json"]) == 0
    json.loads(capsys.readouterr().out)
    assert main(["--demo", "-m", "hi", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "complete"
