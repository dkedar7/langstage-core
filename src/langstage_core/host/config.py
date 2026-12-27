"""Shared ``LANGSTAGE_*`` configuration for hosts.

``HostConfig`` holds the keys every host has in common (agent spec, workspace
root, bind/title basics) and resolves them from one layered chain:

    defaults  <  langstage.toml  <  LANGSTAGE_* env vars  <  explicit overrides

Host-specific keys (theme, auth, model, Jupyter token, ...) belong in each
host's own subclass — drift *below* the shared core is fine — but every host
gets the same resolution order, the same TOML files, and the same env-var
names, so there's one place to look.

Legacy vocabulary (the pre-LangStage names) still works everywhere as a
deprecated fallback: ``DEEPAGENT_*`` env vars, project ``deepagents.toml``,
and ``DEEPAGENTS_CONFIG_HOME``. The
canonical names win when both are set; using only the legacy env names emits
a once-per-var ``DeprecationWarning`` *and* a visible one-line stderr notice
(silence it with ``LANGSTAGE_SUPPRESS_LEGACY_NOTICE=1``). The ``note:`` is the ONE
visible signal per legacy name per process: the ``DeprecationWarning`` is attributed
to langstage-core itself, so Python's default filters hide it and only ``-W`` /
pytest / strict consumers see it (gh langstage-vscode #112). The old global file,
``~/.deepagents/config.toml``, is NOT read: it is the live config of LangChain's Deep
Agents Code (``dcode``), which owns that directory now (gh #283).

Discoverability: ``HostConfig.resolve().describe()`` (or
``python -m langstage_core.host``) prints each value, where it came
from, and the env var / TOML key that sets it — so you never have to remember
the variable names.
"""
import difflib
import os
import re
import sys
import warnings
from dataclasses import MISSING, dataclass, fields, replace
from pathlib import Path
from typing import Any, Callable, ClassVar

from .loader import is_file_spec, parse_agent_spec

try:  # tomllib is stdlib on 3.11+; fall back to tomli; else the TOML layer is skipped.
    import tomllib as _tomllib
except ModuleNotFoundError:  # pragma: no cover - 3.10 path
    try:
        import tomli as _tomllib  # type: ignore
    except ModuleNotFoundError:
        _tomllib = None  # type: ignore

GLOBAL_TOML = Path.home() / ".langstage" / "config.toml"
PROJECT_TOML = "langstage.toml"
# Pre-rename global location. Not read any more: Deep Agents Code (dcode) keeps its own
# live config there (gh #283). Kept to tell someone whose settings are still in it.
LEGACY_GLOBAL_TOML = Path.home() / ".deepagents" / "config.toml"
# Pre-rename project file, still honoured as a fallback.
LEGACY_PROJECT_TOML = "deepagents.toml"

_CANONICAL_ENV_PREFIX = "LANGSTAGE"
_LEGACY_ENV_PREFIX = "DEEPAGENT"

_warned_legacy_env: set[str] = set()


def _env_pair(declared: str) -> tuple[str, str]:
    """Return ``(canonical, legacy)`` env-var names for a declared name.

    Hosts may declare either spelling in their ``_ENV`` maps during the
    rename transition; both resolve, canonical wins.
    """
    if declared.startswith(_CANONICAL_ENV_PREFIX):
        return declared, _LEGACY_ENV_PREFIX + declared[len(_CANONICAL_ENV_PREFIX):]
    if declared.startswith(_LEGACY_ENV_PREFIX):
        return _CANONICAL_ENV_PREFIX + declared[len(_LEGACY_ENV_PREFIX):], declared
    return declared, declared


def _warn_legacy_env(legacy: str, canonical: str) -> None:
    if legacy in _warned_legacy_env:
        return
    _warned_legacy_env.add(legacy)
    # LANGSTAGE_SUPPRESS_LEGACY_NOTICE silences EVERY legacy-env deprecation
    # signal — both the Python DeprecationWarning and the stderr notice — so the
    # "set ... to silence" hint we print is actually honest (a user who sets it
    # shouldn't still see a stray DeprecationWarning leak through, e.g. into a
    # VS Code output channel).
    if _env_bool(os.getenv("LANGSTAGE_SUPPRESS_LEGACY_NOTICE")):
        return
    # stacklevel=2 attributes the warning to langstage-core's own frame, never to the
    # user's entry point. An env var has no meaningful user call site, and the old
    # stacklevel=4 landed on a console script's ``sys.exit(main())`` -- i.e. on
    # ``__main__``, which Python's DEFAULT filter shows -- so the deprecation was
    # announced TWICE (this raw warning + the polished note below). Attributed here,
    # the default filter hides it and the note is the one visible signal; -W / pytest
    # / strict consumers still get the warning. (gh langstage-vscode #112)
    warnings.warn(
        f"{legacy} is deprecated; use {canonical}.",
        DeprecationWarning,
        stacklevel=2,
    )
    _print_legacy_env_notice(legacy, canonical)


def _print_legacy_env_notice(legacy: str, canonical: str) -> None:
    """Print a one-line, user-visible deprecation notice to stderr.

    The ``DeprecationWarning`` raised by the caller is the correct signal for
    programmatic / strict consumers, but Python's *default* warning filter
    silently swallows it — so a real person running any LangStage CLI with a
    legacy ``DEEPAGENT_*`` env var never sees the nudge. Printing here (once per
    var, via the ``_warned_legacy_env`` dedupe in the caller) makes the
    deprecation visible across every surface from the one place they all resolve
    config — no per-surface code needed. ASCII-only so it can't crash a cp1252
    Windows console. Suppressed under pytest (keeps test output clean and can't
    break other repos' suites); the ``LANGSTAGE_SUPPRESS_LEGACY_NOTICE`` opt-out
    is handled by the caller (it gates the warning too).
    """
    if "PYTEST_CURRENT_TEST" in os.environ:
        return
    print(
        f"note: {legacy} is deprecated; use {canonical}. "
        "(Legacy DEEPAGENT_* support will be removed in a future release; "
        "set LANGSTAGE_SUPPRESS_LEGACY_NOTICE=1 to silence.)",
        file=sys.stderr,
    )


_warned_legacy_toml: set[str] = set()

# Paths whose TOML parse failed. Callers (loaders, --show-config) consult this so a
# malformed/ignored file is never listed as "read" (gh langstage-hermes #61).
_malformed_toml: set[str] = set()
# path -> "<ExcType>: <message>" for each malformed file, so the config diagnostic can
# say WHY a present file was rejected, not just that it was (gh #175).
_malformed_toml_errors: dict[str, str] = {}
# Dedupe the "misplaced bare key" note (gh #139), keyed on (dotted key, file).
_warned_misplaced_key: set[tuple[str, str]] = set()
# Dedupe the "ignoring malformed config" notice — _read_toml is called more than once
# per path (loader + the per-file source-labeling re-read), which double-warned (#61).
_warned_malformed_toml: set[str] = set()
# Same dedupe for a TOML value of the wrong TYPE (below), keyed on (dotted key, value):
# several surfaces each call resolve() in one process (import-time module constants,
# --show-config, the launcher), and one typo shouldn't print the same note three times.
_warned_malformed_toml_value: set[tuple[str, str]] = set()
# Same dedupe for a malformed numeric ENV var (gh #104), keyed on (var, value).
_warned_malformed_env_value: set[tuple[str, str]] = set()
# Same dedupe for a value that coerced fine but failed a semantic validator (gh
# langstage #123: an in-range int that's an out-of-range port), keyed on (field, value).
_warned_invalid_value: set[tuple[str, str]] = set()


def _warn_legacy_toml(path: Path, canonical_name: str) -> None:
    """Visible deprecation notice when a legacy-named TOML file is resolved
    (a project ``deepagents.toml``).

    The legacy ``DEEPAGENT_*`` *env vars* already warn on use, but the legacy
    *TOML* files resolved silently — so a user who moved their env to
    ``LANGSTAGE_*`` but kept a ``deepagents.toml`` got no nudge (the same
    advertised-parity gap the env notice closes). Same once-per-file dedupe,
    ``LANGSTAGE_SUPPRESS_LEGACY_NOTICE`` opt-out, and pytest suppression as
    ``_warn_legacy_env``. (gh #25)
    """
    key = str(path)
    if key in _warned_legacy_toml:
        return
    _warned_legacy_toml.add(key)
    if _env_bool(os.getenv("LANGSTAGE_SUPPRESS_LEGACY_NOTICE")):
        return
    warnings.warn(  # stacklevel=2: one visible notice, see _warn_legacy_env (vscode #112)
        f"{path} is deprecated; rename it to {canonical_name}.",
        DeprecationWarning,
        stacklevel=2,
    )
    if "PYTEST_CURRENT_TEST" in os.environ:
        return
    print(
        f"note: config file {path} uses the legacy name; rename it to "
        f"{canonical_name}. (Legacy deepagents.toml support will be removed in a "
        "future release; set LANGSTAGE_SUPPRESS_LEGACY_NOTICE=1 to silence.)",
        file=sys.stderr,
    )


#: Keys only a LangStage config has; dcode's file shares ``[ui]`` with ours (gh #283).
_LANGSTAGE_ONLY_KEYS = ("agent.spec", "workspace.root", "server.host", "server.port")


def _note_unread_legacy_global(path: Path) -> None:
    """Say once that LangStage settings left in ``~/.deepagents/config.toml`` are not read.

    Silent unless the file holds a key only LangStage uses, so a machine that just has
    dcode sees nothing. The advice is to copy, never to move or rename: the file may be
    dcode's live config too (gh #283).
    """
    key = str(path)
    if key in _warned_legacy_toml or _env_bool(os.getenv("LANGSTAGE_SUPPRESS_LEGACY_NOTICE")):
        return
    try:
        data = _tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001 - another tool's file: its problems aren't ours to report
        return
    if all(_get_dotted(data, k) is None for k in _LANGSTAGE_ONLY_KEYS):
        return
    _warned_legacy_toml.add(key)
    print(
        f"note: {path} is no longer read (Deep Agents Code uses that file); copy your "
        f"LangStage settings from it to {GLOBAL_TOML}. "
        "(Set LANGSTAGE_SUPPRESS_LEGACY_NOTICE=1 to silence.)",
        file=sys.stderr,
    )


def _env_bool(value: str | None, default: bool = False) -> bool:
    """Parse an env-var string into a bool, leniently (never raises).

    Absent/empty -> ``default``; a present but non-truthy value -> ``False``. Kept
    lenient for direct flag reads (``if _env_bool(os.getenv("LANGSTAGE_SUPPRESS_..."))``)
    where a typo should just mean "off", not crash a diagnostic. Config-resolution
    boolean *fields* use :func:`_env_bool_strict` instead, so a malformed value there
    is flagged with a note and falls back to the field default.
    """
    if value is None or value == "":
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")


def _env_bool_strict(value: str) -> bool:
    """Parse a boolean env value, raising ``ValueError`` on an unrecognized string.

    The caster for boolean *config fields* in ``_ENV`` maps. A malformed boolean
    (``MEMORY_ENABLED=enabled`` — a natural way to try to *enable* something) used to
    coerce silently to ``False`` and flip a ``True`` default off, with ``--show-config``
    even crediting ``[env:...]`` as if honored (gh langstage-hermes #92). Raising here
    lets ``resolve()``'s guard catch it, emit the same one-line ``note:`` a malformed
    *numeric* env already gets (gh #83/#104), and fall back to the field's default —
    so booleans and numbers degrade consistently. Recognized: ``1/true/yes/on`` ->
    True, ``0/false/no/off`` -> False (case-insensitive); anything else raises.
    """
    v = str(value).strip().lower()
    if v in _TRUTHY:
        return True
    if v in _FALSY:
        return False
    raise ValueError(
        f"unrecognized boolean {value!r}; expected one of {', '.join(_TRUTHY + _FALSY)}"
    )


_SECRET_NAME = re.compile(r"(^|_)(password|secret|token|api_key)$")
SECRET_MASK = "********"


def is_secret_name(name: Any) -> bool:
    """Whether a key looks like a credential (``password``, ``*_secret``, ``*_token``,
    ``*_api_key``, ...), ignoring case: the rule config fields are masked by (gh #211)."""
    return isinstance(name, str) and bool(_SECRET_NAME.search(name.strip().lower()))


def mask_secrets(value: Any) -> Any:
    """A display copy of ``value`` with each credential-named key's value replaced by
    :data:`SECRET_MASK`, recursing into nested tables and lists. An empty value stays
    empty, so a report still shows it's unset. ``value`` itself is never changed: the
    graph keeps receiving the real one. (gh #213, the ``[configurable]`` sibling of #211)
    """
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if is_secret_name(k) and not isinstance(v, (dict, list)):
                out[k] = SECRET_MASK if v not in (None, "") else v
            else:
                out[k] = mask_secrets(v)
        return out
    if isinstance(value, list):
        return [mask_secrets(v) for v in value]
    return value


def _port_in_range(value: Any) -> int:
    """Validate a resolved port is in the bindable range 1-65535, else raise ``ValueError``.

    ``port`` was type-checked (a non-int env degrades to the default + note) but never
    range-checked, so an in-range *integer* out of the valid *port* range (``70000``)
    sailed through, was advertised by ``--show-config`` and the startup banner, and then
    uvicorn silently masked it to 16 bits (``70000 & 0xFFFF == 4464``) — the server bound
    a *different* port than everything advertised, with no error (gh langstage #123). This
    raises so ``resolve()``'s validator guard degrades it to the default + a note, exactly
    like a malformed numeric value.
    """
    n = int(value)
    if not (1 <= n <= 65535):
        raise ValueError(f"port {n} out of range (must be 1-65535)")
    return n


# ── TOML layer ───────────────────────────────────────────────────────


def _global_toml_path() -> Path:
    override = os.getenv("LANGSTAGE_CONFIG_HOME")
    if not override:
        override = os.getenv("DEEPAGENTS_CONFIG_HOME")
        if override:
            # The legacy config-home redirect is a legacy alias like every DEEPAGENT_*
            # var, so it gets the same one-time notice instead of being honored
            # silently (gh #167, langstage-cli #154, langstage #136).
            _warn_legacy_env("DEEPAGENTS_CONFIG_HOME", "LANGSTAGE_CONFIG_HOME")
    if override:
        return Path(override).expanduser() / "config.toml"
    return GLOBAL_TOML


def _find_project_toml(start: Path | None = None) -> Path | None:
    """Walk up from ``start`` (or cwd) looking for ``langstage.toml``.

    Checks ``langstage.toml`` then legacy ``deepagents.toml`` in each
    directory, so the nearest file wins and the new name wins within a
    directory.
    """
    here = (start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        for fname in (PROJECT_TOML, LEGACY_PROJECT_TOML):
            candidate = directory / fname
            if candidate.is_file():
                return candidate
    return None


def _deep_merge(base: dict, overlay: dict) -> dict:
    result = dict(base)
    for key, value in overlay.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _read_toml(path: Path) -> dict:
    if _tomllib is None:  # pragma: no cover
        return {}
    # Decode with utf-8-sig so a leading UTF-8 BOM is stripped. Notepad and
    # PowerShell's `Out-File -Encoding utf8` both write a BOM by default on
    # Windows, and `tomllib.load()` (binary) chokes on it with a cryptic
    # "Invalid statement (at line 1, column 1)" — which, because jupyter's
    # config resolves at import time, bricked the whole extension. (gh #-dogfood)
    key = str(path)
    try:
        data = _tomllib.loads(path.read_text(encoding="utf-8-sig"))
        _malformed_toml.discard(key)  # a file that previously failed now parses
        _malformed_toml_errors.pop(key, None)
        return data
    except Exception as exc:  # noqa: BLE001 — a broken config must not brick every entrypoint
        # Several surfaces resolve config at import time, so a raw TOMLDecodeError
        # (or an unreadable file) here would kill --version / --help / --demo,
        # `import langstage_jupyter`, and the server extension — not just the command
        # that needs the config. Skip the bad file, record it as malformed so it isn't
        # later listed as "read", and warn ONCE (ASCII-only, cp1252-safe). (gh #42, #61)
        _malformed_toml.add(key)
        _malformed_toml_errors[key] = f"{type(exc).__name__}: {exc}"
        if key not in _warned_malformed_toml:
            print(
                f"note: ignoring malformed config {path} "
                f"({type(exc).__name__}: {exc}); using environment + defaults instead.",
                file=sys.stderr,
            )
            _warned_malformed_toml.add(key)
        return {}


def _load_toml_files(
    start: Path | None = None,
) -> tuple[dict, list[Path], list[tuple[Path, dict]]]:
    """Like :func:`load_toml_config`, but also return the per-file ``(path, data)`` list
    in precedence order (global then project).

    Keeping each file's own data lets :meth:`HostConfig.resolve` attribute a value to the
    file it actually won from, instead of blindly to the last file read — a global-config
    value must not be mislabeled as coming from the project ``langstage.toml`` (gh
    langstage #119). Each file is read exactly once.
    """
    merged, sources, per_file, _ = _load_toml_layers(start)
    return merged, sources, per_file


def _load_toml_layers(
    start: Path | None = None,
) -> tuple[dict, list[Path], list[tuple[Path, dict]], list[tuple[Path, str]]]:
    """:func:`_load_toml_files` plus the files that were found but REJECTED.

    Returns ``(merged, sources, per_file, malformed)`` where ``malformed`` lists each
    file that exists on the search path but failed to parse, as ``(path, "<ExcType>:
    <message>")`` in precedence order. It is computed from THIS read (not the
    process-global ``_malformed_toml`` set), so a stale entry from an unrelated resolve
    can't leak in — and it is what lets the diagnostic say "found but malformed"
    instead of "not found" (gh #175).
    """
    sources: list[Path] = []
    per_file: list[tuple[Path, dict]] = []
    malformed: list[tuple[Path, str]] = []
    merged: dict = {}
    if _tomllib is None:  # pragma: no cover
        return merged, sources, per_file, malformed
    candidates: list[Path] = []
    gpath = _global_toml_path()
    if gpath.is_file():
        candidates.append(gpath)
    elif gpath == GLOBAL_TOML and LEGACY_GLOBAL_TOML.is_file():
        _note_unread_legacy_global(LEGACY_GLOBAL_TOML)
    ppath = _find_project_toml(start)
    if ppath is not None:
        candidates.append(ppath)
    for path in candidates:
        data = _read_toml(path)
        if str(path) in _malformed_toml:  # don't list an ignored file as read (#61)
            malformed.append((path, _malformed_toml_errors.get(str(path), "unparseable")))
            continue
        merged = _deep_merge(merged, data)
        sources.append(path)
        per_file.append((path, data))
        if path.name == LEGACY_PROJECT_TOML:
            _warn_legacy_toml(path, PROJECT_TOML)
    return merged, sources, per_file, malformed


def load_toml_config(start: Path | None = None) -> tuple[dict, list[Path]]:
    """Load + deep-merge the global and project ``langstage.toml`` files.

    Global is ``~/.langstage/config.toml`` (override the dir with
    ``LANGSTAGE_CONFIG_HOME``; the legacy ``DEEPAGENTS_CONFIG_HOME`` still
    works as a fallback); project is the
    nearest ``langstage.toml`` — or legacy ``deepagents.toml`` — at or above
    ``start``/cwd. Project wins on conflicts. Returns
    ``(merged_config, sources_used)``; ``({}, [])`` if no TOML reader is
    available (Python 3.10 without ``tomli``).
    """
    merged, sources, _ = _load_toml_files(start)
    return merged, sources


def _get_dotted(data: dict, dotted_key: str) -> Any:
    node: Any = data
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def http_url(host: str, port: Any, path: str = "/") -> str:
    """``http://host:port/path`` with an IPv6 literal bracketed (gh #268).

    ``::1`` becomes ``http://[::1]:8050/``, the RFC 3986 form; ``http://::1:8050/``
    is not a valid URL. A host already in brackets, a name or an IPv4 address is
    used as given.
    """
    host = str(host)
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    path = path or "/"
    if not path.startswith("/"):
        path = "/" + path
    return f"http://{host}:{port}{path}"


def _display_path(path: Any) -> str:
    """``path`` as ``./rel`` when it sits below the cwd, else as given."""
    try:
        return "./" + Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except (ValueError, OSError):
        return str(path)


def _flatten_toml_keys(data: dict, prefix: str = "") -> list[str]:
    """Dotted leaf keys of a parsed TOML dict: ``{"ui": {"theme": "x"}}`` -> ``["ui.theme"]``.

    Used to spot keys present in a config file that map to no config field — i.e. typo'd
    or misplaced keys the layered config silently ignores (gh langstage #120,
    langstage-vscode #82).
    """
    out: list[str] = []
    for k, v in data.items():
        dotted = f"{prefix}{k}"
        if isinstance(v, dict):
            out.extend(_flatten_toml_keys(v, f"{dotted}."))
        else:
            out.append(dotted)
    return out


# ── Config dataclass ─────────────────────────────────────────────────


@dataclass
class HostConfig:
    """Shared configuration for deep-agent hosts.

    Get a resolved config with ``HostConfig.resolve()``. ``HostConfig()`` holds only
    the defaults (no env, no TOML), and ``from_env()`` skips TOML, so
    ``config_issues()`` on either never sees a broken ``langstage.toml`` (gh #223).

    Subclass to add host-specific fields and extend the ``_ENV`` / ``_TOML``
    maps so they resolve through the same chain:

        @dataclass
        class WebConfig(HostConfig):
            theme: str = "auto"
            _ENV = {"theme": ("LANGSTAGE_THEME", str)}
            _TOML = {"theme": "ui.theme"}

    ``resolve()`` merges the maps across the MRO, so the subclass inherits all
    of ``HostConfig``'s keys and adds its own.
    """

    agent_spec: str | None = None     # LANGSTAGE_AGENT_SPEC ("path.py:var")
    workspace_root: Path = Path(".")  # LANGSTAGE_WORKSPACE_ROOT
    host: str = "localhost"           # LANGSTAGE_HOST
    port: int = 8050                  # LANGSTAGE_PORT
    debug: bool = False               # LANGSTAGE_DEBUG
    title: str = "LangStage"          # LANGSTAGE_TITLE

    # field -> (env var, caster). Canonical names are LANGSTAGE_*; the
    # matching DEEPAGENT_* legacy names resolve as deprecated fallbacks
    # (see _env_pair).
    _ENV: ClassVar[dict[str, tuple[str, Callable[[str], Any]]]] = {
        "agent_spec": ("LANGSTAGE_AGENT_SPEC", str),
        "workspace_root": ("LANGSTAGE_WORKSPACE_ROOT", Path),
        "host": ("LANGSTAGE_HOST", str),
        "port": ("LANGSTAGE_PORT", int),
        "debug": ("LANGSTAGE_DEBUG", _env_bool_strict),
        "title": ("LANGSTAGE_TITLE", str),
    }
    # field -> dotted key in deepagents.toml
    _TOML: ClassVar[dict[str, str]] = {
        "agent_spec": "agent.spec",
        "workspace_root": "workspace.root",
        "host": "server.host",
        "port": "server.port",
        "debug": "debug",
        "title": "ui.title",
    }
    # Top-level TOML tables whose keys are user-defined passthroughs, NOT config fields,
    # so they must never be flagged as "unknown" (gh langstage #120 / langstage-vscode #82).
    # ``[configurable]`` is forwarded verbatim to the graph's ``config["configurable"]``.
    # A subclass with its own passthrough table overrides this (widen the tuple).
    _TOML_PASSTHROUGH: ClassVar[tuple[str, ...]] = ("configurable",)
    # field -> validator(value) -> value, raising ValueError/TypeError on a value that
    # coerced to the right TYPE but is semantically invalid (e.g. an out-of-range port).
    # resolve() validates each layer, so a rejected value degrades to the valid layer
    # beneath it (else the field default) + note, like a malformed numeric value (#189).
    # Merged across the MRO so a subclass can add its own. (gh langstage #123)
    _VALIDATORS: ClassVar[dict[str, Callable[[Any], Any]]] = {
        "port": _port_in_range,
    }
    # field -> kind ("spec" | "path") for values that name a file or directory. A
    # relative one from a TOML file resolves against THAT FILE's directory (like a path
    # in pyproject.toml / tsconfig.json), so a walked-up project resolves identically
    # from any subdirectory; env / override values stay relative to the cwd ("where you
    # typed it"). A leading ``~`` is expanded from every source. Merged across the MRO
    # so a subclass can register its own path keys. (gh langstage-cli #132 #133,
    # langstage-vscode #123 #125 #126)
    _TOML_PATHS: ClassVar[dict[str, str]] = {
        "agent_spec": "spec",
        "workspace_root": "path",
    }

    # ---- map collection across the subclass MRO ----

    @classmethod
    def _env_map(cls) -> dict[str, tuple[str, Callable[[str], Any]]]:
        merged: dict[str, tuple[str, Callable[[str], Any]]] = {}
        for klass in reversed(cls.__mro__):
            merged.update(getattr(klass, "_ENV", {}))
        return merged

    @classmethod
    def _validators_map(cls) -> dict[str, Callable[[Any], Any]]:
        merged: dict[str, Callable[[Any], Any]] = {}
        for klass in reversed(cls.__mro__):
            merged.update(getattr(klass, "_VALIDATORS", {}))
        return merged

    # Fields whose VALUE the config diagnostics (describe / config_dict) never print:
    # they show that the value is set and where it came from, not what it is (gh #211).
    # Any field named like a credential (``password``, ``*_password``, ``*_secret``,
    # ``*_token``, ``*_api_key``) is masked without being listed, so a surface that adds
    # one later is covered; list others here. Merged across the MRO.
    _SECRETS: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def _secret_keys(cls) -> set[str]:
        keys: set[str] = set()
        for klass in cls.__mro__:
            keys.update(getattr(klass, "_SECRETS", ()) or ())
        keys.update(f.name for f in fields(cls) if _SECRET_NAME.search(f.name))
        return keys

    @classmethod
    def _toml_paths_map(cls) -> dict[str, str]:
        merged: dict[str, str] = {}
        for klass in reversed(cls.__mro__):
            merged.update(getattr(klass, "_TOML_PATHS", {}))
        return merged

    @classmethod
    def _toml_map(cls) -> dict[str, str]:
        merged: dict[str, str] = {}
        for klass in reversed(cls.__mro__):
            merged.update(getattr(klass, "_TOML", {}))
        return merged

    # ---- resolution ----

    @classmethod
    def from_env(cls) -> "HostConfig":
        """Resolve from env vars + defaults only (no TOML, no overrides).

        Kept for back-compat; ``resolve()`` is the fuller entry point. Because no TOML
        is read, ``config_issues()`` on the result never reports a TOML problem: use
        ``HostConfig.resolve()`` for a ``--strict`` gate (gh #223).
        """
        return cls.resolve(use_toml=False)

    @classmethod
    def resolve(
        cls,
        *,
        overrides: dict[str, Any] | None = None,
        toml_start: Path | None = None,
        env: dict[str, str] | None = None,
        use_toml: bool = True,
    ) -> "HostConfig":
        """Resolve config through ``defaults < TOML < env < overrides``.

        Each field's origin is recorded for ``describe()`` / ``sources``.

        Args:
            overrides: Highest-precedence values (e.g. CLI flags / Python args).
                ``None`` values are ignored so unset flags don't clobber.
            toml_start: Directory to start the ``deepagents.toml`` search from.
            env: Environment mapping (defaults to ``os.environ``).
            use_toml: Set False to skip the TOML layer entirely.
        """
        overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        env = os.environ if env is None else env
        toml_data, toml_paths, toml_files, toml_malformed = (
            _load_toml_layers(toml_start) if use_toml else ({}, [], [], [])
        )
        # Every value this resolve had to drop (malformed / invalid), as data. The stderr
        # notes are deduped per PROCESS; this list is per RESOLVE, so a surface's
        # ``--strict`` can fail on it no matter how many resolves ran before. (web #138)
        value_issues: list[dict] = []
        env_map = cls._env_map()
        toml_map = cls._toml_map()
        validators = cls._validators_map()
        path_kinds = cls._toml_paths_map()

        values: dict[str, Any] = {}
        sources: dict[str, str] = {}
        toml_dirs: dict[str, Path] = {}
        for f in fields(cls):
            name = f.name
            if f.default is not MISSING:
                val: Any = f.default
            elif f.default_factory is not MISSING:  # type: ignore[misc]
                val = f.default_factory()  # type: ignore[misc]
            else:
                val = None
            src = "default"
            toml_dir: Path | None = None
            kind = path_kinds.get(name)
            validator = validators.get(name)

            def _accept(cand: Any, cand_src: str, cand_dir: Path | None = None,
                        *, name=name, kind=kind, validator=validator) -> None:
                """Normalize + validate ONE layer's value and make it current, unless the
                validator rejects it. Validation runs per layer, so a rejected higher
                layer (a bad env var) falls back to the valid layer beneath it (the
                langstage.toml value), not to the built-in default: the validator sibling
                of the caster rule (gh #189, langstage-jupyter #83)."""
                nonlocal val, src, toml_dir
                if kind is not None and cand is not None:
                    cand = _normalize_path_value(kind, cand, cand_dir)
                if validator is not None and cand is not None:
                    try:
                        cand = validator(cand)
                    except (ValueError, TypeError) as exc:
                        # Coerced to the right TYPE but semantically invalid (an
                        # out-of-range PORT, which uvicorn would silently mask to 16
                        # bits). Degrade to the layer beneath + note, never a silent
                        # misbind, and keep that layer's source so --show-config can't
                        # present the rejected value as a live setting (gh langstage
                        # #123, #189).
                        if cand_src == "default":
                            return  # an invalid built-in default is kept as-is
                        _warn_invalid_value(name, cand, exc, val, src)
                        value_issues.append(_value_issue(
                            "invalid_value", name, cand_src, cand, exc, val
                        ))
                        return
                val, src, toml_dir = cand, cand_src, cand_dir

            _accept(val, "default")

            tkey = toml_map.get(name)
            if tkey is not None:
                # Coerce + validate each file on its own, global then project, so a
                # rejected project value falls back to the valid global value one layer
                # down, not to the built-in default (gh #207, the TOML-file sibling of
                # #189). Each accepted value is attributed to the file that supplied it,
                # and a relative path is rebased onto THAT file's directory (gh langstage
                # #119). A table-valued key (a free-form dict field) keeps the deep-merged
                # view, so global and project entries still combine.
                layers = toml_files
                if isinstance(_get_dotted(toml_data, tkey), dict):
                    winner = next(
                        (p for p, d in reversed(toml_files) if _get_dotted(d, tkey) is not None),
                        None,
                    )
                    layers = [(winner, toml_data)] if winner is not None else []
                for tpath, tdata in layers:
                    tv = _get_dotted(tdata, tkey)
                    if tv is None:
                        continue
                    try:
                        coerced = _coerce(f, tv)
                    except (ValueError, TypeError) as exc:
                        # An uncoercible value keeps whatever the layer beneath resolved
                        # (and its source), so --show-config can never present an
                        # unusable value as a live TOML setting. (gh langstage-jupyter #78)
                        _warn_malformed_toml_value(tkey, tv, exc, val, [tpath], kept_src=src)
                        value_issues.append(_value_issue(
                            "malformed_value", name, f"toml:{tkey}", tv, exc, val
                        ))
                        continue
                    _accept(coerced, f"toml ({tpath.name})", tpath.parent)

            if name in env_map:
                var, caster = env_map[name]
                canonical, legacy = _env_pair(var)
                ev = env.get(canonical)
                used = canonical
                if ev is None or ev == "":
                    ev = env.get(legacy)
                    used = legacy
                    if ev not in (None, "") and legacy != canonical:
                        _warn_legacy_env(legacy, canonical)
                if ev is not None and ev != "":
                    try:
                        cast = caster(ev)
                    except (ValueError, TypeError) as exc:
                        # A malformed numeric env var (LANGSTAGE_PORT=abc, an
                        # unexpanded "$PORT", a stray "8050 x") used to raise an
                        # uncaught error straight out of resolve() and crash every
                        # entrypoint (gh #104). Degrade exactly like the TOML path
                        # above: keep whatever was resolved so far -- crucially the
                        # TOML value if one is set, NOT the built-in default -- so a
                        # bad env var can't clobber a valid langstage.toml value
                        # (gh langstage-jupyter #83), and leave src pointing at that
                        # real source so --show-config never attributes the kept
                        # value to the rejected env var.
                        _warn_malformed_env_value(used, ev, exc, val, src)
                        value_issues.append(_value_issue(
                            "malformed_value", name, f"env:{used}", ev, exc, val
                        ))
                    else:
                        _accept(cast, f"env:{used}")

            if name in overrides:
                # Overrides (CLI flags, Python kwargs) go through the same coercion as
                # TOML (gh #225): ``overrides={"debug": "false"}`` used to stay the
                # truthy str 'false', so debug was ON while --show-config said false.
                ov = overrides[name]
                try:
                    coerced = _coerce(f, ov)
                except (ValueError, TypeError) as exc:
                    _warn_malformed_override(name, ov, exc, val, src)
                    value_issues.append(_value_issue(
                        "malformed_value", name, "override", ov, exc, val
                    ))
                else:
                    _accept(coerced, "override")

            if kind is not None and toml_dir is not None and src.startswith("toml"):
                toml_dirs[name] = toml_dir

            values[name] = val
            sources[name] = src

        obj = cls(**values)
        obj._sources = sources           # type: ignore[attr-defined]
        obj._toml_paths = toml_paths     # type: ignore[attr-defined]
        obj._toml_data = toml_data       # type: ignore[attr-defined]  # for unknown_toml_keys()
        obj._toml_dirs = toml_dirs       # type: ignore[attr-defined]  # for toml_dir_for()
        obj._toml_files = toml_files     # type: ignore[attr-defined]  # per-file data, for notes
        obj._toml_malformed = toml_malformed  # type: ignore[attr-defined]  # found-but-rejected (#175)
        obj._value_issues = value_issues  # type: ignore[attr-defined]  # for config_issues()
        obj._note_misplaced_bare_keys()
        return obj

    def merge(self, **overrides: Any) -> "HostConfig":
        """Return a copy with non-``None`` overrides applied."""
        by_name = {f.name: f for f in fields(self)}
        applied: dict[str, Any] = {}
        issues: list[dict] = []
        for k, v in overrides.items():
            if v is None or k not in by_name:
                continue
            # Same coercion as resolve()'s override layer (gh #225): merge(debug="off")
            # is False, and an uncoercible value keeps the current one + a note.
            try:
                applied[k] = _coerce(by_name[k], v)
            except (ValueError, TypeError) as exc:
                current = getattr(self, k)
                _warn_malformed_override(k, v, exc, current, self.sources.get(k, "default"))
                issues.append(_value_issue("malformed_value", k, "override", v, exc, current))
        merged = replace(self, **applied)
        if issues:
            merged._value_issues = [  # type: ignore[attr-defined]
                *getattr(self, "_value_issues", []), *issues
            ]
        return merged

    # ---- introspection ----

    @property
    def sources(self) -> dict[str, str]:
        """Per-field origin from the last ``resolve()`` (field -> source)."""
        return getattr(self, "_sources", {})

    def toml_dir_for(self, field_name: str) -> Path | None:
        """Directory of the TOML file ``field_name``'s value came from, else ``None``.

        A relative file-path spec / workspace root from TOML is already rebased onto
        this directory by :meth:`resolve`. A dotted ``module:attr`` spec can't be
        rebased in the string, so pass this as ``load_agent_spec(..., base_dir=...)``
        to import a project-local package relative to the ``langstage.toml`` that
        named it. ``None`` for values from env / overrides / defaults (cwd-relative).
        """
        return getattr(self, "_toml_dirs", {}).get(field_name)

    def unknown_toml_keys(self) -> list[str]:
        """Dotted keys present in the loaded TOML file(s) that map to no config field.

        These are the typo'd / misplaced / unknown keys the layered config **silently
        ignores** — the single most common config mistake, which ``config`` /
        ``--show-config`` couldn't surface, so "edit it, then verify" couldn't catch it
        (gh langstage #120, langstage-vscode #82). Keys under a passthrough table
        (:attr:`_TOML_PASSTHROUGH`, e.g. ``[configurable]``) are user-defined and never
        reported. Sorted; empty when the config is clean or no TOML was read.
        """
        data = getattr(self, "_toml_data", {}) or {}
        valid = set(type(self)._toml_map().values())
        passthrough = type(self)._TOML_PASSTHROUGH
        unknown = []
        for dotted in _flatten_toml_keys(data):
            if dotted in valid:
                continue
            if any(dotted == p or dotted.startswith(p + ".") for p in passthrough):
                continue
            unknown.append(dotted)
        return sorted(unknown)

    def _misplaced_bare_keys(self) -> dict[str, str]:
        """Unknown dotted keys that are really a bare top-level key TOML bound to the
        preceding ``[table]`` -> the bare key they were meant to be.

        TOML scopes every key after a ``[table]`` header to that table, so ``debug =
        true`` written below ``[server]`` parses as ``server.debug``. For a field whose
        TOML key is bare (``debug``), that's the single most natural placement mistake,
        and it used to be dropped with zero runtime signal (gh #139).
        """
        bare = {k for k in type(self)._toml_map().values() if "." not in k}
        out: dict[str, str] = {}
        for dotted in self.unknown_toml_keys():
            leaf = dotted.rsplit(".", 1)[-1]
            if "." in dotted and leaf in bare:
                out[dotted] = leaf
        return out

    def _typo_hints(self) -> dict[str, str]:
        """Unknown dotted keys that look like a typo of a real key -> that key.

        ``agent.spce`` -> ``agent.spec`` (gh #223). Misplaced bare keys are left to
        :meth:`_misplaced_bare_keys`, which explains the actual fix.
        """
        valid = sorted(set(type(self)._toml_map().values()))
        misplaced = self._misplaced_bare_keys()
        out: dict[str, str] = {}
        for dotted in self.unknown_toml_keys():
            if dotted in misplaced:
                continue
            match = difflib.get_close_matches(dotted, valid, n=1, cutoff=0.8)
            if match:
                out[dotted] = match[0]
        return out

    def _note_misplaced_bare_keys(self) -> None:
        """Print the one-line runtime note for each misplaced bare key (gh #139).

        Emitted at resolve time — not only by ``describe()`` — so a user who runs the
        agent (never ``--show-config``) still learns why ``debug = true`` did nothing.
        Deduped per (key, file); ASCII-only (cp1252-safe).
        """
        files = getattr(self, "_toml_files", [])
        for dotted, bare in self._misplaced_bare_keys().items():
            where = next(
                (p for p, d in reversed(files) if _get_dotted(d, dotted) is not None), None
            )
            dedupe = (dotted, str(where))
            if dedupe in _warned_misplaced_key:
                continue
            _warned_misplaced_key.add(dedupe)
            table = dotted.rsplit(".", 1)[0]
            print(
                f"note: ignoring {dotted}{f' in {where}' if where else ''}: '{bare}' is a "
                f"top-level key, so it must appear before any [table] header (TOML bound "
                f"it to [{table}]). Move '{bare} = ...' to the top of the file.",
                file=sys.stderr,
            )

    def configurable(self) -> dict:
        """The resolved ``[configurable]`` TOML table (``{}`` when absent or not a table).

        These keys are forwarded to the graph's ``config["configurable"]`` by core's own
        CLI paths (``langstage-agui`` serve / ``--message``) and are what a surface
        passes to :meth:`describe` / :meth:`config_dict` as ``configurable=`` so the
        diagnostic shows them (gh #170). Precedence: the table is the BASE of the
        graph's configurable; ag-ui-langgraph always sets ``thread_id`` per run, so a
        ``thread_id`` here is overridden, and a Python caller's own
        ``build_agent(config=...)`` is used as given (core does not merge TOML into it).
        """
        data = getattr(self, "_toml_data", {}) or {}
        table = data.get("configurable")
        return dict(table) if isinstance(table, dict) else {}

    def malformed_toml(self) -> list[dict]:
        """Config files found on the search path but rejected because they don't parse.

        ``[{"path": <abs>, "error": "<ExcType>: <message>"}]`` in precedence order
        (global, then project); empty when every file parsed. A rejected file
        contributes NOTHING — every key falls back to env / defaults — so this is the
        answer to "why is my whole langstage.toml ignored?" (gh #175).
        """
        return [
            {"path": str(p), "error": err}
            for p, err in getattr(self, "_toml_malformed", [])
        ]

    def config_issues(self) -> list[dict]:
        """Everything this resolve had to ignore or degrade, as data — the input a
        surface's ``--strict`` gate fails on (gh langstage #138).

        Each issue is a dict with ``kind`` and a one-line ``message``, plus:

        - ``malformed_toml`` — ``path``, ``error``: a config file that didn't parse.
        - ``malformed_value`` — ``field``, ``source`` (``toml:<key>`` / ``env:<VAR>`` / ``override``),
          ``value``, ``error``, ``used``: a value of the wrong type, degraded.
        - ``invalid_value`` — same keys: a value that failed a semantic validator
          (e.g. an out-of-range port), degraded to the default.
        - ``unknown_toml_key`` — ``key``, ``did_you_mean`` (the bare key a misplaced
          ``[table].key`` was meant to be, or the real key a typo is closest to, else
          ``None``): a key no field reads.

        Empty means clean. Unlike the stderr notes (deduped per process), this is
        computed per ``resolve()``, so it is reliable no matter how many resolves ran.
        """
        issues: list[dict] = []
        for m in self.malformed_toml():
            issues.append({
                "kind": "malformed_toml",
                **m,
                "message": f"malformed config {m['path']} ignored ({m['error']})",
            })
        issues.extend(getattr(self, "_value_issues", []))
        misplaced = self._misplaced_bare_keys()
        typos = self._typo_hints()
        for key in self.unknown_toml_keys():
            hint = misplaced.get(key) or typos.get(key)
            msg = f"unknown TOML key {key} ignored"
            if key in misplaced:
                msg += f" ('{hint}' is top-level: move it above every [table] header)"
            elif hint:
                msg += f" (did you mean {hint}?)"
            issues.append({
                "kind": "unknown_toml_key",
                "key": key,
                "did_you_mean": hint,
                "message": msg,
            })
        return issues

    def no_spec_reasons(self) -> list[str]:
        """Why no agent spec resolved, when a config file tried to name one (gh #264).

        One line per unknown TOML key that was probably meant to be the spec: anything
        under ``[agent]`` / ``[agents]``, or a ``spec`` / ``agent_spec`` key anywhere.
        For example ``./langstage.toml has agent.spce (did you mean agent.spec?)``.
        Empty when a spec resolved or nothing looks like one, so a surface can add these
        to its "no agent spec" error instead of a hint to add a key the user already wrote.
        """
        if getattr(self, "agent_spec", None):
            return []
        files = getattr(self, "_toml_files", None) or []
        out: list[str] = []
        for issue in self.config_issues():
            if issue.get("kind") != "unknown_toml_key":
                continue
            key = issue["key"]
            parts = key.split(".")
            if parts[0] not in ("agent", "agents") and parts[-1] not in ("spec", "agent_spec"):
                continue
            where = next(
                (p for p, d in reversed(files) if _get_dotted(d, key) is not None), None
            )
            shown = _display_path(where) if where else "langstage.toml"
            hint = issue.get("did_you_mean") or "agent.spec"
            out.append(f"{shown} has {key} (did you mean {hint}?)")
        return out

    def config_dict(
        self,
        omit_keys: list[str] | None = None,
        configurable: dict | None = None,
    ) -> dict:
        """The resolved config as a machine-readable object — the structured twin of
        :meth:`describe` (gh langstage-jupyter #88 / langstage-vscode #71).

        ``--show-config`` is the family's config-diagnostic verb, but it emitted only
        aligned human text, so a CI/tooling consumer had to regex the ``[source]``
        bracket out of formatted output — brittle, and it breaks the moment the human
        layout is tweaked. This returns the same value + provenance every surface's
        ``--show-config --json`` renders, so the config-precedence contract becomes
        assertable instead of scrape-only.

        Same key set and the same source labels as :meth:`describe` (a test pins that
        they agree); ``omit_keys`` hides the same inherited keys a stage doesn't honor.
        Shape::

            {"config": {"<field>": {"value", "source", "env", "legacy_env", "toml"}},
             "toml": {"found", "path", "paths", "malformed", "malformed_files",
                      "unknown_keys"},
             "issues": [...],                 # config_issues()
             "configurable": {...}}           # only when configurable= is passed

        ``toml``:

        - ``paths`` — every file that was READ, in precedence order (global, then
          project); a value's ``source`` names one of these (gh langstage-vscode #107).
        - ``path`` — the highest-precedence file read (back-compat); when NO file
          parsed but one was found malformed, the malformed file instead.
        - ``found`` — a config file exists on the search path (read OR rejected), so a
          present-but-unparseable file is never reported as absent (gh #175).
        - ``malformed`` / ``malformed_files`` — whether any file was rejected, and
          ``[{path, error}]`` for each (:meth:`malformed_toml`).

        ``configurable`` mirrors :meth:`describe`: pass the ``[configurable]`` table the
        surface actually forwards to the graph (``self.configurable()``) to include it.
        """
        omit = set(omit_keys or ())
        env_map = type(self)._env_map()
        toml_map = type(self)._toml_map()
        secrets = type(self)._secret_keys()
        src = self.sources
        config: dict[str, dict] = {}
        for f in fields(self):
            if f.name in omit:
                continue
            value = getattr(self, f.name)
            entry: dict = {
                "value": value,
                "source": src.get(f.name, "default"),
                "env": None,
                "legacy_env": None,
                "toml": toml_map.get(f.name),
            }
            if f.name in secrets:
                # Whether it's set and from where, never the value (gh #211).
                entry["value"] = SECRET_MASK if value else value
                entry["secret"] = True
                entry["set"] = bool(value)
            if f.name in env_map:
                canonical, legacy = _env_pair(env_map[f.name][0])
                entry["env"] = canonical
                entry["legacy_env"] = legacy if legacy != canonical else None
            config[f.name] = entry
        toml_paths = getattr(self, "_toml_paths", [])
        malformed = self.malformed_toml()
        if toml_paths:
            path = str(toml_paths[-1])
        elif malformed:
            path = malformed[-1]["path"]
        else:
            path = None
        toml_block = {
            "found": bool(toml_paths or malformed),
            "path": path,
            "paths": [str(p) for p in toml_paths],
            "malformed": bool(malformed),
            "malformed_files": malformed,
            "unknown_keys": self.unknown_toml_keys(),
        }
        out = {"config": config, "toml": toml_block, "issues": self.config_issues()}
        omitted = [f.name for f in fields(self) if f.name in omit]
        if omitted:
            out["omitted"] = omitted  # keys this surface doesn't use (gh #145)
        if configurable is not None:
            # Display only: credential-named keys are masked (gh #213).
            out["configurable"] = mask_secrets(dict(configurable))
        return out

    def describe(
        self,
        omit_keys: list[str] | None = None,
        configurable: dict | None = None,
    ) -> str:
        """Human-readable dump: value, source, and the env var / TOML key.

        This is what ``python -m langstage_core.host`` prints.

        ``omit_keys`` hides inherited keys a particular stage doesn't actually
        honor — e.g. a stdio-only sidecar passes ``omit_keys=["host", "port"]``
        so ``--show-config`` never advertises an env var (with a confident
        source attribution) that has zero effect on that surface.

        ``configurable`` is the resolved ``[configurable]`` TOML table (the keys
        forwarded to the graph's ``config["configurable"]``). It is rendered here so
        the COMPLETE config diagnostic comes from this one method — every surface's
        ``--show-config`` and interactive ``/config`` render it identically instead of
        each bolting the table on separately and drifting (the recurring gh #55/#57/
        #61/#64/#66 "config-diagnostic drift" class).

        Print it with :func:`langstage_core.console.safe_print` (not bare ``print``):
        values are user-controlled and may not encode on a cp1252 console (gh #171).
        """
        omit = set(omit_keys or ())
        env_map = type(self)._env_map()
        toml_map = type(self)._toml_map()
        secrets = type(self)._secret_keys()
        src = self.sources
        lines = ["Resolved config  (value  [source]):", ""]
        for f in fields(self):
            if f.name in omit:
                continue
            value = getattr(self, f.name)
            if f.name in secrets and value:
                value = f"{SECRET_MASK} (set)"  # never the secret itself (gh #211)
            origin = src.get(f.name, "default")
            hints = []
            if f.name in env_map:
                canonical, legacy = _env_pair(env_map[f.name][0])
                env_hint = f"env: {canonical}"
                if legacy != canonical:
                    env_hint += f" (legacy {legacy})"
                hints.append(env_hint)
            if f.name in toml_map:
                hints.append(f"toml: {toml_map[f.name]}")
            hint = f"   ({', '.join(hints)})" if hints else ""
            lines.append(f"  {f.name:<16} = {str(value):<26} [{origin}]{hint}")
        hidden = [f.name for f in fields(self) if f.name in omit]
        if hidden:
            # Say which keys this surface left out, so a LANGSTAGE_* var the user set
            # doesn't just vanish from the audit (gh #145). ASCII-only (cp1252-safe).
            lines.append(f"  (not used by this surface, so not shown: {', '.join(hidden)})")
        toml_paths = getattr(self, "_toml_paths", [])
        malformed = self.malformed_toml()
        lines.append("")
        if toml_paths:
            lines.append("  TOML read from: " + ", ".join(str(p) for p in toml_paths))
        elif not malformed:
            lines.append("  TOML: no langstage.toml (or legacy deepagents.toml) found")
        for m in malformed:
            # A present-but-unparseable file is NOT "not found": say which file, why, and
            # that ALL of its keys were dropped (gh #175). ASCII-only (cp1252-safe).
            lines.append(
                f"  TOML: {m['path']} is MALFORMED and was ignored entirely "
                f"({m['error']}); using environment + defaults for its keys"
            )
        unknown = self.unknown_toml_keys()
        if unknown:
            # Surface keys the config silently ignored so a typo/misplacement is visible
            # on the same verb a user runs to check their config (gh langstage #120,
            # langstage-vscode #82). ASCII-only (cp1252-safe).
            lines.append(
                "  unknown TOML keys (ignored - a typo or wrong table?): " + ", ".join(unknown)
            )
            for dotted, real in self._typo_hints().items():
                lines.append(f"    {dotted}: did you mean {real}?")
            for dotted, bare in self._misplaced_bare_keys().items():
                lines.append(
                    f"    {dotted}: '{bare}' is a top-level key - move it to the top of "
                    "the file, above every [table] header"
                )
        if configurable:
            lines.append("")
            lines.append("  LangGraph configurable:")
            for k, v in mask_secrets(dict(configurable)).items():
                if is_secret_name(k) and v == SECRET_MASK:
                    v_str = f"{SECRET_MASK} (set)"  # never the credential itself (gh #213)
                else:
                    v_str = str(v)
                    if len(v_str) > 50:
                        v_str = v_str[:50] + "..."
                lines.append(f"    {k}: {v_str}")
        return "\n".join(lines)


def _value_issue(
    kind: str, field: str, source: str, value: Any, exc: Exception, used: Any
) -> dict:
    """One :meth:`HostConfig.config_issues` entry for a degraded value."""
    return {
        "kind": kind,
        "field": field,
        "source": source,
        "value": value,
        "error": f"{type(exc).__name__}: {exc}",
        "used": used,
        "message": f"{kind.replace('_', ' ')} {field}={value!r} from {source} ignored "
                   f"({type(exc).__name__}: {exc}); using {used!r}",
    }


_NUMERIC_TYPES: dict[str, type] = {"int": int, "float": float}


def _normalize_path_value(kind: str, value: Any, base: Path | None) -> Any:
    """Expand ``~`` in a path-valued field and, when ``base`` is given (the value came
    from a TOML file), resolve a relative path against it. See ``HostConfig._TOML_PATHS``.

    ``kind == "spec"``: only the file half of a ``file.py:attr`` spec is touched; a dotted
    ``module:attr`` spec (and a malformed one, left for the loader to reject with its
    clear message) passes through, whitespace-stripped.
    """
    if kind == "spec":
        if not isinstance(value, str):
            return value
        spec = value.strip()
        try:
            module_path, obj_name = parse_agent_spec(spec)
        except ValueError:
            return spec
        if not is_file_spec(module_path):
            return spec
        file_path = Path(module_path).expanduser()
        if base is not None and not file_path.anchor:
            file_path = base / file_path
        elif file_path == Path(module_path):
            return spec  # untouched: keep the user's exact spelling
        return f"{file_path}:{obj_name}"
    # kind == "path"
    if not isinstance(value, (str, os.PathLike)):
        return value
    path = Path(value)
    expanded = path.expanduser()
    # ``anchor``, not ``is_absolute()``: a drive-less rooted "/tmp/ws" on Windows is
    # not relative to the toml file either.
    if base is not None and not expanded.anchor:
        return base / expanded
    return expanded if expanded != path else value


def _numeric_field_type(f: Any) -> type | None:
    """Return ``int``/``float`` if the field declares a plain numeric type, else None.

    Prefers the annotation (the declared type is the authority) and falls back to
    the default's type, so it works whether or not the declaring module uses
    ``from __future__ import annotations``.

    ``bool`` is deliberately never returned even though it is a subclass of
    ``int``: a bool *field* must keep accepting TOML ``true``/``false`` untouched,
    and a bool supplied *for* a numeric field is malformed input, not ``1``.
    """
    ann = getattr(f, "type", None)
    if isinstance(ann, type):
        if ann is bool:
            return None
        if ann in (int, float):
            return ann
    elif isinstance(ann, str) and ann in _NUMERIC_TYPES:
        return _NUMERIC_TYPES[ann]
    default = getattr(f, "default", None)
    if isinstance(default, bool):
        return None
    if isinstance(default, (int, float)):
        return type(default)
    return None


def _is_bool_field(f: Any) -> bool:
    """True if the field declares a plain ``bool`` (annotation first, then default)."""
    ann = getattr(f, "type", None)
    if ann is bool or ann == "bool":
        return True
    if isinstance(ann, (type, str)):  # declared as something else (int, "bool | None", ...)
        return False
    return isinstance(getattr(f, "default", None), bool)


def _is_str_field(f: Any) -> bool:
    """True if the field declares plain text: ``str`` or ``str | None`` (annotation
    first, then a ``str`` default)."""
    ann = getattr(f, "type", None)
    if ann is str:
        return True
    if isinstance(ann, str):
        return ann.replace(" ", "") in ("str", "str|None", "None|str", "Optional[str]")
    if isinstance(ann, type):  # declared as something else (int, Path, dict, ...)
        return False
    if ann is not None:  # a typing construct: Optional[str] / str | None
        args = set(getattr(ann, "__args__", ()) or ())
        return bool(args) and args <= {str, type(None)} and str in args
    return isinstance(getattr(f, "default", None), str)


def _coerce(f: Any, value: Any) -> Any:
    """Coerce a TOML or override value to the field's declared shape (Path, bool, numeric, text).

    TOML is typed, but nothing checked that a value's type matched the field it
    landed in — only ``Path`` fields were coerced, and everything else was passed
    through verbatim. So the single most common TOML mistake, quoting a number
    (``execute_timeout = "300"``), yielded the Python ``str`` ``'300'`` for a field
    declared ``float``: ``--show-config`` strips the quotes so it looked correct,
    and the defect surfaced far away as a raw ``TypeError`` the first time
    something did arithmetic on it, with no pointer back to ``langstage.toml``.

    Numeric fields are now cast, so a value that can sensibly be coerced is
    (``"300"`` -> ``300.0``). One that can't (``"warm"``, ``true``, a table)
    raises ``ValueError``/``TypeError``; ``resolve()`` catches it, keeps the
    default, and prints the same one-line ``note: ignoring malformed ...; using
    default ... instead.`` the numeric env casters and malformed-syntax TOML
    (gh #42) already emit. (gh langstage-jupyter #78)
    """
    if isinstance(getattr(f, "default", None), Path) and not isinstance(value, Path):
        return Path(value)

    if _is_bool_field(f):
        # The bool sibling of the numeric cast (gh langstage-jupyter #133): a QUOTED
        # TOML bool (``virtual_mode = "false"``) used to pass through as the str
        # 'false' -- truthy -- so the setting was silently inverted while
        # --show-config printed ``false``. Strings go through the same strict caster
        # the env layer uses (1/true/yes/on, 0/false/no/off; anything else raises ->
        # resolve() degrades to the default + note). An integer 0/1 is accepted (it
        # used to work by truthiness); any other type is malformed.
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return _env_bool_strict(value)
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        raise TypeError(f"expected bool, got {type(value).__name__} {value!r}")

    numeric = _numeric_field_type(f)
    if numeric is not None:
        # Check bool BEFORE the isinstance(value, numeric) fast path: bool subclasses
        # int, so `temperature = true` would otherwise sail through (or coerce to 1.0).
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise TypeError(f"expected {numeric.__name__}, got {type(value).__name__}")
        if isinstance(value, numeric):
            return value
        coerced = numeric(value)
        # Reject a fractional value for an int field rather than silently truncating
        # it. `port = 8050.7` -> 8050 would be exactly the defect this fix exists to
        # close: a wrong-typed value quietly accepted as something the user did not
        # write. An integral float (`8050.0`, or a config generator's "8050.0") is
        # unambiguous, so it still coerces. (gh langstage-jupyter #78)
        if numeric is int and float(value) != coerced:
            raise ValueError(f"expected int, got non-integral {value!r}")
        return coerced

    if _is_str_field(f):
        # The text sibling (gh #225): a text field used to accept ANY TOML type, so
        # ``host = 127`` resolved to the int 127, config_issues() was empty, and
        # langstage-agui died with a raw TypeError at bind time. An integer is kept as
        # its digits (``jupyter_token = 12345`` / ``auth_password = 123456`` mean the
        # text the user typed; rejecting them would drop a password to the default
        # and turn auth OFF). A path object is text too. Anything else (a bool, a
        # float, a table, an array, a date) is malformed: resolve() degrades it to the
        # layer beneath + note + a config_issues() entry.
        if isinstance(value, str):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, os.PathLike):
            return os.fspath(value)
        raise TypeError(f"expected text, got {type(value).__name__} {value!r} (quote it)")
    return value


def _warn_malformed_env_value(
    var: str, value: str, exc: Exception, kept: Any, kept_src: str
) -> None:
    """One-line stderr note when a numeric ENV var can't be cast to its field's type.

    The env-side counterpart of :func:`_warn_malformed_toml_value` (gh #104). The env
    layer had gone unguarded — a single bad char in ``LANGSTAGE_PORT`` raised straight
    out of ``resolve()`` and crashed every entrypoint — even though this module's own
    docstrings already advertised that the "numeric env casters" emit exactly this
    note. Now they do.

    Unlike the TOML note, this reports the value that is actually *kept* and where it
    came from (``kept_src``), because the env layer sits above TOML: a rejected env
    var falls back to the ``langstage.toml`` value if one is set, and only otherwise to
    the default. Saying "using default" would be wrong (and would mask gh
    langstage-jupyter #83). ASCII-only so it can't crash a cp1252 Windows console.
    """
    dedupe = (var, value)
    if dedupe in _warned_malformed_env_value:
        return
    _warned_malformed_env_value.add(dedupe)
    # "default X" when nothing else set it; "X (toml (...))" when a real config
    # value is what the rejected env var falls back to.
    kept_desc = f"default {kept!r}" if kept_src == "default" else f"{kept!r} ({kept_src})"
    print(
        f"note: ignoring malformed {var}={value!r} "
        f"({type(exc).__name__}: {exc}); using {kept_desc} instead.",
        file=sys.stderr,
    )


def _warn_invalid_value(
    field: str, value: Any, exc: Exception, kept: Any, kept_src: str = "default"
) -> None:
    """One-line stderr note when a layer's value coerced fine but failed a validator.

    The semantic-validation counterpart of :func:`_warn_malformed_env_value` (gh langstage
    #123: an out-of-range port). Validation runs per layer, so the rejected value falls
    back to the valid layer beneath it (the ``langstage.toml`` value under a bad env var,
    not the built-in default; gh #189), and the note names that value and its source,
    like the caster note. ASCII-only so it can't crash a cp1252 Windows console. Deduped
    so several ``resolve()`` calls in one process don't repeat it.
    """
    dedupe = (field, str(value))
    if dedupe in _warned_invalid_value:
        return
    _warned_invalid_value.add(dedupe)
    kept_desc = f"default {kept!r}" if kept_src == "default" else f"{kept!r} ({kept_src})"
    print(
        f"note: ignoring invalid {field}={value!r} "
        f"({type(exc).__name__}: {exc}); using {kept_desc} instead.",
        file=sys.stderr,
    )


def _warn_malformed_override(
    field: str, value: Any, exc: Exception, kept: Any, kept_src: str = "default"
) -> None:
    """One-line stderr note when an override (a CLI flag / Python kwarg passed as
    ``overrides=`` or to :meth:`HostConfig.merge`) can't be coerced to its field's type
    (gh #225). Same shape as the env and TOML notes; deduped per process."""
    dedupe = ("override:" + field, repr(value))
    if dedupe in _warned_invalid_value:
        return
    _warned_invalid_value.add(dedupe)
    kept_desc = f"default {kept!r}" if kept_src == "default" else f"{kept!r} ({kept_src})"
    print(
        f"note: ignoring malformed override {field}={value!r} "
        f"({type(exc).__name__}: {exc}); using {kept_desc} instead.",
        file=sys.stderr,
    )


def _warn_malformed_toml_value(
    key: str, value: Any, exc: Exception, kept: Any, paths: list[Path],
    kept_src: str = "default",
) -> None:
    """One-line stderr note when a TOML value can't be coerced to its field's type.

    Mirrors the numeric env casters' note and #42's malformed-syntax note: name what
    was ignored, why, and what is used instead. It also names the file, because the
    whole point of gh langstage-jupyter #78 is that the user was never pointed back
    at ``langstage.toml``. A bad project value falls back to the global config value
    when one is set (gh #207), so the note names the kept value and its source, like
    the env note. ``paths`` ends with the offending file (langstage-hermes calls this
    too, with the old positional signature). ASCII-only so it can't crash a cp1252 Windows console.
    """
    dedupe = (key, repr(value))
    if dedupe in _warned_malformed_toml_value:
        return
    _warned_malformed_toml_value.add(dedupe)
    where = f" in {paths[-1]}" if paths else ""
    kept_desc = f"default {kept!r}" if kept_src == "default" else f"{kept!r} ({kept_src})"
    print(
        f"note: ignoring malformed {key}={value!r}{where} "
        f"({type(exc).__name__}: {exc}); using {kept_desc} instead.",
        file=sys.stderr,
    )
