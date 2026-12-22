"""Fleet telemetry: sanitized, versioned event files that IT collects from every machine.

Each machine writes the telemetry events it has not exported yet to

    <dir>/<machine_id>/<UTC time>-<count>.jsonl          (written whole, then renamed into place)

one JSON object per line, every one in the envelope

    {"schema": "subcortex.telemetry/1", "type": ..., "event_id": ..., "ts": ...,
     "org": ..., "team": ..., "developer_id": ..., "machine_id": ..., "subcortex_version": ...}

plus the fields of its type (TYPES below). The org's device-management agent gathers the files;
`subcortex telemetry merge` combines them into one dataset and `subcortex telemetry report`
summarises usage and benefit.

What never leaves the machine: prompts, instructions, model output, file contents, file and
directory names, notes, URLs and host names. Every record is built field by field from an
allowlist, never copied from a row; identifiers (developer, machine, sessions, repositories,
calls) are HMAC-SHA256 pseudonyms under the org's salt.

Managed configuration. An org enables export in a managed file that a developer cannot edit:

    Linux   /etc/subcortex/managed.toml
    macOS   /Library/Application Support/subcortex/managed.toml
    Windows %ProgramData%\\subcortex\\managed.toml

    [telemetry_export]
    enabled = true                 # required: local config and environment cannot turn it off
    dir = "/var/lib/subcortex/export"
    salt = "<org secret>"          # same on every machine, so pseudonyms join across machines
    org = "acme"
    team = "payments"              # per machine, templated by device management
    developer = "jdoe@acme.com"    # optional; default: the OS user name (hashed either way)

`SUBCORTEX_MANAGED_CONFIG` points at another managed file only where no system file exists (for
tests and for unmanaged machines). Without managed config, a developer may enable export in
their own config.toml under the same section.
"""

from __future__ import annotations

import getpass
import hashlib
import hmac
import json
import logging
import math
import os
import platform
import re
import secrets
import socket
import sqlite3
import sys
import threading
import time
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

from subcortex import __version__
from subcortex.hardware import is_local_backend_url
from subcortex.holdout import HOLDOUT, TREATMENT, UNLINKED, arm_for

logger = logging.getLogger("subcortex.telemetry_export")

SCHEMA = "subcortex.telemetry/1"
SECTION = "telemetry_export"
STATE_FILE = "telemetry_export_state.json"
SALT_FILE = "telemetry_export_salt"
LOCK_FILE = "telemetry_export.lock"
LOCK_STALE_SECONDS = 600
TMP_STALE_SECONDS = 3600
BACKGROUND_SETTLE_SECONDS = 60.0
MAX_EVENTS_PER_FILE = 50_000
_COL_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

TYPES = {
    "install": "one per export file: subcortex version, OS, backend, model, GPU, policy",
    "session": "a Claude Code session seen by subcortex: start source, repository pseudonym, holdout arm",
    "ask": "one local model call: task class, output mode, status, tokens, latency, checks, cost estimates",
    "tool_call": "one MCP tool call: tool, status, latency, result mode",
    "tool_io": "bytes and blocking time of a tool call at the protocol boundary",
    "feedback": "accept / reject / escalate / skip of ask results, with reason codes",
    "skip": "a task the agent chose not to delegate, with the reason code",
    "cloud_event": "Claude Code's own telemetry: API requests (cost, tokens, timing), tool results, prompts, errors",
    "cloud_metric": "Claude Code's metrics: commits, pull requests, lines changed, active time",
}


# --------------------------------------------------------------------------------- settings


def system_managed_path() -> Path:
    if sys.platform == "darwin":
        return Path("/Library/Application Support/subcortex/managed.toml")
    if os.name == "nt":
        return Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "subcortex" / "managed.toml"
    return Path("/etc/subcortex/managed.toml")


def managed_config_path(env: Mapping[str, str] | None = None) -> Path | None:
    """The system file wins; the environment may name one only where there is none."""
    env = env if env is not None else os.environ
    system = system_managed_path()
    if system.is_file():
        return system
    override = (env.get("SUBCORTEX_MANAGED_CONFIG") or "").strip()
    if override and Path(override).expanduser().is_file():
        return Path(override).expanduser()
    return None


def _section(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return {}
    sec = data.get(SECTION)
    return sec if isinstance(sec, dict) else {}


@dataclass
class ExportSettings:
    enabled: bool
    required: bool  # set by managed config: nothing local can turn it off
    dir: Path
    data_dir: Path
    salt: bytes
    salt_source: str  # "managed", "config" or "install" (random per install: no cross-machine join)
    org: str | None
    team: str | None
    developer: str
    interval_hours: float
    managed_path: str | None
    holdout_rate: float
    backend_url: str
    backend_type: str
    model: str
    data_policy: str


def load_settings(config: Any, env: Mapping[str, str] | None = None) -> ExportSettings:
    env = env if env is not None else os.environ
    mpath = managed_config_path(env)
    managed = _section(mpath)
    local = _section(Path(getattr(config, "config_path", "")) if getattr(config, "config_path", None) else None)
    data_dir = Path(config.db_path).parent

    required = managed.get("enabled") is True

    def pick(key: str, default: Any = None) -> Any:
        if managed.get(key) not in (None, ""):
            return managed[key]
        # When the org requires export, local config cannot redirect, slow down or spoof settings.
        if not required and local.get(key) not in (None, ""):
            return local[key]
        return default

    enabled = required or (local.get("enabled") is True and managed.get("enabled") is not False)
    if managed.get("salt"):
        salt, source = str(managed["salt"]).encode("utf-8"), "managed"
    elif not required and local.get("salt"):
        salt, source = str(local["salt"]).encode("utf-8"), "config"
    elif enabled:
        salt, source = _install_salt(data_dir), "install"
    else:
        salt, source = b"", "none"  # export is off: leave no salt file behind
    team = pick("team") or (env.get("SUBCORTEX_TEAM") or "").strip() or None
    try:
        interval = float(pick("interval_hours", 24))
        if not math.isfinite(interval) or interval < 0.0:
            interval = 24.0
    except (TypeError, ValueError):
        interval = 24.0
    return ExportSettings(
        enabled=enabled, required=required,
        dir=Path(str(pick("dir", data_dir / "telemetry-export"))).expanduser(),
        data_dir=data_dir, salt=salt, salt_source=source,
        org=str(pick("org")) if pick("org") else None, team=str(team) if team else None,
        developer=str(pick("developer") or _os_user()),
        interval_hours=interval,
        managed_path=str(mpath) if mpath else None,
        holdout_rate=float(getattr(config, "holdout_rate", 0.0) or 0.0),
        backend_url=str(getattr(config, "backend_url", "")),
        backend_type=str(getattr(config, "backend_type", "")),
        model=str(getattr(config, "default_model", "") or ""),
        data_policy=str(getattr(config, "data_policy", "") or ""),
    )


def _os_user() -> str:
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001 - no user name on some service accounts
        return "unknown"


def _install_salt(data_dir: Path) -> bytes:
    path = data_dir / SALT_FILE
    try:
        if path.is_file():
            return path.read_bytes().strip()
        data_dir.mkdir(parents=True, exist_ok=True)
        salt = secrets.token_hex(32).encode("ascii")
        path.write_bytes(salt)
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return salt
    except OSError as exc:
        logger.warning("Could not persist install salt at %s (%s); using ephemeral salt", path, exc)
        return secrets.token_hex(32).encode("ascii")


# ------------------------------------------------------------------------------ pseudonyms


class Pseudonyms:
    def __init__(self, salt: bytes) -> None:
        self._salt = salt

    def __call__(self, kind: str, value: Any) -> str | None:
        if value is None or value == "":
            return None
        mac = hmac.new(self._salt, f"{kind}:{value}".encode("utf-8"), hashlib.sha256)
        return mac.hexdigest()[:20]


_LABEL_RE = re.compile(r"[^a-z0-9_.:\-]+")


_LABEL_HEAD_RE = re.compile(r"[a-z0-9][a-z0-9_.:\-]*")


def _label(value: Any, limit: int = 48) -> str | None:
    """A class label or code (`extraction`, `ctx_exceeded`): its leading run of safe characters.

    Agents write some of these freely, so anything after the first unsafe character (a space, a
    slash) is dropped rather than kept in another form: "Extraction /home/alice" -> "extraction"."""
    if value is None:
        return None
    m = _LABEL_HEAD_RE.match(str(value).strip().lower())
    return m.group(0)[:limit] if m else None


def _name(value: Any, limit: int = 96) -> str | None:
    """A product name set by software, not typed in a session (a model, a GPU, an OS release)."""
    if value is None:
        return None
    s = _LABEL_RE.sub("_", str(value).strip().lower()).strip("_")
    return s[:limit] or None


def _num(value: Any) -> float | int | None:
    if value is None or isinstance(value, bool):
        return None if value is None else int(value)
    if isinstance(value, (int, float)):
        return value
    try:
        f = float(value)
        return int(f) if f.is_integer() and "." not in str(value) else f
    except (TypeError, ValueError):
        return None


def _bool_opt(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
    return None


def _holdout_arm(sid: Any, rate: float) -> str:
    if not sid:
        return UNLINKED
    if rate <= 0.0:
        return "off"
    return arm_for(str(sid), rate)


def _connect_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)


def _iso(ts: Any) -> str | None:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(timespec="milliseconds")
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _json(raw: Any, default: Any) -> Any:
    try:
        return json.loads(raw) if raw else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------------------ extraction


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _rows(conn: sqlite3.Connection, table: str, after: int, limit: int) -> list[sqlite3.Row]:
    if not _table_exists(conn, table):
        return []
    return conn.execute(f'SELECT * FROM "{table}" WHERE id > ? ORDER BY id LIMIT ?', (after, limit)).fetchall()


def _get(row: sqlite3.Row, key: str) -> Any:
    return row[key] if key in row.keys() else None


_CHECK_KEYS = ("fields", "verified", "judge", "failed", "verified_absent", "filled_from_file",
               "confirmed_by_second_reading", "retried", "fixed_by_retry", "items", "labelled",
               "rules", "claims", "flagged", "confirmed", "rejected_by_second_reading", "quotes_verified",
               "questions", "located", "symbols_indexed", "files_changed", "edits_applied", "attempts")
_TOOL_META_KEYS = ("event", "reason_code", "status", "output", "model", "refusal", "cached", "write_to",
                   "local_calls", "enabled", "window")


def _client_session_for(row: sqlite3.Row, ctx: dict[str, Any]) -> str | None:
    hit = ctx["client_by_call"].get(row["id"])
    if hit:
        return hit
    windows = ctx["client_windows"].get(_get(row, "session_id"))
    if not windows:
        return None
    ts = _get(row, "created_at")
    if isinstance(ts, (int, float)):
        for start, end, csid in windows:
            if start <= ts <= end + 1.0:
                return csid
        latest: str | None = None
        for start, _end, csid in windows:
            if start <= ts:
                latest = csid
        if latest is not None:
            return latest
    return windows[0][2]


def _ask(row: sqlite3.Row, p: Pseudonyms, ctx: dict[str, Any]) -> dict[str, Any]:
    key = _get(row, "call_key") or ""
    base, _, part = str(key).partition(":")
    checks = _json(_get(row, "checks_json"), {})
    out = {
        "session_ref": p("server_session", _get(row, "session_id")),
        "client_session_ref": p("client_session", _client_session_for(row, ctx)),
        "call_ref": p("call", base) if base else None,
        "call_part": _label(part, 16),
        "backend_type": _label(_get(row, "backend_type")),
        "backend_where": ("loopback" if is_local_backend_url(str(_get(row, "backend_url") or "")) else "lan_or_remote"),
        "model": _name(_get(row, "model")),
        "reference_model": _name(_get(row, "reference_model")),
        "task_class": _label(_get(row, "task_tag")),
        "output_mode": _label(_get(row, "output_format")),
        "status": _label(_get(row, "status")),
        "error_type": _label(_get(row, "error_type")),
        "finish_reason": _label(_get(row, "finish_reason")),
        "files_count": _num(_get(row, "files_count")),
        "bytes_read_locally": _num(_get(row, "bytes_read_locally")),
        "bytes_returned_to_cloud": _num(_get(row, "bytes_returned_to_cloud")),
        "instruction_chars": _num(_get(row, "instruction_chars")),
        "instruction_ref": p("instruction", _get(row, "instruction_hash")),
        "local_prompt_tokens": _num(_get(row, "prompt_tokens")),
        "local_completion_tokens": _num(_get(row, "completion_tokens")),
        "tokens_estimated": bool(_get(row, "tokens_estimated")),
        "num_ctx": _num(_get(row, "num_ctx")),
        "ttft_ms": _num(_get(row, "ttft_ms")),
        "latency_ms": _num(_get(row, "total_latency_ms")),
        "load_ms": _num(_get(row, "load_duration_ms")),
        "tokens_per_sec": _num(_get(row, "tokens_per_sec")),
        "cold_start": bool(_get(row, "cold_start")),
        "est_cloud_cost_usd": _num(_get(row, "estimated_cost_usd")),
        "est_cloud_reingestion_usd": _num(_get(row, "cloud_reingestion_cost_usd")),
        "est_net_cost_avoided_usd": _num(_get(row, "net_cost_avoided_usd")),
        "context_bloat": bool(_get(row, "context_bloat")),
        "cache_ttl_risk": bool(_get(row, "cache_ttl_risk")),
        "degenerate_output": bool(_get(row, "degenerate_output")),
        "degenerate_reason": _label(_get(row, "degenerate_reason")),
        "is_rework": bool(_get(row, "is_rework")),
        "rework_reason": _label(_get(row, "rework_reason")),
        "citations_total": _num(_get(row, "citations_total")),
        "citations_verified": _num(_get(row, "citations_verified")),
    }
    if isinstance(checks, dict):
        for k in _CHECK_KEYS:
            if isinstance(checks.get(k), (int, float)) and not isinstance(checks.get(k), bool):
                out[f"checks_{k}"] = checks[k]
    return out


def _tool_call(row: sqlite3.Row, p: Pseudonyms, ctx: dict[str, Any]) -> dict[str, Any]:
    meta = _json(_get(row, "metadata_json"), {})
    out = {
        "session_ref": p("server_session", _get(row, "session_id")),
        "tool": _label(_get(row, "tool_name")),
        "status": _label(_get(row, "status")),
        "latency_ms": _num(_get(row, "latency_ms")),
        "error_type": _label(_get(row, "error_type")),
    }
    if isinstance(meta, dict):
        for k in _TOOL_META_KEYS:
            v = meta.get(k)
            if isinstance(v, bool):
                out[f"meta_{k}"] = v
            elif isinstance(v, (int, float)):
                out[f"meta_{k}"] = v
            elif isinstance(v, str):
                out[f"meta_{k}"] = _name(v) if k == "model" else _label(v, 96)
    return out


def _tool_io(row: sqlite3.Row, p: Pseudonyms, ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_ref": p("server_session", _get(row, "server_session_id")),
        "client_session_ref": p("client_session", _get(row, "client_session_id")),
        "tool": _label(_get(row, "tool_name")),
        "status": _label(_get(row, "status")),
        "blocked_seconds": _num(_get(row, "blocked_seconds")),
        "synchronous": bool(_get(row, "synchronous")),
        "args_bytes": _num(_get(row, "args_bytes")),
        "result_bytes": _num(_get(row, "result_bytes")),
        "has_call": _get(row, "call_id") is not None,
        "has_skip": _get(row, "skip_id") is not None,
    }


def _feedback(row: sqlite3.Row, p: Pseudonyms, ctx: dict[str, Any]) -> dict[str, Any]:
    keys = _json(_get(row, "call_keys_json"), [])
    keys = [str(k).partition(":")[0] for k in keys if k] if isinstance(keys, list) else []
    files = _json(_get(row, "files_json"), [])
    return {
        "session_ref": p("server_session", _get(row, "session_id")),
        "event": _label(_get(row, "event")),
        "reason_code": _label(_get(row, "reason_code")),
        "task_class": _label(_get(row, "task_class")),
        "call_refs": [p("call", k) for k in keys],
        "files_count": len(files) if isinstance(files, list) else 0,
        "has_note": bool(_get(row, "note")),
    }


def _skip(row: sqlite3.Row, p: Pseudonyms, ctx: dict[str, Any]) -> dict[str, Any]:
    files = _json(_get(row, "candidate_files_json"), [])
    return {
        "session_ref": p("server_session", _get(row, "session_id")),
        "reason_code": _label(_get(row, "reason_code")),
        "task_class": _label(_get(row, "task_tag")),
        "candidate_files_count": len(files) if isinstance(files, list) else 0,
        "has_note": bool(_get(row, "note")),
    }


def _session(row: sqlite3.Row, p: Pseudonyms, ctx: dict[str, Any]) -> dict[str, Any]:
    sid = _get(row, "client_session_id")
    return {
        "client_session_ref": p("client_session", sid),
        "source": _label(_get(row, "source")),
        "repo_ref": p("repo", _get(row, "cwd")),
        "holdout_arm": _holdout_arm(sid, ctx["holdout_rate"]),
        "holdout_rate": ctx["holdout_rate"],
    }


def _cloud_event(row: sqlite3.Row, p: Pseudonyms, ctx: dict[str, Any]) -> dict[str, Any]:
    sid = _get(row, "session_id")
    return {
        "client_session_ref": p("client_session", sid),
        "prompt_ref": p("prompt", _get(row, "prompt_id")),
        "name": _label(_get(row, "name")),
        "seq": _num(_get(row, "seq")),
        "model": _name(_get(row, "model")),
        "query_source": _label(_get(row, "query_source")),
        "duration_ms": _num(_get(row, "duration_ms")),
        "ttft_ms": _num(_get(row, "ttft_ms")),
        "input_tokens": _num(_get(row, "input_tokens")),
        "output_tokens": _num(_get(row, "output_tokens")),
        "cache_read_tokens": _num(_get(row, "cache_read_tokens")),
        "cache_creation_tokens": _num(_get(row, "cache_creation_tokens")),
        "cost_usd": _num(_get(row, "cost_usd")),
        "status_code": _num(_get(row, "status_code")),
        "tool": _label(_get(row, "tool_name")),
        "success": _bool_opt(_get(row, "success")),
        "mcp_server": _label(_get(row, "mcp_server")),
        "mcp_tool": _label(_get(row, "mcp_tool")),
        "holdout_arm": _holdout_arm(sid, ctx["holdout_rate"]),
        "holdout_rate": ctx["holdout_rate"],
    }


def _cloud_metric(row: sqlite3.Row, p: Pseudonyms, ctx: dict[str, Any]) -> dict[str, Any]:
    sid = _get(row, "session_id")
    return {
        "client_session_ref": p("client_session", sid),
        "name": _name(_get(row, "name")),
        "kind": _label(_get(row, "type_attr")),
        "model": _name(_get(row, "model")),
        "value": _num(_get(row, "value")),
        "temporality": _label(_get(row, "temporality")),
        "start": _iso(_get(row, "start_ts")),
        "end": _iso(_get(row, "end_ts")),
        "holdout_arm": _holdout_arm(sid, ctx["holdout_rate"]),
        "holdout_rate": ctx["holdout_rate"],
    }


# (table, type, builder, timestamp column)
SOURCES: tuple[tuple[str, str, Callable[..., dict[str, Any]], str], ...] = (
    ("client_sessions", "session", _session, "created_at"),
    ("delegation_calls", "ask", _ask, "created_at"),
    ("mcp_tool_events", "tool_call", _tool_call, "created_at"),
    ("tool_io", "tool_io", _tool_io, "returned_at"),
    ("call_feedback", "feedback", _feedback, "created_at"),
    ("delegation_skips", "skip", _skip, "created_at"),
    ("client_otel_events", "cloud_event", _cloud_event, "ts"),
    ("client_otel_metrics", "cloud_metric", _cloud_metric, "end_ts"),
)


def _context(conn: sqlite3.Connection, holdout_rate: float) -> dict[str, Any]:
    by_call: dict[int, str] = {}
    windows: dict[str, list[tuple[float, float, str]]] = {}
    if _table_exists(conn, "tool_io"):
        for r in conn.execute("SELECT call_id, server_session_id, client_session_id, accepted_at, returned_at "
                              "FROM tool_io WHERE client_session_id IS NOT NULL ORDER BY accepted_at ASC, id ASC"):
            if r[0] is not None:
                by_call[int(r[0])] = r[2]
            windows.setdefault(r[1], []).append((float(r[3]), float(r[4]), r[2]))
    return {"client_by_call": by_call, "client_windows": windows, "holdout_rate": holdout_rate}


def _gpu_summary() -> dict[str, Any]:
    try:
        from subcortex.hardware import discover_hardware
        hw = discover_hardware("http://127.0.0.1")
        gpus = [{"name": _name(g.name), "vendor": _name(g.vendor), "vram_mb": g.vram_total_mb} for g in hw.gpus]
        return {"cpu_count": hw.cpu_count, "ram_mb": hw.ram_total_mb, "gpus": gpus}
    except Exception:  # noqa: BLE001 - hardware discovery is best effort
        return {"gpus": []}


def _install_record(s: ExportSettings) -> dict[str, Any]:
    return {
        "os": _name(platform.system()), "os_release": _name(platform.release(), 64),
        "arch": _name(platform.machine()), "python": platform.python_version(),
        "backend_type": _label(s.backend_type), "default_model": _name(s.model),
        "backend_where": "loopback" if is_local_backend_url(s.backend_url) else "lan_or_remote",
        "data_policy": _label(s.data_policy), "holdout_rate": s.holdout_rate,
        "export_required": s.required, "salt_source": s.salt_source,
        **_gpu_summary(),
    }


# ------------------------------------------------------------------------------- export


def identity(s: ExportSettings) -> dict[str, Any]:
    p = Pseudonyms(s.salt)
    return {
        "org": _label(s.org, 64), "team": _label(s.team, 64),
        "developer_id": p("developer", s.developer.strip().lower()),
        "machine_id": p("machine", f"{s.developer.strip().lower()}@{socket.gethostname().lower()}"),
        "subcortex_version": __version__,
    }


def _state(s: ExportSettings) -> dict[str, Any]:
    return _json((s.data_dir / STATE_FILE).read_text(encoding="utf-8"), {}) \
        if (s.data_dir / STATE_FILE).is_file() else {}


def _save_state(s: ExportSettings, state: dict[str, Any]) -> None:
    path = s.data_dir / STATE_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def pending_events(db_path: Path, s: ExportSettings, state: dict[str, Any] | None = None,
                   limit: int = MAX_EVENTS_PER_FILE, *,
                   settle_seconds: float = 0.0) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The events not exported yet (at most `limit`), and the watermark each table reaches."""
    state = state if state is not None else _state(s)
    marks = dict(state.get("watermarks") or {})
    salt = s.salt or secrets.token_hex(16).encode("ascii")
    who = identity(ExportSettings(**{**s.__dict__, "salt": salt})) if not s.salt else identity(s)
    p = Pseudonyms(salt)
    events: list[dict[str, Any]] = []
    if not Path(db_path).is_file():
        return events, marks
    cutoff = (time.time() - settle_seconds) if settle_seconds > 0 else None
    conn = _connect_ro(Path(db_path))
    conn.row_factory = sqlite3.Row
    try:
        base_ctx: dict[str, Any] = {"holdout_rate": s.holdout_rate}
        ask_ctx: dict[str, Any] | None = None
        for table, kind, build, ts_col in SOURCES:
            room = limit - len(events)
            if room <= 0:
                break
            rows = _rows(conn, table, int(marks.get(table, 0)), room)
            if not rows:
                continue
            ctx = base_ctx
            if table == "delegation_calls":
                if ask_ctx is None:
                    ask_ctx = _context(conn, s.holdout_rate)
                ctx = ask_ctx
            for row in rows:
                raw_ts = _get(row, ts_col)
                if cutoff is not None and isinstance(raw_ts, (int, float)) and raw_ts > cutoff:
                    break
                body = build(row, p, ctx)
                events.append({
                    "schema": SCHEMA, "type": kind,
                    "event_id": p("event", f"{who['machine_id']}:{table}:{row['id']}"),
                    "ts": _iso(raw_ts), **who, **body,
                })
                marks[table] = int(row["id"])
    finally:
        conn.close()
    return events, marks


class _Lock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.held = False
        self._fd: int | None = None

    def __enter__(self) -> "_Lock":
        if fcntl is not None:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    os.close(fd)
                    return self
                self._fd = fd
                self.held = True
                try:
                    os.ftruncate(fd, 0)
                    os.write(fd, str(os.getpid()).encode("ascii"))
                except OSError:
                    pass
            except OSError:
                self.held = False
            return self
        try:
            if self.path.exists() and time.time() - self.path.stat().st_mtime > LOCK_STALE_SECONDS:
                self.path.unlink()
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("ascii"))
            os.close(fd)
            self.held = True
        except OSError:
            self.held = False
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)  # type: ignore[union-attr]
            except OSError:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        elif self.held:
            try:
                self.path.unlink()
            except OSError:
                pass
        self.held = False


def _cleanup_stale_tmp(out_dir: Path) -> None:
    now = time.time()
    try:
        for f in out_dir.glob(".*.tmp"):
            if now - f.stat().st_mtime > TMP_STALE_SECONDS:
                f.unlink()
    except OSError:
        pass


def export(config: Any, *, force: bool = False, settle_seconds: float = 0.0,
           env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Write every pending event to new files in the export folder. Returns what was done."""
    s = load_settings(config, env)
    if not s.enabled:
        return {"exported": 0, "reason": "disabled"}
    s.data_dir.mkdir(parents=True, exist_ok=True)
    with _Lock(s.data_dir / LOCK_FILE) as lock:
        if not lock.held:
            return {"exported": 0, "reason": "another export is running"}
        state = _state(s)
        last = float(state.get("last_export_at") or 0)
        if not force and time.time() - last < s.interval_hours * 3600:
            return {"exported": 0, "reason": "not due", "next_due_at": _iso(last + s.interval_hours * 3600)}
        who = identity(s)
        out_dir = s.dir / str(who["machine_id"])
        out_dir.mkdir(parents=True, exist_ok=True)
        _cleanup_stale_tmp(out_dir)
        files, total = [], 0
        while True:
            events, marks = pending_events(Path(config.db_path), s, state, settle_seconds=settle_seconds)
            if not events:
                break
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            install = {"schema": SCHEMA, "type": "install", "event_id": Pseudonyms(s.salt)(
                "event", f"{who['machine_id']}:install:{stamp}"), "ts": _iso(time.time()), **who,
                **_install_record(s)}
            path = out_dir / f"{stamp}-{len(events)}.jsonl"
            tmp = out_dir / f".{path.name}.tmp"
            with tmp.open("w", encoding="utf-8") as fh:
                for ev in [install, *events]:
                    fh.write(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n")
            os.replace(tmp, path)
            files.append(str(path))
            total += len(events)
            state["watermarks"] = marks
            _save_state(s, state)
            if len(events) < MAX_EVENTS_PER_FILE:
                break
        deferred = (total == 0 and settle_seconds > 0
                    and bool(pending_events(Path(config.db_path), s, state, limit=1, settle_seconds=0.0)[0]))
        if not deferred:
            state["last_export_at"] = time.time()
            _save_state(s, state)
        return {"exported": total, "files": files, "dir": str(out_dir)}


def maybe_export_in_background(config: Any) -> threading.Thread | None:
    """Called when the server starts: export if enabled and due, never blocking or failing the server."""
    try:
        if not load_settings(config).enabled:
            return None
    except Exception:  # noqa: BLE001
        return None

    def run() -> None:
        try:
            result = export(config, settle_seconds=BACKGROUND_SETTLE_SECONDS)
            if result.get("exported"):
                logger.info("Telemetry export: %d events to %s", result["exported"], result.get("dir"))
        except Exception as exc:  # noqa: BLE001 - telemetry must never break the server
            logger.warning("Telemetry export failed: %s", exc)

    t = threading.Thread(target=run, name="subcortex-telemetry-export", daemon=True)
    t.start()
    return t


def status(config: Any, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    s = load_settings(config, env)
    state = _state(s)
    preview = s if s.salt else ExportSettings(**{**s.__dict__, "salt": secrets.token_hex(16).encode("ascii")})
    events, _ = pending_events(Path(config.db_path), preview, state, limit=MAX_EVENTS_PER_FILE)
    counts: dict[str, int] = {}
    for e in events:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    return {
        "enabled": s.enabled,
        "required_by_org": s.required,
        "managed_config": s.managed_path,
        "export_dir": str(s.dir),
        "interval_hours": s.interval_hours,
        "salt_source": s.salt_source,
        "identity": identity(preview),
        "last_export_at": _iso(state.get("last_export_at")) if state.get("last_export_at") else None,
        "pending_events": counts,
        "never_sent": "prompts, instructions, model output, file contents, file and directory names, notes, "
                      "URLs and host names",
    }


def _latest_ids(db_path: Path) -> dict[str, int]:
    marks: dict[str, int] = {}
    if not Path(db_path).is_file():
        return marks
    conn = _connect_ro(Path(db_path))
    try:
        for table, *_ in SOURCES:
            if _table_exists(conn, table):
                marks[table] = int(conn.execute(f'SELECT coalesce(max(id), 0) FROM "{table}"').fetchone()[0])
    finally:
        conn.close()
    return marks


_ENVELOPE = {"schema", "type", "event_id", "ts", "org", "team", "developer_id", "machine_id", "subcortex_version"}


def compact(ev: dict[str, Any]) -> str:
    """One event as a line: time, type, then the fields that carry a value."""
    t = (ev.get("ts") or "")[11:19]
    rest = " ".join(f"{k}={json.dumps(v) if isinstance(v, (list, dict)) else v}" for k, v in ev.items()
                    if k not in _ENVELOPE and v not in (None, False, [], {}))
    return f"{t} {ev['type']:<12} {rest}"


def watch(config: Any, *, interval: float = 2.0, from_start: bool = False, as_json: bool = False,
          emit: Callable[[str], None] = print, stop: Callable[[], bool] = lambda: False,
          env: Mapping[str, str] | None = None) -> None:
    """Print each new event as the export would write it, as it is recorded. Changes nothing:
    export state, watermarks and files are left alone."""
    s = load_settings(config, env)
    if not s.salt:  # export off: show the events anyway, under a throwaway salt
        s.salt = secrets.token_hex(16).encode("ascii")
    pause = max(0.0, float(interval))
    state = {"watermarks": {} if from_start else _latest_ids(Path(config.db_path))}
    while not stop():
        events, marks = pending_events(Path(config.db_path), s, state, limit=1000)
        for ev in events:
            emit(json.dumps(ev, ensure_ascii=False) if as_json else compact(ev))
        state["watermarks"] = marks
        if len(events) < 1000:
            time.sleep(pause)


# --------------------------------------------------------------------------------- merge


def iter_export_files(paths: list[Path]) -> Iterator[Path]:
    for root in paths:
        if root.is_file() and root.suffix == ".jsonl":
            yield root
        elif root.is_dir():
            yield from sorted(f for f in root.rglob("*.jsonl") if not f.name.startswith("."))


def _sql_type(v: Any) -> str:
    if isinstance(v, bool) or isinstance(v, int):
        return "INTEGER"
    if isinstance(v, float):
        return "REAL"
    return "TEXT"


def merge(inputs: list[Path], out_db: Path) -> dict[str, Any]:
    """Load collected export files into one SQLite dataset, a table per event type.

    Repeated events (the same event_id) are kept once, so merging the same files twice, or
    overlapping collections, changes nothing. Lists are stored as JSON text."""
    out_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(out_db))
    cols: dict[str, set[str]] = {}
    for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        cols[t] = {r[1].lower() for r in conn.execute(f'PRAGMA table_info("{t}")')}
    stats = {"files": 0, "lines": 0, "inserted": 0, "duplicates": 0, "skipped": 0, "by_type": {}}
    try:
        for f in iter_export_files(inputs):
            stats["files"] += 1
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    stats["lines"] += 1
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        stats["skipped"] += 1
                        continue
                    if not isinstance(ev, dict):
                        stats["skipped"] += 1
                        continue
                    kind = ev.get("type")
                    if (not str(ev.get("schema", "")).startswith("subcortex.telemetry/")
                            or kind not in TYPES or not ev.get("event_id")
                            or not all(isinstance(k, str) and _COL_RE.match(k) for k in ev)):
                        stats["skipped"] += 1
                        continue
                    row = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                           for k, v in ev.items() if v is not None}
                    if kind not in cols:
                        conn.execute(f'CREATE TABLE "{kind}" (event_id TEXT PRIMARY KEY)')
                        cols[kind] = {"event_id"}
                    for k, v in row.items():
                        if k not in cols[kind]:
                            conn.execute(f'ALTER TABLE "{kind}" ADD COLUMN "{k}" {_sql_type(v)}')
                            cols[kind].add(k)
                    keys = list(row)
                    cur = conn.execute(
                        f'INSERT OR IGNORE INTO "{kind}" ({",".join(chr(34) + k + chr(34) for k in keys)}) '
                        f'VALUES ({",".join("?" for _ in keys)})', [row[k] for k in keys])
                    if cur.rowcount:
                        stats["inserted"] += 1
                        stats["by_type"][kind] = stats["by_type"].get(kind, 0) + 1
                    else:
                        stats["duplicates"] += 1
        conn.commit()
    finally:
        conn.close()
    return stats


def export_csv(db: Path, out_dir: Path) -> list[str]:
    import csv
    if not Path(db).is_file():
        raise FileNotFoundError(db)
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = _connect_ro(Path(db))
    written = []
    try:
        for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall():
            order = "ts" if "ts" in _cols(conn, t) else "event_id"
            cur = conn.execute(f'SELECT * FROM "{t}" ORDER BY "{order}"')
            path = out_dir / f"{t}.csv"
            with path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow([d[0] for d in cur.description])
                w.writerows(cur)
            written.append(str(path))
    finally:
        conn.close()
    return written


# -------------------------------------------------------------------------------- report


def _q(conn: sqlite3.Connection, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
    try:
        return conn.execute(sql, args).fetchall()
    except sqlite3.OperationalError:
        return []  # a type no machine has sent yet


def _union_distinct(conn: sqlite3.Connection, tables: list[str], col_name: str) -> int:
    parts = [f'SELECT "{col_name}" AS v FROM "{t}" WHERE "{col_name}" IS NOT NULL'
             for t in tables if col_name in _cols(conn, t)]
    if not parts:
        return 0
    val = _one(conn, f"SELECT count(DISTINCT v) FROM ({' UNION '.join(parts)})")
    return int(val or 0)


def _union_span(conn: sqlite3.Connection, tables: list[str]) -> tuple[str | None, str | None]:
    parts = [f'SELECT min(ts) AS a, max(ts) AS b FROM "{t}"' for t in tables if "ts" in _cols(conn, t)]
    if not parts:
        return None, None
    rows = _q(conn, f"SELECT min(a) AS a, max(b) AS b FROM ({' UNION ALL '.join(parts)})")
    return (rows[0]["a"], rows[0]["b"]) if rows else (None, None)


def _col(have: set[str], name: str, expr: str | None = None, default: str = "NULL") -> str:
    return (expr or name) if name in have else default


def report(db: Path, by: str = "team") -> dict[str, Any]:
    """Usage, quality and benefit across the fleet, grouped by team, model, week or developer."""
    if not Path(db).is_file():
        raise FileNotFoundError(db)
    group = {"team": "team", "model": "model", "week": "strftime('%Y-W%W', ts)",
             "developer": "developer_id", "org": "org"}[by]
    conn = _connect_ro(Path(db))
    conn.row_factory = sqlite3.Row
    try:
        present = [t for t in TYPES if _table_exists(conn, t)]
        t_from, t_to = _union_span(conn, present)
        id_tables = ["install"] if "install" in present else present
        sess_tables = ["session"] if "session" in present else [t for t in ("cloud_event", "tool_io", "ask") if t in present]
        head: dict[str, Any] = {
            "from": t_from, "to": t_to,
            "developers": _union_distinct(conn, id_tables, "developer_id"),
            "machines": _union_distinct(conn, id_tables, "machine_id"),
            "teams": _union_distinct(conn, id_tables, "team"),
            "sessions": _union_distinct(conn, sess_tables, "client_session_ref"),
        }
        g_ask = "model" if by == "model" else group
        have = _cols(conn, "ask")

        def col(name: str, expr: str | None = None) -> str:
            return _col(have, name, expr)

        usage = [dict(r) for r in _q(conn, f"""
            SELECT {g_ask if g_ask in have or (by == 'week' and 'ts' in have) else 'NULL'} AS grp,
                   count(DISTINCT {col('developer_id')}) AS developers,
                   count(DISTINCT coalesce({col('call_ref')}, event_id)) AS asks,
                   count(*) AS local_calls,
                   round(avg({col('status', "status = 'ok'")}), 4) AS ok_rate,
                   round(sum({col('latency_ms')}) / 1000.0, 1) AS local_seconds,
                   sum({col('local_prompt_tokens')}) AS local_tokens_in,
                   sum({col('local_completion_tokens')}) AS local_tokens_out,
                   sum({col('checks_items')}) AS items,
                   sum({col('checks_labelled')}) AS labelled,
                   sum({col('checks_verified')}) AS verified,
                   sum({col('checks_judge')}) AS judge,
                   sum({col('checks_failed')}) AS failed,
                   round(sum({col('est_net_cost_avoided_usd')}), 4) AS est_net_cost_avoided_usd
            FROM ask GROUP BY grp ORDER BY asks DESC""")] if have else []
        tc = _cols(conn, "tool_call")
        refusals = [dict(r) for r in _q(conn, f"""
            SELECT coalesce({_col(tc, 'meta_refusal')}, {_col(tc, 'error_type')}, {_col(tc, 'status')}) AS code,
                   count(*) AS n FROM tool_call
            WHERE tool = 'ask' AND ({"meta_status = 'refused' OR " if 'meta_status' in tc else ''}{_col(tc, 'status', "status != 'ok'", "0")})
            GROUP BY code ORDER BY n DESC""")] if "tool" in tc else []
        written = _one(conn, "SELECT round(avg(meta_write_to), 4) FROM tool_call WHERE tool = 'ask'") \
            if "tool" in tc and "meta_write_to" in tc else None
        fb = _cols(conn, "feedback")
        fb_grp = group if by != "model" else "team"
        feedback = [dict(r) for r in _q(conn, f"""
            SELECT {fb_grp if fb_grp in fb or (by == 'week' and 'ts' in fb) else 'NULL'} AS grp,
                   {_col(fb, 'event')} AS event, {_col(fb, 'reason_code')} AS reason_code, count(*) AS n
            FROM feedback GROUP BY grp, event, reason_code ORDER BY grp, n DESC""")] if fb else []

        ce_cols = _cols(conn, "cloud_event")

        def ce_val(name: str, default: str = "NULL") -> str:
            return name if name in ce_cols else default

        def ce_tok_expr() -> str:
            return " + ".join(f"coalesce({ce_val(c, '0')},0)" for c in
                              ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens"))

        g_cloud = "model" if by == "model" else group
        cloud = [dict(r) for r in _q(conn, f"""
            SELECT {g_cloud if g_cloud in ce_cols or (by == 'week' and 'ts' in ce_cols) else 'NULL'} AS grp,
                   count(*) AS requests,
                   count(DISTINCT {ce_val('client_session_ref')}) AS sessions,
                   round(sum({ce_val('cost_usd')}), 4) AS cost_usd,
                   sum({ce_tok_expr()}) AS tokens
            FROM cloud_event WHERE name = 'api_request' GROUP BY grp ORDER BY cost_usd DESC""")] if "name" in ce_cols else []

        rate_filter = " AND coalesce(holdout_rate, 0) > 0" if "holdout_rate" in ce_cols else ""
        holdout = [dict(r) for r in _q(conn, f"""
            SELECT holdout_arm AS arm, count(*) AS sessions, round(avg(cost), 4) AS mean_cloud_cost_per_session,
                   round(avg(tokens), 0) AS mean_tokens_per_session
            FROM (SELECT client_session_ref, holdout_arm, sum({ce_val('cost_usd')}) AS cost,
                         sum({ce_tok_expr()}) AS tokens
                  FROM cloud_event
                  WHERE name = 'api_request' AND client_session_ref IS NOT NULL
                    AND holdout_arm IN ('{HOLDOUT}', '{TREATMENT}'){rate_filter}
                  GROUP BY client_session_ref, holdout_arm)
            GROUP BY arm""")] if {"name", "holdout_arm", "client_session_ref"} <= ce_cols else []

        inst = _cols(conn, "install")
        hardware = [dict(r) for r in _q(conn, f"""
            SELECT {_col(inst, 'gpus')} AS gpus, {_col(inst, 'default_model')} AS model,
                   count(DISTINCT {_col(inst, 'machine_id')}) AS machines
            FROM install GROUP BY gpus, model ORDER BY machines DESC""")] if inst else []
        head["share_of_asks_written_to_answer"] = written
        g_sess = {"team": "c.team", "org": "c.org", "developer": "c.developer_id",
                  "week": "strftime('%Y-W%W', c.first_ts)"}.get(by, "c.team")

        def ce(name: str) -> str:
            return f"max({name})" if name in ce_cols else "NULL"

        tio_cols = _cols(conn, "tool_io")
        if {"client_session_ref", "tool"} <= tio_cols:
            if "status" in tio_cols:
                asked_ok = "max(tool = 'ask' AND coalesce(status, 'ok') = 'ok')"
                asked_ref = "max(tool = 'ask' AND status = 'refused')"
            else:
                asked_ok = "max(tool = 'ask')"
                asked_ref = "0"
            u_cte = (f"SELECT client_session_ref, {asked_ok} AS asked_ok, {asked_ref} AS asked_ref, "
                     "max(tool = 'feedback') AS fed FROM tool_io WHERE client_session_ref IS NOT NULL "
                     "GROUP BY client_session_ref")
        else:
            u_cte = "SELECT NULL AS client_session_ref, 0 AS asked_ok, 0 AS asked_ref, 0 AS fed WHERE 0"

        # Every session with cloud spend, by what it did with subcortex: asked it, got refused,
        # only declined it (feedback such as a skip), or never called it. A session that never
        # calls subcortex has no subcortex rows at all, so only this join with Claude Code's own
        # events can count it.
        sessions = [dict(r) for r in _q(conn, f"""
            WITH c AS (SELECT client_session_ref, {ce('org')} AS org, {ce('team')} AS team,
                              {ce('developer_id')} AS developer_id, min({ce_val('ts')}) AS first_ts,
                              sum({ce_val('cost_usd')}) AS cost, count(*) AS requests
                       FROM cloud_event WHERE name = 'api_request' AND client_session_ref IS NOT NULL
                       GROUP BY client_session_ref),
                 u AS ({u_cte}),
                 j AS (SELECT {g_sess} AS grp, c.cost, c.requests,
                              CASE WHEN u.asked_ok = 1 THEN 'used'
                                   WHEN u.asked_ref = 1 THEN 'refused'
                                   WHEN u.fed = 1 THEN 'declined'
                                   WHEN u.client_session_ref IS NOT NULL THEN 'looked_only'
                                   ELSE 'never_called' END AS use
                       FROM c LEFT JOIN u USING (client_session_ref))
            SELECT grp, use, count(*) AS sessions, round(sum(cost), 2) AS cloud_cost_usd,
                   round(avg(cost), 3) AS mean_cost_per_session, round(avg(requests), 1) AS mean_requests
            FROM j GROUP BY grp, use ORDER BY grp, use""")] if {"name", "client_session_ref"} <= ce_cols else []
        return {"by": by, "fleet": head, "sessions_by_use": sessions, "usage": usage, "ask_refusals": refusals, "feedback": feedback,
                "cloud_spend": cloud, "holdout": holdout, "hardware": hardware}
    finally:
        conn.close()


def _cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}


def _one(conn: sqlite3.Connection, sql: str) -> Any:
    rows = _q(conn, sql)
    return rows[0][0] if rows else None


def format_report(rep: dict[str, Any]) -> str:
    """The report as plain text tables."""
    def table(title: str, rows: list[dict[str, Any]]) -> list[str]:
        if not rows:
            return [f"{title}: no data", ""]
        keys = list(rows[0])
        cells = [[("" if r.get(k) is None else str(r.get(k))) for k in keys] for r in rows]
        widths = [max(len(k), *(len(c[i]) for c in cells)) for i, k in enumerate(keys)]
        line = lambda vals: "  ".join(v.ljust(w) for v, w in zip(vals, widths))  # noqa: E731
        return [title, line(keys), line(["-" * w for w in widths]), *(line(c) for c in cells), ""]

    f = rep["fleet"]
    out = [f"Fleet telemetry, {f.get('from') or '?'} to {f.get('to') or '?'}: {f.get('developers') or 0} developers, "
           f"{f.get('machines') or 0} machines, {f.get('teams') or 0} teams, {f.get('sessions') or 0} sessions", ""]
    out += table("Claude Code sessions by subcortex use (used = ask ok; refused = ask refused; "
                 "declined = feedback only; looked_only = other tools; never_called = no subcortex call)",
                 rep.get("sessions_by_use", []))
    out += table(f"Local model usage and checks by {rep['by']}", rep["usage"])
    out += table(f"Cloud spend (Claude Code) by {rep['by']}", rep["cloud_spend"])
    out += table("Holdout comparison (cloud cost per session; holdout = delegation off)", rep["holdout"])
    out += table("ask refusals", rep["ask_refusals"])
    out += table("Feedback on ask results", rep["feedback"])
    out += table("Hardware and models", rep["hardware"])
    return "\n".join(out)
