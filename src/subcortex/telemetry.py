"""SQLite telemetry persistence, rework heuristics, and ROI analytics."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from subcortex.config import DEFAULT_FALLBACK_PRICING, DEFAULT_PRICING_TABLE
from subcortex.models import (
    DelegationRecord,
    DelegationSkipRecord,
    MCPToolEvent,
    ModelPerformance,
    ModelPricing,
    is_inspection_workload,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS delegation_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    created_at REAL NOT NULL,
    backend_type TEXT NOT NULL,
    backend_url TEXT NOT NULL,
    model TEXT NOT NULL,
    task_tag TEXT,
    status TEXT NOT NULL,
    error_type TEXT,
    error_message TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    tokens_estimated INTEGER NOT NULL DEFAULT 0,
    bytes_read_locally INTEGER NOT NULL DEFAULT 0,
    bytes_returned_to_cloud INTEGER NOT NULL DEFAULT 0,
    files_count INTEGER NOT NULL DEFAULT 0,
    files_json TEXT NOT NULL DEFAULT '[]',
    ttft_ms REAL,
    total_latency_ms REAL NOT NULL DEFAULT 0.0,
    load_duration_ms REAL,
    tokens_per_sec REAL,
    cold_start INTEGER NOT NULL DEFAULT 0,
    reference_model TEXT NOT NULL,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    cloud_reingestion_cost_usd REAL NOT NULL DEFAULT 0.0,
    net_cost_avoided_usd REAL,
    context_bloat INTEGER NOT NULL DEFAULT 0,
    cache_ttl_risk INTEGER NOT NULL DEFAULT 0,
    degenerate_output INTEGER NOT NULL DEFAULT 0,
    degenerate_reason TEXT,
    is_rework INTEGER NOT NULL DEFAULT 0,
    rework_reason TEXT,
    instruction_chars INTEGER NOT NULL DEFAULT 0,
    instruction_preview TEXT,
    instruction_hash TEXT,
    output_format TEXT,
    file_specs_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_delegation_created_at ON delegation_calls(created_at);
CREATE INDEX IF NOT EXISTS idx_delegation_session_id ON delegation_calls(session_id);
CREATE INDEX IF NOT EXISTS idx_delegation_model ON delegation_calls(model);
CREATE INDEX IF NOT EXISTS idx_delegation_task_tag ON delegation_calls(task_tag);

CREATE TABLE IF NOT EXISTS mcp_tool_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    created_at REAL NOT NULL,
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    error_type TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_tool_events_created_at ON mcp_tool_events(created_at);
CREATE INDEX IF NOT EXISTS idx_tool_events_tool_name ON mcp_tool_events(tool_name);
CREATE INDEX IF NOT EXISTS idx_tool_events_session_id ON mcp_tool_events(session_id);

CREATE TABLE IF NOT EXISTS delegation_skips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    created_at REAL NOT NULL,
    reason_code TEXT NOT NULL,
    task_tag TEXT,
    candidate_files_json TEXT NOT NULL DEFAULT '[]',
    note TEXT
);

CREATE INDEX IF NOT EXISTS idx_skips_created_at ON delegation_skips(created_at);
CREATE INDEX IF NOT EXISTS idx_skips_session_id ON delegation_skips(session_id);
CREATE INDEX IF NOT EXISTS idx_skips_reason_code ON delegation_skips(reason_code);

-- Phase 0 outcome ledger ------------------------------------------------------------------

-- One row per client lifecycle event delivered by the Claude Code SessionStart hook.
-- client_pid lets a stdio MCP server (a descendant of the same client process) find the
-- client session it is serving; the newest row for that pid wins, so /clear and /resume
-- re-key the server without a restart.
CREATE TABLE IF NOT EXISTS client_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_session_id TEXT NOT NULL,
    client_pid INTEGER,
    source TEXT,
    cwd TEXT,
    transcript_path TEXT,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_client_sessions_pid ON client_sessions(client_pid, created_at);
CREATE INDEX IF NOT EXISTS idx_client_sessions_sid ON client_sessions(client_session_id);

-- Files the cloud agent read natively (PostToolUse hook on Read). A delegated read only
-- earns credit for source the cloud did not also read itself in the same client session.
CREATE TABLE IF NOT EXISTS client_native_reads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_session_id TEXT NOT NULL,
    path TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_native_reads_sid ON client_native_reads(client_session_id);

-- Exact I/O and timing of every MCP tool call, measured at the protocol boundary:
-- args_bytes is what the cloud emitted (S), result_bytes is what it must ingest (L), and
-- blocked_seconds is the synchronous interval the session waited (W_blk).
CREATE TABLE IF NOT EXISTS tool_io (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    server_session_id TEXT NOT NULL,
    client_session_id TEXT,
    client_session_via TEXT,
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    accepted_at REAL NOT NULL,
    returned_at REAL NOT NULL,
    blocked_seconds REAL NOT NULL,
    synchronous INTEGER NOT NULL DEFAULT 1,
    args_bytes INTEGER NOT NULL DEFAULT 0,
    result_bytes INTEGER NOT NULL DEFAULT 0,
    call_id INTEGER,
    skip_id INTEGER
);

CREATE INDEX IF NOT EXISTS idx_tool_io_call_id ON tool_io(call_id);
CREATE INDEX IF NOT EXISTS idx_tool_io_skip_id ON tool_io(skip_id);
CREATE INDEX IF NOT EXISTS idx_tool_io_client_sid ON tool_io(client_session_id);
"""

_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("instruction_chars", "INTEGER NOT NULL DEFAULT 0"),
    ("instruction_preview", "TEXT"),
    ("instruction_hash", "TEXT"),
    ("output_format", "TEXT"),
    ("cloud_reingestion_cost_usd", "REAL NOT NULL DEFAULT 0.0"),
    ("net_cost_avoided_usd", "REAL"),
    ("context_bloat", "INTEGER NOT NULL DEFAULT 0"),
    ("cache_ttl_risk", "INTEGER NOT NULL DEFAULT 0"),
    ("degenerate_output", "INTEGER NOT NULL DEFAULT 0"),
    ("degenerate_reason", "TEXT"),
    ("file_specs_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("finish_reason", "TEXT"),
    ("file_bytes_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("num_ctx", "INTEGER"),
    ("num_ctx_source", "TEXT"),
)

_FILE_SPEC_RANGE_RE = re.compile(r"^(?P<path>.+):(?P<start>\d+)-(?P<end>\d+|EOF)$")

_BUCKET_SECONDS: dict[str, int] = {
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "6h": 21600,
    "1d": 86400,
}


def _percentile(values: list[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0-100) for a list of floats."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _round_opt(value: float | None, digits: int = 1) -> float | None:
    if value is None:
        return None
    return round(value, digits)


def _parse_files_json(raw: str | None) -> list[str]:
    try:
        parsed = json.loads(raw or "[]")
        if isinstance(parsed, list):
            return [str(p) for p in parsed]
    except json.JSONDecodeError:
        pass
    return []


def _lookup_reference_pricing(model_name: str | None) -> ModelPricing:
    ref = (model_name or "claude-sonnet-4-6").strip()
    if ref in DEFAULT_PRICING_TABLE:
        return DEFAULT_PRICING_TABLE[ref]
    lowered = ref.lower()
    matches = [
        (len(key), pricing)
        for key, pricing in DEFAULT_PRICING_TABLE.items()
        if key.lower() == lowered or lowered.startswith(key.lower())
    ]
    if matches:
        return max(matches, key=lambda m: m[0])[1]
    return DEFAULT_FALLBACK_PRICING


def _parse_file_spec(spec: str) -> tuple[str, int | None, int | None]:
    """Parse canonical file spec 'path' or 'path:start-end' into (path, start, end)."""
    m = _FILE_SPEC_RANGE_RE.match(spec)
    if not m:
        return spec, None, None
    start = int(m.group("start"))
    raw_end = m.group("end")
    end = None if raw_end == "EOF" else int(raw_end)
    return m.group("path"), start, end


def _specs_overlap(specs_a: list[str], specs_b: list[str]) -> bool:
    """Return True if any two file specs reference overlapping lines in the same file."""
    if not specs_a or not specs_b:
        return False
    parsed_b = [_parse_file_spec(s) for s in specs_b]
    for raw_a in specs_a:
        path_a, start_a, end_a = _parse_file_spec(raw_a)
        for path_b, start_b, end_b in parsed_b:
            if path_a != path_b:
                continue
            if (start_a is None and end_a is None) or (start_b is None and end_b is None):
                return True
            lo_a = start_a if start_a is not None else 1
            lo_b = start_b if start_b is not None else 1
            hi_a = end_a if end_a is not None else 10**12
            hi_b = end_b if end_b is not None else 10**12
            if max(lo_a, lo_b) <= min(hi_a, hi_b):
                return True
    return False


def _resolve_row_roi_and_flags(
    row: sqlite3.Row,
    *,
    cache_ttl_risk_seconds: float = 180.0,
) -> tuple[float, float, bool, bool, bool, str | None]:
    """Resolve (cloud_reingestion_cost_usd, net_cost_avoided_usd, context_bloat, cache_ttl_risk,
    degenerate_output, degenerate_reason).

    Always applies honest net ROI (zeroing avoided cloud credit on rework, context_bloat, or
    degenerate_output) so both newly persisted and historical SQLite rows score consistently.
    """
    keys = row.keys()
    status = str(row["status"])
    is_rework = bool(row["is_rework"])
    gross_cost = float(row["estimated_cost_usd"] or 0.0)
    bytes_local = int(row["bytes_read_locally"] or 0)
    bytes_ret = int(row["bytes_returned_to_cloud"] or 0)
    comp_tok = int(row["completion_tokens"] or 0)
    latency_ms = float(row["total_latency_ms"] or 0.0)
    task_tag = row["task_tag"]
    output_format = row["output_format"] if "output_format" in keys else None

    persisted_reing = (
        float(row["cloud_reingestion_cost_usd"] or 0.0)
        if "cloud_reingestion_cost_usd" in keys
        else 0.0
    )
    if persisted_reing > 0.0:
        reingestion = persisted_reing
    elif status == "ok" and bytes_ret > 0:
        returned_tokens = comp_tok if comp_tok > 0 else math.ceil(bytes_ret / 4.0)
        pricing = _lookup_reference_pricing(row["reference_model"])
        reingestion = pricing.estimate_input_cost(returned_tokens)
    else:
        reingestion = 0.0

    persisted_bloat = bool(row["context_bloat"]) if "context_bloat" in keys else False
    context_bloat = persisted_bloat or (
        status == "ok"
        and is_inspection_workload(task_tag, bytes_local)
        and bytes_ret > bytes_local
    )

    persisted_deg = bool(row["degenerate_output"]) if "degenerate_output" in keys else False
    persisted_deg_reason = row["degenerate_reason"] if "degenerate_reason" in keys else None
    is_structured = (str(output_format or "").strip().lower() in {"json", "json_schema"})
    if persisted_deg:
        degenerate_output = True
        degenerate_reason = persisted_deg_reason or "degenerate"
    elif (
        status == "ok"
        and not is_structured
        and 0 < comp_tok < 15
        and 0 < bytes_ret < 40
    ):
        degenerate_output = True
        degenerate_reason = "tiny_completion"
    else:
        degenerate_output = False
        degenerate_reason = None

    persisted_ttl = bool(row["cache_ttl_risk"]) if "cache_ttl_risk" in keys else False
    cache_ttl_risk = persisted_ttl or (latency_ms > (cache_ttl_risk_seconds * 1000.0))

    if status != "ok":
        net_cost = 0.0
    elif is_rework or context_bloat or degenerate_output:
        net_cost = -reingestion
    else:
        net_cost = gross_cost - reingestion

    return reingestion, net_cost, context_bloat, cache_ttl_risk, degenerate_output, degenerate_reason


def _classify_tag_verdict(
    calls: int,
    success_rate: float | None,
    rework_rate: float | None,
    net_cost_usd: float,
    compression: float | None,
    *,
    task_tag: str | None = None,
    bytes_read_locally: int = 0,
    bloat_calls: int = 0,
    degenerate_calls: int = 0,
) -> str:
    """Heuristic verdict indicating how well a workload tag benefits from local delegation."""
    if calls == 0:
        return "insufficient_data"
    if success_rate is not None and success_rate < 0.7:
        return "unreliable"
    if degenerate_calls > 0 and (degenerate_calls / calls) >= 0.35:
        return "low_quality"
    if rework_rate is not None and rework_rate >= 0.35:
        return "high_rework"
    is_inspection = is_inspection_workload(task_tag, bytes_read_locally)
    if is_inspection and compression is not None and compression < 1.0:
        return "context_bloat"
    if bloat_calls > 0 and (bloat_calls / calls) >= 0.5:
        return "context_bloat"
    if net_cost_usd <= 0.0:
        return "low_roi"
    if (
        (success_rate is None or success_rate >= 0.85)
        and (rework_rate is None or rework_rate <= 0.15)
        and net_cost_usd > 0.0
        and (not is_inspection or compression is None or compression >= 1.5)
    ):
        return "high_roi"
    return "moderate"


def _row_to_call_dict(row: sqlite3.Row) -> dict[str, Any]:
    files = _parse_files_json(row["files_json"])
    bytes_local = int(row["bytes_read_locally"] or 0)
    bytes_ret = int(row["bytes_returned_to_cloud"] or 0)
    compression = round(bytes_local / bytes_ret, 2) if (bytes_local > 0 and bytes_ret > 0) else None
    is_rework = bool(row["is_rework"])
    status = str(row["status"])
    gross_cost = float(row["estimated_cost_usd"] or 0.0)
    (
        reingestion_cost,
        net_cost,
        context_bloat,
        cache_ttl_risk,
        degenerate_output,
        degenerate_reason,
    ) = _resolve_row_roi_and_flags(row)

    keys = row.keys()
    instruction_chars = int(row["instruction_chars"] or 0) if "instruction_chars" in keys else 0
    instruction_preview = row["instruction_preview"] if "instruction_preview" in keys else None
    output_format = row["output_format"] if "output_format" in keys else None

    return {
        "id": int(row["id"]),
        "session_id": str(row["session_id"]),
        "timestamp": str(row["timestamp"]),
        "created_at": float(row["created_at"]),
        "backend_type": str(row["backend_type"]),
        "backend_url": str(row["backend_url"]),
        "model": str(row["model"]),
        "task_tag": row["task_tag"] or "(untagged)",
        "raw_task_tag": row["task_tag"],
        "status": status,
        "error_type": row["error_type"],
        "error_message": row["error_message"],
        "prompt_tokens": int(row["prompt_tokens"] or 0),
        "completion_tokens": int(row["completion_tokens"] or 0),
        "total_tokens": int(row["prompt_tokens"] or 0) + int(row["completion_tokens"] or 0),
        "tokens_estimated": bool(row["tokens_estimated"]),
        "bytes_read_locally": bytes_local,
        "bytes_returned_to_cloud": bytes_ret,
        "bytes_saved_from_cloud": max(0, bytes_local - bytes_ret),
        "net_bytes_saved_from_cloud": bytes_local - bytes_ret,
        "context_compression_ratio": compression,
        "context_bloat": context_bloat,
        "cache_ttl_risk": cache_ttl_risk,
        "degenerate_output": degenerate_output,
        "degenerate_reason": degenerate_reason,
        "files_count": int(row["files_count"] or 0),
        "files": files,
        "ttft_ms": _round_opt(row["ttft_ms"], 1),
        "total_latency_ms": round(float(row["total_latency_ms"] or 0.0), 1),
        "load_duration_ms": _round_opt(row["load_duration_ms"], 1),
        "tokens_per_sec": _round_opt(row["tokens_per_sec"], 2),
        "cold_start": bool(row["cold_start"]),
        "reference_model": str(row["reference_model"]),
        "estimated_cost_usd": round(gross_cost, 6),
        "cloud_reingestion_cost_usd": round(reingestion_cost, 6),
        "net_cost_avoided_usd": round(net_cost, 6),
        "is_rework": is_rework,
        "rework_reason": row["rework_reason"],
        "instruction_chars": instruction_chars,
        "instruction_preview": instruction_preview,
        "output_format": output_format,
    }


class TelemetryStore:
    """Thread-safe SQLite store for local LLM delegation telemetry and ROI reporting."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_schema()
            self._conn.commit()

    def _migrate_schema(self) -> None:
        """Apply additive migrations to older SQLite telemetry databases."""
        existing = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(delegation_calls)").fetchall()
        }
        for col_name, col_def in _MIGRATION_COLUMNS:
            if col_name not in existing:
                self._conn.execute(f"ALTER TABLE delegation_calls ADD COLUMN {col_name} {col_def}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> TelemetryStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def detect_rework(
        self,
        *,
        session_id: str,
        task_tag: str | None,
        files: list[str],
        file_specs: list[str] | None = None,
        instruction_hash: str | None = None,
        window_seconds: int = 300,
        now: float | None = None,
    ) -> tuple[bool, str | None]:
        """Evaluate lightweight rework heuristics against recent calls in the lookback window.

        Line-range & instruction-hash aware:
        - Non-overlapping slices or distinct files sharing a task_tag do not count as rework.
        - Prompt-only calls (no files) match by instruction_hash when available to detect repeated prompts.
        - Retries following a pre-flight `context_overflow` fail-fast are not penalized.
        """
        if window_seconds <= 0:
            return False, None

        now_ts = now if now is not None else time.time()
        cutoff = now_ts - window_seconds
        current_specs = list(file_specs) if file_specs else list(files)
        current_files = set(files)
        clean_tag = task_tag.strip() if task_tag else None
        clean_hash = instruction_hash.strip() if isinstance(instruction_hash, str) and instruction_hash.strip() else None

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT task_tag, files_json, file_specs_json, status, error_type, instruction_hash
                FROM delegation_calls
                WHERE created_at >= ? AND session_id = ?
                ORDER BY created_at DESC
                LIMIT 50
                """,
                (cutoff, session_id),
            ).fetchall()

        if not rows:
            return False, None

        same_tag_prompt_only_count = 0
        same_tag_recent_error = False
        has_current_specs = bool(current_specs)

        for row in rows:
            if row["error_type"] == "context_overflow":
                # Pre-flight fail-fast spent zero inference tokens; slicing & retrying is expected.
                continue
            prev_tag = row["task_tag"]
            prev_status = row["status"]
            prev_files = _parse_files_json(row["files_json"])
            prev_specs = _parse_files_json(row["file_specs_json"]) or prev_files
            prev_hash = row["instruction_hash"]

            overlap = _specs_overlap(current_specs, prev_specs)

            if overlap:
                if clean_tag and prev_tag == clean_tag:
                    return True, "same_task_tag_and_overlapping_files"
                if prev_status != "ok":
                    return True, "retry_after_error_overlapping_files"
                if set(current_specs) == set(prev_specs) or (
                    not file_specs and current_files == set(prev_files)
                ):
                    return True, "repeated_same_files"
                return True, "overlapping_files"

            # Prompt-only calls (no files): match near-identical instruction_hash, or retry after error.
            if not has_current_specs and not prev_specs:
                if clean_hash and prev_hash and clean_hash == prev_hash:
                    if prev_status != "ok":
                        return True, "retry_after_error_same_task_tag"
                    return True, "repeated_prompt"
                if clean_tag and prev_tag == clean_tag:
                    same_tag_prompt_only_count += 1
                    if prev_status != "ok" and same_tag_prompt_only_count == 1:
                        same_tag_recent_error = True

        if same_tag_recent_error:
            return True, "retry_after_error_same_task_tag"
        # Only fall back to repeated_task_tag when caller did not provide an instruction_hash.
        if not clean_hash and same_tag_prompt_only_count >= 2:
            return True, "repeated_task_tag"
        return False, None

    def record_call(self, record: DelegationRecord) -> int:
        """Persist a delegation call record and return its row ID."""
        file_specs = record.file_specs if record.file_specs else record.files
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO delegation_calls (
                    session_id, timestamp, created_at, backend_type, backend_url, model,
                    task_tag, status, error_type, error_message,
                    prompt_tokens, completion_tokens, tokens_estimated,
                    bytes_read_locally, bytes_returned_to_cloud, files_count, files_json,
                    ttft_ms, total_latency_ms, load_duration_ms, tokens_per_sec, cold_start,
                    reference_model, estimated_cost_usd, cloud_reingestion_cost_usd,
                    net_cost_avoided_usd, context_bloat, cache_ttl_risk,
                    degenerate_output, degenerate_reason,
                    is_rework, rework_reason,
                    instruction_chars, instruction_preview, instruction_hash,
                    output_format, file_specs_json, finish_reason, file_bytes_json,
                    num_ctx, num_ctx_source
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?
                )
                """,
                (
                    record.session_id,
                    record.timestamp,
                    record.created_at,
                    record.backend_type,
                    record.backend_url,
                    record.model,
                    record.task_tag,
                    record.status,
                    record.error_type,
                    record.error_message,
                    record.prompt_tokens,
                    record.completion_tokens,
                    1 if record.tokens_estimated else 0,
                    record.bytes_read_locally,
                    record.bytes_returned_to_cloud,
                    record.files_count,
                    json.dumps(record.files),
                    record.ttft_ms,
                    record.total_latency_ms,
                    record.load_duration_ms,
                    record.tokens_per_sec,
                    1 if record.cold_start else 0,
                    record.reference_model,
                    record.estimated_cost_usd,
                    record.cloud_reingestion_cost_usd,
                    record.net_cost_avoided_usd,
                    1 if record.context_bloat else 0,
                    1 if record.cache_ttl_risk else 0,
                    1 if record.degenerate_output else 0,
                    record.degenerate_reason,
                    1 if record.is_rework else 0,
                    record.rework_reason,
                    record.instruction_chars,
                    record.instruction_preview,
                    record.instruction_hash,
                    record.output_format,
                    json.dumps(file_specs),
                    record.finish_reason,
                    json.dumps(record.file_bytes or {}),
                    record.num_ctx,
                    record.num_ctx_source,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def record_skip(self, record: DelegationSkipRecord) -> int:
        """Persist a delegation-skip diagnostic record and return its row ID."""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO delegation_skips (
                    session_id, timestamp, created_at, reason_code, task_tag,
                    candidate_files_json, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.session_id,
                    record.timestamp,
                    record.created_at,
                    record.reason_code,
                    record.task_tag,
                    json.dumps(record.candidate_files),
                    record.note,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    # -- Phase 0 ledger capture ------------------------------------------------------------

    def record_client_session(
        self,
        *,
        client_session_id: str,
        client_pid: int | None,
        source: str | None,
        cwd: str | None,
        transcript_path: str | None,
        created_at: float | None = None,
    ) -> int:
        """Persist one SessionStart hook event."""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO client_sessions (
                    client_session_id, client_pid, source, cwd, transcript_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    client_session_id,
                    client_pid,
                    source,
                    cwd,
                    transcript_path,
                    created_at if created_at is not None else time.time(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def latest_client_session_for_pid(
        self, client_pid: int, *, not_before: float | None = None
    ) -> str | None:
        """Newest client session id registered by the hook for a client process."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT client_session_id FROM client_sessions
                WHERE client_pid = ? AND created_at >= ?
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (client_pid, not_before if not_before is not None else 0.0),
            ).fetchone()
        return str(row["client_session_id"]) if row else None

    def record_native_read(
        self,
        *,
        client_session_id: str,
        path: str,
        tool_name: str,
        created_at: float | None = None,
    ) -> int:
        """Persist one native file read by the cloud agent (PostToolUse hook)."""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO client_native_reads (client_session_id, path, tool_name, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    client_session_id,
                    path,
                    tool_name,
                    created_at if created_at is not None else time.time(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def record_tool_io(
        self,
        *,
        server_session_id: str,
        client_session_id: str | None,
        client_session_via: str | None,
        tool_name: str,
        status: str,
        accepted_at: float,
        returned_at: float,
        blocked_seconds: float,
        args_bytes: int,
        result_bytes: int,
        synchronous: bool = True,
        call_id: int | None = None,
        skip_id: int | None = None,
    ) -> int:
        """Persist exact protocol-boundary I/O and timing for one MCP tool call."""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO tool_io (
                    server_session_id, client_session_id, client_session_via, tool_name, status,
                    accepted_at, returned_at, blocked_seconds, synchronous,
                    args_bytes, result_bytes, call_id, skip_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    server_session_id,
                    client_session_id,
                    client_session_via,
                    tool_name,
                    status,
                    accepted_at,
                    returned_at,
                    max(0.0, blocked_seconds),
                    1 if synchronous else 0,
                    max(0, int(args_bytes)),
                    max(0, int(result_bytes)),
                    call_id,
                    skip_id,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def fetch_ledger_rows(self, *, since: float | None = None) -> dict[str, list[sqlite3.Row]]:
        """Raw rows the outcome ledger resolves from. Terms are derived at read time, because
        some (retries, escalations, native reads) are only known after the call."""
        cutoff = since if since is not None else 0.0
        with self._lock:
            calls = self._conn.execute(
                """
                SELECT c.*, io.client_session_id AS io_client_session_id,
                       io.blocked_seconds AS io_blocked_seconds,
                       io.args_bytes AS io_args_bytes, io.result_bytes AS io_result_bytes,
                       io.synchronous AS io_synchronous
                FROM delegation_calls c
                LEFT JOIN tool_io io ON io.call_id = c.id
                WHERE c.created_at >= ?
                ORDER BY c.created_at ASC, c.id ASC
                """,
                (cutoff,),
            ).fetchall()
            skips = self._conn.execute(
                """
                SELECT s.*, io.client_session_id AS io_client_session_id,
                       io.args_bytes AS io_args_bytes
                FROM delegation_skips s
                LEFT JOIN tool_io io ON io.skip_id = s.id
                WHERE s.created_at >= ?
                ORDER BY s.created_at ASC, s.id ASC
                """,
                (cutoff,),
            ).fetchall()
            # Not windowed: a call inside the window is displaced by a native read of the same
            # file anywhere in its client session, including before the window starts.
            native_reads = self._conn.execute(
                "SELECT client_session_id, path, created_at FROM client_native_reads"
            ).fetchall()
            client_sessions = self._conn.execute(
                "SELECT * FROM client_sessions ORDER BY created_at ASC"
            ).fetchall()
            tool_io = self._conn.execute(
                "SELECT * FROM tool_io WHERE accepted_at >= ? ORDER BY accepted_at ASC",
                (cutoff,),
            ).fetchall()
        return {
            "calls": calls,
            "skips": skips,
            "native_reads": native_reads,
            "client_sessions": client_sessions,
            "tool_io": tool_io,
        }

    def gpu_busy_seconds_between(self, start: float, end: float) -> float:
        """Sum of local inference seconds in [start, end), for amortized hardware allocation."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(total_latency_ms), 0.0) AS ms FROM delegation_calls
                WHERE created_at >= ? AND created_at < ? AND status = 'ok'
                """,
                (start, end),
            ).fetchone()
        return float(row["ms"] or 0.0) / 1000.0

    def get_skips_summary(
        self,
        *,
        period: str = "daily",
        session_id: str | None = None,
        task_tag: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Return skip counts grouped by reason_code plus recent skip entries."""
        p_clause, p_params = self._period_clause(period, session_id, now=now)
        clauses = [p_clause]
        params = list(p_params)
        if session_id and (period or "").strip().lower() != "session":
            clauses.append("session_id = ?")
            params.append(session_id)
        if task_tag:
            if task_tag == "(untagged)":
                clauses.append("(task_tag IS NULL OR TRIM(task_tag) = '')")
            else:
                clauses.append("task_tag = ?")
                params.append(task_tag)
        where_sql = " AND ".join(clauses)

        with self._lock:
            by_reason_rows = self._conn.execute(
                f"""
                SELECT reason_code, COUNT(*) AS count, MAX(created_at) AS last_at
                FROM delegation_skips
                WHERE {where_sql}
                GROUP BY reason_code
                ORDER BY count DESC, reason_code ASC
                """,
                params,
            ).fetchall()
            recent_rows = self._conn.execute(
                f"""
                SELECT id, session_id, timestamp, created_at, reason_code, task_tag,
                       candidate_files_json, note
                FROM delegation_skips
                WHERE {where_sql}
                ORDER BY created_at DESC, id DESC
                LIMIT 50
                """,
                params,
            ).fetchall()
            all_skip_rows = self._conn.execute(
                f"""
                SELECT session_id, created_at, reason_code, task_tag, candidate_files_json
                FROM delegation_skips
                WHERE {where_sql}
                """,
                params,
            ).fetchall()

        by_session: dict[str, dict[str, Any]] = {}
        prior_low_quality_skips = 0
        total_escalated_files = 0
        for sr in all_skip_rows:
            sid = str(sr["session_id"])
            created = float(sr["created_at"])
            rc = str(sr["reason_code"])
            tag = (sr["task_tag"] or "").strip() or "(untagged)"
            cfiles = _parse_files_json(sr["candidate_files_json"])
            s_entry = by_session.setdefault(
                sid,
                {
                    "started_at": created,
                    "last_at": created,
                    "skip_count": 0,
                    "prior_low_quality_skips": 0,
                    "escalated_files_count": 0,
                    "reasons": set(),
                    "tags": set(),
                },
            )
            s_entry["started_at"] = min(s_entry["started_at"], created)
            s_entry["last_at"] = max(s_entry["last_at"], created)
            s_entry["skip_count"] += 1
            s_entry["reasons"].add(rc)
            s_entry["tags"].add(tag)
            if rc == "prior_low_quality":
                prior_low_quality_skips += 1
                s_entry["prior_low_quality_skips"] += 1
                esc_n = len(cfiles) if cfiles else 1
                s_entry["escalated_files_count"] += esc_n
                total_escalated_files += esc_n

        by_session_clean = {
            sid: {
                "started_at": v["started_at"],
                "last_at": v["last_at"],
                "skip_count": v["skip_count"],
                "prior_low_quality_skips": v["prior_low_quality_skips"],
                "escalated_files_count": v["escalated_files_count"],
                "reasons": sorted(v["reasons"]),
                "tags": sorted(v["tags"]),
            }
            for sid, v in by_session.items()
        }

        total_skips = sum(int(r["count"]) for r in by_reason_rows)
        return {
            "total_skips": total_skips,
            "prior_low_quality_skips": prior_low_quality_skips,
            "escalated_files_count": total_escalated_files,
            "escalated_sessions": sum(
                1 for v in by_session.values() if v["prior_low_quality_skips"] > 0
            ),
            "by_reason": [
                {
                    "reason_code": str(r["reason_code"]),
                    "count": int(r["count"]),
                    "last_at": datetime.fromtimestamp(float(r["last_at"]), tz=timezone.utc).isoformat()
                    if r["last_at"] is not None
                    else None,
                }
                for r in by_reason_rows
            ],
            "by_session": by_session_clean,
            "recent": [
                {
                    "id": int(r["id"]),
                    "session_id": str(r["session_id"]),
                    "timestamp": str(r["timestamp"]),
                    "reason_code": str(r["reason_code"]),
                    "task_tag": r["task_tag"] or "(untagged)",
                    "candidate_files": _parse_files_json(r["candidate_files_json"]),
                    "note": r["note"],
                }
                for r in recent_rows
            ],
        }

    def record_tool_event(self, event: MCPToolEvent) -> int:
        """Persist an MCP tool invocation event across all exposed MCP tools."""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO mcp_tool_events (
                    session_id, timestamp, created_at, tool_name, status,
                    latency_ms, error_type, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.session_id,
                    event.timestamp,
                    event.created_at,
                    event.tool_name,
                    event.status,
                    event.latency_ms,
                    event.error_type,
                    json.dumps(event.metadata or {}),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def get_rolling_model_performance(self, window: int = 20) -> dict[str, ModelPerformance]:
        """Compute rolling average tokens/sec, TTFT, and success rate per model."""
        with self._lock:
            models = [
                row["model"]
                for row in self._conn.execute(
                    "SELECT DISTINCT model FROM delegation_calls WHERE model != ''"
                ).fetchall()
            ]
            perf_map: dict[str, ModelPerformance] = {}
            for model in models:
                recent = self._conn.execute(
                    """
                    SELECT status, tokens_per_sec, ttft_ms, total_latency_ms, cold_start
                    FROM delegation_calls
                    WHERE model = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (model, window),
                ).fetchall()
                if not recent:
                    continue
                total = len(recent)
                ok_rows = [r for r in recent if r["status"] == "ok"]
                tps_vals = [r["tokens_per_sec"] for r in ok_rows if r["tokens_per_sec"] is not None]
                ttft_vals = [r["ttft_ms"] for r in ok_rows if r["ttft_ms"] is not None]
                warm_ttft = [
                    r["ttft_ms"]
                    for r in ok_rows
                    if r["ttft_ms"] is not None and not r["cold_start"]
                ]
                cold_ttft = [
                    r["ttft_ms"] for r in ok_rows if r["ttft_ms"] is not None and r["cold_start"]
                ]
                lat_vals = [r["total_latency_ms"] for r in ok_rows if r["total_latency_ms"] is not None]

                perf_map[model] = ModelPerformance(
                    model=model,
                    sample_count=total,
                    avg_tokens_per_sec=(sum(tps_vals) / len(tps_vals)) if tps_vals else None,
                    avg_ttft_ms=(sum(ttft_vals) / len(ttft_vals)) if ttft_vals else None,
                    avg_warm_ttft_ms=(sum(warm_ttft) / len(warm_ttft)) if warm_ttft else None,
                    avg_cold_ttft_ms=(sum(cold_ttft) / len(cold_ttft)) if cold_ttft else None,
                    avg_latency_ms=(sum(lat_vals) / len(lat_vals)) if lat_vals else None,
                    success_rate=(len(ok_rows) / total) if total > 0 else None,
                )
        return perf_map

    def _period_clause(
        self,
        period: str,
        session_id: str | None,
        now: float | None = None,
    ) -> tuple[str, list[Any]]:
        now_ts = now if now is not None else time.time()
        norm = (period or "daily").strip().lower()
        if norm == "session":
            if session_id:
                return "session_id = ?", [session_id]
            # Fallback for CLI / dashboard `session`: use most recent session_id across calls & skips
            with self._lock:
                row = self._conn.execute(
                    """
                    SELECT session_id FROM (
                        SELECT session_id, created_at FROM delegation_calls
                        UNION ALL
                        SELECT session_id, created_at FROM delegation_skips
                    )
                    ORDER BY created_at DESC
                    LIMIT 1
                    """
                ).fetchone()
            if row:
                return "session_id = ?", [row["session_id"]]
            return "1 = 0", []
        if norm == "1h":
            return "created_at >= ?", [now_ts - 3600.0]
        if norm in {"daily", "24h"}:
            return "created_at >= ?", [now_ts - 86400.0]
        if norm in {"weekly", "7d"}:
            return "created_at >= ?", [now_ts - 7 * 86400.0]
        if norm == "30d":
            return "created_at >= ?", [now_ts - 30 * 86400.0]
        if norm == "all":
            return "1 = 1", []
        raise ValueError(
            f"Unsupported period '{period}'. Expected: session, 1h, daily/24h, weekly/7d, 30d, or all."
        )

    def _build_filters(
        self,
        *,
        period: str,
        session_id: str | None = None,
        model: str | None = None,
        task_tag: str | None = None,
        status: str | None = None,
        rework_only: bool = False,
        search: str | None = None,
        now: float | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        p_clause, p_params = self._period_clause(period, session_id, now=now)
        clauses.append(p_clause)
        params.extend(p_params)

        if session_id and (period or "").strip().lower() != "session":
            clauses.append("session_id = ?")
            params.append(session_id)
        if model:
            clauses.append("model = ?")
            params.append(model)
        if task_tag:
            if task_tag == "(untagged)":
                clauses.append("(task_tag IS NULL OR TRIM(task_tag) = '')")
            else:
                clauses.append("task_tag = ?")
                params.append(task_tag)
        if status and status.lower() in {"ok", "error", "timeout"}:
            clauses.append("status = ?")
            params.append(status.lower())
        if rework_only:
            clauses.append("is_rework = 1")
        if search and search.strip():
            like = f"%{search.strip()}%"
            clauses.append(
                "(model LIKE ? OR COALESCE(task_tag, '') LIKE ? OR files_json LIKE ? "
                "OR COALESCE(instruction_preview, '') LIKE ? OR COALESCE(error_message, '') LIKE ? "
                "OR session_id LIKE ?)"
            )
            params.extend([like, like, like, like, like, like])

        return " AND ".join(clauses), params

    def get_stats(
        self,
        *,
        period: str = "daily",
        session_id: str | None = None,
        model: str | None = None,
        task_tag: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Return aggregated telemetry and ROI summary broken down by model and task_tag."""
        where_sql, params = self._build_filters(
            period=period,
            session_id=session_id,
            model=model,
            task_tag=task_tag,
            now=now,
        )

        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM delegation_calls WHERE {where_sql}",
                params,
            ).fetchall()

        total_calls = len(rows)
        ok_calls = 0
        err_calls = 0
        to_calls = 0
        rework_calls = 0
        first_pass_ok = 0
        cold_calls = 0
        bloat_calls = 0
        degenerate_calls = 0
        ttl_risk_calls = 0
        prompt_toks = 0
        comp_toks = 0
        bytes_local = 0
        bytes_ret = 0
        files_read_count = 0
        cost_usd = 0.0
        reingestion_usd = 0.0
        bloat_cost_usd = 0.0
        degenerate_cost_usd = 0.0
        net_cost_usd = 0.0
        ok_latencies: list[float] = []
        ok_ttfts: list[float] = []
        ok_tps: list[float] = []

        by_model_acc: dict[str, dict[str, Any]] = {}
        by_tag_acc: dict[str, dict[str, Any]] = {}

        for r in rows:
            st = str(r["status"])
            mdl = str(r["model"])
            tag = (r["task_tag"] or "").strip() or "(untagged)"
            is_rw = bool(r["is_rework"])
            is_cold = bool(r["cold_start"])
            p_tok = int(r["prompt_tokens"] or 0)
            c_tok = int(r["completion_tokens"] or 0)
            b_loc = int(r["bytes_read_locally"] or 0)
            b_ret = int(r["bytes_returned_to_cloud"] or 0)
            f_cnt = int(r["files_count"] or 0)
            lat = float(r["total_latency_ms"] or 0.0)
            ttft = float(r["ttft_ms"]) if r["ttft_ms"] is not None else None
            tps = float(r["tokens_per_sec"]) if r["tokens_per_sec"] is not None else None
            gross_c = float(r["estimated_cost_usd"] or 0.0)
            reing_c, net_c, is_bloat, is_ttl, is_deg, _ = _resolve_row_roi_and_flags(r)

            if st == "ok":
                ok_calls += 1
                ok_latencies.append(lat)
                if ttft is not None:
                    ok_ttfts.append(ttft)
                if tps is not None:
                    ok_tps.append(tps)
            elif st == "timeout":
                to_calls += 1
            else:
                err_calls += 1

            if is_rw:
                rework_calls += 1
            if st == "ok" and not is_rw and not is_bloat and not is_deg:
                first_pass_ok += 1
            if is_cold:
                cold_calls += 1
            if is_bloat:
                bloat_calls += 1
                bloat_cost_usd += gross_c
            if is_deg:
                degenerate_calls += 1
                degenerate_cost_usd += gross_c
            if is_ttl:
                ttl_risk_calls += 1

            prompt_toks += p_tok
            comp_toks += c_tok
            bytes_local += b_loc
            bytes_ret += b_ret
            files_read_count += f_cnt
            cost_usd += gross_c
            reingestion_usd += reing_c
            net_cost_usd += net_c

            m_acc = by_model_acc.setdefault(
                mdl,
                {
                    "model": mdl,
                    "calls": 0,
                    "successful_calls": 0,
                    "failed_calls": 0,
                    "rework_calls": 0,
                    "cold_starts": 0,
                    "bloat_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "bytes_read_locally": 0,
                    "bytes_returned_to_cloud": 0,
                    "estimated_cost_usd": 0.0,
                    "cloud_reingestion_cost_usd": 0.0,
                    "net_cost_usd": 0.0,
                    "_ttfts": [],
                    "_tps": [],
                    "_lats": [],
                },
            )
            m_acc["calls"] += 1
            if st == "ok":
                m_acc["successful_calls"] += 1
                m_acc["_lats"].append(lat)
                if ttft is not None:
                    m_acc["_ttfts"].append(ttft)
                if tps is not None:
                    m_acc["_tps"].append(tps)
            else:
                m_acc["failed_calls"] += 1
            if is_rw:
                m_acc["rework_calls"] += 1
            if is_cold:
                m_acc["cold_starts"] += 1
            if is_bloat:
                m_acc["bloat_calls"] += 1
            m_acc["prompt_tokens"] += p_tok
            m_acc["completion_tokens"] += c_tok
            m_acc["bytes_read_locally"] += b_loc
            m_acc["bytes_returned_to_cloud"] += b_ret
            m_acc["estimated_cost_usd"] += gross_c
            m_acc["cloud_reingestion_cost_usd"] += reing_c
            m_acc["net_cost_usd"] += net_c

            t_acc = by_tag_acc.setdefault(
                tag,
                {
                    "tag": tag,
                    "calls": 0,
                    "successful_calls": 0,
                    "failed_calls": 0,
                    "rework_calls": 0,
                    "bloat_calls": 0,
                    "degenerate_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "bytes_read_locally": 0,
                    "bytes_returned_to_cloud": 0,
                    "estimated_cost_usd": 0.0,
                    "cloud_reingestion_cost_usd": 0.0,
                    "net_cost_usd": 0.0,
                    "_lats": [],
                },
            )
            t_acc["calls"] += 1
            if st == "ok":
                t_acc["successful_calls"] += 1
                t_acc["_lats"].append(lat)
            else:
                t_acc["failed_calls"] += 1
            if is_rw:
                t_acc["rework_calls"] += 1
            if is_bloat:
                t_acc["bloat_calls"] += 1
            if is_deg:
                t_acc["degenerate_calls"] += 1
            t_acc["prompt_tokens"] += p_tok
            t_acc["completion_tokens"] += c_tok
            t_acc["bytes_read_locally"] += b_loc
            t_acc["bytes_returned_to_cloud"] += b_ret
            t_acc["estimated_cost_usd"] += gross_c
            t_acc["cloud_reingestion_cost_usd"] += reing_c
            t_acc["net_cost_usd"] += net_c

        compression = round(bytes_local / bytes_ret, 2) if (bytes_local > 0 and bytes_ret > 0) else None
        skips = self.get_skips_summary(
            period=period,
            session_id=session_id,
            task_tag=task_tag,
            now=now,
        )

        by_model_list = [
            {
                "model": m["model"],
                "calls": m["calls"],
                "successful_calls": m["successful_calls"],
                "failed_calls": m["failed_calls"],
                "rework_calls": m["rework_calls"],
                "cold_starts": m["cold_starts"],
                "bloat_calls": m["bloat_calls"],
                "prompt_tokens": m["prompt_tokens"],
                "completion_tokens": m["completion_tokens"],
                "bytes_read_locally": m["bytes_read_locally"],
                "bytes_returned_to_cloud": m["bytes_returned_to_cloud"],
                "estimated_cloud_cost_avoided_usd": round(m["estimated_cost_usd"], 6),
                "cloud_reingestion_cost_usd": round(m["cloud_reingestion_cost_usd"], 6),
                "net_cloud_cost_avoided_usd": round(m["net_cost_usd"], 6),
                "avg_ttft_ms": _round_opt(_safe_mean(m["_ttfts"]), 1),
                "avg_tokens_per_sec": _round_opt(_safe_mean(m["_tps"]), 2),
                "avg_latency_ms": _round_opt(_safe_mean(m["_lats"]), 1),
            }
            for m in sorted(
                by_model_acc.values(),
                key=lambda x: (x["calls"], x["estimated_cost_usd"]),
                reverse=True,
            )
        ]

        by_tag_list = []
        for t in sorted(
            by_tag_acc.values(),
            key=lambda x: (x["calls"], x["estimated_cost_usd"]),
            reverse=True,
        ):
            c = t["calls"]
            sr = round(t["successful_calls"] / c, 4) if c else None
            rw = round(t["rework_calls"] / c, 4) if c else None
            comp = (
                round(t["bytes_read_locally"] / t["bytes_returned_to_cloud"], 2)
                if (t["bytes_read_locally"] > 0 and t["bytes_returned_to_cloud"] > 0)
                else None
            )
            by_tag_list.append(
                {
                    "task_tag": t["tag"],
                    "calls": c,
                    "successful_calls": t["successful_calls"],
                    "failed_calls": t["failed_calls"],
                    "rework_calls": t["rework_calls"],
                    "bloat_calls": t["bloat_calls"],
                    "degenerate_calls": t["degenerate_calls"],
                    "prompt_tokens": t["prompt_tokens"],
                    "completion_tokens": t["completion_tokens"],
                    "bytes_read_locally": t["bytes_read_locally"],
                    "bytes_returned_to_cloud": t["bytes_returned_to_cloud"],
                    "context_compression_ratio": comp,
                    "estimated_cloud_cost_avoided_usd": round(t["estimated_cost_usd"], 6),
                    "cloud_reingestion_cost_usd": round(t["cloud_reingestion_cost_usd"], 6),
                    "net_cloud_cost_avoided_usd": round(t["net_cost_usd"], 6),
                    "avg_latency_ms": _round_opt(_safe_mean(t["_lats"]), 1),
                    "verdict": _classify_tag_verdict(
                        c,
                        sr,
                        rw,
                        t["net_cost_usd"],
                        comp,
                        task_tag=t["tag"],
                        bytes_read_locally=t["bytes_read_locally"],
                        bloat_calls=t["bloat_calls"],
                        degenerate_calls=t["degenerate_calls"],
                    ),
                }
            )

        esc_files_total = skips.get("escalated_files_count", 0)
        q_denom = total_calls + esc_files_total
        quality_adjusted_yield = round(first_pass_ok / q_denom, 4) if q_denom > 0 else None

        return {
            "period": (period or "daily").strip().lower(),
            "filters": {
                "model": model,
                "task_tag": task_tag,
                "session_id": session_id if (period or "").strip().lower() == "session" else None,
            },
            "summary": {
                "total_calls": total_calls,
                "successful_calls": ok_calls,
                "error_calls": err_calls,
                "timeout_calls": to_calls,
                "success_rate": round(ok_calls / total_calls, 4) if total_calls else None,
                "rework_calls": rework_calls,
                "rework_rate": round(rework_calls / total_calls, 4) if total_calls else None,
                "first_pass_yield": round(first_pass_ok / total_calls, 4) if total_calls else None,
                "quality_adjusted_yield": quality_adjusted_yield,
                "cold_start_calls": cold_calls,
                "bloat_calls": bloat_calls,
                "degenerate_calls": degenerate_calls,
                "cache_ttl_risk_calls": ttl_risk_calls,
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
                "files_read_count": files_read_count,
                "bytes_read_locally": bytes_local,
                "bytes_returned_to_cloud": bytes_ret,
                "bytes_saved_from_cloud": max(0, bytes_local - bytes_ret),
                "net_bytes_saved_from_cloud": bytes_local - bytes_ret,
                "context_compression_ratio": compression,
                "estimated_cloud_cost_avoided_usd": round(cost_usd, 6),
                "cloud_reingestion_cost_usd": round(reingestion_usd, 6),
                "bloat_cost_usd": round(bloat_cost_usd, 6),
                "degenerate_cost_usd": round(degenerate_cost_usd, 6),
                "net_cloud_cost_avoided_usd": round(net_cost_usd, 6),
                "avg_latency_ms": _round_opt(_safe_mean(ok_latencies), 1),
                "avg_ttft_ms": _round_opt(_safe_mean(ok_ttfts), 1),
                "avg_tokens_per_sec": _round_opt(_safe_mean(ok_tps), 2),
                "total_skips": skips["total_skips"],
                "escalated_sessions": skips.get("escalated_sessions", 0),
                "escalated_files_count": esc_files_total,
            },
            "by_model": by_model_list,
            "by_task_tag": by_tag_list,
            "skips": skips,
        }

    def _choose_bucket_seconds(
        self,
        period: str,
        bucket: str | None,
        min_ts: float | None,
        max_ts: float | None,
    ) -> int:
        if bucket and bucket.strip().lower() in _BUCKET_SECONDS:
            return _BUCKET_SECONDS[bucket.strip().lower()]
        norm = (period or "7d").strip().lower()
        if norm == "1h":
            return 300  # 5m -> 12 buckets
        if norm in {"24h", "daily"}:
            return 3600  # 1h -> 24 buckets
        if norm in {"7d", "weekly"}:
            return 21600  # 6h -> 28 buckets
        if norm == "30d":
            return 86400  # 1d -> 30 buckets
        if min_ts is not None and max_ts is not None:
            span = max(0.0, max_ts - min_ts)
            if span <= 3600:
                return 300
            if span <= 86400 * 2:
                return 3600
            if span <= 86400 * 14:
                return 21600
        return 86400

    def get_dashboard_analytics(
        self,
        *,
        period: str = "7d",
        session_id: str | None = None,
        model: str | None = None,
        task_tag: str | None = None,
        status: str | None = None,
        rework_only: bool = False,
        bucket: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Compute rich dashboard analytics: net/gross ROI, percentiles, timeseries, heatmap, sessions."""
        now_ts = now if now is not None else time.time()
        norm_period = (period or "7d").strip().lower()
        where_sql, params = self._build_filters(
            period=norm_period,
            session_id=session_id,
            model=model,
            task_tag=task_tag,
            status=status,
            rework_only=rework_only,
            now=now_ts,
        )

        # Tool events filter (matches period and optional session_id)
        te_clause, te_params = self._period_clause(norm_period, session_id, now=now_ts)
        te_clauses = [te_clause]
        te_all_params = list(te_params)
        if session_id and norm_period != "session":
            te_clauses.append("session_id = ?")
            te_all_params.append(session_id)
        te_where = " AND ".join(te_clauses)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT *
                FROM delegation_calls
                WHERE {where_sql}
                ORDER BY created_at ASC
                """,
                params,
            ).fetchall()

            tool_event_rows = self._conn.execute(
                f"""
                SELECT
                    tool_name,
                    COUNT(*) AS calls,
                    SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_calls,
                    SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS error_calls,
                    AVG(latency_ms) AS avg_latency_ms,
                    MAX(created_at) AS last_called_at
                FROM mcp_tool_events
                WHERE {te_where}
                GROUP BY tool_name
                ORDER BY calls DESC
                """,
                te_all_params,
            ).fetchall()

            all_models = [
                str(r["model"])
                for r in self._conn.execute(
                    "SELECT DISTINCT model FROM delegation_calls WHERE model != '' ORDER BY model ASC"
                ).fetchall()
            ]
            all_tags = [
                str(r["tag"])
                for r in self._conn.execute(
                    """
                    SELECT DISTINCT COALESCE(NULLIF(TRIM(task_tag), ''), '(untagged)') AS tag
                    FROM delegation_calls
                    ORDER BY tag ASC
                    """
                ).fetchall()
            ]
            recent_session_opts = [
                {
                    "session_id": str(r["session_id"]),
                    "calls": int(r["calls"]),
                    "skips": int(r["skips"]),
                    "last_call_at": float(r["last_activity_at"]),
                }
                for r in self._conn.execute(
                    """
                    SELECT
                        session_id,
                        SUM(call_inc) AS calls,
                        SUM(skip_inc) AS skips,
                        MAX(created_at) AS last_activity_at
                    FROM (
                        SELECT session_id, created_at, 1 AS call_inc, 0 AS skip_inc FROM delegation_calls
                        UNION ALL
                        SELECT session_id, created_at, 0 AS call_inc, 1 AS skip_inc FROM delegation_skips
                    )
                    GROUP BY session_id
                    ORDER BY last_activity_at DESC
                    LIMIT 40
                    """
                ).fetchall()
            ]

        total_calls = len(rows)
        ok_calls = 0
        error_calls = 0
        timeout_calls = 0
        rework_calls = 0
        first_pass_ok = 0
        cold_start_calls = 0
        bloat_calls = 0
        degenerate_calls = 0
        cache_ttl_risk_calls = 0
        calls_with_files = 0
        prompt_tokens = 0
        completion_tokens = 0
        bytes_read_locally = 0
        bytes_returned_to_cloud = 0
        files_read_count = 0
        gross_cost_usd = 0.0
        rework_cost_usd = 0.0
        bloat_cost_usd = 0.0
        degenerate_cost_usd = 0.0
        cloud_reingestion_cost_usd = 0.0
        net_cost_usd = 0.0
        total_latency_ms = 0.0
        wasted_latency_ms = 0.0
        total_load_ms = 0.0

        ok_latencies: list[float] = []
        ok_ttfts: list[float] = []
        warm_ttfts: list[float] = []
        cold_ttfts: list[float] = []
        ok_tps: list[float] = []
        active_days: set[str] = set()
        unique_sessions: set[str] = set()

        # Heatmap: 7 days (0=Mon..6=Sun) x 24 hours UTC
        heatmap: list[list[dict[str, Any]]] = [
            [{"day": d, "hour": h, "calls": 0, "net_cost_usd": 0.0, "tokens": 0} for h in range(24)]
            for d in range(7)
        ]

        # Grouping accumulators
        by_model_acc: dict[str, dict[str, Any]] = {}
        by_tag_acc: dict[str, dict[str, Any]] = {}
        by_rework_acc: dict[str, dict[str, Any]] = {}
        by_error_acc: dict[str, dict[str, Any]] = {}
        by_session_acc: dict[str, dict[str, Any]] = {}

        min_ts = float(rows[0]["created_at"]) if rows else None
        max_ts = float(rows[-1]["created_at"]) if rows else None
        bucket_secs = self._choose_bucket_seconds(norm_period, bucket, min_ts, max_ts)
        bucket_acc: dict[int, dict[str, Any]] = {}

        def _empty_bucket(b_start: int) -> dict[str, Any]:
            dt = datetime.fromtimestamp(b_start, tz=timezone.utc)
            if bucket_secs >= 86400:
                label = dt.strftime("%Y-%m-%d")
            elif bucket_secs >= 3600:
                label = dt.strftime("%m-%d %H:00")
            else:
                label = dt.strftime("%H:%M")
            return {
                "bucket_start": b_start,
                "timestamp": dt.isoformat(),
                "label": label,
                "calls": 0,
                "ok_calls": 0,
                "failed_calls": 0,
                "rework_calls": 0,
                "cold_starts": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "bytes_read_locally": 0,
                "bytes_returned_to_cloud": 0,
                "gross_cost_usd": 0.0,
                "net_cost_usd": 0.0,
                "_latencies": [],
                "_ttfts": [],
                "_tps": [],
            }

        for r in rows:
            created = float(r["created_at"])
            st = str(r["status"])
            mdl = str(r["model"])
            tag = (r["task_tag"] or "").strip() or "(untagged)"
            sid = str(r["session_id"])
            is_rw = bool(r["is_rework"])
            is_cold = bool(r["cold_start"])
            p_tok = int(r["prompt_tokens"] or 0)
            c_tok = int(r["completion_tokens"] or 0)
            b_loc = int(r["bytes_read_locally"] or 0)
            b_ret = int(r["bytes_returned_to_cloud"] or 0)
            f_cnt = int(r["files_count"] or 0)
            lat = float(r["total_latency_ms"] or 0.0)
            ttft = float(r["ttft_ms"]) if r["ttft_ms"] is not None else None
            load_ms = float(r["load_duration_ms"]) if r["load_duration_ms"] is not None else None
            tps = float(r["tokens_per_sec"]) if r["tokens_per_sec"] is not None else None
            cost = float(r["estimated_cost_usd"] or 0.0)
            reing_c, net_c, is_bloat, is_ttl, is_deg, _ = _resolve_row_roi_and_flags(r)
            is_first_pass = st == "ok" and not is_rw and not is_bloat and not is_deg

            unique_sessions.add(sid)
            dt = datetime.fromtimestamp(created, tz=timezone.utc)
            active_days.add(dt.strftime("%Y-%m-%d"))

            # Heatmap cell
            cell = heatmap[dt.weekday()][dt.hour]
            cell["calls"] += 1
            cell["net_cost_usd"] += net_c
            cell["tokens"] += p_tok + c_tok

            if st == "ok":
                ok_calls += 1
                ok_latencies.append(lat)
                if ttft is not None:
                    ok_ttfts.append(ttft)
                    if is_cold:
                        cold_ttfts.append(ttft)
                    else:
                        warm_ttfts.append(ttft)
                if tps is not None:
                    ok_tps.append(tps)
            elif st == "timeout":
                timeout_calls += 1
            else:
                error_calls += 1

            if is_rw:
                rework_calls += 1
                rework_cost_usd += cost
                rw_key = str(r["rework_reason"] or "unspecified")
                rw_entry = by_rework_acc.setdefault(
                    rw_key, {"reason": rw_key, "calls": 0, "wasted_latency_ms": 0.0, "gross_cost_usd": 0.0}
                )
                rw_entry["calls"] += 1
                rw_entry["wasted_latency_ms"] += lat
                rw_entry["gross_cost_usd"] += cost

            if st != "ok":
                err_key = str(r["error_type"] or st)
                err_entry = by_error_acc.setdefault(
                    err_key, {"error_type": err_key, "calls": 0, "wasted_latency_ms": 0.0}
                )
                err_entry["calls"] += 1
                err_entry["wasted_latency_ms"] += lat

            if st != "ok" or is_rw:
                wasted_latency_ms += lat
            if is_first_pass:
                first_pass_ok += 1
            if is_cold:
                cold_start_calls += 1
            if is_bloat:
                bloat_calls += 1
                bloat_cost_usd += cost
            if is_deg:
                degenerate_calls += 1
                degenerate_cost_usd += cost
            if is_ttl:
                cache_ttl_risk_calls += 1
            if f_cnt > 0:
                calls_with_files += 1
            if load_ms is not None and load_ms > 0:
                total_load_ms += load_ms

            prompt_tokens += p_tok
            completion_tokens += c_tok
            bytes_read_locally += b_loc
            bytes_returned_to_cloud += b_ret
            files_read_count += f_cnt
            gross_cost_usd += cost
            cloud_reingestion_cost_usd += reing_c
            net_cost_usd += net_c
            total_latency_ms += lat

            # Timeseries bucket
            b_start = int(created // bucket_secs) * bucket_secs
            b = bucket_acc.get(b_start)
            if b is None:
                b = _empty_bucket(b_start)
                bucket_acc[b_start] = b
            b["calls"] += 1
            if st == "ok":
                b["ok_calls"] += 1
                b["_latencies"].append(lat)
                if ttft is not None:
                    b["_ttfts"].append(ttft)
                if tps is not None:
                    b["_tps"].append(tps)
            else:
                b["failed_calls"] += 1
            if is_rw:
                b["rework_calls"] += 1
            if is_cold:
                b["cold_starts"] += 1
            b["prompt_tokens"] += p_tok
            b["completion_tokens"] += c_tok
            b["bytes_read_locally"] += b_loc
            b["bytes_returned_to_cloud"] += b_ret
            b["gross_cost_usd"] += cost
            b["net_cost_usd"] += net_c

            # By Model
            m_acc = by_model_acc.setdefault(
                mdl,
                {
                    "model": mdl,
                    "calls": 0,
                    "successful_calls": 0,
                    "failed_calls": 0,
                    "rework_calls": 0,
                    "first_pass_ok": 0,
                    "cold_starts": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "bytes_read_locally": 0,
                    "bytes_returned_to_cloud": 0,
                    "gross_cost_usd": 0.0,
                    "net_cost_usd": 0.0,
                    "_latencies": [],
                    "_ttfts": [],
                    "_warm_ttfts": [],
                    "_cold_ttfts": [],
                    "_tps": [],
                },
            )
            m_acc["calls"] += 1
            if st == "ok":
                m_acc["successful_calls"] += 1
                m_acc["_latencies"].append(lat)
                if ttft is not None:
                    m_acc["_ttfts"].append(ttft)
                    (m_acc["_cold_ttfts"] if is_cold else m_acc["_warm_ttfts"]).append(ttft)
                if tps is not None:
                    m_acc["_tps"].append(tps)
            else:
                m_acc["failed_calls"] += 1
            if is_rw:
                m_acc["rework_calls"] += 1
            if is_first_pass:
                m_acc["first_pass_ok"] += 1
            if is_cold:
                m_acc["cold_starts"] += 1
            m_acc["prompt_tokens"] += p_tok
            m_acc["completion_tokens"] += c_tok
            m_acc["bytes_read_locally"] += b_loc
            m_acc["bytes_returned_to_cloud"] += b_ret
            m_acc["gross_cost_usd"] += cost
            m_acc["net_cost_usd"] += net_c

            # By Task Tag
            t_acc = by_tag_acc.setdefault(
                tag,
                {
                    "task_tag": tag,
                    "calls": 0,
                    "successful_calls": 0,
                    "failed_calls": 0,
                    "rework_calls": 0,
                    "first_pass_ok": 0,
                    "bloat_calls": 0,
                    "degenerate_calls": 0,
                    "cache_ttl_risk_calls": 0,
                    "files_read_count": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "bytes_read_locally": 0,
                    "bytes_returned_to_cloud": 0,
                    "gross_cost_usd": 0.0,
                    "cloud_reingestion_cost_usd": 0.0,
                    "net_cost_usd": 0.0,
                    "_latencies": [],
                },
            )
            t_acc["calls"] += 1
            if st == "ok":
                t_acc["successful_calls"] += 1
                t_acc["_latencies"].append(lat)
            else:
                t_acc["failed_calls"] += 1
            if is_rw:
                t_acc["rework_calls"] += 1
            if is_first_pass:
                t_acc["first_pass_ok"] += 1
            if is_bloat:
                t_acc["bloat_calls"] += 1
            if is_deg:
                t_acc["degenerate_calls"] += 1
            if is_ttl:
                t_acc["cache_ttl_risk_calls"] += 1
            t_acc["files_read_count"] += f_cnt
            t_acc["prompt_tokens"] += p_tok
            t_acc["completion_tokens"] += c_tok
            t_acc["bytes_read_locally"] += b_loc
            t_acc["bytes_returned_to_cloud"] += b_ret
            t_acc["gross_cost_usd"] += cost
            t_acc["cloud_reingestion_cost_usd"] += reing_c
            t_acc["net_cost_usd"] += net_c

            # By Session
            s_acc = by_session_acc.setdefault(
                sid,
                {
                    "session_id": sid,
                    "started_at": created,
                    "last_call_at": created,
                    "calls": 0,
                    "ok_calls": 0,
                    "failed_calls": 0,
                    "rework_calls": 0,
                    "first_pass_ok": 0,
                    "bloat_calls": 0,
                    "degenerate_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "bytes_read_locally": 0,
                    "bytes_returned_to_cloud": 0,
                    "gross_cost_usd": 0.0,
                    "net_cost_usd": 0.0,
                    "total_latency_ms": 0.0,
                    "models": set(),
                    "tags": set(),
                },
            )
            s_acc["started_at"] = min(s_acc["started_at"], created)
            s_acc["last_call_at"] = max(s_acc["last_call_at"], created)
            s_acc["calls"] += 1
            if st == "ok":
                s_acc["ok_calls"] += 1
            else:
                s_acc["failed_calls"] += 1
            if is_rw:
                s_acc["rework_calls"] += 1
            if is_first_pass:
                s_acc["first_pass_ok"] += 1
            if is_bloat:
                s_acc["bloat_calls"] += 1
            if is_deg:
                s_acc["degenerate_calls"] += 1
            s_acc["prompt_tokens"] += p_tok
            s_acc["completion_tokens"] += c_tok
            s_acc["bytes_read_locally"] += b_loc
            s_acc["bytes_returned_to_cloud"] += b_ret
            s_acc["gross_cost_usd"] += cost
            s_acc["net_cost_usd"] += net_c
            s_acc["total_latency_ms"] += lat
            s_acc["models"].add(mdl)
            s_acc["tags"].add(tag)

        # Zero-fill continuous timeseries buckets for bounded windows
        window_spans = {
            "1h": 3600.0,
            "24h": 86400.0,
            "daily": 86400.0,
            "7d": 7 * 86400.0,
            "weekly": 7 * 86400.0,
            "30d": 30 * 86400.0,
        }
        timeseries_list: list[dict[str, Any]] = []
        if norm_period in window_spans:
            span = window_spans[norm_period]
            end_b = int(now_ts // bucket_secs) * bucket_secs
            start_b = int((now_ts - span) // bucket_secs) * bucket_secs
            cur_b = start_b
            while cur_b <= end_b:
                timeseries_list.append(bucket_acc.get(cur_b) or _empty_bucket(cur_b))
                cur_b += bucket_secs
        elif bucket_acc:
            start_b = min(bucket_acc)
            end_b = max(bucket_acc)
            # Only zero-fill if reasonable bucket count (<= 120), else return non-empty sorted buckets
            if ((end_b - start_b) // bucket_secs) <= 120:
                cur_b = start_b
                while cur_b <= end_b:
                    timeseries_list.append(bucket_acc.get(cur_b) or _empty_bucket(cur_b))
                    cur_b += bucket_secs
            else:
                for b_start in sorted(bucket_acc):
                    timeseries_list.append(bucket_acc[b_start])

        final_timeseries: list[dict[str, Any]] = []
        for b in timeseries_list:
            final_timeseries.append(
                {
                    "bucket_start": b["bucket_start"],
                    "timestamp": b["timestamp"],
                    "label": b["label"],
                    "calls": b["calls"],
                    "ok_calls": b["ok_calls"],
                    "failed_calls": b["failed_calls"],
                    "rework_calls": b["rework_calls"],
                    "cold_starts": b["cold_starts"],
                    "prompt_tokens": b["prompt_tokens"],
                    "completion_tokens": b["completion_tokens"],
                    "total_tokens": b["prompt_tokens"] + b["completion_tokens"],
                    "bytes_read_locally": b["bytes_read_locally"],
                    "bytes_returned_to_cloud": b["bytes_returned_to_cloud"],
                    "gross_cost_usd": round(b["gross_cost_usd"], 6),
                    "net_cost_usd": round(b["net_cost_usd"], 6),
                    "avg_latency_ms": _round_opt(_safe_mean(b["_latencies"]), 1),
                    "avg_ttft_ms": _round_opt(_safe_mean(b["_ttfts"]), 1),
                    "avg_tokens_per_sec": _round_opt(_safe_mean(b["_tps"]), 2),
                }
            )

        # Finalize by_model
        by_model_list: list[dict[str, Any]] = []
        for m in sorted(
            by_model_acc.values(), key=lambda x: (x["calls"], x["net_cost_usd"]), reverse=True
        ):
            c = m["calls"]
            b_loc = m["bytes_read_locally"]
            b_ret = m["bytes_returned_to_cloud"]
            by_model_list.append(
                {
                    "model": m["model"],
                    "calls": c,
                    "successful_calls": m["successful_calls"],
                    "failed_calls": m["failed_calls"],
                    "rework_calls": m["rework_calls"],
                    "success_rate": round(m["successful_calls"] / c, 4) if c else None,
                    "rework_rate": round(m["rework_calls"] / c, 4) if c else None,
                    "first_pass_yield": round(m["first_pass_ok"] / c, 4) if c else None,
                    "cold_starts": m["cold_starts"],
                    "prompt_tokens": m["prompt_tokens"],
                    "completion_tokens": m["completion_tokens"],
                    "total_tokens": m["prompt_tokens"] + m["completion_tokens"],
                    "bytes_read_locally": b_loc,
                    "bytes_returned_to_cloud": b_ret,
                    "context_compression_ratio": round(b_loc / b_ret, 2)
                    if (b_loc > 0 and b_ret > 0)
                    else None,
                    "gross_cost_avoided_usd": round(m["gross_cost_usd"], 6),
                    "net_cost_avoided_usd": round(m["net_cost_usd"], 6),
                    "avg_latency_ms": _round_opt(_safe_mean(m["_latencies"]), 1),
                    "p50_latency_ms": _round_opt(_percentile(m["_latencies"], 50), 1),
                    "p95_latency_ms": _round_opt(_percentile(m["_latencies"], 95), 1),
                    "avg_ttft_ms": _round_opt(_safe_mean(m["_ttfts"]), 1),
                    "warm_avg_ttft_ms": _round_opt(_safe_mean(m["_warm_ttfts"]), 1),
                    "cold_avg_ttft_ms": _round_opt(_safe_mean(m["_cold_ttfts"]), 1),
                    "avg_tokens_per_sec": _round_opt(_safe_mean(m["_tps"]), 2),
                }
            )

        # Finalize by_task_tag
        by_tag_list: list[dict[str, Any]] = []
        for t in sorted(
            by_tag_acc.values(), key=lambda x: (x["net_cost_usd"], x["calls"]), reverse=True
        ):
            c = t["calls"]
            sr = round(t["successful_calls"] / c, 4) if c else None
            rw = round(t["rework_calls"] / c, 4) if c else None
            b_loc = t["bytes_read_locally"]
            b_ret = t["bytes_returned_to_cloud"]
            comp = round(b_loc / b_ret, 2) if (b_loc > 0 and b_ret > 0) else None
            by_tag_list.append(
                {
                    "task_tag": t["task_tag"],
                    "calls": c,
                    "successful_calls": t["successful_calls"],
                    "failed_calls": t["failed_calls"],
                    "rework_calls": t["rework_calls"],
                    "bloat_calls": t["bloat_calls"],
                    "degenerate_calls": t["degenerate_calls"],
                    "cache_ttl_risk_calls": t["cache_ttl_risk_calls"],
                    "success_rate": sr,
                    "rework_rate": rw,
                    "first_pass_yield": round(t["first_pass_ok"] / c, 4) if c else None,
                    "files_read_count": t["files_read_count"],
                    "prompt_tokens": t["prompt_tokens"],
                    "completion_tokens": t["completion_tokens"],
                    "total_tokens": t["prompt_tokens"] + t["completion_tokens"],
                    "bytes_read_locally": b_loc,
                    "bytes_returned_to_cloud": b_ret,
                    "context_compression_ratio": comp,
                    "gross_cost_avoided_usd": round(t["gross_cost_usd"], 6),
                    "cloud_reingestion_cost_usd": round(t["cloud_reingestion_cost_usd"], 6),
                    "net_cost_avoided_usd": round(t["net_cost_usd"], 6),
                    "avg_cost_saved_per_call_usd": round(t["net_cost_usd"] / c, 6) if c else 0.0,
                    "avg_latency_ms": _round_opt(_safe_mean(t["_latencies"]), 1),
                    "verdict": _classify_tag_verdict(
                        c,
                        sr,
                        rw,
                        t["net_cost_usd"],
                        comp,
                        task_tag=t["task_tag"],
                        bytes_read_locally=b_loc,
                        bloat_calls=t["bloat_calls"],
                        degenerate_calls=t["degenerate_calls"],
                    ),
                }
            )

        skips = self.get_skips_summary(
            period=norm_period,
            session_id=session_id,
            task_tag=task_tag,
            now=now_ts,
        )
        skips_by_session = skips.get("by_session") or {}

        # Finalize sessions (including skip-only sessions with 0 delegation calls)
        all_session_entries: list[dict[str, Any]] = []
        seen_sids: set[str] = set()
        for s in by_session_acc.values():
            sid = s["session_id"]
            seen_sids.add(sid)
            b_loc = s["bytes_read_locally"]
            b_ret = s["bytes_returned_to_cloud"]
            s_skip = skips_by_session.get(sid) or {}
            plq_skips = int(s_skip.get("prior_low_quality_skips", 0))
            esc_files = int(s_skip.get("escalated_files_count", 0))
            s_denom = s["calls"] + esc_files
            started_ts = min(s["started_at"], float(s_skip["started_at"])) if s_skip else s["started_at"]
            last_ts = max(s["last_call_at"], float(s_skip["last_at"])) if s_skip else s["last_call_at"]
            all_session_entries.append(
                {
                    "_sort_ts": last_ts,
                    "session_id": sid,
                    "started_at": datetime.fromtimestamp(started_ts, tz=timezone.utc).isoformat(),
                    "last_call_at": datetime.fromtimestamp(last_ts, tz=timezone.utc).isoformat(),
                    "duration_seconds": round(max(0.0, last_ts - started_ts), 1),
                    "calls": s["calls"],
                    "ok_calls": s["ok_calls"],
                    "failed_calls": s["failed_calls"],
                    "rework_calls": s["rework_calls"],
                    "bloat_calls": s["bloat_calls"],
                    "degenerate_calls": s["degenerate_calls"],
                    "first_pass_yield": round(s["first_pass_ok"] / s["calls"], 4) if s["calls"] else None,
                    "quality_adjusted_yield": round(s["first_pass_ok"] / s_denom, 4) if s_denom else None,
                    "skip_count": int(s_skip.get("skip_count", 0)),
                    "prior_low_quality_skips": plq_skips,
                    "escalated_files_count": esc_files,
                    "session_escalated": plq_skips > 0,
                    "skip_only": False,
                    "skip_reasons": list(s_skip.get("reasons") or []),
                    "total_tokens": s["prompt_tokens"] + s["completion_tokens"],
                    "bytes_read_locally": b_loc,
                    "bytes_returned_to_cloud": b_ret,
                    "context_compression_ratio": round(b_loc / b_ret, 2)
                    if (b_loc > 0 and b_ret > 0)
                    else None,
                    "gross_cost_avoided_usd": round(s["gross_cost_usd"], 6),
                    "net_cost_avoided_usd": round(s["net_cost_usd"], 6),
                    "total_latency_ms": round(s["total_latency_ms"], 1),
                    "models": sorted(s["models"]),
                    "tags": sorted(s["tags"]),
                }
            )

        # Include skip-only sessions (0 run_local_llm calls, >=1 record_delegation_skip)
        if not model and not status and not rework_only:
            for sid, s_skip in skips_by_session.items():
                if sid in seen_sids:
                    continue
                unique_sessions.add(sid)
                started_ts = float(s_skip["started_at"])
                last_ts = float(s_skip["last_at"])
                plq_skips = int(s_skip.get("prior_low_quality_skips", 0))
                esc_files = int(s_skip.get("escalated_files_count", 0))
                all_session_entries.append(
                    {
                        "_sort_ts": last_ts,
                        "session_id": sid,
                        "started_at": datetime.fromtimestamp(started_ts, tz=timezone.utc).isoformat(),
                        "last_call_at": datetime.fromtimestamp(last_ts, tz=timezone.utc).isoformat(),
                        "duration_seconds": round(max(0.0, last_ts - started_ts), 1),
                        "calls": 0,
                        "ok_calls": 0,
                        "failed_calls": 0,
                        "rework_calls": 0,
                        "bloat_calls": 0,
                        "degenerate_calls": 0,
                        "first_pass_yield": None,
                        "quality_adjusted_yield": 0.0 if esc_files > 0 else None,
                        "skip_count": int(s_skip.get("skip_count", 0)),
                        "prior_low_quality_skips": plq_skips,
                        "escalated_files_count": esc_files,
                        "session_escalated": plq_skips > 0,
                        "skip_only": True,
                        "skip_reasons": list(s_skip.get("reasons") or []),
                        "total_tokens": 0,
                        "bytes_read_locally": 0,
                        "bytes_returned_to_cloud": 0,
                        "context_compression_ratio": None,
                        "gross_cost_avoided_usd": 0.0,
                        "net_cost_avoided_usd": 0.0,
                        "total_latency_ms": 0.0,
                        "models": [],
                        "tags": list(s_skip.get("tags") or []),
                    }
                )

        sessions_list: list[dict[str, Any]] = []
        for entry in sorted(all_session_entries, key=lambda x: x["_sort_ts"], reverse=True)[:50]:
            entry.pop("_sort_ts", None)
            sessions_list.append(entry)

        # Finalize tool_invocations
        tool_invocations = [
            {
                "tool_name": str(r["tool_name"]),
                "calls": int(r["calls"]),
                "ok_calls": int(r["ok_calls"] or 0),
                "error_calls": int(r["error_calls"] or 0),
                "avg_latency_ms": _round_opt(r["avg_latency_ms"], 1),
                "last_called_at": datetime.fromtimestamp(
                    float(r["last_called_at"]), tz=timezone.utc
                ).isoformat()
                if r["last_called_at"] is not None
                else None,
            }
            for r in tool_event_rows
        ]

        # Round heatmap costs
        for row_cells in heatmap:
            for cell in row_cells:
                cell["net_cost_usd"] = round(cell["net_cost_usd"], 6)

        compression = (
            round(bytes_read_locally / bytes_returned_to_cloud, 2)
            if (bytes_read_locally > 0 and bytes_returned_to_cloud > 0)
            else None
        )
        esc_files_total = skips.get("escalated_files_count", 0)
        q_denom = total_calls + esc_files_total
        quality_adjusted_yield = round(first_pass_ok / q_denom, 4) if q_denom > 0 else None

        return {
            "period": norm_period,
            "bucket_seconds": bucket_secs,
            "generated_at": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
            "filters": {
                "model": model,
                "task_tag": task_tag,
                "session_id": session_id,
                "status": status,
                "rework_only": rework_only,
            },
            "summary": {
                "total_calls": total_calls,
                "successful_calls": ok_calls,
                "error_calls": error_calls,
                "timeout_calls": timeout_calls,
                "success_rate": round(ok_calls / total_calls, 4) if total_calls else None,
                "rework_calls": rework_calls,
                "rework_rate": round(rework_calls / total_calls, 4) if total_calls else None,
                "first_pass_ok_calls": first_pass_ok,
                "first_pass_yield": round(first_pass_ok / total_calls, 4) if total_calls else None,
                "quality_adjusted_yield": quality_adjusted_yield,
                "cold_start_calls": cold_start_calls,
                "cold_start_rate": round(cold_start_calls / total_calls, 4) if total_calls else None,
                "bloat_calls": bloat_calls,
                "degenerate_calls": degenerate_calls,
                "cache_ttl_risk_calls": cache_ttl_risk_calls,
                "total_skips": skips["total_skips"],
                "escalated_sessions": skips.get("escalated_sessions", 0),
                "escalated_files_count": esc_files_total,
                "total_load_duration_ms": round(total_load_ms, 1),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "files_read_count": files_read_count,
                "calls_with_files": calls_with_files,
                "pass_by_ref_rate": round(calls_with_files / total_calls, 4) if total_calls else None,
                "bytes_read_locally": bytes_read_locally,
                "bytes_returned_to_cloud": bytes_returned_to_cloud,
                "bytes_saved_from_cloud": max(0, bytes_read_locally - bytes_returned_to_cloud),
                "net_bytes_saved_from_cloud": bytes_read_locally - bytes_returned_to_cloud,
                "context_compression_ratio": compression,
                "gross_cost_avoided_usd": round(gross_cost_usd, 6),
                "rework_cost_usd": round(rework_cost_usd, 6),
                "bloat_cost_usd": round(bloat_cost_usd, 6),
                "degenerate_cost_usd": round(degenerate_cost_usd, 6),
                "cloud_reingestion_cost_usd": round(cloud_reingestion_cost_usd, 6),
                "net_cost_avoided_usd": round(net_cost_usd, 6),
                "avg_cost_saved_per_call_usd": round(net_cost_usd / total_calls, 6)
                if total_calls
                else 0.0,
                "total_latency_ms": round(total_latency_ms, 1),
                "wasted_latency_ms": round(wasted_latency_ms, 1),
                "avg_latency_ms": _round_opt(_safe_mean(ok_latencies), 1),
                "p50_latency_ms": _round_opt(_percentile(ok_latencies, 50), 1),
                "p95_latency_ms": _round_opt(_percentile(ok_latencies, 95), 1),
                "avg_ttft_ms": _round_opt(_safe_mean(ok_ttfts), 1),
                "p50_ttft_ms": _round_opt(_percentile(ok_ttfts, 50), 1),
                "p95_ttft_ms": _round_opt(_percentile(ok_ttfts, 95), 1),
                "warm_avg_ttft_ms": _round_opt(_safe_mean(warm_ttfts), 1),
                "cold_avg_ttft_ms": _round_opt(_safe_mean(cold_ttfts), 1),
                "avg_tokens_per_sec": _round_opt(_safe_mean(ok_tps), 2),
                "unique_sessions": len(unique_sessions),
                "active_days": len(active_days),
                "first_call_at": datetime.fromtimestamp(min_ts, tz=timezone.utc).isoformat()
                if min_ts is not None
                else None,
                "last_call_at": datetime.fromtimestamp(max_ts, tz=timezone.utc).isoformat()
                if max_ts is not None
                else None,
            },
            "timeseries": final_timeseries,
            "activity_heatmap": heatmap,
            "by_model": by_model_list,
            "by_task_tag": by_tag_list,
            "by_rework_reason": sorted(
                [
                    {
                        "reason": v["reason"],
                        "calls": v["calls"],
                        "wasted_latency_ms": round(v["wasted_latency_ms"], 1),
                        "gross_cost_usd": round(v["gross_cost_usd"], 6),
                    }
                    for v in by_rework_acc.values()
                ],
                key=lambda x: x["calls"],
                reverse=True,
            ),
            "by_error_type": sorted(
                [
                    {
                        "error_type": v["error_type"],
                        "calls": v["calls"],
                        "wasted_latency_ms": round(v["wasted_latency_ms"], 1),
                    }
                    for v in by_error_acc.values()
                ],
                key=lambda x: x["calls"],
                reverse=True,
            ),
            "sessions": sessions_list,
            "tool_invocations": tool_invocations,
            "skips": skips,
            "filter_options": {
                "models": all_models,
                "task_tags": all_tags,
                "sessions": recent_session_opts,
            },
        }

    def list_calls(
        self,
        *,
        period: str = "7d",
        session_id: str | None = None,
        model: str | None = None,
        task_tag: str | None = None,
        status: str | None = None,
        rework_only: bool = False,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Return paginated individual delegation call records for inspection or export."""
        safe_limit = max(1, min(int(limit), 5000))
        safe_offset = max(0, int(offset))
        where_sql, params = self._build_filters(
            period=period,
            session_id=session_id,
            model=model,
            task_tag=task_tag,
            status=status,
            rework_only=rework_only,
            search=search,
            now=now,
        )

        with self._lock:
            total_row = self._conn.execute(
                f"SELECT COUNT(*) AS cnt FROM delegation_calls WHERE {where_sql}",
                params,
            ).fetchone()
            rows = self._conn.execute(
                f"""
                SELECT *
                FROM delegation_calls
                WHERE {where_sql}
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, safe_limit, safe_offset],
            ).fetchall()

        return {
            "total": int(total_row["cnt"] or 0),
            "limit": safe_limit,
            "offset": safe_offset,
            "items": [_row_to_call_dict(r) for r in rows],
        }

    def get_call_detail(self, call_id: int) -> dict[str, Any] | None:
        """Return a single delegation call plus neighboring calls in the same session."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM delegation_calls WHERE id = ?",
                (call_id,),
            ).fetchone()
            if row is None:
                return None

            call = _row_to_call_dict(row)
            neighbors_rows = self._conn.execute(
                """
                SELECT id, timestamp, created_at, model, task_tag, status,
                       is_rework, rework_reason, total_latency_ms,
                       prompt_tokens, completion_tokens, estimated_cost_usd,
                       instruction_preview
                FROM delegation_calls
                WHERE session_id = ?
                ORDER BY created_at ASC, id ASC
                LIMIT 40
                """,
                (row["session_id"],),
            ).fetchall()

        neighbors = [
            {
                "id": int(nr["id"]),
                "is_current": int(nr["id"]) == call_id,
                "timestamp": str(nr["timestamp"]),
                "model": str(nr["model"]),
                "task_tag": nr["task_tag"] or "(untagged)",
                "status": str(nr["status"]),
                "is_rework": bool(nr["is_rework"]),
                "rework_reason": nr["rework_reason"],
                "total_latency_ms": round(float(nr["total_latency_ms"] or 0.0), 1),
                "total_tokens": int(nr["prompt_tokens"] or 0) + int(nr["completion_tokens"] or 0),
                "estimated_cost_usd": round(float(nr["estimated_cost_usd"] or 0.0), 6),
                "instruction_preview": nr["instruction_preview"],
            }
            for nr in neighbors_rows
        ]
        call["session_neighbors"] = neighbors
        return call

    def get_prometheus_aggregates(self) -> dict[str, Any]:
        """Return cumulative metrics grouped by model/status/task_tag for Prometheus exposition."""
        with self._lock:
            call_rows = self._conn.execute(
                """
                SELECT
                    model,
                    COALESCE(NULLIF(TRIM(task_tag), ''), 'untagged') AS task_tag,
                    status,
                    COUNT(*) AS calls,
                    SUM(CASE WHEN is_rework = 1 THEN 1 ELSE 0 END) AS rework_calls,
                    SUM(CASE WHEN cold_start = 1 THEN 1 ELSE 0 END) AS cold_starts,
                    SUM(CASE WHEN context_bloat = 1 THEN 1 ELSE 0 END) AS bloat_calls,
                    SUM(CASE WHEN degenerate_output = 1 THEN 1 ELSE 0 END) AS degenerate_calls,
                    SUM(CASE WHEN cache_ttl_risk = 1 THEN 1 ELSE 0 END) AS cache_ttl_risk_calls,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(bytes_read_locally), 0) AS bytes_read_locally,
                    COALESCE(SUM(bytes_returned_to_cloud), 0) AS bytes_returned_to_cloud,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd,
                    COALESCE(SUM(cloud_reingestion_cost_usd), 0.0) AS cloud_reingestion_cost_usd,
                    COALESCE(SUM(total_latency_ms), 0.0) AS latency_sum_ms
                FROM delegation_calls
                GROUP BY model, task_tag, status
                """
            ).fetchall()

            skip_rows = self._conn.execute(
                """
                SELECT reason_code, COUNT(*) AS skips
                FROM delegation_skips
                GROUP BY reason_code
                """
            ).fetchall()

            model_perf = self.get_rolling_model_performance(window=20)

        return {
            "groups": [dict(r) for r in call_rows],
            "skips": [dict(r) for r in skip_rows],
            "model_perf": model_perf,
        }
