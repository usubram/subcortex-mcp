"""TelemetryStore: connection, migrations and the write path."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from subcortex.models import DelegationRecord, DelegationSkipRecord, MCPToolEvent, ModelPerformance
from subcortex.telemetry.analytics import AnalyticsMixin
from subcortex.telemetry.helpers import _parse_files_json, _specs_overlap
from subcortex.telemetry.schema import _MIGRATION_COLUMNS, _SCHEMA_SQL


class TelemetryStore(AnalyticsMixin):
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
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_delegation_calls_call_key ON delegation_calls(call_key)"
        )

    def set_call_checks(self, row_id: int, checks: dict[str, Any]) -> None:
        """Attach the field-check counts of a checked extraction to its first local call."""
        with self._lock:
            self._conn.execute("UPDATE delegation_calls SET checks_json = ? WHERE id = ?",
                               (json.dumps(checks, sort_keys=True), row_id))
            self._conn.commit()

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
                    num_ctx, num_ctx_source, citations_total, citations_verified, call_key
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
                    ?, ?, ?, ?, ?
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
                    record.citations_total,
                    record.citations_verified,
                    record.call_key,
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

    # -- v2 feedback and ask cache -----------------------------------------------------------

    def record_feedback(
        self,
        *,
        session_id: str,
        created_at: float,
        event: str,
        reason_code: str,
        call_keys: list[str],
        files: list[str],
        task_class: str | None,
        note: str | None,
        skip_id: int | None = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO call_feedback (
                    session_id, created_at, event, reason_code, call_keys_json, files_json,
                    task_class, note, skip_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, created_at, event, reason_code, json.dumps(call_keys), json.dumps(files),
                 task_class, note, skip_id),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def known_call_keys(self, keys: list[str]) -> set[str]:
        if not keys:
            return set()
        with self._lock:
            marks = ",".join("?" * len(keys))
            rows = self._conn.execute(
                f"SELECT DISTINCT call_key FROM delegation_calls WHERE call_key IN ({marks})", keys
            ).fetchall()
        return {str(r["call_key"]) for r in rows}

    def get_cached_ask(self, call_key: str, *, max_age_seconds: float) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT result_json, created_at FROM ask_cache WHERE call_key = ?", (call_key,)
            ).fetchone()
        if row is None or time.time() - float(row["created_at"]) > max_age_seconds:
            return None
        try:
            return json.loads(row["result_json"])
        except ValueError:
            return None

    def put_cached_ask(self, call_key: str, result: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO ask_cache (call_key, created_at, result_json) VALUES (?, ?, ?)",
                (call_key, time.time(), json.dumps(result, ensure_ascii=False)),
            )
            self._conn.commit()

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
            # Not windowed: feedback can arrive after the window on a call inside it.
            feedback = self._conn.execute(
                "SELECT * FROM call_feedback ORDER BY created_at ASC"
            ).fetchall()
        return {
            "feedback": feedback,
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

