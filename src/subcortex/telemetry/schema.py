"""SQLite schema, additive migrations and query constants for telemetry."""

from __future__ import annotations

import re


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

-- v2 `feedback`: accept / reject / escalate / skip, by call id (the ask call_id hash) or files.
CREATE TABLE IF NOT EXISTS call_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    event TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    call_keys_json TEXT NOT NULL DEFAULT '[]',
    files_json TEXT NOT NULL DEFAULT '[]',
    task_class TEXT,
    note TEXT,
    skip_id INTEGER
);

CREATE INDEX IF NOT EXISTS idx_call_feedback_created ON call_feedback(created_at);

-- v2 `ask` results by call_id: arguments plus the hashes of every file read. An identical
-- repeat returns the stored result without calling the model.
CREATE TABLE IF NOT EXISTS ask_cache (
    call_key TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    result_json TEXT NOT NULL
);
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
    ("citations_total", "INTEGER"),
    ("citations_verified", "INTEGER"),
    ("call_key", "TEXT"),
    # `fields` output: the check counts of the whole ask (verified/judge/failed/retried), on its first call
    ("checks_json", "TEXT"),
)

_FILE_SPEC_RANGE_RE = re.compile(r"^(?P<path>.+):(?P<start>\d+)-(?P<end>\d+|EOF)$")

_BUCKET_SECONDS: dict[str, int] = {
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "6h": 21600,
    "1d": 86400,
}


