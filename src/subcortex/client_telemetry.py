"""Ingest Claude Code's OpenTelemetry export (OTLP/HTTP JSON) for the outcome ledger.

Claude Code exports per-request cost, tokens and timing as log events, and commits, pull
requests and active time as metrics. This module receives both on a loopback OTLP endpoint and
keeps only the fields the ledger needs:

    claude_code.api_request   cost_usd, tokens, duration_ms, ttft_ms      → C_cloud, r_out, t_turn
    claude_code.user_prompt   prompt.id, event.timestamp                  → agent-busy seconds (B)
    claude_code.api_error     status_code                                 → rate-limit errors
    claude_code.compaction    trigger, pre/post tokens                    → compactions
    claude_code.tool_result   tool name, duration_ms, mcp server/tool     → tool timing
    claude_code.commit.count / pull_request.count                         → outcomes (K)
    claude_code.active_time.total                                         → active time

Prompt text, responses, tool parameters and commands are dropped on arrival and never stored.

Run one receiver per machine (`subcortex otel serve`); every Claude Code session exports to it.
Configure Claude Code with OTEL_EXPORTER_OTLP_PROTOCOL=http/json (see `subcortex otel config`).
"""

from __future__ import annotations

import gzip
import http.server
import json
import logging
import statistics
import threading
import time
from datetime import datetime
from typing import Any

from subcortex.telemetry import TelemetryStore

logger = logging.getLogger("subcortex.otel")

DEFAULT_OTEL_HOST = "127.0.0.1"
DEFAULT_OTEL_PORT = 4318
MAX_BODY_BYTES = 16 * 1024 * 1024

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS client_otel_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    prompt_id TEXT,
    name TEXT NOT NULL,
    ts REAL NOT NULL,
    seq INTEGER,
    model TEXT,
    query_source TEXT,
    duration_ms REAL,
    ttft_ms REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    cache_creation_tokens INTEGER,
    cost_usd REAL,
    status_code INTEGER,
    tool_name TEXT,
    tool_use_id TEXT,
    success TEXT,
    mcp_server TEXT,
    mcp_tool TEXT,
    delivery_mode TEXT,
    extra_json TEXT NOT NULL DEFAULT '{}',
    received_at REAL NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_otel_events_dedup
    ON client_otel_events(session_id, name, ts, seq);
CREATE INDEX IF NOT EXISTS idx_otel_events_session ON client_otel_events(session_id, ts);
CREATE INDEX IF NOT EXISTS idx_otel_events_prompt ON client_otel_events(prompt_id);

CREATE TABLE IF NOT EXISTS client_otel_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    name TEXT NOT NULL,
    type_attr TEXT,
    model TEXT,
    value REAL NOT NULL,
    raw_value REAL NOT NULL,
    temporality TEXT NOT NULL,
    series_key TEXT NOT NULL,
    start_ts REAL,
    end_ts REAL NOT NULL,
    received_at REAL NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_otel_metrics_dedup
    ON client_otel_metrics(series_key, start_ts, end_ts);
CREATE INDEX IF NOT EXISTS idx_otel_metrics_session ON client_otel_metrics(session_id, name);
"""

# Event attributes kept verbatim in extra_json; everything else not mapped to a column is dropped.
_EXTRA_KEYS = ("trigger", "pre_tokens", "post_tokens", "attempt", "error_type", "success_compaction")

# Events the ledger reads; the rest (plugin_loaded, hook_*, assistant_response, …) are dropped.
_EVENTS_KEPT = {
    "user_prompt", "api_request", "api_error", "api_refusal", "tool_result", "compaction",
    "subagent_completed",
}

# query_source values that are not the conversation itself. Interactive turns report "main" and
# headless (`claude -p`, SDK) turns "sdk"; both are the session's own work.
SIDE_QUERY_SOURCES = ("subagent", "auxiliary", "plugin_model_complete", "plugin_model_classify")

_METRICS_KEPT = {
    "claude_code.cost.usage",
    "claude_code.token.usage",
    "claude_code.commit.count",
    "claude_code.pull_request.count",
    "claude_code.active_time.total",
    "claude_code.session.count",
}

_TEMPORALITY = {1: "delta", 2: "cumulative", "AGGREGATION_TEMPORALITY_DELTA": "delta",
                "AGGREGATION_TEMPORALITY_CUMULATIVE": "cumulative"}


def ensure_schema(store: TelemetryStore) -> None:
    if getattr(store, "_otel_schema_ready", False):
        return
    with store._lock:
        store._conn.executescript(_SCHEMA_SQL)
        store._conn.commit()
        store._otel_schema_ready = True


# -- OTLP JSON decoding ------------------------------------------------------------------


def _any_value(v: Any) -> Any:
    """Decode an OTLP AnyValue. int64 values arrive as JSON strings."""
    if not isinstance(v, dict):
        return v
    if "stringValue" in v:
        return v["stringValue"]
    if "intValue" in v:
        try:
            return int(v["intValue"])
        except (TypeError, ValueError):
            return None
    if "doubleValue" in v:
        try:
            return float(v["doubleValue"])
        except (TypeError, ValueError):
            return None
    if "boolValue" in v:
        return bool(v["boolValue"])
    if "arrayValue" in v:
        return [_any_value(x) for x in (v["arrayValue"] or {}).get("values", [])]
    if "kvlistValue" in v:
        return _attrs((v["kvlistValue"] or {}).get("values", []))
    return None


def _attrs(items: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kv in items or []:
        if isinstance(kv, dict) and isinstance(kv.get("key"), str):
            out[kv["key"]] = _any_value(kv.get("value"))
    return out


def _nanos_to_s(raw: Any) -> float | None:
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return None
    return n / 1e9 if n > 0 else None


def _iso_to_s(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def _int(v: Any) -> int | None:
    n = _num(v)
    return int(n) if n is not None else None


def _str(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v)
    return s[:300] if s else None


def parse_log_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten an ExportLogsServiceRequest into event rows (only Claude Code events)."""
    rows: list[dict[str, Any]] = []
    for rl in payload.get("resourceLogs") or []:
        res = _attrs((rl.get("resource") or {}).get("attributes"))
        for sl in rl.get("scopeLogs") or []:
            for rec in sl.get("logRecords") or []:
                a = {**res, **_attrs(rec.get("attributes"))}
                name = a.get("event.name")
                if not name:
                    body = _any_value(rec.get("body"))
                    name = body if isinstance(body, str) else None
                if not isinstance(name, str) or not name:
                    continue
                if name.startswith("claude_code."):
                    name = name[len("claude_code."):]
                if name not in _EVENTS_KEPT:
                    continue
                ts = (
                    _iso_to_s(a.get("event.timestamp"))
                    or _nanos_to_s(rec.get("timeUnixNano"))
                    or _nanos_to_s(rec.get("observedTimeUnixNano"))
                    or time.time()
                )
                cost = _num(a.get("cost_usd"))
                if cost is None and _num(a.get("cost_usd_micros")) is not None:
                    cost = _num(a.get("cost_usd_micros")) / 1e6
                rows.append(
                    {
                        "session_id": _str(a.get("session.id")),
                        "prompt_id": _str(a.get("prompt.id")),
                        "name": name[:80],
                        "ts": ts,
                        "seq": _int(a.get("event.sequence")),
                        "model": _str(a.get("model")),
                        "query_source": _str(a.get("query_source")),
                        "duration_ms": _num(a.get("duration_ms")),
                        "ttft_ms": _num(a.get("ttft_ms")),
                        "input_tokens": _int(a.get("input_tokens")),
                        "output_tokens": _int(a.get("output_tokens")),
                        "cache_read_tokens": _int(a.get("cache_read_tokens")),
                        "cache_creation_tokens": _int(a.get("cache_creation_tokens")),
                        "cost_usd": cost,
                        "status_code": _int(a.get("status_code")),
                        "tool_name": _str(a.get("tool_name")),
                        "tool_use_id": _str(a.get("tool_use_id")),
                        "success": _str(a.get("success")),
                        "mcp_server": _str(a.get("mcp_server.name")),
                        "mcp_tool": _str(a.get("mcp_tool.name")),
                        "delivery_mode": _str(a.get("delivery.mode")),
                        "extra_json": json.dumps({k: a[k] for k in _EXTRA_KEYS if k in a}),
                    }
                )
    return rows


def parse_metric_points(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten an ExportMetricsServiceRequest into data points for the metrics we use."""
    rows: list[dict[str, Any]] = []
    for rm in payload.get("resourceMetrics") or []:
        res = _attrs((rm.get("resource") or {}).get("attributes"))
        for sm in rm.get("scopeMetrics") or []:
            for metric in sm.get("metrics") or []:
                name = metric.get("name")
                if name not in _METRICS_KEPT:
                    continue
                body = metric.get("sum") or metric.get("gauge") or {}
                temporality = _TEMPORALITY.get(body.get("aggregationTemporality"), "delta")
                if "gauge" in metric:
                    temporality = "gauge"
                for dp in body.get("dataPoints") or []:
                    a = {**res, **_attrs(dp.get("attributes"))}
                    value = _num(dp.get("asDouble"))
                    if value is None:
                        value = _num(dp.get("asInt"))
                    end_ts = _nanos_to_s(dp.get("timeUnixNano"))
                    if value is None or end_ts is None:
                        continue
                    series = json.dumps(
                        [name, sorted((k, str(v)) for k, v in a.items() if k != "event.timestamp")]
                    )
                    rows.append(
                        {
                            "session_id": _str(a.get("session.id")),
                            "name": name,
                            "type_attr": _str(a.get("type")),
                            "model": _str(a.get("model")),
                            "raw_value": value,
                            "temporality": temporality,
                            "series_key": series,
                            "start_ts": _nanos_to_s(dp.get("startTimeUnixNano")),
                            "end_ts": end_ts,
                        }
                    )
    return rows


# -- Ingest ------------------------------------------------------------------------------


def ingest_logs(store: TelemetryStore, payload: dict[str, Any]) -> int:
    ensure_schema(store)
    rows = parse_log_records(payload)
    now = time.time()
    with store._lock:
        cur = store._conn.executemany(
            """
            INSERT OR IGNORE INTO client_otel_events (
                session_id, prompt_id, name, ts, seq, model, query_source, duration_ms, ttft_ms,
                input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens, cost_usd,
                status_code, tool_name, tool_use_id, success, mcp_server, mcp_tool,
                delivery_mode, extra_json, received_at
            ) VALUES (
                :session_id, :prompt_id, :name, :ts, :seq, :model, :query_source, :duration_ms,
                :ttft_ms, :input_tokens, :output_tokens, :cache_read_tokens,
                :cache_creation_tokens, :cost_usd, :status_code, :tool_name, :tool_use_id,
                :success, :mcp_server, :mcp_tool, :delivery_mode, :extra_json, :received_at
            )
            """,
            [{**r, "received_at": now} for r in rows],
        )
        store._conn.commit()
        return cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else len(rows)


def ingest_metrics(store: TelemetryStore, payload: dict[str, Any]) -> int:
    """Store points as increments. Delta points are stored as-is; cumulative points become the
    difference from the previous point of the same series (a reset starts a new series)."""
    ensure_schema(store)
    rows = parse_metric_points(payload)
    now = time.time()
    stored = 0
    with store._lock:
        for r in rows:
            value = r["raw_value"]
            if r["temporality"] == "cumulative":
                prev = store._conn.execute(
                    """
                    SELECT raw_value FROM client_otel_metrics
                    WHERE series_key = ? AND start_ts IS ? AND end_ts < ?
                    ORDER BY end_ts DESC LIMIT 1
                    """,
                    (r["series_key"], r["start_ts"], r["end_ts"]),
                ).fetchone()
                if prev is not None:
                    value = max(0.0, value - float(prev["raw_value"]))
            cur = store._conn.execute(
                """
                INSERT OR IGNORE INTO client_otel_metrics (
                    session_id, name, type_attr, model, value, raw_value, temporality,
                    series_key, start_ts, end_ts, received_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (r["session_id"], r["name"], r["type_attr"], r["model"], value, r["raw_value"],
                 r["temporality"], r["series_key"], r["start_ts"], r["end_ts"], now),
            )
            stored += cur.rowcount or 0
        store._conn.commit()
    return stored


# -- Queries for the ledger --------------------------------------------------------------


def session_rates(store: TelemetryStore, session_id: str, *, min_requests: int = 3) -> dict[str, Any] | None:
    """Measured cloud rates for one session, from its main-conversation API requests.

    r_out  = output tokens ÷ generation seconds (request duration minus time to first token)
    t_turn = median time to first token: per-request latency with generation removed
    Returns None when the session has fewer than `min_requests` usable requests.
    """
    ensure_schema(store)
    with store._lock:
        rows = store._conn.execute(
            """
            SELECT duration_ms, ttft_ms, output_tokens FROM client_otel_events
            WHERE session_id = ? AND name = 'api_request'
              AND (query_source IS NULL OR query_source NOT IN (?, ?, ?, ?))
              AND duration_ms IS NOT NULL AND ttft_ms IS NOT NULL
            """,
            (session_id, *SIDE_QUERY_SOURCES),
        ).fetchall()
    usable = [r for r in rows if r["duration_ms"] >= r["ttft_ms"] >= 0]
    if len(usable) < min_requests:
        return None
    gen_s = sum((r["duration_ms"] - r["ttft_ms"]) / 1000.0 for r in usable)
    out_tok = sum(int(r["output_tokens"] or 0) for r in usable)
    return {
        "requests": len(usable),
        "r_out_tps": (out_tok / gen_s) if gen_s > 0 else None,
        "t_turn_s": statistics.median(r["ttft_ms"] / 1000.0 for r in usable),
    }


def session_summaries(store: TelemetryStore, *, since: float | None = None) -> dict[str, dict[str, Any]]:
    """Per-session measured spend, busy time, outcomes and non-dollar counters."""
    ensure_schema(store)
    cutoff = since if since is not None else 0.0
    with store._lock:
        sessions = [
            r["session_id"]
            for r in store._conn.execute(
                """
                SELECT session_id, MIN(ts) AS first_ts FROM client_otel_events
                WHERE session_id IS NOT NULL GROUP BY session_id HAVING first_ts >= ?
                """,
                (cutoff,),
            ).fetchall()
        ]
        out: dict[str, dict[str, Any]] = {}
        for sid in sessions:
            ev = store._conn.execute(
                "SELECT * FROM client_otel_events WHERE session_id = ? ORDER BY ts, seq",
                (sid,),
            ).fetchall()
            mets = store._conn.execute(
                """
                SELECT name, type_attr, SUM(value) AS total FROM client_otel_metrics
                WHERE session_id = ? GROUP BY name, type_attr
                """,
                (sid,),
            ).fetchall()
            out[sid] = _summarize_session(ev, mets)
    return out


def _summarize_session(events: list[Any], metrics: list[Any]) -> dict[str, Any]:
    api = [e for e in events if e["name"] == "api_request"]
    cost = sum(float(e["cost_usd"] or 0.0) for e in api)
    tokens = {
        "input": sum(int(e["input_tokens"] or 0) for e in api),
        "output": sum(int(e["output_tokens"] or 0) for e in api),
        "cache_read": sum(int(e["cache_read_tokens"] or 0) for e in api),
        "cache_creation": sum(int(e["cache_creation_tokens"] or 0) for e in api),
    }
    # Agent-busy seconds: each (non mid-turn) prompt to the last event of its turn.
    prompt_start: dict[str, float] = {}
    prompt_end: dict[str, float] = {}
    for e in events:
        pid = e["prompt_id"]
        if not pid:
            continue
        if e["name"] == "user_prompt" and not e["delivery_mode"]:
            prompt_start[pid] = min(prompt_start.get(pid, e["ts"]), e["ts"])
        elif e["name"] in {"api_request", "api_error", "tool_result", "api_refusal"}:
            prompt_end[pid] = max(prompt_end.get(pid, e["ts"]), e["ts"])
    busy = sum(max(0.0, prompt_end[p] - s) for p, s in prompt_start.items() if p in prompt_end)

    def metric(name: str, type_attr: str | None = None) -> float:
        return sum(float(m["total"] or 0.0) for m in metrics
                   if m["name"] == name and (type_attr is None or m["type_attr"] == type_attr))

    return {
        "first_ts": events[0]["ts"] if events else None,
        "last_ts": events[-1]["ts"] if events else None,
        "prompts": len(prompt_start),
        "api_requests": len(api),
        "cost_usd": round(cost, 6),
        "tokens": tokens,
        "busy_seconds": round(busy, 3),
        "commits": int(metric("claude_code.commit.count")),
        "pull_requests": int(metric("claude_code.pull_request.count")),
        "active_seconds_user": round(metric("claude_code.active_time.total", "user"), 1),
        "active_seconds_cli": round(metric("claude_code.active_time.total", "cli"), 1),
        "compactions": sum(1 for e in events if e["name"] == "compaction"),
        "rate_limit_errors": sum(1 for e in events if e["name"] == "api_error" and e["status_code"] == 429),
        "api_errors": sum(1 for e in events if e["name"] == "api_error"),
        "mcp_subcortex_cost_usd": round(
            sum(float(e["cost_usd"] or 0.0) for e in api if (e["mcp_server"] or "") == "subcortex"), 6
        ),
    }


# -- Receiver ----------------------------------------------------------------------------


class OTLPReceiver:
    """Loopback OTLP/HTTP JSON receiver writing into the subcortex telemetry database."""

    def __init__(self, store: TelemetryStore, host: str = DEFAULT_OTEL_HOST, port: int = DEFAULT_OTEL_PORT) -> None:
        self.store = store
        ensure_schema(store)
        receiver = self

        class Handler(http.server.BaseHTTPRequestHandler):
            server_version = "subcortex-otlp"

            def _reply(self, code: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0].rstrip("/")
                if path not in {"/v1/logs", "/v1/metrics", "/v1/traces"}:
                    self._reply(404, {"error": "not found"})
                    return
                ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if ctype != "application/json":
                    self._reply(415, {"error": "subcortex accepts OTLP http/json only; set "
                                               "OTEL_EXPORTER_OTLP_PROTOCOL=http/json"})
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = -1
                if length < 0 or length > MAX_BODY_BYTES:
                    self._reply(413, {"error": "body too large"})
                    return
                raw = self.rfile.read(length)
                try:
                    if (self.headers.get("Content-Encoding") or "").lower() == "gzip":
                        raw = gzip.decompress(raw)
                    payload = json.loads(raw.decode("utf-8")) if raw else {}
                except (OSError, ValueError) as exc:
                    self._reply(400, {"error": f"invalid payload: {exc}"})
                    return
                try:
                    if path == "/v1/logs":
                        receiver.store_count("logs", ingest_logs(receiver.store, payload))
                    elif path == "/v1/metrics":
                        receiver.store_count("metrics", ingest_metrics(receiver.store, payload))
                except Exception as exc:  # pragma: no cover - keep the exporter healthy
                    logger.exception("OTLP ingest failed")
                    self._reply(500, {"error": str(exc)})
                    return
                self._reply(200, {})

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("otlp %s", format % args)

        self._httpd = http.server.ThreadingHTTPServer((host, port), Handler)
        self.counts = {"logs": 0, "metrics": 0}
        self._count_lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    def store_count(self, kind: str, n: int) -> None:
        with self._count_lock:
            self.counts[kind] += n

    def start_background(self) -> int:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def claude_code_env(host: str = DEFAULT_OTEL_HOST, port: int = DEFAULT_OTEL_PORT) -> dict[str, str]:
    """Claude Code settings.json `env` block that exports to this receiver."""
    return {
        "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
        "OTEL_METRICS_EXPORTER": "otlp",
        "OTEL_LOGS_EXPORTER": "otlp",
        "OTEL_EXPORTER_OTLP_PROTOCOL": "http/json",
        "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT": f"http://{host}:{port}/v1/metrics",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT": f"http://{host}:{port}/v1/logs",
        "OTEL_METRIC_EXPORT_INTERVAL": "10000",
        # Real MCP server/tool names on cost attribution, instead of "custom"/"mcp_tool".
        # subcortex stores only those names, never the tool parameters this also enables.
        "OTEL_LOG_TOOL_DETAILS": "1",
    }
