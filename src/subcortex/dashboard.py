"""Local analytics dashboard HTTP server and JSON/CSV API handlers (zero external deps)."""

from __future__ import annotations

import csv
import http.server
import io
import json
import logging
import threading
import urllib.parse
from pathlib import Path
from typing import Any

from subcortex import __version__
from subcortex.metrics import render_prometheus_metrics
from subcortex.service import SubcortexService

logger = logging.getLogger("subcortex.dashboard")

_STATIC_DIR = Path(__file__).resolve().parent / "static"

_CSV_FIELDS = (
    "id",
    "timestamp",
    "session_id",
    "backend_type",
    "model",
    "task_tag",
    "status",
    "is_rework",
    "rework_reason",
    "cold_start",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "files_count",
    "bytes_read_locally",
    "bytes_returned_to_cloud",
    "net_bytes_saved_from_cloud",
    "context_compression_ratio",
    "context_bloat",
    "degenerate_output",
    "degenerate_reason",
    "cache_ttl_risk",
    "ttft_ms",
    "load_duration_ms",
    "total_latency_ms",
    "tokens_per_sec",
    "reference_model",
    "estimated_cost_usd",
    "cloud_reingestion_cost_usd",
    "net_cost_avoided_usd",
    "output_format",
    "error_type",
    "error_message",
    "instruction_preview",
)


def _read_static(filename: str) -> bytes:
    path = _STATIC_DIR / filename
    return path.read_bytes()


def _first_param(qs: dict[str, list[str]], key: str, default: str | None = None) -> str | None:
    vals = qs.get(key)
    if not vals:
        return default
    val = vals[0].strip()
    return val if val != "" else default


def _bool_param(qs: dict[str, list[str]], key: str) -> bool:
    val = (_first_param(qs, key) or "").lower()
    return val in {"1", "true", "yes", "on"}


def _int_param(qs: dict[str, list[str]], key: str, default: int) -> int:
    raw = _first_param(qs, key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _json_response(
    status: int,
    payload: Any,
    *,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, str, bytes, dict[str, str]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Cache-Control": "no-store"}
    if extra_headers:
        headers.update(extra_headers)
    return status, "application/json; charset=utf-8", body, headers


def _render_csv(items: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(_CSV_FIELDS), extrasaction="ignore")
    writer.writeheader()
    for row in items:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


def handle_dashboard_get(
    service: SubcortexService,
    path: str,
    query_string: str,
    *,
    allow_root: bool = False,
) -> tuple[int, str, bytes, dict[str, str]] | None:
    """Handle GET requests for the analytics web UI and /api/* routes.

    Returns `(status, content_type, body_bytes, extra_headers)` or `None` if unhandled.
    """
    clean_path = path.rstrip("/") or "/"

    # Static UI assets
    if clean_path == "/dashboard" or (allow_root and clean_path == "/"):
        return (
            200,
            "text/html; charset=utf-8",
            _read_static("dashboard.html"),
            {"Cache-Control": "no-cache"},
        )
    if clean_path in {"/dashboard/dashboard.css", "/static/dashboard.css"}:
        return (
            200,
            "text/css; charset=utf-8",
            _read_static("dashboard.css"),
            {"Cache-Control": "no-cache"},
        )
    if clean_path in {"/dashboard/dashboard.js", "/static/dashboard.js"}:
        return (
            200,
            "application/javascript; charset=utf-8",
            _read_static("dashboard.js"),
            {"Cache-Control": "no-cache"},
        )

    qs = urllib.parse.parse_qs(query_string, keep_blank_values=False)

    if clean_path == "/api/analytics":
        period = _first_param(qs, "period", "7d") or "7d"
        try:
            payload = service.get_dashboard_analytics(
                period=period,
                session_id=_first_param(qs, "session_id"),
                model=_first_param(qs, "model"),
                task_tag=_first_param(qs, "task_tag"),
                status=_first_param(qs, "status"),
                rework_only=_bool_param(qs, "rework_only"),
                bucket=_first_param(qs, "bucket"),
            )
        except ValueError as exc:
            return _json_response(400, {"error": str(exc)})
        return _json_response(200, payload)

    if clean_path == "/api/calls":
        period = _first_param(qs, "period", "7d") or "7d"
        try:
            payload = service.telemetry.list_calls(
                period=period,
                session_id=_first_param(qs, "session_id"),
                model=_first_param(qs, "model"),
                task_tag=_first_param(qs, "task_tag"),
                status=_first_param(qs, "status"),
                rework_only=_bool_param(qs, "rework_only"),
                search=_first_param(qs, "q"),
                limit=_int_param(qs, "limit", 50),
                offset=_int_param(qs, "offset", 0),
            )
        except ValueError as exc:
            return _json_response(400, {"error": str(exc)})
        return _json_response(200, payload)

    if clean_path.startswith("/api/calls/"):
        raw_id = clean_path[len("/api/calls/") :]
        try:
            call_id = int(raw_id)
        except ValueError:
            return _json_response(400, {"error": f"Invalid call id: {raw_id}"})
        detail = service.telemetry.get_call_detail(call_id)
        if detail is None:
            return _json_response(404, {"error": f"Call #{call_id} not found"})
        return _json_response(200, detail)

    if clean_path == "/api/capabilities":
        caps = service.inventory()
        return _json_response(200, caps)

    if clean_path == "/api/ledger":
        from subcortex.ledger import GROUP_BY, WINDOW_SECONDS, build_ledger_report

        raw_window = _first_param(qs, "window") or _first_param(qs, "period") or "7d"
        if raw_window not in WINDOW_SECONDS:
            return _json_response(400, {"error": f"Invalid window: {raw_window}"})
        by = _first_param(qs, "by")
        if by is not None and by not in GROUP_BY:
            return _json_response(400, {"error": f"Invalid group by: {by}"})
        session_id = _first_param(qs, "session_id")
        include_calls = _bool_param(qs, "include_calls")
        report = build_ledger_report(
            service.telemetry,
            service.config,
            window=raw_window,
            by=by,
            client_session_id=session_id,
            include_calls=include_calls,
        )
        report["holdout_rate"] = service.config.holdout_rate
        return _json_response(200, report)

    if clean_path == "/api/outcomes":
        from subcortex.ledger import WINDOW_SECONDS
        from subcortex.outcomes import MIN_SESSIONS_PER_ARM, build_outcomes_report

        raw_window = _first_param(qs, "window") or _first_param(qs, "period") or "30d"
        if raw_window not in WINDOW_SECONDS:
            return _json_response(400, {"error": f"Invalid window: {raw_window}"})
        outcome = _first_param(qs, "outcome", "commits") or "commits"
        if outcome not in {"commits", "commits_and_prs"}:
            return _json_response(400, {"error": f"Invalid outcome: {outcome}"})
        report = build_outcomes_report(
            service.telemetry,
            service.config,
            window=raw_window,
            outcome=outcome,
        )
        report["holdout_rate"] = service.config.holdout_rate
        report["min_sessions_per_arm"] = MIN_SESSIONS_PER_ARM
        return _json_response(200, report)

    if clean_path == "/api/export.csv":
        period = _first_param(qs, "period", "all") or "all"
        try:
            calls = service.telemetry.list_calls(
                period=period,
                session_id=_first_param(qs, "session_id"),
                model=_first_param(qs, "model"),
                task_tag=_first_param(qs, "task_tag"),
                status=_first_param(qs, "status"),
                rework_only=_bool_param(qs, "rework_only"),
                search=_first_param(qs, "q"),
                limit=5000,
                offset=0,
            )
        except ValueError as exc:
            return _json_response(400, {"error": str(exc)})
        csv_bytes = _render_csv(calls["items"])
        return (
            200,
            "text/csv; charset=utf-8",
            csv_bytes,
            {
                "Content-Disposition": 'attachment; filename="subcortex-telemetry.csv"',
                "Cache-Control": "no-store",
            },
        )

    if clean_path == "/api/export.json":
        period = _first_param(qs, "period", "all") or "all"
        try:
            analytics = service.get_dashboard_analytics(
                period=period,
                session_id=_first_param(qs, "session_id"),
                model=_first_param(qs, "model"),
                task_tag=_first_param(qs, "task_tag"),
                status=_first_param(qs, "status"),
                rework_only=_bool_param(qs, "rework_only"),
            )
            calls = service.telemetry.list_calls(
                period=period,
                session_id=_first_param(qs, "session_id"),
                model=_first_param(qs, "model"),
                task_tag=_first_param(qs, "task_tag"),
                status=_first_param(qs, "status"),
                rework_only=_bool_param(qs, "rework_only"),
                search=_first_param(qs, "q"),
                limit=5000,
                offset=0,
            )
            from subcortex.ledger import WINDOW_SECONDS, build_ledger_report
            from subcortex.outcomes import build_outcomes_report

            ledger_win = period if period in WINDOW_SECONDS else "all"
            ledger = build_ledger_report(
                service.telemetry,
                service.config,
                window=ledger_win,
                by="task_class",
                client_session_id=_first_param(qs, "session_id"),
            )
            outcomes = build_outcomes_report(
                service.telemetry,
                service.config,
                window=ledger_win,
            )
        except ValueError as exc:
            return _json_response(400, {"error": str(exc)})
        export_payload = {
            "analytics": analytics,
            "ledger": ledger,
            "outcomes": outcomes,
            "calls": calls["items"],
            "total_calls_matching": calls["total"],
        }
        return _json_response(
            200,
            export_payload,
            extra_headers={
                "Content-Disposition": 'attachment; filename="subcortex-telemetry.json"'
            },
        )

    return None


def _is_origin_allowed(origin: str | None, allowed_origins: list[str]) -> bool:
    if not origin:
        return True
    if "*" in allowed_origins:
        return True
    if origin in allowed_origins:
        return True
    try:
        parsed = urllib.parse.urlparse(origin)
        host = (parsed.hostname or "").lower()
    except ValueError:
        return False
    return host in {"localhost", "127.0.0.1", "::1"}


class DashboardServer:
    """Standalone HTTP server serving the subcortex analytics web UI and read-only APIs."""

    def __init__(
        self,
        service: SubcortexService,
        *,
        host: str = "127.0.0.1",
        port: int = 8766,
    ) -> None:
        self.service = service
        self.host = host
        self.port = port
        self._httpd: http.server.ThreadingHTTPServer | None = None

    def _build_httpd(self) -> http.server.ThreadingHTTPServer:
        parent = self

        class _DashboardRequestHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _send(
                self,
                status: int,
                content_type: str,
                body: bytes,
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                origin = self.headers.get("Origin")
                if not _is_origin_allowed(origin, parent.service.config.allowed_origins):
                    self._send(
                        403,
                        "application/json; charset=utf-8",
                        json.dumps({"error": "Origin not allowed"}).encode("utf-8"),
                    )
                    return

                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path == "/health":
                    self._send(
                        200,
                        "application/json; charset=utf-8",
                        json.dumps(
                            {
                                "status": "ok",
                                "service": "subcortex-dashboard",
                                "version": __version__,
                                "db_path": str(parent.service.config.db_path),
                            }
                        ).encode("utf-8"),
                    )
                    return

                if parsed.path == "/metrics" and parent.service.config.metrics_enabled:
                    body = render_prometheus_metrics(parent.service.telemetry).encode("utf-8")
                    self._send(200, "text/plain; version=0.0.4; charset=utf-8", body)
                    return

                handled = handle_dashboard_get(
                    parent.service,
                    parsed.path,
                    parsed.query,
                    allow_root=True,
                )
                if handled is not None:
                    status, ctype, body, headers = handled
                    self._send(status, ctype, body, headers)
                    return

                self._send(
                    404,
                    "application/json; charset=utf-8",
                    json.dumps({"error": "Not found"}).encode("utf-8"),
                )

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("Dashboard HTTP %s - " + format, self.address_string(), *args)

        server = http.server.ThreadingHTTPServer((self.host, self.port), _DashboardRequestHandler)
        server.daemon_threads = True
        return server

    def start_background(self) -> int:
        """Start the dashboard server in a daemon thread and return its bound port."""
        self._httpd = self._build_httpd()
        bound_port = int(self._httpd.server_address[1])
        thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="subcortex-dashboard",
            daemon=True,
        )
        thread.start()
        return bound_port

    def serve_forever(self) -> None:
        self._httpd = self._build_httpd()
        bound_port = int(self._httpd.server_address[1])
        logger.info("subcortex analytics dashboard listening on http://%s:%d", self.host, bound_port)
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
