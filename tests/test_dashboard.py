"""Tests for dashboard analytics queries, schema migration, HTTP UI, and export APIs."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from subcortex.config import load_config
from subcortex.dashboard import DashboardServer
from subcortex.mcp_server import StreamableHTTPMCPServer
from subcortex.models import DelegationRecord, MCPToolEvent
from subcortex.service import SubcortexService
from subcortex.telemetry import TelemetryStore
from tests.test_backends import _MockOllamaServer


def _record(
    *,
    session_id: str = "sess-a",
    created_at: float,
    model: str = "qwen2.5-coder:7b",
    task_tag: str | None = "log_triage",
    status: str = "ok",
    prompt_tokens: int = 2000,
    completion_tokens: int = 300,
    bytes_read_locally: int = 8000,
    bytes_returned_to_cloud: int = 800,
    files: list[str] | None = None,
    ttft_ms: float | None = 110.0,
    total_latency_ms: float = 850.0,
    load_duration_ms: float | None = 15.0,
    tokens_per_sec: float | None = 68.0,
    cold_start: bool = False,
    estimated_cost_usd: float = 0.0105,
    is_rework: bool = False,
    rework_reason: str | None = None,
    instruction_preview: str | None = "Summarize errors in app.log",
    output_format: str | None = "json",
) -> DelegationRecord:
    f_list = files or []
    return DelegationRecord(
        session_id=session_id,
        timestamp="2026-12-14T15:30:00+00:00",
        created_at=created_at,
        backend_type="ollama",
        backend_url="http://localhost:11434",
        model=model,
        task_tag=task_tag,
        status=status,
        error_type=None if status == "ok" else "timeout",
        error_message=None if status == "ok" else "Inference timed out after 120s",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tokens_estimated=False,
        bytes_read_locally=bytes_read_locally,
        bytes_returned_to_cloud=bytes_returned_to_cloud,
        files_count=len(f_list),
        files=f_list,
        ttft_ms=ttft_ms,
        total_latency_ms=total_latency_ms,
        load_duration_ms=load_duration_ms,
        tokens_per_sec=tokens_per_sec,
        cold_start=cold_start,
        reference_model="claude-sonnet-4-6",
        estimated_cost_usd=estimated_cost_usd,
        is_rework=is_rework,
        rework_reason=rework_reason,
        instruction_chars=len(instruction_preview or ""),
        instruction_preview=instruction_preview,
        output_format=output_format,
    )


class DashboardAnalyticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db_path = self.tmp_path / "telemetry.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_schema_migration_from_legacy_db(self) -> None:
        """An older telemetry.db without instruction_* columns or mcp_tool_events migrates cleanly."""
        conn = sqlite3.connect(str(self.db_path))
        conn.executescript(
            """
            CREATE TABLE delegation_calls (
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
                is_rework INTEGER NOT NULL DEFAULT 0,
                rework_reason TEXT
            );
            INSERT INTO delegation_calls (
                session_id, timestamp, created_at, backend_type, backend_url, model,
                task_tag, status, reference_model, estimated_cost_usd
            ) VALUES (
                'legacy-sess', '2026-12-10T10:00:00+00:00', 1796896800.0,
                'ollama', 'http://localhost:11434', 'qwen2.5-coder:7b',
                'legacy_tag', 'ok', 'claude-sonnet-4-6', 0.012
            );
            """
        )
        conn.commit()
        conn.close()

        with TelemetryStore(self.db_path) as store:
            analytics = store.get_dashboard_analytics(period="all")
            self.assertEqual(analytics["summary"]["total_calls"], 1)
            self.assertAlmostEqual(analytics["summary"]["net_cost_avoided_usd"], 0.012, places=5)

            # New writes with new columns and tool events succeed
            call_id = store.record_call(
                _record(created_at=time.time(), instruction_preview="After migration")
            )
            self.assertGreater(call_id, 1)
            detail = store.get_call_detail(call_id)
            self.assertIsNotNone(detail)
            assert detail is not None
            self.assertEqual(detail["instruction_preview"], "After migration")

    def test_dashboard_analytics_net_roi_percentiles_heatmap_and_inspector(self) -> None:
        now = 1_797_300_000.0
        with TelemetryStore(self.db_path) as store:
            id1 = store.record_call(
                _record(
                    session_id="sess-1",
                    created_at=now - 7200,
                    model="qwen2.5-coder:7b",
                    task_tag="log_triage",
                    cold_start=True,
                    ttft_ms=900.0,
                    total_latency_ms=2200.0,
                    load_duration_ms=700.0,
                    tokens_per_sec=55.0,
                    files=["/repo/app.log"],
                    bytes_read_locally=10000,
                    bytes_returned_to_cloud=1000,
                    estimated_cost_usd=0.02,
                    instruction_preview="Triage app.log errors",
                )
            )
            id2 = store.record_call(
                _record(
                    session_id="sess-1",
                    created_at=now - 7100,
                    model="qwen2.5-coder:7b",
                    task_tag="log_triage",
                    cold_start=False,
                    ttft_ms=120.0,
                    total_latency_ms=800.0,
                    tokens_per_sec=75.0,
                    files=["/repo/app.log"],
                    bytes_read_locally=10000,
                    bytes_returned_to_cloud=1000,
                    estimated_cost_usd=0.015,
                    is_rework=True,
                    rework_reason="same_task_tag_and_overlapping_files",
                    instruction_preview="Retry triage app.log with stricter JSON",
                )
            )
            store.record_call(
                _record(
                    session_id="sess-2",
                    created_at=now - 1800,
                    model="llama3.2:3b",
                    task_tag="extraction",
                    status="timeout",
                    ttft_ms=None,
                    total_latency_ms=120000.0,
                    tokens_per_sec=None,
                    bytes_read_locally=4000,
                    bytes_returned_to_cloud=0,
                    estimated_cost_usd=0.0,
                    instruction_preview="Extract JSON fields from invoice",
                )
            )
            store.record_tool_event(
                MCPToolEvent(
                    session_id="sess-1",
                    timestamp="2026-12-14T15:00:00+00:00",
                    created_at=now - 7300,
                    tool_name="get_local_capabilities",
                    status="ok",
                    latency_ms=42.5,
                )
            )
            store.record_tool_event(
                MCPToolEvent(
                    session_id="sess-1",
                    timestamp="2026-12-14T15:01:00+00:00",
                    created_at=now - 7200,
                    tool_name="run_local_llm",
                    status="ok",
                    latency_ms=2200.0,
                )
            )

            data = store.get_dashboard_analytics(period="24h", now=now)
            s = data["summary"]
            self.assertEqual(s["total_calls"], 3)
            self.assertEqual(s["successful_calls"], 2)
            self.assertEqual(s["timeout_calls"], 1)
            self.assertEqual(s["rework_calls"], 1)
            self.assertEqual(s["first_pass_ok_calls"], 1)
            self.assertAlmostEqual(s["gross_cost_avoided_usd"], 0.035, places=5)
            # Each OK call returned 300 completion tokens -> 300/1M * $3 = $0.0009 cloud re-ingestion (x2 = $0.0018)
            self.assertAlmostEqual(s["cloud_reingestion_cost_usd"], 0.0018, places=6)
            self.assertAlmostEqual(s["net_cost_avoided_usd"], 0.0182, places=5)
            self.assertAlmostEqual(s["rework_cost_usd"], 0.015, places=5)
            self.assertAlmostEqual(s["warm_avg_ttft_ms"], 120.0, places=1)
            self.assertAlmostEqual(s["cold_avg_ttft_ms"], 900.0, places=1)
            self.assertAlmostEqual(s["wasted_latency_ms"], 120800.0, places=1)
            self.assertEqual(s["unique_sessions"], 2)

            # Heatmap is 7x24 and sums to total_calls
            self.assertEqual(len(data["activity_heatmap"]), 7)
            self.assertEqual(len(data["activity_heatmap"][0]), 24)
            heat_total = sum(cell["calls"] for row in data["activity_heatmap"] for cell in row)
            self.assertEqual(heat_total, 3)

            # Timeseries buckets present and sum to total_calls
            self.assertGreaterEqual(len(data["timeseries"]), 24)
            ts_total = sum(b["calls"] for b in data["timeseries"])
            self.assertEqual(ts_total, 3)

            # Diagnostics & tool invocations
            self.assertEqual(data["by_rework_reason"][0]["reason"], "same_task_tag_and_overlapping_files")
            self.assertEqual(data["by_error_type"][0]["error_type"], "timeout")
            tool_names = {t["tool_name"] for t in data["tool_invocations"]}
            self.assertEqual(tool_names, {"get_local_capabilities", "run_local_llm"})

            # Search & filter in list_calls
            search_res = store.list_calls(period="24h", search="invoice", now=now)
            self.assertEqual(search_res["total"], 1)
            self.assertEqual(search_res["items"][0]["task_tag"], "extraction")

            rework_res = store.list_calls(period="24h", rework_only=True, now=now)
            self.assertEqual(rework_res["total"], 1)
            self.assertEqual(rework_res["items"][0]["id"], id2)

            # Call detail includes session neighbors
            detail = store.get_call_detail(id2)
            self.assertIsNotNone(detail)
            assert detail is not None
            self.assertEqual(len(detail["session_neighbors"]), 2)
            self.assertEqual([n["id"] for n in detail["session_neighbors"]], [id1, id2])
            self.assertTrue(detail["session_neighbors"][1]["is_current"])

    def test_standalone_dashboard_server_and_exports(self) -> None:
        ollama = _MockOllamaServer()
        workspace = self.tmp_path / "ws"
        workspace.mkdir()
        (workspace / "sample.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

        cfg = load_config(
            env={
                "SUBCORTEX_BACKEND_URL": ollama.url,
                "SUBCORTEX_BACKEND_TYPE": "ollama",
                "SUBCORTEX_DB_PATH": str(self.db_path),
                "SUBCORTEX_ALLOWED_DIRS": str(workspace),
            }
        )
        service = SubcortexService(cfg)
        service.delegate(
            instruction="Explain sample.py in JSON",
            file_paths=["sample.py"],
            output_format="json",
            task_tag="code_summary",
        )
        service.record_tool_event(
            tool_name="run_local_llm", status="ok", latency_ms=500.0
        )

        server = DashboardServer(service, host="127.0.0.1", port=0)
        port = server.start_background()
        base = f"http://127.0.0.1:{port}"
        try:
            # HTML UI on /
            with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/html", resp.headers.get("Content-Type", ""))
                html = resp.read().decode("utf-8")
                self.assertIn("subcortex", html)
                self.assertIn("/dashboard/dashboard.js", html)

            # Static CSS & JS
            with urllib.request.urlopen(f"{base}/dashboard/dashboard.css", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/css", resp.headers.get("Content-Type", ""))
            with urllib.request.urlopen(f"{base}/dashboard/dashboard.js", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("javascript", resp.headers.get("Content-Type", ""))

            # /api/analytics
            with urllib.request.urlopen(f"{base}/api/analytics?period=all", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                analytics = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(analytics["summary"]["total_calls"], 1)
                self.assertIn("pricing_table", analytics)
                self.assertEqual(analytics["by_task_tag"][0]["task_tag"], "code_summary")

            # /api/calls and /api/calls/<id>
            with urllib.request.urlopen(f"{base}/api/calls?period=all", timeout=5) as resp:
                calls = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(calls["total"], 1)
                call_id = calls["items"][0]["id"]
                self.assertEqual(calls["items"][0]["output_format"], "json")
                self.assertIn("Explain sample.py", calls["items"][0]["instruction_preview"])

            with urllib.request.urlopen(f"{base}/api/calls/{call_id}", timeout=5) as resp:
                detail = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(detail["id"], call_id)
                self.assertEqual(detail["files_count"], 1)

            # /api/capabilities
            with urllib.request.urlopen(f"{base}/api/capabilities", timeout=5) as resp:
                caps = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(caps["backend"]["reachable"])

            # /api/export.csv
            with urllib.request.urlopen(f"{base}/api/export.csv?period=all", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/csv", resp.headers.get("Content-Type", ""))
                rows = list(csv.DictReader(io.StringIO(resp.read().decode("utf-8"))))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["task_tag"], "code_summary")

            # /api/ledger
            with urllib.request.urlopen(f"{base}/api/ledger?window=all&by=task_class", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                ledger = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(ledger["totals"]["calls"], 1)
                self.assertIn("B1", ledger["totals"])
                self.assertIn("B2", ledger["totals"])
                self.assertEqual(ledger["groups"][0]["key"], "code_summary")

            # /api/outcomes
            with urllib.request.urlopen(f"{base}/api/outcomes?window=30d", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                outcomes = json.loads(resp.read().decode("utf-8"))
                self.assertIn("arms", outcomes)
                self.assertIn("comparison", outcomes)
                self.assertIn("holdout_rate", outcomes)

            # /api/export.json
            with urllib.request.urlopen(f"{base}/api/export.json?period=all", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                exported = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(exported["total_calls_matching"], 1)
                self.assertEqual(len(exported["calls"]), 1)
                self.assertIn("ledger", exported)
                self.assertIn("outcomes", exported)

            # Disallowed Origin -> 403
            bad_req = urllib.request.Request(
                f"{base}/api/analytics",
                headers={"Origin": "https://evil.example.com"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=5)
            try:
                self.assertEqual(ctx.exception.code, 403)
            finally:
                ctx.exception.close()

            # Non-existent call -> 404
            with self.assertRaises(urllib.error.HTTPError) as ctx404:
                urllib.request.urlopen(f"{base}/api/calls/99999", timeout=5)
            try:
                self.assertEqual(ctx404.exception.code, 404)
            finally:
                ctx404.exception.close()
        finally:
            server.stop()
            service.close()
            ollama.close()

    def test_streamable_http_server_exposes_dashboard_routes(self) -> None:
        ollama = _MockOllamaServer()
        cfg = load_config(
            env={
                "SUBCORTEX_BACKEND_URL": ollama.url,
                "SUBCORTEX_BACKEND_TYPE": "ollama",
                "SUBCORTEX_DB_PATH": str(self.db_path),
            }
        )
        service = SubcortexService(cfg)
        server = StreamableHTTPMCPServer(service, host="127.0.0.1", port=0)
        port = server.start_background()
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/dashboard", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/html", resp.headers.get("Content-Type", ""))

            with urllib.request.urlopen(f"{base}/api/analytics?period=7d", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["summary"]["total_calls"], 0)
        finally:
            server.stop()
            service.close()
            ollama.close()


if __name__ == "__main__":
    unittest.main()
