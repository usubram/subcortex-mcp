"""Tests for the Phase 0 outcome ledger, client-session linking and Claude Code hooks."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from subcortex.client_session import (
    ClientSessionLink,
    handle_post_tool_use,
    handle_session_start,
    run_hook,
)
from subcortex.config import SubcortexConfig, load_config
from subcortex.ledger import build_ledger_report, span_jaccard, wilson_lower_bound
from subcortex.mcp_server import MCPProtocolHandler
from subcortex.models import DelegationRecord, DelegationSkipRecord
from subcortex.service import SubcortexService
from subcortex.telemetry import TelemetryStore
from tests.test_backends import _MockOllamaServer

FRIGATE = "/home/u/work/frigate"
T0 = 1_797_358_314.0


def _record(
    *,
    session_id: str,
    created_at: float,
    task_tag: str | None,
    files: list[str],
    specs: list[str] | None = None,
    prompt_tokens: int = 1600,
    completion_tokens: int = 300,
    bytes_read: int = 6000,
    bytes_returned: int = 1300,
    latency_ms: float = 7000.0,
    instruction_chars: int = 150,
    status: str = "ok",
) -> DelegationRecord:
    return DelegationRecord(
        session_id=session_id,
        timestamp="2026-12-14T00:00:00+00:00",
        created_at=created_at,
        backend_type="ollama",
        backend_url="http://localhost:11434",
        model="qwen2.5-coder:7b",
        task_tag=task_tag,
        status=status,
        error_type=None if status == "ok" else "backend_error",
        error_message=None,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tokens_estimated=False,
        bytes_read_locally=bytes_read,
        bytes_returned_to_cloud=bytes_returned,
        files_count=len(files),
        files=files,
        ttft_ms=None,
        total_latency_ms=latency_ms,
        load_duration_ms=None,
        tokens_per_sec=None,
        cold_start=False,
        reference_model="claude-sonnet-4-6",
        estimated_cost_usd=0.0,
        instruction_chars=instruction_chars,
        file_specs=specs or [],
    )


def _config(db: Path, **overrides: object) -> SubcortexConfig:
    cfg = SubcortexConfig(db_path=db, reference_model="claude-sonnet-5-5")
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _by_id(report: dict) -> dict[int, dict]:
    return {r["call_id"]: r for r in report["calls"]}


class PureHelperTests(unittest.TestCase):
    def test_span_jaccard_is_line_aware(self) -> None:
        self.assertEqual(span_jaccard(["/a.py"], ["/a.py"]), 1.0)
        self.assertEqual(span_jaccard(["/a.py:1-180"], ["/a.py:181-322"]), 0.0)
        self.assertEqual(span_jaccard(["/a.py:1-180"], ["/a.py:181-EOF"]), 0.0)
        self.assertEqual(span_jaccard(["/a.py"], ["/a.py:50-60"]), 1.0)
        self.assertAlmostEqual(span_jaccard(["/a.py:1-100"], ["/a.py:51-150"]), 50 / 150)
        self.assertEqual(span_jaccard(["/a.py"], ["/b.py"]), 0.0)
        self.assertEqual(span_jaccard(["/a.py", "/b.py"], ["/a.py"]), 0.5)

    def test_gate_estimate_errs_high_on_code(self) -> None:
        from subcortex.backends.base import conservative_prompt_tokens, estimate_prompt_tokens

        # Measured live: 22,000 bytes of telemetry.py with line numbers was 7,766 Qwen2.5-Coder
        # prompt tokens; the 4-chars-per-token estimate said 6,414 and let it through.
        source = Path(__file__).resolve().parents[1] / "src" / "subcortex" / "telemetry" / "analytics.py"
        msgs = [{"role": "user", "content": source.read_text(encoding="utf-8")[:22000]}]
        self.assertGreater(conservative_prompt_tokens(msgs), estimate_prompt_tokens(msgs) * 1.4)
        self.assertGreaterEqual(conservative_prompt_tokens(msgs), 22000 / 3.0)

    def test_wilson_lower_bound(self) -> None:
        self.assertIsNone(wilson_lower_bound(0, 0))
        self.assertAlmostEqual(wilson_lower_bound(3, 8), 0.1368, places=3)
        self.assertLess(wilson_lower_bound(20, 20), 1.0)

    def test_pricing_longest_prefix_wins(self) -> None:
        cfg = SubcortexConfig()
        _, p = cfg.resolve_pricing("claude-opus-5-5-20261201")
        self.assertEqual((p.input_per_1m, p.output_per_1m), (4.0, 20.0))
        _, p = cfg.resolve_pricing("claude-opus-4-6")
        self.assertEqual((p.input_per_1m, p.output_per_1m), (5.0, 25.0))
        _, p = cfg.resolve_pricing("claude-haiku-5-5")
        self.assertEqual((p.input_per_1m, p.output_per_1m), (0.10, 0.50))

    def test_ledger_config_from_env(self) -> None:
        cfg = load_config(
            env={
                "SUBCORTEX_CONFIG_DIR": "/nonexistent",
                "SUBCORTEX_ENGINEER_COST_PER_HOUR": "120",
                "SUBCORTEX_HARDWARE_COST_MODE": "amortized",
                "SUBCORTEX_RETRY_PATH_JACCARD": "0.7",
            }
        )
        self.assertEqual(cfg.engineer_cost_per_hour, 120.0)
        self.assertEqual(cfg.hardware_cost_mode, "amortized")
        self.assertEqual(cfg.retry_path_jaccard, 0.7)


class V01RegressionTests(unittest.TestCase):
    """The proposal's first regression test: v0.1's eight calls through the new ledger."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        self.store = TelemetryStore(self.db)
        add = self.store.record_call
        s1, s2, s3 = "sess-smoke", "sess-summary", "sess-scout"
        add(_record(session_id=s1, created_at=T0 - 38000, task_tag="smoke_test",
                    files=["/w/README.md", "/w/pyproject.toml"], bytes_read=8929,
                    bytes_returned=1174, completion_tokens=256, latency_ms=8062))
        # Call #2: summary 3x larger than the file it summarized.
        add(_record(session_id=s2, created_at=T0 - 38200, task_tag="file_summary",
                    files=[f"{FRIGATE}/ha_view.py"], bytes_read=6469, bytes_returned=19856,
                    completion_tokens=4436, latency_ms=65244, instruction_chars=169))
        add(_record(session_id=s2, created_at=T0 - 38100, task_tag="file_summary",
                    files=[f"{FRIGATE}/settings_dialog.py"], bytes_read=9855,
                    bytes_returned=4303, completion_tokens=1087, latency_ms=16537))
        # Session 3: five scout calls over slices of three files.
        add(_record(session_id=s3, created_at=T0, task_tag="scout",
                    files=[f"{FRIGATE}/event_stream.py"], specs=[f"{FRIGATE}/event_stream.py:1-180"],
                    bytes_read=6479, bytes_returned=10, completion_tokens=5, latency_ms=596))
        add(_record(session_id=s3, created_at=T0 + 1, task_tag="scout",
                    files=[f"{FRIGATE}/mpv_player.py"], specs=[f"{FRIGATE}/mpv_player.py:1-180"],
                    bytes_read=6734, bytes_returned=1322, latency_ms=5172))
        add(_record(session_id=s3, created_at=T0 + 16, task_tag="scout",
                    files=[f"{FRIGATE}/event_stream.py"], specs=[f"{FRIGATE}/event_stream.py:181-322"],
                    bytes_read=5437, bytes_returned=1837, latency_ms=7448))
        add(_record(session_id=s3, created_at=T0 + 23, task_tag="scout",
                    files=[f"{FRIGATE}/mpv_player.py"], specs=[f"{FRIGATE}/mpv_player.py:181-330"],
                    bytes_read=5533, bytes_returned=1977, latency_ms=6897))
        add(_record(session_id=s3, created_at=T0 + 30, task_tag="scout",
                    files=[f"{FRIGATE}/settings_dialog.py"], specs=[f"{FRIGATE}/settings_dialog.py:1-222"],
                    bytes_read=9855, bytes_returned=1262, latency_ms=7018))
        self.store.record_skip(DelegationSkipRecord(
            session_id=s3, timestamp="", created_at=T0 + 1012, reason_code="prior_low_quality",
            task_tag="scout", candidate_files=["ha_view.py", "video_view.py"],
        ))
        self.cfg = _config(self.db)
        self.report = build_ledger_report(self.store, self.cfg, window="all", now=T0 + 2000)
        self.calls = _by_id(self.report)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_call2_goes_negative_as_bloat(self) -> None:
        c2 = self.calls[2]
        self.assertEqual(c2["s"], 1)
        self.assertTrue(c2["context_bloat"])
        self.assertLess(c2["usd"]["B1"]["N"], 0.0)

    def test_call4_is_degenerate_failure(self) -> None:
        self.assertEqual(self.calls[4]["s"], 0)
        self.assertEqual(self.calls[4]["failed_by"], "degenerate:tiny_completion")

    def test_disjoint_slices_are_not_retries(self) -> None:
        for cid in (4, 5, 6, 7, 8):
            self.assertIsNone(self.calls[cid]["retry_of"])
        self.assertFalse(str(self.calls[5]["failed_by"]).startswith("retried_by"))

    def test_scout_calls_score_minus_overhead(self) -> None:
        c_eng = self.cfg.engineer_cost_per_hour / 3600.0
        for cid in (4, 5, 6, 7, 8):
            row = self.calls[cid]
            self.assertEqual(row["s"], 0, cid)
            b1 = row["usd"]["B1"]
            self.assertAlmostEqual(b1["N"], -b1["O"], places=6)
            self.assertAlmostEqual(b1["theta_h1"], -c_eng * row["seconds"]["W_blk"], places=5)
        # #8's file is not named in the skip; it fails through the task-class fallback, not a tag-only retry.
        self.assertEqual(self.calls[8]["failed_by"], "escalated_by_skip:1")

    def test_failure_never_shows_savings(self) -> None:
        for row in self.report["calls"]:
            if row["s"] == 0:
                self.assertLessEqual(row["usd"]["B1"]["N"], 0.0)
                self.assertLessEqual(row["usd"]["B2"]["N"], 0.0)
                self.assertLessEqual(row["usd"]["B1"]["theta_h1"], 0.0)

    def test_legacy_rows_are_labelled(self) -> None:
        prov = self.report["coverage"]["provenance"]
        self.assertEqual(prov["W_blk"], {"legacy": 8})
        self.assertEqual(prov["W_cf"], {"assumed": 8})
        self.assertEqual(self.report["coverage"]["linked_to_client_session"], 0)

    def test_totals_and_grouping(self) -> None:
        t = self.report["totals"]
        self.assertEqual((t["calls"], t["successes"]), (8, 3))
        grouped = build_ledger_report(self.store, self.cfg, window="all", by="task_class", now=T0 + 2000)
        keys = {g["key"]: g for g in grouped["groups"]}
        self.assertEqual(keys["scout"]["successes"], 0)
        self.assertEqual(keys["file_summary"]["calls"], 2)


class RetryAndDisplacementTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        self.store = TelemetryStore(self.db)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_overlapping_retry_supersedes_earlier_call(self) -> None:
        a = self.store.record_call(_record(session_id="s", created_at=T0, task_tag="audit", files=["/r/a.py"]))
        b = self.store.record_call(_record(session_id="s", created_at=T0 + 60, task_tag="audit", files=["/r/a.py"]))
        c = self.store.record_call(_record(session_id="s", created_at=T0 + 120, task_tag="other", files=["/r/a.py"]))
        calls = _by_id(build_ledger_report(self.store, _config(self.db), now=T0 + 200))
        self.assertEqual(calls[a]["failed_by"], f"retried_by:{b}")
        self.assertEqual(calls[b]["retry_of"], a)
        self.assertEqual(calls[b]["s"], 1)
        self.assertIsNone(calls[c]["retry_of"])  # different task class

    def test_retry_outside_window_does_not_count(self) -> None:
        a = self.store.record_call(_record(session_id="s", created_at=T0, task_tag="audit", files=["/r/a.py"]))
        self.store.record_call(_record(session_id="s", created_at=T0 + 4000, task_tag="audit", files=["/r/a.py"]))
        calls = _by_id(build_ledger_report(self.store, _config(self.db), now=T0 + 5000))
        self.assertEqual(calls[a]["s"], 1)

    def test_preflight_context_overflow_excluded_from_failures_and_wcf_includes_output_tps(self) -> None:
        err = _record(session_id="s", created_at=T0, task_tag="summary", status="error", files=["/r/big.py"])
        err.error_type = "context_overflow"
        err.total_latency_ms = 0.0
        err.bytes_returned_to_cloud = 0
        self.store.record_call(err)

        ok = _record(session_id="s", created_at=T0 + 5, task_tag="summary", status="ok", files=["/r/part1.py"])
        ok.bytes_read_locally = 14_000
        ok.bytes_returned_to_cloud = 2_100  # A = 2100 / 3.5 = 600 tokens -> 600 / 60 tps = 10s + 3s = 13s W_cf
        ok.total_latency_ms = 12_000.0
        self.store.record_call(ok)

        rep = build_ledger_report(self.store, _config(self.db), now=T0 + 60)
        self.assertEqual(rep["totals"]["calls"], 1)
        self.assertEqual(rep["totals"]["successes"], 1)
        self.assertEqual(rep["coverage"]["preflight_refusals"], 1)
        self.assertAlmostEqual(rep["calls"][0]["seconds"]["W_cf"], 13.0, places=2)
        self.assertGreater(rep["totals"]["B1"]["theta_h1"], 0.0)

    def test_native_read_removes_credit_for_that_file(self) -> None:
        rec = _record(session_id="srv", created_at=T0, task_tag="audit", files=["/r/a.py", "/r/b.py"])
        rec.file_bytes = {"/r/a.py": 3500, "/r/b.py": 7000}
        cid = self.store.record_call(rec)
        self.store.record_tool_io(
            server_session_id="srv", client_session_id="cc-1", client_session_via="hook",
            tool_name="run_local_llm", status="ok", accepted_at=T0, returned_at=T0 + 4,
            blocked_seconds=4.0, args_bytes=350, result_bytes=700, call_id=cid,
        )
        self.store.record_native_read(client_session_id="cc-1", path="/r/b.py", tool_name="Read")
        row = _by_id(build_ledger_report(self.store, _config(self.db), now=T0 + 10))[cid]
        self.assertTrue(row["linked_to_client_session"])
        self.assertEqual(row["natively_read_files"], ["/r/b.py"])
        self.assertAlmostEqual(row["tokens"]["R"], 1000.0)  # only a.py, at 3.5 B/token
        self.assertAlmostEqual(row["tokens"]["S"], 100.0)
        self.assertAlmostEqual(row["tokens"]["L"], 200.0)
        self.assertEqual(row["seconds"]["W_blk"], 4.0)
        self.assertEqual(row["provenance"]["R"], "measured")
        self.assertEqual(row["provenance"]["W_blk"], "measured")
        # G = 1000 · $2/MTok; O = 100 · $10/MTok + 200 · $2/MTok
        self.assertAlmostEqual(row["usd"]["B1"]["G"], 0.002)
        self.assertAlmostEqual(row["usd"]["B1"]["O"], 0.0014)
        self.assertAlmostEqual(row["usd"]["B1"]["N"], 0.0006)

    def test_amortized_hardware_and_energy(self) -> None:
        cid = self.store.record_call(_record(session_id="s", created_at=T0, task_tag="a", files=["/r/a.py"],
                                             latency_ms=10_000))
        cfg = _config(self.db, hardware_cost_mode="amortized", hardware_monthly_usd=100.0,
                      gpu_watts=150.0, electricity_usd_per_kwh=0.40)
        row = _by_id(build_ledger_report(self.store, cfg, now=T0 + 10))[cid]
        # The only busy seconds this month are this call's, so it carries the full $100.
        energy = 150.0 * 10 / 3_600_000 * 0.40
        self.assertAlmostEqual(row["usd"]["local_cost"], 100.0 + energy, places=6)
        self.assertEqual(row["provenance"]["g"], "allocated")
        self.assertEqual(row["provenance"]["e"], "assumed")


class ClientSessionHookTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = TelemetryStore(Path(self._tmp.name) / "t.db")
        self.env = {"CLAUDE_PID": str(os.getpid())}

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_hook_links_server_and_follows_clear(self) -> None:
        link = ClientSessionLink(env=self.env)
        self.assertEqual(link.resolve(self.store), (None, None))
        self.assertTrue(handle_session_start({"session_id": "cc-1", "source": "startup"}, self.store, self.env))
        self.assertEqual(link.resolve(self.store), ("cc-1", "hook"))
        handle_session_start({"session_id": "cc-2", "source": "clear"}, self.store, self.env)
        self.assertEqual(link.resolve(self.store), ("cc-2", "hook"))

    def test_env_fallback(self) -> None:
        link = ClientSessionLink(env={"CLAUDE_PID": "999999999", "CLAUDE_CODE_SESSION_ID": "cc-env"})
        self.assertEqual(link.resolve(self.store), ("cc-env", "env"))

    def test_post_tool_use_records_only_reads(self) -> None:
        self.assertFalse(handle_post_tool_use({"session_id": "cc", "tool_name": "Edit",
                                               "tool_input": {"file_path": "/x.py"}}, self.store))
        self.assertTrue(handle_post_tool_use({"session_id": "cc", "tool_name": "Read", "cwd": "/repo",
                                              "tool_input": {"file_path": "src/x.py"}}, self.store))
        rows = self.store.fetch_ledger_rows()["native_reads"]
        self.assertEqual([r["path"] for r in rows], [os.path.realpath("/repo/src/x.py")])

    def test_compactions_counted_per_session(self) -> None:
        handle_session_start({"session_id": "cc-1", "source": "startup"}, self.store, self.env)
        handle_session_start({"session_id": "cc-1", "source": "compact"}, self.store, self.env)
        cid = self.store.record_call(_record(session_id="srv", created_at=T0, task_tag="a", files=["/r/a.py"]))
        self.store.record_tool_io(
            server_session_id="srv", client_session_id="cc-1", client_session_via="hook",
            tool_name="run_local_llm", status="ok", accepted_at=T0, returned_at=T0 + 1,
            blocked_seconds=1.0, args_bytes=10, result_bytes=10, call_id=cid,
        )
        report = build_ledger_report(self.store, _config(Path(self._tmp.name) / "t.db"), window="session")
        self.assertEqual(report["scope"]["session"], "cc-1")
        self.assertEqual(report["sessions"][0]["compactions"], 1)

    def test_run_hook_is_silent_and_never_fails(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            code = run_hook("session-start", lambda: self.store, stdin=io.StringIO("not json"))
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue(), "")


class NumCtxEndToEndTests(unittest.TestCase):
    """The window the pre-flight gate budgets against is the window Ollama runs at."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        (self.tmp / "app.log").write_text("INFO ok\nERROR boom\n", encoding="utf-8")
        self.ollama = _MockOllamaServer()

    def tearDown(self) -> None:
        self.ollama.close()
        self._tmp.cleanup()

    def _service(self, **env: str) -> SubcortexService:
        cfg = load_config(env={
            "SUBCORTEX_CONFIG_DIR": str(self.tmp / "cfg"),
            "SUBCORTEX_BACKEND_URL": self.ollama.url,
            "SUBCORTEX_BACKEND_TYPE": "ollama",
            "SUBCORTEX_DB_PATH": str(self.tmp / "t.db"),
            "SUBCORTEX_ALLOWED_DIRS": str(self.tmp),
            **env,
        })
        return SubcortexService(cfg)

    def _run(self, service: SubcortexService) -> dict:
        return service.delegate(
            instruction="Count ERROR lines.",
            model="qwen2.5-coder:7b",
            file_paths=[str(self.tmp / "app.log")],
        )

    def test_live_window_is_sent_when_nothing_configured(self) -> None:
        service = self._service()
        payload = self._run(service)
        self.assertEqual(payload["usage"]["num_ctx"], 32768)
        self.assertEqual(payload["usage"]["num_ctx_source"], "live_ps")
        self.assertEqual(self.ollama.last_chat_payload["options"]["num_ctx"], 32768)
        row = service.telemetry.fetch_ledger_rows()["calls"][0]
        self.assertEqual((row["num_ctx"], row["num_ctx_source"]), (32768, "live_ps"))
        service.close()

    def test_configured_window_is_sent_and_budgeted(self) -> None:
        service = self._service(SUBCORTEX_DEFAULT_NUM_CTX="16384")
        payload = self._run(service)
        self.assertEqual(payload["usage"]["num_ctx"], 16384)
        self.assertEqual(self.ollama.last_chat_payload["options"]["num_ctx"], 16384)
        service.close()


class ProtocolBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        (self.tmp / "app.log").write_text("INFO ok\nERROR boom\n", encoding="utf-8")
        self.ollama = _MockOllamaServer()

    def tearDown(self) -> None:
        self.ollama.close()
        self._tmp.cleanup()

    def test_tool_call_records_exact_io_linked_to_call(self) -> None:
        cfg = load_config(env={
            "SUBCORTEX_CONFIG_DIR": str(self.tmp / "cfg"),
            "SUBCORTEX_BACKEND_URL": self.ollama.url,
            "SUBCORTEX_BACKEND_TYPE": "ollama",
            "SUBCORTEX_DB_PATH": str(self.tmp / "t.db"),
            "SUBCORTEX_ALLOWED_DIRS": str(self.tmp),
        })
        service = SubcortexService(cfg)
        service._client_link = ClientSessionLink(env={"CLAUDE_CODE_SESSION_ID": "cc-e2e"})
        handler = MCPProtocolHandler(service)
        arguments = {"instruction": "Count ERROR lines.", "refs": [str(self.tmp / "app.log")],
                     "task_class": "log_triage"}
        response, _ = handler.handle_payload({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "ask", "arguments": arguments},
        })
        text = response["result"]["content"][0]["text"]
        self.assertFalse(response["result"]["isError"], text)
        io_rows = service.telemetry.fetch_ledger_rows()["tool_io"]
        self.assertEqual(len(io_rows), 1)
        row = io_rows[0]
        self.assertEqual(row["call_id"], service.last_call_id)
        self.assertEqual(row["client_session_id"], "cc-e2e")
        self.assertEqual(row["client_session_via"], "env")
        self.assertEqual(row["result_bytes"], len(text.encode("utf-8")))
        self.assertEqual(row["args_bytes"], len(json.dumps(arguments, separators=(",", ":")).encode()))
        self.assertGreater(row["blocked_seconds"], 0.0)

        report = service.get_outcome_ledger(window="all")
        call = report["calls"][0]
        self.assertTrue(call["linked_to_client_session"])
        self.assertEqual(call["provenance"]["S"], "estimated")
        self.assertEqual(call["provenance"]["W_blk"], "measured")
        service.close()


if __name__ == "__main__":
    unittest.main()
