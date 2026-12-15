"""Tests for SQLite telemetry persistence, rework heuristics, ROI stats, and Prometheus metrics."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from subcortex.metrics import render_prometheus_metrics
from subcortex.models import DelegationRecord, DelegationSkipRecord
from subcortex.telemetry import TelemetryStore


def _make_record(
    *,
    session_id: str = "sess-1",
    created_at: float | None = None,
    model: str = "qwen2.5-coder:7b",
    task_tag: str | None = "log_triage",
    status: str = "ok",
    prompt_tokens: int = 1000,
    completion_tokens: int = 200,
    bytes_read_locally: int = 4000,
    bytes_returned_to_cloud: int = 500,
    files: list[str] | None = None,
    ttft_ms: float | None = 120.0,
    total_latency_ms: float = 900.0,
    tokens_per_sec: float | None = 65.0,
    cold_start: bool = False,
    estimated_cost_usd: float = 0.006,
    is_rework: bool = False,
    rework_reason: str | None = None,
) -> DelegationRecord:
    ts = created_at if created_at is not None else time.time()
    file_list = files or []
    return DelegationRecord(
        session_id=session_id,
        timestamp="2026-12-14T22:00:00+00:00",
        created_at=ts,
        backend_type="ollama",
        backend_url="http://localhost:11434",
        model=model,
        task_tag=task_tag,
        status=status,
        error_type=None if status == "ok" else "timeout",
        error_message=None if status == "ok" else "Timed out",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tokens_estimated=False,
        bytes_read_locally=bytes_read_locally,
        bytes_returned_to_cloud=bytes_returned_to_cloud,
        files_count=len(file_list),
        files=file_list,
        ttft_ms=ttft_ms,
        total_latency_ms=total_latency_ms,
        load_duration_ms=1500.0 if cold_start else 20.0,
        tokens_per_sec=tokens_per_sec,
        cold_start=cold_start,
        reference_model="claude-sonnet-4-6",
        estimated_cost_usd=estimated_cost_usd,
        is_rework=is_rework,
        rework_reason=rework_reason,
    )


class TelemetryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "telemetry.db"
        self.store = TelemetryStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_rework_detection_heuristics(self) -> None:
        now = 1_700_000_000.0
        self.store.record_call(
            _make_record(
                session_id="s1",
                created_at=now - 30,
                task_tag="log_triage",
                files=["/repo/app.log"],
            )
        )

        # Overlapping file + same task_tag -> rework
        is_rw, reason = self.store.detect_rework(
            session_id="s1",
            task_tag="log_triage",
            files=["/repo/app.log", "/repo/other.log"],
            window_seconds=300,
            now=now,
        )
        self.assertTrue(is_rw)
        self.assertEqual(reason, "same_task_tag_and_overlapping_files")

        # Outside lookback window -> NOT rework
        is_rw_old, _ = self.store.detect_rework(
            session_id="s1",
            task_tag="log_triage",
            files=["/repo/app.log"],
            window_seconds=300,
            now=now + 600,
        )
        self.assertFalse(is_rw_old)

        # Retry after error with same tag -> rework
        self.store.record_call(
            _make_record(
                session_id="s2",
                created_at=now - 10,
                task_tag="boilerplate",
                status="timeout",
                files=[],
            )
        )
        is_rw_err, reason_err = self.store.detect_rework(
            session_id="s2",
            task_tag="boilerplate",
            files=[],
            window_seconds=300,
            now=now,
        )
        self.assertTrue(is_rw_err)
        self.assertEqual(reason_err, "retry_after_error_same_task_tag")

    def test_stats_breakdowns_and_rolling_performance(self) -> None:
        now = time.time()
        self.store.record_call(
            _make_record(
                session_id="s1",
                created_at=now - 60,
                model="qwen2.5-coder:7b",
                task_tag="log_triage",
                cold_start=True,
                ttft_ms=800.0,
                tokens_per_sec=50.0,
                estimated_cost_usd=0.01,
            )
        )
        self.store.record_call(
            _make_record(
                session_id="s1",
                created_at=now - 30,
                model="qwen2.5-coder:7b",
                task_tag="extraction",
                cold_start=False,
                ttft_ms=100.0,
                tokens_per_sec=70.0,
                estimated_cost_usd=0.02,
                is_rework=True,
                rework_reason="repeated_same_files",
            )
        )
        self.store.record_call(
            _make_record(
                session_id="s-old",
                created_at=now - 3 * 86400,
                model="llama3.2:3b",
                task_tag=None,
                status="timeout",
                ttft_ms=None,
                tokens_per_sec=None,
                estimated_cost_usd=0.0,
            )
        )

        # Daily should include only the 2 recent calls
        daily = self.store.get_stats(period="daily", now=now)
        self.assertEqual(daily["summary"]["total_calls"], 2)
        self.assertEqual(daily["summary"]["rework_calls"], 1)
        self.assertAlmostEqual(daily["summary"]["estimated_cloud_cost_avoided_usd"], 0.03, places=5)
        self.assertEqual(len(daily["by_model"]), 1)
        self.assertEqual(len(daily["by_task_tag"]), 2)

        # Weekly should include all 3 calls
        weekly = self.store.get_stats(period="weekly", now=now)
        self.assertEqual(weekly["summary"]["total_calls"], 3)
        self.assertEqual(weekly["summary"]["timeout_calls"], 1)
        self.assertEqual(len(weekly["by_model"]), 2)

        # Rolling performance differentiates warm vs cold TTFT
        perf = self.store.get_rolling_model_performance(window=10)
        qwen_perf = perf["qwen2.5-coder:7b"]
        self.assertEqual(qwen_perf.sample_count, 2)
        self.assertAlmostEqual(qwen_perf.avg_tokens_per_sec or 0.0, 60.0)
        self.assertAlmostEqual(qwen_perf.avg_cold_ttft_ms or 0.0, 800.0)
        self.assertAlmostEqual(qwen_perf.avg_warm_ttft_ms or 0.0, 100.0)

        # Prometheus metrics exposition
        prom = render_prometheus_metrics(self.store)
        self.assertIn("subcortex_delegation_calls_total", prom)
        self.assertIn("subcortex_estimated_cost_avoided_usd_total", prom)
        self.assertIn("subcortex_cloud_reingestion_cost_usd_total", prom)
        self.assertIn("subcortex_model_rolling_tokens_per_sec", prom)
        self.assertIn('model="qwen2.5-coder:7b"', prom)

    def test_net_roi_bloat_verdict_cache_ttl_and_skips(self) -> None:
        now = 1_797_320_000.0
        # Reproduce Call #2 (ha_view.py): 6,469B read locally -> 19,856B returned (4,436 completion tokens)
        self.store.record_call(
            _make_record(
                session_id="s-bloat",
                created_at=now - 60,
                task_tag="file_summary",
                prompt_tokens=1655,
                completion_tokens=4436,
                bytes_read_locally=6469,
                bytes_returned_to_cloud=19856,
                files=["/repo/ha_view.py"],
                total_latency_ms=195_000.0,  # >180s -> cache_ttl_risk
                estimated_cost_usd=0.071505,
            )
        )
        # Generation tag expanding a small spec into a test draft should NOT be flagged as context_bloat
        self.store.record_call(
            _make_record(
                session_id="s-bloat",
                created_at=now - 30,
                task_tag="test_draft",
                prompt_tokens=500,
                completion_tokens=800,
                bytes_read_locally=2000,
                bytes_returned_to_cloud=3200,
                files=["/repo/spec.py"],
                total_latency_ms=12_000.0,
                estimated_cost_usd=0.0135,
            )
        )
        self.store.record_skip(
            DelegationSkipRecord(
                session_id="s-bloat",
                timestamp="2026-12-15T07:36:00+00:00",
                created_at=now - 10,
                reason_code="direct_edit_faster",
                task_tag="refactor",
                candidate_files=["/repo/small.py"],
                note="20-line file already in context",
            )
        )

        stats = self.store.get_stats(period="daily", now=now)
        by_tag = {t["task_tag"]: t for t in stats["by_task_tag"]}

        # file_summary must be graded context_bloat, NOT high_roi, and subtract cloud re-ingestion
        fs = by_tag["file_summary"]
        self.assertEqual(fs["verdict"], "context_bloat")
        self.assertEqual(fs["bloat_calls"], 1)
        expected_reing = (4436 / 1_000_000.0) * 3.0
        self.assertAlmostEqual(fs["cloud_reingestion_cost_usd"], expected_reing, places=6)
        self.assertAlmostEqual(fs["net_cloud_cost_avoided_usd"], 0.071505 - expected_reing, places=6)

        # test_draft is a generation workload, not flagged as bloat
        td = by_tag["test_draft"]
        self.assertEqual(td["bloat_calls"], 0)
        self.assertEqual(td["verdict"], "high_roi")

        # Summary reflects bloat, cache_ttl_risk, negative net bytes, and skips
        self.assertEqual(stats["summary"]["bloat_calls"], 1)
        self.assertEqual(stats["summary"]["cache_ttl_risk_calls"], 1)
        self.assertLess(stats["summary"]["net_bytes_saved_from_cloud"], 0)
        self.assertEqual(stats["summary"]["total_skips"], 1)
        self.assertEqual(stats["skips"]["by_reason"][0]["reason_code"], "direct_edit_faster")

        # Prometheus exports skips counter
        prom = render_prometheus_metrics(self.store)
        self.assertIn('subcortex_delegation_skips_total{reason_code="direct_edit_faster"} 1', prom)

    def test_rework_line_range_awareness_and_context_overflow_exclusion(self) -> None:
        now = 1_797_320_000.0
        rec1 = _make_record(
            session_id="s-slice",
            created_at=now - 20,
            task_tag="scout",
            files=["/repo/big.py"],
        )
        rec1.file_specs = ["/repo/big.py:1-150"]
        self.store.record_call(rec1)

        # Non-overlapping slice on the same file -> NOT rework
        is_rw, reason = self.store.detect_rework(
            session_id="s-slice",
            task_tag="scout",
            files=["/repo/big.py"],
            file_specs=["/repo/big.py:151-300"],
            window_seconds=300,
            now=now,
        )
        self.assertFalse(is_rw)
        self.assertIsNone(reason)

        # Overlapping slice on the same file -> rework
        is_rw2, reason2 = self.store.detect_rework(
            session_id="s-slice",
            task_tag="scout",
            files=["/repo/big.py"],
            file_specs=["/repo/big.py:100-200"],
            window_seconds=300,
            now=now,
        )
        self.assertTrue(is_rw2)
        self.assertEqual(reason2, "same_task_tag_and_overlapping_files")

        # Pre-flight context_overflow error followed by sliced retry -> NOT rework
        err_rec = _make_record(
            session_id="s-overflow",
            created_at=now - 5,
            task_tag="scout",
            status="error",
            files=["/repo/huge.py"],
            estimated_cost_usd=0.0,
        )
        err_rec.error_type = "context_overflow"
        err_rec.file_specs = ["/repo/huge.py"]
        self.store.record_call(err_rec)

        is_rw3, _ = self.store.detect_rework(
            session_id="s-overflow",
            task_tag="scout",
            files=["/repo/huge.py"],
            file_specs=["/repo/huge.py:1-120"],
            window_seconds=300,
            now=now,
        )
        self.assertFalse(is_rw3)


if __name__ == "__main__":
    unittest.main()
