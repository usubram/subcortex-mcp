"""Tests for Claude Code OTLP ingest, measured rates, session outcomes and the holdout."""

from __future__ import annotations

import gzip
import json
import math
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from subcortex.client_session import ClientSessionLink
from subcortex.client_telemetry import (
    OTLPReceiver,
    ingest_logs,
    ingest_metrics,
    parse_log_records,
    session_rates,
    session_summaries,
)
from subcortex.config import SubcortexConfig, load_config
from subcortex.holdout import HOLDOUT, TREATMENT, UNLINKED, arm_for
from subcortex.ledger import build_ledger_report
from subcortex.models import SubcortexError
from subcortex.outcomes import build_outcomes_report, required_sessions_per_arm
from subcortex.service import SubcortexService
from subcortex.telemetry import TelemetryStore
from tests.test_backends import _MockOllamaServer
from tests.test_ledger import T0, _record

SID = "0dfb079a-ddaa-4559-ae11-21b6d09f1123"


def _kv(key: str, value: object) -> dict:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}  # int64 → JSON string
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": str(value)}}


def _event(name: str, ts: float, seq: int, session: str = SID, **attrs: object) -> dict:
    iso = __import__("datetime").datetime.fromtimestamp(ts, tz=__import__("datetime").timezone.utc)
    base = {"event.name": name, "event.timestamp": iso.isoformat().replace("+00:00", "Z"),
            "event.sequence": seq, "session.id": session}
    return {
        "timeUnixNano": str(int(ts * 1e9)),
        "body": {"stringValue": f"claude_code.{name}"},
        "attributes": [_kv(k, v) for k, v in {**base, **attrs}.items()],
    }


def _logs(*records: dict) -> dict:
    return {"resourceLogs": [{
        "resource": {"attributes": [_kv("service.name", "claude-code")]},
        "scopeLogs": [{"scope": {"name": "com.anthropic.claude_code.events"}, "logRecords": list(records)}],
    }]}


def _metric(name: str, value: float, start: float, end: float, *, temporality: int = 1,
            session: str = SID, **attrs: object) -> dict:
    return {"resourceMetrics": [{
        "resource": {"attributes": [_kv("service.name", "claude-code")]},
        "scopeMetrics": [{"metrics": [{
            "name": name,
            "sum": {
                "aggregationTemporality": temporality,
                "isMonotonic": True,
                "dataPoints": [{
                    "attributes": [_kv("session.id", session), *[_kv(k, v) for k, v in attrs.items()]],
                    "startTimeUnixNano": str(int(start * 1e9)),
                    "timeUnixNano": str(int(end * 1e9)),
                    "asDouble": value,
                }],
            },
        }]}],
    }]}


def _turn(prompt: str, start: float, seq: int, *, session: str = SID, requests: int = 1,
          duration_ms: float = 4000.0, ttft_ms: float = 1000.0, output_tokens: int = 180,
          cost: float = 0.01, source: str = "main") -> list[dict]:
    recs = [_event("user_prompt", start, seq, session, **{"prompt.id": prompt, "prompt_length": 40})]
    t = start
    for i in range(requests):
        t += duration_ms / 1000.0
        recs.append(_event("api_request", t, seq + 1 + i, session, **{
            "prompt.id": prompt, "model": "claude-sonnet-5-5", "query_source": source,
            "duration_ms": duration_ms, "ttft_ms": ttft_ms, "input_tokens": 50,
            "output_tokens": output_tokens, "cache_read_tokens": 9000, "cost_usd": cost,
        }))
    return recs


class OTLPParseAndIngestTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = TelemetryStore(Path(self._tmp.name) / "t.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_keeps_ledger_events_drops_noise_and_content(self) -> None:
        rows = parse_log_records(_logs(
            _event("plugin_loaded", T0, 0),
            _event("user_prompt", T0 + 1, 1, **{"prompt.id": "p1", "prompt": "secret prompt text"}),
            _event("api_request", T0 + 3, 2, **{"prompt.id": "p1", "cost_usd_micros": 2428,
                                                "duration_ms": 712, "ttft_ms": 710}),
            _event("tool_result", T0 + 4, 3, **{"tool_name": "Bash", "tool_parameters": '{"bash_command":"rm x"}',
                                                "success": "true", "duration_ms": 30}),
        ))
        self.assertEqual([r["name"] for r in rows], ["user_prompt", "api_request", "tool_result"])
        self.assertAlmostEqual(rows[1]["cost_usd"], 0.002428)
        self.assertEqual(rows[1]["seq"], 2)
        self.assertEqual(rows[0]["prompt_id"], "p1")
        stored = json.dumps(rows)
        self.assertNotIn("secret prompt text", stored)
        self.assertNotIn("bash_command", stored)

    def test_resend_is_deduplicated(self) -> None:
        payload = _logs(*_turn("p1", T0, 0))
        ingest_logs(self.store, payload)
        ingest_logs(self.store, payload)
        with self.store._lock:
            n = self.store._conn.execute("SELECT COUNT(*) FROM client_otel_events").fetchone()[0]
        self.assertEqual(n, 2)

    def test_cumulative_metrics_become_increments(self) -> None:
        ingest_metrics(self.store, _metric("claude_code.commit.count", 1, T0, T0 + 10, temporality=2))
        ingest_metrics(self.store, _metric("claude_code.commit.count", 3, T0, T0 + 20, temporality=2))
        ingest_metrics(self.store, _metric("claude_code.commit.count", 3, T0, T0 + 20, temporality=2))  # resend
        ingest_metrics(self.store, _metric("claude_code.pull_request.count", 1, T0, T0 + 20))  # delta
        s = session_summaries(self.store)
        self.assertEqual(s, {})  # metrics alone do not make a session; events do
        ingest_logs(self.store, _logs(*_turn("p1", T0, 0)))
        s = session_summaries(self.store)[SID]
        self.assertEqual((s["commits"], s["pull_requests"]), (3, 1))


class MeasuredRatesAndSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        self.store = TelemetryStore(self.db)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_rates_need_three_requests_and_skip_side_sources(self) -> None:
        ingest_logs(self.store, _logs(*_turn("p1", T0, 0, requests=2)))
        self.assertIsNone(session_rates(self.store, SID))
        ingest_logs(self.store, _logs(
            *_turn("p2", T0 + 100, 10, requests=1, duration_ms=5000, ttft_ms=2000, source="sdk"),
            *_turn("p3", T0 + 200, 20, requests=1, duration_ms=90000, ttft_ms=60000, source="subagent"),
        ))
        r = session_rates(self.store, SID)
        self.assertEqual(r["requests"], 3)
        self.assertAlmostEqual(r["t_turn_s"], 1.0)  # median of 1.0, 1.0, 2.0
        self.assertAlmostEqual(r["r_out_tps"], 540 / 9.0)  # 3 × 180 tokens over 3 + 3 + 3 s

    def test_session_summary_busy_time_outcomes_and_errors(self) -> None:
        ingest_logs(self.store, _logs(
            *_turn("p1", T0, 0, requests=2),                       # busy 8 s
            _event("user_prompt", T0 + 5, 9, **{"prompt.id": "p1", "delivery.mode": "mid_turn"}),
            *_turn("p2", T0 + 60, 10, requests=1),                 # busy 4 s
            _event("api_error", T0 + 70, 20, **{"prompt.id": "p2", "status_code": 429}),
            _event("compaction", T0 + 80, 21, **{"trigger": "auto", "pre_tokens": 150000}),
        ))
        ingest_metrics(self.store, _metric("claude_code.commit.count", 2, T0, T0 + 90))
        s = session_summaries(self.store)[SID]
        self.assertAlmostEqual(s["busy_seconds"], 8.0 + 10.0)  # p2 ends at its api_error, 10 s in
        self.assertEqual(s["prompts"], 2)
        self.assertAlmostEqual(s["cost_usd"], 0.03)
        self.assertEqual((s["commits"], s["rate_limit_errors"], s["compactions"]), (2, 1, 1))

    def test_ledger_uses_measured_turn_time_for_linked_calls(self) -> None:
        ingest_logs(self.store, _logs(*_turn("p1", T0, 0, requests=3, ttft_ms=1500)))
        cid = self.store.record_call(_record(session_id="srv", created_at=T0 + 5, task_tag="a",
                                             files=["/r/a.py"]))
        self.store.record_tool_io(
            server_session_id="srv", client_session_id=SID, client_session_via="hook",
            tool_name="run_local_llm", status="ok", accepted_at=T0 + 5, returned_at=T0 + 7,
            blocked_seconds=2.0, args_bytes=350, result_bytes=700, call_id=cid,
        )
        row = build_ledger_report(self.store, SubcortexConfig(db_path=self.db), now=T0 + 10)["calls"][0]
        self.assertEqual(row["provenance"]["W_cf"], "measured")
        self.assertAlmostEqual(row["seconds"]["W_cf"], 1.5)


class ReceiverTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = TelemetryStore(Path(self._tmp.name) / "t.db")
        self.rx = OTLPReceiver(self.store, port=0)
        self.port = self.rx.start_background()

    def tearDown(self) -> None:
        self.rx.stop()
        self.store.close()
        self._tmp.cleanup()

    def _post(self, path: str, body: bytes, **headers: str) -> int:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=body, method="POST",
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status
        except urllib.error.HTTPError as exc:
            exc.close()
            return exc.code

    def test_accepts_json_and_gzip_rejects_protobuf(self) -> None:
        body = json.dumps(_logs(*_turn("p1", T0, 0))).encode()
        self.assertEqual(self._post("/v1/logs", body), 200)
        self.assertEqual(self._post("/v1/metrics", gzip.compress(json.dumps(
            _metric("claude_code.commit.count", 1, T0, T0 + 1)).encode()), **{"Content-Encoding": "gzip"}), 200)
        self.assertEqual(self._post("/v1/logs", b"\x0a\x00", **{"Content-Type": "application/x-protobuf"}), 415)
        self.assertEqual(self._post("/v1/traces", b"{}"), 200)
        self.assertEqual(self._post("/nope", b"{}"), 404)
        self.assertEqual(session_summaries(self.store)[SID]["commits"], 1)


class HoldoutTests(unittest.TestCase):
    def test_arm_is_stable_and_proportional(self) -> None:
        self.assertEqual(arm_for(None, 0.2), UNLINKED)
        self.assertEqual(arm_for("s", 0.0), TREATMENT)
        self.assertEqual(arm_for("abc", 0.2), arm_for("abc", 0.2))
        share = sum(arm_for(f"session-{i}", 0.15) == HOLDOUT for i in range(20000)) / 20000
        self.assertAlmostEqual(share, 0.15, delta=0.01)

    def test_holdout_session_refuses_delegation_before_reading_files(self) -> None:
        holdout_sid = next(f"cc-{i}" for i in range(1000) if arm_for(f"cc-{i}", 0.5) == HOLDOUT)
        treated_sid = next(f"cc-{i}" for i in range(1000) if arm_for(f"cc-{i}", 0.5) == TREATMENT)
        srv = _MockOllamaServer()
        self.addCleanup(srv.close)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.log").write_text("ERROR x\n", encoding="utf-8")
            cfg = load_config(env={
                "SUBCORTEX_CONFIG_DIR": f"{tmp}/cfg", "SUBCORTEX_DB_PATH": f"{tmp}/t.db",
                "SUBCORTEX_BACKEND_URL": srv.url, "SUBCORTEX_BACKEND_TYPE": "ollama",
                "SUBCORTEX_ALLOWED_DIRS": tmp, "SUBCORTEX_HOLDOUT_RATE": "0.5",
            })
            service = SubcortexService(cfg)
            service._client_link = ClientSessionLink(env={"CLAUDE_CODE_SESSION_ID": holdout_sid})
            caps = service.get_local_capabilities()
            self.assertFalse(caps["delegation"]["enabled"])
            with self.assertRaises(SubcortexError) as ctx:
                service.run_local_llm(instruction="x", file_paths=[f"{tmp}/does-not-exist.log"])
            self.assertEqual(ctx.exception.error_type, "holdout")
            self.assertIsNone(service.last_call_id)

            service._client_link = ClientSessionLink(env={"CLAUDE_CODE_SESSION_ID": treated_sid})
            self.assertTrue(service.get_local_capabilities()["delegation"]["enabled"])
            service.run_local_llm(instruction="Count errors", model="qwen2.5-coder:7b",
                                  file_paths=[f"{tmp}/a.log"])
            self.assertIsNotNone(service.last_call_id)
            service.close()


class OutcomesTests(unittest.TestCase):
    def test_sample_size_matches_proposal(self) -> None:
        self.assertIn(required_sessions_per_arm(0.6), range(110, 116))
        self.assertIn(required_sessions_per_arm(0.8), range(198, 205))

    def test_arm_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TelemetryStore(Path(tmp) / "t.db")
            cfg = SubcortexConfig(db_path=Path(tmp) / "t.db", holdout_rate=0.5)
            sids = [f"sess-{i}" for i in range(400)]
            seq = 0
            for i, sid in enumerate(sids):
                # Holdout sessions cost ~25% more per commit.
                cost = 0.40 * (1.25 if arm_for(sid, 0.5) == HOLDOUT else 1.0) * (1 + 0.3 * math.sin(i))
                ingest_logs(store, _logs(*_turn("p", T0 + i * 1000, seq, session=sid, cost=cost)))
                ingest_metrics(store, _metric("claude_code.commit.count", 1, T0 + i * 1000, T0 + i * 1000 + 5,
                                              session=sid))
                seq += 5
            report = build_outcomes_report(store, cfg, window="all", now=T0 + 500_000)
            c = report["comparison"]
            self.assertEqual(c["status"], "ok")
            self.assertTrue(c["significant"])
            self.assertLess(c["ci95"][1], 1.0)
            self.assertGreater(report["arms"]["holdout"]["sessions"], 150)
            store.close()


if __name__ == "__main__":
    unittest.main()
