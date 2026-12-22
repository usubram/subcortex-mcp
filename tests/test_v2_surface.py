"""Tests for the v2 MCP surface: ask, feedback, stats and capabilities."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from subcortex.client_session import ClientSessionLink
from subcortex.config import load_config
from subcortex.holdout import HOLDOUT, arm_for
from subcortex.models import SubcortexError
from subcortex.service import SubcortexService
from tests.test_backends import _MockOllamaServer

APP = """\
class Store:
    def get(self, key):
        return self._cache.get(key)

    def put(self, key, value):
        self._cache[key] = value


def helper():
    return 1
"""


class V2Base(unittest.TestCase):
    extra_env: dict[str, str] = {}

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        (self.tmp / "app.py").write_text(APP, encoding="utf-8")
        self.ollama = _MockOllamaServer()
        self.service = self.make_service()
        self.reply: str | None = None
        self.model_calls = 0

    def make_service(self, **env: str) -> SubcortexService:
        cfg = load_config(env={
            "SUBCORTEX_CONFIG_DIR": str(self.tmp / "cfg"),
            "SUBCORTEX_BACKEND_URL": self.ollama.url,
            "SUBCORTEX_BACKEND_TYPE": "ollama",
            "SUBCORTEX_DB_PATH": str(self.tmp / "t.db"),
            "SUBCORTEX_ALLOWED_DIRS": str(self.tmp),
            "SUBCORTEX_CALIBRATION_PATH": str(self.tmp / "calibration.json"),
            **self.extra_env,
            **env,
        })
        service = SubcortexService(cfg)
        service._client_link = ClientSessionLink(env={"CLAUDE_CODE_SESSION_ID": "cc-v2"})
        backend = service.get_backend()
        real = backend.chat_stream

        def chat_stream(request):
            self.model_calls += 1
            result = real(request)
            if self.reply is not None:
                result.content = self.reply
                result.completion_tokens = 60
            return result

        backend.chat_stream = chat_stream
        return service

    def tearDown(self) -> None:
        self.service.close()
        self.ollama.close()
        self._tmp.cleanup()

    def ask(self, **kw):
        kw.setdefault("refs", [str(self.tmp / "app.py")])
        kw.setdefault("instruction", "Explain.")
        kw.setdefault("model", "qwen2.5-coder:7b")
        return self.service.ask(**kw)

    def prompt(self) -> str:
        return self.ollama.last_chat_payload["messages"][-1]["content"]


class AskTests(V2Base):
    def test_answer_envelope(self) -> None:
        out = self.ask(task_class="explain")
        self.assertEqual((out["status"], out["output"]), ("ok", "answer"))
        self.assertEqual(out["result"], {"text": "Hello world!"})
        self.assertTrue(out["call_id"].startswith("ask_"))
        self.assertEqual(set(out["tokens"]), {"local_in", "local_out", "returned"})
        self.assertNotIn("grounding", out)

    def test_summary_and_json_schema_modes(self) -> None:
        self.ask(output="summary")
        self.assertIn("concise summary", self.prompt())

        schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        self.reply = '{"n": 2}'
        out = self.ask(output={"json_schema": schema})
        self.assertEqual(self.ollama.last_chat_payload["format"], schema)
        self.assertEqual((out["status"], out["result"]), ("ok", {"n": 2}))

        self.reply = "two"
        bad = self.ask(output={"json_schema": schema}, instruction="Count again.")
        self.assertEqual(bad["status"], "failed")
        self.assertEqual(bad["error"]["type"], "schema_invalid")

    def test_findings_mode_reports_grounding(self) -> None:
        self.reply = json.dumps({"findings": [
            {"file": "app.py", "line_start": 3, "line_end": 3, "quote": "return self._cache.get(key)",
             "claim": "Reads the cache.", "confidence": "high"},
            {"file": "app.py", "line_start": 9, "line_end": 9, "quote": "self._cache[key] = value",
             "claim": "Writes.", "confidence": "low"},
        ]})
        out = self.ask(output="findings")
        self.assertEqual(len(out["result"]["findings"]), 1)
        g = out["grounding"]
        self.assertEqual((g["cited"], g["verified"], g["dropped"]), (2, 1, 1))
        self.assertEqual(g["dropped_by_reason"], {"wrong_lines": 1})
        self.assertEqual(g["dropped_detail"][0]["found_at"], [6])
        self.assertEqual(out["quality"]["degenerate_reason"], "low_citation_rate")

    def test_symbol_refs(self) -> None:
        self.ask(refs=[f"{self.tmp}/app.py#Store.put"])
        prompt = self.prompt()
        self.assertIn("def put(self, key, value):", prompt)
        self.assertNotIn("def get(self, key):", prompt)
        self.ask(refs=[f"{self.tmp}/app.py#helper"], instruction="Other.")
        self.assertIn("def helper():", self.prompt())
        with self.assertRaises(SubcortexError) as ctx:
            self.ask(refs=[f"{self.tmp}/app.py#missing"])
        self.assertIn("Store.get", str(ctx.exception))

    def test_argument_limits(self) -> None:
        with self.assertRaises(SubcortexError):
            self.ask(instruction="x" * 1001)
        with self.assertRaises(SubcortexError):
            self.ask(output="essay")
        with self.assertRaises(SubcortexError):
            self.ask(refs=[])

    def test_identical_repeat_is_cached_until_the_file_changes(self) -> None:
        first = self.ask()
        second = self.ask()
        self.assertEqual(self.model_calls, 1)
        self.assertTrue(second["cached"])
        self.assertEqual(second["call_id"], first["call_id"])
        (self.tmp / "app.py").write_text(APP + "\n# changed\n", encoding="utf-8")
        third = self.ask()
        self.assertEqual(self.model_calls, 2)
        self.assertNotEqual(third["call_id"], first["call_id"])

    def test_degenerate_results_are_not_cached(self) -> None:
        self.reply = ""  # empty_response
        self.ask()
        self.ask()
        self.assertEqual(self.model_calls, 2)

    def test_ctx_exceeded_refusal(self) -> None:
        (self.tmp / "big.py").write_text("\n".join(f"value_{i} = {i} * 2  # padding" for i in range(800)))
        self.service.close()
        self.service = self.make_service(SUBCORTEX_DEFAULT_NUM_CTX="4096")
        out = self.ask(refs=[str(self.tmp / "big.py")], model="llama3.1:8b")
        self.assertEqual(out["status"], "refused")
        self.assertEqual(out["refusal"]["code"], "ctx_exceeded")
        detail = out["refusal"]["detail"]
        self.assertGreater(detail["needed_tokens"], detail["budget_tokens"])
        self.assertEqual(detail["files"][0]["lines"], 800)
        self.assertEqual(self.model_calls, 0)

    def test_summary_mode_auto_chunks_on_context_overflow(self) -> None:
        (self.tmp / "a.py").write_text("\n".join(f"alpha_{i} = {i}" for i in range(450)), encoding="utf-8")
        (self.tmp / "b.py").write_text("\n".join(f"beta_{i} = {i}" for i in range(450)), encoding="utf-8")
        self.service.close()
        self.service = self.make_service(SUBCORTEX_DEFAULT_NUM_CTX="4096")
        out = self.ask(
            refs=[str(self.tmp / "a.py"), str(self.tmp / "b.py")],
            instruction="Summarize both files.",
            output="summary",
            model="llama3.1:8b",
        )
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["checks"]["chunked"])
        self.assertGreaterEqual(out["checks"]["batches"], 2)
        self.assertGreaterEqual(self.model_calls, 2)

    def test_policy_refusal_for_remote_backend(self) -> None:
        self.service.close()
        self.service = self.make_service(SUBCORTEX_BACKEND_URL="http://10.9.8.7:11434")
        out = self.ask(refs=["does-not-exist.py"])
        self.assertEqual((out["status"], out["refusal"]["code"]), ("refused", "policy"))

    def test_holdout_refusal_before_reading_files(self) -> None:
        sid = next(f"cc-{i}" for i in range(1000) if arm_for(f"cc-{i}", 0.5) == HOLDOUT)
        self.service.close()
        self.service = self.make_service(SUBCORTEX_HOLDOUT_RATE="0.5")
        self.service._client_link = ClientSessionLink(env={"CLAUDE_CODE_SESSION_ID": sid})
        out = self.ask(refs=["does-not-exist.py"])
        self.assertEqual((out["status"], out["refusal"]["code"]), ("refused", "holdout"))
        self.assertFalse(self.service.capabilities()["delegation"]["enabled"])
        # outline is not delegation and stays available in the holdout
        outline = self.ask(output="outline")
        self.assertEqual(outline["status"], "ok")

    def test_empty_glob_fails_fast_without_calling_model(self) -> None:
        with self.assertRaises(SubcortexError) as ctx:
            self.ask(refs=["no_such_dir/*.py"], output={"fields": {"x": "text"}})
        self.assertEqual(ctx.exception.error_type, "file_read_error")
        self.assertEqual(self.model_calls, 0)

    def test_nested_cwd_relative_classify_and_write_to_resolve_against_root(self) -> None:
        (self.tmp / "items.txt").write_text("T1: login broken\n", encoding="utf-8")
        (self.tmp / "labels.md").write_text("- `auth`: Sign-in issues\n- `billing`: Invoices\n", encoding="utf-8")
        nested = self.tmp / ".agents" / "plugins" / "subcortex"
        nested.mkdir(parents=True)
        self.reply = json.dumps({"labels": {"T1": "auth"}})
        prev = os.getcwd()
        os.chdir(nested)
        try:
            out = self.ask(
                refs=["items.txt", "labels.md"],
                instruction="Classify.",
                output={"classify": {"items": "items.txt", "labels": "labels.md"}},
                write_to="answer.json",
            )
        finally:
            os.chdir(prev)
        self.assertEqual(out["status"], "ok")
        self.assertTrue((self.tmp / "answer.json").is_file())
        self.assertFalse((nested / "answer.json").exists())
        self.assertEqual(json.loads((self.tmp / "answer.json").read_text()), {"labels": {"T1": "auth"}})


class FeedbackAndStatsTests(V2Base):
    def _ledger_row(self, call_id: str) -> dict:
        rows = self.service.get_outcome_ledger(window="all")["calls"]
        return next(r for r in rows if r["call_key"] == call_id)

    def test_reject_and_accept_by_call_id(self) -> None:
        a = self.ask(task_class="review")["call_id"]
        b = self.ask(task_class="review", instruction="Second look.")["call_id"]
        fb = self.service.feedback(event="reject", reason_code="bad_citation", call_ids=[a, "ask_unknown"])
        self.assertEqual((fb["matched_calls"], fb["unknown_call_ids"]), (1, ["ask_unknown"]))
        self.service.feedback(event="accept", reason_code="used_as_is", call_ids=[b])

        self.assertEqual((self._ledger_row(a)["s"], self._ledger_row(a)["failed_by"]), (0, "reject:bad_citation"))
        self.assertEqual((self._ledger_row(b)["s"], self._ledger_row(b)["accepted"]), (1, True))
        totals = self.service.stats(window="all")["totals"]
        self.assertEqual((totals["successes"], totals["strict_success_rate"]), (1, 0.5))

    def test_feedback_validation(self) -> None:
        with self.assertRaises(SubcortexError):
            self.service.feedback(event="reject", reason_code="bad_citation")  # no call_ids
        with self.assertRaises(SubcortexError):
            self.service.feedback(event="accept", reason_code="bad_citation", call_ids=["x"])
        with self.assertRaises(SubcortexError):
            self.service.feedback(event="like", reason_code="used_as_is", call_ids=["x"])
        skip = self.service.feedback(event="skip", reason_code="small_edit", files=["a.py"])
        self.assertIsNotNone(skip["skip_id"])

    def test_stats_filters(self) -> None:
        self.ask(task_class="review")
        both = self.service.stats(window="all", by="task_class")
        self.assertIn("B2", both["totals"])
        self.assertEqual(both["groups"][0]["key"], "review")
        b1 = self.service.stats(window="all", baseline="B1")
        self.assertNotIn("B2", b1["totals"])
        self.assertNotIn("calls", b1)
        with self.assertRaises(SubcortexError):
            self.service.stats(window="year")


class ColdModelChoiceTests(unittest.TestCase):
    def test_code_models_first_vision_and_embeddings_last(self) -> None:
        from subcortex.service import cold_model_rank

        names = ["qwen2.5vl:7b", "nomic-embed-text", "llama3.1:8b", "qwen2.5-coder:7b", "llava:13b", "codellama:7b"]
        ranked = sorted(names, key=cold_model_rank)
        self.assertEqual(ranked[:2], ["codellama:7b", "qwen2.5-coder:7b"])
        self.assertEqual(ranked[2], "llama3.1:8b")
        self.assertEqual(set(ranked[3:]), {"qwen2.5vl:7b", "nomic-embed-text", "llava:13b"})


class CapabilitiesTests(V2Base):
    def test_envelope_shape_and_size(self) -> None:
        caps = self.service.capabilities()
        self.assertEqual(caps["host"]["data_policy"], "local_only")
        self.assertEqual(caps["backend"], {"runtime": "ollama", "where": "loopback", "reachable": True})
        self.assertTrue(caps["delegation"]["enabled"])
        self.assertIn("findings", caps["ask_outputs"])
        self.assertEqual(caps["envelope"], [])
        self.assertEqual(caps["measured"], [])
        self.assertTrue(caps["evidence"].startswith("none yet"))
        self.assertLess(len(json.dumps(caps, separators=(",", ":"))), 2400)

    def _calibrate(self, model: str = "qwen2.5-coder:7b", digest: str | None = "abc", kinds=None) -> None:
        from subcortex import calibration

        kinds = kinds or {"extraction": (0.97, 0.91), "review_judgement": (0.51, 0.44)}
        calibration.merge(self.tmp / "calibration.json", [
            {"model": model, "model_digest": digest, "kind": k, "quality": q, "worst": w,
             "cases": {f"s/{k}": q}, "measured_at": "2026-12-16"} for k, (q, w) in kinds.items()])

    def test_measured_accuracy_from_calibration(self) -> None:
        self._calibrate()
        caps = self.service.capabilities()
        self.assertEqual([m["kind"] for m in caps["measured"]], ["extraction", "review_judgement"])
        ext = caps["measured"][0]
        self.assertEqual((ext["quality"], ext["worst"], ext["cases"]), (0.97, 0.91, 1))
        self.assertIn("fields", ext["what"])
        self.assertTrue(caps["evidence"].startswith("measured accuracy"))
        self.assertLess(len(json.dumps(caps, separators=(",", ":"))), 2400)

    def test_calibration_for_another_model_or_build_is_not_shown(self) -> None:
        self._calibrate(model="llama3.1:8b")
        self.assertEqual(self.service.capabilities()["measured"], [])
        self._calibrate(digest="ffff")  # same name, different weights (the mock's digest is abc123)
        self.assertEqual(self.service.capabilities()["measured"], [])

    def test_calibration_merge_replaces_same_model_and_kind(self) -> None:
        from subcortex import calibration

        self._calibrate(kinds={"extraction": (0.5, 0.5), "inventory": (0.9, 0.9)})
        self._calibrate(kinds={"extraction": (0.97, 0.91)})
        entries = calibration.load_entries(self.tmp / "calibration.json")
        self.assertEqual(sorted((e["kind"], e["quality"]) for e in entries), [("extraction", 0.97), ("inventory", 0.9)])

    def test_unreadable_calibration_means_no_evidence(self) -> None:
        (self.tmp / "calibration.json").write_text("{not json", encoding="utf-8")
        caps = self.service.capabilities()
        self.assertEqual(caps["measured"], [])
        self.assertTrue(caps["evidence"].startswith("none yet"))

    def test_tiny_reads_never_break_even(self) -> None:
        # Reading 10 lines saves less than the result costs to ingest: delegation cannot pay.
        for i in range(5):
            (self.tmp / f"t{i}.py").write_text(f"x = {i}\n", encoding="utf-8")
            self.ask(task_class="tiny", refs=[str(self.tmp / f"t{i}.py")])
        env = {e["task_class"]: e for e in self.service.capabilities()["envelope"]}
        self.assertEqual(env["tiny"]["break_even"], 1.0)
        self.assertFalse(env["tiny"]["eligible"])

    def test_task_class_gate(self) -> None:
        body = "\n".join(f"def handler_{n}(event):\n    return process(event, {n})\n" for n in range(300))
        ids = []
        for i in range(5):  # distinct files, so no call is a retry of another
            (self.tmp / f"big{i}.py").write_text(body, encoding="utf-8")
            ids.append(self.ask(task_class="triage", refs=[str(self.tmp / f"big{i}.py")])["call_id"])
        env = {e["task_class"]: e for e in self.service.capabilities()["envelope"]}
        self.assertEqual(env["triage"]["n"], 5)
        self.assertLess(env["triage"]["break_even"], 0.2)
        self.assertTrue(env["triage"]["eligible"])

        self.service.feedback(event="reject", reason_code="incomplete", call_ids=ids)
        env = {e["task_class"]: e for e in self.service.capabilities()["envelope"]}
        self.assertFalse(env["triage"]["eligible"])
        self.assertEqual(env["triage"]["reason"], "success_lb95 below break_even")

        self.ask(task_class="newclass")
        env = {e["task_class"]: e for e in self.service.capabilities()["envelope"]}
        self.assertTrue(env["newclass"]["reason"].startswith("exploring"))


if __name__ == "__main__":
    unittest.main()


class SamplingConfigTests(unittest.TestCase):
    def test_temperature_and_seed_parse_from_env(self):
        from subcortex.config import load_config

        cfg = load_config(env={"SUBCORTEX_TEMPERATURE": "0", "SUBCORTEX_SEED": "42",
                               "SUBCORTEX_CONFIG_PATH": os.devnull})
        self.assertEqual((cfg.temperature, cfg.seed), (0.0, 42))
        self.assertIsNone(load_config(env={"SUBCORTEX_CONFIG_PATH": os.devnull}).seed)
