"""Offline checks for the workflow evals in bench/workflows (no model is called).

Every suite must build the same fixture twice, every case must score its ideal answer 1.0 and
an empty answer lower, and every local pipeline must run end to end against a stub model.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from bench.workflows import SUITES
from bench.workflows.core import Local


def _digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


class _SilentService:
    """Stands in for SubcortexService: every ask succeeds with an empty structured result."""

    def __init__(self):
        self.asks = 0

    def ask(self, **kw):
        self.asks += 1
        return {"status": "ok", "result": {}, "tokens": {"local_in": 1, "local_out": 1}}


class WorkflowSuiteTests(unittest.TestCase):
    def test_suites_and_cases(self):
        self.assertGreaterEqual(len(SUITES), 7)
        for name, suite in SUITES.items():
            with self.subTest(suite=name), tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
                cases_a = suite.materialize(Path(a))
                suite.materialize(Path(b))
                self.assertEqual(_digest(Path(a)), _digest(Path(b)), "fixture is not deterministic")
                self.assertTrue(cases_a, "suite has no cases")
                ids = [c.id for c in cases_a]
                self.assertEqual(len(ids), len(set(ids)))
                for case in cases_a:
                    with self.subTest(case=case.id):
                        self.assertTrue(case.truth)
                        self.assertIsNotNone(case.ideal, "case needs an ideal answer")
                        ideal = json.loads(json.dumps(case.ideal(case.truth)))  # must be JSON-serializable
                        self.assertEqual(case.score(ideal, case.truth)["quality"], 1.0, case.score(ideal, case.truth))
                        empty = {k: type(v)() for k, v in ideal.items()}
                        self.assertLess(case.score(empty, case.truth)["quality"], 1.0)
                        self.assertIn("answer.json", case.prompt)

    def test_local_pipelines_run_against_a_stub_model(self):
        for name, suite in SUITES.items():
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                for case in suite.materialize(root):
                    with self.subTest(suite=name, case=case.id):
                        svc = _SilentService()
                        lm = Local(svc, root)
                        answer = case.local(lm)
                        self.assertIsInstance(answer, dict)
                        self.assertGreater(svc.asks, 0)
                        case.score(answer, case.truth)  # must not raise on a weak answer

    def test_every_case_has_a_known_kind(self):
        from bench.workflows.core import KIND
        from subcortex.calibration import KINDS

        with tempfile.TemporaryDirectory() as d:
            ids = {f"{n}/{c.id}" for n, s in SUITES.items() for c in s.materialize(Path(d) / n)}
        self.assertEqual(ids, set(KIND))
        self.assertTrue(set(KIND.values()) <= set(KINDS))

    def test_calibration_entries_from_local_runs(self):
        from bench.workflows.core import calibration_entries

        def write(d: Path, rows):
            d.mkdir()
            (d / "meta.json").write_text(json.dumps({"endpoints": {"gpu": {"model_digest": "abc", "hardware": "h"}}}))
            (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

        def row(case, q, arm="local"):
            s, c = case.split("/")
            return {"arm": arm, "suite": s, "case": c, "quality": q, "endpoint": "gpu", "local_model": "m"}

        with tempfile.TemporaryDirectory() as t:
            old, new = Path(t) / "20261201T000000Z-wf", Path(t) / "20261216T000000Z-wf"
            write(old, [row("product/meeting-actions", 0.2), row("private_data/contract-fields", 0.8)])
            write(new, [row("product/meeting-actions", 1.0), row("private_data/contract-fields", 0.9, arm="cloud")])
            (e,) = calibration_entries([new, old])
        self.assertEqual(e["kind"], "extraction")
        # the newer run replaces meeting-actions; the cloud row is ignored, so contract-fields keeps 0.8
        self.assertEqual(e["cases"], {"private_data/contract-fields": 0.8, "product/meeting-actions": 1.0})
        self.assertEqual((e["quality"], e["worst"], e["model_digest"]), (0.9, 0.8, "abc"))
        self.assertEqual(e["measured_at"], "2026-12-16")

    def test_request_stats_and_trace(self):
        from bench.workflows.core import request_stats, write_trace

        def asst(mid, usage, *blocks):
            return json.dumps({"type": "assistant", "message": {"id": mid, "usage": usage, "content": list(blocks)}})

        stream = "\n".join([
            json.dumps({"type": "system", "subtype": "init", "model": "m", "cwd": "/w", "tools": ["Read"],
                        "mcp_servers": [{"name": "subcortex", "status": "connected"}]}),
            asst("a", {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 17000},
                 {"type": "thinking", "thinking": "plan"}),
            asst("a", {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 17000},
                 {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "x"}}),
            json.dumps({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "y" * 50}]}}),
            asst("b", {"cache_read_input_tokens": 17000, "cache_creation_input_tokens": 300},
                 {"type": "text", "text": "done"}),
            json.dumps({"type": "result", "subtype": "success", "num_turns": 2, "total_cost_usd": 0.01}),
        ])
        st = request_stats(stream)
        self.assertEqual((st["n"], st["first_cache_read"], st["first_cache_write"]), (2, 0, 17000))
        self.assertEqual((st["cache_read_total"], st["cache_write_total"]), (17000, 17300))
        with tempfile.TemporaryDirectory() as d:
            write_trace(stream, Path(d) / "t.md", "case", result_chars=10)
            t = (Path(d) / "t.md").read_text()
        self.assertEqual(t.count("## Request "), 2)
        for want in ("> plan", "**tool call** `Read`", "50 chars", "... [cut]", "subcortex=connected", "## Result"):
            self.assertIn(want, t)

    def test_governing_law_is_scored_as_written(self):
        with tempfile.TemporaryDirectory() as d:
            case = {c.id: c for c in SUITES["private_data"].materialize(Path(d))}["contract-fields"]
        cid = next(c for c, f in case.truth.items() if f["governing_law"] == "the State of Oregon")
        answer = {"contracts": {c: dict(f) for c, f in case.truth.items()}}
        answer["contracts"][cid]["governing_law"] = "The State of Oregon."
        self.assertEqual(case.score(answer, case.truth)["quality"], 1.0)
        for wrong in ("Oregon", "State of Oregon", "the State of Oregon, USA"):
            answer["contracts"][cid]["governing_law"] = wrong
            self.assertEqual(case.score(answer, case.truth)["wrong"], [f"{cid}.governing_law"], wrong)

    def test_sensitive_values_are_in_the_fixture(self):
        suite = SUITES["private_data"]
        with tempfile.TemporaryDirectory() as d:
            cases = suite.materialize(Path(d))
            text = "".join(p.read_text() for p in Path(d).rglob("*.md"))
            for case in cases:
                self.assertTrue(case.sensitive)
                self.assertTrue(all(v in text for v in case.sensitive))


if __name__ == "__main__":
    unittest.main()


class AnalyzeTests(unittest.TestCase):
    """The analysis report states in words what each run did, against a cloud-only baseline."""

    def _cell(self, d, arm, tools, cost, requests, feedback=None):
        from bench.workflows.analyze import _cell_dir
        row = {"suite": "s", "case": "c", "arm": arm, "cloud": "claude-sonnet-5-5",
               "endpoint": "ep" if arm != "cloud" else None, "repeat": 0, "quality": 1.0, "score": {},
               "cost_usd": cost, "requests": requests, "wall_s": 10.0, "duration_api_ms": 8000,
               "output_tokens": 100, "cache_read_tokens": 1000, "cache_write_tokens": 500, "input_tokens": 1,
               "egress_count": 9 if arm != "cloud" else 52}
        cell = _cell_dir(d, row)
        cell.mkdir(parents=True)
        content = [{"type": "tool_use", "id": f"t{i}", "name": n, "input": i_} for i, (n, i_) in enumerate(tools)]
        (cell / "claude.jsonl").write_text(json.dumps({"type": "assistant", "message": {"id": "m", "content": content}}))
        if feedback:
            con = sqlite3.connect(cell / "subcortex.db")
            con.execute("CREATE TABLE delegation_calls (call_key, status, error_type, output_format, prompt_tokens, "
                        "completion_tokens, total_latency_ms, finish_reason, checks_json)")
            con.execute("INSERT INTO delegation_calls VALUES ('k','ok',NULL,'json',100,50,20000,'stop',"
                        "'{\"fields\": 7, \"verified\": 5, \"judge\": 2}')")
            con.execute("CREATE TABLE call_feedback (event, reason_code, note)")
            con.execute("INSERT INTO call_feedback VALUES (?, ?, ?)", feedback)
            con.commit()
            con.close()
        return row

    def test_verdicts_name_what_happened(self):
        from bench.workflows.analyze import analyze
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "20260101T000000Z-wf"
            rows = [self._cell(d, "cloud", [("Read", {"file_path": "a"})], 0.05, 4),
                    self._cell(d, "hybrid-tool", [("mcp__subcortex__ask", {"refs": ["a"], "output": {"fields": {}}}),
                                                  ("Read", {"file_path": "a"})], 0.10, 8,
                               ("reject", "incomplete", "missed IBANs"))]
            (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            text = analyze([d]).read_text()
        self.assertIn("delegated, but Claude rejected the result and redid the work", text)
        self.assertIn('"missed IBANs"', text)
        self.assertIn("5 verified, 2 for Claude to judge", text)
        self.assertIn("(+100%)", text)
        self.assertIn("Model requests 8 vs 4", text)
        self.assertIn("ask(output=fields, 1 ref(s)) → Read", text)


class BlameTests(unittest.TestCase):
    """Each wrong item is put on the local model, the subcortex check, or Claude."""

    def run_with(self, local, status, final, feedback=("accept", "used_as_is", None)):
        from bench.workflows.analyze import blame
        review = [] if status == "verified" else [{"record": "SA-008", "field": "law", "status": status}]
        return blame({"arm": "hybrid-tool", "score": {"wrong": ["SA-008.law"]},
                      "answer": {"contracts": {"SA-008": {"law": final}}},
                      "_ask_results": [{"call_id": "k", "output": "fields",
                                        "result": {"records": {"SA-008": {"law": local}}, "review": review}}],
                      "_db": {"feedback": [dict(zip(("event", "reason_code", "note"), feedback))]}})[0]["who"]

    def test_wrong_value_labelled_verified_is_the_checks_fault(self):
        self.assertEqual(self.run_with("Oregon", "verified", "Oregon"), "subcortex check")

    def test_flagged_value_kept_is_missed_by_claude(self):
        self.assertEqual(self.run_with("Oregon", "judge", "Oregon"), "local model, missed by Claude")

    def test_value_claude_changed_is_claudes(self):
        self.assertEqual(self.run_with("the State of Oregon", "verified", "Oregon"), "Claude")

    def test_draft_items(self):
        from bench.workflows.analyze import blame
        r = {"arm": "hybrid-draft", "score": {"wrong": ["A", "B"]}, "draft_score": {"wrong": ["A", "C"]}}
        self.assertEqual([x["who"] for x in blame(r)], ["local model, missed by Claude", "Claude"])
