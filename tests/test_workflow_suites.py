"""Offline checks for the workflow evals in bench/workflows (no model is called).

Every suite must build the same fixture twice, every case must score its ideal answer 1.0 and
an empty answer lower, and every local pipeline must run end to end against a stub model.
"""

from __future__ import annotations

import hashlib
import json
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
