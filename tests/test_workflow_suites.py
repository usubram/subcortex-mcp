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
