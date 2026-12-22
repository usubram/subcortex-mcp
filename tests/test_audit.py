"""Tests for checked rule and claim auditing (`output: {"audit": ...}`)."""

from __future__ import annotations

import json
import unittest

from subcortex import audit
from subcortex.models import SubcortexError
from tests.test_v2_surface import V2Base

CHECKLIST = """# Review checklist

- **SEC-001 Hard-coded credentials**: no API keys or passwords in source code.
  Read them from the environment.
- **LIC-001 Licence header**: every new file starts with `# SPDX-License-Identifier: Apache-2.0`.
"""

OPENSPEC = """# Tasks capability

## Requirements

### Requirement: TASKS-001 Title length
The system SHALL accept task titles of 1 to 120 characters.

#### Scenario: Title too long
- **WHEN** title is 121 chars
- **THEN** respond 422

### Requirement: TASKS-002 Title whitespace
The system SHALL trim leading and trailing whitespace.
"""


class ParseRulesTests(unittest.TestCase):
    def test_parses_bold_bullets_with_continuations(self) -> None:
        rules = audit.rules_from_text(CHECKLIST)
        self.assertEqual(list(rules), ["SEC-001", "LIC-001"])
        self.assertIn("Read them from the environment.", rules["SEC-001"])
        self.assertIn("SPDX-License-Identifier", rules["LIC-001"])

    def test_parses_openspec_requirement_headings_with_scenarios(self) -> None:
        rules = audit.rules_from_text(OPENSPEC)
        self.assertEqual(list(rules), ["TASKS-001", "TASKS-002"])
        self.assertIn("121 chars", rules["TASKS-001"])
        self.assertIn("trim leading", rules["TASKS-002"])

    def test_spec_validation(self) -> None:
        with self.assertRaises(SubcortexError):
            audit.parse_spec({"audit": {}})
        with self.assertRaises(SubcortexError):
            audit.parse_spec({"audit": {"rules": "a.md", "claims_from": "b.md"}})
        with self.assertRaises(SubcortexError):
            audit.parse_spec({"audit": {"rules": []}})


class AuditAskTests(V2Base):
    def _queue_replies(self, replies: list[dict]) -> None:
        it = iter(json.dumps(r) for r in replies)
        backend = self.service.get_backend()
        real = backend.chat_stream

        def chat_stream(request):
            self.model_calls += 1
            res = real(request)
            res.content = next(it)
            res.completion_tokens = 80
            return res

        backend.chat_stream = chat_stream

    def test_rule_audit_drops_false_positive_on_second_reading_and_logs_counts_only(self) -> None:
        (self.tmp / "CHECKLIST.md").write_text(CHECKLIST, encoding="utf-8")
        (self.tmp / "pr.diff").write_text('log.info("password reset for %s", user.email)\n', encoding="utf-8")
        self._queue_replies([
            # Pass 1: flags both SEC-001 (false alarm on "password reset") and LIC-001 (true absence)
            {"checks": {
                "SEC-001": {"expected": "no secrets", "observed": "word password in log",
                            "quote": 'log.info("password reset for %s", user.email)', "violated": True},
                "LIC-001": {"expected": "SPDX header", "observed": "missing header",
                            "quote": "", "violated": True},
            }},
            # Pass 2: rejects SEC-001, confirms LIC-001
            {"verdicts": {
                "SEC-001": {"reason": "merely mentions password in log text, not a credential", "confirmed": False},
                "LIC-001": {"reason": "file lacks SPDX header", "confirmed": True},
            }},
        ])
        out = self.ask(
            refs=[str(self.tmp / "CHECKLIST.md"), str(self.tmp / "pr.diff")],
            instruction="Check the diff.",
            output={"audit": {"rules": str(self.tmp / "CHECKLIST.md")}},
            write_to="answer.json",
            write_key="violated",
        )
        self.assertEqual((out["status"], out["output"], out["local_calls"]), ("ok", "audit", 2))
        self.assertEqual(json.loads((self.tmp / "answer.json").read_text()), {"violated": ["LIC-001"]})
        self.assertEqual(out["result"]["checks"], {
            "rules": 2, "flagged": 2, "confirmed": 1, "rejected_by_second_reading": 1, "quotes_verified": 1,
        })
        row = self.service.telemetry._conn.execute(
            "SELECT checks_json FROM delegation_calls WHERE checks_json IS NOT NULL"
        ).fetchone()
        self.assertEqual(json.loads(row[0]), out["result"]["checks"])

    def test_claim_audit_drops_hallucinated_quotes_and_confirms_real_mismatches(self) -> None:
        (self.tmp / "README.md").write_text("Run with `--units mi`.\n", encoding="utf-8")
        (self.tmp / "cli.py").write_text('p.add_argument("--unit")\n', encoding="utf-8")
        self._queue_replies([
            {"claims": [
                {"doc_quote": "--units mi", "code_fact": "flag is --unit", "violated": True},
                {"doc_quote": "fabricated quote not in README", "code_fact": "x", "violated": True},
            ]},
            {"verdicts": {
                "c0": {"reason": "--units differs from --unit", "confirmed": True},
            }},
        ])
        out = self.ask(
            refs=[str(self.tmp / "README.md"), str(self.tmp / "cli.py")],
            instruction="Check doc against code.",
            output={"audit": {"claims_from": str(self.tmp / "README.md")}},
        )
        self.assertEqual(out["status"], "ok")
        self.assertEqual(len(out["result"]["findings"]), 1)
        self.assertEqual(out["result"]["findings"][0]["quote"], "--units mi")
        self.assertEqual(out["checks"]["quotes_verified"], 1)

    def test_each_file_audit_skips_docstring_init_and_verifies_flagged_files(self) -> None:
        pkg = self.tmp / "rules"
        pkg.mkdir()
        (pkg / "__init__.py").write_text('"""Package marker."""\n', encoding="utf-8")
        (pkg / "good.py").write_text('"""Active >= 5."""\ndef ok(x):\n    return x >= 5\n', encoding="utf-8")
        (pkg / "bad.py").write_text('"""Active >= 5."""\ndef ok(x):\n    return x > 5\n', encoding="utf-8")
        self._queue_replies([
            # Pass 1 on bad.py (alphabetical: bad.py then good.py)
            {"code_checks": ["x > 5 excludes 5"], "violated": True, "quote": "return x > 5", "issue": "uses > instead of >="},
            # Pass 1 on good.py
            {"code_checks": ["x >= 5 matches docstring"], "violated": False, "quote": "", "issue": ""},
            # Pass 2 confirmation on bad.py
            {"reason": "5 is excluded by > 5", "quote": "return x > 5", "fix_hint": "Change > to >=", "confirmed": True},
        ])
        out = self.ask(
            refs=["rules/*.py"],
            instruction="Check each module against its docstring.",
            output={"audit": {"each_file": "Code must match docstring."}},
        )
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["checks"]["files_audited"], 2)
        self.assertEqual(out["checks"]["confirmed"], 1)
        self.assertEqual(out["result"]["clean_files"], 1)
        self.assertEqual(out["result"]["findings"][0]["file"], "rules/bad.py")
        self.assertEqual(out["result"]["findings"][0]["fix_hint"], "Change > to >=")
        self.assertTrue(out["result"]["findings"][0]["quote_verified"])


if __name__ == "__main__":
    unittest.main()
