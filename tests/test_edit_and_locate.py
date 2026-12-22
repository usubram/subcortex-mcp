"""Tests for verified local `edit` tool and checked `locate` mode."""

from __future__ import annotations

import json
import sys
import unittest

from tests.test_v2_surface import V2Base


class EditAndLocateTests(V2Base):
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

    def test_edit_auto_repairs_failing_test_and_commits_verified_fix(self) -> None:
        (self.tmp / "calc.py").write_text(
            "def discount(total: int) -> int:\n    return 10 if total > 60 else 0\n",
            encoding="utf-8",
        )
        (self.tmp / "test_calc.py").write_text(
            "import unittest\nfrom calc import discount\n"
            "class T(unittest.TestCase):\n"
            "    def test_boundary(self):\n"
            "        self.assertEqual(discount(60), 10)\n",
            encoding="utf-8",
        )
        self._queue_replies([
            # Attempt 1: wrong fix (fails unit test)
            {"edits": [{"file": "calc.py", "target": "return 10 if total > 60 else 0",
                        "replacement": "return 10 if total > 61 else 0"}], "summary": "wrong"},
            # Attempt 2: right fix (passes unit test)
            {"edits": [{"file": "calc.py", "target": "return 10 if total > 60 else 0",
                        "replacement": "return 10 if total >= 60 else 0"}], "summary": "use >="},
        ])
        out = self.service.edit(
            refs=[str(self.tmp / "calc.py")],
            context_refs=[str(self.tmp / "test_calc.py")],
            instruction="Fix boundary condition so total == 60 gets the discount.",
            verify=[sys.executable, "-m", "unittest", "test_calc.py"],
            max_retries=2,
        )
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["attempts"], 2)
        self.assertTrue(out["verify"]["passed"])
        self.assertEqual(out["files_changed"], ["calc.py"])
        self.assertIn("total >= 60", (self.tmp / "calc.py").read_text(encoding="utf-8"))
        self.assertIn("+    return 10 if total >= 60 else 0", out["diff"])

    def test_edit_rolls_back_cleanly_when_verification_fails(self) -> None:
        orig = "def add(a, b):\n    return a - b\n"
        (self.tmp / "mathx.py").write_text(orig, encoding="utf-8")
        (self.tmp / "test_mathx.py").write_text(
            "import unittest\nfrom mathx import add\n"
            "class T(unittest.TestCase):\n    def test_add(self): self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        self._queue_replies([
            {"edits": [{"file": "mathx.py", "target": "return a - b", "replacement": "return a * b"}], "summary": "mul"},
            {"edits": [{"file": "mathx.py", "target": "return a - b", "replacement": "return a / b"}], "summary": "div"},
        ])
        out = self.service.edit(
            refs=[str(self.tmp / "mathx.py")],
            instruction="Fix add.",
            verify=[sys.executable, "-m", "unittest", "test_mathx.py"],
            max_retries=1,
        )
        self.assertEqual(out["status"], "failed")
        self.assertTrue(out["rolled_back"])
        self.assertEqual((self.tmp / "mathx.py").read_text(encoding="utf-8"), orig)

    def test_edit_cannot_modify_readonly_context_file(self) -> None:
        (self.tmp / "a.py").write_text("X = 1\n", encoding="utf-8")
        (self.tmp / "readonly.py").write_text("Y = 2\n", encoding="utf-8")
        self._queue_replies([
            {"edits": [{"file": "readonly.py", "target": "Y = 2", "replacement": "Y = 99"}], "summary": "bad"},
        ])
        out = self.service.edit(
            refs=[str(self.tmp / "a.py")],
            context_refs=[str(self.tmp / "readonly.py")],
            instruction="Change X to 2.",
            max_retries=0,
        )
        self.assertEqual(out["status"], "failed")
        self.assertEqual((self.tmp / "readonly.py").read_text(encoding="utf-8"), "Y = 2\n")

    def test_locate_finds_verified_symbol_and_line_range(self) -> None:
        (self.tmp / "auth.py").write_text(
            "def verify_token(tok: str) -> bool:\n    return tok.startswith('Bearer ')\n",
            encoding="utf-8",
        )
        (self.tmp / "mathx.py").write_text("def double(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
        self._queue_replies([
            {"candidate": "C1", "quote": "return tok.startswith('Bearer ')", "reason": "checks Bearer prefix"},
        ])
        out = self.ask(
            refs=[str(self.tmp / "auth.py"), str(self.tmp / "mathx.py")],
            instruction="Which function verifies a `Bearer` token?",
            output="locate",
        )
        self.assertEqual((out["status"], out["output"]), ("ok", "locate"))
        self.assertEqual(out["result"]["file"], "auth.py")
        self.assertEqual(out["result"]["function"], "verify_token")
        self.assertTrue(out["result"]["quote_verified"])

    def test_edit_per_file_edits_multiple_files_and_verifies_once(self) -> None:
        (self.tmp / "m1.py").write_text("VAL = 1\n", encoding="utf-8")
        (self.tmp / "m2.py").write_text("VAL = 2\n", encoding="utf-8")
        (self.tmp / "test_all.py").write_text(
            "import unittest, m1, m2\n"
            "class T(unittest.TestCase):\n"
            "    def test_v(self):\n"
            "        self.assertEqual((m1.VAL, m2.VAL), (10, 20))\n",
            encoding="utf-8",
        )
        self._queue_replies([
            {"edits": [{"file": "m1.py", "target": "VAL = 1", "replacement": "VAL = 10"}], "summary": "m1"},
            {"edits": [{"file": "m2.py", "target": "VAL = 2", "replacement": "VAL = 20"}], "summary": "m2"},
        ])
        out = self.service.edit(
            refs=[str(self.tmp / "m1.py"), str(self.tmp / "m2.py")],
            instruction="Multiply VAL by 10.",
            per_file=True,
            verify=[sys.executable, "-m", "unittest", "test_all.py"],
        )
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["per_file"])
        self.assertTrue(out["verify"]["passed"])
        self.assertEqual(out["files_changed"], ["m1.py", "m2.py"])
        self.assertEqual((self.tmp / "m1.py").read_text(encoding="utf-8"), "VAL = 10\n")
        self.assertEqual((self.tmp / "m2.py").read_text(encoding="utf-8"), "VAL = 20\n")


if __name__ == "__main__":
    unittest.main()
