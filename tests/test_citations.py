"""Tests for citation-checked findings (output_format="findings")."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from subcortex.citations import FINDINGS_SCHEMA, citation_degenerate_reason, verify_findings
from subcortex.config import load_config
from subcortex.models import FileChunk
from subcortex.service import SubcortexService
from tests.test_backends import _MockOllamaServer

APP = """\
def load(path):
    with open(path) as fh:
        data = fh.read()
    return parse(data)


def parse(text):
    return [line.split("=", 1) for line in text.splitlines()]
"""


def _chunk(display: str, content: str, start: int | None = None) -> FileChunk:
    return FileChunk(display_path=display, resolved_path=f"/repo/{display}", content=content,
                     bytes_read=len(content), start_line=start)


def _finding(file: str = "app.py", lo: int = 2, hi: int = 3, quote: str = "with open(path) as fh:") -> dict:
    return {"file": file, "line_start": lo, "line_end": hi, "quote": quote,
            "claim": "File handle is opened without an encoding.", "confidence": "medium"}


def _run(findings: list) -> dict:
    return verify_findings(json.dumps({"findings": findings}), [_chunk("app.py", APP)])


class VerifyTests(unittest.TestCase):
    def test_exact_quote_verifies(self) -> None:
        r = _run([_finding()])
        self.assertEqual((r["total"], r["verified"], r["dropped"]), (1, 1, []))
        self.assertEqual(r["findings"][0]["file"], "app.py")

    def test_whitespace_and_copied_line_numbers_are_tolerated(self) -> None:
        r = _run([_finding(quote="  2 |     with   open(path)\n  3 |         as fh:"),
                  _finding(lo=2, hi=3, quote="with open(path) as fh: data = fh.read()")])
        self.assertEqual(r["verified"], 2)  # prefixes stripped, whitespace and line breaks normalised
        r = _run([_finding(quote="  2 |     with open(path) as fh:\n  3 |         data = fh.read()")])
        self.assertEqual(r["verified"], 1)

    def test_drop_reasons(self) -> None:
        r = _run([
            _finding(quote="with open(path, 'rb') as fh:"),  # not in the file
            _finding(lo=7, hi=8),                              # real quote, wrong lines
            _finding(lo=40, hi=41, quote="return parse(data)"),  # real quote, lines never sent
            _finding(lo=40, hi=41, quote="shutil.rmtree(cache_dir)"),  # beyond the file, text absent
            _finding(file="other.py"),                         # file not sent
            _finding(quote="fh"),                              # too short to mean anything
            _finding(lo=3, hi=2),                              # inverted range
            "not an object",
        ])
        self.assertEqual(r["verified"], 0)
        self.assertEqual((r["dropped"][1]["found_at"], r["dropped"][1]["occurrences"]), ([2], 1))
        self.assertEqual(r["dropped"][2]["found_at"], [4])
        self.assertEqual(
            [d["reason"] for d in r["dropped"]],
            ["quote_not_found", "wrong_lines", "wrong_lines", "lines_not_sent", "unknown_file",
             "quote_too_short", "bad_line_range", "not_an_object"],
        )

    def test_slice_only_verifies_lines_that_were_sent(self) -> None:
        sliced = _chunk("app.py", "\n".join(APP.splitlines()[6:8]), start=7)
        good = _finding(lo=8, hi=8, quote='return [line.split("=", 1)')
        outside = _finding()  # lines 2-3 are real but were never sent
        r = verify_findings(json.dumps({"findings": [good, outside]}), [sliced])
        self.assertEqual(r["verified"], 1)
        self.assertEqual(r["dropped"][0]["reason"], "lines_not_sent")

    def test_file_matching(self) -> None:
        chunks = [_chunk("src/a/app.py", APP), _chunk("src/b/util.py", "x = 1\n")]
        ok = verify_findings(json.dumps({"findings": [_finding(file="app.py"), _finding(file="./src/a/app.py"),
                                                      _finding(file="/repo/src/a/app.py")]}), chunks)
        self.assertEqual(ok["verified"], 3)
        twins = [_chunk("a/app.py", APP), _chunk("b/app.py", APP)]
        amb = verify_findings(json.dumps({"findings": [_finding(file="app.py")]}), twins)
        self.assertEqual(amb["dropped"][0]["reason"], "unknown_file")  # ambiguous basename

    def test_parsing(self) -> None:
        fenced = "```json\n" + json.dumps({"findings": [_finding()]}) + "\n```"
        self.assertEqual(verify_findings(fenced, [_chunk("app.py", APP)])["verified"], 1)
        self.assertEqual(verify_findings(json.dumps([_finding()]), [_chunk("app.py", APP)])["verified"], 1)
        bad = verify_findings("I found two problems.", [_chunk("app.py", APP)])
        self.assertFalse(bad["parsed"])
        self.assertEqual(citation_degenerate_reason(bad), "schema_invalid")

    def test_degenerate_threshold(self) -> None:
        def report(v: int, t: int) -> dict:
            return {"parsed": True, "verified": v, "total": t}
        self.assertIsNone(citation_degenerate_reason(report(4, 5)))
        self.assertEqual(citation_degenerate_reason(report(3, 5)), "low_citation_rate")
        self.assertIsNone(citation_degenerate_reason(report(0, 0)))  # nothing found is an answer


class FindingsModeServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        (self.tmp / "app.py").write_text(APP, encoding="utf-8")
        self.ollama = _MockOllamaServer()
        cfg = load_config(env={
            "SUBCORTEX_CONFIG_DIR": str(self.tmp / "cfg"),
            "SUBCORTEX_BACKEND_URL": self.ollama.url,
            "SUBCORTEX_BACKEND_TYPE": "ollama",
            "SUBCORTEX_DB_PATH": str(self.tmp / "t.db"),
            "SUBCORTEX_ALLOWED_DIRS": str(self.tmp),
        })
        self.service = SubcortexService(cfg)
        self.reply = ""
        backend = self.service.get_backend()
        real = backend.chat_stream

        def chat_stream(request):  # real HTTP round trip, then the model's answer we choose
            result = real(request)
            result.content = self.reply
            result.completion_tokens = 120
            return result

        backend.chat_stream = chat_stream

    def tearDown(self) -> None:
        self.service.close()
        self.ollama.close()
        self._tmp.cleanup()

    def _call(self, findings: list) -> dict:
        self.reply = json.dumps({"findings": findings})
        return self.service.delegate(
            instruction="Review for resource handling bugs.", model="qwen2.5-coder:7b",
            file_paths=[str(self.tmp / "app.py")], output_format="findings",
            include_line_numbers=False, task_tag="code_review",
        )

    def test_schema_and_numbered_prompt_are_sent(self) -> None:
        self._call([])
        payload = self.ollama.last_chat_payload
        self.assertEqual(payload["format"], FINDINGS_SCHEMA)
        prompt = payload["messages"][-1]["content"]
        self.assertIn("  2 |     with open(path) as fh:", prompt)  # numbered despite include_line_numbers=False
        self.assertIn("is discarded", prompt)

    def test_only_verified_findings_return_and_counts_are_stored(self) -> None:
        good = [_finding(), _finding(lo=4, hi=4, quote="return parse(data)"),
                _finding(lo=7, hi=7, quote="def parse(text):"), _finding(lo=3, hi=3, quote="data = fh.read()")]
        out = self._call([*good, _finding(quote="os.remove(path)")])
        self.assertEqual(len(json.loads(out["response"])["findings"]), 4)
        self.assertEqual(out["citations"]["total"], 5)
        self.assertEqual(out["citations"]["dropped"][0]["reason"], "quote_not_found")
        self.assertFalse(out["quality_signals"]["degenerate_output"])  # 80% verified
        self.assertTrue(any("Dropped 1 of 5" in w for w in out["warnings"]))

        row = self.service.get_outcome_ledger(window="all")["calls"][0]
        self.assertEqual(row["citations"], {"total": 5, "verified": 4})
        self.assertEqual(row["s"], 1)

    def test_low_citation_rate_is_degenerate_with_no_credit(self) -> None:
        out = self._call([_finding(), _finding(quote="os.remove(path)"), _finding(file="missing.py")])
        self.assertTrue(out["quality_signals"]["degenerate_output"])
        self.assertEqual(out["quality_signals"]["degenerate_reason"], "low_citation_rate")
        row = self.service.get_outcome_ledger(window="all")["calls"][0]
        self.assertEqual((row["s"], row["failed_by"]), (0, "degenerate:low_citation_rate"))

    def test_empty_findings_is_a_valid_answer(self) -> None:
        out = self._call([])
        self.assertFalse(out["quality_signals"]["degenerate_output"])
        self.assertEqual(out["citations"]["verified_rate"], None)


if __name__ == "__main__":
    unittest.main()
