"""Batched classification (`ask` output `classify`) and `write_to`."""

from __future__ import annotations

import json
import re
import unittest

from subcortex import classify
from subcortex.models import SubcortexError
from tests.test_v2_surface import V2Base

LABELS = {"login": "Cannot sign in, SSO problems.", "billing": "Wrong charges.", "praise": "Positive feedback."}


def feedback_csv(n: int) -> str:
    texts = ["SSO is broken", "charged twice", "love it"]
    return "id,channel,text\n" + "".join(f"F{i:03d},email,\"{texts[i % 3]}, item {i}\"\n" for i in range(n))


class ClassifyTests(V2Base):
    """A scripted local model that labels every item it is shown, except ids in `self.skip`."""

    skip: set[str] = set()

    @property
    def reply(self):
        if not self.model_calls:
            return None
        prompt = self.prompt()
        ids = re.findall(r"^(F\d+): (.*)$", prompt.split("Items (id: text):")[-1], flags=re.M)
        skip = self.skip if self.model_calls == 1 else set()  # skipped by the first batch only
        lab = {i: ("login" if "SSO" in t else "billing" if "charged" in t else "praise")
               for i, t in ids if i not in skip}
        return json.dumps({"labels": lab})

    @reply.setter
    def reply(self, _value):
        pass

    def run_classify(self, n: int, **kw):
        (self.tmp / "feedback.csv").write_text(feedback_csv(n), encoding="utf-8")
        (self.tmp / "taxonomy.md").write_text("# Themes\n- login: sign-in and SSO\n", encoding="utf-8")
        kw.setdefault("refs", [str(self.tmp / "taxonomy.md")])
        return self.ask(instruction="Assign each item its theme.",
                        output={"classify": {"items": str(self.tmp / "feedback.csv"), "labels": LABELS}}, **kw)

    def test_items_are_labelled_in_batches_in_file_order(self):
        res = self.run_classify(40)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["local_calls"], 3)  # 15 + 15 + 10
        labels = res["result"]["labels"]
        self.assertEqual(list(labels)[:3], ["F000", "F001", "F002"])
        self.assertEqual((labels["F000"], labels["F001"], labels["F002"]), ("login", "billing", "praise"))
        self.assertEqual(res["checks"]["labelled"], 40)
        prompt = self.prompt()
        self.assertIn("login: Cannot sign in", prompt)  # definitions reach the model
        self.assertIn("sign-in and SSO", prompt)  # and so do the context refs

    def test_check_counts_reach_telemetry_without_ids_or_labels(self):
        self.run_classify(20)
        row = self.service.telemetry._conn.execute(
            "SELECT checks_json FROM delegation_calls WHERE checks_json IS NOT NULL").fetchone()
        self.assertEqual(json.loads(row[0]), {"items": 20, "labelled": 20, "retried": 0})

    def test_items_a_batch_leaves_out_are_asked_again(self):
        self.skip = {"F003"}
        res = self.run_classify(10)
        self.assertEqual(res["local_calls"], 2)
        self.assertEqual((res["checks"]["retried"], res["checks"]["missing"]), (1, []))
        self.assertEqual(res["result"]["labels"]["F003"], "login")

    def test_write_to_writes_the_answer_and_returns_a_receipt(self):
        res = self.run_classify(6, write_to=str(self.tmp / "answer.json"))
        written = json.loads((self.tmp / "answer.json").read_text())
        self.assertEqual(written, {"labels": {f"F{i:03d}": ["login", "billing", "praise"][i % 3] for i in range(6)}})
        r = res["result"]
        self.assertTrue(r["written_to"].endswith("answer.json"))
        self.assertEqual((r["items"], r["labelled"], r["counts"]), (6, 6, {"login": 2, "billing": 2, "praise": 2}))
        self.assertNotIn("labels", r)
        self.assertIn("complete", r["verdict"])
        self.assertLess(res["tokens"]["returned"], 300)

    def test_write_key_names_the_answers_top_level_key(self):
        self.run_classify(3, write_to=str(self.tmp / "answer.json"), write_key="routes")
        self.assertEqual(list(json.loads((self.tmp / "answer.json").read_text())), ["routes"])
        with self.assertRaises(SubcortexError):
            self.run_classify(3, write_key="routes")  # without write_to
        with self.assertRaises(SubcortexError):
            self.run_classify(3, write_to=str(self.tmp / "a.json"), write_shape="found")  # fields only

    def test_write_to_stays_inside_the_allowed_directories(self):
        with self.assertRaises(SubcortexError):
            self.run_classify(3, write_to="/etc/answer.json")
        for out in ("answer", {"json_schema": {"type": "object"}}):  # unchecked results are never written
            with self.subTest(out=out), self.assertRaises(SubcortexError):
                self.ask(output=out, write_to=str(self.tmp / "a.json"))

    def test_labels_can_be_the_file_that_defines_them(self):
        (self.tmp / "feedback.csv").write_text(feedback_csv(3), encoding="utf-8")
        (self.tmp / "taxonomy.md").write_text(
            "# Themes\n\n- `login`: Cannot sign in, SSO problems.\n- `billing`: Wrong charges.\n"
            "- `praise`: Positive feedback.\n", encoding="utf-8")
        res = self.ask(instruction="Assign each item its theme.", refs=[str(self.tmp / "feedback.csv")],
                       output={"classify": {"items": str(self.tmp / "feedback.csv"),
                                            "labels": str(self.tmp / "taxonomy.md")}})
        self.assertEqual(res["checks"]["labelled"], 3)
        self.assertIn("- billing: Wrong charges.", self.prompt())
        (self.tmp / "notes.md").write_text("# Notes\n\nNothing defined here.\n", encoding="utf-8")
        res = self.ask(instruction="x", refs=[str(self.tmp / "feedback.csv")],
                       output={"classify": {"items": str(self.tmp / "feedback.csv"),
                                            "labels": str(self.tmp / "notes.md")}})
        self.assertEqual((res["status"], res["refusal"]["code"]), ("refused", "no_labels"))

    def test_a_file_without_items_is_refused(self):
        (self.tmp / "empty.csv").write_text("id,text\n", encoding="utf-8")
        res = self.ask(output={"classify": {"items": str(self.tmp / "empty.csv"), "labels": LABELS}})
        self.assertEqual((res["status"], res["refusal"]["code"]), ("refused", "no_items"))


class ReadItemsTests(unittest.TestCase):
    def test_labels_from_bullets_or_id_headings(self):
        self.assertEqual(classify.labels_from_text("## RB-01 Password reset\n\nUse when: locked out.\n\n"
                                                   "## RB-02 Refunds\nUse when: refund late.\n"),
                         {"RB-01": "Password reset Use when: locked out.", "RB-02": "Refunds Use when: refund late."})
        self.assertEqual(classify.labels_from_text("- login: sign in\n- `sso_error`: SSO\n"),
                         {"login": "sign in", "sso_error": "SSO"})
        self.assertEqual(classify.labels_from_text("## Password reset\nx\n## Billing\ny\n"), {})

    def test_csv_rows_and_id_lines(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.txt"
            p.write_text("# Tickets\nT-01: cannot log in\nT-02 | refund please\nnot an item\nT-01: duplicate\n")
            self.assertEqual(classify.read_items(p), [("T-01", "cannot log in"), ("T-02", "refund please")])
            c = Path(d) / "f.csv"
            c.write_text('id,text\nA1,"hello, world"\n')
            self.assertEqual(classify.read_items(c), [("A1", "hello, world")])

    def test_spec_validation(self):
        for bad in ({"classify": {"items": "f.csv", "labels": ["only"]}}, {"classify": {"labels": ["a", "b"]}},
                    {"classify": {"items": "f.csv", "labels": ["a", "a"]}}, {"classify": "x"}):
            with self.subTest(bad=bad), self.assertRaises(SubcortexError):
                classify.parse_spec(bad)


if __name__ == "__main__":
    unittest.main()
