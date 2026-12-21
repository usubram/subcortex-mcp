"""Checked extraction (`ask` output `fields`): every value is checked against the text it came from."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from subcortex import extraction as ex
from subcortex.models import SubcortexError
from tests.test_v2_surface import V2Base

CONTRACT = """\
# Service Agreement SA-008

## 1. Parties
Client representative: Pavel Novak

## 2. Term
This Agreement commences on 9 May 2026 and continues for two years.
Either party may terminate with ninety days' written notice.

## 3. Fees
Monthly fee: EUR 1,250.00, payable in advance.

## 4. Governing law
This Agreement is governed by the laws of the State of Oregon.
"""

SPEC = {"fields": {"client_name": {"type": "text", "verbatim": True}, "effective_date": "date",
                   "term_months": "integer", "notice_days": "integer", "auto_renew": "boolean",
                   "governing_law": {"type": "text", "after": "laws of"}, "monthly_fee_eur": "number"}}


def cell(value, quote):
    return {"value": value, "quote": quote}


GOOD = {
    "client_name": cell("Pavel Novak", "Client representative: Pavel Novak"),
    "effective_date": cell("2026-05-09", "commences on 9 May 2026"),
    "term_months": cell(24, "continues for two years"),
    "notice_days": cell(90, "ninety days' written notice"),
    "auto_renew": cell(False, "continues for two years"),
    "governing_law": cell("the State of Oregon", "governed by the laws of the State of Oregon."),
    "monthly_fee_eur": cell(1250, "Monthly fee: EUR 1,250.00"),
}


class CheckFieldTests(unittest.TestCase):
    def setUp(self):
        self.spec = {f.name: f for f in ex.parse_spec(SPEC).fields}
        self.text = ex._norm_lines(CONTRACT.splitlines())

    def check(self, name, value, quote):
        return ex.check_field(self.spec[name], value, quote, self.text)

    def test_good_values_verify_and_booleans_are_left_to_judge(self):
        for name, c in GOOD.items():
            with self.subTest(name):
                want = ex.JUDGE if name == "auto_renew" else ex.VERIFIED  # client_name: "Label: value"
                self.assertEqual(self.check(name, c["value"], c["quote"])[0], want)

    def test_partial_span_after_anchor_fails_with_the_text_the_file_has(self):
        status, why = self.check("governing_law", "Oregon", "governed by the laws of the State of Oregon.")
        self.assertEqual(status, ex.FAILED)
        self.assertIn('"the State of Oregon"', why)
        # a quote cut down to the wrong value does not help: the anchor is found in the file
        self.assertEqual(self.check("governing_law", "Oregon", "Oregon")[0], ex.FAILED)

    def test_a_label_in_the_quote_verifies_only_the_complete_text_after_it(self):
        spec = ex.parse_spec({"fields": {"name": "text"}}).fields[0]
        quote = "Client representative: Pavel Novak"
        self.assertEqual(ex.check_field(spec, "Pavel Novak", quote, self.text)[0], ex.VERIFIED)
        self.assertEqual(ex.check_field(spec, "Pavel", quote, self.text)[0], ex.JUDGE)
        self.assertEqual(ex.inferred_label("Pavel Novak", "## 1. Parties Client representative: Pavel Novak"),
                         "Parties Client representative:")
        self.assertIsNone(ex.inferred_label("Oregon", "governed by the laws of the State of Oregon."))
        # a quote of the bare value: the label comes from the value's line in the file
        self.assertEqual(ex.check_field(spec, "Pavel Novak", "Pavel Novak", self.text)[0], ex.VERIFIED)
        self.assertEqual(ex.check_field(spec, "Oregon", "Oregon", self.text)[0], ex.JUDGE)

    def test_text_without_an_anchor_is_never_verified(self):
        # "Oregon" is copied exactly from the quote and still incomplete
        spec = {f.name: f for f in ex.parse_spec({"fields": {"plain": "text", "copied": {"verbatim": True}}}).fields}
        quote = "governed by the laws of the State of Oregon."
        for name in spec:
            with self.subTest(name):
                status, why = ex.check_field(spec[name], "Oregon", quote, self.text)
                self.assertEqual(status, ex.JUDGE)
                self.assertIn("complete", why)

    def test_end_punctuation_of_a_quote_is_ignored(self):
        self.assertEqual(self.check("effective_date", "2026-05-09", "This Agreement commences on 9 May 2026.")[0],
                         ex.VERIFIED)  # the file goes on: "... 9 May 2026 and continues"

    def test_quote_must_be_in_the_file(self):
        status, why = self.check("client_name", "Pavel Novak", "Client: Pavel Novak")
        self.assertEqual(status, ex.FAILED)
        self.assertIn("not in the file", why)
        self.assertEqual(self.check("client_name", "Pavel Novak", "")[0], ex.FAILED)

    def test_verbatim_and_numbers_and_dates(self):
        self.assertEqual(self.check("client_name", "P. Novak", "Client representative: Pavel Novak")[0], ex.FAILED)
        self.assertEqual(self.check("monthly_fee_eur", 1520, "Monthly fee: EUR 1,250.00")[0], ex.JUDGE)
        self.assertEqual(self.check("notice_days", 90, "ninety days' written notice")[0], ex.VERIFIED)
        self.assertEqual(self.check("effective_date", "2026-09-05", "commences on 9 May 2026")[0], ex.FAILED)
        self.assertEqual(self.check("term_months", None, "")[0], ex.JUDGE)  # reported absent

    def test_absence_of_an_anchored_field_is_checked(self):
        status, why = self.check("governing_law", None, "")
        self.assertEqual(status, ex.FAILED)  # the anchor is in the file, so the value is too
        self.assertIn("the State of Oregon", why)
        f = ex.parse_spec({"fields": {"iban": {"type": "text", "after": "client's account"}}}).fields[0]
        self.assertEqual(ex.check_field(f, None, "", self.text), (ex.VERIFIED, "no \"client's account\" in the file"))

    def test_parsers(self):
        self.assertEqual(ex.numbers_in("EUR 1,250.00 for twenty-four months or a dozen"), [1250.0, 24.0, 12.0])
        self.assertEqual(ex.dates_in("on 1st March 2026, March 2, 2026, 03.04.2026 and 2026-5-6"),
                         ["2026-05-06", "2026-04-03", "2026-03-01", "2026-03-02"])
        self.assertEqual(ex.text_after("laws of", "governed by the laws of England and Wales. Next"),
                         ["England and Wales"])

    def test_spec_validation(self):
        for bad in ({"fields": {}}, {"fields": {"a b": "text"}}, {"fields": {"x": "money"}},
                    {"fields": {"x": {"type": "integer", "after": "of"}}}, {"fields": {"x": "text"}, "per": "row"}):
            with self.subTest(bad=bad), self.assertRaises(SubcortexError):
                ex.parse_spec(bad)


class FieldsAskTests(V2Base):
    """`ask` with output {"fields": ...} end to end, against a scripted local model."""

    @property
    def reply(self):
        # V2Base reads this after counting the call; reply n goes to model call n
        replies = getattr(self, "replies", [])
        return replies[self.model_calls - 1] if 0 < self.model_calls <= len(replies) else None

    @reply.setter
    def reply(self, _value):
        pass

    def setUp(self):
        super().setUp()
        (self.tmp / "SA-008.md").write_text(CONTRACT, encoding="utf-8")

    def run_ask(self, *replies):
        self.replies = [json.dumps({"records": [{"file": "SA-008.md", "fields": r}]}) for r in replies]
        return self.ask(refs=[str(self.tmp / "SA-008.md")], instruction="Extract the contract terms.",
                        output=SPEC, task_class="extraction")

    def test_all_good_returns_values_and_only_the_boolean_for_review(self):
        res = self.run_ask(GOOD)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["local_calls"], 1)
        self.assertEqual(res["result"]["records"]["SA-008"]["governing_law"], "the State of Oregon")
        self.assertEqual(res["result"]["checks"], {"fields": 7, "verified": 6, "judge": 1, "failed": 0,
                                                   "verified_absent": 0, "filled_from_file": 0,
                                                   "confirmed_by_second_reading": 0,
                                                   "retried": 0, "fixed_by_retry": 0})
        self.assertEqual([r["field"] for r in res["result"]["review"]], ["auto_renew"])  # quote not about renewal
        self.assertIn("Copied", self.prompt().replace("copied", "Copied"))  # field rules reach the model

    def test_a_true_false_field_is_read_again_from_its_quote_alone(self):
        (self.tmp / "SA-008.md").write_text(CONTRACT.replace(
            "continues for two years.", "continues for two years. It does not renew automatically."), encoding="utf-8")
        renew = {**GOOD, "auto_renew": cell(False, "It does not renew automatically.")}
        for second, status in ((False, "verified"), (True, "judge")):
            with self.subTest(second=second):
                self.model_calls = 0
                self.replies = [json.dumps({"records": [{"file": "SA-008.md", "fields": renew}]}),
                                json.dumps({"answers": {"q0": second}})]
                res = self.ask(refs=[str(self.tmp / "SA-008.md")], instruction=f"terms {second}", output=SPEC)
                self.assertEqual(res["local_calls"], 2)
                reread = self.prompt()
                self.assertIn("auto renew", reread)
                question = reread.split("q0:")[1].split("Return JSON")[0].lower()
                self.assertNotIn("false", question)  # the first answer is not shown
                checks = res["result"]["checks"]
                self.assertEqual((checks["verified"], checks["confirmed_by_second_reading"]),
                                 (7, 1) if status == "verified" else (6, 0))
                if status == "judge":
                    self.assertIn("second reading", res["result"]["review"][0]["why"])

    def test_check_counts_are_recorded_in_telemetry(self):
        self.run_ask(GOOD)
        row = self.service.telemetry._conn.execute(
            "SELECT checks_json FROM delegation_calls ORDER BY id LIMIT 1").fetchone()
        self.assertEqual(json.loads(row[0])["verified"], 6)

    def test_failed_field_is_re_asked_once_and_fixed(self):
        wrong = {**GOOD, "effective_date": cell("2026-09-05", "commences on 9 May 2026")}
        fixed = {"effective_date": cell("2026-05-09", "commences on 9 May 2026")}
        res = self.run_ask(wrong, fixed)
        self.assertEqual(res["local_calls"], 2)
        retry_prompt = self.prompt()
        self.assertIn("the quote gives", retry_prompt)
        self.assertIn("effective_date", retry_prompt)
        self.assertNotIn("client_name", retry_prompt.split("## Output Format")[-1])  # only failed fields
        checks = res["result"]["checks"]
        self.assertEqual((checks["failed"], checks["retried"], checks["fixed_by_retry"]), (0, 1, 1))
        self.assertEqual(res["result"]["records"]["SA-008"]["effective_date"], "2026-05-09")

    def test_field_still_wrong_after_retry_is_reported_failed_with_its_quote(self):
        wrong = {**GOOD, "effective_date": cell("2026-09-05", "commences on 9 May 2026")}
        res = self.run_ask(wrong, {"effective_date": cell("2026-09-05", "commences on 9 May 2026")})
        (item,) = [r for r in res["result"]["review"] if r["status"] == ex.FAILED]
        self.assertEqual((item["field"], item["value"]), ("effective_date", "2026-09-05"))
        self.assertEqual(res["result"]["checks"]["failed"], 1)

    def test_wrong_or_missing_anchored_text_is_taken_from_the_file_without_a_retry(self):
        wrong = {**GOOD, "governing_law": cell("Oregon", "governed by the laws of the State of Oregon.")}
        res = self.run_ask(wrong)
        self.assertEqual(res["local_calls"], 1)
        self.assertEqual(res["result"]["records"]["SA-008"]["governing_law"], "the State of Oregon")
        self.assertEqual((res["result"]["checks"]["filled_from_file"], res["result"]["checks"]["failed"]), (1, 0))
        res = self.run_ask({**GOOD, "governing_law": cell(None, "")})  # "not in the file", but it is
        self.assertEqual(res["result"]["records"]["SA-008"]["governing_law"], "the State of Oregon")

    def test_a_label_learned_from_other_files_catches_a_missed_value_and_confirms_an_absence(self):
        names = {"01": "Pavel Novak", "02": "Amara Okafor", "03": "Lars Ruiz", "04": "Nora Haddad"}
        for n, name in names.items():
            (self.tmp / f"C-{n}.md").write_text(CONTRACT.replace("Pavel Novak", name), encoding="utf-8")
        (self.tmp / "C-05.md").write_text(CONTRACT.replace("Client representative: Pavel Novak\n", ""),
                                          encoding="utf-8")
        recs = [{"file": f"C-{n}.md", "fields": {"name": cell(name, name)}} for n, name in names.items() if n != "04"]
        recs += [{"file": "C-04.md", "fields": {"name": cell(None, "")}},  # missed: the label is there
                 {"file": "C-05.md", "fields": {"name": cell(None, "")}}]  # absent: no label
        self.replies = [json.dumps({"records": recs})]
        res = self.ask(refs=[str(self.tmp / f"C-0{n}.md") for n in range(1, 6)], instruction="x",
                       output={"fields": {"name": "text"}, "per": "file"})
        r = res["result"]
        self.assertEqual(r["records"]["C-04"]["name"], "Nora Haddad")  # taken from the file
        self.assertIsNone(r["records"]["C-05"]["name"])
        self.assertEqual((r["checks"]["verified"], r["checks"]["verified_absent"], r["checks"]["filled_from_file"]),
                         (5, 1, 1))
        self.assertEqual(res["local_calls"], 1)

    def test_a_value_cut_short_is_not_learned(self):
        texts = {"01": "the State of Oregon", "02": "England and Wales", "03": "the State of Texas"}
        for n, law in texts.items():
            (self.tmp / f"L-{n}.md").write_text(f"This Agreement is governed by the laws of {law}.\n", encoding="utf-8")
        recs = [{"file": "L-01.md", "fields": {"law": cell("Oregon", "Oregon")}},
                {"file": "L-02.md", "fields": {"law": cell("England and Wales", "England and Wales")}},
                {"file": "L-03.md", "fields": {"law": cell("Texas", "Texas")}}]
        self.replies = [json.dumps({"records": recs})]
        res = self.ask(refs=[str(self.tmp / f"L-0{n}.md") for n in range(1, 4)], instruction="x",
                       output={"fields": {"law": "text"}, "per": "file"})
        self.assertEqual(res["result"]["checks"]["verified"], 0)

    def test_a_worse_retry_does_not_replace_the_first_answer(self):
        # the first value is right but its quote is not in the file; the retry drops the value
        first = {**GOOD, "effective_date": cell("2026-05-09", "commences on 9 May 2026 and ends")}
        res = self.run_ask(first, {"effective_date": cell(None, "")})
        self.assertEqual(res["result"]["records"]["SA-008"]["effective_date"], "2026-05-09")
        (r,) = res["result"]["retried"]
        self.assertEqual((r["first_value"], r["value"], r["status"]), ("2026-05-09", "2026-05-09", "failed"))

    def test_too_many_fields_for_the_output_budget_is_refused_with_a_batch_size(self):
        svc = self.make_service(SUBCORTEX_DEFAULT_MAX_TOKENS="100", SUBCORTEX_MAX_OUTPUT_TOKENS="300")
        try:
            res = svc.ask(refs=[str(self.tmp / "SA-008.md")], instruction="x", output=SPEC,
                          model="qwen2.5-coder:7b")
        finally:
            svc.close()
        self.assertEqual(res["refusal"]["code"], "too_many_fields")
        self.assertIn("batches of at most", res["refusal"]["detail"]["hint"])


if __name__ == "__main__":
    unittest.main()
