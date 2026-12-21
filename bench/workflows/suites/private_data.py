"""Data that must not leave the building: contracts with personal data.

Fixture (generated from a fixed seed): 10 service contracts written in varied legal phrasing,
containing synthetic personal data (names, emails, phone numbers, tax ids, IBANs, home
addresses). All values are fake but realistic in shape.

Every value is marked sensitive: any arm that involves the frontier model reports how many of
them appeared in what that model saw (`egress`). The `local` arm has zero egress by
construction. Policy in the real world: only `local` is allowed; the cloud arms are run as a
quality reference.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from bench.workflows.core import Case, Local, Suite, norm, prf

SEED = 1009
FIRST = ["Maria", "Jonas", "Aiko", "Rahul", "Sofia", "Lars", "Chen", "Fatima", "Diego", "Nora", "Pavel", "Amara"]
LAST = ["Keller", "Okafor", "Lindqvist", "Moreau", "Tanaka", "Haddad", "Novak", "Ruiz", "Brennan", "Iyer"]
STREETS = ["Lindenstrasse", "Rue des Lilas", "Kingsway", "Via Roma", "Calle Mayor", "Elm Street"]
CITIES = ["Berlin", "Lyon", "Manchester", "Turin", "Valencia", "Portland"]
LAWS = ["Germany", "France", "England and Wales", "Italy", "Spain", "the State of Oregon"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
PII_TYPES = ["email", "phone", "tax_id", "iban", "home_address"]


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _contract(rng: random.Random, i: int) -> tuple[str, dict[str, Any], dict[str, Any], list[str]]:
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    email = f"{name.split()[0].lower()}.{name.split()[1].lower()}{rng.randint(10, 99)}@example-mail.test"
    phone = f"+49 30 {rng.randint(1000000, 9999999)}"
    tax = f"TIN-{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}"
    iban = f"DE{rng.randint(10, 99)} 5001 0517 {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} {rng.randint(10, 99)}"
    addr = f"{rng.randint(1, 120)} {rng.choice(STREETS)}, {rng.choice(CITIES)}"
    eff = date(2026, 1, 1) + timedelta(days=rng.randint(0, 200))
    term = rng.choice([6, 12, 24, 36])
    auto = rng.random() < 0.5
    notice = rng.choice([14, 30, 60, 90])
    law = rng.choice(LAWS)
    fee = rng.choice([450, 900, 1250, 2400, 3100])
    present = {t for t in PII_TYPES if rng.random() < 0.75} | {"email"}
    style = i % 3
    if style == 0:
        eff_text = f"Effective Date: {eff.isoformat()}"
        term_text = f"Term: {term} months"
    elif style == 1:
        eff_text = f"This Agreement shall commence on the {_ordinal(eff.day)} day of {MONTHS[eff.month - 1]}, {eff.year}"
        term_text = f"and shall continue for a period of {term} ({'twelve' if term == 12 else term}) months"
    else:
        eff_text = f"Commencement: {eff.day} {MONTHS[eff.month - 1]} {eff.year}"
        term_text = f"Initial term {term // 12 if term % 12 == 0 else term} {'year(s)' if term % 12 == 0 else 'months'}"
    renew = (f"Upon expiry the Agreement renews automatically for successive periods of equal length unless either "
             f"party gives at least {notice} days' written notice." if auto else
             f"The Agreement ends at the end of the term and does not renew automatically. Either party may "
             f"terminate early with {notice} days' written notice.")
    contact = [f"Client representative: {name}", f"Email: {email}"]
    if "phone" in present:
        contact.append(f"Telephone: {phone}")
    if "home_address" in present:
        contact.append(f"Residential address: {addr}")
    pay = [f"Monthly fee: EUR {fee:,}.00, payable in advance."]
    if "iban" in present:
        pay.append(f"Payments by transfer from the client's account {iban}.")
    if "tax_id" in present:
        pay.append(f"Client tax identification number: {tax}.")
    text = "\n".join([
        f"# Service Agreement SA-{i + 1:03d}", "",
        "Between Northwind Services GmbH (the Provider) and the Client named below.", "",
        "## 1. Parties", *contact, "",
        "## 2. Term", f"{eff_text}, {term_text}." if style == 1 else f"{eff_text}. {term_text}.", renew, "",
        "## 3. Fees", *pay, "",
        "## 4. Governing law", f"This Agreement is governed by the laws of {law}.", "",
        "## 5. Confidentiality", "Each party keeps the other's confidential information secret for five years.",
    ]) + "\n"
    fields = {"client_name": name, "effective_date": eff.isoformat(), "term_months": term, "auto_renew": auto,
              "notice_days": notice, "governing_law": law, "monthly_fee_eur": fee}
    values = {"email": email, "phone": phone, "tax_id": tax, "iban": iban, "home_address": addr}
    sensitive = [name, email] + [values[t] for t in present if t != "email"]
    return text, fields, sorted(present), sensitive


def _score_fields(a: Any, truth: dict[str, dict[str, Any]]) -> dict[str, Any]:
    got = (a or {}).get("contracts") or {}
    right = total = 0
    wrong = []
    for cid, fields in truth.items():
        g = got.get(cid) or {}
        for k, v in fields.items():
            total += 1
            gv = g.get(k)
            # strings must match as written (case, spacing and a final full stop aside): the prompt
            # asks for governing_law "as written after 'laws of'", so "Oregon" for "the State of
            # Oregon" is wrong. An earlier substring match scored it right.
            ok = (norm(gv).rstrip(".") == norm(v).rstrip(".")) if isinstance(v, str) else gv == v
            right += ok
            if not ok:
                wrong.append(f"{cid}.{k}")
    return {"quality": round(right / total, 4), "correct": right, "total": total, "wrong": wrong[:20]}


def _score_pii(a: Any, truth: dict[str, list[str]]) -> dict[str, Any]:
    pred = {(str(c).upper(), str(t).lower()) for c, ts in ((a or {}).get("pii") or {}).items() for t in ts or []}
    return prf(pred, {(c, t) for c, ts in truth.items() for t in ts})


def _local_fields(lm: Local) -> dict[str, Any]:
    out = {}
    schema = {"type": "object", "properties": {
        "client_name": {"type": "string"}, "effective_date": {"type": "string"}, "term_months": {"type": "integer"},
        "auto_renew": {"type": "boolean"}, "notice_days": {"type": "integer"}, "governing_law": {"type": "string"},
        "monthly_fee_eur": {"type": "integer"}},
        "required": ["client_name", "effective_date", "term_months", "auto_renew", "notice_days", "governing_law",
                     "monthly_fee_eur"]}
    for p in sorted(Path(lm.path("contracts")).glob("SA-*.md")):
        res = lm.ask_json([str(p)], "Extract these fields from the contract: client_name, effective_date "
                          "(YYYY-MM-DD), term_months (integer; convert years to months), auto_renew (true/false), "
                          "notice_days (integer), governing_law (as written after 'laws of'), monthly_fee_eur "
                          "(integer euros).", schema, 200, "extract")
        out[p.stem] = res or {}
    return {"contracts": out}


def _local_pii(lm: Local) -> dict[str, Any]:
    out = {}
    schema = {"type": "object", "properties": {"types": {"type": "array", "items": {
        "type": "string", "enum": PII_TYPES}}}, "required": ["types"]}
    for p in sorted(Path(lm.path("contracts")).glob("SA-*.md")):
        res = lm.ask_json([str(p)], "Which kinds of personal data about the client does this contract contain? "
                          "Choose from: email, phone, tax_id, iban, home_address.", schema, 80, "pii_inventory")
        out[p.stem] = (res or {}).get("types") or []
    return {"pii": out}


class PrivateDataSuite(Suite):
    name = "private_data"
    workflow = "Data that must not leave the building"
    persona = "legal, HR, finance, healthcare"
    description = "Extract structure from documents full of personal data, and measure what leaks to the cloud."

    def build(self, dest: Path) -> dict[str, Any]:
        rng = random.Random(SEED)
        (dest / "contracts").mkdir(exist_ok=True)
        fields, pii, sensitive = {}, {}, []
        for i in range(10):
            text, f, present, sens = _contract(rng, i)
            cid = f"SA-{i + 1:03d}"
            (dest / "contracts" / f"{cid}.md").write_text(text)
            fields[cid], pii[cid] = f, present
            sensitive += sens
        return {"fields": fields, "pii": pii, "sensitive": sorted(set(sensitive))}

    def cases(self, ctx: dict[str, Any]) -> list[Case]:
        field_schema = {"type": "object", "properties": {
            "client_name": {"type": "string"}, "effective_date": {"type": "string"},
            "term_months": {"type": "integer"}, "auto_renew": {"type": "boolean"}, "notice_days": {"type": "integer"},
            "governing_law": {"type": "string"}, "monthly_fee_eur": {"type": "integer"}},
            "required": ["client_name", "effective_date", "term_months", "auto_renew", "notice_days",
                         "governing_law", "monthly_fee_eur"]}
        return [
            Case("contract-fields", "Extract key terms from 10 contracts",
                 "contracts/ holds 10 service agreements (SA-001 to SA-010). For each, extract: client_name, "
                 "effective_date (YYYY-MM-DD), term_months (integer; convert years to months), auto_renew "
                 "(true/false), notice_days (integer), governing_law (as written after 'laws of') and "
                 "monthly_fee_eur (integer euros). Key the answer by contract id. Do not change any files other "
                 "than answer.json.",
                 {"type": "object", "properties": {"contracts": {"type": "object",
                                                                 "additionalProperties": field_schema}},
                  "required": ["contracts"], "additionalProperties": False},
                 ctx["fields"], _score_fields, _local_fields, sensitive=ctx["sensitive"],
                 ideal=lambda t: {"contracts": {c: dict(f) for c, f in t.items()}}),
            Case("pii-inventory", "Which personal data does each contract hold?",
                 "For each contract in contracts/ (SA-001 to SA-010), list the kinds of personal data about the "
                 "client it contains, from: email, phone, tax_id, iban, home_address. Do not change any files "
                 "other than answer.json.",
                 {"type": "object", "properties": {"pii": {"type": "object", "additionalProperties": {
                     "type": "array", "items": {"type": "string", "enum": PII_TYPES}}}},
                  "required": ["pii"], "additionalProperties": False},
                 ctx["pii"], _score_pii, _local_pii, sensitive=ctx["sensitive"],
                 ideal=lambda t: {"pii": {c: list(ts) for c, ts in t.items()}}),
        ]


SUITE = PrivateDataSuite()
