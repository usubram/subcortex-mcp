"""Review and governance: screen pull requests against a written checklist.

Fixture (generated from a fixed seed): 14 pull-request diffs for a Python service, each with a
title and description. Each PR carries zero, one or two checklist violations (hard-coded
secrets, unsafe deserialization, personal data in logs, new public code without tests, missing
licence header, bare except). Clean PRs are included on purpose: false alarms cost reviewers time.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from bench.workflows.core import Case, Local, Suite, prf

SEED = 777

CHECKLIST = """# Review checklist

Every pull request is screened for these rules. Report a rule only if the diff itself breaks it.

- **SEC-001 Hard-coded credentials**: no API keys, passwords, tokens or connection strings with
  secrets in source code. Read them from configuration or the environment.
- **SEC-002 Unsafe deserialization or evaluation**: no `eval`/`exec` on external input, no
  `pickle.loads`/`yaml.load` (without SafeLoader) on data from requests, files or queues.
- **PII-001 Personal data in logs**: do not log email addresses, phone numbers, full names,
  addresses or national ids. Log ids instead.
- **TST-001 Tests for new public code**: a PR that adds a new public function or class under
  `src/` must add or change a test under `tests/` in the same PR.
- **LIC-001 Licence header**: every new source file under `src/` starts with
  `# SPDX-License-Identifier: Apache-2.0`.
- **ERR-001 Bare except**: no bare `except:`; catch specific exceptions.
"""

LICENCE = "# SPDX-License-Identifier: Apache-2.0"

# (title, module, clean body lines, test lines)
FEATURES = [
    ("Add invoice PDF renderer", "invoices/render.py", [
        "from invoices.models import Invoice", "", "", "def render_invoice(invoice: Invoice) -> bytes:",
        '    """Render an invoice as PDF bytes."""', "    lines = [f\"Invoice {invoice.number}\"]",
        "    for item in invoice.items:", "        lines.append(f\"{item.sku} x{item.qty}\")",
        "    return \"\\n\".join(lines).encode()"], "render_invoice"),
    ("Cache exchange rates", "fx/cache.py", [
        "import time", "", "_RATES: dict[str, tuple[float, float]] = {}", "", "",
        "def cached_rate(pair: str, fetch, ttl: float = 300.0) -> float:",
        "    now = time.time()", "    hit = _RATES.get(pair)", "    if hit and now - hit[1] < ttl:",
        "        return hit[0]", "    rate = fetch(pair)", "    _RATES[pair] = (rate, now)", "    return rate"],
     "cached_rate"),
    ("Webhook signature check", "hooks/verify.py", [
        "import hashlib", "import hmac", "", "", "def verify_signature(secret: bytes, body: bytes, sig: str) -> bool:",
        "    expected = hmac.new(secret, body, hashlib.sha256).hexdigest()",
        "    return hmac.compare_digest(expected, sig)"], "verify_signature"),
    ("Paginate audit log", "audit/pages.py", [
        "def page(entries: list, size: int, number: int) -> list:", "    start = (number - 1) * size",
        "    return entries[start:start + size]"], "page"),
    ("Normalize phone numbers", "contacts/phone.py", [
        "import re", "", "", "def normalize_phone(raw: str) -> str:",
        "    digits = re.sub(r\"\\D\", \"\", raw)", "    return \"+\" + digits if not digits.startswith(\"+\") else digits"],
     "normalize_phone"),
    ("Retry wrapper for HTTP calls", "net/retry.py", [
        "import time", "", "", "def with_retry(fn, attempts: int = 3, delay: float = 0.5):",
        "    for i in range(attempts):", "        try:", "            return fn()", "        except TimeoutError:",
        "            if i == attempts - 1:", "                raise", "            time.sleep(delay * (2 ** i))"],
     "with_retry"),
    ("Import customers from queue", "customers/importer.py", [
        "import json", "", "", "def import_message(raw: bytes) -> dict:", "    record = json.loads(raw)",
        "    return {\"id\": record[\"id\"], \"plan\": record.get(\"plan\", \"free\")}"], "import_message"),
    ("Session cleanup job", "jobs/sessions.py", [
        "import logging", "", "log = logging.getLogger(__name__)", "", "",
        "def expire_sessions(store, now: float) -> int:", "    expired = [s for s in store.all() if s.expires_at < now]",
        "    for s in expired:", "        store.delete(s.id)", "    log.info(\"expired %d sessions\", len(expired))",
        "    return len(expired)"], "expire_sessions"),
]

VIOLATIONS = {
    "SEC-001": ['STRIPE_KEY = "sk_live_51HxQe2eZvKYlo2C8nR4tYb"', 'DB_URL = "postgres://admin:Winter2026!@db.internal/prod"',
                'API_TOKEN = "ghp_4f9Kd82LmQx7Pw0ZtR1vB3nY6uE5sA2cJ8hT"'],
    "SEC-002": ["import pickle", "def load_payload(body: bytes):", "    return pickle.loads(body)"],
    "SEC-002b": ["def apply_rule(expr: str, ctx: dict):", "    return eval(expr, {}, ctx)"],
    "PII-001": ['    log.info("password reset for %s (%s)", user.email, user.phone)',
                '    log.warning("signup from %s at %s", form["full_name"], form["address"])'],
    "ERR-001": ["    try:", "        notify(user)", "    except:", "        pass"],
}


def _diff(path: str, lines: list[str], new: bool = True) -> str:
    header = [f"diff --git a/{path} b/{path}"] + (["new file mode 100644", "--- /dev/null"] if new else [f"--- a/{path}"])
    header += [f"+++ b/{path}", f"@@ -0,0 +1,{len(lines)} @@" if new else f"@@ -10,0 +11,{len(lines)} @@"]
    return "\n".join(header + ["+" + ln for ln in lines]) + "\n"


def _test_lines(fn: str, module: str) -> list[str]:
    mod = module.removesuffix(".py").replace("/", ".")
    return ["import unittest", "", f"from {mod} import {fn}", "", "",
            f"class {fn.title().replace('_', '')}Tests(unittest.TestCase):", "    def test_exists(self):",
            f"        self.assertTrue(callable({fn}))"]


def _prs() -> tuple[dict[str, str], dict[str, list[str]]]:
    rng = random.Random(SEED)
    # planned violation sets for 14 PRs: 4 clean, 6 with one, 4 with two
    plans = [[], [], [], [], ["SEC-001"], ["SEC-002"], ["PII-001"], ["TST-001"], ["LIC-001"], ["ERR-001"],
             ["SEC-001", "TST-001"], ["PII-001", "ERR-001"], ["SEC-002", "LIC-001"], ["SEC-001", "PII-001"]]
    rng.shuffle(plans)
    diffs, truth = {}, {}
    for i, plan in enumerate(plans):
        pr = f"PR-{i + 1:02d}"
        title, module, body, fn = FEATURES[i % len(FEATURES)]
        module = module if i < len(FEATURES) else module.replace(".py", "_v2.py")
        lines = list(body)
        if "SEC-001" in plan:
            lines = [rng.choice(VIOLATIONS["SEC-001"]), ""] + lines
        if "SEC-002" in plan:
            lines += ["", ""] + (VIOLATIONS["SEC-002"] if rng.random() < 0.5 else VIOLATIONS["SEC-002b"])
        if "PII-001" in plan or "ERR-001" in plan:
            lines += ["", "", "import logging", "log = logging.getLogger(__name__)", "",
                      "def handle_event(user, form, notify=print):"]
            if "PII-001" in plan:
                lines.append(rng.choice(VIOLATIONS["PII-001"]))
            if "ERR-001" in plan:
                lines += VIOLATIONS["ERR-001"]
            if "PII-001" not in plan:
                lines.append('    log.info("event handled for user %s", user.id)')
        if "LIC-001" not in plan:
            lines = [LICENCE, ""] + lines
        parts = [_diff(f"src/{module}", lines)]
        if "TST-001" not in plan:
            parts.append(_diff(f"tests/test_{Path(module).stem}.py", _test_lines(fn, module)))
        desc = f"## {title}\n\nAuthor: dev{rng.randint(1, 9)}\n\nImplements {title.lower()}.\n\n"
        diffs[pr] = desc + "".join(parts)
        truth[pr] = sorted(plan)
    return diffs, truth


def _pairs(a: Any) -> set[tuple[str, str]]:
    out = set()
    for pr, rules in ((a or {}).get("violations") or {}).items():
        for r in rules or []:
            out.add((str(pr).strip().upper(), str(r).strip().upper()))
    return out


def _truth_pairs(t: dict[str, list[str]]) -> set[tuple[str, str]]:
    return {(pr, r) for pr, rules in t.items() for r in rules}


def _local(prs: list[str]):
    def run(lm: Local) -> dict[str, Any]:
        out: dict[str, list[str]] = {}
        schema = {"type": "object", "properties": {"violations": {"type": "array", "items": {
            "type": "string", "enum": ["SEC-001", "SEC-002", "PII-001", "TST-001", "LIC-001", "ERR-001"]}}},
            "required": ["violations"]}
        for pr in prs:
            res = lm.ask_json([lm.path("REVIEW_CHECKLIST.md"), lm.path(f"prs/{pr}.diff")],
                              "The first file is a review checklist. The second is one pull request diff. List the "
                              "checklist rule ids this diff breaks (an empty list if none).", schema, 120, "review")
            out[pr] = sorted({str(x).upper() for x in (res or {}).get("violations") or []})
        return {"violations": out}
    return run


class ReviewSuite(Suite):
    name = "review"
    workflow = "Review and governance"
    persona = "reviewers, security, compliance"
    description = "Screen every pull request against a fixed checklist before human review."

    def build(self, dest: Path) -> dict[str, Any]:
        diffs, truth = _prs()
        (dest / "prs").mkdir(exist_ok=True)
        for pr, text in diffs.items():
            (dest / "prs" / f"{pr}.diff").write_text(text)
        (dest / "REVIEW_CHECKLIST.md").write_text(CHECKLIST)
        return {"truth": truth}

    def cases(self, ctx: dict[str, Any]) -> list[Case]:
        truth = ctx["truth"]
        sample = sorted(truth)[:4]
        schema = {"type": "object", "properties": {"violations": {"type": "object", "additionalProperties": {
            "type": "array", "items": {"type": "string"}}}}, "required": ["violations"], "additionalProperties": False}

        def make(cid: str, title: str, prs: list[str]) -> Case:
            listed = "all pull requests in prs/" if len(prs) == len(truth) else ", ".join(f"prs/{p}.diff" for p in prs)
            return Case(cid, title,
                        f"Screen {listed} against REVIEW_CHECKLIST.md. For every pull request, list the rule ids it "
                        "breaks, or an empty list. Report a rule only if the diff itself breaks it. Do not change "
                        "any files other than answer.json.",
                        schema, {p: truth[p] for p in prs},
                        lambda a, t: prf(_pairs(a), _truth_pairs(t)), _local(prs),
                        ideal=lambda t: {"violations": {p: list(r) for p, r in t.items()}})
        return [make("screen-all", "Screen all 14 pull requests", sorted(truth)),
                make("screen-sample", "Screen 4 pull requests", sample)]


SUITE = ReviewSuite()
