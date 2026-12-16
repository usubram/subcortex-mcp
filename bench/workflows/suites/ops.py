"""Operations and support: incident root cause from logs, and ticket routing to runbooks.

Fixture (generated from a fixed seed):
- 30 minutes of logs from four services (gateway, orders, payments, inventory), ~4k lines. At
  14:07:12 payments exhausts its database pool; orders then times out calling payments and the
  gateway returns 502s. Red herrings: an earlier unrelated inventory error that recovered, and
  warnings that are noisy but harmless.
- 40 support tickets and a runbook with 8 sections; each ticket belongs to one section.
"""

from __future__ import annotations

import random
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from bench.workflows.core import Case, Local, Suite, label_accuracy, norm

SEED = 31337
START = datetime(2026, 3, 2, 13, 45, 0)
INCIDENT = datetime(2026, 3, 2, 14, 7, 12)

RUNBOOK = {
    "RB-01": ("Password reset", "User cannot reset or does not receive the reset email."),
    "RB-02": ("Refund delays", "Refund approved but not received after 5 business days."),
    "RB-03": ("Lost two-factor device", "User lost the phone or authenticator used for 2FA."),
    "RB-04": ("Export stuck", "A data export or report has not finished after 30 minutes."),
    "RB-05": ("Card declined", "Payment card declined at checkout or renewal."),
    "RB-06": ("Account deletion", "User asks to delete their account and data."),
    "RB-07": ("Invoice copy", "User needs a copy of an old invoice or a corrected invoice."),
    "RB-08": ("API rate limit", "Integration gets 429 Too Many Requests responses."),
}
TICKETS = {
    "RB-01": ["I clicked forgot password four times and no email came.", "Reset link says it expired immediately.",
              "Can't reset my password, the email goes nowhere.", "The password reset page just reloads."],
    "RB-02": ["You approved my refund on the 3rd and I still don't have it.", "Where is my refund? It's been 9 days.",
              "Refund status says completed but my bank shows nothing.", "Still waiting on the money back you promised."],
    "RB-03": ["I got a new phone and lost my authenticator codes.", "My phone was stolen and it had my 2FA app.",
              "Can't log in, the two-factor device is gone.", "Switched phones, now the six-digit codes don't work."],
    "RB-04": ["My export has been 'processing' since this morning.", "The quarterly report never finishes generating.",
              "Data download stuck at 95% for an hour.", "Export job is hanging, nothing in my inbox."],
    "RB-05": ["My card keeps getting declined at renewal.", "Checkout says payment failed but the card is fine.",
              "Visa declined twice today, other sites work.", "Renewal payment rejected, card has funds."],
    "RB-06": ["Please delete my account and everything you have on me.", "I want my data erased under GDPR.",
              "How do I close my account permanently?", "Remove my profile and all my data please."],
    "RB-07": ["I need a copy of my March invoice for accounting.", "Our invoice has the wrong company address on it.",
              "Can you resend last year's invoices?", "Accountant needs a VAT invoice for order 1182."],
    "RB-08": ["Our integration is getting 429 errors since noon.", "API calls fail with Too Many Requests.",
              "The sync job hits a rate limit every hour.", "We're being throttled by your API, how do we raise it?"],
}


def _logs() -> dict[str, list[str]]:
    rng = random.Random(SEED)
    logs: dict[str, list[tuple[datetime, str]]] = {s: [] for s in ("gateway", "orders", "payments", "inventory")}
    t = START
    end = START + timedelta(minutes=30)
    req = 0
    while t < end:
        t += timedelta(milliseconds=rng.randint(150, 900))
        req += 1
        rid = f"r{req:06d}"
        broken = t >= INCIDENT and t < INCIDENT + timedelta(minutes=9)
        path = rng.choice(["/api/orders", "/api/orders", "/api/cart", "/api/products", "/api/checkout"])
        if path in ("/api/orders", "/api/checkout") and broken and rng.random() < 0.7:
            logs["payments"].append((t, f"ERROR payments db: connection pool exhausted (max=20, waiting=37) "
                                        f"req={rid}"))
            logs["orders"].append((t + timedelta(seconds=3), f"ERROR orders upstream timeout calling payments "
                                                             f"after 3000ms req={rid}"))
            logs["gateway"].append((t + timedelta(seconds=3, milliseconds=40),
                                    f"ERROR gateway 502 {path} upstream=orders req={rid}"))
            continue
        ms = rng.randint(20, 180)
        logs["gateway"].append((t, f"INFO gateway 200 {path} {ms}ms req={rid}"))
        if path in ("/api/orders", "/api/checkout"):
            logs["orders"].append((t, f"INFO orders created order for req={rid} in {ms - 5}ms"))
            logs["payments"].append((t, f"INFO payments authorized amount={rng.randint(5, 400)}.{rng.randint(0, 99):02d} "
                                        f"req={rid} pool_in_use={rng.randint(3, 14)}/20"))
        else:
            logs["inventory"].append((t, f"INFO inventory lookup sku=SKU-{rng.randint(1000, 9999)} hit={rng.random() < 0.8}"))
        if rng.random() < 0.03:
            logs["inventory"].append((t, f"WARN inventory cache miss ratio {rng.randint(22, 35)}% above 20%"))
        if rng.random() < 0.01:
            logs["gateway"].append((t, "WARN gateway slow client upload > 2s"))
    # red herring: unrelated inventory failure that recovered 17 minutes before the incident
    herring = datetime(2026, 3, 2, 13, 50, 4)
    logs["inventory"].append((herring, "ERROR inventory failed to refresh feature flags: timeout"))
    logs["inventory"].append((herring + timedelta(seconds=30), "INFO inventory feature flags refreshed"))
    out = {}
    for svc, entries in logs.items():
        entries.sort(key=lambda e: e[0])
        out[svc] = [f"{ts.strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3]}Z {msg}" for ts, msg in entries]
    return out


def _tickets() -> tuple[list[tuple[str, str]], dict[str, str]]:
    rng = random.Random(SEED + 1)
    items = [(sec, text) for sec, texts in TICKETS.items() for text in texts]
    items += [(sec, text) for sec, texts in TICKETS.items() for text in rng.sample(texts, 1)]
    rng.shuffle(items)
    tickets, truth = [], {}
    for i, (sec, text) in enumerate(items):
        tid = f"T{i + 1:03d}"
        greeting = rng.choice(["", "Hi, ", "Hello, ", "Urgent: "])
        tickets.append((tid, greeting + text))
        truth[tid] = sec
    return tickets, truth


def _score_rca(a: Any, truth: dict[str, Any]) -> dict[str, Any]:
    a = a or {}
    svc_ok = norm(a.get("root_cause_service")) == truth["service"]
    t_ok = False
    m = re.search(r"(\d{2}):(\d{2}):(\d{2})", str(a.get("first_error_at") or ""))
    w = re.search(r"(\d{2}):(\d{2}):(\d{2})", truth["first_error_at"])
    if m and w:
        got = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        want = int(w.group(1)) * 3600 + int(w.group(2)) * 60 + int(w.group(3))
        t_ok = abs(got - want) <= 5
    ev_ok = "pool" in norm(a.get("cause"))
    return {"quality": round(0.5 * svc_ok + 0.3 * t_ok + 0.2 * ev_ok, 4), "service_ok": svc_ok,
            "time_ok": t_ok, "cause_ok": ev_ok}


def _local_rca(lm: Local) -> dict[str, Any]:
    # deterministic pre-filter (what any operator would do first): keep only ERROR and WARN lines
    notable = []
    for svc in ("gateway", "orders", "payments", "inventory"):
        notable += [ln for ln in Path(lm.path(f"logs/{svc}.log")).read_text().splitlines()
                    if " ERROR " in ln or " WARN " in ln]
    notable.sort()
    summaries = []
    schema = {"type": "object", "properties": {"events": {"type": "array", "items": {"type": "object", "properties": {
        "first_at": {"type": "string"}, "service": {"type": "string"}, "what": {"type": "string"},
        "count": {"type": "integer"}}, "required": ["first_at", "service", "what"]}}}, "required": ["events"]}
    for i in range(0, len(notable), 120):
        ref = lm.write(f"notable_{i}.log", "\n".join(notable[i:i + 120]))
        res = lm.ask_json([ref], "Group these log lines into at most 6 distinct problems. For each: the time of "
                          "its first line (HH:MM:SS), the service, what happened, and how many lines.", schema, 900,
                          "log_triage")
        summaries += (res or {}).get("events") or []
    ref = lm.write("summaries.txt", "\n".join(f"{e.get('first_at')} {e.get('service')}: {e.get('what')} "
                                              f"(x{e.get('count', '?')})" for e in summaries))
    final = lm.ask_json([ref], "These are grouped problems from four services' logs (gateway calls orders, orders "
                        "calls payments). Which service caused the incident, when did its first error happen "
                        "(HH:MM:SS), and what was the cause? Ignore problems that recovered on their own.",
                        {"type": "object", "properties": {"root_cause_service": {"type": "string"},
                                                          "first_error_at": {"type": "string"},
                                                          "cause": {"type": "string"}},
                         "required": ["root_cause_service", "first_error_at", "cause"]}, 200, "log_triage")
    return final or {}


def _local_tickets(lm: Local) -> dict[str, Any]:
    lines = Path(lm.path("tickets.txt")).read_text().splitlines()
    out: dict[str, str] = {}
    schema = {"type": "object", "properties": {"routes": {"type": "object", "additionalProperties": {
        "type": "string", "enum": list(RUNBOOK)}}}, "required": ["routes"]}
    for i in range(0, len(lines), 10):
        ref = lm.write(f"t_{i}.txt", "\n".join(lines[i:i + 10]))
        res = lm.ask_json([lm.path("RUNBOOK.md"), ref], "The first file is a runbook with sections RB-01..RB-08. "
                          "Route each ticket in the second file (id: text) to one section. Answer "
                          "{\"routes\": {\"T001\": \"RB-05\", ...}} for every ticket id.", schema, 250, "classify")
        out.update((res or {}).get("routes") or {})
    return {"routes": out}


class OpsSuite(Suite):
    name = "ops"
    workflow = "Operations and support"
    persona = "SRE, support"
    description = "Find an incident's root cause across services; route support tickets to runbooks."

    def build(self, dest: Path) -> dict[str, Any]:
        (dest / "logs").mkdir(exist_ok=True)
        for svc, lines in _logs().items():
            (dest / "logs" / f"{svc}.log").write_text("\n".join(lines) + "\n")
        first = next(ln for ln in (dest / "logs" / "payments.log").read_text().splitlines() if " ERROR " in ln)
        tickets, truth = _tickets()
        (dest / "tickets.txt").write_text("\n".join(f"{tid}: {text}" for tid, text in tickets) + "\n")
        (dest / "RUNBOOK.md").write_text("# Support runbook\n\n" + "\n\n".join(
            f"## {k} {title}\n\nUse when: {when}" for k, (title, when) in RUNBOOK.items()) + "\n")
        return {"routes": truth, "first_error_at": first[11:19]}

    def cases(self, ctx: dict[str, Any]) -> list[Case]:
        return [
            Case("incident-rca", "What caused the incident?",
                 "Between 13:45 and 14:15 on 2026-03-02 users saw errors. logs/ holds the logs of four services "
                 "(gateway calls orders, orders calls payments; inventory is separate). Find the service that "
                 "caused the incident, the time of its first error (HH:MM:SS), and the cause. Ignore problems that "
                 "recovered on their own. Do not change any files other than answer.json.",
                 {"type": "object", "properties": {"root_cause_service": {"type": "string"},
                                                   "first_error_at": {"type": "string"}, "cause": {"type": "string"}},
                  "required": ["root_cause_service", "first_error_at", "cause"], "additionalProperties": False},
                 {"service": "payments", "first_error_at": ctx["first_error_at"]}, _score_rca, _local_rca,
                 ideal=lambda t: {"root_cause_service": "payments", "first_error_at": t["first_error_at"],
                                  "cause": "database connection pool exhausted"}),
            Case("ticket-routing", "Route 40 support tickets to runbook sections",
                 "tickets.txt holds 40 support tickets (id: text). Route each one to exactly one section of "
                 "RUNBOOK.md (RB-01 to RB-08). Do not change any files other than answer.json.",
                 {"type": "object", "properties": {"routes": {"type": "object", "additionalProperties": {
                     "type": "string", "enum": list(RUNBOOK)}}}, "required": ["routes"], "additionalProperties": False},
                 ctx["routes"], lambda a, t: label_accuracy((a or {}).get("routes") or {}, t), _local_tickets,
                 ideal=lambda t: {"routes": dict(t)}),
        ]


SUITE = OpsSuite()
