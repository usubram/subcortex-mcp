"""Product and requirements work (non-technical): feedback themes and meeting action items.

Fixture (generated from a fixed seed): 120 customer feedback items across 8 themes, written
from varied phrasings so keyword matching alone is unreliable, plus a meeting transcript whose
action items include reassignments and things discussed but never assigned.
"""

from __future__ import annotations

import csv
import io
import os
import random
from pathlib import Path
from typing import Any

from bench.workflows.core import Case, Local, Suite, label_accuracy, norm, prf

SEED = 4242

THEMES = {
    "export_speed": "Exports or reports are slow, time out, or never finish.",
    "login": "Cannot sign in, password reset, SSO or session problems.",
    "mobile_crash": "The mobile app crashes, freezes or closes.",
    "pricing": "Confusion or complaints about plans, prices, seats or what a plan includes.",
    "billing_error": "Wrong charges, double charges, missing invoices or refunds.",
    "integration": "Requests for or problems with integrations (Slack, Jira, Salesforce, webhooks, API).",
    "dark_mode": "Requests for dark mode, themes, contrast or eye strain at night.",
    "praise": "Positive feedback with no problem or request.",
}

PHRASES = {
    "export_speed": [
        "The CSV export has been spinning for twenty minutes and still nothing.",
        "Monthly report takes forever to generate, my manager is waiting on it.",
        "Downloading our data used to take seconds, now it times out every time.",
        "Is there a way to make the analytics export faster? It's unusable with our volume.",
        "Tried exporting last quarter's records three times today, each one died halfway.",
        "Report generation is painfully slow since the update.",
    ],
    "login": [
        "I keep getting kicked back to the sign-in page after a minute.",
        "Password reset email never arrives, so I'm locked out.",
        "Our Okta SSO stopped working this morning for the whole team.",
        "It says my credentials are wrong but I just changed them yesterday.",
        "Can't get past the two-step code screen, it rejects every code.",
        "Every time I open a new tab I have to log in again.",
    ],
    "mobile_crash": [
        "The iPhone app closes itself as soon as I open a project.",
        "Android app freezes on the dashboard and I have to force quit.",
        "App crashes when I try to attach a photo.",
        "Since the latest version the app just shows a white screen and quits.",
        "On my tablet the app dies whenever I rotate the screen.",
    ],
    "pricing": [
        "I don't understand why the Team plan costs more per seat than Pro.",
        "Which plan do I need to get audit logs? The pricing page doesn't say.",
        "We were surprised the seat count includes guests. That should be clearer.",
        "Your prices went up and nobody told us what we get for it.",
        "Is the annual discount applied automatically or do I have to ask?",
    ],
    "billing_error": [
        "We were charged twice for November.",
        "The invoice shows 14 seats but we only have 9 users.",
        "I cancelled last month and still got billed.",
        "Where can I download last year's invoices? They're missing from the billing page.",
        "Refund was promised two weeks ago and it hasn't shown up on my card.",
    ],
    "integration": [
        "Please add a Jira integration so tickets sync both ways.",
        "Slack notifications stopped posting to our channel.",
        "Our Salesforce sync is duplicating contacts.",
        "Webhooks fire twice for the same event.",
        "Is there an API endpoint for bulk updates? We want to connect our ERP.",
    ],
    "dark_mode": [
        "Any plans for a dark theme? Working late is rough on the eyes.",
        "The bright white background is blinding at night.",
        "Would love a high-contrast or night mode option.",
        "Please let us switch the interface to dark colours.",
    ],
    "praise": [
        "Just wanted to say the new timeline view is fantastic.",
        "Your support team sorted us out in ten minutes, thank you!",
        "Best tool we've adopted this year, the team loves it.",
        "The onboarding checklist made setup really easy.",
    ],
}
OPENERS = ["", "Hi, ", "Hello team, ", "Quick note: ", "Ugh. ", "Hey - ", "FYI: "]
CLOSERS = ["", " Thanks.", " Please help.", " Any update?", " Cheers.", " This is the third time I'm writing."]
CHANNELS = ["email", "in-app", "chat", "app-store", "survey"]

MEETING = """Weekly product sync - 2026-03-02
Attendees: Priya (PM), Tom (eng lead), Aisha (design), Marco (support), Lena (data)

Priya: First, the export complaints. Support logged 31 tickets last week.
Marco: Mostly large CSV exports timing out.
Tom: We think it's the synchronous export path. I can look at moving it to a background job.
Priya: Let's do that. Tom, can you have a design doc for background exports by March 9?
Tom: Yes, March 9 works.

Priya: Dark mode keeps coming up in feedback.
Aisha: I have early mockups. Not ready to commit to a date.
Priya: OK, park dark mode for now. No action this week.

Lena: The pricing page confusion - I pulled the numbers, 18% of trial users visit pricing three times or more.
Priya: Lena, please write up which plan questions come up most, by March 6.
Lena: Will do.

Marco: Double-charge reports: three this month.
Tom: That might be the retry on the payment webhook.
Priya: Tom, can you check that too?
Tom: I'm swamped with exports. Can someone else take it?
Priya: Fine, Aisha has some slack? No - actually, Marco, you know the cases; pair with billing and report back by March 5.
Marco: Sure, March 5.

Aisha: For the mobile crash on photo attach, I can reproduce it on iOS 18.
Priya: Aisha, file a bug with repro steps today.
Aisha: Will do, today.

Priya: Last thing, the Jira integration request. Big customers keep asking.
Tom: I'd like an estimate before we promise anything.
Priya: Tom, estimate by March 12 then.
Tom: March 12, OK.

Priya: Someone should also update the status page copy about exports.
Marco: I'll do the status page update tomorrow.
"""
# "today" = meeting day 2026-03-02, "tomorrow" = 2026-03-03
ACTIONS = [
    ("tom", "2026-03-09", "background export design doc"),
    ("lena", "2026-03-06", "pricing questions write-up"),
    ("marco", "2026-03-05", "double charge investigation"),
    ("aisha", "2026-03-02", "file mobile crash bug"),
    ("tom", "2026-03-12", "jira integration estimate"),
    ("marco", "2026-03-03", "status page update"),
]


# WF_FEEDBACK_ITEMS scales the feedback-themes case (default 120), to measure how cost grows with input.
FEEDBACK_ITEMS = int(os.environ.get("WF_FEEDBACK_ITEMS") or 120)


def _feedback() -> tuple[list[dict[str, str]], dict[str, str]]:
    rng = random.Random(SEED)
    items, truth = [], {}
    pool = [(t, p) for t, ps in PHRASES.items() for p in ps]
    for i in range(FEEDBACK_ITEMS):
        theme, phrase = pool[i % len(pool)] if i < len(pool) else rng.choice(pool)
        text = rng.choice(OPENERS) + phrase + rng.choice(CLOSERS)
        fid = f"F{i + 1:03d}"
        items.append({"id": fid, "channel": rng.choice(CHANNELS), "text": text})
        truth[fid] = theme
    rng.shuffle(items)
    return items, truth


def _local_themes(lm: Local) -> dict[str, Any]:
    rows = list(csv.DictReader(io.StringIO(Path(lm.path("feedback.csv")).read_text())))
    labels: dict[str, str] = {}
    schema = {"type": "object", "properties": {"labels": {"type": "object", "additionalProperties": {
        "type": "string", "enum": list(THEMES)}}}, "required": ["labels"]}
    for i in range(0, len(rows), 15):
        batch = rows[i:i + 15]
        ref = lm.write(f"fb_{i}.txt", "\n".join(f"{r['id']}: {r['text']}" for r in batch))
        res = lm.ask_json([lm.path("taxonomy.md"), ref],
                          "The first file defines feedback themes. Assign each feedback item in the second file "
                          "(id: text) exactly one theme. Answer {\"labels\": {\"F001\": \"theme\", ...}} for every "
                          "id.", schema, 400, "classify")
        labels.update((res or {}).get("labels") or {})
    return {"labels": labels}


def _local_actions(lm: Local) -> dict[str, Any]:
    schema = {"type": "object", "properties": {"actions": {"type": "array", "items": {"type": "object", "properties": {
        "owner": {"type": "string"}, "due": {"type": "string"}, "task": {"type": "string"}},
        "required": ["owner", "due", "task"]}}}, "required": ["actions"]}
    res = lm.ask_json([lm.path("meetings/2026-03-02-product-sync.md")],
                      "List the action items that were actually assigned in this meeting (final owner after any "
                      "reassignment; skip things that were parked or not assigned). Owner first name, due date as "
                      "YYYY-MM-DD (the meeting is on 2026-03-02; resolve 'today'/'tomorrow'), short task.",
                      schema, 500, "extract_actions")
    return {"actions": (res or {}).get("actions") or []}


def _score_actions(a: Any, truth: list) -> dict[str, Any]:
    pred = {(norm(x.get("owner")).split()[0] if norm(x.get("owner")) else "", norm(x.get("due")))
            for x in (a or {}).get("actions") or [] if isinstance(x, dict)}
    return prf(pred, {(o, d) for o, d, _ in truth})


class ProductSuite(Suite):
    name = "product"
    workflow = "Product and requirements work"
    persona = "PMs, analysts, non-technical teams"
    description = "Turn raw customer feedback and meeting notes into structured, actionable input."

    def build(self, dest: Path) -> dict[str, Any]:
        items, truth = _feedback()
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=["id", "channel", "text"])
        w.writeheader()
        w.writerows(items)
        (dest / "feedback.csv").write_text(buf.getvalue())
        (dest / "taxonomy.md").write_text("# Feedback themes\n\n" + "\n".join(
            f"- `{k}`: {v}" for k, v in THEMES.items()) + "\n")
        (dest / "meetings").mkdir(exist_ok=True)
        (dest / "meetings" / "2026-03-02-product-sync.md").write_text(MEETING)
        return {"labels": truth}

    def cases(self, ctx: dict[str, Any]) -> list[Case]:
        return [
            Case("feedback-themes", f"Sort {FEEDBACK_ITEMS} feedback items into themes",
                 f"feedback.csv holds {FEEDBACK_ITEMS} customer feedback items. Assign every item exactly one theme from "
                 "taxonomy.md (use the theme keys). Do not change any files other than answer.json.",
                 {"type": "object", "properties": {"labels": {"type": "object", "additionalProperties": {
                     "type": "string", "enum": list(THEMES)}}}, "required": ["labels"], "additionalProperties": False},
                 ctx["labels"], lambda a, t: label_accuracy((a or {}).get("labels") or {}, t), _local_themes,
                 ideal=lambda t: {"labels": dict(t)}),
            Case("meeting-actions", "Extract the action items from a meeting",
                 "meetings/2026-03-02-product-sync.md is a meeting transcript. List the action items that were "
                 "actually assigned: the final owner (first name) after any reassignment, the due date as "
                 "YYYY-MM-DD (the meeting is on 2026-03-02, so resolve 'today' and 'tomorrow'), and a short task "
                 "description. Leave out anything parked or not assigned. Do not change any files other than "
                 "answer.json.",
                 {"type": "object", "properties": {"actions": {"type": "array", "items": {"type": "object",
                  "properties": {"owner": {"type": "string"}, "due": {"type": "string"}, "task": {"type": "string"}},
                  "required": ["owner", "due", "task"]}}}, "required": ["actions"], "additionalProperties": False},
                 ACTIONS, _score_actions, _local_actions,
                 ideal=lambda t: {"actions": [{"owner": o.title(), "due": d, "task": k} for o, d, k in t]}),
        ]


SUITE = ProductSuite()
