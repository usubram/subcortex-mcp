"""Session outcomes: fully loaded cost per successful outcome, and the holdout comparison.

Per client session, from Claude Code's own telemetry plus the ledger:

    CPSO   = C_cloud / max(1, K)
    FCPSO  = (C_cloud + C_local + h · c_eng · B) / max(1, K)     reported at h = 1 and h = 0

C_cloud is measured spend (sum of api_request cost), C_local the ledger's local cost for the
session's delegations, B agent-busy seconds (each prompt to the end of its turn), and K
successful outcomes (commits, or commits + pull requests).

Across sessions, the two holdout arms are compared on mean log FCPSO with a Welch 95% interval.
The difference between arms is the measured gain; per-call N and Θ are estimates checked
against it. The report also gives the observed log-cost spread and the sessions per arm it
implies for detecting a 20% change, so the proposal's 110–200 sizing can be checked.
"""

from __future__ import annotations

import math
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from subcortex.client_telemetry import session_summaries
from subcortex.config import SubcortexConfig
from subcortex.holdout import HOLDOUT, TREATMENT, arm_for
from subcortex.ledger import WINDOW_SECONDS, build_ledger_report
from subcortex.telemetry import TelemetryStore

MIN_SESSIONS_PER_ARM = 20
Z95 = 1.959964
Z80 = 0.841621


def _welch(a: list[float], b: list[float]) -> dict[str, Any] | None:
    """Difference of means b − a with a normal-approximation Welch 95% interval."""
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = statistics.variance(a), statistics.variance(b)
    se = math.sqrt(va / len(a) + vb / len(b))
    diff = statistics.fmean(b) - statistics.fmean(a)
    return {"diff": diff, "lo": diff - Z95 * se, "hi": diff + Z95 * se, "se": se}


def required_sessions_per_arm(sd_log: float, change: float = 0.20) -> int:
    """Sessions per arm to detect a `change` shift in cost per outcome (95% / 80% power)."""
    effect = abs(math.log(1.0 - change))
    return math.ceil(2 * (Z95 + Z80) ** 2 * sd_log**2 / effect**2)


def build_outcomes_report(
    store: TelemetryStore,
    config: SubcortexConfig,
    *,
    window: str = "30d",
    outcome: str = "commits",
    now: float | None = None,
) -> dict[str, Any]:
    now_ts = now if now is not None else time.time()
    span = WINDOW_SECONDS.get(window) if window != "session" else None
    since = (now_ts - span) if span else None
    summaries = session_summaries(store, since=since)

    ledger = build_ledger_report(store, config, window="all", include_calls=True, now=now_ts)
    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ledger["calls"]:
        by_session[row["session"]].append(row)

    c_eng = config.engineer_cost_per_hour / 3600.0
    sessions: list[dict[str, Any]] = []
    for sid, s in summaries.items():
        calls = by_session.get(sid, [])
        c_local = sum(float(r["usd"]["local_cost"] or 0.0) for r in calls)
        k = s["commits"] + (s["pull_requests"] if outcome == "commits_and_prs" else 0)
        denom = max(1, k)
        busy_cost = c_eng * s["busy_seconds"]
        sessions.append(
            {
                "session": sid,
                "arm": arm_for(sid, config.holdout_rate),
                "started_at": datetime.fromtimestamp(s["first_ts"], tz=timezone.utc).isoformat()
                if s["first_ts"] else None,
                **s,
                "outcomes_K": k,
                "delegations": len(calls),
                "delegation_successes": sum(r["s"] for r in calls),
                "delegation_blocked_seconds": round(sum(r["seconds"]["W_blk"] for r in calls), 3),
                "local_cost_usd": round(c_local, 6),
                "ledger_N_B1_usd": round(sum(float(r["usd"]["B1"]["N"] or 0.0) for r in calls), 6),
                "ledger_theta_h1_usd": round(sum(float(r["usd"]["B1"]["theta_h1"] or 0.0) for r in calls), 6),
                "CPSO_usd": round(s["cost_usd"] / denom, 6),
                "FCPSO_h1_usd": round((s["cost_usd"] + c_local + busy_cost) / denom, 6),
                "FCPSO_h0_usd": round((s["cost_usd"] + c_local) / denom, 6),
                "busy_seconds_per_outcome": round(s["busy_seconds"] / denom, 1),
            }
        )
    sessions.sort(key=lambda x: x["first_ts"] or 0.0, reverse=True)

    arms: dict[str, dict[str, Any]] = {}
    for arm in (TREATMENT, HOLDOUT):
        rows = [r for r in sessions if r["arm"] == arm]
        cost = sum(r["cost_usd"] for r in rows)
        local = sum(r["local_cost_usd"] for r in rows)
        busy = sum(r["busy_seconds"] for r in rows)
        k = sum(r["outcomes_K"] for r in rows)
        logs = [math.log(r["FCPSO_h1_usd"]) for r in rows if r["FCPSO_h1_usd"] > 0]
        n = len(rows)
        arms[arm] = {
            "sessions": n,
            "outcomes_K": k,
            "cost_usd": round(cost, 6),
            "CPSO_usd": round(cost / max(1, k), 6) if n else None,
            "FCPSO_h1_usd": round((cost + local + c_eng * busy) / max(1, k), 6) if n else None,
            "FCPSO_h0_usd": round((cost + local) / max(1, k), 6) if n else None,
            "busy_seconds_per_outcome": round(busy / max(1, k), 1) if n else None,
            "compactions_per_session": round(sum(r["compactions"] for r in rows) / n, 3) if n else None,
            "rate_limit_errors_per_session": round(sum(r["rate_limit_errors"] for r in rows) / n, 3) if n else None,
            "sd_log_FCPSO": round(statistics.stdev(logs), 3) if len(logs) >= 2 else None,
            "_logs": logs,
        }

    comparison: dict[str, Any] = {"status": "holdout_disabled" if config.holdout_rate <= 0 else "insufficient_data"}
    t, h = arms[TREATMENT], arms[HOLDOUT]
    welch = _welch(h["_logs"], t["_logs"])
    if welch is not None:
        ratio = {
            "treatment_over_holdout": round(math.exp(welch["diff"]), 4),
            "ci95": [round(math.exp(welch["lo"]), 4), round(math.exp(welch["hi"]), 4)],
        }
        enough = t["sessions"] >= MIN_SESSIONS_PER_ARM and h["sessions"] >= MIN_SESSIONS_PER_ARM
        comparison = {
            "status": "ok" if enough else "insufficient_data",
            "metric": "geometric mean FCPSO (h = 1), treatment ÷ holdout; below 1 means delegation lowers cost",
            **ratio,
            "significant": bool(welch["hi"] < 0 or welch["lo"] > 0),
        }
    sds = [x for x in (t["sd_log_FCPSO"], h["sd_log_FCPSO"]) if x is not None]
    if sds:
        sd = max(sds)
        comparison["observed_sd_log"] = sd
        comparison["sessions_per_arm_for_20pct"] = required_sessions_per_arm(sd)
    for arm in arms.values():
        arm.pop("_logs", None)

    return {
        "window": window,
        "generated_at": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
        "outcome_definition": "commits" if outcome == "commits" else "commits + pull requests",
        "holdout_rate": config.holdout_rate,
        "engineer_cost_per_second": round(c_eng, 6),
        "arms": arms,
        "comparison": comparison,
        "sessions": sessions,
    }
