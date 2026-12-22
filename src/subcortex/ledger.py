"""Phase 0 outcome ledger: per-call net cost avoided (N), time value (Θ) and their sum.

Implements the proposal's Telemetry section for the read path (`ask`):

    G   = R · p_in                                   gross cost avoided (B1: frontier inline)
    O   = S · p_out + L · p_in + e + g · t_gpu        overhead
    N   = s · G − O                                   a failure can only cost money
    Θ   = h · c_eng · (s · W_cf − W_blk)              engineer time, reported at h = 1 and h = 0
    N_total = N + Θ

Against B2 (a cheap cloud worker), the spec and result are paid on both routes, so they only
count when the local call fails:

    G₂  = R · w_in + A · w_out                        what the worker would have cost
    N₂  = s · G₂ − (e + g · t_gpu) − (1 − s) · (S · p_out + L · p_in)

Terms are resolved when the report is built, not when the call is recorded, because some are
only known later: whether a retry superseded the call, whether it was escalated, and whether
the cloud read the same files itself. Every term carries a provenance label so a report never
mixes measured and modelled numbers silently:

    measured   observed directly (protocol-boundary bytes and seconds, runtime timings)
    estimated  measured bytes converted to cloud tokens with a calibrated bytes-per-token
    legacy     reconstructed for rows recorded before Phase 0 instrumentation existed
    assumed    a configured constant standing in for a client-side measurement
    allocated  a shared cost divided by usage (amortized hardware)
    unset      not configured; contributes 0 and is reported as such
    unverified the native-read hook is not installed, so R assumes the cloud read nothing
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from subcortex.client_telemetry import session_rates
from subcortex.config import SubcortexConfig
from subcortex.telemetry import TelemetryStore, _parse_file_spec, _parse_files_json

# Bytes of v0.1 `run_local_llm` JSON envelope around the model's answer (usage, performance, roi,
# quality fields), measured on v0.1's payload. Only used for rows recorded before tool_io.
LEGACY_RESULT_ENVELOPE_BYTES = 1150
# Bytes of the v2 `ask` envelope around the answer (call_id, status, model, tokens, latency),
# compact JSON, measured. Used for ask calls made outside MCP, where tool_io is not recorded.
ASK_RESULT_ENVELOPE_BYTES = 200
# JSON keys and punctuation around `instruction` and `file_paths` in a v0.1 call's arguments.
LEGACY_ARGS_OVERHEAD_BYTES = 60
LEGACY_ERROR_RESULT_BYTES = 300

DEGENERATE_COMPLETION_FLOOR = 15
ESCALATION_REASON_CODES = frozenset({"prior_low_quality"})

WINDOW_SECONDS: dict[str, float | None] = {
    "session": None,
    "1h": 3600.0,
    "24h": 86400.0,
    "7d": 7 * 86400.0,
    "30d": 30 * 86400.0,
    "all": None,
}

GROUP_BY = ("task_class", "model", "session", "day")


# -- Pure helpers ------------------------------------------------------------------------


def wilson_lower_bound(successes: int, n: int, z: float = 1.96) -> float | None:
    """95% Wilson score lower bound of a success rate."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / denom)


def _interval_jaccard(a: tuple[int, float], b: tuple[int, float]) -> float:
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    if lo > hi:
        return 0.0
    if math.isinf(a[1]) or math.isinf(b[1]):
        # One side is the whole file or open-ended and they overlap: same work.
        return 1.0
    inter = hi - lo + 1
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union if union > 0 else 0.0


def span_jaccard(specs_a: list[str], specs_b: list[str]) -> float:
    """Line-aware Jaccard overlap of two calls' file specs.

    Per shared path, the overlap of its line ranges (a whole file overlaps anything on that
    file); summed over shared paths and divided by the number of distinct paths. Two slices of
    one file that do not overlap score 0, so chunking a large file is not mistaken for a retry.
    """
    def spans(specs: list[str]) -> dict[str, list[tuple[int, float]]]:
        out: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for raw in specs:
            path, start, end = _parse_file_spec(raw)
            out[path].append((start or 1, float(end) if end is not None else math.inf))
        return out

    sa, sb = spans(specs_a), spans(specs_b)
    paths = set(sa) | set(sb)
    if not paths:
        return 0.0
    total = 0.0
    for path in set(sa) & set(sb):
        total += max(_interval_jaccard(x, y) for x in sa[path] for y in sb[path])
    return total / len(paths)


def _file_matches(path: str, candidate: str) -> bool:
    cand = candidate.strip()
    if not cand:
        return False
    if path == cand or os.path.realpath(cand) == path:
        return True
    if "/" not in cand:
        return os.path.basename(path) == cand
    return path.endswith("/" + cand.lstrip("./"))


# -- Per-call resolution -----------------------------------------------------------------


@dataclass
class LedgerCall:
    call_id: int
    created_at: float
    group: str
    linked: bool
    task_class: str | None
    model: str
    status: str
    error_type: str | None
    specs: list[str]
    file_bytes: dict[str, int]
    bytes_returned: int
    completion_tokens: int
    output_format: str | None
    finish_reason: str | None
    stored_degenerate: bool
    stored_degenerate_reason: str | None
    citations_total: int | None
    citations_verified: int | None
    call_key: str | None
    args_bytes: int
    result_bytes: int
    blocked_seconds: float
    gpu_seconds: float
    prov: dict[str, str] = field(default_factory=dict)
    degenerate_reason: str | None = None
    superseded_by: int | None = None
    retry_of: int | None = None
    escalated_by_skip: int | None = None
    rejected_by: str | None = None  # v2 feedback: "reject:<reason>" or "escalate:<reason>"
    accepted: bool = False
    escalation_overhead_usd: float = 0.0


def _call_from_row(row: Any, native_hook_installed: bool) -> LedgerCall:
    keys = row.keys()
    files = _parse_files_json(row["files_json"])
    specs = _parse_files_json(row["file_specs_json"]) or files
    prov: dict[str, str] = {}

    raw_fb = row["file_bytes_json"] if "file_bytes_json" in keys else None
    try:
        file_bytes = {str(k): int(v) for k, v in json.loads(raw_fb or "{}").items()}
    except (TypeError, ValueError, AttributeError):
        file_bytes = {}
    total_local = int(row["bytes_read_locally"] or 0)
    if not file_bytes and files:
        # Pre-Phase-0 rows: split the recorded total evenly across files.
        share = total_local // len(files) if total_local else 0
        file_bytes = {p: share for p in files}
        prov["R"] = "legacy"

    status = str(row["status"])
    io_args = row["io_args_bytes"]
    io_result = row["io_result_bytes"]
    io_blocked = row["io_blocked_seconds"]
    if io_args is not None:
        args_bytes = int(io_args)
        prov["S"] = "estimated"
    else:
        args_bytes = int(row["instruction_chars"] or 0) + sum(len(s) + 4 for s in specs) + LEGACY_ARGS_OVERHEAD_BYTES
        prov["S"] = "legacy"
    if io_result is not None:
        result_bytes = int(io_result)
        prov["L"] = "estimated"
    else:
        if status == "ok":
            v2_ask = "call_key" in row.keys() and row["call_key"]
            overhead = ASK_RESULT_ENVELOPE_BYTES if v2_ask else LEGACY_RESULT_ENVELOPE_BYTES
            result_bytes = int(row["bytes_returned_to_cloud"] or 0) + overhead
        else:
            result_bytes = LEGACY_ERROR_RESULT_BYTES
        prov["L"] = "legacy"
    latency_s = float(row["total_latency_ms"] or 0.0) / 1000.0
    if io_blocked is not None:
        blocked = float(io_blocked)
        prov["W_blk"] = "measured"
    else:
        blocked = latency_s
        prov["W_blk"] = "legacy"
    ran_inference = status == "ok" or int(row["prompt_tokens"] or 0) > 0 or status == "timeout"
    gpu_seconds = latency_s if ran_inference else 0.0
    prov["t_gpu"] = "measured"

    client_sid = row["io_client_session_id"]
    linked = bool(client_sid)
    group = str(client_sid) if linked else f"server:{row['session_id']}"
    prov.setdefault("R", "measured" if (linked and native_hook_installed) else "unverified")

    return LedgerCall(
        call_id=int(row["id"]),
        created_at=float(row["created_at"]),
        group=group,
        linked=linked,
        task_class=(row["task_tag"] or None),
        model=str(row["model"]),
        status=status,
        error_type=row["error_type"],
        specs=specs,
        file_bytes=file_bytes,
        bytes_returned=int(row["bytes_returned_to_cloud"] or 0),
        completion_tokens=int(row["completion_tokens"] or 0),
        output_format=row["output_format"],
        finish_reason=(row["finish_reason"] if "finish_reason" in keys else None),
        stored_degenerate=bool(row["degenerate_output"]) if "degenerate_output" in keys else False,
        stored_degenerate_reason=row["degenerate_reason"] if "degenerate_reason" in keys else None,
        citations_total=row["citations_total"] if "citations_total" in keys else None,
        citations_verified=row["citations_verified"] if "citations_verified" in keys else None,
        call_key=row["call_key"] if "call_key" in keys else None,
        args_bytes=args_bytes,
        result_bytes=result_bytes,
        blocked_seconds=blocked,
        gpu_seconds=gpu_seconds,
        prov=prov,
    )


def _degenerate_reason(c: LedgerCall) -> str | None:
    if c.status != "ok":
        return None
    if c.stored_degenerate:
        return c.stored_degenerate_reason or "degenerate"
    structured = str(c.output_format or "").strip().lower() in {"json", "json_schema", "findings"}
    if not structured and 0 <= c.completion_tokens < DEGENERATE_COMPLETION_FLOOR and c.bytes_returned < 40:
        return "tiny_completion"
    if (c.finish_reason or "").lower() == "length":
        return "length_limit"
    return None


def _mark_retries(calls: list[LedgerCall], window_s: float, threshold: float) -> None:
    """A later call in the same session with the same task class, line-aware path overlap
    of at least `threshold`, within `window_s`, marks the most recent such earlier call failed.
    A shared tag alone never does."""
    by_group: dict[str, list[LedgerCall]] = defaultdict(list)
    for c in calls:
        by_group[c.group].append(c)
    for group_calls in by_group.values():
        group_calls.sort(key=lambda c: (c.created_at, c.call_id))
        for i, cur in enumerate(group_calls):
            if not cur.specs:
                continue
            for prev in reversed(group_calls[:i]):
                if cur.created_at - prev.created_at > window_s:
                    break
                if prev.superseded_by is not None or prev.task_class != cur.task_class:
                    continue
                if prev.error_type == "context_overflow":
                    continue  # refused before inference; slicing and retrying is expected
                if span_jaccard(prev.specs, cur.specs) >= threshold:
                    prev.superseded_by = cur.call_id
                    cur.retry_of = prev.call_id
                    break


def _apply_feedback(calls: list[LedgerCall], feedback: list[Any]) -> None:
    """v2 `feedback` names calls by call_id, so it attaches exactly; no file guessing.

    reject / escalate zero the call's success; accept marks it accepted (strict success).
    A later event on the same call wins.
    """
    by_key: dict[str, list[LedgerCall]] = defaultdict(list)
    for c in calls:
        if c.call_key:
            by_key[c.call_key].append(c)
    for fb in feedback:
        event = str(fb["event"])
        if event not in {"accept", "reject", "escalate"}:
            continue
        for key in _parse_files_json(fb["call_keys_json"]):
            for c in by_key.get(key, []):
                if c.created_at > float(fb["created_at"]):
                    continue  # feedback cannot judge a call made after it
                if event == "accept":
                    c.accepted, c.rejected_by = True, None
                else:
                    c.accepted, c.rejected_by = False, f"{event}:{fb['reason_code']}"


def _mark_escalations(
    calls: list[LedgerCall],
    skips: list[Any],
    *,
    bpt: float,
    p_out: float,
) -> None:
    """v0.1 has no `feedback` tool; a `prior_low_quality` skip is its escalation signal.

    It attaches to the latest earlier call on each named file in the same session. If no
    named file matches a call (v0.1 agents often passed bare names of other files), it
    attaches to every earlier call of the skip's task class in that session, because the
    skip judged that class's output. The skip's own spec cost is split across its targets.
    """
    by_group: dict[str, list[LedgerCall]] = defaultdict(list)
    for c in calls:
        by_group[c.group].append(c)
    for sk in skips:
        if str(sk["reason_code"]) not in ESCALATION_REASON_CODES:
            continue
        group = str(sk["io_client_session_id"]) if sk["io_client_session_id"] else f"server:{sk['session_id']}"
        earlier = [c for c in by_group.get(group, []) if c.created_at <= float(sk["created_at"])]
        if not earlier:
            continue
        candidates = _parse_files_json(sk["candidate_files_json"])
        targets: dict[int, LedgerCall] = {}
        for cand in candidates:
            touching = [c for c in earlier if any(_file_matches(p, cand) for p in c.file_bytes)]
            if touching:
                latest = max(touching, key=lambda c: (c.created_at, c.call_id))
                targets[latest.call_id] = latest
        if not targets and sk["task_tag"]:
            targets = {c.call_id: c for c in earlier if c.task_class == sk["task_tag"]}
        if not targets:
            continue
        if sk["io_args_bytes"] is not None:
            skip_bytes = int(sk["io_args_bytes"])
        else:
            skip_bytes = (
                len(str(sk["candidate_files_json"] or ""))
                + len(str(sk["note"] or ""))
                + len(str(sk["task_tag"] or ""))
                + 60
            )
        overhead = (skip_bytes / bpt) * p_out / 1_000_000.0
        for c in targets.values():
            if c.escalated_by_skip is None:
                c.escalated_by_skip = int(sk["id"])
            c.escalation_overhead_usd += overhead / len(targets)


# -- Report ------------------------------------------------------------------------------


def _month_bounds(ts: float) -> tuple[float, float]:
    d = datetime.fromtimestamp(ts, tz=timezone.utc)
    start = datetime(d.year, d.month, 1, tzinfo=timezone.utc)
    end = datetime(d.year + (d.month == 12), (d.month % 12) + 1, 1, tzinfo=timezone.utc)
    return start.timestamp(), end.timestamp()


def _r6(x: float | None) -> float | None:
    return None if x is None else round(x, 6)


def build_ledger_report(
    store: TelemetryStore,
    config: SubcortexConfig,
    *,
    window: str = "all",
    by: str | None = None,
    client_session_id: str | None = None,
    include_calls: bool = True,
    now: float | None = None,
) -> dict[str, Any]:
    window = window if window in WINDOW_SECONDS else "all"
    if by is not None and by not in GROUP_BY:
        raise ValueError(f"`by` must be one of {', '.join(GROUP_BY)}")
    now_ts = now if now is not None else time.time()
    span = WINDOW_SECONDS[window]
    # Retries and escalations can reach back past the window edge; fetch a margin.
    margin = max(float(config.retry_window_seconds), 3600.0)
    since = (now_ts - span - margin) if span else None
    data = store.fetch_ledger_rows(since=since)

    b1_model, b1 = config.resolve_pricing()
    b2_model, b2 = config.resolve_pricing(config.baseline_worker_model)
    if config.price_override is not None:
        # An env price override is meant for the reference (B1) model only.
        b2 = config.pricing_table.get(config.baseline_worker_model, b2)
    bpt = config.cloud_bytes_per_token
    c_eng = config.engineer_cost_per_hour / 3600.0

    native_hook_installed = bool(data["native_reads"])
    native_by_session: dict[str, set[str]] = defaultdict(set)
    for nr in data["native_reads"]:
        native_by_session[str(nr["client_session_id"])].add(str(nr["path"]))

    calls = [_call_from_row(r, native_hook_installed) for r in data["calls"]]
    _mark_retries(calls, float(config.retry_window_seconds), config.retry_path_jaccard)
    _mark_escalations(calls, list(data["skips"]), bpt=bpt, p_out=b1.output_per_1m)
    _apply_feedback(calls, list(data.get("feedback") or []))

    # Restrict to the requested window/session after cross-call marking.
    if window == "session":
        target = client_session_id
        if target is None and calls:
            target = max(calls, key=lambda c: c.created_at).group
        calls = [c for c in calls if c.group == target]
        scope: dict[str, Any] = {"session": target}
    else:
        lo = (now_ts - span) if span else float("-inf")
        calls = [c for c in calls if c.created_at >= lo]
        if client_session_id:
            calls = [c for c in calls if c.group == client_session_id]
        scope = {"since": datetime.fromtimestamp(lo, tz=timezone.utc).isoformat() if span else None}

    busy_cache: dict[tuple[float, float], float] = {}
    energy_on = config.gpu_watts > 0 and config.electricity_usd_per_kwh > 0
    w_cf_assumed = config.assumed_cloud_turn_seconds  # n_rt = 1 native read round trip, E = 0
    rates_cache: dict[str, dict[str, Any] | None] = {}

    preflight_refusals = sum(1 for c in calls if c.error_type == "context_overflow")
    calls = [c for c in calls if c.error_type != "context_overflow"]

    rows: list[dict[str, Any]] = []
    for c in calls:
        c.degenerate_reason = _degenerate_reason(c)
        failed_by: str | None = None
        if c.status != "ok":
            failed_by = f"status:{c.error_type or c.status}"
        elif c.rejected_by:
            failed_by = c.rejected_by
        elif c.degenerate_reason:
            failed_by = f"degenerate:{c.degenerate_reason}"
        elif c.superseded_by is not None:
            failed_by = f"retried_by:{c.superseded_by}"
        elif c.escalated_by_skip is not None:
            failed_by = f"escalated_by_skip:{c.escalated_by_skip}"
        s = 0 if failed_by else 1

        natively_read = native_by_session.get(c.group, set()) if c.linked else set()
        r_bytes = sum(b for p, b in c.file_bytes.items() if p not in natively_read)
        displaced_files = [p for p in c.file_bytes if p in natively_read]

        S = c.args_bytes / bpt
        L = c.result_bytes / bpt
        R = r_bytes / bpt
        A = c.bytes_returned / bpt  # what a cloud worker would have written instead

        if energy_on:
            e = config.gpu_watts * c.gpu_seconds / 3_600_000.0 * config.electricity_usd_per_kwh
            c.prov["e"] = "assumed"
        else:
            e = 0.0
            c.prov["e"] = "unset"
        if config.hardware_cost_mode == "amortized" and config.hardware_monthly_usd > 0:
            bounds = _month_bounds(c.created_at)
            if bounds not in busy_cache:
                busy_cache[bounds] = store.gpu_busy_seconds_between(*bounds)
            busy = busy_cache[bounds]
            g = (config.hardware_monthly_usd / busy) if busy > 0 else 0.0
            c.prov["g"] = "allocated"
        else:
            g = 0.0
            c.prov["g"] = "marginal"
        local_cost = e + g * c.gpu_seconds

        p_in, p_out = b1.input_per_1m / 1e6, b1.output_per_1m / 1e6
        w_in, w_out = b2.input_per_1m / 1e6, b2.output_per_1m / 1e6
        spec_and_result = S * p_out + L * p_in

        G1 = R * p_in
        O1 = spec_and_result + local_cost + c.escalation_overhead_usd
        N1 = s * G1 - O1
        G2 = R * w_in + A * w_out
        O2 = local_cost + (1 - s) * spec_and_result + c.escalation_overhead_usd
        N2 = s * G2 - O2

        # Read: W_cf = n_rt · t_turn with n_rt = 1 and E = 0. t_turn comes from the session's own
        # API requests when client telemetry has them, else the configured assumption.
        rates = None
        if c.linked:
            if c.group not in rates_cache:
                rates_cache[c.group] = session_rates(store, c.group)
            rates = rates_cache[c.group]
        if rates is not None:
            W_cf = 1 * rates["t_turn_s"]
            c.prov["W_cf"] = "measured"
        else:
            # Counterfactual inline cloud turn: round-trip overhead + cloud generation time for A tokens.
            W_cf = w_cf_assumed + (A / config.assumed_cloud_output_tps if config.assumed_cloud_output_tps > 0 else 0.0)
            c.prov["W_cf"] = "assumed"
        theta1 = c_eng * (s * W_cf - c.blocked_seconds)

        rows.append(
            {
                "call_id": c.call_id,
                "call_key": c.call_key,
                "accepted": c.accepted,
                "at": datetime.fromtimestamp(c.created_at, tz=timezone.utc).isoformat(),
                "session": c.group,
                "linked_to_client_session": c.linked,
                "task_class": c.task_class,
                "model": c.model,
                "kind": "read",
                "s": s,
                "failed_by": failed_by,
                "citations": (
                    {"total": c.citations_total, "verified": c.citations_verified}
                    if c.citations_total is not None
                    else None
                ),
                "retry_of": c.retry_of,
                "tokens": {"S": round(S, 1), "L": round(L, 1), "R": round(R, 1), "A": round(A, 1)},
                "compression": round(R / L, 2) if L > 0 else None,
                "context_bloat": bool(L > 0 and R / L < 1.0),
                "natively_read_files": displaced_files,
                "seconds": {
                    "W_blk": round(c.blocked_seconds, 3),
                    "W_cf": round(W_cf, 3),
                    "t_gpu": round(c.gpu_seconds, 3),
                },
                "usd": {
                    "B1": {"G": _r6(G1), "O": _r6(O1), "N": _r6(N1), "theta_h1": _r6(theta1),
                           "N_total_h1": _r6(N1 + theta1), "N_total_h0": _r6(N1)},
                    "B2": {"G": _r6(G2), "O": _r6(O2), "N": _r6(N2), "theta_h1": None,
                           "N_total_h0": _r6(N2)},
                    "local_cost": _r6(local_cost),
                    "escalation_overhead": _r6(c.escalation_overhead_usd),
                },
                "provenance": dict(sorted(c.prov.items())),
            }
        )

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        ok = sum(r["s"] for r in items)
        def total(path: tuple[str, ...]) -> float:
            acc = 0.0
            for r in items:
                v: Any = r
                for k in path:
                    v = v[k]
                acc += float(v or 0.0)
            return round(acc, 6)
        return {
            "calls": n,
            "successes": ok,
            "success_rate": round(ok / n, 4) if n else None,
            "success_lb95": _r6(wilson_lower_bound(ok, n)),
            # Successes the agent also explicitly accepted through `feedback`.
            "strict_success_rate": round(sum(1 for r in items if r["s"] and r["accepted"]) / n, 4) if n else None,
            "blocked_seconds": round(sum(r["seconds"]["W_blk"] for r in items), 3),
            "bloat_calls": sum(1 for r in items if r["context_bloat"]),
            "B1": {
                "G": total(("usd", "B1", "G")),
                "O": total(("usd", "B1", "O")),
                "N": total(("usd", "B1", "N")),
                "theta_h1": total(("usd", "B1", "theta_h1")),
                "N_total_h1": total(("usd", "B1", "N_total_h1")),
                "N_total_h0": total(("usd", "B1", "N_total_h0")),
            },
            "B2": {
                "G": total(("usd", "B2", "G")),
                "O": total(("usd", "B2", "O")),
                "N": total(("usd", "B2", "N")),
                "theta_h1": None,
            },
        }

    groups: list[dict[str, Any]] = []
    if by:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            key = {
                "task_class": r["task_class"] or "(untagged)",
                "model": r["model"],
                "session": r["session"],
                "day": r["at"][:10],
            }[by]
            buckets[key].append(r)
        groups = [{"key": k, **summarize(v)} for k, v in sorted(buckets.items())]

    provenance_coverage: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for term, label in r["provenance"].items():
            provenance_coverage[term][label] += 1

    # Per client session: linkage, blocked time, native reads, compactions.
    session_ids = {r["session"] for r in rows}
    sessions = []
    for sid in sorted(session_ids):
        srows = [r for r in rows if r["session"] == sid]
        starts = [cs for cs in data["client_sessions"] if str(cs["client_session_id"]) == sid]
        io_rows = [io for io in data["tool_io"] if str(io["client_session_id"] or "") == sid]
        sessions.append(
            {
                "session": sid,
                "linked": not sid.startswith("server:"),
                "calls": len(srows),
                "tool_calls_measured": len(io_rows),
                "blocked_seconds_all_tools": round(sum(float(io["blocked_seconds"]) for io in io_rows), 3),
                "native_reads": len(native_by_session.get(sid, ())),
                "compactions": sum(1 for cs in starts if (cs["source"] or "") == "compact"),
                "starts": [cs["source"] for cs in starts],
            }
        )

    return {
        "window": window,
        "scope": scope,
        "generated_at": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
        "baselines": {
            "B1": {"model": b1_model, "input_per_1m": b1.input_per_1m, "output_per_1m": b1.output_per_1m,
                   "meaning": "frontier model does the work inline"},
            "B2": {"model": b2_model, "input_per_1m": b2.input_per_1m, "output_per_1m": b2.output_per_1m,
                   "meaning": "cheap cloud worker; worker tokens only, subagent fixed overhead not modelled"},
        },
        "assumptions": {
            "cloud_bytes_per_token": bpt,
            "engineer_cost_per_second": round(c_eng, 6),
            "W_cf_read_seconds": w_cf_assumed,
            "W_cf_cloud_output_tps": config.assumed_cloud_output_tps,
            "W_cf_source": "measured per session from client OpenTelemetry when available, else turn + A/tps",
            "energy": "assumed" if energy_on else "unset",
            "hardware_cost_mode": config.hardware_cost_mode,
            "theta_B2": "not modelled in Phase 0",
        },
        "totals": summarize(rows),
        "groups": groups,
        "coverage": {
            "calls": len(rows),
            "preflight_refusals": preflight_refusals,
            "linked_to_client_session": sum(1 for r in rows if r["linked_to_client_session"]),
            "native_read_hook_seen": native_hook_installed,
            "provenance": {t: dict(v) for t, v in sorted(provenance_coverage.items())},
        },
        "sessions": sessions,
        "calls": rows if include_calls else [],
    }
