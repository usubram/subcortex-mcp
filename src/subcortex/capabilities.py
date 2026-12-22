"""The v2 `capabilities` envelope: what the cloud agent needs to decide whether to delegate.

Compact by design (a few hundred tokens): host tier and data policy, reachable backend and its
resident models with their real context windows, limits, output modes, and two kinds of evidence:

- `measured`: the recommended model's scored accuracy per kind of work, from evaluations against
  known answers (subcortex.calibration). Available before the agent has ever delegated.
- `envelope`: per task class, from this machine's own delegations and the agent's feedback, the
  success lower bound against the success rate delegation needs to break even.

When neither has anything for the model in use, `evidence` says so in words.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from subcortex import __version__, calibration, slicer
from subcortex.hardware import is_local_backend_url
from subcortex.holdout import HOLDOUT
from subcortex.ledger import build_ledger_report, wilson_lower_bound
from subcortex.models import ASK_OUTPUT_MODES

if TYPE_CHECKING:
    from subcortex.service import SubcortexService

INSTRUCTION_MAX_CHARS = 1000
MIN_CALLS_FOR_GATING = 5
MAX_MODELS_LISTED = 6


def host_tier(hardware: dict[str, Any]) -> str:
    """A coarse hardware tier label such as `nvidia-8gb`, `apple-36gb` or `cpu-32gb`."""
    gpus = hardware.get("gpus") or []
    if gpus:
        g = max(gpus, key=lambda x: x.get("vram_total_mb") or 0)
        vendor = str(g.get("vendor") or "gpu").lower().split()[0]
        vram = g.get("vram_total_mb")
        return f"{vendor}-{round(vram / 1024)}gb" if vram else vendor
    ram = hardware.get("ram_total_mb")
    if hardware.get("host_scope") == "remote_uninspected":
        return "remote"
    return f"cpu-{round(ram / 1024)}gb" if ram else "cpu"


def task_class_envelope(service: SubcortexService) -> list[dict[str, Any]]:
    """Per task class over 30 days: n, success lower bound, break-even rate, typical times."""
    report = build_ledger_report(service.telemetry, service.config, window="30d", include_calls=True)
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in report["calls"]:
        by_class[row["task_class"] or "(untagged)"].append(row)
    out: list[dict[str, Any]] = []
    for task_class, rows in sorted(by_class.items(), key=lambda kv: -len(kv[1])):
        n = len(rows)
        ok = sum(r["s"] for r in rows)
        lb = wilson_lower_bound(ok, n)
        G = sum(float(r["usd"]["B1"]["G"] or 0.0) for r in rows)
        O = sum(float(r["usd"]["B1"]["O"] or 0.0) for r in rows)
        # Success rate at which s·G = O: below it, delegating this class loses money vs inline.
        break_even = round(min(1.0, O / G), 3) if G > 0 else None
        if n < MIN_CALLS_FOR_GATING:
            eligible, reason = True, f"exploring (n < {MIN_CALLS_FOR_GATING})"
        elif break_even is None or (lb is not None and lb >= break_even):
            eligible, reason = True, None
        else:
            eligible, reason = False, "success_lb95 below break_even"
        entry: dict[str, Any] = {
            "task_class": task_class,
            "n": n,
            "success_lb95": round(lb, 3) if lb is not None else None,
            "break_even": break_even,
            "eligible": eligible,
            "est_blocked_s": round(sum(r["seconds"]["W_blk"] for r in rows) / n, 1),
            "est_inline_s": round(sum(r["seconds"]["W_cf"] for r in rows) / n, 1),
        }
        if reason:
            entry["reason"] = reason
        out.append(entry)
    return out


def build_capabilities(service: SubcortexService) -> dict[str, Any]:
    inv = service.inventory()
    config = service.config
    arm, _ = service.delegation_arm()
    backend = inv["backend"]
    loopback = is_local_backend_url(config.backend_url)
    perf = {m["name"]: m for m in inv["models"]}

    models = sorted(inv["models"], key=lambda m: (not m.get("loaded"), m["name"]))[:MAX_MODELS_LISTED]
    model_rows = []
    for m in models:
        p = m.get("observed_performance") or {}
        model_rows.append(
            {
                "name": m["name"],
                "resident": bool(m.get("loaded")),
                "ctx_runtime": m.get("effective_context_length"),
                "decode_tps": p.get("avg_tokens_per_sec"),
                "recommended": m["name"] == backend.get("recommended_model"),
            }
        )

    max_out = config.max_output_tokens
    rec = perf.get(backend.get("recommended_model") or "")
    ctx = rec.get("effective_context_length") if rec else None
    max_input = int(ctx * config.context_utilization_limit) - config.default_max_tokens if ctx else None

    rec_name = backend.get("recommended_model")
    measured = calibration.measured_for(calibration.load_entries(config.calibration_path), rec_name,
                                        (rec or {}).get("digest"))
    envelope = task_class_envelope(service)
    if measured and envelope:
        evidence = "measured accuracy per kind of work, and this machine's delegation history"
    elif measured:
        evidence = "measured accuracy per kind of work; no delegation history on this machine yet"
    elif envelope:
        evidence = f"no measured accuracy for {rec_name}; delegation history only"
    else:
        evidence = (f"none yet: no measured accuracy for {rec_name} and no delegation history. "
                    "Quality is unknown, not low; check results until feedback builds a record.")

    slicer_info = inv["slicer"]
    ts_langs = sorted(k for k, v in slicer_info["languages"].items() if v == slicer.TREE_SITTER)

    delegation: dict[str, Any] = {"enabled": arm != HOLDOUT and backend["reachable"], "arm": arm}
    if arm == HOLDOUT:
        delegation["reason"] = "randomized holdout: do this session's work yourself"
    elif not backend["reachable"]:
        delegation["reason"] = f"backend unreachable: {backend.get('error')}"
    elif config.data_policy == "local_only" and not loopback:
        delegation["enabled"] = False
        delegation["reason"] = "data_policy local_only and the backend is not on this host"

    return {
        "version": __version__,
        "host": {"tier": host_tier(inv["hardware"]), "data_policy": config.data_policy},
        "delegation": delegation,
        "backend": {
            "runtime": backend["type"],
            "where": "loopback" if loopback else "lan",
            "reachable": backend["reachable"],
        },
        "models": model_rows,
        "ttl_budget_s": config.cache_ttl_risk_seconds,
        "limits": {
            "instruction_chars": INSTRUCTION_MAX_CHARS,
            "max_output_tokens": max_out,
            "max_input_tokens": max_input,
            "roots": inv["sandbox"]["allowed_dirs"],
        },
        "ask_outputs": [*ASK_OUTPUT_MODES, "json_schema", "fields", "classify", "audit", "locate"],
        "slicer": {"tree_sitter": ts_langs, "ast": ["python"] if "python" not in ts_langs else []},
        "verify_profiles": ["syntax", "command"],
        "evidence": evidence,
        "measured": measured,
        "envelope": envelope,
    }
