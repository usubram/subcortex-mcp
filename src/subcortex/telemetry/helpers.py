"""Pure helpers shared by the telemetry store, ledger and analytics."""

from __future__ import annotations

import json
import math
import sqlite3
from typing import Any

from subcortex.config import DEFAULT_FALLBACK_PRICING, DEFAULT_PRICING_TABLE
from subcortex.models import ModelPricing, is_inspection_workload
from subcortex.telemetry.schema import _FILE_SPEC_RANGE_RE


def _percentile(values: list[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0-100) for a list of floats."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _round_opt(value: float | None, digits: int = 1) -> float | None:
    if value is None:
        return None
    return round(value, digits)


def _parse_files_json(raw: str | None) -> list[str]:
    try:
        parsed = json.loads(raw or "[]")
        if isinstance(parsed, list):
            return [str(p) for p in parsed]
    except json.JSONDecodeError:
        pass
    return []


def _lookup_reference_pricing(model_name: str | None) -> ModelPricing:
    ref = (model_name or "claude-sonnet-4-6").strip()
    if ref in DEFAULT_PRICING_TABLE:
        return DEFAULT_PRICING_TABLE[ref]
    lowered = ref.lower()
    matches = [
        (len(key), pricing)
        for key, pricing in DEFAULT_PRICING_TABLE.items()
        if key.lower() == lowered or lowered.startswith(key.lower())
    ]
    if matches:
        return max(matches, key=lambda m: m[0])[1]
    return DEFAULT_FALLBACK_PRICING


def _parse_file_spec(spec: str) -> tuple[str, int | None, int | None]:
    """Parse canonical file spec 'path' or 'path:start-end' into (path, start, end)."""
    m = _FILE_SPEC_RANGE_RE.match(spec)
    if not m:
        return spec, None, None
    start = int(m.group("start"))
    raw_end = m.group("end")
    end = None if raw_end == "EOF" else int(raw_end)
    return m.group("path"), start, end


def _specs_overlap(specs_a: list[str], specs_b: list[str]) -> bool:
    """Return True if any two file specs reference overlapping lines in the same file."""
    if not specs_a or not specs_b:
        return False
    parsed_b = [_parse_file_spec(s) for s in specs_b]
    for raw_a in specs_a:
        path_a, start_a, end_a = _parse_file_spec(raw_a)
        for path_b, start_b, end_b in parsed_b:
            if path_a != path_b:
                continue
            if (start_a is None and end_a is None) or (start_b is None and end_b is None):
                return True
            lo_a = start_a if start_a is not None else 1
            lo_b = start_b if start_b is not None else 1
            hi_a = end_a if end_a is not None else 10**12
            hi_b = end_b if end_b is not None else 10**12
            if max(lo_a, lo_b) <= min(hi_a, hi_b):
                return True
    return False


def _resolve_row_roi_and_flags(
    row: sqlite3.Row,
    *,
    cache_ttl_risk_seconds: float = 180.0,
) -> tuple[float, float, bool, bool, bool, str | None]:
    """Resolve (cloud_reingestion_cost_usd, net_cost_avoided_usd, context_bloat, cache_ttl_risk,
    degenerate_output, degenerate_reason).

    Always applies honest net ROI (zeroing avoided cloud credit on rework, context_bloat, or
    degenerate_output) so both newly persisted and historical SQLite rows score consistently.
    """
    keys = row.keys()
    status = str(row["status"])
    is_rework = bool(row["is_rework"])
    gross_cost = float(row["estimated_cost_usd"] or 0.0)
    bytes_local = int(row["bytes_read_locally"] or 0)
    bytes_ret = int(row["bytes_returned_to_cloud"] or 0)
    comp_tok = int(row["completion_tokens"] or 0)
    latency_ms = float(row["total_latency_ms"] or 0.0)
    task_tag = row["task_tag"]
    output_format = row["output_format"] if "output_format" in keys else None

    persisted_reing = (
        float(row["cloud_reingestion_cost_usd"] or 0.0)
        if "cloud_reingestion_cost_usd" in keys
        else 0.0
    )
    if persisted_reing > 0.0:
        reingestion = persisted_reing
    elif status == "ok" and bytes_ret > 0:
        returned_tokens = comp_tok if comp_tok > 0 else math.ceil(bytes_ret / 4.0)
        pricing = _lookup_reference_pricing(row["reference_model"])
        reingestion = pricing.estimate_input_cost(returned_tokens)
    else:
        reingestion = 0.0

    persisted_bloat = bool(row["context_bloat"]) if "context_bloat" in keys else False
    context_bloat = persisted_bloat or (
        status == "ok"
        and is_inspection_workload(task_tag, bytes_local)
        and bytes_ret > bytes_local
    )

    persisted_deg = bool(row["degenerate_output"]) if "degenerate_output" in keys else False
    persisted_deg_reason = row["degenerate_reason"] if "degenerate_reason" in keys else None
    is_structured = (str(output_format or "").strip().lower() in {"json", "json_schema"})
    if persisted_deg:
        degenerate_output = True
        degenerate_reason = persisted_deg_reason or "degenerate"
    elif (
        status == "ok"
        and not is_structured
        and 0 < comp_tok < 15
        and 0 < bytes_ret < 40
    ):
        degenerate_output = True
        degenerate_reason = "tiny_completion"
    else:
        degenerate_output = False
        degenerate_reason = None

    persisted_ttl = bool(row["cache_ttl_risk"]) if "cache_ttl_risk" in keys else False
    cache_ttl_risk = persisted_ttl or (latency_ms > (cache_ttl_risk_seconds * 1000.0))

    if status != "ok":
        net_cost = 0.0
    elif is_rework or context_bloat or degenerate_output:
        net_cost = -reingestion
    else:
        net_cost = gross_cost - reingestion

    return reingestion, net_cost, context_bloat, cache_ttl_risk, degenerate_output, degenerate_reason


def _classify_tag_verdict(
    calls: int,
    success_rate: float | None,
    rework_rate: float | None,
    net_cost_usd: float,
    compression: float | None,
    *,
    task_tag: str | None = None,
    bytes_read_locally: int = 0,
    bloat_calls: int = 0,
    degenerate_calls: int = 0,
) -> str:
    """Heuristic verdict indicating how well a workload tag benefits from local delegation."""
    if calls == 0:
        return "insufficient_data"
    if success_rate is not None and success_rate < 0.7:
        return "unreliable"
    if degenerate_calls > 0 and (degenerate_calls / calls) >= 0.35:
        return "low_quality"
    if rework_rate is not None and rework_rate >= 0.35:
        return "high_rework"
    is_inspection = is_inspection_workload(task_tag, bytes_read_locally)
    if is_inspection and compression is not None and compression < 1.0:
        return "context_bloat"
    if bloat_calls > 0 and (bloat_calls / calls) >= 0.5:
        return "context_bloat"
    if net_cost_usd <= 0.0:
        return "low_roi"
    if (
        (success_rate is None or success_rate >= 0.85)
        and (rework_rate is None or rework_rate <= 0.15)
        and net_cost_usd > 0.0
        and (not is_inspection or compression is None or compression >= 1.5)
    ):
        return "high_roi"
    return "moderate"


def _row_to_call_dict(row: sqlite3.Row) -> dict[str, Any]:
    files = _parse_files_json(row["files_json"])
    bytes_local = int(row["bytes_read_locally"] or 0)
    bytes_ret = int(row["bytes_returned_to_cloud"] or 0)
    compression = round(bytes_local / bytes_ret, 2) if (bytes_local > 0 and bytes_ret > 0) else None
    is_rework = bool(row["is_rework"])
    status = str(row["status"])
    gross_cost = float(row["estimated_cost_usd"] or 0.0)
    (
        reingestion_cost,
        net_cost,
        context_bloat,
        cache_ttl_risk,
        degenerate_output,
        degenerate_reason,
    ) = _resolve_row_roi_and_flags(row)

    keys = row.keys()
    instruction_chars = int(row["instruction_chars"] or 0) if "instruction_chars" in keys else 0
    instruction_preview = row["instruction_preview"] if "instruction_preview" in keys else None
    output_format = row["output_format"] if "output_format" in keys else None

    return {
        "id": int(row["id"]),
        "session_id": str(row["session_id"]),
        "timestamp": str(row["timestamp"]),
        "created_at": float(row["created_at"]),
        "backend_type": str(row["backend_type"]),
        "backend_url": str(row["backend_url"]),
        "model": str(row["model"]),
        "task_tag": row["task_tag"] or "(untagged)",
        "raw_task_tag": row["task_tag"],
        "status": status,
        "error_type": row["error_type"],
        "error_message": row["error_message"],
        "prompt_tokens": int(row["prompt_tokens"] or 0),
        "completion_tokens": int(row["completion_tokens"] or 0),
        "total_tokens": int(row["prompt_tokens"] or 0) + int(row["completion_tokens"] or 0),
        "tokens_estimated": bool(row["tokens_estimated"]),
        "bytes_read_locally": bytes_local,
        "bytes_returned_to_cloud": bytes_ret,
        "bytes_saved_from_cloud": max(0, bytes_local - bytes_ret),
        "net_bytes_saved_from_cloud": bytes_local - bytes_ret,
        "context_compression_ratio": compression,
        "context_bloat": context_bloat,
        "cache_ttl_risk": cache_ttl_risk,
        "degenerate_output": degenerate_output,
        "degenerate_reason": degenerate_reason,
        "files_count": int(row["files_count"] or 0),
        "files": files,
        "ttft_ms": _round_opt(row["ttft_ms"], 1),
        "total_latency_ms": round(float(row["total_latency_ms"] or 0.0), 1),
        "load_duration_ms": _round_opt(row["load_duration_ms"], 1),
        "tokens_per_sec": _round_opt(row["tokens_per_sec"], 2),
        "cold_start": bool(row["cold_start"]),
        "reference_model": str(row["reference_model"]),
        "estimated_cost_usd": round(gross_cost, 6),
        "cloud_reingestion_cost_usd": round(reingestion_cost, 6),
        "net_cost_avoided_usd": round(net_cost, 6),
        "is_rework": is_rework,
        "rework_reason": row["rework_reason"],
        "instruction_chars": instruction_chars,
        "instruction_preview": instruction_preview,
        "output_format": output_format,
    }


