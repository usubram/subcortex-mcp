"""The v2 `ask` tool: a read-only, grounded, schema-bound query over files passed by reference.

    refs     "path", "path:120-180", "path#Symbol" (a class, function or method, via the slicer)
    output   "answer" | "summary" | "findings" | "outline" | {"json_schema": {...}}
             | {"fields": {...}, "per": "file"|"item"}  (checked extraction: subcortex.extraction)

Every result is an envelope with `status` "ok", "refused" or "failed". A refusal is typed and
immediate (`ctx_exceeded`, `policy`, `holdout`, …) and never a silent downgrade. `call_id` is a
hash of the arguments and the content of every file read, so an identical repeat within
`ask_cache_ttl_seconds` returns the stored result without calling the model.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from subcortex import extraction, slicer
from subcortex.capabilities import INSTRUCTION_MAX_CHARS
from subcortex.files import _assert_in_sandbox, _resolve_base_dir, load_files_from_specs
from subcortex.hardware import is_local_backend_url
from subcortex.holdout import HOLDOUT
from subcortex.models import (
    ASK_OUTPUT_MODES,
    BackendError,
    ContextOverflowError,
    SubcortexError,
)

if TYPE_CHECKING:
    from subcortex.service import SubcortexService

SUMMARY_FORMAT = "A concise summary: short paragraphs or bullet points, no preamble, no restating the task."
MAX_DROPPED_DETAIL = 10
MAX_WARNINGS = 5


def _invalid(message: str) -> SubcortexError:
    return SubcortexError(message, error_type="invalid_argument")


def _normalize_output(output: Any) -> tuple[str, dict[str, Any] | None]:
    """(mode, schema). Mode is one of ASK_OUTPUT_MODES or "json_schema"."""
    if output is None:
        return "answer", None
    if isinstance(output, str):
        mode = output.strip().lower()
        if mode not in ASK_OUTPUT_MODES:
            raise _invalid(f"`output` must be one of {', '.join(ASK_OUTPUT_MODES)} or {{\"json_schema\": {{...}}}}.")
        return mode, None
    if isinstance(output, dict) and "fields" in output:
        return "fields", output
    if isinstance(output, dict):
        schema = output.get("json_schema", output)
        if not isinstance(schema, dict) or not schema:
            raise _invalid("`output.json_schema` must be a JSON Schema object.")
        return "json_schema", schema
    raise _invalid("`output` must be a string or an object.")


def resolve_refs(refs: Any, *, allowed_dirs: list[Path], max_file_bytes: int) -> list[str | dict[str, Any]]:
    """Turn `path#Symbol` refs into line-range specs; other refs pass through unchanged."""
    if not isinstance(refs, list) or not refs:
        raise _invalid("`refs` must list at least one file, `path:start-end` slice or `path#Symbol`.")
    roots = [Path(os.path.realpath(p.expanduser())) for p in allowed_dirs]
    base = _resolve_base_dir(roots) if roots else Path.cwd()
    specs: list[str | dict[str, Any]] = []
    for ref in refs:
        if not isinstance(ref, str) or not ref.strip():
            raise _invalid("Each ref must be a non-empty string.")
        ref = ref.strip()
        if "#" not in ref:
            specs.append(ref)
            continue
        path_part, symbol = ref.rsplit("#", 1)
        candidate = Path(path_part).expanduser()
        if not candidate.is_absolute():
            candidate = base / candidate
        resolved = _assert_in_sandbox(candidate, roots, path_part)
        try:
            if resolved.stat().st_size > max_file_bytes:
                raise _invalid(f"'{path_part}' is larger than max_file_bytes; pass a line range instead.")
            text = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise SubcortexError(f"Could not read '{path_part}': {exc}", error_type="file_read_error") from exc
        symbols = slicer.outline_text(resolved, text).symbols
        hits = [s for s in symbols if s.qualname == symbol] or [s for s in symbols if s.name == symbol]
        if len(hits) != 1:
            known = ", ".join(s.qualname for s in symbols[:12]) or "none found"
            problem = "is ambiguous" if hits else "was not found"
            raise _invalid(f"Symbol '{symbol}' {problem} in '{path_part}'. Symbols: {known}.")
        specs.append({"path": str(resolved), "start_line": hits[0].line_start, "end_line": hits[0].line_end})
    return specs


def call_key(args: dict[str, Any], chunks: list[Any]) -> str:
    """Hash of the normalised arguments plus the exact content of every file read."""
    h = hashlib.sha256(json.dumps(args, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for c in chunks:
        h.update(f"\0{c.resolved_path}:{c.start_line}:{c.end_line}\0".encode("utf-8"))
        h.update(hashlib.sha256(c.content.encode("utf-8", "surrogatepass")).digest())
    return "ask_" + h.hexdigest()[:24]


def _refused(key: str | None, code: str, detail: Any) -> dict[str, Any]:
    return {"call_id": key, "status": "refused", "refusal": {"code": code, "detail": detail}}


def run_ask(
    service: SubcortexService,
    *,
    refs: Any,
    instruction: Any,
    output: Any = None,
    max_output_tokens: Any = None,
    task_class: Any = None,
    model: Any = None,
) -> dict[str, Any]:
    if not isinstance(instruction, str) or not instruction.strip():
        raise _invalid("`instruction` must be a non-empty string.")
    instruction = instruction.strip()
    if len(instruction) > INSTRUCTION_MAX_CHARS:
        raise _invalid(
            f"`instruction` is {len(instruction)} characters; the limit is {INSTRUCTION_MAX_CHARS}. "
            "Put context in files and pass them as refs."
        )
    mode, schema = _normalize_output(output)
    spec = extraction.parse_spec(schema) if mode == "fields" else None
    if max_output_tokens is not None:
        try:
            max_output_tokens = int(max_output_tokens)
        except (TypeError, ValueError) as exc:
            raise _invalid("`max_output_tokens` must be an integer.") from exc
    task_class = task_class.strip()[:60] if isinstance(task_class, str) and task_class.strip() else None
    model = model.strip() if isinstance(model, str) and model.strip() else None
    config = service.config

    # Policy before any file is read.
    if mode != "outline":
        arm, _ = service.delegation_arm()
        if arm == HOLDOUT:
            return _refused(None, "holdout", "This session is in the randomized holdout: do this work yourself.")
        if config.data_policy == "local_only" and not is_local_backend_url(config.backend_url):
            return _refused(None, "policy", "data_policy is local_only and the inference backend is not on this host.")

    specs = resolve_refs(refs, allowed_dirs=config.effective_allowed_dirs(), max_file_bytes=config.max_file_bytes)

    if mode == "outline":
        return {"call_id": None, "status": "ok", "output": "outline", **service.outline_files(specs)}

    loaded = load_files_from_specs(
        specs,
        allowed_dirs=config.effective_allowed_dirs(),
        max_file_bytes=config.max_file_bytes,
        max_total_bytes=config.max_total_bytes,
        max_glob_files=config.max_glob_files,
    )
    key = call_key(
        {"refs": [s if isinstance(s, str) else s for s in specs], "instruction": instruction, "mode": mode,
         "schema": schema, "max_output_tokens": max_output_tokens, "model": model},
        loaded.chunks,
    )
    if config.ask_cache_ttl_seconds > 0:
        cached = service.telemetry.get_cached_ask(key, max_age_seconds=config.ask_cache_ttl_seconds)
        if cached is not None:
            return {**cached, "cached": True}

    if spec is not None:
        envelope = _run_fields(service, spec, key, instruction, specs, loaded, max_output_tokens, task_class, model)
        if envelope["status"] == "ok" and config.ask_cache_ttl_seconds > 0:
            service.telemetry.put_cached_ask(key, envelope)
        return envelope

    output_format: str | dict[str, Any] | None = {
        "answer": None, "summary": SUMMARY_FORMAT, "findings": "findings", "json_schema": schema,
    }[mode]
    try:
        raw = service.delegate(
            instruction=instruction,
            file_paths=specs,
            output_format=output_format,
            task_tag=task_class,
            model=model,
            max_tokens=max_output_tokens,
            call_key=key,
        )
    except ContextOverflowError as exc:
        d = exc.details or {}
        return _refused(key, "ctx_exceeded", {
            "needed_tokens": d.get("projected_total_tokens"),
            "budget_tokens": d.get("budget_tokens"),
            "ctx_runtime": d.get("effective_context_length"),
            "files": [{"path": f["path"], "lines": f["lines"], "estimated_tokens": f["estimated_tokens"]}
                      for f in d.get("files") or []],
            "hint": "Narrow refs to `path:start-end` slices or `path#Symbol`, or lower max_output_tokens.",
        })
    except BackendError as exc:
        return {"call_id": key, "status": "failed", "error": {"type": exc.error_type, "message": str(exc)[:500]}}

    envelope = _envelope(key, mode, raw)
    q = envelope.get("quality") or {}
    if envelope["status"] == "ok" and not q.get("degenerate_reason") and config.ask_cache_ttl_seconds > 0:
        service.telemetry.put_cached_ask(key, envelope)
    return envelope


FIELD_OUTPUT_TOKENS = 45  # per field: value, quote and JSON punctuation
RECORD_OUTPUT_TOKENS = 30


ITEMS_PER_FILE_GUESS = 12  # per "item" the count is unknown up front


def _fields_budget(spec: extraction.Spec, n_files: int, given: int | None, cap: int | None = None) -> int:
    per_record = RECORD_OUTPUT_TOKENS + FIELD_OUTPUT_TOKENS * len(spec.fields)
    if spec.per == "item":
        # unknown number of items: plan for many, but never refuse for it; the cap bounds it
        need = 100 + per_record * ITEMS_PER_FILE_GUESS * n_files
        return max(given or 0, min(need, cap or need))
    return max(given or 0, 100 + per_record * n_files)


def _overflow(key: str, exc: ContextOverflowError) -> dict[str, Any]:
    d = exc.details or {}
    return _refused(key, "ctx_exceeded", {
        "needed_tokens": d.get("projected_total_tokens"),
        "budget_tokens": d.get("budget_tokens"),
        "ctx_runtime": d.get("effective_context_length"),
        "files": [{"path": f["path"], "lines": f["lines"], "estimated_tokens": f["estimated_tokens"]}
                  for f in d.get("files") or []],
        "hint": "Split the refs into smaller batches.",
    })


def _run_fields(service: SubcortexService, spec: extraction.Spec, key: str, instruction: str,
                specs: list[Any], loaded: Any, max_output_tokens: int | None, task_class: str | None,
                model: str | None) -> dict[str, Any]:
    """Checked extraction: ask, check every field against the files, re-ask failed fields once."""
    config = service.config
    budget = _fields_budget(spec, len(loaded.chunks), max_output_tokens, config.max_output_tokens)
    if budget > config.max_output_tokens:
        per = max(1, (config.max_output_tokens - 100)
                  // (RECORD_OUTPUT_TOKENS + FIELD_OUTPUT_TOKENS * len(spec.fields)))
        return _refused(key, "too_many_fields", {
            "needed_output_tokens": budget, "max_output_tokens": config.max_output_tokens,
            "hint": f"Split the refs into batches of at most {per} files.",
        })

    def run(spec_: extraction.Spec, refs_: list[Any], n_files: int, text: str, call_key: str,
            given: int | None = None) -> dict[str, Any]:
        return service.delegate(instruction=text, file_paths=refs_, output_format=extraction.local_schema(spec_),
                                task_tag=task_class, model=model,
                                max_tokens=_fields_budget(spec_, n_files, given, config.max_output_tokens),
                                call_key=call_key)

    try:
        raw = run(spec, specs, len(loaded.chunks), instruction + "\n\n" + extraction.local_instructions(spec), key,
                  max_output_tokens)
    except ContextOverflowError as exc:
        return _overflow(key, exc)
    except BackendError as exc:
        return {"call_id": key, "status": "failed", "error": {"type": exc.error_type, "message": str(exc)[:500]}}
    raws = [raw]
    first_row = service.last_call_id
    report = extraction.verify(raw.get("response") or "", loaded.chunks, spec)
    if not report.parsed:
        env = _envelope(key, "json_schema", raw)
        env["output"] = "fields"
        return env

    failed = [o for o in report.outcomes if o.status == extraction.FAILED]
    if failed:
        by_path = {c.display_path: c.resolved_path for c in loaded.chunks}
        files = sorted({o.file for o in failed})
        sub = spec.subset({o.field for o in failed})
        retry_text = instruction + "\n\n" + extraction.retry_instructions(sub, [
            {"file": o.file, "field": o.field, "value": o.value, "quote": o.quote, "why": o.why} for o in failed])
        try:
            raw2 = run(sub, [by_path[f] for f in files], len(files), retry_text, key + ":retry")
            raws.append(raw2)
            sub_loaded = [c for c in loaded.chunks if c.display_path in files]
            extraction.merge_retry(report, extraction.verify(raw2.get("response") or "", sub_loaded, sub))
        except (ContextOverflowError, BackendError):
            pass  # keep the first answer; its failed fields stay failed and are reported

    result = extraction.cloud_result(report)
    if report.unknown_files:
        result["checks"]["records_for_unknown_files"] = report.unknown_files
    if first_row is not None:
        service.telemetry.set_call_checks(first_row, result["checks"])
    usage_in = sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in raws)
    usage_out = sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in raws)
    latency = sum(((r.get("performance") or {}).get("total_latency_ms") or 0.0) for r in raws) / 1000.0
    return {
        "call_id": key,
        "status": "ok",
        "output": "fields",
        "result": result,
        "model": raw.get("model"),
        "tokens": {"local_in": usage_in, "local_out": usage_out,
                   "returned": len(json.dumps(result, ensure_ascii=False).encode("utf-8"))},
        "latency_s": round(latency, 2),
        "local_calls": len(raws),
    }


def _envelope(key: str, mode: str, raw: dict[str, Any]) -> dict[str, Any]:
    text = raw.get("response") or ""
    status = "ok"
    error: dict[str, Any] | None = None
    if mode == "findings":
        result: Any = json.loads(text)
    elif mode == "json_schema":
        try:
            result = json.loads(text)
        except ValueError:
            status, result = "failed", None
            error = {"type": "schema_invalid", "message": "The model's output was not valid JSON.",
                     "raw": text[:500]}
    else:
        result = {"text": text}

    usage = raw.get("usage") or {}
    env: dict[str, Any] = {
        "call_id": key,
        "status": status,
        "output": mode,
        "result": result,
        "model": raw.get("model"),
        "tokens": {
            "local_in": usage.get("prompt_tokens"),
            "local_out": usage.get("completion_tokens"),
            "returned": (raw.get("context_avoidance") or {}).get("bytes_returned_to_cloud"),
        },
        "latency_s": round(((raw.get("performance") or {}).get("total_latency_ms") or 0.0) / 1000.0, 2),
    }
    if error:
        env["error"] = error
    cites = raw.get("citations")
    if cites is not None:
        dropped = cites.get("dropped") or []
        env["grounding"] = {
            "cited": cites["total"],
            "verified": cites["verified"],
            "dropped": len(dropped),
            "dropped_by_reason": dict(Counter(d["reason"] for d in dropped)),
            "dropped_detail": dropped[:MAX_DROPPED_DETAIL],
        }
    qs = raw.get("quality_signals") or {}
    quality = {k: v for k, v in {
        "degenerate_reason": qs.get("degenerate_reason"),
        "rework": qs.get("rework_reason") if qs.get("is_rework") else None,
        "context_bloat": qs.get("context_bloat") or None,
        "finish_reason": raw.get("finish_reason") if raw.get("finish_reason") == "length" else None,
    }.items() if v}
    if quality:
        env["quality"] = quality
    warnings = raw.get("warnings") or []
    if warnings:
        env["warnings"] = warnings[:MAX_WARNINGS]
    return env
