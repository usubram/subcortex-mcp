"""Verified local code editing: the `edit` MCP tool.

The cloud model acts as architect (specifying the change); the local model reads the target files
from disk, generates exact search/replace edits, checks syntax, runs a deterministic verifier
command (e.g. unit tests, linter, typechecker), auto-repairs locally on failure, and returns only a
compact diff + verification receipt — or cleanly rolls back every file if verification fails.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from subcortex.citations import _LINE_PREFIX_RE
from subcortex.files import _assert_in_sandbox, _resolve_base_dir, load_files_from_specs
from subcortex.hardware import is_local_backend_url
from subcortex.holdout import HOLDOUT
from subcortex.models import BackendError, ContextOverflowError, FileReadError, SubcortexError

if TYPE_CHECKING:
    from subcortex.service import SubcortexService

MAX_INSTRUCTION_CHARS = 2000
MAX_RETRIES = 3
VERIFY_TIMEOUT_SECONDS = 60.0
MAX_DIFF_CHARS = 2400
MAX_VERIFY_OUTPUT_CHARS = 1200


def _invalid(message: str) -> SubcortexError:
    return SubcortexError(message, error_type="invalid_argument")


def _refused(key: str | None, code: str, detail: Any) -> dict[str, Any]:
    return {"call_id": key, "status": "refused", "refusal": {"code": code, "detail": detail}}


def _edit_schema(target_files: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "file": {"type": "string", "enum": target_files},
                        "target": {"type": "string"},
                        "replacement": {"type": "string"},
                    },
                    "required": ["file", "target", "replacement"],
                },
            },
            "summary": {"type": "string"},
        },
        "required": ["edits", "summary"],
    }


def _strip_line_prefixes(block: str) -> str:
    lines = block.splitlines(keepends=True)
    if lines and all(_LINE_PREFIX_RE.match(ln) for ln in lines if ln.strip()):
        return "".join(_LINE_PREFIX_RE.sub("", ln) for ln in lines)
    return block


def _apply_hunk(content: str, target: str, replacement: str) -> tuple[str | None, str | None]:
    """Apply one exact search/replace hunk. Returns (new_content, error)."""
    if not target:
        return None, "empty target string"
    for cand_target, cand_repl in (
        (target, replacement),
        (_strip_line_prefixes(target), _strip_line_prefixes(replacement)),
    ):
        count = content.count(cand_target)
        if count == 1:
            return content.replace(cand_target, cand_repl, 1), None
        if count > 1:
            return None, f"target matched {count} times (must be unique; include 1-2 surrounding lines)"
    return None, "target text not found verbatim in file"


def _syntax_check(path: Path, text: str) -> str | None:
    suf = path.suffix.lower()
    if suf in (".py", ".pyi"):
        try:
            compile(text, str(path), "exec")
        except SyntaxError as exc:
            return f"Python SyntaxError at {path.name}:{exc.lineno}: {exc.msg}"
    elif suf == ".json":
        try:
            json.loads(text)
        except ValueError as exc:
            return f"JSON parse error in {path.name}: {exc}"
    return None


def _run_verify(verify: str | list[str] | None, cwd: Path) -> dict[str, Any]:
    if not verify or (isinstance(verify, str) and verify.strip().lower() in ("", "syntax", "none")):
        return {"passed": True, "command": "syntax", "exit_code": 0, "output_tail": ""}
    argv = shlex.split(verify) if isinstance(verify, str) else [str(x) for x in verify]
    if not argv:
        return {"passed": True, "command": "syntax", "exit_code": 0, "output_tail": ""}
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=VERIFY_TIMEOUT_SECONDS,
            stdin=subprocess.DEVNULL,
        )
        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        tail = combined[-MAX_VERIFY_OUTPUT_CHARS:] if len(combined) > MAX_VERIFY_OUTPUT_CHARS else combined
        return {
            "passed": proc.returncode == 0,
            "command": " ".join(argv),
            "exit_code": proc.returncode,
            "output_tail": tail,
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "command": " ".join(argv),
            "exit_code": -1,
            "output_tail": f"verification timed out after {int(VERIFY_TIMEOUT_SECONDS)}s",
        }
    except OSError as exc:
        return {
            "passed": False,
            "command": " ".join(argv),
            "exit_code": -1,
            "output_tail": f"could not execute verify command: {exc}",
        }


def _restore(snapshots: dict[Path, bytes]) -> None:
    for path, raw in snapshots.items():
        path.write_bytes(raw)


def _unified_diff(snapshots: dict[Path, bytes], updated: dict[Path, str], labels: dict[Path, str]) -> tuple[str, int, int]:
    parts: list[str] = []
    added = removed = 0
    for path, new_text in updated.items():
        old_text = snapshots[path].decode("utf-8", errors="replace")
        if old_text == new_text:
            continue
        label = labels[path]
        diff = list(difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            n=2,
        ))
        for ln in diff:
            if ln.startswith("+") and not ln.startswith("+++"):
                added += 1
            elif ln.startswith("-") and not ln.startswith("---"):
                removed += 1
        parts.append("".join(diff))
    full = "\n".join(parts).strip()
    if len(full) > MAX_DIFF_CHARS:
        full = full[:MAX_DIFF_CHARS] + "\n... [diff truncated]"
    return full, added, removed


def _build_edit_instruction(
    instruction: str,
    target_labels: list[str],
    context_labels: list[str],
    retry_feedback: str | None = None,
    allow_noop: bool = False,
) -> str:
    ctx_note = (
        f"Read-only context files (DO NOT edit these): {', '.join(context_labels)}.\n"
        if context_labels else ""
    )
    noop_note = (
        "- If this file does not need any change (e.g. an empty `__init__.py` or already compliant), "
        "return `\"edits\": []`.\n"
        if allow_noop else ""
    )
    retry_note = (
        f"\nYour previous edit attempt failed verification:\n{retry_feedback}\n"
        "Fix the mistake carefully and return the complete corrected list of edits against the original files above.\n"
        if retry_feedback else ""
    )
    return (
        f"{instruction}\n\n"
        f"Editable target file(s): {', '.join(target_labels)}.\n"
        f"{ctx_note}"
        "Produce minimal, exact search/replace edits against the target file(s) above.\n"
        "Rules:\n"
        "- `file` must be one of the editable target file paths exactly as shown.\n"
        "- `target` must be copied character-for-character from the file (WITHOUT the `123 | ` line-number prefix) "
        "and include enough surrounding lines to be unique in that file.\n"
        "- `replacement` is the exact drop-in replacement for `target` (preserving indentation).\n"
        "- Leave docstrings, comments, and unrelated lines untouched unless explicitly asked to change them.\n"
        f"{noop_note}"
        f"{retry_note}"
        'Return JSON only: {"edits": [{"file": "...", "target": "...", "replacement": "..."}], "summary": "..."}.'
    )


def _edit_single_file_in_memory(
    service: "SubcortexService",
    *,
    rp: Path,
    label: str,
    original_text: str,
    context_specs: list[str],
    context_labels: list[str],
    instruction: str,
    retries: int,
    key: str,
    idx: int,
    task_class: Any,
    model: Any,
    raws: list[dict[str, Any]],
    first_row: list[int],
    initial_feedback: str | None = None,
) -> tuple[str | None, int, str | None]:
    """Edit one target file in memory with syntax checking and local retries.

    Returns (updated_text, edits_applied, error_or_none).
    """
    config = service.config
    schema = _edit_schema([label])
    retry_feedback = initial_feedback
    last_error = "no edits produced"
    for attempt in range(1, retries + 2):
        prompt = _build_edit_instruction(
            instruction, [label], context_labels, retry_feedback, allow_noop=True
        )
        try:
            raw = service.delegate(
                instruction=prompt,
                file_paths=[str(rp), *context_specs],
                output_format=schema,
                task_tag=(task_class or "code_edit"),
                model=model,
                max_tokens=max(1200, min(config.max_output_tokens, 2048)),
                call_key=f"{key}:f{idx}a{attempt}",
            )
        except (ContextOverflowError, BackendError) as exc:
            return None, 0, f"{label}: {type(exc).__name__}: {str(exc)[:300]}"
        raws.append(raw)
        if not first_row and getattr(service, "last_call_id", None) is not None:
            first_row.append(service.last_call_id)
        try:
            data = json.loads(raw.get("response") or "")
        except ValueError as exc:
            last_error = f"{label}: invalid JSON ({exc})"
            retry_feedback = last_error
            continue
        edits = data.get("edits") if isinstance(data, dict) else None
        if not isinstance(edits, list):
            last_error = f"{label}: missing `edits` list"
            retry_feedback = last_error
            continue
        if not edits:
            return original_text, 0, None
        working = original_text
        errs: list[str] = []
        for ei, ed in enumerate(edits):
            if not isinstance(ed, dict):
                errs.append(f"edit[{ei}] is not an object")
                continue
            new_text, err = _apply_hunk(working, str(ed.get("target") or ""), str(ed.get("replacement") or ""))
            if err is not None or new_text is None:
                errs.append(f"edit[{ei}]: {err}")
                continue
            working = new_text
        if errs:
            last_error = f"{label}: " + "; ".join(errs)
            retry_feedback = f"Edit application failed: {last_error}"
            continue
        syn = _syntax_check(rp, working)
        if syn is not None:
            last_error = syn
            retry_feedback = f"Syntax check failed: {syn}"
            continue
        return working, len(edits), None
    return None, 0, last_error


def run_edit(
    service: "SubcortexService",
    *,
    refs: Any,
    instruction: Any,
    context_refs: Any = None,
    verify: Any = None,
    per_file: Any = None,
    max_retries: Any = 2,
    task_class: Any = None,
    model: Any = None,
) -> dict[str, Any]:
    """Apply local edits to `refs`, verify syntax + optional command, auto-repair or rollback."""
    if not isinstance(refs, list) or not refs or not all(isinstance(r, str) and r.strip() for r in refs):
        raise _invalid("`refs` must be a non-empty list of target file paths to edit.")
    if not isinstance(instruction, str) or not instruction.strip():
        raise _invalid("`instruction` must be a non-empty string describing the edit.")
    instruction = instruction.strip()
    if len(instruction) > MAX_INSTRUCTION_CHARS:
        raise _invalid(f"`instruction` exceeds {MAX_INSTRUCTION_CHARS} characters.")
    if context_refs is not None and (
        not isinstance(context_refs, list) or not all(isinstance(r, str) and r.strip() for r in context_refs)
    ):
        raise _invalid("`context_refs` must be a list of file paths.")
    if verify is not None and not isinstance(verify, (str, list)):
        raise _invalid("`verify` must be a command string or list of command arguments.")
    try:
        retries = max(0, min(MAX_RETRIES, int(max_retries if max_retries is not None else 2)))
    except (TypeError, ValueError) as exc:
        raise _invalid("`max_retries` must be an integer.") from exc

    config = service.config
    arm, _ = service.delegation_arm()
    if arm == HOLDOUT:
        return _refused(None, "holdout", "This session is in the randomized holdout: do this work yourself.")
    if config.data_policy == "local_only" and not is_local_backend_url(config.backend_url):
        return _refused(None, "policy", "data_policy is local_only and the inference backend is not on this host.")

    roots = config.effective_allowed_dirs()
    loaded_targets = load_files_from_specs(
        refs,
        allowed_dirs=roots,
        max_file_bytes=config.max_file_bytes,
        max_total_bytes=config.max_total_bytes,
        max_glob_files=config.max_glob_files,
    )
    if not loaded_targets.chunks:
        detail = "; ".join(loaded_targets.warnings) if loaded_targets.warnings else "no readable files matched refs"
        raise FileReadError(f"No editable target files matched refs: {detail}")

    # Load full bytes of each target file for atomic rollback
    snapshots: dict[Path, bytes] = {}
    label_to_path: dict[str, Path] = {}
    path_to_label: dict[Path, str] = {}
    target_specs: list[str] = []
    for ch in loaded_targets.chunks:
        rp = _assert_in_sandbox(Path(ch.resolved_path), roots, ch.display_path)
        if rp not in snapshots:
            snapshots[rp] = rp.read_bytes()
            label_to_path[ch.display_path] = rp
            path_to_label[rp] = ch.display_path
            target_specs.append(str(rp))

    context_specs: list[str] = []
    context_labels: list[str] = []
    if context_refs:
        loaded_ctx = load_files_from_specs(
            context_refs,
            allowed_dirs=roots,
            max_file_bytes=config.max_file_bytes,
            max_total_bytes=config.max_total_bytes,
            max_glob_files=config.max_glob_files,
        )
        for ch in loaded_ctx.chunks:
            if Path(ch.resolved_path) not in snapshots:
                context_specs.append(str(ch.resolved_path))
                context_labels.append(ch.display_path)

    # Determine workspace cwd for verify command
    base = _resolve_base_dir(roots)
    first_target = next(iter(snapshots))
    verify_cwd = base if first_target.is_relative_to(base) else next(
        (r for r in roots if first_target.is_relative_to(r)), base
    )

    h = hashlib.sha256(json.dumps({"refs": sorted(path_to_label.values()), "instruction": instruction},
                                  sort_keys=True).encode("utf-8"))
    for rp in sorted(snapshots):
        h.update(hashlib.sha256(snapshots[rp]).digest())
    key = "edit_" + h.hexdigest()[:24]

    target_labels = list(label_to_path)
    all_file_specs = [*target_specs, *context_specs]
    schema = _edit_schema(target_labels)
    raws: list[dict[str, Any]] = []
    first_row: list[int] = []
    retry_feedback: str | None = None
    last_error = "no edits produced"
    t0 = time.monotonic()

    use_per_file = bool(per_file) if per_file is not None else (len(snapshots) > 3)
    if use_per_file:
        working: dict[Path, str] = {
            rp: raw_b.decode("utf-8", errors="replace") for rp, raw_b in snapshots.items()
        }
        touched: set[Path] = set()
        total_edits = 0
        file_errors: list[str] = []
        ordered = list(snapshots.keys())
        for idx, rp in enumerate(ordered):
            label = path_to_label[rp]
            updated_text, n_ed, err = _edit_single_file_in_memory(
                service,
                rp=rp,
                label=label,
                original_text=working[rp],
                context_specs=context_specs,
                context_labels=context_labels,
                instruction=instruction,
                retries=retries,
                key=key,
                idx=idx,
                task_class=task_class,
                model=model,
                raws=raws,
                first_row=first_row,
            )
            if err is not None or updated_text is None:
                file_errors.append(err or f"{label}: edit failed")
                continue
            if updated_text != working[rp]:
                working[rp] = updated_text
                touched.add(rp)
                total_edits += n_ed

        if file_errors:
            _restore(snapshots)
            counts = {"files_changed": 0, "edits_applied": 0, "attempts": len(raws), "verified": 0}
            if first_row and hasattr(service, "telemetry"):
                service.telemetry.set_call_checks(first_row[0], counts)
            return {
                "call_id": key, "status": "failed", "rolled_back": True,
                "error": "; ".join(file_errors)[:1000],
                "attempts": len(raws), "local_calls": len(raws),
                "model": raws[0].get("model") if raws else None,
                "tokens": {
                    "local_in": sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in raws),
                    "local_out": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in raws),
                },
                "latency_s": round(time.monotonic() - t0, 2),
            }

        try:
            for rp in touched:
                rp.write_text(working[rp], encoding="utf-8")
            ver = _run_verify(verify, verify_cwd)
        except Exception as exc:  # noqa: BLE001
            _restore(snapshots)
            ver = {"passed": False, "command": str(verify or "syntax"), "exit_code": -1, "output_tail": str(exc)}

        # If verify failed and names 1-3 specific target files, try repairing only those files once
        if not ver["passed"] and retries > 0:
            out_tail = ver.get("output_tail") or ""
            implicated = [
                rp for rp in ordered
                if path_to_label[rp] in out_tail or rp.name in out_tail
            ]
            if 1 <= len(implicated) <= 3:
                repaired_ok = True
                for ridx, rp in enumerate(implicated):
                    label = path_to_label[rp]
                    orig = snapshots[rp].decode("utf-8", errors="replace")
                    updated_text, n_ed, err = _edit_single_file_in_memory(
                        service,
                        rp=rp,
                        label=label,
                        original_text=orig,
                        context_specs=context_specs,
                        context_labels=context_labels,
                        instruction=instruction,
                        retries=1,
                        key=f"{key}:fix",
                        idx=ridx,
                        task_class=task_class,
                        model=model,
                        raws=raws,
                        first_row=first_row,
                        initial_feedback=f"Verify `{ver['command']}` exited {ver['exit_code']}:\n{out_tail}",
                    )
                    if err is not None or updated_text is None:
                        repaired_ok = False
                        break
                    working[rp] = updated_text
                    touched.add(rp)
                    rp.write_text(updated_text, encoding="utf-8")
                if repaired_ok:
                    ver = _run_verify(verify, verify_cwd)

        if not ver["passed"]:
            _restore(snapshots)
            counts = {"files_changed": 0, "edits_applied": 0, "attempts": len(raws), "verified": 0}
            if first_row and hasattr(service, "telemetry"):
                service.telemetry.set_call_checks(first_row[0], counts)
            return {
                "call_id": key, "status": "failed", "rolled_back": True,
                "error": f"Verify command `{ver['command']}` exited {ver['exit_code']}:\n{ver['output_tail']}"[:1000],
                "attempts": len(raws), "local_calls": len(raws),
                "model": raws[0].get("model") if raws else None,
                "tokens": {
                    "local_in": sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in raws),
                    "local_out": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in raws),
                },
                "latency_s": round(time.monotonic() - t0, 2),
            }

        diff_text, added, removed = _unified_diff(snapshots, {rp: working[rp] for rp in touched}, path_to_label)
        changed = sorted(
            path_to_label[rp] for rp in touched if working[rp] != snapshots[rp].decode("utf-8", errors="replace")
        )
        counts = {
            "files_changed": len(changed),
            "edits_applied": total_edits,
            "attempts": len(raws),
            "verified": 1,
        }
        if first_row and hasattr(service, "telemetry"):
            service.telemetry.set_call_checks(first_row[0], counts)
        return {
            "call_id": key,
            "status": "ok",
            "per_file": True,
            "files_changed": changed,
            "summary": f"Edited {len(changed)} of {len(ordered)} files cleanly and passed `{ver['command']}`.",
            "diff_stats": {"added": added, "removed": removed},
            "diff": diff_text,
            "verify": ver,
            "attempts": len(raws),
            "local_calls": len(raws),
            "model": raws[0].get("model") if raws else None,
            "tokens": {
                "local_in": sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in raws),
                "local_out": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in raws),
            },
            "latency_s": round(time.monotonic() - t0, 2),
        }

    for attempt in range(1, retries + 2):
        prompt = _build_edit_instruction(instruction, target_labels, context_labels, retry_feedback)
        try:
            raw = service.delegate(
                instruction=prompt,
                file_paths=all_file_specs,
                output_format=schema,
                task_tag=(task_class or "code_edit"),
                model=model,
                max_tokens=max(1400, min(config.max_output_tokens, 2400)),
                call_key=f"{key}:a{attempt}",
            )
        except ContextOverflowError as exc:
            d = exc.details or {}
            return _refused(key, "ctx_exceeded", {
                "needed_tokens": d.get("projected_total_tokens"),
                "budget_tokens": d.get("budget_tokens"),
                "hint": "Edit fewer files per call or narrow context_refs.",
            })
        except BackendError as exc:
            _restore(snapshots)
            return {"call_id": key, "status": "failed", "rolled_back": True,
                    "error": f"{exc.error_type}: {str(exc)[:400]}", "attempts": attempt}

        raws.append(raw)
        if not first_row and getattr(service, "last_call_id", None) is not None:
            first_row.append(service.last_call_id)

        try:
            data = json.loads(raw.get("response") or "")
        except ValueError as exc:
            last_error = f"Model output was not valid JSON: {exc}"
            retry_feedback = last_error
            continue

        edits = data.get("edits") if isinstance(data, dict) else None
        summary = str((data or {}).get("summary") or "").strip() if isinstance(data, dict) else ""
        if not isinstance(edits, list) or not edits:
            last_error = "Model returned an empty `edits` list."
            retry_feedback = last_error
            continue

        # Apply all hunks in memory against original snapshots
        working: dict[Path, str] = {rp: raw_b.decode("utf-8", errors="replace") for rp, raw_b in snapshots.items()}
        apply_errors: list[str] = []
        touched: set[Path] = set()
        for idx, ed in enumerate(edits):
            if not isinstance(ed, dict):
                apply_errors.append(f"edit[{idx}] is not an object")
                continue
            flab = str(ed.get("file") or "").strip()
            rp = label_to_path.get(flab)
            if rp is None:
                # Try basename match if unambiguous
                matches = [p for lab, p in label_to_path.items() if lab.endswith("/" + flab) or Path(lab).name == flab]
                rp = matches[0] if len(matches) == 1 else None
            if rp is None:
                apply_errors.append(f"edit[{idx}]: file {flab!r} is not in editable target refs {target_labels}")
                continue
            new_text, err = _apply_hunk(working[rp], str(ed.get("target") or ""), str(ed.get("replacement") or ""))
            if err is not None or new_text is None:
                apply_errors.append(f"edit[{idx}] ({flab}): {err}")
                continue
            working[rp] = new_text
            touched.add(rp)

        if apply_errors:
            last_error = "; ".join(apply_errors)
            retry_feedback = f"Edit application failed: {last_error}"
            continue

        # Syntax check every modified file before touching disk
        syntax_errors = [err for rp in touched if (err := _syntax_check(rp, working[rp])) is not None]
        if syntax_errors:
            last_error = "; ".join(syntax_errors)
            retry_feedback = f"Syntax check failed: {last_error}"
            continue

        # Write atomically (protected by rollback on verify failure)
        try:
            for rp in touched:
                rp.write_text(working[rp], encoding="utf-8")
            ver = _run_verify(verify, verify_cwd)
        except Exception as exc:  # noqa: BLE001
            _restore(snapshots)
            last_error = f"Write/verify error: {exc}"
            retry_feedback = last_error
            continue

        if not ver["passed"]:
            _restore(snapshots)
            last_error = f"Verify command `{ver['command']}` exited {ver['exit_code']}:\n{ver['output_tail']}"
            retry_feedback = last_error
            continue

        # Success!
        diff_text, added, removed = _unified_diff(snapshots, {rp: working[rp] for rp in touched}, path_to_label)
        changed = sorted(path_to_label[rp] for rp in touched if working[rp] != snapshots[rp].decode("utf-8", errors="replace"))
        counts = {
            "files_changed": len(changed),
            "edits_applied": len(edits),
            "attempts": attempt,
            "verified": 1,
        }
        if first_row and hasattr(service, "telemetry"):
            service.telemetry.set_call_checks(first_row[0], counts)
        return {
            "call_id": key,
            "status": "ok",
            "files_changed": changed,
            "summary": summary,
            "diff_stats": {"added": added, "removed": removed},
            "diff": diff_text,
            "verify": ver,
            "attempts": attempt,
            "local_calls": len(raws),
            "model": raws[0].get("model"),
            "tokens": {
                "local_in": sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in raws),
                "local_out": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in raws),
            },
            "latency_s": round(time.monotonic() - t0, 2),
        }

    # All attempts failed: guarantee clean rollback
    _restore(snapshots)
    counts = {"files_changed": 0, "edits_applied": 0, "attempts": len(raws), "verified": 0}
    if first_row and hasattr(service, "telemetry"):
        service.telemetry.set_call_checks(first_row[0], counts)
    return {
        "call_id": key,
        "status": "failed",
        "rolled_back": True,
        "error": last_error[:1000],
        "attempts": len(raws),
        "local_calls": len(raws),
        "model": raws[0].get("model") if raws else None,
        "tokens": {
            "local_in": sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in raws),
            "local_out": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in raws),
        },
        "latency_s": round(time.monotonic() - t0, 2),
    }
