"""Pass-by-reference file reading with strict workspace/allowlist path sandboxing."""

from __future__ import annotations

import glob as globlib
import math
import os
import re
from pathlib import Path
from typing import Any

from subcortex.models import FileChunk, FileReadError, LoadedFilesResult, PathSandboxError

_GLOB_CHARS = frozenset("*?[")
_LINE_RANGE_RE = re.compile(r"^(?P<path>.+?):(?P<start>\d+)(?:-(?P<end>\d+))?$")


def _has_glob(pattern: str) -> bool:
    return any(ch in pattern for ch in _GLOB_CHARS)


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample[:8192]


def _resolve_base_dir(allowed_dirs: list[Path]) -> Path:
    """Choose base directory for relative paths: cwd if inside sandbox, else first allowed dir."""
    cwd = Path(os.path.realpath(os.getcwd()))
    for root in allowed_dirs:
        if cwd == root or cwd.is_relative_to(root):
            return cwd
    return allowed_dirs[0]


def _assert_in_sandbox(candidate: Path, allowed_dirs: list[Path], display_label: str) -> Path:
    """Resolve symlinks and verify candidate lies inside at least one allowed directory."""
    real = Path(os.path.realpath(candidate))
    for root in allowed_dirs:
        if real == root or real.is_relative_to(root):
            return real
    raise PathSandboxError(
        f"Path '{display_label}' is outside the allowed directories configured for subcortex."
    )


def _resolve_relative(
    candidate: Path, base_dir: Path, normalized_roots: list[Path]
) -> Path:
    """Resolve a relative path against base_dir first, falling back to allowed roots if not found.

    Handles MCP clients (such as Antigravity plugins) whose subprocess cwd is a nested directory
    inside an allowed root rather than the workspace root itself.
    """
    if candidate.is_absolute():
        return candidate
    primary = base_dir / candidate
    if primary.exists():
        return primary
    for root in normalized_roots:
        if root == base_dir:
            continue
        alt = root / candidate
        if alt.exists():
            return alt
    return primary


def _split_path_and_lines(
    raw_path: str, base_dir: Path, normalized_roots: list[Path] | None = None
) -> tuple[str, int | None, int | None]:
    """Parse optional ':start-end' or ':line' suffix if the literal file does not exist."""
    if _has_glob(raw_path):
        return raw_path, None, None
    # Check if the literal path already exists (e.g. filename containing ':').
    literal = _resolve_relative(Path(raw_path).expanduser(), base_dir, normalized_roots or [])
    if literal.exists():
        return raw_path, None, None

    match = _LINE_RANGE_RE.match(raw_path)
    if not match:
        return raw_path, None, None
    path_part = match.group("path")
    # Avoid misinterpreting Windows drive prefix like "C:123"
    if len(path_part) == 1 and path_part.isalpha():
        return raw_path, None, None
    start = int(match.group("start"))
    end = int(match.group("end")) if match.group("end") is not None else start
    return path_part, start, end


def _display_path(resolved: Path, base_dir: Path, allowed_dirs: list[Path]) -> str:
    if resolved.is_relative_to(base_dir):
        return str(resolved.relative_to(base_dir))
    for root in allowed_dirs:
        if resolved.is_relative_to(root):
            return str(resolved.relative_to(root))
    return str(resolved)


def _read_single_file(
    resolved: Path,
    display: str,
    *,
    start_line: int | None,
    end_line: int | None,
    max_file_bytes: int,
    remaining_total_bytes: int,
) -> tuple[FileChunk, list[str]]:
    warnings: list[str] = []
    if not resolved.exists():
        raise FileReadError(f"File not found: '{display}'")
    if not resolved.is_file():
        raise FileReadError(f"Path is not a regular file: '{display}'")

    if start_line is not None and start_line < 1:
        raise FileReadError(f"start_line must be >= 1 for '{display}' (got {start_line})")
    if end_line is not None and start_line is not None and end_line < start_line:
        raise FileReadError(
            f"end_line ({end_line}) must be >= start_line ({start_line}) for '{display}'"
        )

    byte_budget = min(max_file_bytes, remaining_total_bytes)
    if byte_budget <= 0:
        raise FileReadError(f"Total file byte budget exhausted before reading '{display}'.")

    # Quick binary probe
    try:
        with resolved.open("rb") as fh:
            probe = fh.read(8192)
            if _is_binary_bytes(probe):
                raise FileReadError(f"Refusing to read binary file '{display}'.")
    except OSError as exc:
        raise FileReadError(f"Failed to read '{display}': {exc}") from exc

    truncated = False
    if start_line is not None or end_line is not None:
        eff_start = start_line or 1
        collected: list[bytes] = []
        collected_bytes = 0
        try:
            with resolved.open("rb") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    if line_no < eff_start:
                        continue
                    if end_line is not None and line_no > end_line:
                        break
                    if collected_bytes + len(raw_line) > byte_budget:
                        remaining = byte_budget - collected_bytes
                        if remaining > 0:
                            collected.append(raw_line[:remaining])
                            collected_bytes += remaining
                        truncated = True
                        break
                    collected.append(raw_line)
                    collected_bytes += len(raw_line)
        except OSError as exc:
            raise FileReadError(f"Failed to read '{display}': {exc}") from exc
        raw_bytes = b"".join(collected)
    else:
        try:
            with resolved.open("rb") as fh:
                raw_bytes = fh.read(byte_budget + 1)
        except OSError as exc:
            raise FileReadError(f"Failed to read '{display}': {exc}") from exc
        if len(raw_bytes) > byte_budget:
            raw_bytes = raw_bytes[:byte_budget]
            truncated = True

    if truncated:
        warnings.append(
            f"File '{display}' was truncated at {len(raw_bytes)} bytes due to configured byte limits."
        )

    text = raw_bytes.decode("utf-8", errors="replace")
    line_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
    estimated_tokens = max(1, math.ceil(len(text) / 4.0)) if text else 0
    chunk = FileChunk(
        display_path=display,
        resolved_path=str(resolved),
        content=text,
        bytes_read=len(raw_bytes),
        start_line=start_line,
        end_line=end_line,
        truncated=truncated,
        line_count=line_count,
        estimated_tokens=estimated_tokens,
    )
    return chunk, warnings


def load_files_from_specs(
    file_paths: list[str | dict[str, Any]] | None,
    *,
    allowed_dirs: list[Path],
    max_file_bytes: int = 512 * 1024,
    max_total_bytes: int = 2 * 1024 * 1024,
    max_glob_files: int = 250,
) -> LoadedFilesResult:
    """Resolve, sandbox-check, and read pass-by-reference file specifications from disk."""
    result = LoadedFilesResult()
    if not file_paths:
        return result
    if not allowed_dirs:
        raise PathSandboxError("No allowed directories configured for file reading.")

    normalized_roots = [Path(os.path.realpath(p.expanduser())) for p in allowed_dirs]
    base_dir = _resolve_base_dir(normalized_roots)

    for item in file_paths:
        if isinstance(item, str):
            raw_str = item.strip()
            if not raw_str:
                continue
            path_part, start_line, end_line = _split_path_and_lines(raw_str, base_dir, normalized_roots)
            spec: dict[str, Any] = {
                "path": path_part,
                "start_line": start_line,
                "end_line": end_line,
            }
        elif isinstance(item, dict):
            spec = item
        else:
            raise FileReadError(
                f"Invalid file_paths entry of type {type(item).__name__}; expected string or object."
            )

        glob_pattern = spec.get("glob")
        raw_path = spec.get("path")
        start_line = spec.get("start_line")
        end_line = spec.get("end_line")
        item_max_files = spec.get("max_files")

        if start_line is not None:
            try:
                start_line = int(start_line)
            except (TypeError, ValueError) as exc:
                raise FileReadError(f"Invalid start_line: {start_line!r}") from exc
        if end_line is not None:
            try:
                end_line = int(end_line)
            except (TypeError, ValueError) as exc:
                raise FileReadError(f"Invalid end_line: {end_line!r}") from exc

        pattern_str: str | None = None
        if isinstance(glob_pattern, str) and glob_pattern.strip():
            pattern_str = glob_pattern.strip()
        elif isinstance(raw_path, str) and raw_path.strip() and _has_glob(raw_path.strip()):
            pattern_str = raw_path.strip()

        if pattern_str is not None:
            # Expand glob securely; for relative globs, try base_dir first then other allowed roots.
            pat_path = Path(pattern_str).expanduser()
            candidate_patterns = (
                [str(pat_path)]
                if pat_path.is_absolute()
                else [str(base_dir / pat_path)]
                + [str(r / pat_path) for r in normalized_roots if r != base_dir]
            )
            matched_files: list[Path] = []
            for full_pattern in candidate_patterns:
                static_parts: list[str] = []
                for part in Path(full_pattern).parts:
                    if _has_glob(part):
                        break
                    static_parts.append(part)
                if static_parts:
                    static_prefix = Path(*static_parts)
                    if static_prefix.exists():
                        _assert_in_sandbox(static_prefix, normalized_roots, pattern_str)

                matched_raw = sorted(globlib.glob(full_pattern, recursive=True))
                for m in matched_raw:
                    mp = Path(m)
                    if not mp.is_file():
                        continue
                    try:
                        real_m = _assert_in_sandbox(mp, normalized_roots, m)
                    except PathSandboxError:
                        result.warnings.append(
                            f"Skipped glob match outside allowed directories for pattern '{pattern_str}'."
                        )
                        continue
                    matched_files.append(real_m)
                if matched_files:
                    break

            if not matched_files:
                result.warnings.append(
                    f"Glob pattern '{pattern_str}' matched no readable files (searched under {base_dir})."
                )
                continue

            cap = max_glob_files
            if item_max_files is not None:
                try:
                    cap = max(1, min(max_glob_files, int(item_max_files)))
                except (TypeError, ValueError):
                    pass

            if len(matched_files) > cap:
                result.warnings.append(
                    f"Glob pattern '{pattern_str}' matched {len(matched_files)} files; capped at {cap}."
                )
                matched_files = matched_files[:cap]

            for real_file in matched_files:
                remaining = max_total_bytes - result.total_bytes
                if remaining <= 0:
                    result.warnings.append(
                        f"Stopped expanding '{pattern_str}' after reaching max_total_bytes ({max_total_bytes})."
                    )
                    break
                disp = _display_path(real_file, base_dir, normalized_roots)
                try:
                    chunk, warns = _read_single_file(
                        real_file,
                        disp,
                        start_line=start_line,
                        end_line=end_line,
                        max_file_bytes=max_file_bytes,
                        remaining_total_bytes=remaining,
                    )
                except FileReadError as exc:
                    result.warnings.append(str(exc))
                    continue
                result.chunks.append(chunk)
                result.total_bytes += chunk.bytes_read
                result.warnings.extend(warns)
            continue

        if not isinstance(raw_path, str) or not raw_path.strip():
            raise FileReadError("file_paths object entry must provide 'path' or 'glob'.")

        clean_path = raw_path.strip()
        candidate = _resolve_relative(Path(clean_path).expanduser(), base_dir, normalized_roots)

        resolved = _assert_in_sandbox(candidate, normalized_roots, clean_path)
        disp = _display_path(resolved, base_dir, normalized_roots)
        remaining = max_total_bytes - result.total_bytes
        chunk, warns = _read_single_file(
            resolved,
            disp,
            start_line=start_line,
            end_line=end_line,
            max_file_bytes=max_file_bytes,
            remaining_total_bytes=remaining,
        )
        result.chunks.append(chunk)
        result.total_bytes += chunk.bytes_read
        result.warnings.extend(warns)

    return result


def _format_numbered_lines(content: str, start_line: int | None) -> str:
    """Prefix each line with its 1-based file line number so local models cite accurate lines."""
    if not content:
        return ""
    eff_start = start_line or 1
    lines = content.splitlines()
    end_line_no = eff_start + len(lines) - 1
    width = max(3, len(str(end_line_no)))
    return "\n".join(
        f"{line_no:>{width}} | {line}" for line_no, line in enumerate(lines, start=eff_start)
    )


def build_prompt_with_files(
    instruction: str,
    loaded: LoadedFilesResult,
    output_format: str | dict[str, Any] | None = None,
    *,
    include_line_numbers: bool = True,
) -> str:
    """Assemble the user prompt combining instruction, pass-by-reference file contents, and format notes."""
    parts: list[str] = []

    if loaded.chunks:
        if include_line_numbers:
            parts.append(
                "## Local File Context (read directly from disk by subcortex; lines prefixed with 1-based line numbers)"
            )
        else:
            parts.append("## Local File Context (read directly from disk by subcortex)")
        for chunk in loaded.chunks:
            if chunk.start_line is not None or chunk.end_line is not None:
                start = chunk.start_line or 1
                end = chunk.end_line if chunk.end_line is not None else "EOF"
                header = f"### File: {chunk.display_path} (lines {start}-{end})"
            else:
                header = f"### File: {chunk.display_path}"
            if chunk.truncated:
                header += " [TRUNCATED]"
            body = (
                _format_numbered_lines(chunk.content, chunk.start_line)
                if include_line_numbers
                else chunk.content
            )
            parts.append(f"{header}\n```\n{body}\n```")

    parts.append(f"## Task\n{instruction}")

    if isinstance(output_format, str) and output_format.strip():
        fmt = output_format.strip()
        if fmt.lower() == "json":
            parts.append("## Output Format\nReturn valid JSON only, with no surrounding prose.")
        else:
            parts.append(f"## Output Format\nFollow this output format strictly: {fmt}")
    elif isinstance(output_format, dict):
        parts.append(
            "## Output Format\nReturn valid JSON strictly conforming to the requested JSON Schema."
        )

    return "\n\n".join(parts)
