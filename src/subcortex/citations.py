"""Citation-checked findings: the local model must quote what it cites, and subcortex checks it.

With `output_format="findings"`, the local model returns findings shaped as

    {file, line_start, line_end, quote, claim, confidence}

and each one is checked against the file text subcortex itself sent: the file must be one of the
files in the prompt, the lines must lie inside what was sent, and the quote (whitespace
normalised) must appear within those lines. Findings that fail are dropped and counted. A call
where fewer than MIN_VERIFIED_RATE of its findings verify is degenerate: its findings are not
evidence, and the ledger gives it no success credit.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

MIN_VERIFIED_RATE = 0.8
MIN_QUOTE_CHARS = 8  # shorter quotes match almost anywhere and verify nothing
MAX_FINDINGS = 200

FINDINGS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "line_start": {"type": "integer"},
                    "line_end": {"type": "integer"},
                    "quote": {"type": "string"},
                    "claim": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["file", "line_start", "line_end", "quote", "claim", "confidence"],
            },
        }
    },
    "required": ["findings"],
}

FINDINGS_INSTRUCTIONS = (
    "## Output Format\n"
    "Return JSON only: {\"findings\": [...]}. Each finding is an object with:\n"
    "- `file`: the file path exactly as shown after `### File:`\n"
    "- `line_start`, `line_end`: the line numbers shown at the left of the cited lines\n"
    "- `quote`: text copied verbatim from those lines (without the line-number prefix), at least "
    "a few words, that shows the claim is true\n"
    "- `claim`: what you found, in one or two sentences\n"
    "- `confidence`: \"high\", \"medium\" or \"low\"\n"
    "Every finding is checked: one whose quote does not appear in its cited lines is discarded. "
    "If there is nothing to report, return {\"findings\": []}."
)

_LINE_PREFIX_RE = re.compile(r"^\s*\d+\s*\|\s?", re.MULTILINE)
_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def _norm(text: str) -> str:
    return " ".join(text.split())


def _parse(content: str) -> list[Any] | None:
    text = _FENCE_RE.sub("", (content or "").strip())
    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(text[start : end + 1])
        except ValueError:
            return None
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("findings"), list):
        return data["findings"]
    return None


class _SentFile:
    """The lines of one chunk exactly as the model saw them, by absolute line number."""

    def __init__(self, chunk: Any) -> None:
        self.display = chunk.display_path
        self.resolved = chunk.resolved_path
        first = chunk.start_line or 1
        self.lines = {first + i: line for i, line in enumerate(chunk.content.splitlines())}

    def text(self, lo: int, hi: int) -> str | None:
        if lo not in self.lines or hi not in self.lines:
            return None
        return "\n".join(self.lines[n] for n in range(lo, hi + 1))

    def locate(self, quote: str, span: int) -> list[int]:
        """First line of every place `quote` occurs in the sent text (windows of `span` lines)."""
        found: list[int] = []
        nums = sorted(self.lines)
        for i, n in enumerate(nums):
            window = _norm(" ".join(self.lines[m] for m in nums[i : i + span]))
            if quote in window and (not found or n > found[-1] + span - 1):
                # Report the line where the quote starts, not every window that covers it.
                tighter = _norm(" ".join(self.lines[m] for m in nums[i + 1 : i + span]))
                if quote not in tighter:
                    found.append(n)
        return found


def _match_file(name: str, sent: list[_SentFile]) -> list[_SentFile]:
    clean = name.strip().strip("`").lstrip("./")
    exact = [s for s in sent if clean in (s.display, s.resolved) or s.display.lstrip("./") == clean]
    if exact:
        return exact
    # A partial path must name exactly one sent file; an ambiguous one cannot be attributed.
    tail = [s for s in sent if s.resolved.endswith(os.sep + clean) or s.display.endswith("/" + clean)]
    if tail:
        return tail if len({s.resolved for s in tail}) == 1 else []
    base = os.path.basename(clean)
    by_base = [s for s in sent if os.path.basename(s.resolved) == base]
    return by_base if len({s.resolved for s in by_base}) == 1 else []


def _int(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def verify_findings(content: str, chunks: list[Any]) -> dict[str, Any]:
    """Check each finding against the text that was sent. Returns verified findings and drops."""
    raw = _parse(content)
    if raw is None:
        return {"parsed": False, "findings": [], "dropped": [], "total": 0, "verified": 0,
                "verified_rate": None}
    sent = [_SentFile(c) for c in chunks]
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for idx, f in enumerate(raw[:MAX_FINDINGS]):
        if not isinstance(f, dict):
            dropped.append({"index": idx, "reason": "not_an_object"})
            continue
        file_name = str(f.get("file") or "")
        lo, hi = _int(f.get("line_start")), _int(f.get("line_end"))
        if hi is None:
            hi = lo
        quote = _norm(_LINE_PREFIX_RE.sub("", str(f.get("quote") or "")))
        where = {"index": idx, "file": file_name[:200], "line_start": lo, "line_end": hi}

        def drop(reason: str, **extra: Any) -> None:
            dropped.append({**where, "reason": reason, **extra})

        def drop_misplaced(fallback: str) -> None:
            # The text exists in what was sent, just not at the cited lines: line drift or a
            # duplicated finding. Still dropped; `found_at` says where the text really is.
            span = max(1, len(str(f.get("quote") or "").splitlines()))
            hits = sorted({n for c in candidates for n in c.locate(quote, span + 1)})
            if hits:
                drop("wrong_lines", found_at=hits[:5], occurrences=len(hits))
            else:
                drop(fallback)

        if len(quote) < MIN_QUOTE_CHARS:
            drop("quote_too_short")
            continue
        candidates = _match_file(file_name, sent)
        if not candidates:
            drop("unknown_file")
            continue
        if lo is None or hi is None or lo < 1 or hi < lo:
            drop("bad_line_range")
            continue
        texts = [t for t in (c.text(lo, hi) for c in candidates) if t is not None]
        if not texts:
            drop_misplaced("lines_not_sent")
            continue
        if not any(quote in _norm(t) for t in texts):
            drop_misplaced("quote_not_found")
            continue
        kept.append(
            {
                "file": candidates[0].display,
                "line_start": lo,
                "line_end": hi,
                "quote": str(f.get("quote"))[:1000],
                "claim": str(f.get("claim") or "")[:2000],
                "confidence": f.get("confidence") if f.get("confidence") in {"high", "medium", "low"} else None,
            }
        )
    total = len(kept) + len(dropped)
    return {
        "parsed": True,
        "findings": kept,
        "dropped": dropped,
        "total": total,
        "verified": len(kept),
        "verified_rate": round(len(kept) / total, 4) if total else None,
    }


def citation_degenerate_reason(report: dict[str, Any]) -> str | None:
    """`schema_invalid` when the output was not findings JSON; `low_citation_rate` under 80%."""
    if not report["parsed"]:
        return "schema_invalid"
    if report["total"] and report["verified"] / report["total"] < MIN_VERIFIED_RATE:
        return "low_citation_rate"
    return None
