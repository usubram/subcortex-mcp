"""Checked codebase location: `output: "locate"` or `{"locate": {"questions": {...}}}`.

Replaces expensive cloud codebase exploration (`Explore` / `research` subagents) with a two-stage
deterministic + local pipeline:

  1. Deterministic tree-sitter / AST symbol indexing across every file in `refs`, plus IDF-weighted
     identifier and lexical matching over symbol names, paths, docstrings AND function bodies.
     Narrower symbols (functions/methods) are preferred over giant enclosing classes.
  2. The local model reads ONLY the top candidate symbol bodies (typically 6 slices) and chooses
     from a closed enum of verified candidates (`C1`..`C6`) with a verbatim `quote` and `reason`.
     Hallucinating a nonexistent file or function name is impossible by construction.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from subcortex import slicer
from subcortex.citations import _LINE_PREFIX_RE
from subcortex.models import SubcortexError

if TYPE_CHECKING:
    from subcortex.service import SubcortexService

TOP_K = 6
MAX_SNIPPET_LINES = 90
MAX_QUESTIONS = 25

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "into", "when", "where", "which", "what",
    "does", "have", "been", "are", "was", "were", "not", "but", "its", "their", "them", "they",
    "each", "every", "all", "any", "one", "out", "about", "name", "function", "method", "class",
    "file", "files", "module", "code", "containing", "handles", "decides", "whether", "because",
    "given", "used", "using", "only", "also", "then", "than", "over", "under", "after", "before",
    "between", "through", "how", "who", "why", "against", "that", "model", "local",
})
_BACKTICK_RE = re.compile(r"`([^`]{2,80})`")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_./\-]{1,60}")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+")


def _invalid(message: str) -> SubcortexError:
    return SubcortexError(message, error_type="invalid_argument")


@dataclass
class Spec:
    questions: dict[str, str]  # id -> question text
    single: bool = False


@dataclass
class _SymbolEntry:
    file: str
    resolved_path: str
    name: str
    qualname: str
    kind: str
    line_start: int
    line_end: int
    lines: list[str]
    body_lower: str
    tokens: set[str]


def parse_spec(output: Any, instruction: str) -> Spec:
    if output == "locate":
        return Spec({"q": instruction}, single=True)
    if not isinstance(output, dict) or "locate" not in output:
        raise _invalid('`output.locate` must be {"questions": {id: question}} or {"questions": [question]}.')
    loc = output.get("locate")
    if not isinstance(loc, dict):
        raise _invalid('`output.locate` must be an object with `questions`.')
    raw = loc.get("questions")
    if isinstance(raw, dict) and raw:
        qs = {str(k).strip(): str(v).strip() for k, v in raw.items() if str(k).strip() and str(v).strip()}
    elif isinstance(raw, list) and raw:
        qs = {f"Q{i + 1}": str(v).strip() for i, v in enumerate(raw) if str(v).strip()}
    else:
        raise _invalid("`output.locate.questions` must be a non-empty object or list of questions.")
    if len(qs) > MAX_QUESTIONS:
        raise _invalid(f"At most {MAX_QUESTIONS} questions per locate call.")
    return Spec(qs, single=False)


def _stem(word: str) -> str:
    w = word.lower()
    if len(w) <= 3:
        return w
    for suf in ("ations", "ation", "itions", "ition", "ments", "ment", "ings", "ing", "ies", "ied", "ers", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w


def _tokenize(text: str) -> set[str]:
    toks: set[str] = set()
    for m in _WORD_RE.finditer(text):
        raw = m.group(0)
        low = raw.lower()
        if low not in _STOPWORDS and len(low) >= 3:
            toks.add(low)
            toks.add(_stem(low))
        for part in re.split(r"[_./\-]+", raw):
            if len(part) >= 3:
                pl = part.lower()
                if pl not in _STOPWORDS:
                    toks.add(pl)
                    toks.add(_stem(pl))
            for sub in _CAMEL_RE.findall(part):
                sl = sub.lower()
                if len(sl) >= 3 and sl not in _STOPWORDS:
                    toks.add(sl)
                    toks.add(_stem(sl))
    return toks


def _extract_phrases(question: str) -> list[str]:
    phrases = [m.group(1).strip().lower() for m in _BACKTICK_RE.finditer(question) if m.group(1).strip()]
    # Also treat explicit snake_case or slash tokens as strong literal phrases
    for m in _WORD_RE.finditer(question):
        tok = m.group(0).strip(".,;:()[]{}")
        if ("_" in tok or "/" in tok) and len(tok) >= 3:
            if tok.lower() not in phrases:
                phrases.append(tok.lower())
    return phrases


def _build_index(chunks: list[Any]) -> list[_SymbolEntry]:
    entries: list[_SymbolEntry] = []
    for chunk in chunks:
        lines = chunk.content.splitlines()
        if not lines:
            continue
        outlined = slicer.outline_text(Path(chunk.resolved_path), chunk.content)
        syms = outlined.symbols
        if not syms:
            entries.append(_SymbolEntry(
                file=chunk.display_path,
                resolved_path=chunk.resolved_path,
                name=Path(chunk.display_path).name,
                qualname=Path(chunk.display_path).name,
                kind="file",
                line_start=1,
                line_end=len(lines),
                lines=lines,
                body_lower=chunk.content.lower(),
                tokens=_tokenize(chunk.display_path + "\n" + chunk.content),
            ))
            continue
        # Prefer functions/methods over container classes that have child methods
        header_text = "\n".join(lines[:12])
        child_classes = {s.qualname.rsplit(".", 1)[0] for s in syms if "." in s.qualname}
        for s in syms:
            if s.kind == "class" and s.qualname in child_classes:
                continue
            start = max(1, s.line_start)
            end = min(len(lines), s.line_end)
            body_lines = lines[start - 1:end]
            body = "\n".join(body_lines)
            # Public top-level functions inherit their module's leading docstring context
            extra = header_text if not s.name.startswith("_") and "." not in s.qualname else ""
            entries.append(_SymbolEntry(
                file=chunk.display_path,
                resolved_path=chunk.resolved_path,
                name=s.name,
                qualname=s.qualname,
                kind=s.kind,
                line_start=start,
                line_end=end,
                lines=body_lines,
                body_lower=body.lower(),
                tokens=_tokenize(f"{chunk.display_path} {s.qualname}\n{extra}\n{body}"),
            ))
    return entries


def _rank_candidates(
    entries: list[_SymbolEntry],
    question: str,
    df: dict[str, int],
    n_docs: int,
    top_k: int = TOP_K,
) -> list[_SymbolEntry]:
    q_tokens = _tokenize(question)
    phrases = _extract_phrases(question)
    scored: list[tuple[float, _SymbolEntry]] = []
    for e in entries:
        score = 0.0
        name_toks = _tokenize(e.qualname)
        path_toks = _tokenize(e.file)
        for ph in phrases:
            if ph in e.body_lower:
                score += 10.0
            if ph in e.qualname.lower():
                score += 12.0
            if ph in e.file.lower():
                score += 6.0
        for t in q_tokens:
            if t in e.tokens:
                idf = math.log((n_docs + 1.0) / (df.get(t, 0) + 1.0)) + 1.0
                score += 1.5 * idf
                if t in name_toks:
                    score += 3.0 * idf
                if t in path_toks:
                    score += 2.0 * idf
        if score > 0:
            # Mild length normalization so concise, targeted functions outrank huge wrappers
            length_norm = 1.0 + 0.15 * math.log(max(1, len(e.lines)) / 20.0 + 1.0)
            scored.append((score / length_norm, e))
    scored.sort(key=lambda x: (-x[0], x[1].file, x[1].line_start))
    return [e for _, e in scored[:top_k]]


def _format_snippet(entry: _SymbolEntry, question: str) -> str:
    """Format candidate symbol lines with real 1-based file line numbers, focusing on hits if long."""
    lines = entry.lines
    start = entry.line_start
    if len(lines) <= MAX_SNIPPET_LINES:
        shown = list(enumerate(lines, start=start))
    else:
        phrases = _extract_phrases(question)
        q_toks = _tokenize(question)
        hit_idxs = [
            i for i, ln in enumerate(lines)
            if any(p in ln.lower() for p in phrases) or len(_tokenize(ln) & q_toks) >= 2
        ]
        keep: set[int] = set(range(min(18, len(lines))))  # always keep signature + docstring
        for hi in hit_idxs[:8]:
            for j in range(max(0, hi - 5), min(len(lines), hi + 6)):
                keep.add(j)
        ordered = sorted(keep)[:MAX_SNIPPET_LINES]
        shown = [(start + i, lines[i]) for i in ordered]
    width = max(3, len(str(entry.line_end)))
    body = "\n".join(f"{ln_no:>{width}} | {txt}" for ln_no, txt in shown)
    return f"file={entry.file}  symbol={entry.qualname}  lines={entry.line_start}-{entry.line_end}\n{body}"


def _pick_schema(cids: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "candidate": {"type": "string", "enum": cids},
            "quote": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["candidate", "quote", "reason"],
    }


def _norm(s: str) -> str:
    return " ".join(_LINE_PREFIX_RE.sub("", str(s or "").strip()).split())


def run(
    service: "SubcortexService",
    spec: Spec,
    loaded: Any,
    instruction: str,
    key: str,
    task_class: str | None,
    model: str | None,
) -> dict[str, Any]:
    entries = _build_index(loaded.chunks)
    n_docs = max(1, len(entries))
    df: dict[str, int] = {}
    for e in entries:
        for t in e.tokens:
            df[t] = df.get(t, 0) + 1

    raws: list[dict[str, Any]] = []
    first_row: list[int] = []
    answers: dict[str, dict[str, Any]] = {}
    quotes_verified = 0

    for qid, question in spec.questions.items():
        cands = _rank_candidates(entries, question, df, n_docs, top_k=TOP_K)
        if not cands:
            continue
        cids = [f"C{i + 1}" for i in range(len(cands))]
        blocks = [f"### {cid}: {_format_snippet(c, question)}" for cid, c in zip(cids, cands)]
        prompt = (
            f"{instruction}\n\n"
            f"Question: {question}\n\n"
            "Below are the top candidate functions/methods from the codebase, with exact file line numbers.\n"
            "Read the code carefully and pick the ONE candidate that directly implements or handles the "
            "behaviour asked about. If one candidate is only a generic top-level router that switches on "
            "many request types and delegates directly to a more specific handler candidate in this list, "
            "pick the specific handler/implementation method rather than the generic router.\n"
            "Copy one verbatim line from the chosen candidate into `quote` (without the line-number prefix), "
            "explain briefly in `reason`, and set `candidate` to its id.\n\n"
            + "\n\n".join(blocks)
            + '\n\nReturn JSON only: {"candidate": "C...", "quote": "...", "reason": "..."}.'
        )
        raw = service.delegate(
            instruction=prompt,
            file_paths=None,
            output_format=_pick_schema(cids),
            task_tag=task_class or "code_location",
            model=model,
            max_tokens=220,
            call_key=f"{key}:{qid}",
        )
        raws.append(raw)
        if not first_row and getattr(service, "last_call_id", None) is not None:
            first_row.append(service.last_call_id)

        chosen = cands[0]
        quote = ""
        reason = ""
        try:
            data = json.loads(raw.get("response") or "")
            if isinstance(data, dict):
                cid = str(data.get("candidate") or "").strip()
                if cid in cids:
                    chosen = cands[cids.index(cid)]
                quote = _norm(data.get("quote") or "")
                reason = str(data.get("reason") or "").strip()
        except ValueError:
            pass

        q_ok = bool(quote and len(quote) >= 3 and quote.lower() in _norm("\n".join(chosen.lines)).lower())
        if q_ok:
            quotes_verified += 1
        answers[qid] = {
            "file": chosen.file,
            "function": chosen.name,
            "qualname": chosen.qualname,
            "lines": [chosen.line_start, chosen.line_end],
            "quote": quote,
            "reason": reason,
            "quote_verified": q_ok,
        }

    counts = {
        "questions": len(spec.questions),
        "located": len(answers),
        "quotes_verified": quotes_verified,
        "symbols_indexed": len(entries),
    }
    if first_row and hasattr(service, "telemetry"):
        service.telemetry.set_call_checks(first_row[0], counts)
    result: dict[str, Any] = answers["q"] if spec.single and "q" in answers else {"answers": answers}
    return {"result": result, "checks": counts, "raws": raws}
