"""Checked extraction: the `ask` output mode `{"fields": {...}}`.

The cloud agent names the fields it wants. The local model returns, for every field, the value and
the exact text it took it from (`quote`). Before anything goes back to the cloud, subcortex checks
each field against the files it sent:

    the quote must be in the file (whitespace aside), and then, by field type:
    after   text  value == the text that follows the anchor in the file, up to the end of the
                  sentence ("as written after 'laws of'")                          -> verified or failed
    integer/number a number in the quote equals the value, directly or by a time-unit conversion
                  (years x 12 = months, weeks x 7 = days, months x 30 = days)     -> verified, else judge
    date          a date written in the quote equals the value                    -> verified or failed
    verbatim text value copied exactly from the quote                             -> judge, else failed
    text          value found in the quote                                         -> judge
    boolean       never mechanical                                                 -> judge

`verified` means the file determines the value: only anchored text, numbers and dates qualify.
Text without an anchor never does, verbatim or not: "Oregon" is copied exactly from "the laws of
the State of Oregon" and still wrong, and nothing in the quote says where the value should end.

Each field ends `verified`, `judge` (evidence is real, the value needs a reader) or `failed`.
Failed fields are re-asked once, with the reason, and checked again. The cloud gets every value,
the counts, and the quote of every field still to judge or failed, so it can decide without
opening the files.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from subcortex.citations import _LINE_PREFIX_RE, _match_file, _SentFile
from subcortex.models import SubcortexError

FIELD_TYPES = ("text", "integer", "number", "boolean", "date")
MAX_FIELDS = 30
MAX_QUOTE_CHARS = 300

VERIFIED, JUDGE, FAILED = "verified", "judge", "failed"


def _invalid(message: str) -> SubcortexError:
    return SubcortexError(message, error_type="invalid_argument")


@dataclass(frozen=True)
class FieldSpec:
    name: str
    type: str = "text"
    verbatim: bool = False
    after: str | None = None
    description: str = ""


@dataclass
class Spec:
    fields: list[FieldSpec]
    per: str = "file"  # "file": one record per file; "item": any number of records per file

    def subset(self, names: set[str]) -> "Spec":
        return Spec([f for f in self.fields if f.name in names], self.per)


def parse_spec(output: dict[str, Any]) -> Spec:
    raw = output.get("fields")
    if not isinstance(raw, dict) or not raw:
        raise _invalid("`output.fields` must map field names to a type or {type, verbatim, after, description}.")
    if len(raw) > MAX_FIELDS:
        raise _invalid(f"At most {MAX_FIELDS} fields per ask.")
    fields = []
    for name, d in raw.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name):
            raise _invalid(f"Field name {name!r} must be an identifier.")
        if isinstance(d, str):
            d = {"type": d}
        if not isinstance(d, dict):
            raise _invalid(f"Field {name!r} must be a type name or an object.")
        t = {"string": "text", "str": "text", "int": "integer", "float": "number", "bool": "boolean"}.get(
            str(d.get("type", "text")), str(d.get("type", "text")))
        if t not in FIELD_TYPES:
            raise _invalid(f"Field {name!r}: type must be one of {', '.join(FIELD_TYPES)}.")
        after = d.get("after")
        if after is not None and (not isinstance(after, str) or not after.strip() or t != "text"):
            raise _invalid(f"Field {name!r}: `after` is a non-empty anchor phrase, for text fields only.")
        fields.append(FieldSpec(name, t, bool(d.get("verbatim")), after.strip() if after else None,
                                str(d.get("description") or "")[:200]))
    per = output.get("per", "file")
    if per not in ("file", "item"):
        raise _invalid("`output.per` must be `file` (one record per file) or `item` (any number per file).")
    return Spec(fields, per)


# ------------------------------------------------------------------------------------------- prompt

_JSON_TYPE = {"text": "string", "integer": "integer", "number": "number", "boolean": "boolean", "date": "string"}


def local_schema(spec: Spec) -> dict[str, Any]:
    """JSON Schema the local model must follow: records of {file, fields: {name: {value, quote}}}."""
    props = {
        f.name: {"type": "object",
                 "properties": {"value": {"type": [_JSON_TYPE[f.type], "null"]}, "quote": {"type": "string"}},
                 "required": ["value", "quote"]}
        for f in spec.fields
    }
    record = {"type": "object",
              "properties": {"file": {"type": "string"},
                             "fields": {"type": "object", "properties": props, "required": list(props)}},
              "required": ["file", "fields"]}
    return {"type": "object", "properties": {"records": {"type": "array", "items": record}},
            "required": ["records"]}


def local_instructions(spec: Spec) -> str:
    lines = ["## Output Format",
             "Return JSON only: {\"records\": [{\"file\": ..., \"fields\": {...}}]}.",
             ("One record per file, in file order; `file` is the path exactly as shown after `### File:`."
              if spec.per == "file" else
              "One record per item found; `file` is the path, exactly as shown after `### File:`, of the file "
              "the item is in."),
             "For every field give {\"value\": ..., \"quote\": ...}. `quote` is the shortest passage that shows "
             "the value, copied character for character from the file, without the line-number prefix. Every "
             "quote is checked against the file. If a field is not in the file, give value null and quote \"\".",
             "Fields:"]
    for f in spec.fields:
        rule = {"text": "text", "integer": "an integer", "number": "a number", "boolean": "true or false",
                "date": "a date as YYYY-MM-DD"}[f.type]
        if f.after:
            rule += f"; exactly the text that follows \"{f.after}\" up to the end of that sentence, copied as written"
        elif f.verbatim:
            rule += "; copied exactly as written in the file"
        lines.append(f"- `{f.name}`: {rule}" + (f". {f.description}" if f.description else ""))
    return "\n".join(lines)


def retry_instructions(spec: Spec, failures: list[dict[str, Any]]) -> str:
    lines = ["Your previous answer for these fields failed a check against the file. Extract them again, "
             "reading the file carefully; follow each field's rule exactly.", ""]
    for f in failures:
        lines.append(f"- {f['file']}, `{f['field']}`: you gave {json.dumps(f['value'])} with quote "
                     f"{json.dumps(f['quote'][:160])}. Problem: {f['why']}")
    return "\n".join(lines) + "\n\n" + local_instructions(spec)


# --------------------------------------------------------------------------------------- checking

def _norm(s: str) -> str:
    return " ".join(str(s).split())


_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                     "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_UNIT_FACTORS = (("year", 12), ("week", 7), ("month", 30), ("year", 365))


def numbers_in(text: str) -> list[float]:
    """Numbers written in digits (1,250.00) or words (ninety, twenty-four, a dozen) in the text."""
    out = [float(m.replace(",", "")) for m in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text)]
    tokens = re.findall(r"[a-z]+", text.lower())
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in _TENS:
            v = _TENS[t]
            if i + 1 < len(tokens) and tokens[i + 1] in _WORDS and 0 < _WORDS[tokens[i + 1]] < 10:
                v += _WORDS[tokens[i + 1]]
                i += 1
            out.append(float(v))
        elif t in _WORDS:
            out.append(float(_WORDS[t]))
        elif t == "dozen":
            out.append(12.0)
        i += 1
    return out


_MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october "
                                          "november december".split())}
_MONTHS.update({m[:3]: n for m, n in list(_MONTHS.items())})


def dates_in(text: str) -> list[str]:
    """Dates written in the text, as YYYY-MM-DD."""
    found: list[str] = []
    t = text.lower()

    def add(y: int, m: int, d: int) -> None:
        if 1 <= m <= 12 and 1 <= d <= 31:
            found.append(f"{y:04d}-{m:02d}-{d:02d}")

    for y, m, d in re.findall(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", t):
        add(int(y), int(m), int(d))
    for d, m, y in re.findall(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b", t):
        add(int(y), int(m), int(d))
    mon = "|".join(sorted(_MONTHS, key=len, reverse=True))
    for d, m, y in re.findall(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+day)?(?:\s+of)?\s+({mon})\.?,?\s+(\d{{4}})\b", t):
        add(int(y), _MONTHS[m], int(d))
    for m, d, y in re.findall(rf"\b({mon})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", t):
        add(int(y), _MONTHS[m], int(d))
    return found


def text_after(anchor: str, text: str) -> list[str]:
    """Every run of text that follows `anchor` (case aside) up to the end of its sentence."""
    out = []
    for m in re.finditer(re.escape(_norm(anchor)), text, flags=re.IGNORECASE):
        rest = text[m.end():]
        end = re.search(r"\.(?:\s|$)|[;\n]", rest)
        out.append(_norm(rest[: end.start()] if end else rest).strip(" ,:"))
    return [o for o in out if o]


def check_field(f: FieldSpec, value: Any, quote: str, file_text: str) -> tuple[str, str]:
    """(status, why) for one extracted field against the text of the file it came from."""
    # punctuation at the ends of a quote is not evidence: models end a quoted clause with "." where
    # the file's sentence goes on
    q = _norm(_LINE_PREFIX_RE.sub("", quote or "")).strip(" \t\"'`").strip(".,;:")
    if value is None:
        return JUDGE, "reported as not in the file"
    if not q:
        return FAILED, "no quote given"
    if q not in file_text:
        return FAILED, "the quote is not in the file (it must be copied exactly)"
    if f.type == "boolean":
        return JUDGE, "true/false is a reading of the quote"
    if f.type == "text":
        v = _norm(str(value))
        if f.after:
            options = text_after(f.after, q) or text_after(f.after, file_text)
            if v.rstrip(".") in [o.rstrip(".") for o in options]:
                return VERIFIED, ""
            where = f"the file says: {json.dumps(options[0])}" if options else f"no {json.dumps(f.after)} found"
            return FAILED, f"the value must be the complete text after {json.dumps(f.after)}; {where}"
        # Without an anchor nothing says where the value ends, so a copied part can be incomplete.
        if f.verbatim:
            return ((JUDGE, "copied exactly from the quote; check it is complete") if v and v in q
                    else (FAILED, "the value is not copied exactly from the quote"))
        return (JUDGE, "found in the quote; check it is complete") if v and v.lower() in q.lower() else (
            JUDGE, "the value is not in the quote")
    if f.type in ("integer", "number"):
        try:
            v = float(value)
        except (TypeError, ValueError):
            return FAILED, "not a number"
        nums = numbers_in(q)
        if v in nums:
            return VERIFIED, ""
        lowered = q.lower()
        for unit, factor in _UNIT_FACTORS:
            if unit in lowered and any(abs(n * factor - v) < 1e-9 for n in nums):
                return VERIFIED, ""
        return JUDGE, "the number is not written in the quote"
    # date
    ds = dates_in(q)
    if str(value) in ds:
        return VERIFIED, ""
    if ds:
        return FAILED, f"the quote gives {ds[0]}"
    return JUDGE, "no date written in the quote"


@dataclass
class Outcome:
    record: str
    file: str
    field: str
    value: Any
    quote: str
    status: str
    why: str
    retried: bool = False
    first_value: Any = None
    first_why: str = ""


@dataclass
class Report:
    parsed: bool
    outcomes: list[Outcome] = field(default_factory=list)
    unknown_files: int = 0


def _parse_records(content: str) -> list[Any] | None:
    try:
        data = json.loads(content)
    except ValueError:
        return None
    recs = data.get("records") if isinstance(data, dict) else None
    return recs if isinstance(recs, list) else None


def record_key(path: str, all_paths: list[str]) -> str:
    """The file's name without extension when that is unique among the files sent, else its path."""
    stem = os.path.splitext(os.path.basename(path))[0]
    same = [p for p in all_paths if os.path.splitext(os.path.basename(p))[0] == stem]
    return stem if len(set(same)) <= 1 else path


def verify(content: str, chunks: list[Any], spec: Spec) -> Report:
    recs = _parse_records(content)
    if recs is None:
        return Report(parsed=False)
    sent = [_SentFile(c) for c in chunks]
    texts = {s.resolved: _norm("\n".join(s.lines[n] for n in sorted(s.lines))) for s in sent}
    displays = [s.display for s in sent]
    report = Report(parsed=True)
    seen: dict[str, int] = {}
    for r in recs:
        if not isinstance(r, dict):
            continue
        match = _match_file(str(r.get("file") or ""), sent)
        if not match:
            report.unknown_files += 1
            continue
        s = match[0]
        if spec.per == "file" and s.display in seen:
            continue  # one record per file: keep the first
        seen[s.display] = seen.get(s.display, 0) + 1
        key = record_key(s.display, displays)
        if spec.per == "item":
            key = f"{key}#{seen[s.display]}"
        got = r.get("fields") if isinstance(r.get("fields"), dict) else {}
        for f in spec.fields:
            cell = got.get(f.name) if isinstance(got.get(f.name), dict) else {}
            value, quote = cell.get("value"), str(cell.get("quote") or "")[:MAX_QUOTE_CHARS]
            status, why = (check_field(f, value, quote, texts[s.resolved]) if f.name in got
                           else (FAILED, "field missing"))
            report.outcomes.append(Outcome(key, s.display, f.name, value, quote, status, why))
    if spec.per == "file":
        for s in sent:
            if s.display not in seen:
                key = record_key(s.display, displays)
                for f in spec.fields:
                    report.outcomes.append(Outcome(key, s.display, f.name, None, "", FAILED, "no record for this file"))
    return report


def _rank(o: Outcome) -> int:
    """How well an outcome checks out: verified > judge > failed, and a value over none."""
    if o.value is None:
        return 0
    return {VERIFIED: 3, JUDGE: 2, FAILED: 1}[o.status]


def merge_retry(first: Report, retry: Report) -> None:
    """For each failed field of `first`, keep whichever of the two answers checks out better.

    A retry is not automatically better: asked again, the local model can drop a right value it
    quoted badly. Ties keep the first answer. Either way the field is marked `retried`.
    """
    by_key = {(o.record, o.field): o for o in retry.outcomes}
    for i, o in enumerate(first.outcomes):
        if o.status == FAILED and (o.record, o.field) in by_key:
            r = by_key[(o.record, o.field)]
            best = r if _rank(r) > _rank(o) else o
            first.outcomes[i] = Outcome(o.record, o.file, o.field, best.value, best.quote, best.status, best.why,
                                        retried=True, first_value=o.value, first_why=o.why)


def cloud_result(report: Report) -> dict[str, Any]:
    """What goes back to the cloud: values for every record, the check counts, and what to look at."""
    records: dict[str, dict[str, Any]] = {}
    review = []
    for o in report.outcomes:
        records.setdefault(o.record, {})[o.field] = o.value
        if o.status != VERIFIED:
            review.append({"record": o.record, "field": o.field, "value": o.value, "status": o.status,
                           "why": o.why, "quote": o.quote})
    count = {s: sum(1 for o in report.outcomes if o.status == s) for s in (VERIFIED, JUDGE, FAILED)}
    retried = [o for o in report.outcomes if o.retried]
    return {
        "records": records,
        "checks": {"fields": len(report.outcomes), **count, "retried": len(retried),
                   "fixed_by_retry": sum(1 for o in retried if o.status == VERIFIED)},
        "review": review,
        "retried": [{"record": o.record, "field": o.field, "first_value": o.first_value, "first_why": o.first_why,
                     "value": o.value, "status": o.status} for o in retried],
    }
