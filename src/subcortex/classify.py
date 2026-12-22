"""Batched classification: the `ask` output mode {"classify": {"items": path, "labels": [...]}}.

The cloud agent names the file of items and the allowed labels. subcortex splits the file into
items itself (CSV rows keyed by their first column, or lines such as `T-07: text`), asks the
local model about a small batch at a time with the labels as a closed set, re-asks once for any
item a batch left out, and returns `{"labels": {id: label}}` in file order.

Batches matter: one call over 120 items ran out of output and mislabelled more of them than
batches of 15 did. The other refs (a taxonomy, a runbook) go with every batch as context.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from subcortex.models import SubcortexError

if TYPE_CHECKING:
    from subcortex.service import SubcortexService

BATCH_SIZE = 15
MAX_LABELS = 50
MAX_ITEM_CHARS = 600
_LINE_ITEM_RE = re.compile(r"^\s*([A-Za-z0-9][\w.\-]{0,40})\s*[:|\t]\s*(\S.*)$")


def _invalid(message: str) -> SubcortexError:
    return SubcortexError(message, error_type="invalid_argument")


@dataclass
class Spec:
    items: str
    labels: list[str]
    descriptions: dict[str, str]
    labels_file: str | None = None  # labels given as the file that defines them, read by subcortex


def parse_spec(output: dict[str, Any]) -> Spec:
    c = output.get("classify")
    if not isinstance(c, dict):
        raise _invalid('`output.classify` must be {"items": "<file>", "labels": [...] or {label: description}}.')
    items = c.get("items")
    if not isinstance(items, str) or not items.strip():
        raise _invalid("`output.classify.items` must name the file that holds the items, one per row or line.")
    raw = c.get("labels")
    if isinstance(raw, str) and raw.strip():
        return Spec(items.strip(), [], {}, labels_file=raw.strip())
    if isinstance(raw, dict):
        labels, descriptions = [str(k) for k in raw], {str(k): str(v) for k, v in raw.items() if v}
    elif isinstance(raw, list):
        labels, descriptions = [str(x) for x in raw], {}
    else:
        raise _invalid("`output.classify.labels` must be the file that defines the labels, a list of labels, "
                       "or a {label: description} object.")
    check_labels(labels)
    return Spec(items.strip(), labels, descriptions)


def check_labels(labels: list[str]) -> None:
    if not 2 <= len(set(labels)) == len(labels) <= MAX_LABELS or any(not lab.strip() for lab in labels):
        raise _invalid(f"Give 2 to {MAX_LABELS} distinct, non-empty labels.")


_BULLET_RE = re.compile(r"^\s*[-*+]\s+(`?)([A-Za-z0-9][\w.\-]{0,40})\1\s*[:\u2013\u2014]\s*(\S.*)$")
_HEADING_RE = re.compile(r"^#{2,6}\s+(`?)([A-Za-z0-9][\w.\-]{0,40})\1[:.]?(?:\s+(.*))?$")


def labels_from_text(text: str) -> dict[str, str]:
    """{label: definition} from a file that defines labels, as either
         - `label`: definition            (a bullet per label, the label in backticks or before a colon)
         ## LABEL-ID Title                 (a heading per label whose first word is an id: it has a
         text up to the next heading       digit, `_`, `-` or backticks; the definition is the title
                                            and the text under it)
    whichever finds more. {} when neither finds two."""
    bullets = {m.group(2): m.group(3).strip() for m in map(_BULLET_RE.match, text.splitlines()) if m}
    headings: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        m = _HEADING_RE.match(line)
        if m and (m.group(1) or re.search(r"[\d_\-]", m.group(2))):
            current = headings.setdefault(m.group(2), [m.group(3) or ""])
        elif line.lstrip().startswith("#"):
            current = None
        elif current is not None and line.strip():
            current.append(line.strip())
    by_heading = {k: " ".join(p for p in v if p).strip() for k, v in headings.items()}
    best = max((bullets, by_heading), key=len)
    return best if len(best) >= 2 else {}


def read_items(path: Path) -> list[tuple[str, str]]:
    """(id, text) per item: CSV/TSV rows keyed by their first column, else `id: text` lines."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out: list[tuple[str, str]] = []
    if path.suffix.lower() in (".csv", ".tsv"):
        rows = list(csv.reader(io.StringIO(text), delimiter="\t" if path.suffix.lower() == ".tsv" else ","))
        for row in rows[1:]:  # the first row is the header
            if row and row[0].strip():
                out.append((row[0].strip(), ", ".join(c.strip() for c in row[1:])))
    else:
        for line in text.splitlines():
            m = _LINE_ITEM_RE.match(line)
            if m:
                out.append((m.group(1), m.group(2).strip()))
    seen: set[str] = set()
    unique = []
    for item_id, body in out:
        if item_id not in seen:
            seen.add(item_id)
            unique.append((item_id, body[:MAX_ITEM_CHARS]))
    return unique


def _prompt(instruction: str, spec: Spec, batch: list[tuple[str, str]]) -> str:
    labels = "\n".join(f"- {lab}" + (f": {spec.descriptions[lab]}" if lab in spec.descriptions else "")
                       for lab in spec.labels)
    items = "\n".join(f"{i}: {t}" for i, t in batch)
    return (f"{instruction}\n\nGive every item below exactly one of these labels:\n{labels}\n"
            "Where the files above define a label, follow that definition exactly: it decides between "
            "labels that both seem to fit.\n\n"
            f"Items (id: text):\n{items}\n\nAnswer with {{\"labels\": {{id: label}}}} for every id above.")


def _schema(spec: Spec, ids: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": {"labels": {
        "type": "object", "properties": {i: {"type": "string", "enum": spec.labels} for i in ids},
        "required": ids, "additionalProperties": False}}, "required": ["labels"]}


def _parse(raw: dict[str, Any], ids: list[str], spec: Spec) -> dict[str, str]:
    try:
        data = json.loads(raw.get("response") or "")
    except ValueError:
        return {}
    got = data.get("labels") if isinstance(data, dict) else None
    if not isinstance(got, dict):
        return {}
    return {i: got[i] for i in ids if got.get(i) in spec.labels}


def run(service: "SubcortexService", spec: Spec, items: list[tuple[str, str]], context: list[Any],
        instruction: str, key: str, task_class: str | None, model: str | None) -> dict[str, Any]:
    labels: dict[str, str] = {}
    raws: list[dict[str, Any]] = []
    first_row: list[int] = []

    def ask(batch: list[tuple[str, str]], tag: str) -> None:
        ids = [i for i, _ in batch]
        raw = service.delegate(instruction=_prompt(instruction, spec, batch), file_paths=context or None,
                               output_format=_schema(spec, ids), task_tag=task_class, model=model,
                               max_tokens=40 + 16 * len(batch), call_key=f"{key}:{tag}")
        raws.append(raw)
        if not first_row and getattr(service, "last_call_id", None) is not None:
            first_row.append(service.last_call_id)
        labels.update(_parse(raw, ids, spec))

    for n in range(0, len(items), BATCH_SIZE):
        ask(items[n:n + BATCH_SIZE], f"b{n // BATCH_SIZE}")
    missing = [(i, t) for i, t in items if i not in labels]
    retried = len(missing)
    for n in range(0, len(missing), BATCH_SIZE):
        ask(missing[n:n + BATCH_SIZE], f"r{n // BATCH_SIZE}")
    ordered = {i: labels[i] for i, _ in items if i in labels}
    counts: dict[str, int] = {}
    for lab in ordered.values():
        counts[lab] = counts.get(lab, 0) + 1
    checks = {"items": len(items), "labelled": len(ordered), "retried": retried,
              "missing": [i for i, _ in items if i not in labels], "counts": counts}
    if first_row and hasattr(service, "telemetry"):
        # the counts only: ids and labels stay out of telemetry
        service.telemetry.set_call_checks(first_row[0], {"items": len(items), "labelled": len(ordered),
                                                         "retried": retried})
    return {"result": {"labels": ordered}, "checks": checks, "raws": raws}
