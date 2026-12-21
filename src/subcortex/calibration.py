"""Measured accuracy of the local model per kind of work, from scored evaluations.

`capabilities` reports two kinds of evidence. Usage evidence (the `envelope`) comes from this
machine's own delegations and the cloud agent's feedback on them, so it is empty until the agent
has delegated. Measured evidence comes from this file: the local model's scores on tasks with
known answers (the workflow evals in `bench/workflows`, or any evaluation that writes the same
format), so an agent can see how good the local model is before it has ever used it.

File format (JSON, default `$XDG_DATA_HOME/subcortex/calibration.json`):

    {"version": 1,
     "entries": [{"model": "qwen2.5-coder:7b", "model_digest": "dae161e27b0e",
                  "hardware": "RTX 5060 Laptop, 8 GB", "kind": "extraction",
                  "quality": 0.97, "worst": 0.91, "cases": {"private_data/contract-fields": 1.0, ...},
                  "runs": 3, "measured_at": "2026-12-16", "source": "bench.workflows"}]}

`quality` is the mean case score in [0, 1] against ground truth; `worst` the lowest case score.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# The kinds of work an evaluation measures, in words an agent can match a new task against.
KINDS: dict[str, str] = {
    "extraction": "pull named fields or facts out of documents into a fixed structure",
    "inventory": "list every item of a kind in code or docs (env vars, imports, public functions)",
    "classification": "sort many short items into a fixed set of labels",
    "status_tracking": "check items against a list (which tasks are done, which code implements a spec)",
    "code_location": "find the file and function where a behaviour lives",
    "log_triage": "find the first failure and its cause in long logs",
    "review_judgement": "judge whether code or docs break rules or specs",
}

FORMAT_VERSION = 1


def load_entries(path: Path | None) -> list[dict[str, Any]]:
    """Entries from the calibration file; a missing or unreadable file means no entries."""
    if path is None:
        return []
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return []
    return [e for e in entries if isinstance(e, dict) and e.get("model") and e.get("kind")
            and isinstance(e.get("quality"), (int, float))]


def measured_for(entries: list[dict[str, Any]], model: str | None, digest: str | None = None
                 ) -> list[dict[str, Any]]:
    """Compact rows for `capabilities`: only entries measured on this model, best first.

    A digest recorded at measurement time must match the model now installed, when both are
    known: a re-pulled or requantized model under the same name is a different model.
    """
    if not model:
        return []
    rows = []
    for e in entries:
        if e["model"] != model:
            continue
        if digest and e.get("model_digest") and not str(digest).startswith(str(e["model_digest"])):
            continue
        row: dict[str, Any] = {
            "kind": e["kind"],
            "what": KINDS.get(e["kind"], e.get("what", "")),
            "quality": round(float(e["quality"]), 2),
            "worst": round(float(e.get("worst", e["quality"])), 2),
            "cases": len(e.get("cases") or {}) or None,
            "measured": e.get("measured_at"),
        }
        rows.append({k: v for k, v in row.items() if v not in (None, "")})
    rows.sort(key=lambda r: (-r["quality"], r["kind"]))
    return rows


def merge(path: Path, new_entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Write `new_entries` into the file, replacing earlier entries for the same model and kind."""
    keep = [e for e in load_entries(path)
            if (e["model"], e["kind"]) not in {(n["model"], n["kind"]) for n in new_entries}]
    data = {"version": FORMAT_VERSION, "entries": keep + new_entries}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return data
