"""Local measurement of checked extraction (`ask` output `fields`). No cloud model is called.

For each probe the local model extracts fields through subcortex, subcortex checks every field
against the files and re-asks failed ones once, and this script scores every final value against
ground truth. What matters for the cloud model is the cross-tab of check status against truth:

  verified & wrong   the dangerous cell: a value the cloud would trust that is wrong
  judge              values the cloud still has to read a quote for
  failed             values the cloud must redo or check

    python -m bench.workflows.checked_extraction --endpoint local-5060
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench import run as benchrun
from bench.workflows import SUITES
from bench.workflows.core import BENCH, make_local, norm, system_info

CONTRACT_FIELDS_HINTED = {
    "client_name": {"type": "text", "verbatim": True},
    "effective_date": "date",
    "term_months": {"type": "integer", "description": "convert years to months"},
    "auto_renew": "boolean",
    "notice_days": "integer",
    "governing_law": {"type": "text", "after": "laws of"},
    "monthly_fee_eur": {"type": "number", "description": "euros, as a number"},
}
# Both text fields anchored: the most the checks can verify on these contracts.
CONTRACT_FIELDS_ANCHORED = {**CONTRACT_FIELDS_HINTED, "client_name": {"type": "text", "after": "Client representative:"}}
# The same fields with no hints: what the checks can do when the agent gives only types.
CONTRACT_FIELDS_PLAIN = {k: (v if isinstance(v, str) else v["type"]) for k, v in CONTRACT_FIELDS_HINTED.items()}
CONTRACT_INSTRUCTION = ("Extract the terms of each service agreement. governing_law is the text as written "
                        "after 'laws of'.")
MEETING_FIELDS = {
    "owner": {"type": "text", "description": "first name of the final owner, after any reassignment"},
    "due": {"type": "date", "description": "the meeting is on 2026-03-02; resolve today and tomorrow"},
    "task": {"type": "text", "description": "short description"},
}
MEETING_INSTRUCTION = ("List the action items that were actually assigned in this meeting. Leave out anything "
                       "parked or not assigned.")


def _same(got: Any, want: Any) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return got is want
    if isinstance(want, (int, float)):
        try:
            return float(got) == float(want)
        except (TypeError, ValueError):
            return False
    return norm(got).rstrip(".") == norm(want).rstrip(".")


def _status_of(res: dict[str, Any]) -> dict[tuple[str, str], str]:
    st = {(r["record"], r["field"]): r["status"] for r in res["result"]["review"]}
    return {(rec, f): st.get((rec, f), "verified")
            for rec, fields in res["result"]["records"].items() for f in fields}


def score_contracts(res: dict[str, Any], truth: dict[str, dict[str, Any]]) -> dict[str, Any]:
    status = _status_of(res)
    cells: dict[str, int] = {}
    wrong = []
    for cid, fields in truth.items():
        got = res["result"]["records"].get(cid) or {}
        for f, want in fields.items():
            ok = _same(got.get(f), want)
            s = status.get((cid, f), "missing")
            cells[f"{s}_{'right' if ok else 'wrong'}"] = cells.get(f"{s}_{'right' if ok else 'wrong'}", 0) + 1
            if not ok:
                wrong.append({"field": f"{cid}.{f}", "got": got.get(f), "want": want, "status": s})
    first_wrong = sum(1 for r in res["result"].get("retried") or [] if not _same(
        r["first_value"], truth.get(r["record"], {}).get(r["field"])))
    total = sum(len(v) for v in truth.values())
    right = total - len(wrong)
    return {"accuracy": round(right / total, 4), "right": right, "total": total, "cells": cells, "wrong": wrong,
            "retried": len(res["result"].get("retried") or []), "wrong_before_retry_of_retried": first_wrong}


def score_meeting(res: dict[str, Any], truth: list[tuple[str, str, str]]) -> dict[str, Any]:
    recs = list(res["result"]["records"].values())
    status = _status_of(res)
    got = {(norm(r.get("owner")).split()[0] if norm(r.get("owner")) else "", norm(r.get("due"))) for r in recs}
    want = {(o, d) for o, d, _ in truth}
    tp = len(got & want)
    p = tp / len(got) if got else 0.0
    r = tp / len(want)
    by_status: dict[str, int] = {}
    for s in status.values():
        by_status[s] = by_status.get(s, 0) + 1
    return {"f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "precision": round(p, 4), "recall": round(r, 4),
            "items": len(recs), "field_status": by_status, "missed": sorted(want - got), "extra": sorted(got - want)}


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.workflows.checked_extraction")
    ap.add_argument("--matrix", type=Path, default=BENCH / "matrix.toml")
    ap.add_argument("--endpoint", required=True)
    args = ap.parse_args()
    m = benchrun.load_matrix(args.matrix)
    ep = next(e for e in m["endpoint"] if e["name"] == args.endpoint)
    out = BENCH / "results" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-fields")
    out.mkdir(parents=True)
    work = Path(tempfile.mkdtemp(prefix="ws-"))
    rows = []
    try:
        cases = {c.id: c for c in SUITES["private_data"].materialize(work / "contracts")}
        truth = cases["contract-fields"].truth
        files = sorted(str(p) for p in (work / "contracts" / "contracts").glob("SA-*.md"))
        probes = [("contracts, hints, batches of 5", CONTRACT_FIELDS_HINTED, [files[:5], files[5:]]),
                  ("contracts, hints, all 10", CONTRACT_FIELDS_HINTED, [files]),
                  ("contracts, both text fields anchored, all 10", CONTRACT_FIELDS_ANCHORED, [files]),
                  ("contracts, types only, batches of 5", CONTRACT_FIELDS_PLAIN, [files[:5], files[5:]]),
                  ("contracts, types only, all 10", CONTRACT_FIELDS_PLAIN, [files])]
        for label, fields, batches in probes:
            lm = make_local(ep, m["run"], work / "contracts", out / f"{len(rows)}.db")
            merged: dict[str, Any] = {"records": {}, "review": [], "retried": [], "checks": {}}
            for b in batches:
                r = lm.ask(b, CONTRACT_INSTRUCTION, output={"fields": fields, "per": "file"}, max_tokens=0,
                           task_class="extraction")
                if r.get("status") != "ok":
                    merged.setdefault("errors", []).append(r)
                    continue
                for k in ("records",):
                    merged[k].update(r["result"][k])
                for k in ("review", "retried"):
                    merged[k] += r["result"][k]
                for k, v in r["result"]["checks"].items():
                    merged["checks"][k] = merged["checks"].get(k, 0) + v
            res = {"result": merged}
            row = {"probe": label, **score_contracts(res, truth), "checks": merged["checks"], **lm.stats(),
                   "returned_bytes": len(json.dumps(merged)), "errors": merged.get("errors"),
                   "review": merged["review"], "retried_detail": merged["retried"]}
            rows.append(row)
            print(json.dumps(row, default=str)[:1500], flush=True)
            lm.svc.close()

        mcases = {c.id: c for c in SUITES["product"].materialize(work / "product")}
        lm = make_local(ep, m["run"], work / "product", out / "meeting.db")
        r = lm.ask([str(work / "product" / "meetings" / "2026-03-02-product-sync.md")], MEETING_INSTRUCTION,
                   output={"fields": MEETING_FIELDS, "per": "item"}, max_tokens=0, task_class="extraction")
        row = {"probe": "meeting actions, per item", **lm.stats()}
        if r.get("status") == "ok":
            row.update(score_meeting(r, mcases["meeting-actions"].truth), checks=r["result"]["checks"],
                       review=r["result"]["review"], retried_detail=r["result"]["retried"],
                       records=r["result"]["records"], returned_bytes=len(json.dumps(r["result"])))
        else:
            row["error"] = r
        rows.append(row)
        print(json.dumps(row, default=str)[:1500], flush=True)
        lm.svc.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    (out / "results.json").write_text(json.dumps({"system": system_info(), "endpoint": ep, "rows": rows},
                                                 indent=2, default=str))
    print(f"\nresults: {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
