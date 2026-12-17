"""Explain workflow-eval runs in plain sentences: what each agent did, what it cost, and why.

    python -m bench.workflows analyze bench/results/<run> [more result dirs...] [--out FILE]

Every hybrid-tool run is compared with the newest warm cloud-only run of the same case and cloud
model found in the given directories. The report leads with one verdict per comparison, each
backed by its numbers, then a table, then one card per run with the evidence: the agent's steps,
where the money and time went, the local calls and their checks, feedback, and wrong items.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

# $ per million tokens (input, output, cache write, cache read), fitted to this harness's runs.
# Used only to split a run's reported total cost into parts; the total is Claude Code's own figure.
RATES = {"claude-sonnet-5-5": (2.0, 10.0, 4.0, 0.10), "claude-haiku-5-5": (0.10, 0.50, 0.20, 0.010)}
SOURCE_TOOLS = {"Read", "Grep", "Glob", "Bash"}


# ------------------------------------------------------------------------------------------- loading


def _cell_dir(d: Path, r: dict[str, Any]) -> Path:
    return d / "cells" / (f'{r["suite"]}__{r["case"]}__{r["arm"]}__{r.get("cloud") or "-"}__'
                          f'{r.get("endpoint") or "-"}__r{r.get("repeat", 0)}')


def _events(cell: Path) -> list[dict[str, Any]]:
    p = cell / "claude.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def _db(cell: Path) -> dict[str, Any]:
    p = cell / "subcortex.db"
    if not p.exists():
        return {"calls": [], "feedback": []}
    con = sqlite3.connect(p)
    con.row_factory = sqlite3.Row
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(delegation_calls)")}
        calls = [dict(r) for r in con.execute(
            "SELECT call_key, status, error_type, output_format, prompt_tokens, completion_tokens, "
            f"total_latency_ms, finish_reason{', checks_json' if 'checks_json' in cols else ''} "
            "FROM delegation_calls ORDER BY rowid")]
        fb = [dict(r) for r in con.execute("SELECT event, reason_code, note FROM call_feedback ORDER BY rowid")]
        blocked = {r[0]: r[1] for r in con.execute(
            "SELECT tool_name, SUM(blocked_seconds) FROM tool_io GROUP BY tool_name")} if _has(con, "tool_io") else {}
    finally:
        con.close()
    return {"calls": calls, "feedback": fb, "blocked": blocked}


def _has(con: sqlite3.Connection, table: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def load(dirs: list[Path]) -> list[dict[str, Any]]:
    runs = []
    for d in sorted(dirs, key=lambda p: p.name):
        f = d / "runs.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["arm"] == "local":
                continue
            cell = _cell_dir(d, r)
            r["_dir"], r["_cell"] = d.name, cell
            evs = _events(cell)
            r["_steps"] = steps(evs)
            r["_ask_checks"] = ask_checks(evs)
            r["_ask_results"] = ask_results(evs)
            if r.get("requests") is None and evs:  # rows from before the harness counted requests
                from bench.workflows.core import request_stats
                r["requests"] = request_stats((cell / "claude.jsonl").read_text())["n"]
            r["_db"] = _db(cell)
            runs.append(r)
    return runs


# ------------------------------------------------------------------------------------------- facts


def steps(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The agent's tool calls in order: tool, a short argument, and whether it was blocked."""
    out: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for e in events:
        if e.get("type") == "assistant":
            for b in (e.get("message") or {}).get("content") or []:
                if b.get("type") != "tool_use":
                    continue
                name = b["name"].replace("mcp__subcortex__", "")
                i = b.get("input") or {}
                if name == "ask":
                    out_ = i.get("output")
                    mode = (next(iter(out_)) if isinstance(out_, dict) else out_) or "answer"
                    arg = f"output={mode}, {len(i.get('refs') or [])} ref(s)"
                elif name == "feedback":
                    arg = i.get("event") or ""
                else:
                    arg = str(i.get("file_path") or i.get("pattern") or i.get("command") or "")
                    arg = arg.splitlines()[0][:60] if arg else ""
                st = {"tool": name, "arg": arg, "blocked": False}
                by_id[b.get("id")] = st
                out.append(st)
        if e.get("type") == "user" and isinstance((e.get("message") or {}).get("content"), list):
            for b in e["message"]["content"]:
                if b.get("type") == "tool_result" and b.get("is_error") and b.get("tool_use_id") in by_id:
                    by_id[b["tool_use_id"]]["blocked"] = True
    return out


def ask_results(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The `ask` results the agent received, as parsed JSON envelopes."""
    found: list[dict[str, Any]] = []
    for e in events:
        if e.get("type") != "user" or not isinstance((e.get("message") or {}).get("content"), list):
            continue
        for b in e["message"]["content"]:
            if b.get("type") != "tool_result":
                continue
            c = b.get("content")
            texts = [c] if isinstance(c, str) else [x.get("text", "") for x in c or [] if isinstance(x, dict)]
            for t in texts:
                try:
                    env = json.loads(t)
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(env, dict) and "call_id" in env and isinstance(env.get("result"), dict):
                    found.append(env)
    return found


def ask_checks(events: list[dict[str, Any]]) -> dict[str, int]:
    """Field-check counts from the `ask` results the agent received (for runs before checks_json)."""
    total: dict[str, int] = {}
    for e in events:
        if e.get("type") != "user" or not isinstance((e.get("message") or {}).get("content"), list):
            continue
        for b in e["message"]["content"]:
            if b.get("type") != "tool_result":
                continue
            c = b.get("content")
            texts = [c] if isinstance(c, str) else [x.get("text", "") for x in c or [] if isinstance(x, dict)]
            for t in texts:
                try:
                    env = json.loads(t)
                except (json.JSONDecodeError, TypeError):
                    continue
                ch = (env.get("result") or {}).get("checks") if isinstance(env, dict) and isinstance(env.get("result"), dict) else None
                for k, v in (ch or {}).items():
                    if isinstance(v, int):
                        total[k] = total.get(k, 0) + v
    return total


def timeline(st: list[dict[str, Any]]) -> str:
    """`capabilities → ask(output=fields, 1 ref(s)) → Read ×10 → Write` with repeats folded."""
    parts: list[list[Any]] = []
    for s in st:
        label = s["tool"] + (f"({s['arg']})" if s["tool"] in ("ask", "feedback") else "")
        label += " [blocked]" if s["blocked"] else ""
        if parts and parts[-1][0] == label:
            parts[-1][1] += 1
        else:
            parts.append([label, 1])
    return " → ".join(f"{l} ×{n}" if n > 1 else l for l, n in parts) or "(no tool calls)"


def money(r: dict[str, Any]) -> dict[str, float]:
    """Split the run's total cost into input, output, cache writes and cache reads."""
    rates = RATES.get(r.get("cloud") or "")
    total = r.get("cost_usd") or 0.0
    if not rates:
        return {"total": total}
    parts = {"input": (r.get("input_tokens") or 0) * rates[0], "output": (r.get("output_tokens") or 0) * rates[1],
             "cache_write": (r.get("cache_write_tokens") or 0) * rates[2],
             "cache_read": (r.get("cache_read_tokens") or 0) * rates[3]}
    est = sum(parts.values()) or 1.0
    return {"total": total, **{k: v / est * total for k, v in parts.items()}}


def facts(r: dict[str, Any]) -> dict[str, Any]:
    st = r["_steps"]
    calls = r["_db"]["calls"]
    asks = [s for s in st if s["tool"] == "ask"]
    first_ask = next((i for i, s in enumerate(st) if s["tool"] == "ask"), None)
    after = st[first_ask + 1:] if first_ask is not None else []
    checks: dict[str, int] = {}
    for c in calls:
        for k, v in json.loads(c.get("checks_json") or "{}").items():
            if isinstance(v, int):
                checks[k] = checks.get(k, 0) + v
    if not checks:
        checks = r.get("_ask_checks") or {}
    local_s = sum((c.get("total_latency_ms") or 0) for c in calls) / 1000
    return {
        "asks": len(asks), "ask_modes": sorted({s["arg"].split(",")[0].removeprefix("output=") for s in asks}),
        "local_calls": len(calls), "local_s": round(local_s, 1),
        "local_failed": [c for c in calls if c["status"] != "ok"],
        "source_reads_after": sum(1 for s in after if s["tool"] in SOURCE_TOOLS and not s["blocked"]),
        "source_reads_total": sum(1 for s in st if s["tool"] in SOURCE_TOOLS and not s["blocked"]),
        "blocked": [s["tool"] for s in st if s["blocked"]],
        "checks": checks, "feedback": r["_db"]["feedback"],
        "cloud_s": round(r["duration_api_ms"] / 1000, 1) if r.get("duration_api_ms") else None,
        "money": money(r),
    }


# ------------------------------------------------------------------------------------------- blame


def wrong_items(score: dict[str, Any] | None) -> list[str]:
    """A scorer's wrong, missed and extra items as comparable strings."""
    sc = score or {}
    items = [*(sc.get("wrong") or []), *(sc.get("missed") or []), *(sc.get("extra") or [])]
    return [x if isinstance(x, str) else json.dumps(x) for x in items]


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return " ".join(str(a).lower().split()).rstrip(".") == " ".join(str(b).lower().split()).rstrip(".")


def _find(answer: Any, record: str, field: str) -> tuple[bool, Any]:
    """The value the final answer holds for `record`.`field`, wherever the record sits in it."""
    if isinstance(answer, dict):
        rec = answer.get(record)
        if isinstance(rec, dict) and field in rec:
            return True, rec[field]
        for v in answer.values():
            hit = _find(v, record, field)
            if hit[0]:
                return hit
    elif isinstance(answer, list):
        for v in answer:
            hit = _find(v, record, field)
            if hit[0]:
                return hit
    return False, None


def blame(r: dict[str, Any]) -> list[dict[str, str]]:
    """For each wrong item, who made the error: the local model, subcortex's check, or Claude.

    Without a local result it is Claude's own work. With a checked extraction (`fields`) each wrong
    `record.field` is traced: the local value, its check status, and what Claude finally wrote. With
    a local draft, items wrong in both the draft and the answer were inherited and missed by Claude.
    Otherwise, if Claude used the local result unchanged, the local result is the likely source.
    """
    items = wrong_items(r.get("score"))
    if not items:
        return []
    if r["arm"] == "cloud":
        return [{"item": i, "who": "Claude", "why": "cloud-only run: Claude did all the work"} for i in items]
    if r["arm"] == "hybrid-draft":
        if not r.get("draft_score"):
            return [{"item": i, "who": "Claude", "why": "there was no scored local draft"} for i in items]
        in_draft = set(wrong_items(r.get("draft_score")))
        return [{"item": i, "who": "local model, missed by Claude" if i in in_draft else "Claude",
                 "why": "wrong in the local draft too; Claude kept it" if i in in_draft
                 else "the local draft had this right; Claude changed it"} for i in items]
    records: dict[str, dict[str, Any]] = {}
    status: dict[tuple[str, str], str] = {}
    for env in r.get("_ask_results") or []:
        res = env["result"]
        if env.get("output") == "fields" and isinstance(res.get("records"), dict):
            records.update(res["records"])
            for x in res.get("review") or []:
                status[(x["record"], x["field"])] = x["status"]
    fb = [x for x in r["_db"]["feedback"] if x["event"] != "skip"]
    used_as_is = bool(fb) and fb[-1]["event"] == "accept"
    out = []
    for i in items:
        rec, _, field = i.partition(".")
        if records and rec in records and field in records[rec]:
            local = records[rec][field]
            st = status.get((rec, field), "verified")
            found, final = _find(r.get("answer"), rec, field)
            if found and not _same_value(local, final):
                out.append({"item": i, "who": "Claude",
                            "why": f"the local model said {local!r} ({st}); Claude changed it to {final!r}"})
            elif st == "verified":
                out.append({"item": i, "who": "subcortex check",
                            "why": f"the local model said {local!r} and the check labelled it verified"})
            else:
                out.append({"item": i, "who": "local model, missed by Claude",
                            "why": f"the local model said {local!r}; it was sent to Claude to {st == 'judge' and 'judge' or 'redo'} "
                                   f"and Claude kept it"})
        elif not r.get("_ask_results"):
            out.append({"item": i, "who": "Claude", "why": "Claude did not delegate; its own work"})
        elif used_as_is:
            out.append({"item": i, "who": "local model (likely)",
                        "why": "Claude used the local result unchanged; it holds no per-item record to confirm"})
        else:
            out.append({"item": i, "who": "unclear",
                        "why": "Claude delegated and changed the result; this output cannot be traced per item"})
    return out


def blame_line(b: list[dict[str, str]]) -> str:
    counts: dict[str, int] = {}
    for x in b:
        counts[x["who"]] = counts.get(x["who"], 0) + 1
    head = ", ".join(f"{w} {n}" for w, n in counts.items())
    detail = "; ".join(f"{x['item']}: {x['why']}" for x in b[:4])
    return f"Who got it wrong: {head}. {detail}" + (" …" if len(b) > 4 else "") + "."


# ------------------------------------------------------------------------------------------- verdicts


def _pct(a: float, b: float) -> str:
    if not b:
        return "n/a"
    d = (a - b) / b * 100
    return f"{d:+.0f}%"


def _q(x: Any) -> str:
    return "–" if x is None else f"{x:.2f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def baseline_for(r: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    cands = [b for b in runs if b["arm"] == "cloud" and b["case"] == r["case"] and b["suite"] == r["suite"]
             and b.get("cloud") == r.get("cloud") and b.get("quality") is not None and not b.get("cloud_error")]
    warm = [b for b in cands if not b.get("cache_cold")]
    return (warm or cands or [None])[-1]


def what_claude_did(f: dict[str, Any], r: dict[str, Any] | None = None) -> str:
    if r is not None and r["arm"] == "hybrid-draft":
        dq = (r.get("draft_score") or {}).get("quality")
        fixed = sorted(set(wrong_items(r.get("draft_score"))) - set(wrong_items(r.get("score"))))
        return (f"The local model wrote a draft answer first ({f['local_calls']} call(s), {f['local_s']} s, draft "
                f"quality {_q(dq)}); Claude then made {f['source_reads_total']} read/search call(s) of its own "
                f"to check it" + (f" and fixed the draft's errors: {', '.join(fixed[:5])}." if fixed else "."))
    if not f["asks"]:
        skip = [x for x in f["feedback"] if x["event"] == "skip"]
        why = f' It said: "{skip[0]["note"] or skip[0]["reason_code"]}".' if skip else " It gave no reason."
        return f"Claude did not delegate; it did the work itself ({f['source_reads_total']} read/search calls).{why}"
    s = (f"Claude delegated ({f['asks']} ask call(s), output {', '.join(f['ask_modes'])}); the local model ran "
         f"{f['local_calls']} call(s) for {f['local_s']} s")
    if f["local_failed"]:
        s += f", {len(f['local_failed'])} of them failed ({', '.join(c['error_type'] or c['status'] for c in f['local_failed'])})"
    s += "."
    c = f["checks"]
    if c.get("fields"):
        s += (f" subcortex checked {c['fields']} fields: {c.get('verified', 0)} verified, {c.get('judge', 0)} for "
              f"Claude to judge, {c.get('failed', 0)} failed; {c.get('retried', 0)} retried, "
              f"{c.get('fixed_by_retry', 0)} fixed by the retry.")
    fb = [x for x in f["feedback"] if x["event"] != "skip"]
    if fb:
        x = fb[-1]
        s += f' Claude\'s feedback: {x["event"]} ({x["reason_code"]})' + (f': "{x["note"]}"' if x["note"] else "") + "."
    else:
        s += " Claude gave no feedback."
    n = f["source_reads_after"]
    if n:
        s += f" After the delegation Claude made {n} read/search call(s) of its own on the sources."
    else:
        s += " Claude did not open the sources after delegating."
    return s


def verdict(r: dict[str, Any], b: dict[str, Any] | None) -> tuple[str, list[str]]:
    f = facts(r)
    lines = [what_claude_did(f, r)]
    if b is None:
        return "no cloud-only run to compare with", lines
    fb_ = facts(b)
    q, qb = r.get("quality"), b.get("quality")
    wrong = (r.get("score") or {}).get("wrong") or (r.get("score") or {}).get("missed") or []
    if q is None:
        lines.append("Quality: not scored (no answer).")
    elif q < qb:
        lines.append(f"Quality: worse, {_q(q)} vs {_q(qb)}. Wrong: {', '.join(map(str, wrong[:5]))}.")
    elif q > qb:
        lines.append(f"Quality: better, {_q(q)} vs {_q(qb)}.")
    else:
        lines.append(f"Quality: the same ({_q(q)}).")
    bl = blame(r)
    if bl:
        lines.append(blame_line(bl))
    m, mb = f["money"], fb_["money"]
    cost_line = (f"Cost: ${m['total']:.4f} vs ${mb['total']:.4f} for cloud only"
                 f"{'' if b['_dir'] == r['_dir'] else ' (run ' + b['_dir'] + ')'} ({_pct(m['total'], mb['total'])})")
    if "output" in m and "output" in mb:
        deltas = {k: m[k] - mb[k] for k in ("cache_read", "cache_write", "output", "input")}
        big = max(deltas, key=lambda k: abs(deltas[k]))
        names = {"cache_read": "re-reading the conversation from cache", "cache_write": "writing new context to cache",
                 "output": "Claude's output", "input": "uncached input"}
        cost_line += (f"; the biggest difference is {names[big]} ({deltas[big]:+.4f} $). Model requests "
                      f"{r.get('requests', '?')} vs {b.get('requests', '?')}: each extra request re-reads the "
                      f"whole conversation." if big in ("cache_read", "cache_write") and r.get("requests") != b.get("requests")
                      else f"; the biggest difference is {names[big]} ({deltas[big]:+.4f} $).")
    if r.get("cache_cold") or b.get("cache_cold"):
        cost_line += " Caution: a cold cache in one of the runs inflates its cost."
    lines.append(cost_line)
    lines.append(f"Time: {r.get('wall_s')} s vs {b.get('wall_s')} s"
                 + (f"; the local model took {f['local_s']} s of it" if f["local_s"] else "")
                 + (f", Claude's own model time {f['cloud_s']} s" if f["cloud_s"] is not None else "") + ".")
    if b.get("egress_count") or r.get("egress_count"):
        lines.append(f"Sensitive values sent to the cloud: {r.get('egress_count')} vs {b.get('egress_count')}.")
    # one-line verdict
    if r["arm"] == "hybrid-draft":
        d = (m["total"] - mb["total"]) / mb["total"] if mb["total"] else 0
        head = f"checked a local draft; {'cheaper' if d < -0.05 else 'about the same cost' if d <= 0.10 else 'cost more'}"
    elif not f["asks"]:
        head = "did not delegate"
    elif any(x["event"] == "reject" for x in f["feedback"]):
        head = "delegated, but Claude rejected the result and redid the work"
    elif q is not None and qb is not None and q < qb:
        head = "delegated and lost quality"
    else:
        d = (m["total"] - mb["total"]) / mb["total"] if mb["total"] else 0
        priv = (r.get("egress_count") or 0) < (b.get("egress_count") or 0)
        if d <= -0.05:
            head = "delegated and saved money"
        elif d <= 0.10:
            head = "delegated and broke even on cost" + (", with less sensitive data sent" if priv else "")
        else:
            head = "delegated and cost more" + (", but sent less sensitive data" if priv else "")
    return head, lines


# ------------------------------------------------------------------------------------------- report


def render(runs: list[dict[str, Any]]) -> str:
    hyb = [r for r in runs if r["arm"] in ("hybrid-tool", "hybrid-draft") and not r.get("cloud_error")]
    out = ["# What happened in these runs", "",
           f"Result folders: {', '.join(sorted({r['_dir'] for r in runs}))}. Each delegating run is compared with "
           "the newest warm cloud-only run of the same case and cloud model.", "", "## Verdicts", ""]
    rows, orphans = [], []
    for r in hyb:
        b = baseline_for(r, runs)
        head, lines = verdict(r, b)
        if b is None:
            orphans.append(f"- {r['case']} · {r['arm']} · {r.get('cloud')}: {lines[0]}")
            continue
        out.append(f"**{r['case']} · {r['arm']} · {r.get('cloud')}: {head}.**")
        out += [f"- {x}" for x in lines] + [""]
        rows.append((r, b))
    if orphans:
        out += ["### Without a cloud-only run to compare with", "",
                "Run the `cloud` arm of these cases to judge them.", "", *orphans, ""]
    if not hyb:
        out += ["No delegating runs in these folders.", ""]
    out += ["## Side by side", "",
            "| case | cloud model | arm | quality | cost $ | vs cloud | requests | wall s | local s | sensitive sent | "
            "delegated | feedback |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    seen = set()
    for r, b in rows:
        for x in ([b] if b and id(b) not in seen else []) + [r]:
            seen.add(id(x))
            f = facts(x)
            fb = next((y for y in reversed(f["feedback"])), None)
            out.append(f"| {x['case']} | {x.get('cloud')} | {x['arm']} | {_q(x.get('quality'))} | "
                       f"{x.get('cost_usd') or 0:.4f} | {_pct(x.get('cost_usd') or 0, b.get('cost_usd') or 0) if b and x is not b else '–'} | "
                       f"{x.get('requests', '?')} | {x.get('wall_s')} | {f['local_s'] or '–'} | {x.get('egress_count', '–')} | "
                       f"{'yes' if f['asks'] else ('–' if x['arm'] == 'cloud' else 'no')} | "
                       f"{(fb['event'] + ' (' + fb['reason_code'] + ')') if fb else '–'} |")
    out += ["", "## Run cards", ""]
    for r in runs:
        if r.get("cloud_error"):
            out += [f"### {r['case']} · {r['arm']} · {r.get('cloud')} ({r['_dir']})", "",
                    f"Not run: the cloud model failed ({r['cloud_error']}).", ""]
            continue
        f = facts(r)
        m = f["money"]
        out += [f"### {r['case']} · {r['arm']} · {r.get('cloud')} ({r['_dir']})", "",
                f"- **Steps:** {timeline(r['_steps'])}"]
        if "output" in m:
            out.append(f"- **Money:** ${m['total']:.4f} = cache reads ${m['cache_read']:.4f} + cache writes "
                       f"${m['cache_write']:.4f} + output ${m['output']:.4f} + input ${m['input']:.4f} "
                       f"({r.get('requests', '?')} model requests{', cold cache' if r.get('cache_cold') else ''})")
        else:
            out.append(f"- **Money:** ${m['total']:.4f}")
        if f["cloud_s"] is not None:
            other = max(0.0, (r.get("wall_s") or 0) - f["cloud_s"] - f["local_s"])
            out.append(f"- **Time:** {r.get('wall_s')} s = Claude's model {f['cloud_s']} s + local model "
                       f"{f['local_s']} s + tools and start-up {other:.1f} s")
        else:
            out.append(f"- **Time:** {r.get('wall_s')} s (local model {f['local_s']} s)")
        for c in r["_db"]["calls"]:
            ch = json.loads(c.get("checks_json") or "{}")
            chs = (f", checks: {ch.get('verified', 0)} verified / {ch.get('judge', 0)} judge / "
                   f"{ch.get('failed', 0)} failed") if ch else ""
            retry = " (retry)" if (c.get("call_key") or "").endswith(":retry") else ""
            out.append(f"- **Local call{retry}:** {c['status']}{' ' + c['error_type'] if c.get('error_type') else ''}, "
                       f"{c['prompt_tokens']} in / {c['completion_tokens']} out, "
                       f"{(c['total_latency_ms'] or 0) / 1000:.1f} s{chs}")
        c = f["checks"]
        if c.get("fields"):
            out.append(f"- **Field checks:** {c['fields']} fields: {c.get('verified', 0)} verified, "
                       f"{c.get('judge', 0)} to judge, {c.get('failed', 0)} failed; {c.get('retried', 0)} retried, "
                       f"{c.get('fixed_by_retry', 0)} fixed")
        for x in f["feedback"]:
            out.append(f"- **Feedback:** {x['event']} ({x['reason_code']})" + (f': "{x["note"]}"' if x["note"] else ""))
        if f["blocked"]:
            out.append(f"- **Blocked by Claude Code:** {', '.join(f['blocked'])} (each costs a request)")
        sc = r.get("score") or {}
        wrong = sc.get("wrong") or [*(sc.get("missed") or []), *(sc.get("extra") or [])]
        out.append(f"- **Quality:** {_q(r.get('quality'))}" + (f"; wrong: {', '.join(map(str, wrong[:8]))}" if wrong else ""))
        for x in blame(r)[:8]:
            out.append(f"  - {x['item']}: **{x['who']}**, {x['why']}")
        if r.get("egress_count") is not None:
            out.append(f"- **Sensitive values seen by the cloud:** {r['egress_count']}")
        trace = r["_cell"] / "trace.md"
        if trace.exists():
            out.append(f"- **Full trace:** `{trace}`")
        out.append("")
    out += ["---", "Cost parts are the run's reported total split by token counts at fitted rates "
            f"({', '.join(RATES)}). \"Sensitive\" counts the case's marked values that appeared anywhere the "
            "cloud model could see them."]
    return "\n".join(out) + "\n"


def analyze(dirs: list[Path], out: Path | None = None) -> Path:
    runs = load(dirs)
    text = render(runs)
    target = out or (sorted(dirs, key=lambda p: p.name)[-1] / "analysis.md")
    target.write_text(text)
    return target
