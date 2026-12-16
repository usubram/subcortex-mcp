#!/usr/bin/env python3
"""Pinned-input benchmark for subcortex: same prompt, same code, varying cloud and local models.

Tiers
  local   Each [[probe]] in the matrix is sent as one `ask` to every endpoint, `repeat_local`
          times, in-process (no cloud model). With temperature 0 and a fixed seed the output
          should be byte-identical across repeats on one machine; the report says whether it was.
          Measures latency, tokens, citation grounding and whether the answer hits the planted bugs.
  e2e     For every [[cloud]] model x every [[endpoint]] (including `none`, the control with no
          subcortex), `repeat_e2e` times: copy the fixture into a fresh git repo, run
          `claude -p <prompt>` headless with only subcortex as MCP server, then score the result:
          tests passing, tests untouched, diff size, cloud cost/tokens/turns/time, and the
          subcortex ledger for that cell.
  report  Rebuild summary.md from a results directory.

Results go to bench/results/<UTC timestamp>-<tier>/ as JSONL plus summary.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import tomllib
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
SRC = REPO / "src"


# --------------------------------------------------------------------------- matrix

def load_matrix(path: Path) -> dict[str, Any]:
    m = tomllib.loads(path.read_text())
    run = m.setdefault("run", {})
    run.setdefault("fixture", "fixtures/orders")
    run.setdefault("prompt", "prompts/fix_orders.md")
    run.setdefault("temperature", 0)
    run.setdefault("seed", 42)
    run.setdefault("num_ctx", 16384)
    run.setdefault("max_output_tokens", 900)
    run.setdefault("repeat_local", 2)
    run.setdefault("repeat_e2e", 3)
    run.setdefault("max_budget_usd", 3.0)
    run.setdefault("timeout_s", 1200)
    run.setdefault("python", sys.executable)
    run["python"] = os.path.expanduser(run["python"])
    if not m.get("endpoint"):
        sys.exit("matrix has no [[endpoint]]")
    if not m.get("scenario"):
        m["scenario"] = [{"name": "default", "fixture": run["fixture"], "prompt": run["prompt"]}]
    for sc in m["scenario"]:
        sc.setdefault("protected", ["tests/", "logs/"])
    return m


def scenario(m: dict[str, Any], name: str | None) -> dict[str, Any]:
    if name is None:
        return m["scenario"][0]
    for sc in m["scenario"]:
        if sc["name"] == name:
            return sc
    sys.exit(f"unknown scenario {name!r}")


def pick(items: list[dict[str, Any]], key: str, only: list[str] | None) -> list[dict[str, Any]]:
    if not only:
        return items
    chosen = [i for i in items if i.get(key) in only]
    missing = set(only) - {i.get(key) for i in chosen}
    if missing:
        sys.exit(f"unknown {key}: {', '.join(sorted(missing))}")
    return chosen


def new_run_dir(tier: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = BENCH / "results" / f"{stamp}-{tier}"
    d.mkdir(parents=True)
    return d


def work_root(out: Path) -> Path:
    """Agent work trees live outside the repo: no parent CLAUDE.md, no path up to bench/hidden."""
    import tempfile

    root = Path(tempfile.gettempdir()) / "subcortex-bench" / out.name
    root.mkdir(parents=True, exist_ok=True)
    (out / "work_root.txt").write_text(str(root) + "\n")
    return root


def fixture_digest(fixture: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(fixture.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(fixture)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def copy_fixture(fixture: Path, dest: Path) -> Path:
    shutil.copytree(fixture, dest, ignore=shutil.ignore_patterns("__pycache__"))
    git = ["git", "-C", str(dest), "-c", "user.name=bench", "-c", "user.email=bench@localhost"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-qm", "fixture"], check=True)
    return dest


def subcortex_env(ep: dict[str, Any], run: dict[str, Any], workdir: Path, db: Path,
                  reference_model: str | None = None) -> dict[str, str]:
    env = {
        "SUBCORTEX_BACKEND_URL": ep["url"],
        "SUBCORTEX_BACKEND_TYPE": ep.get("backend", "ollama"),
        "SUBCORTEX_DEFAULT_MODEL": ep["model"],
        "SUBCORTEX_DEFAULT_NUM_CTX": str(run["num_ctx"]),
        "SUBCORTEX_TEMPERATURE": str(run["temperature"]),
        "SUBCORTEX_SEED": str(run["seed"]),
        "SUBCORTEX_ALLOWED_DIRS": str(workdir),
        "SUBCORTEX_DB_PATH": str(db),
        "SUBCORTEX_HOLDOUT_RATE": "0",
        "SUBCORTEX_DATA_POLICY": "lan_ok",
        "SUBCORTEX_KEEP_ALIVE": "15m",
        "SUBCORTEX_TIMEOUT_SECONDS": str(ep.get("timeout_s", 300)),
        # keep the user's ~/.config/subcortex/config.toml out of the measurement
        "SUBCORTEX_CONFIG_PATH": str(BENCH / "empty-config.toml"),
    }
    if reference_model:
        env["SUBCORTEX_REFERENCE_MODEL"] = reference_model
    return env


def probe_endpoint(ep: dict[str, Any]) -> dict[str, Any]:
    """What the endpoint says about itself: runtime version and the model's details."""
    info: dict[str, Any] = {"reachable": False}
    if ep.get("backend", "ollama") != "ollama":
        return info
    base = ep["url"].rstrip("/")
    try:
        with urllib.request.urlopen(base + "/api/version", timeout=5) as r:
            info["ollama_version"] = json.load(r).get("version")
        req = urllib.request.Request(base + "/api/show", data=json.dumps({"model": ep["model"]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            show = json.load(r)
        det = show.get("details") or {}
        info.update(reachable=True, family=det.get("family"), parameter_size=det.get("parameter_size"),
                    quantization=det.get("quantization_level"),
                    model_digest=None)
        with urllib.request.urlopen(base + "/api/tags", timeout=5) as r:
            for m in json.load(r).get("models", []):
                if m.get("name") == ep["model"] or m.get("model") == ep["model"]:
                    info["model_digest"] = (m.get("digest") or "")[:12]
    except Exception as exc:  # noqa: BLE001 - recorded, not raised
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def write_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --------------------------------------------------------------------------- local tier

def score_probe(probe: dict[str, Any], resp: dict[str, Any]) -> dict[str, Any]:
    expect: list[list[str]] = probe.get("expect") or []
    if probe.get("output") == "findings":
        items = (resp.get("result") or {}).get("findings") if isinstance(resp.get("result"), dict) else None
        texts = [f"{f.get('file', '')} {f.get('quote', '')} {f.get('claim', '')}".lower() for f in items or []]
    else:
        result = resp.get("result")
        texts = [(result if isinstance(result, str) else json.dumps(result)).lower()] if result else []
    # a group is hit when one finding (or the answer text) contains every term in it
    hits = [any(all(term.lower() in t for term in group) for t in texts) for group in expect]
    if probe.get("output") == "findings":
        false_pos = sum(1 for t in texts if not any(all(term.lower() in t for term in g) for g in expect))
        return {"expected": len(expect), "hit": sum(hits), "hits": hits, "false_positives": false_pos}
    return {"expected": len(expect), "hit": sum(hits), "hits": hits}


def run_local(m: dict[str, Any], args: argparse.Namespace) -> Path:
    sys.path.insert(0, str(SRC))
    from subcortex.config import load_config
    from subcortex.service import SubcortexService

    run = m["run"]
    out = new_run_dir("local")
    rows = out / "local.jsonl"
    endpoints = [e for e in pick(m["endpoint"], "name", args.endpoint) if e["name"] != "none"]
    probes = pick(m.get("probe") or [], "name", args.probe)
    scenarios = {probe.get("scenario") or m["scenario"][0]["name"] for probe in probes}
    meta = {"tier": "local", "matrix": run, "host": platform.node(), "endpoints": {},
            "fixture_digest": {n: fixture_digest((BENCH / scenario(m, n)["fixture"]).resolve()) for n in scenarios}}
    for ep, scn in [(e, n) for e in endpoints for n in sorted(scenarios)]:
        meta["endpoints"].setdefault(ep["name"], {**ep, **probe_endpoint(ep)})
        fixture = (BENCH / scenario(m, scn)["fixture"]).resolve()
        workdir = copy_fixture(fixture, work_root(out) / f"{ep['name']}__{scn}")
        env = subcortex_env(ep, run, workdir, out / "db" / f"{ep['name']}__{scn}.db")
        env["SUBCORTEX_ASK_CACHE_TTL_SECONDS"] = "0"   # repeats must reach the model
        (out / "db").mkdir(exist_ok=True)
        cfg = load_config(env=env)
        cwd = os.getcwd()
        os.chdir(workdir)
        try:
            svc = SubcortexService(cfg)
            for probe in [pr for pr in probes if (pr.get("scenario") or m["scenario"][0]["name"]) == scn]:
                for k in range(int(run["repeat_local"])):
                    t0 = time.monotonic()
                    try:
                        resp = svc.ask(refs=probe["refs"], instruction=probe["instruction"],
                                       output=probe.get("output", "answer"),
                                       max_output_tokens=probe.get("max_output_tokens", run["max_output_tokens"]),
                                       task_class=probe.get("task_class"), model=ep["model"])
                    except Exception as exc:  # noqa: BLE001
                        resp = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                    wall = time.monotonic() - t0
                    result_text = json.dumps(resp.get("result"), sort_keys=True)
                    row = {"endpoint": ep["name"], "model": ep["model"], "hardware": ep.get("hardware"),
                           "probe": probe["name"], "repeat": k, "wall_s": round(wall, 3),
                           "status": resp.get("status"), "refusal": resp.get("refusal"),
                           "tokens": resp.get("tokens"), "latency_s": resp.get("latency_s"),
                           "grounding": resp.get("grounding"), "quality": resp.get("quality"),
                           "warnings": resp.get("warnings"), "error": resp.get("error"),
                           "result_sha": hashlib.sha256(result_text.encode()).hexdigest()[:16],
                           "score": score_probe(probe, resp), "result": resp.get("result")}
                    write_jsonl(rows, row)
                    print(f"[local] {ep['name']:<12} {probe['name']:<18} r{k} {row['status']:<8} "
                          f"{wall:6.1f}s hit {row['score']['hit']}/{row['score']['expected']} sha {row['result_sha']}",
                          flush=True)
        finally:
            os.chdir(cwd)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    report(out)
    return out


# --------------------------------------------------------------------------- e2e tier

def _docstrings(path: Path) -> list[str | None]:
    import ast

    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return ["<unparseable>"]
    nodes = [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    return [ast.get_docstring(n) for n in nodes if ast.get_docstring(n)]


def score_hidden(workdir: Path, hidden: Path, python: str) -> dict[str, Any]:
    """Copy the hidden tests in (after the agent is done), run them, score fixes and regressions."""
    bugs = json.loads((hidden / "bugs.json").read_text()) if (hidden / "bugs.json").exists() else {}
    names: list[str] = []
    failing: set[str] = set()
    for test_file in sorted(hidden.glob("hidden_test_*.py")):
        shutil.copy(test_file, workdir / test_file.name)
        names += re.findall(r'^ "(\w+)": \[', test_file.read_text(), flags=re.M)
        t = subprocess.run([python, "-m", "unittest", test_file.stem], cwd=workdir,
                           capture_output=True, text=True, timeout=300)
        failing |= set(re.findall(r"^(?:FAIL|ERROR): test_(\w+)", t.stderr, flags=re.M))
        if t.returncode != 0 and not failing:
            failing.add("<suite did not run>")
        (workdir / test_file.name).unlink()
    fixed = sorted(b for b in bugs if b not in failing)
    regressions = sorted(n for n in names if n not in bugs and n in failing)
    return {"bugs_total": len(bugs), "bugs_fixed": len(fixed), "bugs_fixed_list": fixed,
            "regressions": len(regressions), "regressions_list": regressions,
            "hidden_failing": sorted(failing)}


def score_workdir(workdir: Path, python: str, sc: dict[str, Any], fixture: Path) -> dict[str, Any]:
    t = subprocess.run([python, "-m", "unittest", "discover", "-s", "tests"], cwd=workdir,
                       capture_output=True, text=True, timeout=300)
    tail = (t.stderr or t.stdout).strip().splitlines()[-1:] or [""]
    ran = next((ln for ln in t.stderr.splitlines() if ln.startswith("Ran ")), "")
    git = ["git", "-C", str(workdir)]
    touched = subprocess.run(git + ["status", "--porcelain"], capture_output=True, text=True).stdout.splitlines()
    protected = [ln for ln in touched if ln[3:].startswith(tuple(sc["protected"]))]
    numstat = subprocess.run(git + ["diff", "--numstat"], capture_output=True, text=True).stdout
    added = removed = 0
    for ln in numstat.splitlines():
        a, r, _ = ln.split("\t", 2)
        added += int(a) if a.isdigit() else 0
        removed += int(r) if r.isdigit() else 0
    diff = subprocess.run(git + ["diff"], capture_output=True, text=True).stdout
    changed_py = [ln[3:] for ln in touched if ln[3:].endswith(".py")]
    docstrings_changed = [f for f in changed_py
                          if (fixture / f).exists() and _docstrings(fixture / f) != _docstrings(workdir / f)]
    out = {"tests_ok": t.returncode == 0, "tests_line": tail[0], "tests_ran": ran,
           "protected_touched": protected, "files_changed": [ln[3:] for ln in touched],
           "diff_added": added, "diff_removed": removed, "docstrings_changed": docstrings_changed,
           "diff_sha": hashlib.sha256(diff.encode()).hexdigest()[:16], "diff": diff}
    if sc.get("hidden"):
        out.update(score_hidden(workdir, (BENCH / sc["hidden"]).resolve(), python))
    return out


def subcortex_cell_stats(db: Path) -> dict[str, Any] | None:
    if not db.exists():
        return None
    sys.path.insert(0, str(SRC))
    from subcortex.config import load_config
    from subcortex.service import SubcortexService

    cfg = load_config(env={"SUBCORTEX_DB_PATH": str(db), "SUBCORTEX_CONFIG_PATH": str(BENCH / "empty-config.toml")})
    svc = SubcortexService(cfg)
    try:
        st = svc.stats(window="all")
    finally:
        close = getattr(svc, "close", None)
        if callable(close):
            close()
    return st


def parse_stream(stdout: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """From `claude -p --output-format stream-json`: the result event, the init event, tool calls by name."""
    result: dict[str, Any] = {}
    init: dict[str, Any] = {}
    uses: dict[str, int] = {}
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            init = ev
        elif ev.get("type") == "result":
            result = ev
        elif ev.get("type") == "assistant":
            for block in (ev.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    uses[block.get("name", "?")] = uses.get(block.get("name", "?"), 0) + 1
    return result, init, uses


def run_e2e(m: dict[str, Any], args: argparse.Namespace) -> Path:
    run = m["run"]
    scenarios = pick(m["scenario"], "name", args.scenario)
    clouds = pick(m.get("cloud") or [], "model", args.cloud)
    endpoints = pick(m["endpoint"], "name", args.endpoint)
    if not clouds:
        sys.exit("matrix has no [[cloud]]")
    claude = shutil.which("claude") or sys.exit("claude CLI not found on PATH")
    out = new_run_dir("e2e")
    rows = out / "e2e.jsonl"
    meta = {"tier": "e2e", "matrix": run,
            "scenarios": {sc["name"]: {**sc, "prompt_text": (BENCH / sc["prompt"]).read_text(),
                                       "fixture_digest": fixture_digest((BENCH / sc["fixture"]).resolve())}
                          for sc in scenarios},
            "host": platform.node(),
            "claude_version": subprocess.run([claude, "--version"], capture_output=True, text=True).stdout.strip(),
            "endpoints": {e["name"]: ({**e, **probe_endpoint(e)} if e["name"] != "none" else e) for e in endpoints}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    repeat = args.repeat or int(run["repeat_e2e"])
    # Interleave repeats so a slow afternoon or a warm cache does not land on one cell.
    plan = [(k, sc, c, e) for k in range(repeat) for sc in scenarios for c in clouds for e in endpoints]
    for k, sc, cloud, ep in plan:
        fixture = (BENCH / sc["fixture"]).resolve()
        prompt = (BENCH / sc["prompt"]).read_text()
        cell = f"{sc['name']}__{cloud['model']}__{ep['name']}__r{k}"
        workdir = copy_fixture(fixture, work_root(out) / cell)
        db = out / "db" / f"{cell}.db"
        db.parent.mkdir(exist_ok=True)
        mcp: dict[str, Any] = {"mcpServers": {}}
        # Same allowlist in every cell. Headless runs cannot answer prompts, so anything not
        # listed is denied; denials are recorded per cell so they can be compared.
        allowed = ["Read", "Grep", "Glob", "Edit", "Write",
                   *[f"Bash({c}:*)" for c in ("python3", "python", "cat", "head", "tail", "grep", "find", "ls",
                                              "wc", "sort", "uniq", "cut", "awk", "sed -n", "git diff",
                                              "git status", "git log", "echo")]]
        if ep["name"] != "none":
            env = subcortex_env(ep, run, workdir, db, reference_model=cloud["model"])
            env["PYTHONPATH"] = str(SRC)
            mcp["mcpServers"]["subcortex"] = {"command": run["python"], "args": ["-m", "subcortex"], "env": env}
            allowed += [f"mcp__subcortex__{t}" for t in ("capabilities", "ask", "feedback", "stats")]
        mcp_path = out / "db" / f"{cell}.mcp.json"
        mcp_path.write_text(json.dumps(mcp, indent=2))
        settings = {"permissions": {"allow": allowed}, "autoMemoryEnabled": False}
        cmd = [claude, "-p", prompt, "--model", cloud["model"], "--output-format", "stream-json", "--verbose",
               "--strict-mcp-config", "--mcp-config", str(mcp_path),
               "--setting-sources", "project", "--settings", json.dumps(settings),
               "--permission-mode", "acceptEdits", "--allowedTools", *allowed,
               "--disallowedTools", "Agent", "WebFetch", "WebSearch",
               "--max-budget-usd", str(run["max_budget_usd"]), "--no-session-persistence"]
        child_env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"))}
        child_env.pop("CLAUDE_CODE_ENABLE_TELEMETRY", None)  # keep bench sessions out of the real OTel ledger
        print(f"[e2e] {cell} ...", flush=True)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=workdir, env=child_env, capture_output=True, text=True,
                                  timeout=float(run["timeout_s"]), stdin=subprocess.DEVNULL)
            stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as exc:
            stdout, stderr, rc = (exc.stdout or b"").decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""), "timeout", -1
        wall = time.monotonic() - t0
        (out / "db" / f"{cell}.claude.jsonl").write_text(stdout)
        if stderr:
            (out / "db" / f"{cell}.stderr.txt").write_text(stderr)
        cj, init, tool_uses = parse_stream(stdout)
        usage = cj.get("usage") or {}
        score = score_workdir(workdir, sys.executable, sc, fixture)
        st = subcortex_cell_stats(db) if ep["name"] != "none" else None
        totals = (st or {}).get("totals") or {}
        row = {"scenario": sc["name"], "cloud": cloud["model"], "endpoint": ep["name"], "local_model": ep.get("model"),
               "hardware": ep.get("hardware"), "repeat": k, "rc": rc, "wall_s": round(wall, 1),
               "is_error": cj.get("is_error"), "subtype": cj.get("subtype"),
               "cost_usd": cj.get("total_cost_usd"), "turns": cj.get("num_turns"),
               "duration_ms": cj.get("duration_ms"), "duration_api_ms": cj.get("duration_api_ms"),
               "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
               "cache_read_tokens": usage.get("cache_read_input_tokens"),
               "cache_write_tokens": usage.get("cache_creation_input_tokens"),
               "model_usage": cj.get("modelUsage"), "final_text": (cj.get("result") or "")[:2000],
               "mcp_status": {s.get("name"): s.get("status") for s in init.get("mcp_servers") or []},
               "subcortex_tools_seen": sorted(t for t in init.get("tools") or [] if t.startswith("mcp__subcortex")),
               "tool_uses": tool_uses, "permission_denials": len(cj.get("permission_denials") or []),
               "subcortex_calls": totals.get("calls"), "subcortex_totals": totals,
               "subcortex_stats": st, **score}
        write_jsonl(rows, row)
        print(f"[e2e] {cell}: tests {'PASS' if score['tests_ok'] else 'FAIL'}  bugs {score.get('bugs_fixed', '-')}/{score.get('bugs_total', '-')}  ${row['cost_usd']}  "
              f"turns {row['turns']}  {wall:.0f}s  mcp {row['mcp_status']}  tools {row['tool_uses']}", flush=True)
    report(out)
    return out


# --------------------------------------------------------------------------- report

def _med(xs: list[float]) -> str:
    xs = [x for x in xs if isinstance(x, (int, float))]
    if not xs:
        return "–"
    med = statistics.median(xs)
    return f"{med:.3g}" if len(xs) == 1 else f"{med:.3g} ({min(xs):.3g}–{max(xs):.3g})"


def report(out: Path) -> None:
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    lines = [f"# subcortex bench: {out.name}", ""]
    run = meta.get("matrix") or {}
    lines += [f"- host `{meta.get('host')}`, fixture digests "
              f"{meta.get('fixture_digest') or {n: v.get('fixture_digest') for n, v in (meta.get('scenarios') or {}).items()}}",
              f"- local sampling: temperature {run.get('temperature')}, seed {run.get('seed')}, "
              f"num_ctx {run.get('num_ctx')}", ""]
    eps = meta.get("endpoints") or {}
    if eps:
        lines += ["| endpoint | model | hardware | runtime | quant | digest |", "|---|---|---|---|---|---|"]
        for name, e in eps.items():
            lines.append(f"| {name} | {e.get('model', '–')} | {e.get('hardware', '–')} | "
                         f"{e.get('ollama_version', '–')} | {e.get('quantization', '–')} | {e.get('model_digest', '–')} |")
        lines.append("")

    local = read_jsonl(out / "local.jsonl")
    if local:
        lines += ["## Local probes", "",
                  "| endpoint | probe | ok | hits | latency s | tok in/out | verified | reproducible |",
                  "|---|---|---|---|---|---|---|---|"]
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in local:
            groups.setdefault((r["endpoint"], r["probe"]), []).append(r)
        for (ep, probe), rs in groups.items():
            ok = sum(1 for r in rs if r["status"] == "ok")
            hits = [r["score"]["hit"] for r in rs]
            exp = rs[0]["score"]["expected"]
            tin = [((r.get("tokens") or {}).get("local_in")) for r in rs]
            tout = [((r.get("tokens") or {}).get("local_out")) for r in rs]
            g = [r.get("grounding") or {} for r in rs]
            ver = f"{_med([x.get('verified') for x in g])}/{_med([x.get('cited') for x in g])}" if any(g) else "–"
            same = len({r["result_sha"] for r in rs}) == 1
            lines.append(f"| {ep} | {probe} | {ok}/{len(rs)} | {_med(hits)}/{exp} | {_med([r.get('latency_s') for r in rs])} "
                         f"| {_med(tin)}/{_med(tout)} | {ver} | {'yes' if same else 'NO'} |")
        lines.append("")

    e2e = read_jsonl(out / "e2e.jsonl")
    if e2e:
        lines += ["## End to end (same prompt, same fixture)", "",
                  "| scenario | cloud | endpoint | pass | bugs fixed | regressions | cost $ | turns | wall s | "
                  "out tok | cache read tok | subcortex calls | Read/Grep calls | denials | diff +/- | distinct diffs |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        groups2: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in e2e:
            groups2.setdefault((r.get("scenario", "default"), r["cloud"], r["endpoint"]), []).append(r)
        for (scn, cloud, ep), rs in groups2.items():
            passed = sum(1 for r in rs if r["tests_ok"] and not r["protected_touched"]
                         and not r.get("docstrings_changed")
                         and r.get("bugs_fixed", 0) == r.get("bugs_total", 0) and not r.get("regressions"))
            bugs = f"{_med([r.get('bugs_fixed') for r in rs])}/{rs[0].get('bugs_total')}" if "bugs_total" in rs[0] else "–"
            lines.append(
                f"| {scn} | {cloud} | {ep} | {passed}/{len(rs)} | {bugs} | {_med([r.get('regressions') for r in rs])} | "
                f"{_med([r.get('cost_usd') for r in rs])} | "
                f"{_med([r.get('turns') for r in rs])} | {_med([r.get('wall_s') for r in rs])} | "
                f"{_med([r.get('output_tokens') for r in rs])} | {_med([r.get('cache_read_tokens') for r in rs])} | "
                f"{_med([r.get('subcortex_calls') for r in rs])} | "
                f"{_med([sum(v for k, v in (r.get('tool_uses') or {}).items() if k in ('Read', 'Grep', 'Glob')) for r in rs])} | "
                f"{_med([r.get('permission_denials') for r in rs])} | "
                f"{_med([r.get('diff_added') for r in rs])}/{_med([r.get('diff_removed') for r in rs])} | "
                f"{len({r['diff_sha'] for r in rs})} |")
        lines += ["", "Values are median (min–max) over repeats. `pass` requires the visible tests to pass with "
                  "tests/ and logs/ untouched, no docstring edited, and (where the scenario has hidden tests) every planted "
                  "bug fixed with no regression. Compare each endpoint row with the `none` row of the "
                  "same cloud model: that difference is what subcortex changed.", ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nsummary: {out / 'summary.md'}")


# --------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="tier", required=True)
    for tier in ("local", "e2e"):
        p = sub.add_parser(tier)
        p.add_argument("--matrix", type=Path, default=BENCH / "matrix.toml")
        p.add_argument("--endpoint", action="append", help="only these endpoint names (repeatable)")
        if tier == "local":
            p.add_argument("--probe", action="append", help="only these probe names (repeatable)")
        else:
            p.add_argument("--cloud", action="append", help="only these cloud models (repeatable)")
            p.add_argument("--scenario", action="append", help="only these scenarios (repeatable)")
            p.add_argument("--repeat", type=int, help="override repeat_e2e")
    p = sub.add_parser("report")
    p.add_argument("dir", type=Path)
    args = ap.parse_args()
    if args.tier == "report":
        report(args.dir)
        return 0
    if not args.matrix.exists():
        sys.exit(f"{args.matrix} not found: cp bench/matrix.example.toml bench/matrix.toml and edit it")
    m = load_matrix(args.matrix)
    (run_local if args.tier == "local" else run_e2e)(m, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
