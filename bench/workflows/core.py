"""Workflow eval harness: suites, cases, arms, runners, scoring and reports.

A **suite** is one real-world workflow (spec-driven development, exploration, review, ...).
It builds a fixture (deterministically) and lists **cases**: one task each, with ground truth
and a scorer. Every case can run under four **arms**:

  local         the local model does the whole task through subcortex (no cloud, no egress)
  cloud         the frontier model alone, headless `claude -p`, no subcortex
  hybrid-tool   the frontier model with subcortex as an MCP server and the routing rule in CLAUDE.md
  hybrid-draft  the local model drafts the answer first; the frontier model verifies and finalizes it

Every arm produces the same `answer.json`, scored by the case. Runs record quality, cloud
cost/tokens/turns, local calls/tokens/seconds, wall time, sensitive-data egress (values a
case marks sensitive that appeared anywhere in what the frontier model saw), and the system
(OS, machine) plus the local endpoint's hardware/runtime/model digest.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from bench import run as benchrun

BENCH = benchrun.BENCH
REPO = benchrun.REPO
SRC = benchrun.SRC
ARMS = ("local", "cloud", "hybrid-tool", "hybrid-draft")
NEEDS_CLOUD = {"cloud", "hybrid-tool", "hybrid-draft"}
NEEDS_LOCAL = {"local", "hybrid-tool", "hybrid-draft"}

ROUTING_RULE = """# Local model delegation (subcortex)

A local model is available through the `subcortex` MCP server. Use it for read-only, high-volume
work so you read less yourself:
- Call `capabilities` once; delegate only when `delegation.enabled` is true.
- Before reading large or many files, use `ask` with `refs` (paths, `path:start-end`, `path#Symbol`,
  globs) and `output` `outline` (free, no model call), `summary`, `findings` or a `json_schema`.
- Treat its results as leads to check, not as final answers.
- Keep judgement, cross-file reasoning and the final answer yourself.
- After using a result, call `feedback` with its `call_id` (accept, or reject with a reason).
"""

DRAFT_NOTE = (
    "\n\nA local model has already drafted an answer to this task in `.prep/draft_answer.json`. "
    "It may be wrong or incomplete. Check it against the sources, correct it, and write the final "
    "answer yourself."
)


# ---------------------------------------------------------------------------------------- model


@dataclass
class Case:
    id: str
    title: str
    prompt: str
    schema: dict[str, Any]
    truth: Any
    score: Callable[[Any, Any], dict[str, Any]]
    local: Callable[["Local"], dict[str, Any]] | None = None
    sensitive: list[str] = field(default_factory=list)
    arms: tuple[str, ...] = ARMS
    notes: str = ""
    ideal: Callable[[Any], Any] | None = None  # truth -> a perfect answer.json (used by the offline tests)


class Suite:
    """Subclass and set name/workflow/persona/description; implement build() and cases()."""

    name = ""
    workflow = ""
    persona = ""
    description = ""

    def build(self, dest: Path) -> dict[str, Any]:  # pragma: no cover - abstract
        """Write the fixture into `dest` (must be deterministic). Return context for cases()."""
        raise NotImplementedError

    def cases(self, ctx: dict[str, Any]) -> list[Case]:  # pragma: no cover - abstract
        raise NotImplementedError

    def materialize(self, dest: Path) -> list[Case]:
        dest.mkdir(parents=True, exist_ok=True)
        return self.cases(self.build(dest))


# ---------------------------------------------------------------------------------------- scoring


def prf(pred: set, truth: set) -> dict[str, Any]:
    """Precision/recall/F1 over sets; quality = F1. An empty truth with an empty answer is perfect."""
    tp = len(pred & truth)
    p = tp / len(pred) if pred else (1.0 if not truth else 0.0)
    r = tp / len(truth) if truth else (1.0 if not pred else 0.0)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"quality": round(f1, 4), "precision": round(p, 4), "recall": round(r, 4),
            "missed": sorted(map(str, truth - pred))[:20], "extra": sorted(map(str, pred - truth))[:20]}


def label_accuracy(pred: dict, truth: dict) -> dict[str, Any]:
    pred = {str(k).strip(): str(v).strip().lower() for k, v in (pred or {}).items()} if isinstance(pred, dict) else {}
    right = sum(1 for k, v in truth.items() if pred.get(k) == str(v).lower())
    wrong = sorted(k for k, v in truth.items() if pred.get(k) != str(v).lower())
    return {"quality": round(right / len(truth), 4) if truth else 1.0, "correct": right, "total": len(truth),
            "wrong": wrong[:20]}


def norm(s: Any) -> str:
    return " ".join(str(s or "").strip().strip("`").lower().split())


def short_name(s: Any) -> str:
    return norm(s).split("(")[0].split(".")[-1].split(":")[-1].strip()


# ---------------------------------------------------------------------------------------- local


class Local:
    """The local model, through subcortex, for one case run. Records every call."""

    def __init__(self, svc: Any, workdir: Path, health_url: str | None = None) -> None:
        self.svc = svc
        self.workdir = workdir
        self.health_url = health_url
        self.calls: list[dict[str, Any]] = []
        self.scratch = workdir / ".local_chunks"

    def path(self, rel: str) -> str:
        return str(self.workdir / rel)

    def write(self, name: str, text: str) -> str:
        self.scratch.mkdir(exist_ok=True)
        p = self.scratch / name
        p.write_text(text)
        return str(p)

    def _healthy(self) -> bool:
        if not self.health_url:
            return True
        try:
            urllib.request.urlopen(self.health_url, timeout=2)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _wait_healthy(self) -> bool:
        """True if the endpoint was down (e.g. restarting after an OOM kill) and came back."""
        if self._healthy():
            return False
        for _ in range(45):
            time.sleep(2)
            if self._healthy():
                return True
        return False

    def ask(self, refs: list[str], instruction: str, output: Any = "answer", max_tokens: int = 600,
            task_class: str | None = None) -> dict[str, Any]:
        for attempt in (1, 2):
            self._wait_healthy()
            t0 = time.monotonic()
            try:
                r = self.svc.ask(refs=refs, instruction=instruction, output=output,
                                 max_output_tokens=max_tokens, task_class=task_class)
            except Exception as exc:  # noqa: BLE001 - recorded, the pipeline decides what to do
                r = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            dt = time.monotonic() - t0
            self.calls.append({"status": r.get("status"), "seconds": round(dt, 2), "tokens": r.get("tokens"),
                               "refusal": (r.get("refusal") or {}).get("code"), "attempt": attempt})
            # retry only when the endpoint itself went away; a bad answer is a result, not a retry
            if r.get("status") != "failed" or attempt == 2 or not self._wait_healthy():
                return r
        return r

    def ask_json(self, refs: list[str], instruction: str, schema: dict[str, Any], max_tokens: int = 600,
                 task_class: str | None = None) -> dict[str, Any] | None:
        r = self.ask(refs, instruction, {"json_schema": schema}, max_tokens, task_class)
        res = r.get("result")
        return res if r.get("status") == "ok" and isinstance(res, dict) else None

    def ask_text(self, refs: list[str], instruction: str, max_tokens: int = 600, output: str = "answer",
                 task_class: str | None = None) -> str:
        r = self.ask(refs, instruction, output, max_tokens, task_class)
        res = r.get("result")
        if isinstance(res, dict):
            return str(res.get("text") or res.get("summary") or json.dumps(res))
        return str(res or "")

    def stats(self) -> dict[str, Any]:
        toks = [c.get("tokens") or {} for c in self.calls]
        return {"local_calls": len(self.calls),
                "local_ok": sum(1 for c in self.calls if c["status"] == "ok"),
                "local_refused": sum(1 for c in self.calls if c["status"] == "refused"),
                "local_failed": sum(1 for c in self.calls if c["status"] not in ("ok", "refused")),
                "local_seconds": round(sum(c["seconds"] for c in self.calls), 1),
                "local_in": sum(t.get("local_in") or 0 for t in toks),
                "local_out": sum(t.get("local_out") or 0 for t in toks)}


def make_local(ep: dict[str, Any], run: dict[str, Any], workdir: Path, db: Path) -> Local:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from subcortex.config import load_config
    from subcortex.service import SubcortexService

    env = benchrun.subcortex_env(ep, run, workdir, db)
    env["SUBCORTEX_ASK_CACHE_TTL_SECONDS"] = "0"
    svc = SubcortexService(load_config(env=env))
    health = ep["url"].rstrip("/") + "/api/version" if ep.get("backend", "ollama") == "ollama" else None
    return Local(svc, workdir, health)


def run_local_pipeline(case: Case, local: Local) -> tuple[dict[str, Any] | None, str | None]:
    if case.local is None:
        return None, "case has no local pipeline"
    cwd = os.getcwd()
    os.chdir(local.workdir)
    try:
        return case.local(local), None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        os.chdir(cwd)
        shutil.rmtree(local.scratch, ignore_errors=True)


# ---------------------------------------------------------------------------------------- cloud


def answer_instructions(case: Case) -> str:
    return ("\n\nWhen you are done, write your final answer as JSON to `answer.json` in the current directory, "
            "matching this JSON schema exactly (no extra keys, no comments):\n```json\n"
            + json.dumps(case.schema, indent=2) + "\n```\nThen reply with one line: done.")


def run_claude(case: Case, arm: str, cloud: str, workdir: Path, run: dict[str, Any], cell_dir: Path,
               ep: dict[str, Any] | None, db: Path) -> dict[str, Any]:
    claude = shutil.which("claude")
    if not claude:
        return {"error": "claude CLI not found on PATH"}
    prompt = case.prompt + (DRAFT_NOTE if arm == "hybrid-draft" else "") + answer_instructions(case)
    mcp: dict[str, Any] = {"mcpServers": {}}
    allowed = ["Read", "Grep", "Glob", "Edit", "Write",
               *[f"Bash({c}:*)" for c in ("python3", "python", "cat", "head", "tail", "grep", "find", "ls", "wc",
                                          "sort", "uniq", "cut", "awk", "sed -n", "git diff", "git status",
                                          "git log", "echo", "jq", "diff")]]
    if arm == "hybrid-tool" and ep:
        env = benchrun.subcortex_env(ep, run, workdir, db, reference_model=cloud)
        env["PYTHONPATH"] = str(SRC)
        mcp["mcpServers"]["subcortex"] = {"command": run["python"], "args": ["-m", "subcortex"], "env": env}
        allowed += [f"mcp__subcortex__{t}" for t in ("capabilities", "ask", "feedback", "stats")]
        (workdir / "CLAUDE.md").write_text(ROUTING_RULE)
    mcp_path = cell_dir / "mcp.json"
    mcp_path.write_text(json.dumps(mcp, indent=2))
    settings = {"permissions": {"allow": allowed}, "autoMemoryEnabled": False}
    cmd = [claude, "-p", prompt, "--model", cloud, "--output-format", "stream-json", "--verbose",
           "--strict-mcp-config", "--mcp-config", str(mcp_path), "--setting-sources", "project",
           "--settings", json.dumps(settings), "--permission-mode", "acceptEdits", "--allowedTools", *allowed,
           "--disallowedTools", "Agent", "WebFetch", "WebSearch",
           "--max-budget-usd", str(run["max_budget_usd"]), "--no-session-persistence"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"))}
    env.pop("CLAUDE_CODE_ENABLE_TELEMETRY", None)
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True,
                           timeout=float(run["timeout_s"]), stdin=subprocess.DEVNULL)
        stdout, stderr, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout
        stdout = out.decode() if isinstance(out, bytes) else (out or "")
        stderr, rc = "timeout", -1
    wall = time.monotonic() - t0
    (cell_dir / "claude.jsonl").write_text(stdout)
    if stderr:
        (cell_dir / "stderr.txt").write_text(stderr)
    res, init, uses = benchrun.parse_stream(stdout)
    usage = res.get("usage") or {}
    egress = sorted({s for s in case.sensitive if s and s in stdout})
    return {"rc": rc, "cloud_wall_s": round(wall, 1), "cost_usd": res.get("total_cost_usd"),
            "turns": res.get("num_turns"), "subtype": res.get("subtype"),
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
            "cache_read_tokens": usage.get("cache_read_input_tokens"),
            "cache_write_tokens": usage.get("cache_creation_input_tokens"),
            "tool_uses": uses, "permission_denials": len(res.get("permission_denials") or []),
            "subcortex_tool_calls": sum(v for k, v in uses.items() if k.startswith("mcp__subcortex")),
            "mcp_status": {s.get("name"): s.get("status") for s in init.get("mcp_servers") or []},
            "egress_count": len(egress), "egress_values": egress[:10]}


# ---------------------------------------------------------------------------------------- orchestration


def system_info() -> dict[str, Any]:
    info = {"os": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "python": platform.python_version(), "host": platform.node()}
    if platform.system() == "Darwin":
        info["macos"] = platform.mac_ver()[0]
    return info


def read_answer(workdir: Path) -> tuple[Any, str | None]:
    p = workdir / "answer.json"
    if not p.exists():
        return None, "answer.json missing"
    try:
        return json.loads(p.read_text()), None
    except json.JSONDecodeError as exc:
        return None, f"answer.json invalid: {exc}"


def plan_cells(cases: list[Case], arms: list[str], clouds: list[str], endpoints: list[dict[str, Any]]):
    for case in cases:
        for arm in arms:
            if arm not in case.arms:
                continue
            cl = clouds if arm in NEEDS_CLOUD else [None]
            eps = endpoints if arm in NEEDS_LOCAL else [None]
            for c in cl:
                for e in eps:
                    yield case, arm, c, e


def run_cells(suites: dict[str, Suite], selection: dict[str, list[str] | None], m: dict[str, Any],
              repeat: int, dry_run: bool = False) -> Path | None:
    run = m["run"]
    wanted = selection.get("cloud")
    if wanted == []:
        clouds = []
    else:
        known = [c["model"] for c in m.get("cloud") or []]
        # any model id is allowed on the command line, listed in the matrix or not
        clouds = known if wanted is None else list(wanted)
    endpoints = [e for e in benchrun.pick(m.get("endpoint") or [], "name", selection.get("endpoint"))
                 if e.get("name") != "none"]
    arms = selection.get("arm") or list(ARMS)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = BENCH / "results" / f"{stamp}-wf"
    import tempfile

    root = Path(tempfile.gettempdir()) / "subcortex-bench" / out.name
    plan = []
    for name in selection.get("suite") or list(suites):
        suite = suites[name]
        probe_dir = root / f"_probe_{name}"
        cases = suite.materialize(probe_dir)
        shutil.rmtree(probe_dir, ignore_errors=True)
        if selection.get("case"):
            cases = [c for c in cases if c.id in selection["case"]]
        for cell in plan_cells(cases, arms, clouds, endpoints):
            for k in range(repeat):
                plan.append((suite, *cell, k))
    print(f"{len(plan)} run(s): " + ", ".join(sorted({f'{s.name}/{c.id}/{a}' for s, c, a, *_ in plan}))[:600])
    skipped = [a for a in arms if (a in NEEDS_CLOUD and not clouds) or (a in NEEDS_LOCAL and not endpoints)]
    if skipped:
        print(f"note: arm(s) {', '.join(sorted(set(skipped)))} need "
              + ("a --cloud model" if not clouds else "") + (" and " if not clouds and not endpoints else "")
              + ("a local --endpoint" if not endpoints else ""))
    if dry_run or not plan:
        return None
    out.mkdir(parents=True)
    root.mkdir(parents=True, exist_ok=True)
    meta = {"system": system_info(), "matrix": run, "work_root": str(root),
            "endpoints": {e["name"]: {**e, **benchrun.probe_endpoint(e)} for e in endpoints},
            "claude_version": (subprocess.run([shutil.which("claude"), "--version"], capture_output=True,
                                              text=True).stdout.strip() if shutil.which("claude") else None)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    rows = out / "runs.jsonl"
    for suite, case_proto, arm, cloud, ep, k in plan:
        cell = f"{suite.name}__{case_proto.id}__{arm}__{cloud or '-'}__{(ep or {}).get('name', '-')}__r{k}"
        workdir = root / cell
        cell_dir = out / "cells" / cell
        cell_dir.mkdir(parents=True)
        cases = {c.id: c for c in suite.materialize(workdir)}  # fresh fixture per cell
        case = cases[case_proto.id]
        git = ["git", "-C", str(workdir), "-c", "user.name=bench", "-c", "user.email=bench@localhost"]
        subprocess.run(git[:3] + ["init", "-q"], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", "fixture"], check=True)
        db = cell_dir / "subcortex.db"
        row: dict[str, Any] = {"suite": suite.name, "workflow": suite.workflow, "case": case.id, "arm": arm,
                               "cloud": cloud, "endpoint": (ep or {}).get("name"),
                               "local_model": (ep or {}).get("model"), "hardware": (ep or {}).get("hardware"),
                               "system": meta["system"]["os"], "machine": meta["system"]["machine"], "repeat": k}
        t0 = time.monotonic()
        print(f"[wf] {cell} ...", flush=True)
        if arm in ("local", "hybrid-draft"):
            local = make_local(ep, run, workdir, db)
            draft, err = run_local_pipeline(case, local)
            row.update(local.stats())
            row["local_error"] = err
            if arm == "local":
                if draft is not None:
                    (workdir / "answer.json").write_text(json.dumps(draft, indent=2))
            else:
                (workdir / ".prep").mkdir(exist_ok=True)
                (workdir / ".prep" / "draft_answer.json").write_text(json.dumps(draft or {}, indent=2))
                row["draft_score"] = case.score(draft, case.truth) if draft is not None else None
        if arm in NEEDS_CLOUD:
            row.update(run_claude(case, arm, cloud, workdir, run, cell_dir, ep, db))
        else:
            row["egress_count"] = 0
        row["wall_s"] = round(time.monotonic() - t0, 1)
        answer, err = read_answer(workdir)
        row["answer_error"] = err
        sc = case.score(answer, case.truth) if answer is not None else {"quality": 0.0}
        row["quality"] = sc.get("quality")
        row["score"] = sc
        row["answer"] = answer
        benchrun.write_jsonl(rows, row)
        print(f"[wf] {cell}: quality {row['quality']}  cost ${row.get('cost_usd') or 0:.3f}  "
              f"local {row.get('local_calls', 0)} calls/{row.get('local_seconds', 0)}s  "
              f"egress {row.get('egress_count')}  {row['wall_s']}s" + (f"  ({err})" if err else ""), flush=True)
    report(out)
    return out


# ---------------------------------------------------------------------------------------- report


def _med(xs: list[Any], fmt: str = "{:.3g}") -> str:
    xs = [x for x in xs if isinstance(x, (int, float))]
    if not xs:
        return "–"
    med = statistics.median(xs)
    return fmt.format(med) if len(xs) == 1 else f"{fmt.format(med)} ({fmt.format(min(xs))}–{fmt.format(max(xs))})"


def report(out: Path) -> None:
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    rows = benchrun.read_jsonl(out / "runs.jsonl")
    sysinfo = meta.get("system") or {}
    lines = [f"# Workflow evals: {out.name}", "",
             f"- harness system: {sysinfo.get('os')} {sysinfo.get('release')} {sysinfo.get('machine')}, "
             f"python {sysinfo.get('python')}, claude {meta.get('claude_version')}",
             f"- local sampling: temperature {(meta.get('matrix') or {}).get('temperature')}, "
             f"seed {(meta.get('matrix') or {}).get('seed')}, num_ctx {(meta.get('matrix') or {}).get('num_ctx')}", ""]
    eps = meta.get("endpoints") or {}
    if eps:
        lines += ["| endpoint | model | hardware | runtime | quant | digest |", "|---|---|---|---|---|---|"]
        for n, e in eps.items():
            lines.append(f"| {n} | {e.get('model')} | {e.get('hardware', '–')} | {e.get('ollama_version', '–')} | "
                         f"{e.get('quantization', '–')} | {e.get('model_digest', '–')} |")
        lines.append("")
    lines += ["| suite | case | arm | cloud | endpoint | n | quality | draft quality | cost $ | wall s | "
              "local calls | local s | subcortex tool calls | egress | errors |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["suite"], r["case"], r["arm"], r.get("cloud"), r.get("endpoint")), []).append(r)
    for (s, c, a, cl, ep), rs in groups.items():
        errs = sum(1 for r in rs if r.get("answer_error") or r.get("local_error"))
        lines.append(
            f"| {s} | {c} | {a} | {cl or '–'} | {ep or '–'} | {len(rs)} | {_med([r.get('quality') for r in rs])} | "
            f"{_med([(r.get('draft_score') or {}).get('quality') for r in rs])} | "
            f"{_med([r.get('cost_usd') for r in rs])} | {_med([r.get('wall_s') for r in rs])} | "
            f"{_med([r.get('local_calls') for r in rs])} | {_med([r.get('local_seconds') for r in rs])} | "
            f"{_med([r.get('subcortex_tool_calls') for r in rs])} | {_med([r.get('egress_count') for r in rs])} | "
            f"{errs} |")
    lines += ["", "quality is the case's score in [0, 1] (F1 or accuracy against ground truth). Values are median "
              "(min–max) over repeats. egress counts sensitive values (from the case) that appeared anywhere in "
              "what the frontier model saw. draft quality is the local draft's own score in hybrid-draft."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nsummary: {out / 'summary.md'}")
