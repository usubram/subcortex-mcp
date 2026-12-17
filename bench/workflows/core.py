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
import sqlite3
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

# The routing rule hybrid-tool writes to CLAUDE.md. Keep it identical to the README's.
ROUTING_RULE = """# Local model (subcortex)

A local model runs on this machine through the `subcortex` MCP server. Its work costs no cloud
tokens, does not count against your usage limits, and keeps the data on this machine.

1. Call `capabilities` before you start a task. `measured` lists the local model's scored accuracy
   per kind of work (extraction, inventory, classification, ...) on tasks with known answers.
2. If the task is a kind measured at 0.9 or higher, give it to the local model with `ask`, whatever
   the size of the input: pass the files as `refs` (paths or globs). For extraction use the output
   `{"fields": {...}}`: give each field a type, and give text that follows a label or phrase as
   `after` (e.g. `"after": "Invoice number:"`), so subcortex can check it; other text comes back
   for you to judge from its quote. Add a short `description` where the field's name differs from
   the files' wording. Split many items into batches.
3. If the task or the repository says the data is private or must not leave the machine, use `ask`
   and do not read those files yourself.
4. Fields `ask` reports as `verified` were checked against the files by subcortex: use them as they
   are. For each field under `review` (`judge` or `failed`), decide from its quote, and open a file
   only when the quote is not enough. For other outputs, spot-check at 0.95 or higher and verify
   below that. Do kinds measured below 0.7, and kinds not measured, yourself.
5. After using a result, call `feedback` with its `call_id` (accept, or reject with a reason). If
   you decide not to delegate, call `feedback` with event `skip` and the reason.
"""

# The kind of work each case measures (subcortex.calibration.KINDS), for `calibrate`.
KIND = {
    "private_data/contract-fields": "extraction",
    "private_data/pii-inventory": "extraction",
    "product/meeting-actions": "extraction",
    "explore/env-inventory": "inventory",
    "explore/dependents": "inventory",
    "docs/api-inventory": "inventory",
    "product/feedback-themes": "classification",
    "ops/ticket-routing": "classification",
    "spec_driven/change-progress": "status_tracking",
    "spec_driven/trace-matrix": "status_tracking",
    "explore/locate": "code_location",
    "ops/incident-rca": "log_triage",
    "spec_driven/spec-drift": "review_judgement",
    "docs/stale-docs": "review_judgement",
    "review/screen-all": "review_judgement",
    "review/screen-sample": "review_judgement",
}

# Sent first, with the exact flags, tools, settings and working directory of the real run, so the
# real run starts with Claude Code's prompt prefix (system prompt and tool definitions) already in
# the prompt cache. Without it, cost depends on what ran in the minutes before: a run after other
# runs reads ~11-17k prefix tokens from cache, a run after a pause writes them at the higher
# cache-write rate, which doubled one Sonnet run's cost.
WARMUP_PROMPT = ("This is a prompt-cache warm-up, not a task. Do not call any tools and do not read "
                 "anything. Reply with exactly: ok")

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


def db_local_stats(db: Path) -> dict[str, Any]:
    """Local calls as subcortex recorded them in a run's own database (what the agent delegated)."""
    if not db.exists():
        return {"local_calls": 0, "local_seconds": 0.0, "local_in": 0, "local_out": 0}
    con = sqlite3.connect(db)
    try:
        rows = con.execute("SELECT status, prompt_tokens, completion_tokens, total_latency_ms "
                           "FROM delegation_calls").fetchall()
    finally:
        con.close()
    return {"local_calls": len(rows), "local_ok": sum(1 for r in rows if r[0] == "ok"),
            "local_failed": sum(1 for r in rows if r[0] != "ok"),
            "local_seconds": round(sum(r[3] or 0 for r in rows) / 1000, 1),
            "local_in": sum(r[1] or 0 for r in rows), "local_out": sum(r[2] or 0 for r in rows)}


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


def request_stats(stdout: str) -> dict[str, Any]:
    """Model requests (unique assistant message ids) and their prompt-cache use, in order."""
    seen: dict[str, dict[str, Any]] = {}
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "assistant":
            msg = ev.get("message") or {}
            seen.setdefault(msg.get("id") or str(len(seen)), msg.get("usage") or {})
    us = list(seen.values())
    return {"n": len(us),
            "first_cache_read": us[0].get("cache_read_input_tokens", 0) if us else None,
            "first_cache_write": us[0].get("cache_creation_input_tokens", 0) if us else None,
            "cache_read_total": sum(u.get("cache_read_input_tokens", 0) for u in us),
            "cache_write_total": sum(u.get("cache_creation_input_tokens", 0) for u in us)}


def write_trace(stdout: str, path: Path, title: str = "", result_chars: int = 4000) -> None:
    """A readable per-request trace of a `claude -p` stream: what the model thought, called and got.

    One section per model request (assistant message id) with its prompt-cache use; every
    thinking and text block in full, every tool call with its full input, and every tool result
    (cut at `result_chars`, with its full length). The raw stream stays in claude.jsonl.
    """
    lines = [f"# Trace: {title}", ""]
    current, n = None, 0
    for raw in stdout.splitlines():
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            lines += ["```", raw[:500], "```"]
            continue
        t = ev.get("type")
        if t == "system" and ev.get("subtype") == "init":
            mcp = ", ".join(f"{s.get('name')}={s.get('status')}" for s in ev.get("mcp_servers") or [])
            lines += [f"- model: {ev.get('model')}", f"- cwd: {ev.get('cwd')}", f"- mcp: {mcp or 'none'}",
                      f"- tools ({len(ev.get('tools') or [])}): {', '.join(ev.get('tools') or [])}", ""]
        elif t == "assistant":
            msg = ev.get("message") or {}
            if msg.get("id") != current:
                current, n = msg.get("id"), n + 1
                u = msg.get("usage") or {}
                lines += [f"## Request {n}", f"cache read {u.get('cache_read_input_tokens', 0)}, cache write "
                          f"{u.get('cache_creation_input_tokens', 0)}, uncached input {u.get('input_tokens', 0)}", ""]
            for b in msg.get("content") or []:
                if b.get("type") == "thinking":
                    lines += ["**thinking**", "", "> " + (b.get("thinking") or "(redacted)").replace("\n", "\n> "), ""]
                elif b.get("type") == "text":
                    lines += ["**text**", "", b.get("text", ""), ""]
                elif b.get("type") == "tool_use":
                    lines += [f"**tool call** `{b.get('name')}` id `{b.get('id')}`", "", "```json",
                              json.dumps(b.get("input"), indent=2, ensure_ascii=False), "```", ""]
        elif t == "user":
            content = (ev.get("message") or {}).get("content")
            for b in content if isinstance(content, list) else []:
                if b.get("type") != "tool_result":
                    continue
                c = b.get("content")
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                err = " (error)" if b.get("is_error") else ""
                lines += [f"**tool result**{err} for `{b.get('tool_use_id')}`, {len(c)} chars", "", "```",
                          c[:result_chars] + ("\n... [cut]" if len(c) > result_chars else ""), "```", ""]
        elif t == "result":
            u = ev.get("usage") or {}
            lines += ["## Result", "", f"- subtype {ev.get('subtype')}, is_error {ev.get('is_error')}, "
                      f"turns {ev.get('num_turns')}, cost ${ev.get('total_cost_usd')}",
                      f"- usage: {json.dumps(u)}", f"- model usage: {json.dumps(ev.get('modelUsage'))}",
                      f"- permission denials: {json.dumps(ev.get('permission_denials'))}", "",
                      "```", str(ev.get("result")), "```"]
    path.write_text("\n".join(lines) + "\n")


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
        # measured accuracy the agent sees in `capabilities`; os.devnull means none
        env["SUBCORTEX_CALIBRATION_PATH"] = run.get("calibration") or os.devnull
        mcp["mcpServers"]["subcortex"] = {"command": run["python"], "args": ["-m", "subcortex"], "env": env}
        allowed += [f"mcp__subcortex__{t}" for t in ("capabilities", "ask", "feedback", "stats")]
        (workdir / "CLAUDE.md").write_text(ROUTING_RULE)
    mcp_path = cell_dir / "mcp.json"
    mcp_path.write_text(json.dumps(mcp, indent=2))
    # the warm-up's own subcortex calls (if any) go to a separate DB; the tool list is identical
    warm_mcp = json.loads(json.dumps(mcp))
    if "subcortex" in warm_mcp["mcpServers"]:
        warm_mcp["mcpServers"]["subcortex"]["env"]["SUBCORTEX_DB_PATH"] = str(cell_dir / "warmup.db")
    warm_mcp_path = cell_dir / "mcp.warmup.json"
    warm_mcp_path.write_text(json.dumps(warm_mcp, indent=2))
    settings = {"permissions": {"allow": allowed}, "autoMemoryEnabled": False}
    cmd = [claude, "-p", prompt, "--model", cloud, "--output-format", "stream-json", "--verbose",
           "--strict-mcp-config", "--mcp-config", str(mcp_path), "--setting-sources", "project",
           "--settings", json.dumps(settings), "--permission-mode", "acceptEdits", "--allowedTools", *allowed,
           "--disallowedTools", "Agent", "WebFetch", "WebSearch",
           "--max-budget-usd", str(run["max_budget_usd"]), "--no-session-persistence"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"))}
    env.pop("CLAUDE_CODE_ENABLE_TELEMETRY", None)

    def call(argv: list[str], timeout: float) -> tuple[str, str, int, float]:
        t = time.monotonic()
        try:
            p = subprocess.run(argv, cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL)
            return p.stdout, p.stderr, p.returncode, time.monotonic() - t
        except subprocess.TimeoutExpired as exc:
            o = exc.stdout
            return (o.decode() if isinstance(o, bytes) else (o or "")), "timeout", -1, time.monotonic() - t

    warm: dict[str, Any] = {"warmup": bool(run.get("warm_cache", True))}
    if warm["warmup"]:
        wcmd = list(cmd)
        wcmd[wcmd.index("-p") + 1] = WARMUP_PROMPT
        wcmd[wcmd.index("--mcp-config") + 1] = str(warm_mcp_path)
        wout, werr, _, _ = call(wcmd, 300.0)
        (cell_dir / "claude.warmup.jsonl").write_text(wout)
        wres, _, wuses = benchrun.parse_stream(wout)
        wreq = request_stats(wout)
        warm.update({"warmup_cost_usd": wres.get("total_cost_usd"), "warmup_tool_uses": wuses,
                     "warmup_cache_write_tokens": wreq["cache_write_total"],
                     "warmup_cache_read_tokens": wreq["cache_read_total"]})
        if wres.get("is_error") or not wres:
            # usage limit, outage or auth: the real run would fail the same way
            return {**warm, "cloud_error": f"warm-up: {wres.get('api_error_status') or ''} "
                                           f"{wres.get('result') or werr or 'no result event'}".strip()[:300]}

    stdout, stderr, rc, wall = call(cmd, float(run["timeout_s"]))
    (cell_dir / "claude.jsonl").write_text(stdout)
    if stderr:
        (cell_dir / "stderr.txt").write_text(stderr)
    write_trace(stdout, cell_dir / "trace.md", title=f"{case.id} / {arm} / {cloud}")
    res, init, uses = benchrun.parse_stream(stdout)
    req = request_stats(stdout)
    usage = res.get("usage") or {}
    egress = sorted({s for s in case.sensitive if s and s in stdout})
    cloud_error = None
    if res.get("is_error") or not res:
        cloud_error = (f"{res.get('api_error_status') or ''} {res.get('result') or stderr or 'no result event'}"
                       .strip()[:300])
    return {**warm, "requests": req["n"], "first_cache_read_tokens": req["first_cache_read"],
            "first_cache_write_tokens": req["first_cache_write"],
            "cache_cold": req["n"] > 0 and not req["first_cache_read"],
            "model_usage": res.get("modelUsage"), "duration_api_ms": res.get("duration_api_ms"),
            "rc": rc, "cloud_error": cloud_error, "cloud_wall_s": round(wall, 1), "cost_usd": res.get("total_cost_usd"),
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
              repeat: int, dry_run: bool = False, calibration: Path | None = None) -> Path | None:
    run = {**m["run"], "calibration": str(calibration) if calibration else ""}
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
    import secrets
    import tempfile

    # Claude Code shows the model its working directory and git state, so nothing there may name
    # the suite, case, arm or this benchmark: a cell folder called `private_data__...` told Sonnet
    # the data was private when the prompt did not. Work trees get neutral names; runs.jsonl maps
    # each cell to its work tree.
    root = Path(tempfile.gettempdir()) / f"ws-{secrets.token_hex(4)}"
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
    if calibration:
        shutil.copyfile(calibration, out / "calibration.json")  # what hybrid-tool agents were shown
        meta["calibration"] = str(calibration)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    rows = out / "runs.jsonl"
    for idx, (suite, case_proto, arm, cloud, ep, k) in enumerate(plan, 1):
        cell = f"{suite.name}__{case_proto.id}__{arm}__{cloud or '-'}__{(ep or {}).get('name', '-')}__r{k}"
        workdir = root / f"project-{idx:03d}"
        cell_dir = out / "cells" / cell
        cell_dir.mkdir(parents=True)
        cases = {c.id: c for c in suite.materialize(workdir)}  # fresh fixture per cell
        case = cases[case_proto.id]
        git = ["git", "-C", str(workdir), "-c", "user.name=dev", "-c", "user.email=dev@example.com"]
        subprocess.run(git[:3] + ["init", "-q"], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", "Initial commit"], check=True)
        db = cell_dir / "subcortex.db"
        row: dict[str, Any] = {"suite": suite.name, "workflow": suite.workflow, "case": case.id,
                               "kind": KIND.get(f"{suite.name}/{case.id}"), "arm": arm,
                               "cloud": cloud, "endpoint": (ep or {}).get("name"),
                               "local_model": (ep or {}).get("model"), "hardware": (ep or {}).get("hardware"),
                               "system": meta["system"]["os"], "machine": meta["system"]["machine"], "repeat": k,
                               "workdir": str(workdir)}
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
            if arm == "hybrid-tool":
                row.update(db_local_stats(db))  # the calls Claude made through the MCP server
        else:
            row["egress_count"] = 0
        row["wall_s"] = round(time.monotonic() - t0, 1)
        answer, err = read_answer(workdir)
        row["answer_error"] = err
        if row.get("cloud_error"):
            # the frontier model never ran (usage limit, outage, auth): not a quality result
            sc = {"quality": None}
        else:
            sc = case.score(answer, case.truth) if answer is not None else {"quality": 0.0}
        row["quality"] = sc.get("quality")
        row["score"] = sc
        row["answer"] = answer
        benchrun.write_jsonl(rows, row)
        print(f"[wf] {cell}: quality {row['quality']}  cost ${row.get('cost_usd') or 0:.3f}  "
              f"local {row.get('local_calls', 0)} calls/{row.get('local_seconds', 0)}s  "
              f"egress {row.get('egress_count')}  {row['wall_s']}s" + (f"  ({err})" if err else "")
              + ("  [CACHE COLD: first request read nothing from cache]" if row.get("cache_cold") else ""),
              flush=True)
        if row.get("cloud_error"):
            print(f"[wf] stopping: the frontier model did not run ({row['cloud_error']}). Rows so far are in {rows}; "
                  "rerun the remaining cells once it is available.", flush=True)
            break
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
        rs = [r for r in rs if not r.get("cloud_error")] or rs  # runs the frontier model never did are not scored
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


# ---------------------------------------------------------------------------------------- calibrate


def calibration_entries(result_dirs: list[Path]) -> list[dict[str, Any]]:
    """Measured accuracy per (local model, kind of work) from local-arm runs.

    Later result directories win: per model and case, only the newest run's score counts, so a
    fixed pipeline replaces its earlier scores. A case's score is the mean over its repeats.
    """
    latest: dict[tuple[str, str], tuple[str, list[float], dict[str, Any]]] = {}
    for d in sorted(result_dirs, key=lambda p: p.name):
        meta = json.loads((d / "meta.json").read_text())
        per: dict[tuple[str, str], list[float]] = {}
        info: dict[tuple[str, str], dict[str, Any]] = {}
        for line in (d / "runs.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["arm"] != "local" or r.get("quality") is None or r.get("local_error"):
                continue
            ep = (meta.get("endpoints") or {}).get(r["endpoint"]) or {}
            key = (r["local_model"], f"{r['suite']}/{r['case']}")
            per.setdefault(key, []).append(float(r["quality"]))
            info[key] = {"model_digest": ep.get("model_digest"), "hardware": ep.get("hardware"),
                         "quantization": ep.get("quantization"), "measured_at": d.name[:8]}
        for key, qs in per.items():
            latest[key] = (d.name, qs, info[key])
    groups: dict[tuple[str, str], list[tuple[str, float, dict[str, Any]]]] = {}
    for (model, case), (_, qs, inf) in latest.items():
        kind = KIND.get(case)
        if kind:
            groups.setdefault((model, kind), []).append((case, statistics.fmean(qs), inf))
    entries = []
    for (model, kind), items in sorted(groups.items()):
        scores = {c: round(q, 4) for c, q, _ in sorted(items)}
        inf = max((i for _, _, i in items), key=lambda i: i["measured_at"])
        day = inf["measured_at"]
        entries.append({"model": model, "model_digest": inf["model_digest"], "hardware": inf["hardware"],
                        "quantization": inf["quantization"], "kind": kind,
                        "quality": round(statistics.fmean(scores.values()), 4), "worst": min(scores.values()),
                        "cases": scores, "runs": sum(len(latest[(model, c)][1]) for c in scores),
                        "measured_at": f"{day[:4]}-{day[4:6]}-{day[6:8]}", "source": "bench.workflows"})
    return entries
