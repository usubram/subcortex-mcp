"""Exploration and onboarding: understanding an unfamiliar, real codebase.

Fixture: this repo's own `src/subcortex` package at a pinned commit (extracted with
`git archive`, so it never changes), about 11k lines in 40 files. Ground truth comes from the
pinned source itself: hand-checked locations, and facts computed with `ast`/regex at build time.
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import tarfile
from pathlib import Path
from typing import Any

from bench.workflows.core import REPO, Case, Local, Suite, prf, short_name

PINNED = "28067d4"  # v2 MCP surface

# question id -> (question, file, function); locations checked against the pinned commit
LOCATE = {
    "Q1": ("Which function decides whether a client session is in the randomized holdout arm?",
           "subcortex/holdout.py", "arm_for"),
    "Q2": ("Which function checks the local model's cited quotes against the lines of the files that were sent?",
           "subcortex/citations.py", "verify_findings"),
    "Q3": ("Where is an `ask` refused because the data policy is local_only and the backend is on another host? "
           "Name the function containing that check in the ask module.", "subcortex/ask.py", "run_ask"),
    "Q4": ("Which function marks an earlier delegated call as failed because the agent retried the same task "
           "on overlapping files?", "subcortex/ledger.py", "_mark_retries"),
    "Q5": ("Which method handles an MCP `tools/call` request and dispatches it to a tool?",
           "subcortex/mcp_server.py", "_handle_tool_call"),
    "Q6": ("Which function reads a model's context window (num_ctx) out of Ollama's `/api/show` Modelfile "
           "parameters?", "subcortex/backends/ollama.py", "_extract_modelfile_num_ctx"),
}


def _extract(dest: Path) -> None:
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", PINNED, "src/subcortex"],
                         capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            rel = member.name.removeprefix("src/")
            p = dest / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(tar.extractfile(member).read())


def _env_vars(config_src: str) -> set[str]:
    return set(re.findall(r'"(SUBCORTEX_[A-Z0-9_]+)"', config_src))


def _importers(root: Path, target: str) -> set[str]:
    out = set()
    for p in sorted(root.rglob("*.py")):
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            if any(m == target or m.startswith(target + ".") for m in mods):
                out.add(str(p.relative_to(root.parent)))
                break
    return out


def _files(a: Any) -> set[str]:
    out = set()
    for x in a or []:
        s = str(x).strip().strip("`").replace("\\", "/")
        s = s[s.find("subcortex/"):] if "subcortex/" in s else s
        if s:
            out.add(s)
    return out


def _score_locate(a: Any, truth: dict[str, Any]) -> dict[str, Any]:
    ans = (a or {}).get("answers") or {}
    right_fn = right_file = 0
    wrong = []
    for q, (_, file, fn) in truth.items():
        got = ans.get(q) or {}
        f_ok = str(got.get("file") or "").replace("\\", "/").endswith(file.split("/", 1)[1])
        fn_ok = short_name(got.get("function")) == fn.lower()
        right_file += f_ok
        right_fn += fn_ok and f_ok
        if not (fn_ok and f_ok):
            wrong.append(q)
    return {"quality": round(right_fn / len(truth), 4), "file_correct": right_file, "total": len(truth),
            "wrong": wrong}


def _local_index(lm: Local) -> str:
    """Deterministic map (no model): every def/class with its first docstring line, per file."""
    lines = []
    for p in sorted((lm.workdir / "subcortex").rglob("*.py")):
        tree = ast.parse(p.read_text())
        rel = str(p.relative_to(lm.workdir))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = (ast.get_docstring(node) or "").strip().splitlines()
                lines.append(f"{rel}:{node.lineno} {node.name} - {doc[0][:90] if doc else ''}")
    return "\n".join(lines)


def _local_locate(lm: Local) -> dict[str, Any]:
    index = _local_index(lm)
    chunks = [index[i:i + 24000] for i in range(0, len(index), 24000)]
    paths = [lm.write(f"index_{i}.txt", c) for i, c in enumerate(chunks)]
    answers = {}
    schema = {"type": "object", "properties": {"candidates": {"type": "array", "items": {
        "type": "object", "properties": {"file": {"type": "string"}, "function": {"type": "string"}},
        "required": ["file", "function"]}}}, "required": ["candidates"]}
    pick = {"type": "object", "properties": {"file": {"type": "string"}, "function": {"type": "string"}},
            "required": ["file", "function"]}
    for q, (question, _, _) in LOCATE.items():
        cands = []
        for p in paths:
            res = lm.ask_json([p], f"This is an index of a codebase (file:line name - docstring). Question: {question} "
                              "List up to 3 candidate functions (file and name) from this index.", schema, 250,
                              "explore_locate")
            cands += (res or {}).get("candidates") or []
        # send the candidate functions themselves (path#symbol slices), not whole files
        refs = []
        for c in cands:
            f, fn = str(c.get("file", "")).split(":")[0], str(c.get("function", "")).split(".")[-1].split("(")[0]
            ref = f"{lm.path(f)}#{fn}"
            if f and fn and (lm.workdir / f).exists() and ref not in refs:
                refs.append(ref)
        refs = refs[:4]
        if refs:
            res = lm.ask_json(refs, f"These are candidate functions. Question: {question} Answer with the file "
                              "and the function name of the one that does it.", pick, 120, "explore_locate")
            if res:
                answers[q] = res
        if q not in answers and cands:
            answers[q] = cands[0]
    return {"answers": answers}


def _local_env(lm: Local) -> dict[str, Any]:
    schema = {"type": "object", "properties": {"env_vars": {"type": "array", "items": {"type": "string"}}},
              "required": ["env_vars"]}
    res = lm.ask_json([lm.path("subcortex/config.py")],
                      "List every environment variable name this module reads (they start with SUBCORTEX_).",
                      schema, 900, "explore_extract")
    return {"env_vars": sorted({str(x).strip() for x in (res or {}).get("env_vars") or []})}


def _local_importers(lm: Local) -> dict[str, Any]:
    out = []
    schema = {"type": "object", "properties": {"imports": {"type": "boolean"}}, "required": ["imports"]}
    for p in sorted((lm.workdir / "subcortex").rglob("*.py")):
        # deterministic pre-filter: only the lines that mention imports (imports can sit inside functions)
        lines = [ln for ln in p.read_text().splitlines() if "import" in ln]
        ref = lm.write(f"imports_{str(p.relative_to(lm.workdir)).replace('/', '_')}.txt", "\n".join(lines) or "(none)")
        res = lm.ask_json([ref], "These are the import lines of one Python file. Does it import from the package `subcortex.telemetry` (any form: "
                          "`import subcortex.telemetry`, `from subcortex.telemetry import ...`, "
                          "`from subcortex.telemetry.x import ...`)? Relative imports do not count.",
                          schema, 30, "explore_imports")
        if (res or {}).get("imports") is True:
            out.append(str(p.relative_to(lm.workdir)))
    return {"files": out}


class ExploreSuite(Suite):
    name = "explore"
    workflow = "Exploration and onboarding"
    persona = "new developers, PMs, support engineers"
    description = "Find where things happen and how a real, unfamiliar codebase fits together."

    def build(self, dest: Path) -> dict[str, Any]:
        _extract(dest)
        (dest / "README.md").write_text("# subcortex (snapshot)\n\nSource of the `subcortex` package at commit "
                                        f"{PINNED}, for exploration questions.\n")
        return {"env": sorted(_env_vars((dest / "subcortex/config.py").read_text())),
                "importers": sorted(_importers(dest / "subcortex", "subcortex.telemetry"))}

    def cases(self, ctx: dict[str, Any]) -> list[Case]:
        qs = "\n".join(f"- {q}: {text}" for q, (text, _, _) in LOCATE.items())
        return [
            Case("locate", "Where does each behaviour live?",
                 "You are new to this codebase (the `subcortex` package in this directory). Answer each question "
                 "with the file path (relative to this directory, e.g. subcortex/x.py) and the function or method "
                 f"name.\n{qs}\nDo not change any files other than answer.json.",
                 {"type": "object", "properties": {"answers": {"type": "object", "additionalProperties": {
                     "type": "object", "properties": {"file": {"type": "string"}, "function": {"type": "string"}},
                     "required": ["file", "function"]}}}, "required": ["answers"], "additionalProperties": False},
                 LOCATE, _score_locate, _local_locate,
                 ideal=lambda t: {"answers": {q: {"file": f, "function": fn} for q, (_, f, fn) in t.items()}}),
            Case("env-inventory", "Which environment variables does the configuration read?",
                 "List every environment variable that subcortex/config.py reads (names start with SUBCORTEX_). "
                 "Do not change any files other than answer.json.",
                 {"type": "object", "properties": {"env_vars": {"type": "array", "items": {"type": "string"}}},
                  "required": ["env_vars"], "additionalProperties": False},
                 ctx["env"], lambda a, t: prf({str(x).strip() for x in (a or {}).get("env_vars") or []}, set(t)),
                 _local_env, ideal=lambda t: {"env_vars": list(t)}),
            Case("dependents", "Which modules depend on the telemetry package?",
                 "List every Python file in this codebase that imports from the `subcortex.telemetry` package "
                 "(absolute imports of subcortex.telemetry or its submodules; relative imports inside the package "
                 "do not count). Paths relative to this directory, e.g. subcortex/x.py. Do not change any files "
                 "other than answer.json.",
                 {"type": "object", "properties": {"files": {"type": "array", "items": {"type": "string"}}},
                  "required": ["files"], "additionalProperties": False},
                 ctx["importers"], lambda a, t: prf(_files((a or {}).get("files")), set(t)), _local_importers,
                 ideal=lambda t: {"files": list(t)}),
        ]


SUITE = ExploreSuite()
