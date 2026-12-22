# `subcortex-mcp`

A portable, zero-dependency Model Context Protocol (MCP) server that enables frontier cloud LLMs (running in **Antigravity CLI**, **Claude Code**, or any MCP client) to autonomously delegate subtasks to local LLMs while tracking honest net token/cost avoidance, context compression, latency, and delegation quality.

## Philosophy

- **Generic execution, not task-specific tools:** Exposes live local hardware, model metadata (`effective_context_length` vs. `trained_context_length`, `gpu_offload_pct`, warm/cold status), and observed performance so the cloud LLM decides *what* to delegate, *which* model to pick, and *how* to prompt it.
- **Pass-by-reference file reading with pre-flight safety:** `ask` reads `refs` (paths, `path:start-end` line ranges, `path#Symbol`, and globs) directly from disk into the local prompt under strict directory sandboxing (`SUBCORTEX_ALLOWED_DIRS`). Before calling the local model, a pre-flight token gate fails fast with per-file token & line breakdowns if `prompt_tokens + max_tokens` exceeds `90%` of `effective_context_length`. The gate counts conservatively (3 bytes per token plus 15%, since code tokenizes densely), and the window it budgets against is sent to Ollama as `options.num_ctx` on every request, so an accepted prompt is never silently front-truncated.
- **Honest net ROI & bloat protection:** Enforces a server-side default `max_tokens` ceiling (`1024`, capped at `4096`), subtracts cloud input re-ingestion cost of returned tool outputs from avoided cloud spend, and flags verbose inspection responses (`bytes_returned > bytes_read_locally`) as `context_bloat` and slow calls (`>180s`) as `cache_ttl_risk`.
- **Portable everywhere:** Pure Python 3.11+ standard library (zero external runtime dependencies). Runs over `stdio` on an isolated laptop or Streamable HTTP (`--transport http`) on a remote GPU server.

## MCP Tools & Resources

### Tools

v2 exposes five tools (`capabilities`, `ask`, `edit`, `feedback`, `stats`), replacing v0.1's four
tools (`get_local_capabilities`, `run_local_llm`, `record_delegation_skip`, `get_local_llm_stats`).
`ask`, `edit`, and `feedback` are marked `anthropic/alwaysLoad`, so clients load them upfront
instead of deferring them. The local model's measured accuracy is in the server instructions, so
agents need not call `capabilities` before delegating.

1. **`capabilities`** — A compact (~800 bytes) envelope for deciding whether to delegate: host tier
   and `data_policy`, holdout arm, backend (`loopback` or `lan`) and models with their real
   context windows, input/output limits, slicer languages, `verify_profiles`, and per task class
   `n`, `success_lb95`, `break_even` (the success rate at which delegating pays for itself),
   `eligible`, `est_blocked_s` and `est_inline_s`.
2. **`ask`** — Read-only query by the local model over files read from disk.
   `refs`: `path`, `path:start-end`, `path#Symbol` (a class, function or method, found by the
   slicer) or a glob. `instruction` (≤ 1,000 characters). `output`:
   - `"answer"` (default), `"summary"` (concise bullets, auto-chunked when multi-file input exceeds
     `num_ctx`), `"findings"` (quote-checked citations), `"outline"` (deterministic tree-sitter/AST
     symbols and line ranges, no model call), or `{"json_schema": {...}}`
   - Checked extraction: `{"fields": {...}, "per": "file"|"item"}`
   - Checked classification: `{"classify": {"items": file, "labels": file | {label: def} | [label]}}`
   - Checked auditing (evidence-first + skeptical second reading):
     `{"audit": {"rules": file | {id: def} | [id]}}`, `{"audit": {"claims_from": doc_file}}`, or
     `{"audit": {"each_file": "<invariant to check per file>"}}`
   - Checked codebase location (AST symbol index + lexical ranking + verbatim quote check):
     `"locate"` or `{"locate": {"questions": {id: q} | [q]}}`
   - Also `max_output_tokens`, `task_class`, `model`, and `write_to` / `write_key` / `write_shape`
     (writes checked results into the task's answer file and returns only a receipt).
   Returns `{call_id, status: ok|refused|failed, result, grounding?, checks?, tokens, model, latency_s}`.
   Refusals are immediate and typed (`ctx_exceeded` with the size needed, `policy`, `holdout`),
   never a silent truncation. `call_id` hashes the arguments and every file's content: an
   identical repeat within `ask_cache_ttl_seconds` returns the stored result without a model call.
3. **`edit`** — Verified local code editing and cross-cutting refactoring.
   The cloud model specifies the change (`instruction` ≤ 2,000 chars), target `refs` (paths or
   globs), optional read-only `context_refs` (never modified), optional `per_file` (`true` to edit
   each file individually before running `verify` once; auto-enabled when editing >3 files),
   `verify` (a shell command like `"python3 -m unittest discover -s tests"` or `"syntax"`), and
   `max_retries` (0–3). The local model reads `refs` from disk, applies minimal exact
   search/replace hunks, checks Python/JSON syntax, runs `verify`, auto-repairs locally on failure,
   and returns a compact diff + verification receipt — or atomically rolls back every file on failure.
4. **`feedback`** — `accept` (`used_as_is`, `used_with_edits`), `reject` or `escalate`
   (`bad_citation`, `wrong_change`, `incomplete`, `verify_gap`, `too_slow`) results by `call_ids`,
   or `skip` a task deliberately kept in the cloud (`no_verify_profile`, `ctx_exceeded`,
   `latency_budget`, `ineligible_class`, `small_edit`, `needs_cross_file_reasoning`,
   `already_in_context`, `policy`). Rejections zero the call's success in the ledger; accepts count
   toward strict success.
5. **`stats`** — The outcome ledger for `window` (`session`, `1h`, `24h`, `7d`, `30d`, `all`),
   grouped `by` task class, model, session or day, against `baseline` B1 (frontier inline), B2
   (small cloud worker) or both; plus the holdout comparison when client telemetry is ingested.

### Resources
Not advertised: a client that sees resources adds resource tools to every prompt, and `stats`
serves the same data. `resources/read` still answers `subcortex://capabilities` and
`subcortex://stats/{session,daily,weekly}` for clients that ask.

## Installation

### Install directly from GitHub
```bash
pip install git+https://github.com/usubram/subcortex-mcp.git
```

### Zero-friction via `uvx`
```bash
uvx --from git+https://github.com/usubram/subcortex-mcp.git subcortex-mcp --version
```

### Editable install from source
```bash
git clone https://github.com/usubram/subcortex-mcp.git
cd subcortex-mcp
pip install -e .
```

## Client Configurations

### Antigravity CLI (`~/.gemini/config/mcp_config.json`)
```json
{
  "mcpServers": {
    "subcortex": {
      "command": "subcortex",
      "args": [],
      "env": {
        "SUBCORTEX_BACKEND_URL": "http://localhost:11434",
        "SUBCORTEX_BACKEND_TYPE": "ollama",
        "SUBCORTEX_DEFAULT_MODEL": "qwen3.5:9b",
        "SUBCORTEX_REFERENCE_MODEL": "claude-sonnet-4-6",
        "SUBCORTEX_KEEP_ALIVE": "30m",
        "SUBCORTEX_TIMEOUT_SECONDS": "240",
        "SUBCORTEX_DEFAULT_MAX_TOKENS": "1536",
        "SUBCORTEX_MAX_OUTPUT_TOKENS": "4096",
        "SUBCORTEX_DEFAULT_NUM_CTX": "16384",
        "SUBCORTEX_MAX_GLOB_FILES": "250"
      },
      "timeoutSeconds": 300
    }
  }
}
```

### Claude Code

Register the server for all projects, with the context window sent to Ollama on every request:

```bash
claude mcp add --scope user subcortex \
  -e SUBCORTEX_BACKEND_URL=http://localhost:11434 -e SUBCORTEX_BACKEND_TYPE=ollama \
  -e SUBCORTEX_DEFAULT_MODEL=qwen3.5:9b -e SUBCORTEX_REFERENCE_MODEL=claude-opus-5-5 \
  -e SUBCORTEX_DEFAULT_NUM_CTX=16384 -e SUBCORTEX_DEFAULT_MAX_TOKENS=1536 \
  -e SUBCORTEX_MAX_GLOB_FILES=250 -e SUBCORTEX_KEEP_ALIVE=30m \
  -- subcortex
```

Set `SUBCORTEX_REFERENCE_MODEL` to the model your sessions run, since it is the ledger's B1
baseline. For 48+ GB unified-memory Macs (Apple M4/M5), `gemma4:26b-a4b-it-qat` (15.6 GB MoE,
4B active) or `qwen3:30b-a3b-instruct-2507-q4_K_M` (18.6 GB MoE, 3B active) with
`SUBCORTEX_DEFAULT_NUM_CTX=32768` provide strong accuracy and high throughput. Then, in `~/.claude/settings.json`:

- allow the tools so they run without a prompt each time:
  `"permissions": {"allow": ["mcp__subcortex__capabilities", "mcp__subcortex__ask", "mcp__subcortex__edit", "mcp__subcortex__feedback", "mcp__subcortex__stats"]}`
- add the session hooks (`subcortex hook config` prints them) so calls link to Claude Code sessions
- add the OpenTelemetry `env` block (`subcortex otel config`) and run `subcortex otel serve`, so
  the ledger uses measured spend and timing

The server's MCP instructions and the upfront-loaded `capabilities` and `ask` tools are not
enough on their own to get Claude Code to delegate. In the benchmark (`bench/`), Opus, Sonnet and
Haiku 5.5 sessions with subcortex connected made no subcortex calls and never mentioned it, on a
400-line task and on a 5.5k-line one. Add a routing rule (next section) to `CLAUDE.md` if you want
delegation to happen. Whether that rule makes delegation pay off has not been measured yet.

### Recommended Agent Routing Rule (`CLAUDE.md`, `~/.gemini/config/GEMINI.md` or `AGENTS.md`)
Connecting the MCP server makes the tools available, but cloud models stay in their own read/edit
loop unless told when to delegate (see the Claude Code note above). This rule tells them when, from
the local model's measured accuracy rather than from input size:

```markdown
## Local model (subcortex)

A local model runs on this machine through the `subcortex` MCP server: its work costs no cloud
tokens and keeps bulk file contents out of cloud context.

1. **Read/audit/explore locally (`ask`)**: For tasks measured at 0.9 or higher, sensitive local
   data, **multi-file audits** (`output: {"audit": {"each_file": "<check>"}}`), or **codebase
   exploration across many files** (`output: "locate"` or `{"locate": {"questions": ...}}`), call
   `ask` directly without reading the files yourself.
   - Avoid local `summary` over a small repo you are about to edit directly on cloud (that
     double-pays via native-read displacement); use `outline` (0s) or `locate` to narrow down instead.
2. **Verified local editing & refactoring (`edit`)**: For cross-cutting mechanical refactors across
   **4+ files**, or applying concrete fixes returned by `audit`, call `edit` (`refs`, `instruction`,
   optional read-only `context_refs`, `per_file: true`, `verify`) without reading the target files
   yourself. Only open a file yourself if `edit` or `verify` fails.
3. **Stop on verified receipts**: When `ask(..., write_to=...)` returns a complete `verdict`, or
   `edit(..., verify=...)` passes, do not re-read the written files.
4. **Keep on cloud**: Small targeted edits (1–3 files), open-ended architecture/design, and
   ambiguous cross-file reasoning.
5. **Skip telemetry**: When a task reads files and you do it yourself instead of with `ask`/`edit`,
   call `feedback` once with `event: "skip"` and the reason code.
```

Put it in `~/.claude/CLAUDE.md` (every project) or a project's `CLAUDE.md`, and for Antigravity in
`~/.gemini/config/GEMINI.md`. Rule 4 makes declined delegation visible in telemetry: without it, a
session that never considers subcortex leaves no subcortex record at all.

The rule says only when to delegate; how to call `ask` is in subcortex's server instructions, so
it is not paid for twice in every request. It leans on the local model's measured accuracy per
kind of work, which subcortex puts in its server instructions (and in `capabilities.measured`).
Without it, an agent has no evidence that the local model is any good and does the work itself;
in the workflow evals, Sonnet followed none of an earlier, size-based version of this rule (it
ignored even "call `capabilities`") and Haiku declined because the inputs were "small".

### Measured accuracy (`calibration.json`)
`capabilities` shows two kinds of evidence:

- `measured`: per kind of work (`extraction`, `inventory`, `classification`, `status_tracking`,
  `code_location`, `log_triage`, `review_judgement`), the recommended model's mean and worst score
  on tasks with known answers. It comes from `$XDG_DATA_HOME/subcortex/calibration.json`
  (`SUBCORTEX_CALIBRATION_PATH`) and is shown only for the model, and build, that was measured.
- `envelope`: per task class, this machine's own delegation success from `feedback`, against the
  success rate delegation needs to break even. Empty until the agent has delegated.

`evidence` says in words what is available, including "none yet". Write the calibration file
from the workflow evals' `local` arm (free; nothing leaves the machine):

```bash
python3 -m bench.workflows run --arm local --endpoint local-5060
python3 -m bench.workflows calibrate bench/results/*-wf      # newest run per case wins
```

Measured on `qwen3.5:9b` (RTX 5060 Laptop 8 GB, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) with checked `audit` and `locate` modes:

| kind | quality | notes |
|---|---|---|
| extraction | 1.00 | contract fields, PII inventory, meeting action items |
| inventory | 1.00 | API inventory, telemetry importers, env vars |
| log_triage | 1.00 | incident root cause across 4 services |
| review_judgement | 1.00 | PR screening, spec drift, stale docs (`audit` mode) |
| classification | 0.92 | feedback themes, ticket routing |
| code_location | 0.83 | `locate` mode on an 11k-line codebase (6/6 files, 5/6 exact functions) |
| status_tracking | 0.73 | change progress, requirement traceability |

End-to-end interactive coding benchmarks with Gemini Neon (`gemini-4-neon-medium` via `agy -p`), comparing cloud-only (`cloud-tuned`) against hybrid (`subcortex` backed by `gemma4:26b-a4b-it-qat`, 15.6 GB MoE / 4B active — fits an Apple M4/M5 48 GB+ Mac with ~30 GB free):

| workflow | pass / quality | wall time (cloud → hybrid) | cloud cost (Gemini Pro / Sonnet) |
|---|---|---|---|
| **Multi-file bug hunt & fix** (`promotions`, 60 modules, 6 hidden bugs) | **6/6 → 6/6** (0 reg) | **305.6s → 158.0s** (1.93× faster) | **$0.460 → $0.151 (-67%)** / **$0.737 → $0.258 (-65%)** |
| **Cross-cutting 20-file refactor** (`edit(per_file=True, verify=...)`) | **20/20 → 20/20** | 78.7s → 101.7s | **$0.197 → $0.090 (-55%)** / **$0.332 → $0.170 (-49%)** |
| **Codebase exploration** (`explore/locate`, 11k lines, 6 questions) | **6/6 → 6/6** (1.00) | **59.2s → 34.1s** (1.74× faster) | **$0.143 → $0.042 (-71%)** / **$0.233 → $0.080 (-66%)** |

### Remote GPU Server (Streamable HTTP + Prometheus `/metrics`)
Start the server on your GPU host:
```bash
SUBCORTEX_BACKEND_URL=http://localhost:8000/v1 \
SUBCORTEX_BACKEND_TYPE=openai \
SUBCORTEX_ALLOWED_DIRS=/srv/repos \
subcortex --transport http --host 0.0.0.0 --port 8765
```
Endpoints exposed:
- `POST /mcp` (and `DELETE /mcp`) — MCP Streamable HTTP endpoint
- `GET /dashboard` — Interactive zero-dependency analytics, ledger & outcomes web UI
- `GET /api/analytics`, `/api/ledger`, `/api/outcomes`, `/api/calls`, `/api/calls/<id>`, `/api/export.csv`, `/api/export.json` — Read-only telemetry & ledger APIs
- `GET /metrics` — Prometheus exposition format (`subcortex_*` counters & gauges)
- `GET /health` — Health check JSON

## Analytics & ROI Dashboard

Launch the built-in, zero-dependency local web UI at any time to inspect ROI, ledger accounting, holdout outcomes, and live delegation activity:

```bash
# Start standalone analytics dashboard on http://127.0.0.1:8766
subcortex dashboard --open

# Or choose a custom host/port
subcortex dashboard --host 127.0.0.1 --port 9000
```

Organized into four focused views sharing a unified time-window and filter bar:
- **Overview**: Executive ROI Verdict banner (Net Positive / Time Drag / Net Negative), 4-card KPI strip (`Ledger B1 N`, `Fully Loaded N + Θ`, `Verified Success + LB95`, `Context Offload & Speed`), chronological Savings/Calls/Tokens/Latency trend chart, MCP tool & skip mix (`ask`, `edit`, `feedback`), and Task-Class ROI table joining B1 `N`, `N+Θ`, and B2 `N₂`.
- **Outcome Ledger**: Side-by-side B1 (frontier inline) vs. B2 (cheap worker) accounting waterfalls (`G − O = N`, `+ Θ = N_total`), interactive `By Task Class | By Model | By Session | By Day` P&L breakdown, and measurement provenance chips (`measured`, `estimated`, `assumed`, `unverified`, `unset`).
- **Holdout & Outcomes**: Randomized treatment vs. holdout A/B status banner (Welch 95% CI & sample-size readiness), `Commits` vs. `Commits + PRs` toggle, per-arm `CPSO`/`FCPSO` table, and clickable client session outcomes.
- **Activity & Diagnostics**: Model performance comparison, UTC activity heatmap, rework/errors/MCP/skips diagnostics, searchable Invocation Log with slide-over detail drawer, Skipped Delegations, Live Hardware & Models, and CSV/JSON export (including `ledger` and `outcomes`).

## Outcome Ledger (Phase 0)

`subcortex ledger` scores every delegation the way the v2 proposal defines it: a failed call can
only cost money, context bloat nets negative by construction, and engineer wait time is a
separate term priced beside tokens.

| Term | Meaning | Source |
| --- | --- | --- |
| S | Cloud tokens spent writing the call's arguments | Exact argument bytes at the MCP boundary ÷ `cloud_bytes_per_token` |
| L | Cloud tokens spent reading the result | Exact result bytes at the MCP boundary |
| R | Source tokens the cloud did not have to read | Per-file bytes, minus files the cloud also `Read` itself in the same client session |
| W_blk | Seconds the session was blocked | Accept → return at the MCP boundary |
| W_cf | Seconds the inline alternative would have taken | Measured session turn time when client OpenTelemetry is ingested, else `assumed_cloud_turn_seconds + A / assumed_cloud_output_tps` |
| s | Success | 0 on error, degenerate output, a superseding retry, or escalation (`0ms` preflight `context_overflow` refusals are tracked separately under `coverage.preflight_refusals`) |

`N = s·G − O` against B1 (the reference model inline) and B2 (`baseline_worker_model`), and
`Θ = c_eng·(s·W_cf − W_blk)` at h = 1. Every term carries a provenance label (`measured`,
`estimated`, `legacy`, `assumed`, `allocated`, `unset`, `unverified`), and the report lists how
many calls hold each label.

```bash
subcortex ledger                       # all calls, totals vs B1 and B2
subcortex ledger --window 7d --by task_class
subcortex ledger --window session --calls   # latest client session, every call's terms
subcortex ledger --json
```

### Linking calls to Claude Code sessions (hooks)

A stdio MCP server is not told which Claude Code session it serves, so without help its rows
cannot be joined to the client's own telemetry, and `/clear` or `/resume` change the session
under it. Two Claude Code hooks fix that:

- **SessionStart** → `subcortex hook session-start` records the `session_id` under the Claude Code
  process id. The server finds that process among its ancestors and uses the newest id on
  every call. `source: "compact"` events are counted as compactions.
- **PostToolUse** on `Read` → `subcortex hook post-tool-use` records files the agent read itself,
  so a delegation is not credited for source the cloud read anyway.

Print the settings fragment and merge it into `~/.claude/settings.json` (or a project's
`.claude/settings.json`):

```bash
subcortex hook config
```

Both handlers print nothing (SessionStart output would be added to the agent's context) and
always exit 0. If you set `SUBCORTEX_DB_PATH` only in the MCP server's `env`, run
`subcortex hook config` with the same variable set so the hooks write to the same database.

### Code slicer: outlines and whole-function slices

subcortex parses source files deterministically (no model call) to give two things:

- **`ask` with `output: "outline"`**: each file's classes, functions, methods and types with
  their line ranges, without calling a model, so the client can pick tight slices. `path#Symbol`
  refs use the same outline to read exactly one definition.
- **Slice snapping**: a `path:start-end` ref that cuts through a function or method is widened to
  the whole definition (capped at 400 lines), so the local model never sees half a function. Each
  widened slice is named in `warnings`.

Python works out of the box through the stdlib `ast` module. For JavaScript, TypeScript/TSX, Go,
Rust, Java, C, C++ and Bash, and for Python files with syntax errors, install the optional
tree-sitter extra:

```bash
pip install 'subcortex-mcp[slicer]'
```

`capabilities` lists the languages tree-sitter handles (`slicer.tree_sitter`).
Outlines are cached by content hash, so nothing can go stale.

### Citation-checked findings

`ask` with `output: "findings"` makes the local model return findings shaped as
`{file, line_start, line_end, quote, claim, confidence}` (enforced with a JSON Schema), and checks
every one against the exact text subcortex sent: the file must be one of the files in the
prompt, the lines must be inside what was sent, and the quote (whitespace normalised, copied
line-number prefixes ignored) must appear within the cited lines.

Only verified findings are returned in `result`. The `grounding` block counts the rest
(`cited`, `verified`, `dropped`, `dropped_by_reason`, and up to ten `dropped_detail` entries), each
with a reason: `quote_not_found` (the text is not in what was sent), `wrong_lines` (the text
exists, but elsewhere; `found_at` gives its real lines), `lines_not_sent`, `unknown_file`,
`bad_line_range`, `quote_too_short`. When fewer than 80% of a call's findings verify, or the output
is not findings JSON, the call is degenerate: the ledger gives it no success credit. An empty
`{"findings": []}` is a valid answer.

### Claude Code telemetry (measured spend, timing and outcomes)

Claude Code exports per-request cost, tokens and timing, plus commits and pull requests, over
OpenTelemetry. `subcortex otel serve` receives it (OTLP `http/json`, loopback only) into the same
database, so the ledger uses **measured** cloud turn time instead of `assumed_cloud_turn_seconds`,
and `subcortex outcomes` can report real cost per outcome.

```bash
subcortex otel serve          # run once per machine, e.g. as a user service
subcortex otel config         # the `env` block to merge into ~/.claude/settings.json
subcortex otel status         # what has been received
```

Only the fields the ledger needs are stored: per-request cost, tokens, duration and time to first
token; prompt ids and timestamps; API error status codes; compactions; tool timing and MCP
server/tool names; and the commit, pull request and active-time counters. Prompt text,
responses, tool parameters and commands are dropped on arrival.

### Session outcomes and the holdout

`subcortex outcomes` reports, per Claude Code session and per arm:

- **CPSO** = measured cloud spend ÷ outcomes (commits by default; `--outcome commits_and_prs`)
- **FCPSO** = (cloud spend + local cost + engineer cost × agent-busy seconds) ÷ outcomes, at h = 1 and h = 0
- busy seconds per outcome, compactions and rate-limit (429) errors per session

Set `holdout_rate` (e.g. `0.15`) to hold out that share of sessions with delegation off. The arm
is a hash of the client session id, so it is stable and needs no storage. In a holdout session,
`capabilities` reports `delegation.enabled: false` and `ask` returns `status: "refused"` with
code `holdout` before reading any file (`output: "outline"` stays available: it is not delegation). The report compares arms on geometric-mean
FCPSO with a 95% interval, and gives the observed log-cost spread and the sessions per arm it
implies for detecting a 20% change.

## Fleet telemetry

For organizations rolling subcortex out to many developers: each machine writes sanitized,
versioned event files (local model calls and their checks, feedback, skips, sessions and holdout
arm, and Claude Code's own cost and timing) for device management to collect. Nothing private
leaves the machine: no prompts, instructions, output, file contents, paths, notes or host names,
and every identifier is an HMAC pseudonym under the org's salt. An org turns it on, with no
opt-out, in a managed file (`/etc/subcortex/managed.toml`, `/Library/Application
Support/subcortex/managed.toml` or `%ProgramData%\subcortex\managed.toml`):

```toml
[telemetry_export]
enabled = true
dir = "/var/lib/subcortex/export"
salt = "<org secret>"
org = "acme"
team = "payments"
```

```
subcortex telemetry status | show | watch | export --now          # on a developer machine
subcortex telemetry merge /collected --out fleet.db --csv csv/    # centrally
subcortex telemetry report fleet.db --by team|model|week|developer
```

See [docs/TELEMETRY.md](docs/TELEMETRY.md) for collection, the data dictionary and how to
measure benefit with the holdout.

## CLI Usage

```bash
# Run MCP server over stdio (default; stdout is strictly JSON-RPC)
subcortex

# Run MCP server over Streamable HTTP (also serves /dashboard and /metrics)
subcortex --transport http --host 0.0.0.0 --port 8765

# Launch the interactive analytics & ROI web dashboard
subcortex dashboard --open

# Inspect live local hardware, models, effective context, GPU offload %, and tok/s
subcortex capabilities

# View delegation ROI, context offload, bloat, skips & performance telemetry
subcortex stats --period daily
subcortex stats --period weekly --task-tag log_triage
subcortex stats --period all --json

# Print effective resolved configuration (secrets redacted)
subcortex config
```

## Configuration

Configuration is loaded in order of precedence:
1. `SUBCORTEX_*` environment variables (highest priority)
2. XDG config file `~/.config/subcortex/config.toml` (override with `SUBCORTEX_CONFIG_PATH`; see [`config.example.toml`](config.example.toml))
3. Built-in defaults

Telemetry SQLite database is stored at `~/.local/share/subcortex/telemetry.db` (respecting `XDG_DATA_HOME`, overridable via `SUBCORTEX_DB_PATH` or `SUBCORTEX_DATA_DIR`).

| Environment Variable | Default | Description |
|---|---|---|
| `SUBCORTEX_BACKEND_URL` | `http://localhost:11434` | Local or remote inference server URL |
| `SUBCORTEX_BACKEND_TYPE` | `auto` | `auto`, `ollama`, or `openai` (vLLM, llama.cpp, MLX, LM Studio) |
| `SUBCORTEX_API_KEY` | `""` | Optional Bearer token for OpenAI-compatible endpoints |
| `SUBCORTEX_DEFAULT_MODEL` | `""` | Default model when omitted (otherwise picks best warm model) |
| `SUBCORTEX_TIMEOUT_SECONDS` | `120` | Inference HTTP timeout |
| `SUBCORTEX_KEEP_ALIVE` | `""` | Optional Ollama `keep_alive` duration (e.g. `15m`) |
| `SUBCORTEX_DEFAULT_NUM_CTX` | *(unset)* | Context window sent to Ollama as `options.num_ctx` on every request and budgeted against by the pre-flight gate (capped at the model's trained length). Unset: the loaded model's live window, else the Modelfile, else Ollama's VRAM-tier default, else 4096. Changing it reloads the model once. |
| `SUBCORTEX_DEFAULT_MAX_TOKENS` | `1024` | Server-side default `max_tokens` when caller omits it |
| `SUBCORTEX_MAX_OUTPUT_TOKENS` | `4096` | Hard upper cap on `max_tokens` per local call |
| `SUBCORTEX_ALLOWED_DIRS` | current working dir | Path-separated (`:` or `,`) allowlist for `ask` refs |
| `SUBCORTEX_MAX_FILE_BYTES` | `524288` | Max bytes read per file (512 KiB) |
| `SUBCORTEX_MAX_TOTAL_BYTES` | `2097152` | Max combined bytes read per call (2 MiB) |
| `SUBCORTEX_MAX_GLOB_FILES` | `250` | Max files expanded by glob patterns in a single call |
| `SUBCORTEX_CONTEXT_UTILIZATION_LIMIT` | `0.90` | Pre-flight context budget fraction before failing fast with `context_overflow` |
| `SUBCORTEX_DB_PATH` | `~/.local/share/subcortex/telemetry.db` | SQLite telemetry database path |
| `SUBCORTEX_REFERENCE_MODEL` | `claude-sonnet-4-6` | Cloud reference model for avoided-cost ROI calculation |
| `SUBCORTEX_PRICE_INPUT_PER_1M` | *(table)* | Override input USD per 1M tokens |
| `SUBCORTEX_PRICE_OUTPUT_PER_1M` | *(table)* | Override output USD per 1M tokens |
| `SUBCORTEX_REWORK_WINDOW_SECONDS` | `300` | Lookback window for line-range-aware rework heuristics |
| `SUBCORTEX_CACHE_TTL_RISK_SECONDS` | `180` | Latency threshold (seconds) above which calls flag `cache_ttl_risk`; reported as `ttl_budget_s` |
| `SUBCORTEX_TEMPERATURE` | runtime default | Sampling temperature for every local call; `0` with a seed makes output reproducible on one machine |
| `SUBCORTEX_SEED` | unset | Sampling seed sent to the backend (Ollama `options.seed`, OpenAI-compatible `seed`) |
| `SUBCORTEX_DATA_POLICY` | `local_only` | `local_only`: `ask` refuses (`policy`) unless the inference backend is on this host. `lan_ok`: a LAN backend is allowed |
| `SUBCORTEX_ASK_CACHE_TTL_SECONDS` | `3600` | Identical `ask` calls (same arguments and file contents) within this window return the stored result; `0` disables |
| `SUBCORTEX_TRANSPORT` | `stdio` | `stdio` or `http` |
| `SUBCORTEX_HOST` / `SUBCORTEX_PORT` | `127.0.0.1` / `8765` | Bind host & port for HTTP transport |
| `SUBCORTEX_METRICS_ENABLED` | `true` | Enable `/metrics` Prometheus endpoint |
| `SUBCORTEX_METRICS_PORT` | `0` | Optional standalone `/metrics` port in `stdio` mode |

## Development & Testing

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Workflow evals

`bench/workflows/` holds one test suite per way teams use AI agents and LLMs. Each case is a
real task with mechanically computed ground truth, and runs under four arms, so you can see
where a local model helps and where it does not:

| arm | what runs | needs |
|---|---|---|
| `local` | the local model does the whole task through subcortex; nothing leaves the machine | `--endpoint` |
| `cloud` | the frontier model alone (`claude -p`, no subcortex) | `--cloud` |
| `hybrid-tool` | the frontier model with subcortex as an MCP server and a routing rule in `CLAUDE.md` | both |
| `hybrid-draft` | the local model drafts the answer; the frontier model verifies and finalizes it | both |

| suite | workflow | cases |
|---|---|---|
| `spec_driven` | spec-driven development (OpenSpec layout) | spec drift, traceability matrix, change progress |
| `explore` | exploration and onboarding (this repo's own source at a pinned commit) | locate behaviour, env inventory, dependents |
| `product` | product and requirements work | feedback themes (120 items), meeting action items |
| `review` | review and governance | screen 14 or 4 pull requests against a checklist |
| `docs` | docs and knowledge | stale documentation, public API inventory |
| `ops` | operations and support | incident root cause across 4 services' logs, ticket routing |
| `private_data` | data that must not leave the building | contract fields, personal-data inventory; counts what leaks to the cloud |

Every arm writes the same `answer.json`, scored in [0, 1] against the ground truth. Each run also
records cloud cost, tokens and turns, local calls and seconds, wall time, sensitive values that
reached the frontier model, and the system (OS, machine) and local endpoint (hardware, runtime,
quantization, model digest). It runs on Linux and macOS; endpoints in `bench/matrix.toml` can
point at this machine, another machine on the LAN, or a Mac.

```bash
python3 -m bench.workflows list
python3 -m bench.workflows run --suite review --case screen-sample --arm local --endpoint local-5060
python3 -m bench.workflows run --suite ops --arm cloud --arm hybrid-draft --cloud claude-haiku-5-5 --endpoint mac
python3 -m bench.workflows run --arm local --dry-run        # print the plan only
python3 -m bench.workflows report bench/results/<run>
```

`hybrid-tool` agents see the measured accuracy in `calibration.json` (`--calibration PATH`,
default the data-dir file if present; `--no-calibration` for none); a copy is kept with the results.

`tests/test_workflow_suites.py` checks every suite offline: fixtures build identically twice, each
case scores its ideal answer 1.0 and an empty one lower, and every local pipeline runs end to end.

## Benchmark

`bench/` runs the same prompt against the same code with different cloud models and different
local endpoints (this GPU, a LAN machine, a Mac), and reports what each combination cost and
whether it worked. See `bench/matrix.example.toml`. Two scenarios ship with it: `promotions` (60
generated rule modules, 5.5k lines, 6 planted bugs scored by hidden tests — where checked
`audit.each_file` + local `edit` achieves 6/6 fixes at ~65% lower cloud cost and ~1.9× faster wall
time on M4/M5-class MoE models) and `orders` (~400 lines, a small-repo control where staying on
cloud is expected to win). Agent work trees are created outside the repo, under the system temp directory.

```bash
cp bench/matrix.example.toml bench/matrix.toml   # edit endpoints
python3 bench/run.py local    # fixed ask probes per endpoint: latency, grounding, reproducibility
python3 bench/run.py e2e      # claude -p per cloud model x endpoint, plus a no-subcortex control
```

