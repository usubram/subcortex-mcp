# `subcortex-mcp`

A portable, zero-dependency Model Context Protocol (MCP) server that enables frontier cloud LLMs (running in **Antigravity CLI**, **Claude Code**, or any MCP client) to autonomously delegate subtasks to local LLMs while tracking honest net token/cost avoidance, context compression, latency, and delegation quality.

## Philosophy

- **Generic execution, not task-specific tools:** Exposes live local hardware, model metadata (`effective_context_length` vs. `trained_context_length`, `gpu_offload_pct`, warm/cold status), and observed performance so the cloud LLM decides *what* to delegate, *which* model to pick, and *how* to prompt it.
- **Pass-by-reference file reading with pre-flight safety:** `ask` reads `refs` (paths, `path:start-end` line ranges, `path#Symbol`, and globs) directly from disk into the local prompt under strict directory sandboxing (`SUBCORTEX_ALLOWED_DIRS`). Before calling the local model, a pre-flight token gate fails fast with per-file token & line breakdowns if `prompt_tokens + max_tokens` exceeds `90%` of `effective_context_length`. The gate counts conservatively (3 bytes per token plus 15%, since code tokenizes densely), and the window it budgets against is sent to Ollama as `options.num_ctx` on every request, so an accepted prompt is never silently front-truncated.
- **Honest net ROI & bloat protection:** Enforces a server-side default `max_tokens` ceiling (`1024`, capped at `4096`), subtracts cloud input re-ingestion cost of returned tool outputs from avoided cloud spend, and flags verbose inspection responses (`bytes_returned > bytes_read_locally`) as `context_bloat` and slow calls (`>180s`) as `cache_ttl_risk`.
- **Portable everywhere:** Pure Python 3.11+ standard library (zero external runtime dependencies). Runs over `stdio` on an isolated laptop or Streamable HTTP (`--transport http`) on a remote GPU server.

## MCP Tools & Resources

### Tools

v2 replaces v0.1's four tools (`get_local_capabilities`, `run_local_llm`, `record_delegation_skip`,
`get_local_llm_stats`); the old names are gone. `capabilities`, `ask` and `feedback` are marked
`anthropic/alwaysLoad`, so Claude Code loads them upfront instead of deferring them.

1. **`capabilities`** — A compact (~800 bytes) envelope for deciding whether to delegate: host tier
   and `data_policy`, holdout arm, backend (`loopback` or `lan`) and models with their real
   context windows, input/output limits, slicer languages, and per task class `n`,
   `success_lb95`, `break_even` (the success rate at which delegating pays for itself),
   `eligible`, `est_blocked_s` and `est_inline_s`.
2. **`ask`** — Read-only query by the local model over files read from disk.
   `refs`: `path`, `path:start-end`, `path#Symbol` (a class, function or method, found by the
   slicer) or a glob. `instruction` (≤ 1,000 characters). `output`: `answer` (default),
   `summary`, `findings` (quote-checked citations), `outline` (symbols and line ranges, no model
   call) or `{"json_schema": {...}}`. Also `max_output_tokens`, `task_class`, `model`.
   Returns `{call_id, status: ok|refused|failed, result, grounding?, tokens, model, latency_s}`.
   Refusals are immediate and typed (`ctx_exceeded` with the size needed, `policy`, `holdout`),
   never a silent truncation. `call_id` hashes the arguments and every file's content: an
   identical repeat within `ask_cache_ttl_seconds` returns the stored result without a model call.
3. **`feedback`** — `accept` (`used_as_is`, `used_with_edits`), `reject` or `escalate`
   (`bad_citation`, `wrong_change`, `incomplete`, `verify_gap`, `too_slow`) ask results by
   `call_ids`, or `skip` a task deliberately kept in the cloud (`no_verify_profile`,
   `ctx_exceeded`, `latency_budget`, `ineligible_class`, `small_edit`,
   `needs_cross_file_reasoning`, `already_in_context`, `policy`). Rejections zero the call's
   success in the ledger; accepts count toward strict success.
4. **`stats`** — The outcome ledger for `window` (`session`, `24h`, `7d`, `30d`, `all`), grouped
   `by` task class, model, session or day, against `baseline` B1 (frontier inline), B2 (small
   cloud worker) or both; plus the holdout comparison when client telemetry is ingested.

### Resources
- `subcortex://capabilities`
- `subcortex://stats/session`
- `subcortex://stats/daily`
- `subcortex://stats/weekly`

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
        "SUBCORTEX_DEFAULT_MODEL": "qwen2.5-coder:7b",
        "SUBCORTEX_REFERENCE_MODEL": "claude-sonnet-4-6",
        "SUBCORTEX_KEEP_ALIVE": "15m",
        "SUBCORTEX_TIMEOUT_SECONDS": "120",
        "SUBCORTEX_DEFAULT_MAX_TOKENS": "1024",
        "SUBCORTEX_MAX_OUTPUT_TOKENS": "4096"
      },
      "timeoutSeconds": 150
    }
  }
}
```

### Claude Code

Register the server for all projects, with the context window sent to Ollama on every request:

```bash
claude mcp add --scope user subcortex \
  -e SUBCORTEX_BACKEND_URL=http://localhost:11434 -e SUBCORTEX_BACKEND_TYPE=ollama \
  -e SUBCORTEX_DEFAULT_MODEL=qwen2.5-coder:7b -e SUBCORTEX_REFERENCE_MODEL=claude-opus-5-5 \
  -e SUBCORTEX_DEFAULT_NUM_CTX=16384 -e SUBCORTEX_KEEP_ALIVE=15m \
  -- subcortex
```

Set `SUBCORTEX_REFERENCE_MODEL` to the model your sessions run, since it is the ledger's B1
baseline. Then, in `~/.claude/settings.json`:

- allow the tools so they run without a prompt each time:
  `"permissions": {"allow": ["mcp__subcortex__capabilities", "mcp__subcortex__ask", "mcp__subcortex__feedback", "mcp__subcortex__stats"]}`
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
```

The rule leans on `capabilities.measured`, the local model's scored accuracy per kind of work.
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

Measured on qwen2.5-coder:7b (Q4_K_M, RTX 5060 Laptop 8 GB), one run per case:

| kind | quality | worst | cases |
|---|---|---|---|
| inventory | 0.99 | 0.97 | API inventory, telemetry importers, env vars |
| extraction | 0.97 | 0.91 | contract fields, PII inventory, meeting action items |
| status_tracking | 0.97 | 0.93 | change progress, requirement traceability |
| classification | 0.90 | 0.85 | feedback themes, ticket routing |
| log_triage | 0.70 | 0.70 | incident root cause |
| code_location | 0.67 | 0.67 | locate behaviour in an 11k-line codebase |
| review_judgement | 0.51 | 0.44 | PR screening, spec drift, stale docs |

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
- `GET /dashboard` — Interactive zero-dependency analytics & ROI web UI
- `GET /api/analytics`, `/api/calls`, `/api/calls/<id>`, `/api/export.csv`, `/api/export.json` — Read-only telemetry APIs
- `GET /metrics` — Prometheus exposition format (`subcortex_*` counters & gauges)
- `GET /health` — Health check JSON

## Analytics & ROI Dashboard

Launch the built-in, zero-dependency local web UI at any time to inspect when tools were invoked, how they're used, and net benefit:

```bash
# Start standalone analytics dashboard on http://127.0.0.1:8766
subcortex dashboard --open

# Or choose a custom host/port
subcortex dashboard --host 127.0.0.1 --port 9000
```

Features include:
- **Honest Gross vs. Net Cloud Savings** (subtracting both cloud input re-ingestion cost of returned responses and rework), with an interactive "What-if Cloud Reference Model" pricing comparator
- **Usage & Benefit Time-Series** (calls, net/gross $, tokens, context bytes offloaded, latency & TTFT) and **Day × Hour Invocation Heatmap**
- **Task Tag ROI Matrix** (first-pass yield, rework rate, compression ratio, automated ROI verdict including `context_bloat` & `low_roi`) and **Model Comparison** (warm vs. cold TTFT, p50/p95 latency, tok/s, GPU offload %)
- **Friction, Skip & MCP Event Diagnostics** (rework reasons, errors/timeouts/overflows, `feedback` skip reasons, `cache_ttl_risk` badges, and invocation counts across the MCP tools)
- **Searchable Invocation Log & Call Inspector Drawer** (instruction preview, latency breakdown bar, pass-by-reference files, and session timeline), plus **CSV / JSON export**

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
| W_cf | Seconds the inline alternative would have taken | `assumed_cloud_turn_seconds` until client OpenTelemetry rates are ingested |
| s | Success | 0 on error, degenerate output, a superseding retry, or escalation |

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
whether it worked. See `bench/matrix.example.toml`. Two scenarios ship with it, and neither is
one where delegation is expected to pay; both are controls. `promotions` is 60 generated rule
modules (5.5k lines) with six planted bugs scored by hidden tests the agent never sees. It is a
judgement-heavy audit ending in a code edit: the whole tree fits in context, and a local model's
"this module is fine" cannot be trusted without re-reading it. `orders` is about 400 lines. Agent work trees are created outside the repo, under the system temp directory.

```bash
cp bench/matrix.example.toml bench/matrix.toml   # edit endpoints
python3 bench/run.py local    # fixed ask probes per endpoint: latency, grounding, reproducibility
python3 bench/run.py e2e      # claude -p per cloud model x endpoint, plus a no-subcortex control
```

