# `subcortex-mcp`

A portable, zero-dependency Model Context Protocol (MCP) server that enables frontier cloud LLMs (running in **Antigravity CLI**, **Claude Code**, or any MCP client) to autonomously delegate subtasks to local LLMs while tracking honest net token/cost avoidance, context compression, latency, and delegation quality.

## Philosophy

- **Generic execution, not task-specific tools:** Exposes live local hardware, model metadata (`effective_context_length` vs. `trained_context_length`, `gpu_offload_pct`, warm/cold status), and observed performance so the cloud LLM decides *what* to delegate, *which* model to pick, and *how* to prompt it.
- **Pass-by-reference file reading with pre-flight safety:** `run_local_llm` reads `file_paths` (paths, `path:start-end` line ranges, and globs) directly from disk into the local prompt under strict directory sandboxing (`SUBCORTEX_ALLOWED_DIRS`). Before calling the local model, a pre-flight token gate fails fast with per-file token & line breakdowns if `prompt_tokens + max_tokens` exceeds `90%` of `effective_context_length`. The gate counts conservatively (3 bytes per token plus 15%, since code tokenizes densely), and the window it budgets against is sent to Ollama as `options.num_ctx` on every request, so an accepted prompt is never silently front-truncated.
- **Honest net ROI & bloat protection:** Enforces a server-side default `max_tokens` ceiling (`1024`, capped at `4096`), subtracts cloud input re-ingestion cost of returned tool outputs from avoided cloud spend, and flags verbose inspection responses (`bytes_returned > bytes_read_locally`) as `context_bloat` and slow calls (`>180s`) as `cache_ttl_risk`.
- **Portable everywhere:** Pure Python 3.11+ standard library (zero external runtime dependencies). Runs over `stdio` on an isolated laptop or Streamable HTTP (`--transport http`) on a remote GPU server.

## MCP Tools & Resources

### Tools
1. **`get_local_capabilities`** — Discovers local models (name, parameter size, `capability_tier`, quantization, `trained_context_length`, `effective_context_length` + source, `gpu_offload_pct` / VRAM vs. CPU split), GPU/VRAM state, warm vs. cold status, rolling observed `tokens/sec` & TTFT, execution defaults, and sandbox boundaries.
2. **`run_local_llm`** — Generic execution primitive accepting `instruction`, `system_prompt`, `model`, `file_paths` (strings, `path:start-end`, globs, or `{path|glob, start_line, end_line, max_files}`), `include_line_numbers` (default `true`, prepending 1-based line offsets so local models cite accurate line ranges), `output_format` (`"json"`, JSON Schema object, or format hint), `task_tag`, `temperature`, and `max_tokens` (defaults to `1024`, capped at `4096`). Streams internally to measure exact TTFT and `tokens/sec`, enforces the pre-flight `context_overflow` gate, detects `context_bloat` & `degenerate_output`, and logs honest net ROI telemetry.
3. **`record_delegation_skip`** — Lightweight (`<1ms`) SQLite telemetry tool recording why a candidate coding subtask was intentionally kept in the cloud (`model_too_small`, `context_too_large`, `already_in_context`, `direct_edit_faster`, `out_of_sandbox`, `high_complexity`, or `prior_low_quality`), providing visibility into delegation coverage without burning turns on trivial steps.
4. **`get_local_llm_stats`** — Returns `session`, `daily`, `weekly`, or `all` ROI, context-compression, bloat/TTL-risk, skip-reason, and performance summaries broken down by `model` and `task_tag`.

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

### Claude Code (`~/.claude.json` or project `.mcp.json`)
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
        "SUBCORTEX_DEFAULT_MAX_TOKENS": "1024"
      }
    }
  }
}
```

### Recommended Agent Routing Rule (`~/.gemini/config/GEMINI.md` or `AGENTS.md`)
Having the MCP connected makes the tools available, but cloud models often stay in their native read/edit loop unless instructed when to delegate. Adding a concise rule like this dramatically improves productive delegation and keeps responses compact:

```markdown
## Local LLM Delegation (`subcortex` MCP)
- Call `get_local_capabilities` early to check `effective_context_length`, `gpu_offload_pct`, warm status, and `sandbox.allowed_dirs`.
- Default-delegate via `run_local_llm` with `file_paths` before cloud reads for:
  - Pre-edit scouting of unfamiliar files >150 lines (`task_tag: "scout"`, `max_tokens: 600–900`)
  - Log/build/test failure triage (`task_tag: "log_triage"`, `max_tokens: 600–900`)
  - Unit test, fixture, or boilerplate drafts (`task_tag: "test_draft"` / `"boilerplate"`, `max_tokens: 1200–2000`)
  - Post-edit diff review (`task_tag: "diff_review"`, `max_tokens: 600–900`)
- If `context_overflow` is returned, use its per-file token & line counts to retry with `path:start-end` slices.
- Keep final code edits, complex architecture, and subtle multi-file debugging in the cloud model.
- For multi-step tasks where candidate subtasks stayed in the cloud, call `record_delegation_skip` at most once per task.
```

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
- **Friction, Skip & MCP Event Diagnostics** (rework reasons, errors/timeouts/overflows, `record_delegation_skip` reasons, `cache_ttl_risk` badges, and invocation counts across all 4 MCP tools)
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

- **`get_file_outline`**: an MCP tool listing each file's classes, functions, methods and types
  with their line ranges, so the client can pick tight `path:start-end` slices.
- **Slice snapping**: a `path:start-end` slice passed to `run_local_llm` that cuts through a
  function or method is widened to the whole definition (capped at 400 lines), so the local model
  never sees half a function. Each widened slice is named in `warnings`; pass
  `snap_to_symbols: false` to send ranges exactly as given.

Python works out of the box through the stdlib `ast` module. For JavaScript, TypeScript/TSX, Go,
Rust, Java, C, C++ and Bash, and for Python files with syntax errors, install the optional
tree-sitter extra:

```bash
pip install 'subcortex-mcp[slicer]'
```

`get_local_capabilities` reports which backend each language uses (`slicer.languages`).
Outlines are cached by content hash, so nothing can go stale.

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
`get_local_capabilities` reports `delegation.enabled: false` and `run_local_llm` refuses with
`error_type: "holdout"` before reading any file. The report compares arms on geometric-mean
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
| `SUBCORTEX_ALLOWED_DIRS` | current working dir | Path-separated (`:` or `,`) allowlist for `file_paths` reads |
| `SUBCORTEX_MAX_FILE_BYTES` | `524288` | Max bytes read per file (512 KiB) |
| `SUBCORTEX_MAX_TOTAL_BYTES` | `2097152` | Max combined bytes read per call (2 MiB) |
| `SUBCORTEX_CONTEXT_UTILIZATION_LIMIT` | `0.90` | Pre-flight context budget fraction before failing fast with `context_overflow` |
| `SUBCORTEX_DB_PATH` | `~/.local/share/subcortex/telemetry.db` | SQLite telemetry database path |
| `SUBCORTEX_REFERENCE_MODEL` | `claude-sonnet-4-6` | Cloud reference model for avoided-cost ROI calculation |
| `SUBCORTEX_PRICE_INPUT_PER_1M` | *(table)* | Override input USD per 1M tokens |
| `SUBCORTEX_PRICE_OUTPUT_PER_1M` | *(table)* | Override output USD per 1M tokens |
| `SUBCORTEX_REWORK_WINDOW_SECONDS` | `300` | Lookback window for line-range-aware rework heuristics |
| `SUBCORTEX_CACHE_TTL_RISK_SECONDS` | `180` | Latency threshold (seconds) above which calls flag `cache_ttl_risk` |
| `SUBCORTEX_TRANSPORT` | `stdio` | `stdio` or `http` |
| `SUBCORTEX_HOST` / `SUBCORTEX_PORT` | `127.0.0.1` / `8765` | Bind host & port for HTTP transport |
| `SUBCORTEX_METRICS_ENABLED` | `true` | Enable `/metrics` Prometheus endpoint |
| `SUBCORTEX_METRICS_PORT` | `0` | Optional standalone `/metrics` port in `stdio` mode |

## Development & Testing

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
