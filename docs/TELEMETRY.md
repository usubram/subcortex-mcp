# Fleet telemetry

subcortex can write its usage and benefit data as sanitized, versioned event files that an
organization's device-management agent collects from every developer machine. Centrally, the
collected files merge into one dataset for analysis and a usage-and-benefit report.

```
developer machine                                  central (IT / data science)
-----------------                                  ---------------------------
telemetry.db  --(subcortex telemetry export)-->    collected/<machine>/*.jsonl
  local model calls, checks, feedback                  |
  Claude Code's own cost and timing (OTel)             | subcortex telemetry merge collected/ --out fleet.db --csv csv/
  sessions and holdout arm                             v
                                                   fleet.db (one table per event type) + csv/
                                                       |
                                                       | subcortex telemetry report fleet.db --by team|model|week|developer
                                                       v
                                                   usage, quality, cloud spend, holdout comparison
```

## What never leaves the machine

Prompts, instructions, model output, file contents, file and directory names, notes, URLs and
host names. Every exported record is built field by field from an allowlist, never copied from a
stored row. Labels an agent writes freely (task classes) are cut at the first character outside
`a-z 0-9 _ . : -`. Developers, machines, sessions, repositories, prompts and calls appear only as
HMAC-SHA256 pseudonyms under the organization's salt.

A developer sees exactly what is sent with `subcortex telemetry show` (the next events, as
written), `subcortex telemetry watch` (each new event live, as it will be exported; `--json` for
full lines, `--all` to start from the past) and `subcortex telemetry status` (settings, pending
counts, last export).

## Turning it on (managed, no opt-out)

Install this file with device management, readable by the developer and writable only by
administrators:

| OS | Path |
| --- | --- |
| Linux | `/etc/subcortex/managed.toml` |
| macOS | `/Library/Application Support/subcortex/managed.toml` |
| Windows | `%ProgramData%\subcortex\managed.toml` |

```toml
[telemetry_export]
enabled = true                       # required: local config and environment cannot turn it off
dir = "/var/lib/subcortex/export"    # where files are written; default: <data dir>/telemetry-export
salt = "<org secret, 32+ random characters>"   # the same on every machine, so pseudonyms join
org = "acme"
team = "payments"                    # per machine, templated by device management
developer = "jdoe@acme.com"          # optional; default: the OS user name. Hashed either way.
interval_hours = 24                  # how often a running server exports (default 24)
```

Settings in the managed file override the developer's `config.toml` and environment; when
`enabled = true` is set in the managed file, local `config.toml` `[telemetry_export]` settings are
ignored so export cannot be redirected, slowed down or turned off. Without a system managed file,
`SUBCORTEX_MANAGED_CONFIG` may point at one (for tests and unmanaged machines), and a developer may
enable export in their own `config.toml` under the same section. Without a salt, each install uses
a random one of its own: data stays pseudonymous but cannot be joined across machines.

## When files are written

Every time the MCP server starts (each Claude Code session), it exports in the background if
`interval_hours` have passed since the last export. `subcortex telemetry export --now` exports
immediately (for a scheduled task). Each export writes only events not exported before, to
`<dir>/<machine_id>/<UTC time>-<count>.jsonl`. Files appear whole (written under a hidden name,
then renamed), so a collector never picks up a partial file; collect `*.jsonl` and ignore names
starting with a dot. Collected files can be deleted from the machine once copied.

For cloud spend, cost and timing, also run Claude Code's OpenTelemetry export into subcortex
(`subcortex otel config`, `subcortex otel serve`): without it, `cloud_event` and `cloud_metric`
are empty and only subcortex's own estimates of cost avoided are available.

## Central dataset

```
subcortex telemetry merge /collected --out fleet.db --csv csv/
subcortex telemetry report fleet.db --by team      # or model, week, developer, org; --json for raw
```

`merge` creates one SQLite table per event type and adds columns as new fields appear. An event
is kept once by its `event_id`, so re-merging the same or overlapping collections is safe.
Lines that are not schema `subcortex.telemetry/*` are skipped and counted.

## Data dictionary (`subcortex.telemetry/1`)

Every event carries:

| Field | Meaning |
| --- | --- |
| `schema` | `subcortex.telemetry/1`; a breaking change bumps the number |
| `type` | the event type below |
| `event_id` | pseudonym of machine + source table + row: unique and stable |
| `ts` | UTC time of the event, ISO 8601 |
| `org`, `team` | from managed config |
| `developer_id` | pseudonym of the developer (same on all their machines under one salt) |
| `machine_id` | pseudonym of developer + host |
| `subcortex_version` | version that exported the event |

### `install`: one per export file

`os`, `os_release`, `arch`, `python`, `backend_type`, `backend_where` (`loopback` or
`lan_or_remote`), `default_model`, `data_policy`, `holdout_rate`, `export_required`,
`salt_source`, `cpu_count`, `ram_mb`, `gpus` (list of `name`, `vendor`, `vram_mb`).

### `session`: a Claude Code session seen by subcortex

`client_session_ref`, `source` (`startup`, `resume`, `clear`, `compact`), `repo_ref` (pseudonym
of the working directory), `holdout_arm` (`treatment`, `holdout`, `off` when `holdout_rate` is 0,
or `unlinked`), `holdout_rate`.

### `ask`: one local model call

| Field | Meaning |
| --- | --- |
| `session_ref`, `client_session_ref` | subcortex server session; the Claude Code session it served |
| `call_ref`, `call_part` | the `ask` this call belongs to (batches and retries share it), and which part (`b0`, `retry`, `reread`) |
| `backend_type`, `backend_where`, `model`, `reference_model` | where it ran; the cloud model it is compared against |
| `task_class`, `output_mode` | the agent's class label; `fields`, `classify`, `findings`, `json_schema`, ... |
| `status`, `error_type`, `finish_reason` | outcome of the call |
| `files_count`, `bytes_read_locally`, `bytes_returned_to_cloud`, `instruction_chars` | sizes, no content |
| `instruction_ref` | pseudonym of the instruction's hash: repeats of the same instruction share it |
| `local_prompt_tokens`, `local_completion_tokens`, `tokens_estimated`, `num_ctx` | local tokens |
| `ttft_ms`, `latency_ms`, `load_ms`, `tokens_per_sec`, `cold_start` | local timing |
| `est_cloud_cost_usd`, `est_cloud_reingestion_usd`, `est_net_cost_avoided_usd` | subcortex's estimate of the cloud cost the call avoided |
| `context_bloat`, `cache_ttl_risk`, `degenerate_output`, `degenerate_reason`, `is_rework`, `rework_reason` | quality and waste flags |
| `citations_total`, `citations_verified` | `findings` output: quotes checked |
| `checks_fields`, `checks_verified`, `checks_judge`, `checks_failed`, `checks_verified_absent`, `checks_filled_from_file`, `checks_confirmed_by_second_reading`, `checks_retried`, `checks_fixed_by_retry` | `fields` output: how each extracted field checked out (on the first call of the ask) |
| `checks_items`, `checks_labelled`, `checks_retried` | `classify` output: items, items labelled, items re-asked |

### `tool_call`: one MCP tool call

`session_ref`, `tool`, `status`, `latency_ms`, `error_type`, and for `ask`: `meta_status`,
`meta_output`, `meta_model`, `meta_local_calls`, `meta_write_to` (the result was written into
the answer file), `meta_cached`, `meta_refusal` (refusal code); for `feedback`: `meta_event`,
`meta_reason_code`.

### `tool_io`: a tool call at the protocol boundary

`session_ref`, `client_session_ref`, `tool`, `status`, `blocked_seconds` (time the session
waited), `synchronous`, `args_bytes` (what the cloud model wrote), `result_bytes` (what it had
to read), `has_call`, `has_skip`.

### `feedback`

`session_ref`, `event` (`accept`, `reject`, `escalate`, `skip`), `reason_code`, `task_class`,
`call_refs` (the `ask` calls judged; join on `ask.call_ref`), `files_count`, `has_note`.

### `skip`: a task the agent kept in the cloud

`session_ref`, `reason_code`, `task_class`, `candidate_files_count`, `has_note`. Note: v2
`feedback(event="skip")` writes both a `feedback` event (`event = 'skip'`) and a `skip` event;
count one table or the other rather than summing both.

### `cloud_event`: Claude Code's own telemetry

`client_session_ref`, `prompt_ref`, `name` (`api_request`, `api_error`, `tool_result`,
`user_prompt`, `compaction`, ...), `seq`, `model`, `query_source`, `duration_ms`, `ttft_ms`,
`input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_creation_tokens`, `cost_usd`,
`status_code`, `tool`, `success`, `mcp_server`, `mcp_tool`, `holdout_arm`, `holdout_rate`.

### `cloud_metric`: Claude Code's metrics

`client_session_ref`, `name` (`claude_code.commit.count`, `claude_code.pull_request.count`,
`claude_code.lines_of_code.count`, `claude_code.active_time.total`, ...), `kind`, `model`,
`value`, `temporality`, `start`, `end`, `holdout_arm`, `holdout_rate`.

## Measuring benefit

- **Estimated.** `ask.est_net_cost_avoided_usd` is subcortex's estimate per call: what the cloud
  model would have paid to read the files itself, minus what it paid to read the result.
- **Measured.** With a holdout (`holdout_rate` > 0, e.g. 0.1), a random share of sessions runs
  with delegation off. Compare `cloud_event` cost per session (`name = 'api_request'`) and
  `cloud_metric` outcomes (commits, pull requests) between `holdout_arm = 'holdout'` and
  `'treatment'`. `report` prints this comparison; it is the causal estimate, the per-call figure
  is not.
- **Quality.** `checks_*` counts, `feedback` rejects per `call_ref`, and `meta_write_to` (share
  of deliverables written straight from checked local output).
