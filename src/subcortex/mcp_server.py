"""MCP JSON-RPC 2.0 protocol handler and stdio + Streamable HTTP transports."""

from __future__ import annotations

import http.server
import json
import logging
import sys
import threading
import time
import urllib.parse
import uuid
from typing import Any, TextIO

from subcortex import __version__, calibration
from subcortex.dashboard import handle_dashboard_get
from subcortex.metrics import StandaloneMetricsServer, render_prometheus_metrics
from subcortex.models import SubcortexError
from subcortex.service import SubcortexService

logger = logging.getLogger("subcortex.mcp")

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"

SERVER_INSTRUCTIONS = (
    "subcortex runs a local model over files it reads from disk and checks its answers; the files stay out "
    "of your context.\n"
    "- Pass files as `refs` (paths or globs) without reading them first.\n"
    "- Labelling items: output {\"classify\": {\"items\": \"<file>\", \"labels\": \"<the file that defines "
    "them>\" or {label: definition}}}.\n"
    "- Auditing rules or doc claims: output {\"audit\": {\"rules\": \"<checklist or spec file>\" or {id: def}}} "
    "or {\"audit\": {\"claims_from\": \"<doc file>\"}}. Checks every rule/claim with evidence first, then "
    "confirms flagged violations in a second reading.\n"
    "- Locating code across a repo: output \"locate\" or {\"locate\": {\"questions\": {id: q}}} returns verified "
    "file + symbol + line slices without reading files into cloud context.\n"
    "- Mechanical edits / bug fixes / tests: call `edit` with `refs`, `instruction`, optional `context_refs`, "
    "and `verify` (e.g. test command). Edits run locally with auto-repair and atomic rollback on failure.\n"
    "- Extraction: output {\"fields\": {name: type or {type, after, description}}, \"per\": \"file\"}. Ask for "
    "values, never whether something is present or a list of kinds: null means absent. For which kinds of data "
    "each file holds, ask one field per kind and write them with `write_shape` \"found\".\n"
    "- When the result is your answer file, pass `write_to` (its path) and `write_key` (its top-level key); for "
    "fields, `write_shape` \"values\" or \"found\" (per record, the fields that have a value). You get a "
    "receipt: when its `verdict` says complete, you are done; do not open or re-check the file. Else decide "
    "only what it lists under `to_judge` or `failed`.\n"
    "- `refused`: for `ctx_exceeded` narrow the refs; for `holdout` or `policy` do the work yourself. If you "
    "reject a result, call `feedback` with its call_id."
)


def server_instructions(config: Any) -> str:
    """The instructions plus the local model's measured accuracy, so no `capabilities` call is needed."""
    model = getattr(config, "default_model", "") or ""
    rows = calibration.measured_for(calibration.load_entries(getattr(config, "calibration_path", None)), model)
    if not rows:
        return SERVER_INSTRUCTIONS + (
            f"\n- No measured accuracy for {model or 'the local model'} yet: check its results, or see "
            "`capabilities` for this machine's delegation history.")
    scores = ", ".join(f"{r['kind']} {r['quality']:.2f}" for r in rows)
    return SERVER_INSTRUCTIONS + (
        f"\n- Measured accuracy of {model} on tasks with known answers: {scores}. Delegate kinds at 0.9 or "
        "higher; do kinds below 0.7, and kinds not listed, yourself.")


_ALWAYS_LOAD = {"anthropic/alwaysLoad": True}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "capabilities",
        "description": (
            "Whether to delegate, in a few hundred tokens: data policy and holdout arm, backend and resident "
            "models with their real context windows, input/output limits; `measured`: the local model's "
            "scored accuracy per kind of work (extraction, inventory, classification, ...) on tasks with "
            "known answers; `envelope`: per task class, this machine's delegation success against the rate "
            "needed to break even."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "ask",
        "description": (
            "Read-only work by a local model over files subcortex reads from disk; results are checked before "
            "you get them. Refuses (typed `status: refused`) instead of truncating."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "refs": {"type": "array", "minItems": 1, "items": {"type": "string"},
                         "description": "Files: `path`, `path:start-end`, `path#Symbol` or a glob."},
                "instruction": {"type": "string", "maxLength": 1000, "description": "What to find or answer."},
                "output": {
                    "description": (
                        "`answer` (default), `summary`, `findings` (quote-checked), `outline` (no model call), "
                        "`locate` or {\"locate\": {\"questions\": ...}} (AST + lexical codebase locator), "
                        "{\"fields\": {name: type | {type: text|integer|number|boolean|date, after, description}}, "
                        "\"per\": \"file\"|\"item\"} (checked extraction), {\"classify\": {\"items\": file, "
                        "\"labels\": file | {label: definition} | [label]}}, {\"audit\": {\"rules\": file | "
                        "{id: def} | [id]} | {\"claims_from\": file} | {\"each_file\": check}} (checked "
                        "rule/claim/per-file audit), or "
                        "{\"json_schema\": {...}}."
                    ),
                    "oneOf": [
                        {"type": "string", "enum": ["answer", "summary", "findings", "outline", "locate"]},
                        {"type": "object", "properties": {"json_schema": {"type": "object"}},
                         "required": ["json_schema"]},
                        {"type": "object", "properties": {"fields": {"type": "object"},
                                                          "per": {"type": "string", "enum": ["file", "item"]}},
                         "required": ["fields"]},
                        {"type": "object", "properties": {"classify": {
                            "type": "object",
                            "properties": {"items": {"type": "string"},
                                           "labels": {"type": ["string", "array", "object"]}},
                            "required": ["items", "labels"]}},
                         "required": ["classify"]},
                        {"type": "object", "properties": {"audit": {
                            "type": "object",
                            "properties": {"rules": {"type": ["string", "array", "object"]},
                                           "claims_from": {"type": "string"},
                                           "each_file": {"type": ["string", "boolean"]}}}},
                         "required": ["audit"]},
                        {"type": "object", "properties": {"locate": {
                            "type": "object",
                            "properties": {"questions": {"type": ["object", "array"]}},
                            "required": ["questions"]}},
                         "required": ["locate"]},
                    ],
                },
                "write_to": {"type": "string", "description": (
                    "Your answer file: the checked result (`classify`, `audit`, `locate`, or `fields`) is written "
                    "there and you get only a receipt.")},
                "write_key": {"type": "string", "description": "The answer's top-level key, e.g. `routes`."},
                "write_shape": {"type": "string", "enum": ["values", "found"], "description": (
                    "`fields` only: each record's values, or the fields `found` with a value.")},
                "max_output_tokens": {"type": "integer", "minimum": 1},
                "task_class": {"type": "string", "description": "Short label, e.g. `log_triage`."},
                "model": {"type": "string", "description": "Local model; default is the recommended one."},
            },
            "required": ["refs", "instruction"],
            "additionalProperties": False,
        },
        "_meta": _ALWAYS_LOAD,
    },
    {
        "name": "edit",
        "description": (
            "Verified local code editing: the local model reads `refs` from disk, applies minimal search/replace "
            "edits, checks syntax and runs `verify` (e.g. unit tests), auto-repairs locally on failure, and "
            "returns a compact diff receipt — or rolls back cleanly on failure."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "refs": {"type": "array", "minItems": 1, "items": {"type": "string"},
                         "description": "Target file paths to edit (must be inside allowed dirs)."},
                "instruction": {"type": "string", "maxLength": 2000,
                                "description": "Exact change to apply."},
                "context_refs": {"type": "array", "items": {"type": "string"},
                                 "description": "Optional read-only context files (never modified)."},
                "verify": {"type": ["string", "array"],
                           "description": "Optional verification command (e.g. `python3 -m unittest discover -s tests`) or `syntax`."},
                "per_file": {"type": "boolean",
                             "description": "Edit each target file individually before running `verify` once (auto-enabled when editing > 3 files)."},
                "max_retries": {"type": "integer", "minimum": 0, "maximum": 3, "default": 2},
                "task_class": {"type": "string"},
                "model": {"type": "string"},
            },
            "required": ["refs", "instruction"],
            "additionalProperties": False,
        },
        "_meta": _ALWAYS_LOAD,
    },
    {
        "name": "feedback",
        "description": (
            "Judge ask results by `call_ids`: accept (used_as_is, used_with_edits), reject or escalate "
            "(bad_citation, wrong_change, incomplete, verify_gap, too_slow); or skip a task you kept "
            "(no_verify_profile, ctx_exceeded, latency_budget, ineligible_class, small_edit, "
            "needs_cross_file_reasoning, already_in_context, policy)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "event": {"type": "string", "enum": ["accept", "reject", "escalate", "skip"]},
                "reason_code": {"type": "string"},
                "call_ids": {"type": "array", "items": {"type": "string"}, "description": "ask call_ids judged."},
                "files": {"type": "array", "items": {"type": "string"}, "description": "Files concerned (skip)."},
                "task_class": {"type": "string"},
                "note": {"type": "string", "maxLength": 500},
            },
            "required": ["event", "reason_code"],
            "additionalProperties": False,
        },
        # Loaded upfront too: a deferred schema made agents guess its fields (`call_id`, no
        # `reason_code`) and fail, in the workflow evals.
        "_meta": _ALWAYS_LOAD,
    },
    {
        "name": "stats",
        "description": (
            "Measured outcome ledger: per call class, success with a 95% lower bound and net savings against "
            "a frontier model inline (B1) and a small cloud worker (B2), wait time included; plus the holdout "
            "comparison of cost per outcome when client telemetry is available."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "window": {"type": "string", "enum": ["session", "24h", "7d", "30d", "all"], "default": "session"},
                "by": {"type": "string", "enum": ["task_class", "model", "session", "day"]},
                "baseline": {"type": "string", "enum": ["B1", "B2", "both"], "default": "both"},
            },
            "additionalProperties": False,
        },
    },
]

RESOURCE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "uri": "subcortex://capabilities",
        "name": "Local LLM Capabilities",
        "description": "Live hardware, loaded/cold local models, and observed performance telemetry.",
        "mimeType": "application/json",
    },
    {
        "uri": "subcortex://stats/session",
        "name": "Session Delegation Telemetry",
        "description": "ROI and performance telemetry for the current MCP session.",
        "mimeType": "application/json",
    },
    {
        "uri": "subcortex://stats/daily",
        "name": "Daily Delegation Telemetry",
        "description": "ROI and performance telemetry over the last 24 hours.",
        "mimeType": "application/json",
    },
    {
        "uri": "subcortex://stats/weekly",
        "name": "Weekly Delegation Telemetry",
        "description": "ROI and performance telemetry over the last 7 days.",
        "mimeType": "application/json",
    },
]


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: Any = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class MCPProtocolHandler:
    """Stateless JSON-RPC 2.0 dispatcher implementing MCP tools and resources."""

    def __init__(self, service: SubcortexService) -> None:
        self.service = service

    def handle_payload(self, payload: Any) -> tuple[Any | None, bool]:
        """Handle a parsed JSON-RPC object or batch array.

        Returns `(response_payload_or_None, is_initialize_request)`.
        """
        if isinstance(payload, list):
            if not payload:
                return _jsonrpc_error(None, -32600, "Invalid Request: empty batch."), False
            responses: list[dict[str, Any]] = []
            saw_init = False
            for item in payload:
                resp, is_init = self._handle_single(item)
                saw_init = saw_init or is_init
                if resp is not None:
                    responses.append(resp)
            return (responses if responses else None), saw_init
        return self._handle_single(payload)

    def _handle_single(self, message: Any) -> tuple[dict[str, Any] | None, bool]:
        if not isinstance(message, dict):
            return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object."), False

        req_id = message.get("id")
        is_notification = "id" not in message
        method = message.get("method")
        params = message.get("params")
        if params is None:
            params = {}

        if not isinstance(method, str):
            if is_notification:
                return None, False
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method."), False

        if not isinstance(params, dict):
            if is_notification:
                return None, False
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object."), False

        # Notifications produce no response
        if method.startswith("notifications/"):
            return None, False

        if method == "initialize":
            client_version = str(params.get("protocolVersion") or "").strip()
            negotiated = (
                client_version
                if client_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            result = {
                "protocolVersion": negotiated,
                # No `resources`: advertising them makes clients add resource tools to every prompt,
                # and `stats` already serves the same data. resources/* still answer if asked.
                "capabilities": {
                    "tools": {"listChanged": False},
                },
                "serverInfo": {
                    "name": "subcortex",
                    "version": __version__,
                },
                "instructions": server_instructions(self.service.config),
            }
            return (_jsonrpc_result(req_id, result) if not is_notification else None), True

        if method == "ping":
            return (_jsonrpc_result(req_id, {}) if not is_notification else None), False

        if method == "tools/list":
            return (
                _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})
                if not is_notification
                else None
            ), False

        if method == "tools/call":
            if is_notification:
                return None, False
            return self._handle_tool_call(req_id, params), False

        if method == "resources/list":
            return (
                _jsonrpc_result(req_id, {"resources": RESOURCE_DEFINITIONS})
                if not is_notification
                else None
            ), False

        if method == "resources/templates/list":
            return (
                _jsonrpc_result(req_id, {"resourceTemplates": []})
                if not is_notification
                else None
            ), False

        if method == "resources/read":
            if is_notification:
                return None, False
            return self._handle_resource_read(req_id, params), False

        if is_notification:
            return None, False
        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}"), False

    def _handle_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a tool call and record its exact I/O and blocked time for the ledger.

        Measured here, at the protocol boundary, because this is what the cloud actually paid:
        args_bytes is the JSON it emitted (S), result_bytes the text it must ingest (L), and
        the interval between accept and return is time the session was blocked (W_blk).
        """
        accepted_at = time.time()
        t0 = time.perf_counter()
        self.service.last_call_id = None
        response = self._dispatch_tool_call(req_id, params)
        blocked = time.perf_counter() - t0
        try:
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            result = response.get("result") if isinstance(response, dict) else None
            if isinstance(tool_name, str) and isinstance(result, dict):
                args_bytes = len(
                    json.dumps(arguments, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                )
                result_bytes = sum(
                    len(str(block.get("text", "")).encode("utf-8"))
                    for block in (result.get("content") or [])
                    if isinstance(block, dict)
                )
                skip_id: int | None = None
                io_status = "error" if result.get("isError") else "ok"
                if not result.get("isError") and tool_name in ("feedback", "ask", "edit"):
                    try:
                        parsed_payload = json.loads(result["content"][0]["text"])
                        if isinstance(parsed_payload, dict):
                            if tool_name == "feedback":
                                raw_skip = parsed_payload.get("skip_id")
                                skip_id = int(raw_skip) if raw_skip is not None else None
                            elif tool_name in ("ask", "edit"):
                                ask_status = parsed_payload.get("status")
                                if ask_status in ("refused", "failed"):
                                    io_status = ask_status
                    except (KeyError, IndexError, TypeError, ValueError):
                        skip_id = None
                self.service.record_tool_io(
                    tool_name=tool_name,
                    status=io_status,
                    accepted_at=accepted_at,
                    returned_at=accepted_at + blocked,
                    blocked_seconds=blocked,
                    args_bytes=args_bytes,
                    result_bytes=result_bytes,
                    call_id=self.service.last_call_id if tool_name in ("ask", "edit") else None,
                    skip_id=skip_id,
                )
        except Exception:  # pragma: no cover - measurement must never fail a tool call
            logger.debug("tool_io recording failed", exc_info=True)
        return response

    def _dispatch_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tool_name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(tool_name, str):
            return _jsonrpc_error(req_id, -32602, "Invalid params: tool 'name' must be a string.")
        if not isinstance(arguments, dict):
            return _jsonrpc_error(
                req_id, -32602, "Invalid params: tool 'arguments' must be an object."
            )

        t0 = time.perf_counter()
        try:
            meta: dict[str, Any] = {}
            if tool_name == "capabilities":
                payload = self.service.capabilities()
                meta = {"enabled": payload["delegation"]["enabled"], "models": len(payload["models"])}
            elif tool_name == "ask":
                payload = self.service.ask(
                    refs=arguments.get("refs"),
                    instruction=arguments.get("instruction"),
                    output=arguments.get("output"),
                    max_output_tokens=arguments.get("max_output_tokens"),
                    task_class=arguments.get("task_class"),
                    model=arguments.get("model"),
                    write_to=arguments.get("write_to"),
                    write_key=arguments.get("write_key"),
                    write_shape=arguments.get("write_shape"),
                )
                meta = {k: payload.get(k) for k in ("status", "output", "model", "local_calls")}
                meta["write_to"] = isinstance(payload.get("result"), dict) and bool(payload["result"].get("written_to"))
                meta["cached"] = bool(payload.get("cached"))
                if payload.get("refusal"):
                    meta["refusal"] = payload["refusal"]["code"]
            elif tool_name == "edit":
                payload = self.service.edit(
                    refs=arguments.get("refs"),
                    instruction=arguments.get("instruction"),
                    context_refs=arguments.get("context_refs"),
                    verify=arguments.get("verify"),
                    per_file=arguments.get("per_file"),
                    max_retries=arguments.get("max_retries", 2),
                    task_class=arguments.get("task_class"),
                    model=arguments.get("model"),
                )
                meta = {k: payload.get(k) for k in ("status", "model", "local_calls", "attempts")}
                if payload.get("refusal"):
                    meta["refusal"] = payload["refusal"]["code"]
            elif tool_name == "feedback":
                payload = self.service.feedback(
                    event=arguments.get("event"),
                    reason_code=arguments.get("reason_code"),
                    call_ids=arguments.get("call_ids"),
                    files=arguments.get("files"),
                    task_class=arguments.get("task_class"),
                    note=arguments.get("note"),
                )
                meta = {"event": payload["event"], "reason_code": payload["reason_code"]}
            elif tool_name == "stats":
                payload = self.service.stats(
                    window=arguments.get("window", "session"),
                    by=arguments.get("by"),
                    baseline=arguments.get("baseline", "both"),
                )
                meta = {"window": payload.get("window")}
            else:
                return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name}")

            self.service.record_tool_event(
                tool_name=tool_name,
                status="ok",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                metadata=meta,
            )

            return _jsonrpc_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
                        }
                    ],
                    "isError": False,
                },
            )
        except (SubcortexError, ValueError, TypeError) as exc:
            err_type = getattr(exc, "error_type", "error")
            self.service.record_tool_event(
                tool_name=tool_name,
                status="error",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error_type=err_type,
            )
            error_payload: dict[str, Any] = {"error": str(exc), "error_type": err_type}
            details = getattr(exc, "details", None)
            if details is not None:
                error_payload["details"] = details
            return _jsonrpc_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(error_payload, indent=2, ensure_ascii=False),
                        }
                    ],
                    "isError": True,
                },
            )
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.exception("Unhandled error in tool '%s'", tool_name)
            self.service.record_tool_event(
                tool_name=tool_name,
                status="error",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error_type="internal_error",
            )
            return _jsonrpc_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {"error": f"Internal error: {exc}", "error_type": "internal_error"},
                                indent=2,
                            ),
                        }
                    ],
                    "isError": True,
                },
            )

    def _handle_resource_read(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri.strip():
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'uri' must be a non-empty string.")
        uri = uri.strip()

        if uri == "subcortex://capabilities":
            data = self.service.capabilities()
        elif uri == "subcortex://stats/session":
            data = self.service.telemetry_stats(period="session")
        elif uri == "subcortex://stats/daily":
            data = self.service.telemetry_stats(period="daily")
        elif uri == "subcortex://stats/weekly":
            data = self.service.telemetry_stats(period="weekly")
        else:
            return _jsonrpc_error(req_id, -32002, f"Resource not found: {uri}")

        return _jsonrpc_result(
            req_id,
            {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(data, indent=2, ensure_ascii=False),
                    }
                ]
            },
        )


def serve_stdio(
    service: SubcortexService,
    *,
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
) -> None:
    """Run MCP server over stdio, keeping stdout strictly clean for JSON-RPC frames."""
    protocol_in = in_stream if in_stream is not None else sys.stdin
    protocol_out = out_stream if out_stream is not None else sys.stdout

    # Redirect global sys.stdout -> sys.stderr while serving stdio so stray prints never corrupt JSON-RPC.
    saved_stdout = sys.stdout
    redirect_stdout = out_stream is None
    if redirect_stdout:
        sys.stdout = sys.stderr

    metrics_server: StandaloneMetricsServer | None = None
    if service.config.metrics_enabled and service.config.metrics_port > 0:
        metrics_server = StandaloneMetricsServer(
            service.telemetry,
            service.config.host,
            service.config.metrics_port,
        )
        bound = metrics_server.start()
        logger.info("Prometheus metrics listening on http://%s:%d/metrics", service.config.host, bound)

    handler = MCPProtocolHandler(service)
    try:
        for raw_line in protocol_in:
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
                protocol_out.write(json.dumps(err_resp, separators=(",", ":")) + "\n")
                protocol_out.flush()
                continue

            response, _ = handler.handle_payload(parsed)
            if response is not None:
                protocol_out.write(
                    json.dumps(response, separators=(",", ":"), ensure_ascii=False) + "\n"
                )
                protocol_out.flush()
    finally:
        if metrics_server is not None:
            metrics_server.stop()
        if redirect_stdout:
            sys.stdout = saved_stdout


def _is_origin_allowed(origin: str | None, allowed_origins: list[str]) -> bool:
    if not origin:
        return True
    if "*" in allowed_origins:
        return True
    if origin in allowed_origins:
        return True
    try:
        parsed = urllib.parse.urlparse(origin)
        host = (parsed.hostname or "").lower()
    except ValueError:
        return False
    return host in {"localhost", "127.0.0.1", "::1"}


class StreamableHTTPMCPServer:
    """MCP Streamable HTTP server (/mcp) with optional /metrics and /health endpoints."""

    def __init__(
        self,
        service: SubcortexService,
        *,
        host: str | None = None,
        port: int | None = None,
    ) -> None:
        self.service = service
        self.host = host or service.config.host
        self.port = port if port is not None else service.config.port
        self.handler = MCPProtocolHandler(service)
        self._sessions: set[str] = set()
        self._sessions_lock = threading.Lock()
        self._httpd: http.server.ThreadingHTTPServer | None = None

    def _build_httpd(self) -> http.server.ThreadingHTTPServer:
        parent = self

        class _MCPHTTPRequestHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _send_bytes(
                self,
                status: int,
                body: bytes,
                *,
                content_type: str = "application/json; charset=utf-8",
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _check_origin(self) -> bool:
                origin = self.headers.get("Origin")
                if not _is_origin_allowed(origin, parent.service.config.allowed_origins):
                    self._send_bytes(
                        403,
                        json.dumps({"error": "Origin not allowed"}).encode("utf-8"),
                    )
                    return False
                return True

            def do_GET(self) -> None:  # noqa: N802
                if not self._check_origin():
                    return
                parsed_url = urllib.parse.urlsplit(self.path)
                path = parsed_url.path
                if path == "/health":
                    body = json.dumps(
                        {
                            "status": "ok",
                            "service": "subcortex",
                            "version": __version__,
                            "backend_url": parent.service.config.backend_url,
                        }
                    ).encode("utf-8")
                    self._send_bytes(200, body)
                    return
                if path == "/metrics" and parent.service.config.metrics_enabled:
                    body = render_prometheus_metrics(parent.service.telemetry).encode("utf-8")
                    self._send_bytes(
                        200,
                        body,
                        content_type="text/plain; version=0.0.4; charset=utf-8",
                    )
                    return
                dashboard_resp = handle_dashboard_get(
                    parent.service,
                    path,
                    parsed_url.query,
                    allow_root=False,
                )
                if dashboard_resp is not None:
                    st, ctype, body, headers = dashboard_resp
                    self._send_bytes(st, body, content_type=ctype, extra_headers=headers)
                    return
                if path in {"/mcp", "/"}:
                    self._send_bytes(
                        405,
                        json.dumps(
                            {"error": "GET SSE stream not supported; use POST /mcp for JSON-RPC."}
                        ).encode("utf-8"),
                        extra_headers={"Allow": "POST, DELETE"},
                    )
                    return
                self._send_bytes(404, json.dumps({"error": "Not found"}).encode("utf-8"))

            def do_DELETE(self) -> None:  # noqa: N802
                if not self._check_origin():
                    return
                path = self.path.split("?", 1)[0]
                if path not in {"/mcp", "/"}:
                    self._send_bytes(404, json.dumps({"error": "Not found"}).encode("utf-8"))
                    return
                sid = self.headers.get("Mcp-Session-Id")
                if sid:
                    with parent._sessions_lock:
                        parent._sessions.discard(sid)
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_origin():
                    return
                path = self.path.split("?", 1)[0]
                if path not in {"/mcp", "/"}:
                    self._send_bytes(404, json.dumps({"error": "Not found"}).encode("utf-8"))
                    return

                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_bytes(400, json.dumps({"error": "Invalid Content-Length"}).encode("utf-8"))
                    return
                if content_length > 16 * 1024 * 1024:
                    self._send_bytes(413, json.dumps({"error": "Request body too large"}).encode("utf-8"))
                    return

                raw_body = self.rfile.read(content_length) if content_length > 0 else b""
                try:
                    parsed = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    err = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
                    self._send_bytes(400, json.dumps(err).encode("utf-8"))
                    return

                response, is_init = parent.handler.handle_payload(parsed)
                extra_headers: dict[str, str] = {}
                if is_init:
                    session_id = uuid.uuid4().hex
                    with parent._sessions_lock:
                        parent._sessions.add(session_id)
                    extra_headers["Mcp-Session-Id"] = session_id
                else:
                    incoming_sid = self.headers.get("Mcp-Session-Id")
                    if incoming_sid:
                        extra_headers["Mcp-Session-Id"] = incoming_sid

                if response is None:
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    return

                accept = (self.headers.get("Accept") or "").lower()
                wants_only_sse = (
                    "text/event-stream" in accept
                    and "application/json" not in accept
                    and "*/*" not in accept
                )
                if wants_only_sse:
                    sse_data = f"event: message\ndata: {json.dumps(response, ensure_ascii=False)}\n\n"
                    self._send_bytes(
                        200,
                        sse_data.encode("utf-8"),
                        content_type="text/event-stream; charset=utf-8",
                        extra_headers={**extra_headers, "Cache-Control": "no-cache"},
                    )
                else:
                    self._send_bytes(
                        200,
                        json.dumps(response, ensure_ascii=False).encode("utf-8"),
                        content_type="application/json; charset=utf-8",
                        extra_headers=extra_headers,
                    )

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("HTTP %s - " + format, self.address_string(), *args)

        server = http.server.ThreadingHTTPServer((self.host, self.port), _MCPHTTPRequestHandler)
        server.daemon_threads = True
        return server

    def start_background(self) -> int:
        """Start the HTTP server in a daemon thread and return its bound port."""
        self._httpd = self._build_httpd()
        bound_port = int(self._httpd.server_address[1])
        thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="subcortex-http",
            daemon=True,
        )
        thread.start()
        return bound_port

    def serve_forever(self) -> None:
        self._httpd = self._build_httpd()
        bound_port = int(self._httpd.server_address[1])
        logger.info(
            "subcortex Streamable HTTP MCP server listening on http://%s:%d/mcp",
            self.host,
            bound_port,
        )
        logger.info(
            "Analytics dashboard available at http://%s:%d/dashboard",
            self.host,
            bound_port,
        )
        if self.service.config.metrics_enabled:
            logger.info(
                "Prometheus metrics available at http://%s:%d/metrics",
                self.host,
                bound_port,
            )
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
