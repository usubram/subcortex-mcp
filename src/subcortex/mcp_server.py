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

from subcortex import __version__
from subcortex.dashboard import handle_dashboard_get
from subcortex.metrics import StandaloneMetricsServer, render_prometheus_metrics
from subcortex.models import SKIP_REASON_CODES, SubcortexError
from subcortex.service import SubcortexService

logger = logging.getLogger("subcortex.mcp")

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"

SERVER_INSTRUCTIONS = (
    "subcortex provides generic local LLM delegation with pass-by-reference file reading and honest ROI telemetry. "
    "Call `get_local_capabilities` first to inspect available local models, `effective_context_length` vs "
    "`trained_context_length`, GPU offload %, warm vs cold status, and observed tokens/sec. Prefer already-warm models. "
    "Use `run_local_llm` for routine or high-volume subtasks (pre-edit file scouting, log/test triage, boilerplate or "
    "unit-test drafts, post-edit diff review, structured extraction), passing `file_paths` (or `path:start-end` slices) "
    "so subcortex reads files directly from disk instead of bloating cloud context. Always pass a tight `max_tokens` "
    "budget (server defaults to 1024 when omitted) and a short `task_tag`. If a pre-flight `context_overflow` error is "
    "returned, use its per-file token breakdown to retry with narrower line slices. For multi-step tasks where you "
    "intentionally keep candidate subtasks in the cloud, call `record_delegation_skip` at most once per task. "
    "`get_file_outline` lists a file's symbols with line ranges without calling any model; slices passed to "
    "`run_local_llm` are widened to whole functions unless `snap_to_symbols` is false."
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_local_capabilities",
        "description": (
            "Query the configured local LLM backend and host hardware. Returns available models "
            "(name, parameter size, quantization, context window), GPU/VRAM state, warm vs cold "
            "memory status, rolling observed tokens/sec and TTFT from local telemetry, and "
            "sandboxed allowed directories for pass-by-reference file reading."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "run_local_llm",
        "description": (
            "Delegate a generic subtask to a local LLM. Supports pass-by-reference `file_paths` "
            "(plain paths, path:start-end line ranges, globs, or {path, start_line, end_line}/{glob} "
            "objects) read directly from disk inside allowed directories to avoid cloud context bloat. "
            "Streams internally to measure TTFT and tokens/sec and logs ROI telemetry."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["instruction"],
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "The prompt or task for the local LLM to execute.",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional system instructions for the local LLM.",
                },
                "model": {
                    "type": "string",
                    "description": (
                        "Optional target local model name. Defaults to SUBCORTEX_DEFAULT_MODEL "
                        "or the best warm model currently loaded in memory."
                    ),
                },
                "file_paths": {
                    "type": "array",
                    "description": (
                        "Optional local file paths (or globs / line ranges) read directly from disk "
                        "by subcortex and injected into the local LLM prompt."
                    ),
                    "items": {
                        "oneOf": [
                            {
                                "type": "string",
                                "description": "File path, 'path:start-end' line range, or glob pattern.",
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string"},
                                    "glob": {"type": "string"},
                                    "start_line": {"type": "integer", "minimum": 1},
                                    "end_line": {"type": "integer", "minimum": 1},
                                    "max_files": {"type": "integer", "minimum": 1},
                                },
                                "additionalProperties": False,
                            },
                        ]
                    },
                },
                "output_format": {
                    "description": (
                        "Optional formatting constraint: 'json', a JSON Schema object for structured "
                        "output, or a plain-text format instruction (e.g. 'markdown table')."
                    ),
                    "oneOf": [
                        {"type": "string"},
                        {"type": "object"},
                    ],
                },
                "task_tag": {
                    "type": "string",
                    "description": (
                        "Optional short freeform workload label for analytics grouping "
                        "(e.g. 'log_triage', 'boilerplate', 'extraction')."
                    ),
                },
                "temperature": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 2.0,
                    "description": "Optional sampling temperature.",
                },
                "max_tokens": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        "Optional maximum completion tokens. Defaults to server SUBCORTEX_DEFAULT_MAX_TOKENS "
                        "(1024) when omitted and is capped at SUBCORTEX_MAX_OUTPUT_TOKENS (4096)."
                    ),
                },
                "include_line_numbers": {
                    "type": "boolean",
                    "default": True,
                    "description": (
                        "Prefix injected file_paths lines with 1-based file line numbers (default true) "
                        "so local models cite accurate line ranges. Set false for raw text/config transforms."
                    ),
                },
                "snap_to_symbols": {
                    "type": "boolean",
                    "default": True,
                    "description": (
                        "Widen `path:start-end` slices that cut through a function or method so the "
                        "whole definition is sent (default true; capped at 400 lines). A warning names "
                        "each widened slice."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_file_outline",
        "description": (
            "Classes, functions, methods and types in each file with their line ranges, from a "
            "deterministic parser (tree-sitter when installed, else Python's ast). No model is called "
            "and nothing leaves the machine. Use it to choose `path:start-end` slices for "
            "run_local_llm or for your own reads. A `path:start-end` entry lists only symbols "
            "overlapping that range."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_paths": {
                    "type": "array",
                    "description": "Files, globs or `path:start-end` slices, as for run_local_llm.",
                    "items": {"oneOf": [{"type": "string"}, {"type": "object"}]},
                    "minItems": 1,
                }
            },
            "required": ["file_paths"],
            "additionalProperties": False,
        },
    },
    {
        "name": "record_delegation_skip",
        "description": (
            "Lightweight (<1ms) telemetry tool recording why a candidate coding subtask was intentionally "
            "kept in the cloud instead of delegated to a local LLM. Call at most once per completed multi-step "
            "user task when delegation was skipped."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["reason_code"],
            "properties": {
                "reason_code": {
                    "type": "string",
                    "enum": list(SKIP_REASON_CODES),
                    "description": "Primary structured reason delegation was skipped.",
                },
                "task_tag": {
                    "type": "string",
                    "description": "Optional workload label (e.g. 'scout', 'test_draft', 'diff_review').",
                },
                "candidate_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of files considered for local delegation.",
                },
                "note": {
                    "type": "string",
                    "description": "Optional brief freeform explanation (<=500 chars).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_local_llm_stats",
        "description": (
            "Return local LLM delegation telemetry and ROI analytics (tokens processed locally, "
            "bytes read locally vs returned to cloud, estimated frontier cloud cost avoided, "
            "TTFT/latency/tokens-per-sec, errors, timeouts, and rework signals) broken down by "
            "model and task_tag."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "period": {
                    "type": "string",
                    "enum": ["session", "daily", "weekly", "all"],
                    "default": "session",
                    "description": "Aggregation window: session, daily (24h), weekly (7d), or all.",
                },
                "model": {
                    "type": "string",
                    "description": "Optional filter by local model name.",
                },
                "task_tag": {
                    "type": "string",
                    "description": "Optional filter by task_tag.",
                },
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
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                },
                "serverInfo": {
                    "name": "subcortex",
                    "version": __version__,
                },
                "instructions": SERVER_INSTRUCTIONS,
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
                if tool_name == "record_delegation_skip" and not result.get("isError"):
                    try:
                        skip_id = int(json.loads(result["content"][0]["text"]).get("id"))
                    except (KeyError, IndexError, TypeError, ValueError):
                        skip_id = None
                self.service.record_tool_io(
                    tool_name=tool_name,
                    status="error" if result.get("isError") else "ok",
                    accepted_at=accepted_at,
                    returned_at=accepted_at + blocked,
                    blocked_seconds=blocked,
                    args_bytes=args_bytes,
                    result_bytes=result_bytes,
                    call_id=self.service.last_call_id if tool_name == "run_local_llm" else None,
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
            if tool_name == "get_local_capabilities":
                payload = self.service.get_local_capabilities()
                meta = {
                    "reachable": payload.get("backend", {}).get("reachable"),
                    "models_count": len(payload.get("models") or []),
                }
            elif tool_name == "run_local_llm":
                payload = self.service.run_local_llm(
                    instruction=arguments.get("instruction", ""),
                    system_prompt=arguments.get("system_prompt"),
                    model=arguments.get("model"),
                    file_paths=arguments.get("file_paths"),
                    output_format=arguments.get("output_format"),
                    task_tag=arguments.get("task_tag"),
                    temperature=arguments.get("temperature"),
                    max_tokens=arguments.get("max_tokens"),
                    include_line_numbers=arguments.get("include_line_numbers", True),
                    snap_to_symbols=arguments.get("snap_to_symbols", True) is not False,
                )
                meta = {
                    "model": payload.get("model"),
                    "task_tag": payload.get("task_tag"),
                }
            elif tool_name == "get_file_outline":
                payload = self.service.get_file_outline(file_paths=arguments.get("file_paths"))
                meta = {"files": len(payload.get("files") or [])}
            elif tool_name == "record_delegation_skip":
                payload = self.service.record_delegation_skip(
                    reason_code=arguments.get("reason_code", ""),
                    task_tag=arguments.get("task_tag"),
                    candidate_files=arguments.get("candidate_files"),
                    note=arguments.get("note"),
                )
                meta = {
                    "reason_code": payload.get("reason_code"),
                    "task_tag": payload.get("task_tag"),
                }
            elif tool_name == "get_local_llm_stats":
                period = str(arguments.get("period") or "session")
                payload = self.service.get_local_llm_stats(
                    period=period,
                    model=arguments.get("model"),
                    task_tag=arguments.get("task_tag"),
                )
                meta = {"period": period}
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
                            "text": json.dumps(payload, indent=2, ensure_ascii=False),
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
            data = self.service.get_local_capabilities()
        elif uri == "subcortex://stats/session":
            data = self.service.get_local_llm_stats(period="session")
        elif uri == "subcortex://stats/daily":
            data = self.service.get_local_llm_stats(period="daily")
        elif uri == "subcortex://stats/weekly":
            data = self.service.get_local_llm_stats(period="weekly")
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
