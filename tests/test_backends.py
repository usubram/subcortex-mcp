"""Integration tests for Ollama and OpenAI-compatible backends with mock streaming HTTP servers."""

from __future__ import annotations

import http.server
import json
import threading
import time
import unittest
from typing import Any

from subcortex.backends import OllamaBackend, OpenAICompatibleBackend, detect_backend_type
from subcortex.models import InferenceRequest


class _MockOllamaServer:
    def __init__(self) -> None:
        self.last_chat_payload: dict[str, Any] = {}
        self.warm_models: list[str] = ["qwen2.5-coder:7b"]
        self.show_capabilities: list[str] | None = None
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/tags":
                    body = json.dumps(
                        {
                            "models": [
                                {
                                    "name": "qwen2.5-coder:7b",
                                    "digest": "abc123",
                                    "size": 4_500_000_000,
                                    "details": {
                                        "format": "gguf",
                                        "family": "qwen2",
                                        "parameter_size": "7.6B",
                                        "quantization_level": "Q4_K_M",
                                    },
                                },
                                {
                                    "name": "llama3.1:8b",
                                    "digest": "def456",
                                    "size": 4_900_000_000,
                                    "details": {
                                        "format": "gguf",
                                        "family": "llama",
                                        "parameter_size": "8.0B",
                                        "quantization_level": "Q4_0",
                                    },
                                },
                            ]
                        }
                    ).encode("utf-8")
                    self._send_json(200, body)
                elif self.path == "/api/ps":
                    models_ps = [
                        {
                            "name": name,
                            "size": 4_500_000_000,
                            "size_vram": 4_500_000_000,
                            "context_length": 32768,
                            "expires_at": "2026-12-14T23:00:00Z",
                            "digest": "abc123",
                        }
                        for name in parent.warm_models
                    ]
                    self._send_json(200, json.dumps({"models": models_ps}).encode("utf-8"))
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/api/show":
                    show_body: dict[str, Any] = {"model_info": {"qwen2.context_length": 32768}}
                    if parent.show_capabilities is not None:
                        show_body["capabilities"] = parent.show_capabilities
                    self._send_json(200, json.dumps(show_body).encode("utf-8"))
                elif self.path == "/api/chat":
                    parent.last_chat_payload = payload
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.end_headers()
                    chunks = [
                        {"model": payload["model"], "message": {"role": "assistant", "content": "Hello "}, "done": False},
                        {"model": payload["model"], "message": {"role": "assistant", "content": "world!"}, "done": False},
                        {
                            "model": payload["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "done_reason": "stop",
                            "prompt_eval_count": 120,
                            "eval_count": 25,
                            "load_duration": 15_000_000,  # 15ms (warm)
                            "eval_duration": 500_000_000,  # 0.5s -> 50 tok/s
                        },
                    ]
                    for ch in chunks:
                        self.wfile.write((json.dumps(ch) + "\n").encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.005)
                else:
                    self.send_response(404)
                    self.end_headers()

            def _send_json(self, code: int, body: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class _MockOpenAIServer:
    def __init__(self, *, reject_stream_options: bool = False) -> None:
        self.reject_stream_options = reject_stream_options
        self.last_auth: str | None = None
        self.last_payload: dict[str, Any] = {}
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parent.last_auth = self.headers.get("Authorization")
                if self.path == "/v1/models":
                    body = json.dumps(
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": "Qwen/Qwen2.5-Coder-14B-Instruct",
                                    "owned_by": "vllm",
                                    "max_model_len": 65536,
                                }
                            ],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                parent.last_auth = self.headers.get("Authorization")
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if parent.reject_stream_options and "stream_options" in payload:
                    body = b'{"error": "unknown field stream_options"}'
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                parent.last_payload = payload
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    {
                        "model": payload["model"],
                        "choices": [{"index": 0, "delta": {"content": '{"ok": '}, "finish_reason": None}],
                    },
                    {
                        "model": payload["model"],
                        "choices": [{"index": 0, "delta": {"content": "true}"}, "finish_reason": "stop"}],
                    },
                ]
                if not parent.reject_stream_options:
                    events.append(
                        {
                            "model": payload["model"],
                            "choices": [],
                            "usage": {"prompt_tokens": 200, "completion_tokens": 12},
                        }
                    )
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.005)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class BackendTests(unittest.TestCase):
    def test_ollama_discovery_and_streaming(self) -> None:
        srv = _MockOllamaServer()
        try:
            self.assertEqual(detect_backend_type(srv.url), "ollama")
            backend = OllamaBackend(srv.url)
            models = backend.list_models()
            self.assertEqual(len(models), 2)
            warm = next(m for m in models if m.name == "qwen2.5-coder:7b")
            cold = next(m for m in models if m.name == "llama3.1:8b")
            self.assertTrue(warm.loaded)
            self.assertEqual(warm.state, "warm")
            self.assertEqual(warm.quantization, "Q4_K_M")
            self.assertEqual(warm.context_window, 32768)
            self.assertFalse(cold.loaded)
            self.assertEqual(cold.state, "cold")

            schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
            res = backend.chat_stream(
                InferenceRequest(
                    model="qwen2.5-coder:7b",
                    messages=[{"role": "user", "content": "Say hello"}],
                    output_format=schema,
                    temperature=0.1,
                    max_tokens=64,
                )
            )
            self.assertEqual(res.content, "Hello world!")
            self.assertEqual(res.prompt_tokens, 120)
            self.assertEqual(res.completion_tokens, 25)
            self.assertFalse(res.tokens_estimated)
            self.assertFalse(res.cold_start)
            self.assertAlmostEqual(res.tokens_per_sec or 0.0, 50.0, places=1)
            self.assertEqual(srv.last_chat_payload["format"], schema)

            # Cold model triggers cold_start=True
            res_cold = backend.chat_stream(
                InferenceRequest(
                    model="llama3.1:8b",
                    messages=[{"role": "user", "content": "Cold call"}],
                )
            )
            self.assertTrue(res_cold.cold_start)
            # No window on the request: nothing to send.
            self.assertNotIn("num_ctx", srv.last_chat_payload.get("options", {}))

            # A window on the request is always sent as options.num_ctx.
            backend.chat_stream(
                InferenceRequest(
                    model="llama3.1:8b",
                    messages=[{"role": "user", "content": "Sized call"}],
                    num_ctx=16384,
                )
            )
            self.assertEqual(srv.last_chat_payload["options"]["num_ctx"], 16384)
            self.assertNotIn("seed", srv.last_chat_payload["options"])

            # Pinned sampling (bench, reproducible runs) goes out as options.seed/temperature.
            backend.chat_stream(
                InferenceRequest(
                    model="llama3.1:8b",
                    messages=[{"role": "user", "content": "Seeded call"}],
                    temperature=0.0,
                    seed=42,
                )
            )
            self.assertEqual(srv.last_chat_payload["options"]["seed"], 42)
            self.assertEqual(srv.last_chat_payload["options"]["temperature"], 0.0)
        finally:
            srv.close()

    def test_ollama_effective_context_and_gpu_offload_split(self) -> None:
        from subcortex.backends.ollama import estimate_ollama_vram_tier_context

        self.assertEqual(estimate_ollama_vram_tier_context(8151), 4096)
        self.assertEqual(estimate_ollama_vram_tier_context(24576), 32768)
        self.assertEqual(estimate_ollama_vram_tier_context(49152), 262144)

        srv = _MockOllamaServer()
        try:
            # Cold model on 8 GiB GPU gets VRAM-tier estimate (4096), while warm model uses /api/ps (32768)
            backend = OllamaBackend(srv.url)
            models = backend.list_models(vram_total_mb=8151)
            warm = next(m for m in models if m.name == "qwen2.5-coder:7b")
            cold = next(m for m in models if m.name == "llama3.1:8b")

            self.assertEqual(warm.trained_context_length, 32768)
            self.assertEqual(warm.effective_context_length, 32768)
            self.assertEqual(warm.effective_context_source, "live_ps")
            self.assertEqual(warm.gpu_offload_pct, 100.0)

            self.assertEqual(cold.trained_context_length, 32768)
            self.assertEqual(cold.effective_context_length, 4096)
            self.assertEqual(cold.effective_context_source, "vram_estimate")
            self.assertIsNone(cold.gpu_offload_pct)

            # Configured default_num_ctx overrides cold VRAM estimate (capped by trained max)
            backend_cfg = OllamaBackend(srv.url, default_num_ctx=16384)
            models_cfg = backend_cfg.list_models(vram_total_mb=8151)
            cold_cfg = next(m for m in models_cfg if m.name == "llama3.1:8b")
            self.assertEqual(cold_cfg.effective_context_length, 16384)
            self.assertEqual(cold_cfg.effective_context_source, "configured")
            # Configuration also wins over a loaded model's live window: it is sent, so Ollama
            # reloads once at the configured size instead of staying at its default forever.
            warm_cfg = next(m for m in models_cfg if m.name == "qwen2.5-coder:7b")
            self.assertEqual(warm_cfg.effective_context_length, 16384)
            self.assertEqual(warm_cfg.effective_context_source, "configured")
            self.assertEqual(
                backend_cfg.resolve_effective_context("qwen2.5-coder:7b"), (16384, "configured")
            )

            # Unknown VRAM (e.g. remote server), cold model, nothing configured: never guess the
            # trained maximum; fall back to Ollama's smallest documented default.
            cold_remote = next(m for m in backend.list_models() if m.name == "llama3.1:8b")
            self.assertEqual(cold_remote.effective_context_length, 4096)
            self.assertEqual(cold_remote.effective_context_source, "unknown_runtime_floor")

            # Verify capability_tier classification across model sizes & effective contexts
            from subcortex.models import classify_capability_tier, parse_parameter_size_billions

            self.assertEqual(parse_parameter_size_billions("7.6B"), 7.6)
            self.assertEqual(parse_parameter_size_billions("800M"), 0.8)
            self.assertEqual(classify_capability_tier("7.6B", 4096), "small")
            self.assertEqual(classify_capability_tier("7.6B", 16384), "small")
            self.assertEqual(classify_capability_tier("14.8B", 16384), "medium")
            self.assertEqual(classify_capability_tier("32B", 32768), "large")
            self.assertEqual(classify_capability_tier("32B", 4096), "small")
            self.assertEqual(warm.to_dict()["capability_tier"], "small")
        finally:
            srv.close()

    def test_openai_compatible_and_stream_options_fallback(self) -> None:
        srv = _MockOpenAIServer(reject_stream_options=False)
        try:
            self.assertEqual(detect_backend_type(srv.url), "openai")
            backend = OpenAICompatibleBackend(srv.url, api_key="secret-token")
            models = backend.list_models()
            self.assertEqual(len(models), 1)
            self.assertEqual(models[0].context_window, 65536)
            self.assertTrue(models[0].loaded)
            self.assertEqual(srv.last_auth, "Bearer secret-token")

            res = backend.chat_stream(
                InferenceRequest(
                    model="Qwen/Qwen2.5-Coder-14B-Instruct",
                    messages=[{"role": "user", "content": "Return JSON"}],
                    output_format="json",
                )
            )
            self.assertEqual(res.content, '{"ok": true}')
            self.assertEqual(res.prompt_tokens, 200)
            self.assertEqual(res.completion_tokens, 12)
            self.assertFalse(res.tokens_estimated)
            self.assertEqual(srv.last_payload["response_format"], {"type": "json_object"})
        finally:
            srv.close()

        # Verify automatic fallback when backend rejects `stream_options` with HTTP 400
        srv_legacy = _MockOpenAIServer(reject_stream_options=True)
        try:
            backend_legacy = OpenAICompatibleBackend(srv_legacy.url)
            res = backend_legacy.chat_stream(
                InferenceRequest(
                    model="legacy-model",
                    messages=[{"role": "user", "content": "Hello"}],
                )
            )
            self.assertEqual(res.content, '{"ok": true}')
            self.assertTrue(res.tokens_estimated)
            self.assertGreater(res.prompt_tokens, 0)
            self.assertGreater(res.completion_tokens, 0)
        finally:
            srv_legacy.close()

    def test_ollama_disables_thinking_for_hybrid_thinking_models(self) -> None:
        srv = _MockOllamaServer()
        try:
            backend = OllamaBackend(srv.url)
            backend.chat_stream(InferenceRequest(model="qwen2.5-coder:7b", messages=[{"role": "user", "content": "hi"}]))
            self.assertNotIn("think", srv.last_chat_payload)

            srv.show_capabilities = ["completion", "tools", "thinking"]
            backend2 = OllamaBackend(srv.url)
            backend2.chat_stream(InferenceRequest(model="qwen3.5:9b", messages=[{"role": "user", "content": "hi"}]))
            self.assertIs(srv.last_chat_payload.get("think"), False)
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
