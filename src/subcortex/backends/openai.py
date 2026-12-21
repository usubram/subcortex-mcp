"""OpenAI-compatible HTTP/SSE streaming backend (vLLM, llama.cpp, MLX, LM Studio, etc.)."""

from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
import urllib.request
from typing import Any

from subcortex.backends.base import (
    InferenceBackend,
    estimate_prompt_tokens,
    estimate_tokens_from_text,
    http_json_request,
)
from subcortex.models import (
    BackendConnectionError,
    BackendError,
    BackendTimeoutError,
    InferenceRequest,
    InferenceResult,
    LoadedModelInfo,
    ModelInfo,
    ModelNotFoundError,
)


def _normalize_openai_v1_base(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/v1"):
        return clean
    return f"{clean}/v1"


class OpenAICompatibleBackend(InferenceBackend):
    """Baseline OpenAI-compatible HTTP backend with internal SSE streaming telemetry."""

    backend_type = "openai"

    def __init__(self, base_url: str, *, api_key: str = "", timeout_seconds: float = 120.0) -> None:
        super().__init__(base_url, api_key=api_key, timeout_seconds=timeout_seconds)
        self.v1_base = _normalize_openai_v1_base(base_url)

    def list_models(self) -> list[ModelInfo]:
        _, data = http_json_request(
            f"{self.v1_base}/models",
            headers=self._auth_headers(),
            timeout=min(self.timeout_seconds, 15.0),
        )
        raw_models = data.get("data", []) if isinstance(data, dict) else []
        models: list[ModelInfo] = []
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            model_id = str(entry.get("id", "")).strip()
            if not model_id:
                continue

            # Extract optional metadata exposed by vLLM, llama.cpp, LM Studio, etc.
            meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
            ctx = (
                entry.get("max_model_len")
                or entry.get("context_length")
                or entry.get("max_context_length")
                or meta.get("n_ctx_train")
            )
            param_size = entry.get("parameter_size") or meta.get("n_params")
            if isinstance(param_size, int):
                param_size = f"{param_size / 1e9:.1f}B" if param_size >= 1e9 else str(param_size)
            quant = entry.get("quantization") or entry.get("quantization_level")
            state_raw = entry.get("state")
            loaded = False
            state = "unknown"
            if isinstance(state_raw, str):
                lowered = state_raw.lower()
                if lowered in {"loaded", "warm", "ready"}:
                    loaded = True
                    state = "warm"
                elif lowered in {"not-loaded", "unloaded", "cold"}:
                    loaded = False
                    state = "cold"
            elif entry.get("owned_by") in {"vllm", "llamacpp"}:
                # vLLM and single-model llama.cpp servers keep advertised models loaded in memory.
                loaded = True
                state = "warm"

            ctx_int = int(ctx) if isinstance(ctx, (int, float)) and ctx > 0 else None
            models.append(
                ModelInfo(
                    name=model_id,
                    parameter_size=str(param_size) if param_size is not None else None,
                    quantization=str(quant) if quant is not None else None,
                    context_window=ctx_int,
                    trained_context_length=ctx_int,
                    effective_context_length=ctx_int,
                    effective_context_source="api" if ctx_int is not None else None,
                    owned_by=str(entry.get("owned_by")) if entry.get("owned_by") else None,
                    loaded=loaded,
                    state=state,
                )
            )
        return models

    def get_loaded_models(self) -> dict[str, LoadedModelInfo]:
        loaded: dict[str, LoadedModelInfo] = {}
        try:
            for model in self.list_models():
                if model.loaded:
                    loaded[model.name] = LoadedModelInfo(
                        name=model.name,
                        context_length=model.context_window,
                    )
        except BackendError:
            pass
        return loaded

    def _build_payload(
        self,
        request: InferenceRequest,
        *,
        include_stream_options: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "stream": True,
        }
        if include_stream_options:
            payload["stream_options"] = {"include_usage": True}
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        if isinstance(request.output_format, str) and request.output_format.strip().lower() == "json":
            payload["response_format"] = {"type": "json_object"}
        elif isinstance(request.output_format, dict):
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "subcortex_output",
                    "strict": True,
                    "schema": request.output_format,
                },
            }
        return payload

    def chat_stream(self, request: InferenceRequest) -> InferenceResult:
        try:
            return self._execute_stream(request, include_stream_options=True)
        except BackendError as exc:
            # Some OpenAI-compatible servers reject `stream_options` with 400/422.
            msg = str(exc)
            if "HTTP 400" in msg or "HTTP 422" in msg:
                return self._execute_stream(request, include_stream_options=False)
            raise

    def _execute_stream(
        self,
        request: InferenceRequest,
        *,
        include_stream_options: bool,
    ) -> InferenceResult:
        url = f"{self.v1_base}/chat/completions"
        payload = self._build_payload(request, include_stream_options=include_stream_options)
        headers = self._auth_headers()
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "text/event-stream, application/json"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        t_start = time.perf_counter()
        t_first_token: float | None = None
        content_parts: list[str] = []
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        finish_reason: str | None = None
        resolved_model = request.model

        try:
            with urllib.request.urlopen(req, timeout=request.timeout_seconds) as resp:
                content_type = (resp.headers.get("Content-Type") or "").lower()
                if "application/json" in content_type and "text/event-stream" not in content_type:
                    # Backend ignored stream=true and returned a single JSON payload
                    raw = resp.read().decode("utf-8", errors="replace")
                    t_end = time.perf_counter()
                    data = json.loads(raw)
                    t_first_token = t_end
                    resolved_model = str(data.get("model") or request.model)
                    choices = data.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        msg_obj = choices[0].get("message") or {}
                        content_parts.append(str(msg_obj.get("content") or ""))
                        finish_reason = choices[0].get("finish_reason")
                    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                    if isinstance(usage.get("prompt_tokens"), int):
                        prompt_tokens = usage["prompt_tokens"]
                    if isinstance(usage.get("completion_tokens"), int):
                        completion_tokens = usage["completion_tokens"]
                else:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or line.startswith(":"):
                            continue
                        if line.startswith("data:"):
                            data_str = line[5:].strip()
                        else:
                            # Tolerate non-SSE JSON lines if a backend emits raw JSON
                            data_str = line
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk, dict):
                            continue
                        if "error" in chunk and chunk["error"]:
                            err = chunk["error"]
                            err_msg = err.get("message") if isinstance(err, dict) else str(err)
                            raise BackendError(f"Inference stream error: {err_msg}")

                        if chunk.get("model"):
                            resolved_model = str(chunk["model"])

                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            if isinstance(usage.get("prompt_tokens"), int):
                                prompt_tokens = usage["prompt_tokens"]
                            if isinstance(usage.get("completion_tokens"), int):
                                completion_tokens = usage["completion_tokens"]

                        choices = chunk.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            c0 = choices[0]
                            if c0.get("finish_reason"):
                                finish_reason = str(c0["finish_reason"])
                            delta = c0.get("delta")
                            if isinstance(delta, dict):
                                piece = delta.get("content")
                                reasoning = delta.get("reasoning_content")
                                if (piece or reasoning) and t_first_token is None:
                                    t_first_token = time.perf_counter()
                                if isinstance(piece, str) and piece:
                                    content_parts.append(piece)
                    t_end = time.perf_counter()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            finally:
                exc.close()
            if exc.code == 404 or "model_not_found" in err_body.lower():
                raise ModelNotFoundError(
                    f"Model '{request.model}' not found ({exc.code}): {err_body or exc.reason}"
                ) from exc
            raise BackendError(f"HTTP {exc.code} from {url}: {err_body or exc.reason}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise BackendTimeoutError(
                f"Local inference timed out after {request.timeout_seconds}s"
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise BackendTimeoutError(
                    f"Local inference timed out after {request.timeout_seconds}s"
                ) from exc
            raise BackendConnectionError(f"Failed to connect to {url}: {exc.reason}") from exc
        except http.client.HTTPException as exc:
            raise BackendError(f"HTTP protocol error during streaming: {exc}") from exc

        full_text = "".join(content_parts)
        tokens_estimated = False
        if prompt_tokens is None:
            prompt_tokens = estimate_prompt_tokens(request.messages)
            tokens_estimated = True
        if completion_tokens is None:
            completion_tokens = estimate_tokens_from_text(full_text)
            tokens_estimated = True

        total_latency_ms = max(0.0, (t_end - t_start) * 1000.0)
        ttft_ms = (
            max(0.0, (t_first_token - t_start) * 1000.0)
            if t_first_token is not None
            else total_latency_ms
        )

        tokens_per_sec: float | None = None
        if completion_tokens > 0:
            gen_seconds = (
                (t_end - t_first_token)
                if (t_first_token is not None and (t_end - t_first_token) > 0.001)
                else max(t_end - t_start, 0.001)
            )
            tokens_per_sec = completion_tokens / gen_seconds

        return InferenceResult(
            content=full_text,
            model=resolved_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tokens_estimated=tokens_estimated,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            tokens_per_sec=tokens_per_sec,
            load_duration_ms=None,
            cold_start=False,
            finish_reason=finish_reason,
        )
