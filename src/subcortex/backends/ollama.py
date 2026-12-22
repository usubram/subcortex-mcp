"""Native Ollama backend utilizing /api/tags, /api/ps, /api/show, and streaming /api/chat."""

from __future__ import annotations

import http.client
import json
import socket
import threading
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


def _strip_v1_suffix(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/v1"):
        return clean[:-3].rstrip("/")
    return clean


def _extract_trained_context_length(show_payload: dict[str, Any]) -> int | None:
    model_info = show_payload.get("model_info")
    if isinstance(model_info, dict):
        for key, value in model_info.items():
            if key.endswith(".context_length") or key == "context_length":
                if isinstance(value, (int, float)) and value > 0:
                    return int(value)
    return None


def _extract_modelfile_num_ctx(show_payload: dict[str, Any]) -> int | None:
    parameters = show_payload.get("parameters")
    if isinstance(parameters, str):
        for line in parameters.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == "num_ctx":
                try:
                    val = int(parts[1])
                    if val > 0:
                        return val
                except ValueError:
                    pass
    return None


def _extract_context_length(show_payload: dict[str, Any]) -> int | None:
    return _extract_modelfile_num_ctx(show_payload) or _extract_trained_context_length(show_payload)


def estimate_ollama_vram_tier_context(vram_total_mb: int | None) -> int | None:
    """Estimate Ollama's default runtime context length based on total GPU VRAM."""
    if vram_total_mb is None or vram_total_mb <= 0:
        return None
    if vram_total_mb < 24 * 1024:
        return 4096
    if vram_total_mb < 48 * 1024:
        return 32768
    return 262144


# Ollama's smallest documented default context (GPUs under 24 GiB). Used when nothing tells us
# what the runtime can hold, so an unknown server is never asked for its model's trained maximum.
UNKNOWN_RUNTIME_CONTEXT_FLOOR = 4096


def _match_loaded_model(
    model_name: str, loaded_map: dict[str, LoadedModelInfo]
) -> LoadedModelInfo | None:
    if model_name in loaded_map:
        return loaded_map[model_name]
    if ":" not in model_name and f"{model_name}:latest" in loaded_map:
        return loaded_map[f"{model_name}:latest"]
    if model_name.endswith(":latest"):
        bare = model_name[: -len(":latest")]
        if bare in loaded_map:
            return loaded_map[bare]
    return None


class OllamaBackend(InferenceBackend):
    """Native Ollama API backend with warm/cold detection, quantization, and context metadata."""

    backend_type = "ollama"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        timeout_seconds: float = 120.0,
        default_num_ctx: int | None = None,
    ) -> None:
        normalized = _strip_v1_suffix(base_url)
        super().__init__(normalized, api_key=api_key, timeout_seconds=timeout_seconds)
        self.default_num_ctx = default_num_ctx if (default_num_ctx and default_num_ctx > 0) else None
        self._show_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._cache_lock = threading.Lock()

    def supports_warm_state(self) -> bool:
        return True

    def get_loaded_models(self) -> dict[str, LoadedModelInfo]:
        _, data = http_json_request(
            f"{self.base_url}/api/ps",
            headers=self._auth_headers(),
            timeout=min(self.timeout_seconds, 10.0),
        )
        models = data.get("models", []) if isinstance(data, dict) else []
        loaded: dict[str, LoadedModelInfo] = {}
        for item in models:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("model") or "").strip()
            if not name:
                continue
            info = LoadedModelInfo(
                name=name,
                size_bytes=int(item["size"]) if isinstance(item.get("size"), int) else None,
                size_vram_bytes=int(item["size_vram"])
                if isinstance(item.get("size_vram"), int)
                else None,
                context_length=int(item["context_length"])
                if isinstance(item.get("context_length"), int)
                else None,
                expires_at=str(item["expires_at"]) if item.get("expires_at") else None,
                digest=str(item["digest"]) if item.get("digest") else None,
            )
            loaded[name] = info
        return loaded

    def _get_show_metadata(self, model_name: str, digest: str) -> dict[str, Any]:
        cache_key = (model_name, digest)
        with self._cache_lock:
            cached = self._show_cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            _, data = http_json_request(
                f"{self.base_url}/api/show",
                method="POST",
                payload={"name": model_name},
                headers=self._auth_headers(),
                timeout=min(self.timeout_seconds, 8.0),
            )
            if isinstance(data, dict):
                with self._cache_lock:
                    self._show_cache[cache_key] = data
                return data
        except BackendError:
            pass
        return {}

    def _compute_context_window(
        self,
        *,
        loaded_info: LoadedModelInfo | None,
        show_data: dict[str, Any],
        vram_total_mb: int | None = None,
    ) -> tuple[int | None, int | None, str | None]:
        """Return (trained_context_length, effective_context_length, source).

        The effective length is also the `num_ctx` sent with every chat request, so the
        pre-flight budget and the runtime window are the same number by construction.
        Order: an explicit configuration wins (it is sent, so Ollama loads at that size); else
        the live window of an already-loaded model (sending it causes no reload); else the
        Modelfile; else Ollama's VRAM-tier default; else a conservative floor. The trained
        maximum is never sent as a guess, because an unknown server may not hold it.
        """
        trained_ctx = _extract_trained_context_length(show_data)
        modelfile_ctx = _extract_modelfile_num_ctx(show_data)

        def capped(value: int) -> int:
            return min(value, trained_ctx) if trained_ctx else value

        if self.default_num_ctx:
            eff = capped(self.default_num_ctx)
            return trained_ctx or eff, eff, "configured"
        if loaded_info and loaded_info.context_length:
            return trained_ctx or loaded_info.context_length, loaded_info.context_length, "live_ps"
        if modelfile_ctx:
            eff = capped(modelfile_ctx)
            return trained_ctx or eff, eff, "modelfile"
        vram_tier = estimate_ollama_vram_tier_context(vram_total_mb)
        if vram_tier is not None:
            eff = capped(vram_tier)
            return trained_ctx or eff, eff, "vram_estimate"
        eff = capped(UNKNOWN_RUNTIME_CONTEXT_FLOOR)
        return trained_ctx or eff, eff, "unknown_runtime_floor"

    def resolve_effective_context(
        self,
        model_name: str,
        *,
        vram_total_mb: int | None = None,
    ) -> tuple[int | None, str | None]:
        """Resolve the context window to budget against and send as `num_ctx`."""
        loaded_info: LoadedModelInfo | None = None
        try:
            loaded_map = self.get_loaded_models()
            loaded_info = _match_loaded_model(model_name, loaded_map)
        except BackendError:
            loaded_info = None

        if not self.default_num_ctx and loaded_info and loaded_info.context_length:
            return loaded_info.context_length, "live_ps"

        digest = loaded_info.digest if (loaded_info and loaded_info.digest) else ""
        show_data = self._get_show_metadata(model_name, digest)
        _, eff_ctx, source = self._compute_context_window(
            loaded_info=loaded_info,
            show_data=show_data,
            vram_total_mb=vram_total_mb,
        )
        return eff_ctx, source

    def list_models(self, *, vram_total_mb: int | None = None) -> list[ModelInfo]:
        _, tags_data = http_json_request(
            f"{self.base_url}/api/tags",
            headers=self._auth_headers(),
            timeout=min(self.timeout_seconds, 15.0),
        )
        try:
            loaded_map = self.get_loaded_models()
        except BackendError:
            loaded_map = {}

        raw_models = tags_data.get("models", []) if isinstance(tags_data, dict) else []
        models: list[ModelInfo] = []
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or entry.get("model") or "").strip()
            if not name:
                continue
            digest = str(entry.get("digest") or "")
            details = entry.get("details") if isinstance(entry.get("details"), dict) else {}

            loaded_info = _match_loaded_model(name, loaded_map)

            show_data = self._get_show_metadata(name, digest)
            trained_ctx, effective_ctx, ctx_source = self._compute_context_window(
                loaded_info=loaded_info,
                show_data=show_data,
                vram_total_mb=vram_total_mb,
            )

            loaded_size = loaded_info.size_bytes if loaded_info else None
            vram_bytes = loaded_info.size_vram_bytes if loaded_info else None
            gpu_offload_pct: float | None = None
            if loaded_size and loaded_size > 0 and vram_bytes is not None:
                gpu_offload_pct = min(100.0, max(0.0, (vram_bytes / loaded_size) * 100.0))

            models.append(
                ModelInfo(
                    name=name,
                    parameter_size=str(details["parameter_size"])
                    if details.get("parameter_size")
                    else None,
                    quantization=str(details["quantization_level"])
                    if details.get("quantization_level")
                    else None,
                    context_window=effective_ctx,
                    trained_context_length=trained_ctx,
                    effective_context_length=effective_ctx,
                    effective_context_source=ctx_source,
                    family=str(details["family"]) if details.get("family") else None,
                    format=str(details["format"]) if details.get("format") else None,
                    size_bytes=int(entry["size"]) if isinstance(entry.get("size"), int) else None,
                    digest=digest or None,
                    loaded=loaded_info is not None,
                    state="warm" if loaded_info is not None else "cold",
                    vram_bytes=vram_bytes,
                    loaded_size_bytes=loaded_size,
                    gpu_offload_pct=gpu_offload_pct,
                    expires_at=loaded_info.expires_at if loaded_info else None,
                )
            )
        return models

    def chat_stream(self, request: InferenceRequest) -> InferenceResult:
        # Check warm state before invoking so we can flag cold starts accurately.
        was_warm = False
        loaded_digest = ""
        try:
            loaded = self.get_loaded_models()
            matched = _match_loaded_model(request.model, loaded)
            if matched is not None:
                was_warm = True
                loaded_digest = matched.digest or ""
        except BackendError:
            pass

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "stream": True,
        }
        show_data = self._get_show_metadata(request.model, loaded_digest)
        caps = show_data.get("capabilities")
        if isinstance(caps, list) and "thinking" in caps:
            # Subcortex budgets num_predict tightly for structured JSON/concise replies and
            # discards thinking tokens; disable thinking so hybrid models don't starve content.
            payload["think"] = False
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.seed is not None:
            options["seed"] = request.seed
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.num_ctx is not None and request.num_ctx > 0:
            # Set the window explicitly on every request. Without it Ollama uses a VRAM-based
            # default (4k under 24 GiB) and trims oversized prompts from the front, silently.
            options["num_ctx"] = int(request.num_ctx)
        if options:
            payload["options"] = options

        if isinstance(request.output_format, str) and request.output_format.strip().lower() == "json":
            payload["format"] = "json"
        elif isinstance(request.output_format, dict):
            payload["format"] = request.output_format

        if request.keep_alive:
            payload["keep_alive"] = request.keep_alive

        url = f"{self.base_url}/api/chat"
        headers = self._auth_headers()
        headers["Content-Type"] = "application/json"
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
        load_duration_ns: int | None = None
        eval_duration_ns: int | None = None
        finish_reason: str | None = None
        resolved_model = request.model

        try:
            with urllib.request.urlopen(req, timeout=request.timeout_seconds) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("error"):
                        err_msg = str(chunk["error"])
                        if "not found" in err_msg.lower():
                            raise ModelNotFoundError(f"Ollama model error: {err_msg}")
                        raise BackendError(f"Ollama inference error: {err_msg}")

                    if chunk.get("model"):
                        resolved_model = str(chunk["model"])

                    msg = chunk.get("message")
                    if isinstance(msg, dict):
                        piece = msg.get("content")
                        thinking = msg.get("thinking")
                        if (piece or thinking) and t_first_token is None:
                            t_first_token = time.perf_counter()
                        if isinstance(piece, str) and piece:
                            content_parts.append(piece)

                    if chunk.get("done"):
                        if isinstance(chunk.get("prompt_eval_count"), int):
                            prompt_tokens = chunk["prompt_eval_count"]
                        if isinstance(chunk.get("eval_count"), int):
                            completion_tokens = chunk["eval_count"]
                        if isinstance(chunk.get("load_duration"), int):
                            load_duration_ns = chunk["load_duration"]
                        if isinstance(chunk.get("eval_duration"), int):
                            eval_duration_ns = chunk["eval_duration"]
                        if chunk.get("done_reason"):
                            finish_reason = str(chunk["done_reason"])
                        break
            t_end = time.perf_counter()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            finally:
                exc.close()
            if exc.code == 404 or "not found" in err_body.lower():
                raise ModelNotFoundError(
                    f"Ollama model '{request.model}' not found ({exc.code}): {err_body or exc.reason}"
                ) from exc
            raise BackendError(f"HTTP {exc.code} from {url}: {err_body or exc.reason}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise BackendTimeoutError(
                f"Ollama inference timed out after {request.timeout_seconds}s"
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise BackendTimeoutError(
                    f"Ollama inference timed out after {request.timeout_seconds}s"
                ) from exc
            raise BackendConnectionError(f"Failed to connect to Ollama at {url}: {exc.reason}") from exc
        except http.client.HTTPException as exc:
            raise BackendError(f"HTTP protocol error during Ollama streaming: {exc}") from exc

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
        load_duration_ms = (
            load_duration_ns / 1_000_000.0 if load_duration_ns is not None else None
        )

        # Cold start if model was not warm before the call or load_duration exceeded 250ms.
        cold_start = (not was_warm) or (load_duration_ms is not None and load_duration_ms >= 250.0)

        tokens_per_sec: float | None = None
        if completion_tokens > 0:
            if eval_duration_ns is not None and eval_duration_ns > 0:
                tokens_per_sec = completion_tokens / (eval_duration_ns / 1_000_000_000.0)
            else:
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
            load_duration_ms=load_duration_ms,
            cold_start=cold_start,
            finish_reason=finish_reason,
        )
