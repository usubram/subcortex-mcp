"""Abstract inference backend interface and shared HTTP helpers."""

from __future__ import annotations

import abc
import http.client
import json
import math
import socket
import urllib.error
import urllib.request
from typing import Any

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


def estimate_tokens_from_text(text: str) -> int:
    """Heuristic token estimator (~4 chars per token) when a backend omits usage counts."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4.0))


def estimate_prompt_tokens(messages: list[dict[str, str]]) -> int:
    total_chars = sum(len(m.get("content", "")) + len(m.get("role", "")) + 8 for m in messages)
    return max(1, math.ceil(total_chars / 4.0))


# Pre-flight budgeting without the model's tokenizer: assume 3 bytes per token plus a 15% margin.
# Source code tokenizes denser than prose (about 2.8-3.3 bytes per token on Qwen2.5-Coder), so
# the 4-chars-per-token estimate above undercounts code by roughly 17-30%; that is enough to
# slip a prompt past a 90% budget and into Ollama's silent front-truncation.
CONSERVATIVE_BYTES_PER_TOKEN = 3.0
CONSERVATIVE_TOKEN_MARGIN = 1.15


def conservative_prompt_tokens(messages: list[dict[str, str]]) -> int:
    """Upper-bound prompt size for the context gate; deliberately errs high."""
    total_bytes = sum(
        len(m.get("content", "").encode("utf-8")) + len(m.get("role", "")) + 8 for m in messages
    )
    return max(1, math.ceil(total_bytes / CONSERVATIVE_BYTES_PER_TOKEN * CONSERVATIVE_TOKEN_MARGIN))


def http_json_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, Any]:
    """Perform a non-streaming JSON HTTP request using Python stdlib."""
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    body: bytes | None = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(resp.status)
            raw = resp.read()
            if not raw:
                return status, {}
            return status, json.loads(raw.decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        finally:
            exc.close()
        if exc.code == 404 and "model" in err_body.lower():
            raise ModelNotFoundError(f"Model not found ({exc.code}): {err_body or exc.reason}") from exc
        raise BackendError(f"HTTP {exc.code} from {url}: {err_body or exc.reason}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise BackendTimeoutError(f"Request to {url} timed out after {timeout}s") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise BackendTimeoutError(f"Request to {url} timed out after {timeout}s") from exc
        raise BackendConnectionError(f"Failed to connect to {url}: {exc.reason}") from exc
    except http.client.HTTPException as exc:
        raise BackendError(f"HTTP protocol error from {url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise BackendError(f"Invalid JSON response from {url}: {exc}") from exc


class InferenceBackend(abc.ABC):
    """Base contract for local/remote LLM inference backends."""

    backend_type: str = "generic"

    def __init__(self, base_url: str, *, api_key: str = "", timeout_seconds: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"User-Agent": "subcortex-mcp/0.1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @abc.abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """List available models with metadata and warm/cold state when discoverable."""

    @abc.abstractmethod
    def get_loaded_models(self) -> dict[str, LoadedModelInfo]:
        """Return mapping of currently loaded (warm) model names to runtime state."""

    @abc.abstractmethod
    def chat_stream(self, request: InferenceRequest) -> InferenceResult:
        """Execute a chat completion using streaming internally to measure TTFT and tokens/sec."""

    def supports_warm_state(self) -> bool:
        return False

    def resolve_effective_context(
        self,
        model_name: str,
        *,
        vram_total_mb: int | None = None,
    ) -> tuple[int | None, str | None]:
        """Resolve (effective_context_length, source) for a specific model name."""
        del vram_total_mb
        try:
            loaded = self.get_loaded_models()
            info = loaded.get(model_name)
            if info and info.context_length:
                return info.context_length, "live_ps"
        except BackendError:
            pass
        try:
            for model in self.list_models():
                if model.name == model_name:
                    eff = model.effective_context_length or model.context_window
                    return eff, model.effective_context_source or ("api" if eff else None)
        except BackendError:
            pass
        return None, None
