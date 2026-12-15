"""Backend factory and Ollama/OpenAI-compatible auto-detection."""

from __future__ import annotations

from subcortex.backends.base import InferenceBackend, http_json_request
from subcortex.backends.ollama import OllamaBackend, _strip_v1_suffix
from subcortex.backends.openai import OpenAICompatibleBackend
from subcortex.config import SubcortexConfig
from subcortex.models import BackendError


def detect_backend_type(base_url: str, *, api_key: str = "", probe_timeout: float = 2.5) -> str:
    """Auto-detect whether the target endpoint exposes the native Ollama API."""
    ollama_base = _strip_v1_suffix(base_url)
    headers = {"User-Agent": "subcortex-mcp/0.1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        status, data = http_json_request(
            f"{ollama_base}/api/tags",
            headers=headers,
            timeout=probe_timeout,
        )
        if status == 200 and isinstance(data, dict) and isinstance(data.get("models"), list):
            return "ollama"
    except BackendError:
        pass
    return "openai"


def create_backend(config: SubcortexConfig) -> InferenceBackend:
    """Instantiate the configured or auto-detected inference backend."""
    backend_type = config.backend_type
    if backend_type == "auto":
        backend_type = detect_backend_type(config.backend_url, api_key=config.api_key)

    if backend_type == "ollama":
        return OllamaBackend(
            config.backend_url,
            api_key=config.api_key,
            timeout_seconds=config.timeout_seconds,
            default_num_ctx=config.default_num_ctx,
        )
    return OpenAICompatibleBackend(
        config.backend_url,
        api_key=config.api_key,
        timeout_seconds=config.timeout_seconds,
    )


__all__ = [
    "InferenceBackend",
    "OllamaBackend",
    "OpenAICompatibleBackend",
    "create_backend",
    "detect_backend_type",
]
