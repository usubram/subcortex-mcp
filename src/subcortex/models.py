"""Core domain data models and typed exceptions for subcortex-mcp."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


SKIP_REASON_CODES: tuple[str, ...] = (
    "model_too_small",
    "context_too_large",
    "already_in_context",
    "direct_edit_faster",
    "out_of_sandbox",
    "high_complexity",
    "prior_low_quality",
)

GENERATION_TASK_TAGS: frozenset[str] = frozenset(
    {
        "boilerplate",
        "test_draft",
        "codegen",
        "scaffold",
        "draft",
        "format_convert",
    }
)


def is_inspection_workload(task_tag: str | None, bytes_read_locally: int) -> bool:
    """Return True if a call with pass-by-reference files is expected to compress rather than expand."""
    if bytes_read_locally <= 0:
        return False
    norm = (task_tag or "").strip().lower()
    if norm in GENERATION_TASK_TAGS:
        return False
    if norm.endswith(("_draft", "_gen", "_scaffold", "_codegen")):
        return False
    return True


class SubcortexError(Exception):
    """Base error for subcortex operations."""

    error_type: str = "subcortex_error"

    def __init__(
        self,
        message: str,
        *,
        error_type: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if error_type is not None:
            self.error_type = error_type
        self.details: dict[str, Any] | None = details


class ContextOverflowError(SubcortexError):
    """Raised before inference when estimated prompt + output tokens exceed effective context."""

    error_type = "context_overflow"


class PathSandboxError(SubcortexError):
    """Raised when a requested file path violates allowed directory sandboxing."""

    error_type = "path_sandbox_violation"


class FileReadError(SubcortexError):
    """Raised when pass-by-reference file reading fails."""

    error_type = "file_read_error"


class BackendError(SubcortexError):
    """Raised when communicating with the local inference backend fails."""

    error_type = "backend_error"


class BackendTimeoutError(BackendError):
    """Raised when an inference request times out."""

    error_type = "timeout"


class BackendConnectionError(BackendError):
    """Raised when the inference backend is unreachable."""

    error_type = "connection_error"


class ModelNotFoundError(BackendError):
    """Raised when no suitable model is available or requested model does not exist."""

    error_type = "model_not_found"


@dataclass(slots=True)
class ModelPricing:
    """Reference cloud API pricing in USD per 1,000,000 tokens."""

    input_per_1m: float
    output_per_1m: float

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (max(prompt_tokens, 0) / 1_000_000.0) * self.input_per_1m
            + (max(completion_tokens, 0) / 1_000_000.0) * self.output_per_1m
        )

    def estimate_input_cost(self, tokens: int) -> float:
        return (max(tokens, 0) / 1_000_000.0) * self.input_per_1m


@dataclass(slots=True)
class GPUInfo:
    """Discovered GPU hardware snapshot."""

    name: str
    vendor: str = "unknown"
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    vram_used_mb: int | None = None
    utilization_pct: int | None = None
    index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "vendor": self.vendor,
            "vram_total_mb": self.vram_total_mb,
            "vram_used_mb": self.vram_used_mb,
            "vram_free_mb": self.vram_free_mb,
            "utilization_pct": self.utilization_pct,
        }


@dataclass(slots=True)
class HardwareInfo:
    """Host hardware snapshot (local host or unknown if remote)."""

    host_scope: str  # "local" or "remote_uninspected"
    platform: str
    cpu_count: int | None = None
    ram_total_mb: int | None = None
    ram_available_mb: int | None = None
    gpus: list[GPUInfo] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_scope": self.host_scope,
            "platform": self.platform,
            "cpu_count": self.cpu_count,
            "ram_total_mb": self.ram_total_mb,
            "ram_available_mb": self.ram_available_mb,
            "gpus": [g.to_dict() for g in self.gpus],
            "notes": list(self.notes),
        }


@dataclass(slots=True)
class LoadedModelInfo:
    """Runtime loaded-in-memory state for a model."""

    name: str
    size_bytes: int | None = None
    size_vram_bytes: int | None = None
    context_length: int | None = None
    expires_at: str | None = None
    digest: str | None = None


@dataclass(slots=True)
class ModelInfo:
    """Discovered local model metadata."""

    name: str
    parameter_size: str | None = None
    quantization: str | None = None
    context_window: int | None = None
    trained_context_length: int | None = None
    effective_context_length: int | None = None
    effective_context_source: str | None = None
    family: str | None = None
    format: str | None = None
    size_bytes: int | None = None
    digest: str | None = None
    loaded: bool = False
    state: str = "cold"  # "warm", "cold", or "unknown"
    vram_bytes: int | None = None
    loaded_size_bytes: int | None = None
    gpu_offload_pct: float | None = None
    expires_at: str | None = None
    owned_by: str | None = None

    def to_dict(self, perf: ModelPerformance | None = None) -> dict[str, Any]:
        eff_ctx = self.effective_context_length or self.context_window
        trained_ctx = self.trained_context_length or self.context_window
        cpu_ram_mb: float | None = None
        if self.loaded_size_bytes is not None and self.vram_bytes is not None:
            cpu_bytes = max(0, self.loaded_size_bytes - self.vram_bytes)
            cpu_ram_mb = round(cpu_bytes / (1024 * 1024), 1)
        data: dict[str, Any] = {
            "name": self.name,
            "state": self.state,
            "loaded": self.loaded,
            "parameter_size": self.parameter_size,
            "quantization": self.quantization,
            "context_window": eff_ctx,
            "trained_context_length": trained_ctx,
            "effective_context_length": eff_ctx,
            "effective_context_source": self.effective_context_source,
            "family": self.family,
            "format": self.format,
            "size_mb": round(self.size_bytes / (1024 * 1024), 1)
            if self.size_bytes is not None
            else None,
            "loaded_size_mb": round(self.loaded_size_bytes / (1024 * 1024), 1)
            if self.loaded_size_bytes is not None
            else None,
            "vram_mb": round(self.vram_bytes / (1024 * 1024), 1)
            if self.vram_bytes is not None
            else None,
            "cpu_ram_mb": cpu_ram_mb,
            "gpu_offload_pct": round(self.gpu_offload_pct, 1)
            if self.gpu_offload_pct is not None
            else None,
            "expires_at": self.expires_at,
        }
        if perf is not None:
            data["observed_performance"] = perf.to_dict()
        else:
            data["observed_performance"] = None
        return data


@dataclass(slots=True)
class ModelPerformance:
    """Rolling performance metrics for a model computed from local telemetry."""

    model: str
    sample_count: int
    avg_tokens_per_sec: float | None
    avg_ttft_ms: float | None
    avg_warm_ttft_ms: float | None
    avg_cold_ttft_ms: float | None
    avg_latency_ms: float | None
    success_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "avg_tokens_per_sec": round(self.avg_tokens_per_sec, 2)
            if self.avg_tokens_per_sec is not None
            else None,
            "avg_ttft_ms": round(self.avg_ttft_ms, 1)
            if self.avg_ttft_ms is not None
            else None,
            "avg_warm_ttft_ms": round(self.avg_warm_ttft_ms, 1)
            if self.avg_warm_ttft_ms is not None
            else None,
            "avg_cold_ttft_ms": round(self.avg_cold_ttft_ms, 1)
            if self.avg_cold_ttft_ms is not None
            else None,
            "avg_latency_ms": round(self.avg_latency_ms, 1)
            if self.avg_latency_ms is not None
            else None,
            "success_rate": round(self.success_rate, 4)
            if self.success_rate is not None
            else None,
        }


@dataclass(slots=True)
class FileChunk:
    """A single file (or line range) read directly from disk."""

    display_path: str
    resolved_path: str
    content: str
    bytes_read: int
    start_line: int | None = None
    end_line: int | None = None
    truncated: bool = False
    line_count: int = 0
    estimated_tokens: int = 0


@dataclass(slots=True)
class LoadedFilesResult:
    """Aggregated pass-by-reference file reads."""

    chunks: list[FileChunk] = field(default_factory=list)
    total_bytes: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def canonical_paths(self) -> list[str]:
        return [c.resolved_path for c in self.chunks]

    @property
    def canonical_file_specs(self) -> list[str]:
        specs: list[str] = []
        for c in self.chunks:
            if c.start_line is not None or c.end_line is not None:
                start = c.start_line or 1
                end = c.end_line if c.end_line is not None else "EOF"
                specs.append(f"{c.resolved_path}:{start}-{end}")
            else:
                specs.append(c.resolved_path)
        return specs

    @property
    def display_paths(self) -> list[str]:
        result: list[str] = []
        for c in self.chunks:
            if c.start_line is not None or c.end_line is not None:
                start = c.start_line or 1
                end = c.end_line if c.end_line is not None else "EOF"
                result.append(f"{c.display_path}:{start}-{end}")
            else:
                result.append(c.display_path)
        return result


@dataclass(slots=True)
class InferenceRequest:
    """Normalized request sent to a local LLM backend."""

    model: str
    messages: list[dict[str, str]]
    temperature: float | None = None
    max_tokens: int | None = None
    output_format: str | dict[str, Any] | None = None
    timeout_seconds: float = 120.0
    keep_alive: str | None = None


@dataclass(slots=True)
class InferenceResult:
    """Normalized response returned by a local LLM backend."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    tokens_estimated: bool
    ttft_ms: float | None
    total_latency_ms: float
    tokens_per_sec: float | None
    load_duration_ms: float | None = None
    cold_start: bool = False
    finish_reason: str | None = None


@dataclass(slots=True)
class DelegationRecord:
    """Single delegation telemetry record persisted to SQLite."""

    session_id: str
    timestamp: str
    created_at: float
    backend_type: str
    backend_url: str
    model: str
    task_tag: str | None
    status: str  # "ok", "error", "timeout"
    error_type: str | None
    error_message: str | None
    prompt_tokens: int
    completion_tokens: int
    tokens_estimated: bool
    bytes_read_locally: int
    bytes_returned_to_cloud: int
    files_count: int
    files: list[str]
    ttft_ms: float | None
    total_latency_ms: float
    load_duration_ms: float | None
    tokens_per_sec: float | None
    cold_start: bool
    reference_model: str
    estimated_cost_usd: float
    cloud_reingestion_cost_usd: float = 0.0
    net_cost_avoided_usd: float | None = None
    context_bloat: bool = False
    cache_ttl_risk: bool = False
    is_rework: bool = False
    rework_reason: str | None = None
    instruction_chars: int = 0
    instruction_preview: str | None = None
    output_format: str | None = None
    file_specs: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DelegationSkipRecord:
    """Recorded explanation for why a coding subtask was kept in the cloud instead of delegated."""

    session_id: str
    timestamp: str
    created_at: float
    reason_code: str
    task_tag: str | None = None
    candidate_files: list[str] = field(default_factory=list)
    note: str | None = None


@dataclass(slots=True)
class MCPToolEvent:
    """Single MCP tool invocation event across all exposed tools."""

    session_id: str
    timestamp: str
    created_at: float
    tool_name: str
    status: str  # "ok" or "error"
    latency_ms: float
    error_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
