"""XDG-compliant configuration loader with TOML + SUBCORTEX_* environment overrides."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from subcortex.models import ModelPricing

# Reference cloud API pricing (USD per 1M tokens) for ROI cost-avoidance estimates.
# Users can override or extend this table via config.toml [pricing] or
# SUBCORTEX_PRICE_INPUT_PER_1M / SUBCORTEX_PRICE_OUTPUT_PER_1M.
DEFAULT_PRICING_TABLE: dict[str, ModelPricing] = {
    # Anthropic Claude (base input / output, USD per MTok; platform.claude.com pricing, Dec 2026).
    # Haiku 5.5 is listed at its <=100k-token prompt price.
    "claude-fable-5-2": ModelPricing(8.0, 40.0),
    "claude-fable-5-1": ModelPricing(10.0, 50.0),
    "claude-fable-5": ModelPricing(10.0, 50.0),
    "claude-opus-5-5": ModelPricing(4.0, 20.0),
    "claude-opus-5": ModelPricing(5.0, 25.0),
    "claude-opus-4-8": ModelPricing(5.0, 25.0),
    "claude-opus-4-7": ModelPricing(5.0, 25.0),
    "claude-opus-4-6": ModelPricing(5.0, 25.0),
    "claude-opus-4-5": ModelPricing(5.0, 25.0),
    "claude-opus-4-1": ModelPricing(15.0, 75.0),
    "claude-sonnet-5-5": ModelPricing(2.0, 10.0),
    "claude-sonnet-5": ModelPricing(2.0, 10.0),
    "claude-haiku-5-5": ModelPricing(0.10, 0.50),
    "claude-sonnet-4-6": ModelPricing(3.0, 15.0),
    "claude-sonnet-4-5": ModelPricing(3.0, 15.0),
    "claude-sonnet-4": ModelPricing(3.0, 15.0),
    "claude-3-7-sonnet": ModelPricing(3.0, 15.0),
    "claude-3-5-sonnet": ModelPricing(3.0, 15.0),
    "claude-haiku-4-5": ModelPricing(1.0, 5.0),
    "claude-3-5-haiku": ModelPricing(0.8, 4.0),
    # OpenAI
    "gpt-5": ModelPricing(2.5, 10.0),
    "gpt-4.1": ModelPricing(2.0, 8.0),
    "gpt-4.1-mini": ModelPricing(0.4, 1.6),
    "gpt-4o": ModelPricing(2.5, 10.0),
    "gpt-4o-mini": ModelPricing(0.15, 0.6),
    "o3": ModelPricing(2.0, 8.0),
    "o4-mini": ModelPricing(1.1, 4.4),
    # Google Gemini
    "gemini-2.5-pro": ModelPricing(1.25, 10.0),
    "gemini-2.5-flash": ModelPricing(0.30, 2.50),
    "gemini-2.0-flash": ModelPricing(0.10, 0.40),
}

DEFAULT_FALLBACK_PRICING = ModelPricing(3.0, 15.0)


def xdg_config_dir(env: Mapping[str, str] | None = None) -> Path:
    env = env if env is not None else os.environ
    override = env.get("SUBCORTEX_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = env.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "subcortex"


def xdg_data_dir(env: Mapping[str, str] | None = None) -> Path:
    env = env if env is not None else os.environ
    override = env.get("SUBCORTEX_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = env.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "subcortex"


def _parse_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    raw = str(value).strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_int(value: Any, default: int) -> int:
    if value is None or str(value).strip() == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_float(value: Any, default: float) -> float:
    if value is None or str(value).strip() == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_path_list(raw: Any) -> list[str]:
    """Parse allowed directories from a TOML list, JSON list, or pathsep/comma string."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(p).strip() for p in raw if str(p).strip()]
    text = str(raw).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(p).strip() for p in parsed if str(p).strip()]
        except json.JSONDecodeError:
            pass
    # Prefer os.pathsep (':' on POSIX, ';' on Windows), fall back to commas if no pathsep.
    sep = os.pathsep if os.pathsep in text else ","
    return [part.strip() for part in text.split(sep) if part.strip()]


def _parse_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(v).strip() for v in raw if str(v).strip()]
    text = str(raw).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in text.split(",") if part.strip()]


@dataclass(slots=True)
class SubcortexConfig:
    """Resolved runtime configuration for subcortex-mcp."""

    # Backend
    backend_url: str = "http://localhost:11434"
    backend_type: str = "auto"  # "auto" | "ollama" | "openai"
    api_key: str = ""
    default_model: str = ""
    timeout_seconds: float = 120.0
    keep_alive: str = ""
    default_num_ctx: int | None = None
    # Sampling for every local call. None leaves the runtime default (Ollama: 0.8, unseeded).
    # temperature 0 with a fixed seed makes a model's output reproducible on the same hardware.
    temperature: float | None = None
    seed: int | None = None
    default_max_tokens: int = 1024
    max_output_tokens: int = 4096

    # Security / pass-by-reference file reading
    allowed_dirs: list[Path] = field(default_factory=list)
    max_file_bytes: int = 512 * 1024  # 512 KiB
    max_total_bytes: int = 2 * 1024 * 1024  # 2 MiB
    max_glob_files: int = 250
    context_utilization_limit: float = 0.90

    # Paths & Telemetry
    config_path: Path = field(default_factory=lambda: xdg_config_dir() / "config.toml")
    db_path: Path = field(default_factory=lambda: xdg_data_dir() / "telemetry.db")
    # Measured local-model accuracy per kind of work (see subcortex.calibration).
    calibration_path: Path = field(default_factory=lambda: xdg_data_dir() / "calibration.json")
    reference_model: str = "claude-sonnet-4-6"
    pricing_table: dict[str, ModelPricing] = field(
        default_factory=lambda: dict(DEFAULT_PRICING_TABLE)
    )
    price_override: ModelPricing | None = None
    rework_window_seconds: int = 300
    rolling_perf_window: int = 20
    cache_ttl_risk_seconds: float = 180.0

    # Phase 0 outcome ledger (see `subcortex ledger`)
    engineer_cost_per_hour: float = 75.0
    cloud_bytes_per_token: float = 3.5
    baseline_worker_model: str = "claude-haiku-5-5"
    assumed_cloud_turn_seconds: float = 3.0
    assumed_cloud_output_tps: float = 60.0
    gpu_watts: float = 0.0  # 0 = not configured; energy is then reported as unset, not zero-cost
    electricity_usd_per_kwh: float = 0.0
    hardware_cost_mode: str = "marginal"  # "marginal" | "amortized"
    hardware_monthly_usd: float = 0.0
    retry_window_seconds: int = 1800
    retry_path_jaccard: float = 0.5
    # Share of client sessions randomly held out with delegation off (0 = no holdout).
    holdout_rate: float = 0.0
    # "local_only": ask refuses (code `policy`) when the inference backend is not on this host.
    # "lan_ok": a backend elsewhere on the network is allowed.
    data_policy: str = "local_only"
    # An identical ask (same arguments, same file contents) within this many seconds returns
    # the stored result instead of calling the model again. 0 disables the cache.
    ask_cache_ttl_seconds: float = 3600.0
    otel_host: str = "127.0.0.1"
    otel_port: int = 4318

    # Server & Observability
    transport: str = "stdio"  # "stdio" | "http"
    host: str = "127.0.0.1"
    port: int = 8765
    metrics_enabled: bool = True
    metrics_port: int = 0
    allowed_origins: list[str] = field(default_factory=list)
    log_level: str = "WARNING"

    def resolve_pricing(self, model_name: str | None = None) -> tuple[str, ModelPricing]:
        """Resolve reference model name and pricing (USD per 1M input/output tokens)."""
        ref = (model_name or self.reference_model or "claude-sonnet-4-6").strip()
        if self.price_override is not None:
            return ref, self.price_override
        if ref in self.pricing_table:
            return ref, self.pricing_table[ref]
        # Case-insensitive or prefix match (e.g. "claude-sonnet-4-6-20260101"). The longest
        # matching key wins, so "claude-opus-5-5-…" never resolves to "claude-opus-5".
        lowered = ref.lower()
        best: tuple[int, ModelPricing] | None = None
        for key, pricing in self.pricing_table.items():
            k = key.lower()
            if k == lowered:
                return ref, pricing
            if lowered.startswith(k) and (best is None or len(k) > best[0]):
                best = (len(k), pricing)
        if best is not None:
            return ref, best[1]
        return ref, DEFAULT_FALLBACK_PRICING

    def effective_allowed_dirs(self) -> list[Path]:
        """Return resolved allowed directories, defaulting to current working directory."""
        if self.allowed_dirs:
            return [Path(os.path.realpath(p.expanduser())) for p in self.allowed_dirs]
        return [Path(os.path.realpath(os.getcwd()))]

    def to_safe_dict(self) -> dict[str, Any]:
        """Return JSON-serializable view of configuration with secrets redacted."""
        ref_name, ref_pricing = self.resolve_pricing()
        return {
            "backend": {
                "url": self.backend_url,
                "type": self.backend_type,
                "api_key_set": bool(self.api_key),
                "default_model": self.default_model or None,
                "timeout_seconds": self.timeout_seconds,
                "keep_alive": self.keep_alive or None,
                "default_num_ctx": self.default_num_ctx,
                "temperature": self.temperature,
                "seed": self.seed,
                "default_max_tokens": self.default_max_tokens,
                "max_output_tokens": self.max_output_tokens,
            },
            "security": {
                "allowed_dirs": [str(p) for p in self.effective_allowed_dirs()],
                "allowed_dirs_explicit": bool(self.allowed_dirs),
                "max_file_bytes": self.max_file_bytes,
                "max_total_bytes": self.max_total_bytes,
                "max_glob_files": self.max_glob_files,
                "context_utilization_limit": self.context_utilization_limit,
            },
            "telemetry": {
                "db_path": str(self.db_path),
                "config_path": str(self.config_path),
                "config_file_exists": self.config_path.exists(),
                "reference_model": ref_name,
                "reference_pricing_per_1m_usd": {
                    "input": ref_pricing.input_per_1m,
                    "output": ref_pricing.output_per_1m,
                },
                "rework_window_seconds": self.rework_window_seconds,
                "rolling_perf_window": self.rolling_perf_window,
                "cache_ttl_risk_seconds": self.cache_ttl_risk_seconds,
                "data_policy": self.data_policy,
                "ask_cache_ttl_seconds": self.ask_cache_ttl_seconds,
            },
            "ledger": {
                "engineer_cost_per_hour": self.engineer_cost_per_hour,
                "cloud_bytes_per_token": self.cloud_bytes_per_token,
                "baseline_b1_model": ref_name,
                "baseline_b2_model": self.baseline_worker_model,
                "assumed_cloud_turn_seconds": self.assumed_cloud_turn_seconds,
                "assumed_cloud_output_tps": self.assumed_cloud_output_tps,
                "gpu_watts": self.gpu_watts,
                "electricity_usd_per_kwh": self.electricity_usd_per_kwh,
                "hardware_cost_mode": self.hardware_cost_mode,
                "hardware_monthly_usd": self.hardware_monthly_usd,
                "retry_window_seconds": self.retry_window_seconds,
                "retry_path_jaccard": self.retry_path_jaccard,
                "holdout_rate": self.holdout_rate,
                "otel_receiver": f"http://{self.otel_host}:{self.otel_port}",
            },
            "server": {
                "transport": self.transport,
                "host": self.host,
                "port": self.port,
                "metrics_enabled": self.metrics_enabled,
                "metrics_port": self.metrics_port,
                "allowed_origins": list(self.allowed_origins),
                "log_level": self.log_level,
            },
        }


def load_config(
    env: Mapping[str, str] | None = None,
    config_path: str | Path | None = None,
) -> SubcortexConfig:
    """Load configuration from TOML file (if present) and overlay SUBCORTEX_* env vars."""
    env = env if env is not None else os.environ

    cfg_path_raw = config_path or env.get("SUBCORTEX_CONFIG_PATH", "").strip()
    if cfg_path_raw:
        resolved_config_path = Path(cfg_path_raw).expanduser()
    else:
        resolved_config_path = xdg_config_dir(env) / "config.toml"

    file_data: dict[str, Any] = {}
    if resolved_config_path.is_file():
        with resolved_config_path.open("rb") as fh:
            loaded = tomllib.load(fh)
            if isinstance(loaded, dict):
                file_data = loaded

    sec_backend = file_data.get("backend", {}) if isinstance(file_data.get("backend"), dict) else {}
    sec_security = (
        file_data.get("security", {}) if isinstance(file_data.get("security"), dict) else {}
    )
    sec_telemetry = (
        file_data.get("telemetry", {}) if isinstance(file_data.get("telemetry"), dict) else {}
    )
    sec_server = file_data.get("server", {}) if isinstance(file_data.get("server"), dict) else {}
    sec_pricing = file_data.get("pricing", {}) if isinstance(file_data.get("pricing"), dict) else {}
    sec_ledger = file_data.get("ledger", {}) if isinstance(file_data.get("ledger"), dict) else {}

    def pick(env_key: str, section: dict[str, Any], key: str, default: Any) -> Any:
        if env_key in env and env[env_key] != "":
            return env[env_key]
        if key in section and section[key] is not None:
            return section[key]
        return default

    backend_url = str(pick("SUBCORTEX_BACKEND_URL", sec_backend, "url", "http://localhost:11434")).strip().rstrip("/")
    backend_type = str(pick("SUBCORTEX_BACKEND_TYPE", sec_backend, "type", "auto")).strip().lower()
    if backend_type not in {"auto", "ollama", "openai"}:
        backend_type = "auto"

    api_key = str(pick("SUBCORTEX_API_KEY", sec_backend, "api_key", "")).strip()
    default_model = str(pick("SUBCORTEX_DEFAULT_MODEL", sec_backend, "default_model", "")).strip()
    timeout_seconds = max(
        1.0,
        _parse_float(pick("SUBCORTEX_TIMEOUT_SECONDS", sec_backend, "timeout_seconds", 120.0), 120.0),
    )
    keep_alive = str(pick("SUBCORTEX_KEEP_ALIVE", sec_backend, "keep_alive", "")).strip()
    raw_num_ctx = pick("SUBCORTEX_DEFAULT_NUM_CTX", sec_backend, "default_num_ctx", None)
    parsed_num_ctx = _parse_int(raw_num_ctx, 0)
    default_num_ctx: int | None = parsed_num_ctx if parsed_num_ctx > 0 else None
    raw_temp = pick("SUBCORTEX_TEMPERATURE", sec_backend, "temperature", None)
    temperature: float | None = None
    if raw_temp is not None and str(raw_temp).strip() != "":
        temperature = min(2.0, max(0.0, _parse_float(raw_temp, 0.0)))
    raw_seed = pick("SUBCORTEX_SEED", sec_backend, "seed", None)
    seed: int | None = None
    if raw_seed is not None and str(raw_seed).strip() != "":
        seed = _parse_int(raw_seed, 0)

    default_max_tokens = max(
        1,
        _parse_int(pick("SUBCORTEX_DEFAULT_MAX_TOKENS", sec_backend, "default_max_tokens", 1024), 1024),
    )
    max_output_tokens = max(
        default_max_tokens,
        _parse_int(pick("SUBCORTEX_MAX_OUTPUT_TOKENS", sec_backend, "max_output_tokens", 4096), 4096),
    )

    allowed_dirs_raw = pick("SUBCORTEX_ALLOWED_DIRS", sec_security, "allowed_dirs", [])
    allowed_dirs = [Path(p).expanduser() for p in _parse_path_list(allowed_dirs_raw)]

    max_file_bytes = max(
        1024,
        _parse_int(pick("SUBCORTEX_MAX_FILE_BYTES", sec_security, "max_file_bytes", 512 * 1024), 512 * 1024),
    )
    max_total_bytes = max(
        max_file_bytes,
        _parse_int(pick("SUBCORTEX_MAX_TOTAL_BYTES", sec_security, "max_total_bytes", 2 * 1024 * 1024), 2 * 1024 * 1024),
    )
    max_glob_files = max(
        1,
        _parse_int(pick("SUBCORTEX_MAX_GLOB_FILES", sec_security, "max_glob_files", 250), 250),
    )
    context_utilization_limit = min(
        1.0,
        max(
            0.1,
            _parse_float(
                pick(
                    "SUBCORTEX_CONTEXT_UTILIZATION_LIMIT",
                    sec_security,
                    "context_utilization_limit",
                    0.90,
                ),
                0.90,
            ),
        ),
    )

    default_db = xdg_data_dir(env) / "telemetry.db"
    db_path_raw = pick("SUBCORTEX_DB_PATH", sec_telemetry, "db_path", str(default_db))
    db_path = Path(str(db_path_raw)).expanduser()
    calibration_raw = pick("SUBCORTEX_CALIBRATION_PATH", sec_telemetry, "calibration_path",
                           str(xdg_data_dir(env) / "calibration.json"))
    calibration_path = Path(str(calibration_raw)).expanduser()

    reference_model = str(
        pick("SUBCORTEX_REFERENCE_MODEL", sec_telemetry, "reference_model", "claude-sonnet-4-6")
    ).strip()

    pricing_table = dict(DEFAULT_PRICING_TABLE)
    for model_key, entry in sec_pricing.items():
        if isinstance(entry, dict):
            inp = _parse_float(entry.get("input_per_1m"), -1.0)
            out = _parse_float(entry.get("output_per_1m"), -1.0)
            if inp >= 0.0 and out >= 0.0:
                pricing_table[str(model_key)] = ModelPricing(inp, out)

    price_override: ModelPricing | None = None
    env_in = env.get("SUBCORTEX_PRICE_INPUT_PER_1M", "").strip()
    env_out = env.get("SUBCORTEX_PRICE_OUTPUT_PER_1M", "").strip()
    if env_in or env_out:
        base_pricing = pricing_table.get(reference_model, DEFAULT_FALLBACK_PRICING)
        price_override = ModelPricing(
            input_per_1m=_parse_float(env_in, base_pricing.input_per_1m),
            output_per_1m=_parse_float(env_out, base_pricing.output_per_1m),
        )

    rework_window_seconds = max(
        0,
        _parse_int(
            pick("SUBCORTEX_REWORK_WINDOW_SECONDS", sec_telemetry, "rework_window_seconds", 300),
            300,
        ),
    )
    rolling_perf_window = max(
        1,
        _parse_int(
            pick("SUBCORTEX_ROLLING_PERF_WINDOW", sec_telemetry, "rolling_perf_window", 20),
            20,
        ),
    )
    cache_ttl_risk_seconds = max(
        1.0,
        _parse_float(
            pick("SUBCORTEX_CACHE_TTL_RISK_SECONDS", sec_telemetry, "cache_ttl_risk_seconds", 180.0),
            180.0,
        ),
    )

    data_policy = str(pick("SUBCORTEX_DATA_POLICY", sec_security, "data_policy", "local_only")).strip().lower()
    if data_policy not in {"local_only", "lan_ok"}:
        data_policy = "local_only"
    ask_cache_ttl_seconds = max(
        0.0,
        _parse_float(pick("SUBCORTEX_ASK_CACHE_TTL_SECONDS", sec_telemetry, "ask_cache_ttl_seconds", 3600.0), 3600.0),
    )

    def ledger_float(env_key: str, key: str, default: float, lo: float = 0.0) -> float:
        return max(lo, _parse_float(pick(env_key, sec_ledger, key, default), default))

    engineer_cost_per_hour = ledger_float("SUBCORTEX_ENGINEER_COST_PER_HOUR", "engineer_cost_per_hour", 75.0)
    cloud_bytes_per_token = ledger_float("SUBCORTEX_CLOUD_BYTES_PER_TOKEN", "cloud_bytes_per_token", 3.5, 0.5)
    baseline_worker_model = str(
        pick("SUBCORTEX_BASELINE_WORKER_MODEL", sec_ledger, "baseline_worker_model", "claude-haiku-5-5")
    ).strip() or "claude-haiku-5-5"
    assumed_cloud_turn_seconds = ledger_float(
        "SUBCORTEX_ASSUMED_CLOUD_TURN_SECONDS", "assumed_cloud_turn_seconds", 3.0
    )
    assumed_cloud_output_tps = ledger_float(
        "SUBCORTEX_ASSUMED_CLOUD_OUTPUT_TPS", "assumed_cloud_output_tps", 60.0, 1.0
    )
    gpu_watts = ledger_float("SUBCORTEX_GPU_WATTS", "gpu_watts", 0.0)
    electricity_usd_per_kwh = ledger_float("SUBCORTEX_ELECTRICITY_USD_PER_KWH", "electricity_usd_per_kwh", 0.0)
    hardware_cost_mode = str(
        pick("SUBCORTEX_HARDWARE_COST_MODE", sec_ledger, "hardware_cost_mode", "marginal")
    ).strip().lower()
    if hardware_cost_mode not in {"marginal", "amortized"}:
        hardware_cost_mode = "marginal"
    hardware_monthly_usd = ledger_float("SUBCORTEX_HARDWARE_MONTHLY_USD", "hardware_monthly_usd", 0.0)
    retry_window_seconds = max(
        0, _parse_int(pick("SUBCORTEX_RETRY_WINDOW_SECONDS", sec_ledger, "retry_window_seconds", 1800), 1800)
    )
    retry_path_jaccard = min(
        1.0, ledger_float("SUBCORTEX_RETRY_PATH_JACCARD", "retry_path_jaccard", 0.5)
    )

    holdout_rate = min(0.5, ledger_float("SUBCORTEX_HOLDOUT_RATE", "holdout_rate", 0.0))
    otel_host = str(pick("SUBCORTEX_OTEL_HOST", sec_ledger, "otel_host", "127.0.0.1")).strip() or "127.0.0.1"
    otel_port = max(1, _parse_int(pick("SUBCORTEX_OTEL_PORT", sec_ledger, "otel_port", 4318), 4318))

    transport = str(pick("SUBCORTEX_TRANSPORT", sec_server, "transport", "stdio")).strip().lower()
    if transport not in {"stdio", "http"}:
        transport = "stdio"
    host = str(pick("SUBCORTEX_HOST", sec_server, "host", "127.0.0.1")).strip()
    port = max(1, _parse_int(pick("SUBCORTEX_PORT", sec_server, "port", 8765), 8765))
    metrics_enabled = _parse_bool(
        pick("SUBCORTEX_METRICS_ENABLED", sec_server, "metrics_enabled", True), True
    )
    metrics_port = max(
        0, _parse_int(pick("SUBCORTEX_METRICS_PORT", sec_server, "metrics_port", 0), 0)
    )
    allowed_origins = _parse_str_list(
        pick("SUBCORTEX_ALLOWED_ORIGINS", sec_server, "allowed_origins", [])
    )
    log_level = str(pick("SUBCORTEX_LOG_LEVEL", sec_server, "log_level", "WARNING")).strip().upper()

    return SubcortexConfig(
        backend_url=backend_url,
        backend_type=backend_type,
        api_key=api_key,
        default_model=default_model,
        timeout_seconds=timeout_seconds,
        keep_alive=keep_alive,
        default_num_ctx=default_num_ctx,
        temperature=temperature,
        seed=seed,
        default_max_tokens=default_max_tokens,
        max_output_tokens=max_output_tokens,
        allowed_dirs=allowed_dirs,
        max_file_bytes=max_file_bytes,
        max_total_bytes=max_total_bytes,
        max_glob_files=max_glob_files,
        context_utilization_limit=context_utilization_limit,
        config_path=resolved_config_path,
        db_path=db_path,
        calibration_path=calibration_path,
        reference_model=reference_model,
        pricing_table=pricing_table,
        price_override=price_override,
        rework_window_seconds=rework_window_seconds,
        rolling_perf_window=rolling_perf_window,
        cache_ttl_risk_seconds=cache_ttl_risk_seconds,
        data_policy=data_policy,
        ask_cache_ttl_seconds=ask_cache_ttl_seconds,
        engineer_cost_per_hour=engineer_cost_per_hour,
        cloud_bytes_per_token=cloud_bytes_per_token,
        baseline_worker_model=baseline_worker_model,
        assumed_cloud_turn_seconds=assumed_cloud_turn_seconds,
        assumed_cloud_output_tps=assumed_cloud_output_tps,
        gpu_watts=gpu_watts,
        electricity_usd_per_kwh=electricity_usd_per_kwh,
        hardware_cost_mode=hardware_cost_mode,
        hardware_monthly_usd=hardware_monthly_usd,
        retry_window_seconds=retry_window_seconds,
        retry_path_jaccard=retry_path_jaccard,
        holdout_rate=holdout_rate,
        otel_host=otel_host,
        otel_port=otel_port,
        transport=transport,
        host=host,
        port=port,
        metrics_enabled=metrics_enabled,
        metrics_port=metrics_port,
        allowed_origins=allowed_origins,
        log_level=log_level,
    )
