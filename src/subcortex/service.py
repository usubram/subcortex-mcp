"""Core SubcortexService orchestrating capability discovery, execution, and telemetry."""

from __future__ import annotations

import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from subcortex import __version__, slicer
from subcortex.backends import InferenceBackend, OllamaBackend, create_backend
from subcortex.backends.base import conservative_prompt_tokens
from subcortex.citations import (
    FINDINGS_INSTRUCTIONS,
    FINDINGS_SCHEMA,
    citation_degenerate_reason,
    verify_findings,
)
from subcortex.client_session import ClientSessionLink
from subcortex.holdout import HOLDOUT, arm_for
from subcortex.config import SubcortexConfig
from subcortex.files import build_prompt_with_files, load_files_from_specs
from subcortex.hardware import discover_hardware
from subcortex.models import (
    FEEDBACK_EVENTS,
    BackendError,
    BackendTimeoutError,
    ContextOverflowError,
    DelegationRecord,
    DelegationSkipRecord,
    InferenceRequest,
    MCPToolEvent,
    ModelInfo,
    ModelNotFoundError,
    SubcortexError,
    compute_instruction_hash,
    detect_degenerate_output,
    is_inspection_workload,
)
from subcortex.telemetry import TelemetryStore


_NOT_FOR_CODE = ("embed", "vl", "vision", "llava", "clip", "whisper", "rerank")


def cold_model_rank(name: str) -> tuple[int, str]:
    """Order for picking a model when none is loaded: code models first, then general text
    models; vision, embedding and speech models last. Lower sorts first."""
    low = name.lower()
    parts = set(low.replace(":", "-").replace(".", "-").replace("_", "-").split("-"))
    if any(tag in parts or low.startswith(tag) for tag in _NOT_FOR_CODE):
        return (2, low)
    return (0 if "code" in low else 1, low)


class SubcortexService:
    """High-level orchestration layer for MCP tools, MCP resources, and CLI commands."""

    def __init__(
        self,
        config: SubcortexConfig,
        *,
        telemetry: TelemetryStore | None = None,
        backend: InferenceBackend | None = None,
        session_id: str | None = None,
    ) -> None:
        self.config = config
        self.telemetry = telemetry if telemetry is not None else TelemetryStore(config.db_path)
        self._owns_telemetry = telemetry is None
        self._explicit_backend = backend is not None
        self._backend: InferenceBackend | None = backend
        self.session_id = session_id or uuid.uuid4().hex
        # Row id of the most recent delegation_calls insert, so the protocol layer can link
        # its exact I/O measurement (tool_io) to the call it belongs to.
        self.last_call_id: int | None = None
        self._client_link = ClientSessionLink()
        self._vram_total_mb_cache: int | None = None
        self._vram_probed = False

    def close(self) -> None:
        if self._owns_telemetry:
            self.telemetry.close()

    def _extract_vram_total_mb(self, hardware: Any) -> int | None:
        if getattr(hardware, "host_scope", None) != "local":
            return None
        totals = [
            int(g.vram_total_mb)
            for g in (getattr(hardware, "gpus", None) or [])
            if getattr(g, "vram_total_mb", None) is not None and int(g.vram_total_mb) > 0
        ]
        return sum(totals) if totals else None

    def _get_vram_total_mb(self) -> int | None:
        if not self._vram_probed:
            hw = discover_hardware(self.config.backend_url)
            self._vram_total_mb_cache = self._extract_vram_total_mb(hw)
            self._vram_probed = True
        return self._vram_total_mb_cache

    def get_backend(self, *, force_refresh: bool = False) -> InferenceBackend:
        if self._backend is None or (force_refresh and not self._explicit_backend):
            self._backend = create_backend(self.config)
        return self._backend

    def _choose_recommended_model(
        self,
        models: list[ModelInfo],
        perf_map: dict[str, Any],
    ) -> str | None:
        if self.config.default_model:
            return self.config.default_model
        warm = [m for m in models if m.loaded]
        if warm:
            # Prefer warm model with highest observed tokens/sec, else first warm model.
            warm_sorted = sorted(
                warm,
                key=lambda m: (
                    (perf_map[m.name].avg_tokens_per_sec or 0.0) if m.name in perf_map else 0.0,
                    m.vram_bytes or 0,
                ),
                reverse=True,
            )
            return warm_sorted[0].name
        if models:
            return min(models, key=lambda m: cold_model_rank(m.name)).name
        return None

    def delegation_arm(self) -> tuple[str, str | None]:
        """(arm, client session id) for the session this server is serving."""
        client_sid, _ = self.resolve_client_session()
        return arm_for(client_sid, self.config.holdout_rate), client_sid

    def inventory(self) -> dict[str, Any]:
        """Full inventory: hardware, every model with warm/cold state and rolling performance.

        The MCP `capabilities` tool returns a compact envelope built from this; the CLI and the
        dashboard show it whole.
        """
        hardware = discover_hardware(self.config.backend_url)
        vram_total_mb = self._extract_vram_total_mb(hardware)
        self._vram_total_mb_cache = vram_total_mb
        self._vram_probed = True
        perf_map = self.telemetry.get_rolling_model_performance(
            window=self.config.rolling_perf_window
        )

        backend = self.get_backend(force_refresh=(self.config.backend_type == "auto"))
        reachable = True
        backend_error: str | None = None
        models: list[ModelInfo] = []

        try:
            if isinstance(backend, OllamaBackend):
                models = backend.list_models(vram_total_mb=vram_total_mb)
            else:
                models = backend.list_models()
        except BackendError as exc:
            reachable = False
            backend_error = str(exc)

        recommended = self._choose_recommended_model(models, perf_map)
        warm_models = [m.name for m in models if m.loaded]
        ref_model, ref_pricing = self.config.resolve_pricing()

        arm, _ = self.delegation_arm()
        return {
            "subcortex_version": __version__,
            "delegation": {
                "enabled": arm != HOLDOUT,
                "arm": arm,
                "reason": (
                    "This session is in the randomized holdout: do the work yourself and do not "
                    "call ask. Holdout sessions measure what delegation changes."
                    if arm == HOLDOUT
                    else None
                ),
            },
            "slicer": slicer.availability(),
            "backend": {
                "type": backend.backend_type,
                "configured_type": self.config.backend_type,
                "url": self.config.backend_url,
                "reachable": reachable,
                "error": backend_error,
                "default_model": self.config.default_model or None,
                "recommended_model": recommended,
            },
            "hardware": hardware.to_dict(),
            "warm_models": warm_models,
            "models": [m.to_dict(perf=perf_map.get(m.name)) for m in models],
            "sandbox": {
                "allowed_dirs": [str(p) for p in self.config.effective_allowed_dirs()],
                "max_file_bytes": self.config.max_file_bytes,
                "max_total_bytes": self.config.max_total_bytes,
            },
            "execution_defaults": {
                "default_max_tokens": self.config.default_max_tokens,
                "max_output_tokens": self.config.max_output_tokens,
                "default_num_ctx": self.config.default_num_ctx,
                "context_utilization_limit": self.config.context_utilization_limit,
                "cache_ttl_risk_seconds": self.config.cache_ttl_risk_seconds,
            },
            "reference_pricing": {
                "model": ref_model,
                "input_per_1m_usd": ref_pricing.input_per_1m,
                "output_per_1m_usd": ref_pricing.output_per_1m,
            },
        }

    def _resolve_target_model(self, requested_model: str | None, backend: InferenceBackend) -> str:
        if requested_model and requested_model.strip():
            return requested_model.strip()
        if self.config.default_model:
            return self.config.default_model

        # Prefer an already-loaded warm model to minimize cold-start latency.
        try:
            loaded = backend.get_loaded_models()
            if loaded:
                perf_map = self.telemetry.get_rolling_model_performance(
                    window=self.config.rolling_perf_window
                )
                best_warm = sorted(
                    loaded.values(),
                    key=lambda lm: (
                        (perf_map[lm.name].avg_tokens_per_sec or 0.0)
                        if lm.name in perf_map
                        else 0.0,
                        lm.size_vram_bytes or 0,
                    ),
                    reverse=True,
                )[0]
                return best_warm.name
        except BackendError:
            pass

        # Otherwise the best cold candidate: code models before general or vision models.
        models = backend.list_models()
        if models:
            return min(models, key=lambda m: cold_model_rank(m.name)).name

        raise ModelNotFoundError(
            "No local model specified and no models are available on the configured backend. "
            "Pass `model` explicitly or configure SUBCORTEX_DEFAULT_MODEL."
        )

    def delegate(
        self,
        *,
        instruction: str,
        system_prompt: str | None = None,
        model: str | None = None,
        file_paths: list[str | dict[str, Any]] | None = None,
        output_format: str | dict[str, Any] | None = None,
        task_tag: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        include_line_numbers: bool = True,
        snap_to_symbols: bool = True,
        call_key: str | None = None,
    ) -> dict[str, Any]:
        """Run one local model call over files read by reference, with full telemetry.

        The engine under the MCP `ask` tool, which adds refs, output modes, refusals and caching.
        """
        if not isinstance(instruction, str) or not instruction.strip():
            raise SubcortexError(
                "`instruction` must be a non-empty string.", error_type="invalid_argument"
            )

        if self.config.holdout_rate > 0:
            arm, _ = self.delegation_arm()
            if arm == HOLDOUT:
                # Refuse before any file is read or model is called, so the holdout arm stays clean.
                raise SubcortexError(
                    "Delegation is off for this session (randomized holdout). Do this subtask "
                    "yourself; holdout sessions measure what delegation changes.",
                    error_type="holdout",
                )

        clean_tag = task_tag.strip() if isinstance(task_tag, str) and task_tag.strip() else None
        instruction_clean = instruction.strip()
        instruction_chars = len(instruction_clean)
        instruction_hash = compute_instruction_hash(instruction_clean)
        collapsed = " ".join(instruction_clean.split())
        instruction_preview = (collapsed[:177] + "...") if len(collapsed) > 180 else collapsed
        # "findings": schema-bound, citation-checked output. The model gets a JSON Schema and
        # quoting rules; every finding is checked against the lines subcortex sent it.
        findings_mode = isinstance(output_format, str) and output_format.strip().lower() == "findings"
        if findings_mode:
            include_line_numbers = True  # citations need the numbers
            output_format_label: str | None = "findings"
        elif isinstance(output_format, dict):
            output_format_label = "json_schema"
        elif isinstance(output_format, str) and output_format.strip():
            output_format_label = output_format.strip()[:60]
        else:
            output_format_label = None

        backend = self.get_backend()
        ref_model, ref_pricing = self.config.resolve_pricing()

        t_call_start = time.perf_counter()
        now_epoch = time.time()
        now_iso = datetime.fromtimestamp(now_epoch, tz=timezone.utc).isoformat()

        # 1. Read pass-by-reference files from disk within sandbox
        loaded_files = load_files_from_specs(
            file_paths,
            allowed_dirs=self.config.effective_allowed_dirs(),
            max_file_bytes=self.config.max_file_bytes,
            max_total_bytes=self.config.max_total_bytes,
            max_glob_files=self.config.max_glob_files,
        )
        if snap_to_symbols and loaded_files.chunks:
            # Never hand the model half a function: grow ranges to whole definitions.
            snapped, snap_notes = slicer.snap_chunk_specs(
                loaded_files.chunks, max_file_bytes=self.config.max_file_bytes
            )
            if snapped is not None:
                first_warnings = list(loaded_files.warnings)
                loaded_files = load_files_from_specs(
                    snapped,
                    allowed_dirs=self.config.effective_allowed_dirs(),
                    max_file_bytes=self.config.max_file_bytes,
                    max_total_bytes=self.config.max_total_bytes,
                    max_glob_files=self.config.max_glob_files,
                )
                loaded_files.warnings = first_warnings + snap_notes + [
                    w for w in loaded_files.warnings if w not in first_warnings
                ]

        file_bytes: dict[str, int] = {}
        for chunk in loaded_files.chunks:
            file_bytes[chunk.resolved_path] = file_bytes.get(chunk.resolved_path, 0) + chunk.bytes_read

        # 2. Check rework heuristics before executing (line-range & instruction-hash aware)
        is_rework, rework_reason = self.telemetry.detect_rework(
            session_id=self.session_id,
            task_tag=clean_tag,
            files=loaded_files.canonical_paths,
            file_specs=loaded_files.canonical_file_specs,
            instruction_hash=instruction_hash,
            window_seconds=self.config.rework_window_seconds,
            now=now_epoch,
        )

        # 3. Enforce server-side output token ceiling to prevent unbounded prose bloat
        warnings: list[str] = list(loaded_files.warnings)
        if max_tokens is None:
            effective_max_tokens = self.config.default_max_tokens
        else:
            req_max = int(max_tokens)
            if req_max < 1:
                raise SubcortexError("`max_tokens` must be >= 1.", error_type="invalid_argument")
            if req_max > self.config.max_output_tokens:
                effective_max_tokens = self.config.max_output_tokens
                warnings.append(
                    f"Requested max_tokens ({req_max}) exceeded configured max_output_tokens "
                    f"({self.config.max_output_tokens}); clamped to {effective_max_tokens}."
                )
            else:
                effective_max_tokens = req_max

        target_model = (model or self.config.default_model or "").strip()
        eff_ctx: int | None = None
        ctx_source: str | None = None
        try:
            target_model = self._resolve_target_model(model, backend)

            messages: list[dict[str, str]] = []
            if isinstance(system_prompt, str) and system_prompt.strip():
                messages.append({"role": "system", "content": system_prompt.strip()})

            user_prompt = build_prompt_with_files(
                instruction.strip(),
                loaded_files,
                output_format=None if findings_mode else output_format,
                include_line_numbers=bool(include_line_numbers),
            )
            if findings_mode:
                user_prompt += "\n\n" + FINDINGS_INSTRUCTIONS
            messages.append({"role": "user", "content": user_prompt})

            # 4. Pre-flight context-window gate (fail fast before Ollama silent truncation)
            est_prompt_tokens = conservative_prompt_tokens(messages)
            eff_ctx, ctx_source = backend.resolve_effective_context(
                target_model,
                vram_total_mb=self._get_vram_total_mb(),
            )
            if eff_ctx is not None and eff_ctx > 0:
                budget_tokens = int(eff_ctx * self.config.context_utilization_limit)
                projected_tokens = est_prompt_tokens + effective_max_tokens
                if projected_tokens > budget_tokens:
                    file_breakdown = [
                        {
                            "path": c.display_path,
                            "start_line": c.start_line,
                            "end_line": c.end_line,
                            "lines": c.line_count,
                            "bytes": c.bytes_read,
                            "estimated_tokens": c.estimated_tokens,
                        }
                        for c in loaded_files.chunks
                    ]
                    raise ContextOverflowError(
                        f"Pre-flight context budget exceeded for '{target_model}': "
                        f"estimated {est_prompt_tokens} prompt + {effective_max_tokens} max_tokens "
                        f"= {projected_tokens} tokens > {budget_tokens} budget "
                        f"({int(self.config.context_utilization_limit * 100)}% of {eff_ctx} "
                        f"effective context via {ctx_source or 'unknown'}). "
                        "Retry with narrower 'path:start-end' line slices or a smaller max_tokens.",
                        details={
                            "model": target_model,
                            "effective_context_length": eff_ctx,
                            "effective_context_source": ctx_source,
                            "context_utilization_limit": self.config.context_utilization_limit,
                            "budget_tokens": budget_tokens,
                            "estimated_prompt_tokens": est_prompt_tokens,
                            "effective_max_tokens": effective_max_tokens,
                            "projected_total_tokens": projected_tokens,
                            "overflow_tokens": projected_tokens - budget_tokens,
                            "files": file_breakdown,
                            "hint": "Split large files using 'path:start-end' line ranges or lower max_tokens.",
                        },
                    )

            request = InferenceRequest(
                model=target_model,
                messages=messages,
                temperature=temperature if temperature is not None else self.config.temperature,
                seed=self.config.seed,
                max_tokens=effective_max_tokens,
                output_format=FINDINGS_SCHEMA if findings_mode else output_format,
                timeout_seconds=self.config.timeout_seconds,
                keep_alive=self.config.keep_alive or None,
                # The window the gate above budgeted against; Ollama runs at exactly this size.
                num_ctx=eff_ctx if (eff_ctx is not None and eff_ctx > 0) else None,
            )
            result = backend.chat_stream(request)
        except SubcortexError as exc:
            elapsed_ms = (time.perf_counter() - t_call_start) * 1000.0
            status = "timeout" if isinstance(exc, BackendTimeoutError) else "error"
            self.last_call_id = self.telemetry.record_call(
                DelegationRecord(
                    session_id=self.session_id,
                    timestamp=now_iso,
                    created_at=now_epoch,
                    backend_type=backend.backend_type,
                    backend_url=self.config.backend_url,
                    model=target_model or "(unresolved)",
                    task_tag=clean_tag,
                    status=status,
                    error_type=exc.error_type,
                    error_message=str(exc)[:1000],
                    prompt_tokens=0,
                    completion_tokens=0,
                    tokens_estimated=False,
                    bytes_read_locally=0,
                    bytes_returned_to_cloud=0,
                    files_count=len(loaded_files.chunks),
                    files=loaded_files.canonical_paths,
                    ttft_ms=None,
                    total_latency_ms=elapsed_ms,
                    load_duration_ms=None,
                    tokens_per_sec=None,
                    cold_start=False,
                    reference_model=ref_model,
                    estimated_cost_usd=0.0,
                    cloud_reingestion_cost_usd=0.0,
                    net_cost_avoided_usd=0.0,
                    context_bloat=False,
                    cache_ttl_risk=(elapsed_ms / 1000.0) > self.config.cache_ttl_risk_seconds,
                    degenerate_output=False,
                    degenerate_reason=None,
                    is_rework=is_rework,
                    rework_reason=rework_reason,
                    instruction_chars=instruction_chars,
                    instruction_preview=instruction_preview,
                    instruction_hash=instruction_hash,
                    output_format=output_format_label,
                    file_specs=loaded_files.canonical_file_specs,
                    file_bytes=file_bytes,
                    num_ctx=eff_ctx,
                    num_ctx_source=ctx_source,
                )
            )
            raise

        citation_report: dict[str, Any] | None = None
        if findings_mode:
            citation_report = verify_findings(result.content, loaded_files.chunks)
            # Only verified findings go back to the cloud; dropped ones are listed, not returned.
            result.content = json.dumps({"findings": citation_report["findings"]}, ensure_ascii=False)
            if citation_report["dropped"]:
                warnings.append(
                    f"Dropped {len(citation_report['dropped'])} of {citation_report['total']} findings "
                    "whose quotes did not check out against the cited lines."
                )
        bytes_returned = len(result.content.encode("utf-8"))
        estimated_cost = ref_pricing.estimate_cost(result.prompt_tokens, result.completion_tokens)
        returned_tokens = (
            result.completion_tokens
            if (bytes_returned > 0 and result.completion_tokens > 0)
            else (math.ceil(bytes_returned / 4.0) if bytes_returned > 0 else 0)
        )
        cloud_reingestion_cost = ref_pricing.estimate_input_cost(returned_tokens)

        compression = (
            round(loaded_files.total_bytes / bytes_returned, 2)
            if (loaded_files.total_bytes > 0 and bytes_returned > 0)
            else None
        )
        context_bloat = (
            is_inspection_workload(clean_tag, loaded_files.total_bytes)
            and bytes_returned > loaded_files.total_bytes
        )
        if context_bloat:
            warnings.append(
                f"Context bloat detected: returned {bytes_returned} bytes vs "
                f"{loaded_files.total_bytes} bytes read locally (compression {compression}x). "
                "Avoided-cost credit zeroed; pass a tighter max_tokens budget or structured output."
            )

        degenerate_output, degenerate_reason = detect_degenerate_output(
            result.content,
            result.completion_tokens,
            output_format=FINDINGS_SCHEMA if findings_mode else output_format,
        )
        if citation_report is not None and not degenerate_output:
            cite_reason = citation_degenerate_reason(citation_report)
            if cite_reason:
                degenerate_output, degenerate_reason = True, cite_reason
        if degenerate_output:
            warnings.append(
                f"Degenerate output detected ({degenerate_reason}: {result.completion_tokens} tokens, "
                f"{bytes_returned} bytes). Avoided-cost credit zeroed."
            )

        # Honest net savings: zero avoided cloud credit on rework, bloated, or degenerate outputs.
        if is_rework or context_bloat or degenerate_output:
            net_cost_avoided = -cloud_reingestion_cost
        else:
            net_cost_avoided = estimated_cost - cloud_reingestion_cost

        cache_ttl_risk = (result.total_latency_ms / 1000.0) > self.config.cache_ttl_risk_seconds
        if cache_ttl_risk:
            warnings.append(
                f"Latency ({result.total_latency_ms / 1000.0:.1f}s) exceeded "
                f"cache_ttl_risk_seconds ({self.config.cache_ttl_risk_seconds:.0f}s); "
                "cloud prompt cache may have expired."
            )

        self.last_call_id = self.telemetry.record_call(
            DelegationRecord(
                session_id=self.session_id,
                timestamp=now_iso,
                created_at=now_epoch,
                backend_type=backend.backend_type,
                backend_url=self.config.backend_url,
                model=result.model,
                task_tag=clean_tag,
                status="ok",
                error_type=None,
                error_message=None,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                tokens_estimated=result.tokens_estimated,
                bytes_read_locally=loaded_files.total_bytes,
                bytes_returned_to_cloud=bytes_returned,
                files_count=len(loaded_files.chunks),
                files=loaded_files.canonical_paths,
                ttft_ms=result.ttft_ms,
                total_latency_ms=result.total_latency_ms,
                load_duration_ms=result.load_duration_ms,
                tokens_per_sec=result.tokens_per_sec,
                cold_start=result.cold_start,
                reference_model=ref_model,
                estimated_cost_usd=estimated_cost,
                cloud_reingestion_cost_usd=cloud_reingestion_cost,
                net_cost_avoided_usd=net_cost_avoided,
                context_bloat=context_bloat,
                cache_ttl_risk=cache_ttl_risk,
                degenerate_output=degenerate_output,
                degenerate_reason=degenerate_reason,
                is_rework=is_rework,
                rework_reason=rework_reason,
                instruction_chars=instruction_chars,
                instruction_preview=instruction_preview,
                instruction_hash=instruction_hash,
                output_format=output_format_label,
                file_specs=loaded_files.canonical_file_specs,
                finish_reason=result.finish_reason,
                file_bytes=file_bytes,
                num_ctx=eff_ctx,
                num_ctx_source=ctx_source,
                citations_total=citation_report["total"] if citation_report else None,
                citations_verified=citation_report["verified"] if citation_report else None,
                call_key=call_key,
            )
        )

        response_extra: dict[str, Any] = {}
        if citation_report is not None:
            response_extra["citations"] = {
                "parsed": citation_report["parsed"],
                "total": citation_report["total"],
                "verified": citation_report["verified"],
                "verified_rate": citation_report["verified_rate"],
                "dropped": citation_report["dropped"],
            }
        return {
            **response_extra,
            "response": result.content,
            "model": result.model,
            "backend_type": backend.backend_type,
            "task_tag": clean_tag,
            "finish_reason": result.finish_reason,
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
                "tokens_estimated": result.tokens_estimated,
                "effective_max_tokens": effective_max_tokens,
                "num_ctx": eff_ctx,
                "num_ctx_source": ctx_source,
            },
            "performance": {
                "ttft_ms": round(result.ttft_ms, 1) if result.ttft_ms is not None else None,
                "total_latency_ms": round(result.total_latency_ms, 1),
                "load_duration_ms": round(result.load_duration_ms, 1)
                if result.load_duration_ms is not None
                else None,
                "tokens_per_sec": round(result.tokens_per_sec, 2)
                if result.tokens_per_sec is not None
                else None,
                "cold_start": result.cold_start,
                "cache_ttl_risk": cache_ttl_risk,
            },
            "context_avoidance": {
                "files_read": loaded_files.display_paths,
                "files_count": len(loaded_files.chunks),
                "bytes_read_locally": loaded_files.total_bytes,
                "bytes_returned_to_cloud": bytes_returned,
                "net_bytes_saved_from_cloud": loaded_files.total_bytes - bytes_returned,
                "compression_ratio": compression,
                "context_bloat": context_bloat,
            },
            "roi": {
                "reference_model": ref_model,
                "estimated_cloud_cost_avoided_usd": round(estimated_cost, 6),
                "cloud_reingestion_cost_usd": round(cloud_reingestion_cost, 6),
                "net_cloud_cost_avoided_usd": round(net_cost_avoided, 6),
            },
            "quality_signals": {
                "is_rework": is_rework,
                "rework_reason": rework_reason,
                "context_bloat": context_bloat,
                "cache_ttl_risk": cache_ttl_risk,
                "degenerate_output": degenerate_output,
                "degenerate_reason": degenerate_reason,
            },
            "warnings": warnings,
        }

    def feedback(
        self,
        *,
        event: Any,
        reason_code: Any,
        call_ids: Any = None,
        files: Any = None,
        task_class: Any = None,
        note: Any = None,
    ) -> dict[str, Any]:
        """v2 `feedback`: accept, reject or escalate ask results by call_id, or record a skip.

        Reason codes are a closed set per event (models.FEEDBACK_EVENTS). reject / escalate zero
        the named calls' success in the ledger; accept counts toward strict success; skip records
        work deliberately kept in the cloud.
        """
        ev = event.strip().lower() if isinstance(event, str) else ""
        if ev not in FEEDBACK_EVENTS:
            raise SubcortexError(
                f"`event` must be one of: {', '.join(FEEDBACK_EVENTS)}.", error_type="invalid_argument"
            )
        rc = reason_code.strip().lower() if isinstance(reason_code, str) else ""
        if rc not in FEEDBACK_EVENTS[ev]:
            raise SubcortexError(
                f"reason_code for '{ev}' must be one of: {', '.join(FEEDBACK_EVENTS[ev])}.",
                error_type="invalid_argument",
            )

        def str_list(value: Any, name: str, cap: int) -> list[str]:
            if value is None:
                return []
            if not isinstance(value, list):
                raise SubcortexError(f"`{name}` must be an array of strings.", error_type="invalid_argument")
            return [v.strip()[:300] for v in value[:cap] if isinstance(v, str) and v.strip()]

        keys = str_list(call_ids, "call_ids", 50)
        clean_files = str_list(files, "files", 50)
        if ev != "skip" and not keys:
            raise SubcortexError(f"'{ev}' needs the call_ids it judges.", error_type="invalid_argument")
        clean_class = task_class.strip()[:60] if isinstance(task_class, str) and task_class.strip() else None
        clean_note = note.strip()[:500] if isinstance(note, str) and note.strip() else None
        known = self.telemetry.known_call_keys(keys)

        now_epoch = time.time()
        skip_id: int | None = None
        if ev == "skip":
            skip_id = self.telemetry.record_skip(
                DelegationSkipRecord(
                    session_id=self.session_id,
                    timestamp=datetime.fromtimestamp(now_epoch, tz=timezone.utc).isoformat(),
                    created_at=now_epoch,
                    reason_code=rc,
                    task_tag=clean_class,
                    candidate_files=clean_files,
                    note=clean_note,
                )
            )
        row_id = self.telemetry.record_feedback(
            session_id=self.session_id,
            created_at=now_epoch,
            event=ev,
            reason_code=rc,
            call_keys=keys,
            files=clean_files,
            task_class=clean_class,
            note=clean_note,
            skip_id=skip_id,
        )
        out: dict[str, Any] = {"recorded": True, "id": row_id, "event": ev, "reason_code": rc}
        if keys:
            out["matched_calls"] = len(known)
            unknown = [k for k in keys if k not in known]
            if unknown:
                out["unknown_call_ids"] = unknown
        if skip_id is not None:
            out["skip_id"] = skip_id
        return out

    def telemetry_stats(
        self,
        *,
        period: str = "session",
        model: str | None = None,
        task_tag: str | None = None,
    ) -> dict[str, Any]:
        """Return session, daily, weekly, or all-time ROI & performance telemetry."""
        stats = self.telemetry.get_stats(
            period=period,
            session_id=self.session_id if period == "session" else None,
            model=model,
            task_tag=task_tag,
        )
        ref_model, ref_pricing = self.config.resolve_pricing()
        stats["reference_pricing"] = {
            "model": ref_model,
            "input_per_1m_usd": ref_pricing.input_per_1m,
            "output_per_1m_usd": ref_pricing.output_per_1m,
        }
        stats["db_path"] = str(self.config.db_path)
        return stats

    def record_tool_event(
        self,
        *,
        tool_name: str,
        status: str,
        latency_ms: float,
        error_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record an MCP tool invocation event in telemetry (best-effort)."""
        now_epoch = time.time()
        now_iso = datetime.fromtimestamp(now_epoch, tz=timezone.utc).isoformat()
        try:
            self.telemetry.record_tool_event(
                MCPToolEvent(
                    session_id=self.session_id,
                    timestamp=now_iso,
                    created_at=now_epoch,
                    tool_name=tool_name,
                    status=status,
                    latency_ms=round(latency_ms, 2),
                    error_type=error_type,
                    metadata=metadata or {},
                )
            )
        except Exception:
            # Never fail an MCP tool call because auxiliary event logging errored.
            return

    def resolve_client_session(self) -> tuple[str | None, str | None]:
        """Client (e.g. Claude Code) session id this server is serving, and how it was found."""
        try:
            return self._client_link.resolve(self.telemetry)
        except Exception:
            return None, None

    def record_tool_io(
        self,
        *,
        tool_name: str,
        status: str,
        accepted_at: float,
        returned_at: float,
        blocked_seconds: float,
        args_bytes: int,
        result_bytes: int,
        call_id: int | None = None,
        skip_id: int | None = None,
    ) -> None:
        """Record exact protocol-boundary I/O and timing for one tool call (best-effort)."""
        client_sid, via = self.resolve_client_session()
        try:
            self.telemetry.record_tool_io(
                server_session_id=self.session_id,
                client_session_id=client_sid,
                client_session_via=via,
                tool_name=tool_name,
                status=status,
                accepted_at=accepted_at,
                returned_at=returned_at,
                blocked_seconds=blocked_seconds,
                args_bytes=args_bytes,
                result_bytes=result_bytes,
                call_id=call_id,
                skip_id=skip_id,
            )
        except Exception:
            return

    def ask(self, **kwargs: Any) -> dict[str, Any]:
        """v2 `ask`: see subcortex.ask.run_ask."""
        from subcortex.ask import run_ask

        return run_ask(self, **kwargs)

    def edit(self, **kwargs: Any) -> dict[str, Any]:
        """v2 `edit`: verified local editing with syntax + test check and atomic rollback."""
        from subcortex.edit import run_edit

        return run_edit(self, **kwargs)

    def capabilities(self) -> dict[str, Any]:
        """v2 `capabilities` envelope: see subcortex.capabilities."""
        from subcortex.capabilities import build_capabilities

        return build_capabilities(self)

    def stats(self, *, window: Any = "session", by: Any = None, baseline: Any = "both") -> dict[str, Any]:
        """v2 `stats`: the outcome ledger (without per-call rows) and, when client telemetry
        exists, the holdout comparison of cost per outcome."""
        from subcortex.ledger import GROUP_BY, WINDOW_SECONDS

        win = str(window or "session")
        if win not in {"session", *WINDOW_SECONDS}:
            raise SubcortexError(
                f"`window` must be session or one of {', '.join(WINDOW_SECONDS)}.", error_type="invalid_argument"
            )
        if by is not None and by not in GROUP_BY:
            raise SubcortexError(f"`by` must be one of {', '.join(GROUP_BY)}.", error_type="invalid_argument")
        base = str(baseline or "both").upper()
        if base not in {"B1", "B2", "BOTH"}:
            raise SubcortexError("`baseline` must be B1, B2 or both.", error_type="invalid_argument")
        client_sid, _ = self.resolve_client_session()
        report = self.get_outcome_ledger(window=win, by=by, client_session_id=client_sid if win == "session" else None)
        report.pop("calls", None)
        if base != "BOTH":
            drop = "B2" if base == "B1" else "B1"
            for part in [report.get("totals") or {}, *(report.get("groups") or [])]:
                part.pop(drop, None)
            report.get("baselines", {}).pop(drop, None)
        if win != "session":
            from subcortex.outcomes import build_outcomes_report

            outcomes = build_outcomes_report(self.telemetry, self.config, window=win)
            if outcomes["sessions"]:
                report["outcomes"] = {"arms": outcomes["arms"], "comparison": outcomes["comparison"]}
        return report

    def get_outcome_ledger(
        self,
        *,
        window: str = "all",
        by: str | None = None,
        client_session_id: str | None = None,
    ) -> dict[str, Any]:
        """Phase 0 outcome ledger: per-call N, Θ and N_total against B1 and B2."""
        from subcortex.ledger import build_ledger_report

        return build_ledger_report(
            self.telemetry,
            self.config,
            window=window,
            by=by,
            client_session_id=client_session_id,
        )

    def outline_files(self, file_paths: list[str | dict[str, Any]] | None) -> dict[str, Any]:
        """Symbols with line ranges for each file. Deterministic; no model is called.

        Paths go through the same sandbox as ask. A `path:start-end` entry limits the
        result to symbols overlapping that range.
        """
        if not file_paths:
            raise SubcortexError("`file_paths` must list at least one file.", error_type="invalid_argument")
        loaded = load_files_from_specs(
            file_paths,
            allowed_dirs=self.config.effective_allowed_dirs(),
            max_file_bytes=self.config.max_file_bytes,
            max_total_bytes=self.config.max_total_bytes,
            max_glob_files=self.config.max_glob_files,
        )
        files: list[dict[str, Any]] = []
        missing_grammar = False
        for chunk in loaded.chunks:
            try:
                raw = Path(chunk.resolved_path).read_bytes()
            except OSError as exc:
                loaded.warnings.append(f"Could not read {chunk.display_path}: {exc}")
                continue
            truncated = len(raw) > self.config.max_file_bytes
            text = raw[: self.config.max_file_bytes].decode("utf-8", errors="replace")
            outline = slicer.outline_text(chunk.resolved_path, text)
            symbols = outline.symbols
            if chunk.start_line is not None:
                lo, hi = chunk.start_line, chunk.end_line or outline.lines
                symbols = [s for s in symbols if s.line_start <= hi and s.line_end >= lo]
            if outline.backend == slicer.NONE and outline.language is not None:
                missing_grammar = True
            files.append(
                {
                    "path": chunk.display_path,
                    "language": outline.language,
                    "backend": outline.backend,
                    "lines": outline.lines,
                    "has_errors": outline.has_errors,
                    "truncated": truncated,
                    "symbols": [
                        {
                            "name": s.qualname or s.name,
                            "kind": s.kind,
                            "line_start": s.line_start,
                            "line_end": s.line_end,
                            "signature": s.signature,
                        }
                        for s in symbols
                    ],
                }
            )
        result: dict[str, Any] = {"files": files}
        if loaded.warnings:
            result["warnings"] = loaded.warnings
        if missing_grammar:
            result["install_hint"] = slicer.availability()["install_hint"]
        return result

    def get_outcomes(self, *, window: str = "30d") -> dict[str, Any]:
        """Per-session fully loaded cost per outcome and the holdout comparison."""
        from subcortex.outcomes import build_outcomes_report

        return build_outcomes_report(self.telemetry, self.config, window=window)

    def get_dashboard_analytics(
        self,
        *,
        period: str = "7d",
        session_id: str | None = None,
        model: str | None = None,
        task_tag: str | None = None,
        status: str | None = None,
        rework_only: bool = False,
        bucket: str | None = None,
    ) -> dict[str, Any]:
        """Return full analytics payload enriched with config/pricing metadata for the web UI."""
        data = self.telemetry.get_dashboard_analytics(
            period=period,
            session_id=session_id,
            model=model,
            task_tag=task_tag,
            status=status,
            rework_only=rework_only,
            bucket=bucket,
        )
        ref_model, ref_pricing = self.config.resolve_pricing()
        data["reference_pricing"] = {
            "model": ref_model,
            "input_per_1m_usd": ref_pricing.input_per_1m,
            "output_per_1m_usd": ref_pricing.output_per_1m,
        }
        data["pricing_table"] = {
            name: {
                "input_per_1m_usd": p.input_per_1m,
                "output_per_1m_usd": p.output_per_1m,
            }
            for name, p in sorted(self.config.pricing_table.items())
        }
        data["db_path"] = str(self.config.db_path)
        data["subcortex_version"] = __version__
        data["backend_url"] = self.config.backend_url
        data["backend_type"] = self.config.backend_type
        return data
