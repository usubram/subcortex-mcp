"""Prometheus text-exposition metrics renderer and optional standalone metrics server."""

from __future__ import annotations

import http.server
import threading
from typing import Any

from subcortex import __version__
from subcortex.telemetry import TelemetryStore


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt_labels(**labels: str) -> str:
    if not labels:
        return ""
    pairs = [f'{k}="{_escape_label(str(v))}"' for k, v in labels.items()]
    return "{" + ",".join(pairs) + "}"


def render_prometheus_metrics(telemetry: TelemetryStore) -> str:
    """Render Prometheus text exposition format (0.0.4) from persisted telemetry."""
    agg = telemetry.get_prometheus_aggregates()
    groups: list[dict[str, Any]] = agg["groups"]
    skips: list[dict[str, Any]] = agg.get("skips", [])
    model_perf = agg["model_perf"]

    lines: list[str] = [
        "# HELP subcortex_build_info Build metadata for subcortex-mcp.",
        "# TYPE subcortex_build_info gauge",
        f'subcortex_build_info{{version="{_escape_label(__version__)}"}} 1',
        "",
        "# HELP subcortex_delegation_calls_total Total local LLM delegation calls.",
        "# TYPE subcortex_delegation_calls_total counter",
    ]
    for g in groups:
        lbl = _fmt_labels(model=g["model"], task_tag=g["task_tag"], status=g["status"])
        lines.append(f"subcortex_delegation_calls_total{lbl} {int(g['calls'])}")

    lines.extend(
        [
            "",
            "# HELP subcortex_rework_calls_total Delegation calls flagged as potential rework.",
            "# TYPE subcortex_rework_calls_total counter",
        ]
    )
    for g in groups:
        if int(g["rework_calls"] or 0) > 0:
            lbl = _fmt_labels(model=g["model"], task_tag=g["task_tag"])
            lines.append(f"subcortex_rework_calls_total{lbl} {int(g['rework_calls'])}")

    lines.extend(
        [
            "",
            "# HELP subcortex_cold_starts_total Delegation calls that triggered a model cold start.",
            "# TYPE subcortex_cold_starts_total counter",
        ]
    )
    for g in groups:
        if int(g["cold_starts"] or 0) > 0:
            lbl = _fmt_labels(model=g["model"])
            lines.append(f"subcortex_cold_starts_total{lbl} {int(g['cold_starts'])}")

    lines.extend(
        [
            "",
            "# HELP subcortex_tokens_total Total tokens processed locally.",
            "# TYPE subcortex_tokens_total counter",
        ]
    )
    for g in groups:
        lbl_in = _fmt_labels(model=g["model"], task_tag=g["task_tag"], direction="prompt")
        lbl_out = _fmt_labels(model=g["model"], task_tag=g["task_tag"], direction="completion")
        lines.append(f"subcortex_tokens_total{lbl_in} {int(g['prompt_tokens'])}")
        lines.append(f"subcortex_tokens_total{lbl_out} {int(g['completion_tokens'])}")

    lines.extend(
        [
            "",
            "# HELP subcortex_bytes_read_locally_total Bytes read directly from disk into local LLM prompts.",
            "# TYPE subcortex_bytes_read_locally_total counter",
        ]
    )
    for g in groups:
        lbl = _fmt_labels(model=g["model"], task_tag=g["task_tag"])
        lines.append(f"subcortex_bytes_read_locally_total{lbl} {int(g['bytes_read_locally'])}")

    lines.extend(
        [
            "",
            "# HELP subcortex_bytes_returned_to_cloud_total Bytes returned from local LLM to cloud LLM.",
            "# TYPE subcortex_bytes_returned_to_cloud_total counter",
        ]
    )
    for g in groups:
        lbl = _fmt_labels(model=g["model"], task_tag=g["task_tag"])
        lines.append(f"subcortex_bytes_returned_to_cloud_total{lbl} {int(g['bytes_returned_to_cloud'])}")

    lines.extend(
        [
            "",
            "# HELP subcortex_estimated_cost_avoided_usd_total Estimated frontier cloud API spend avoided (USD).",
            "# TYPE subcortex_estimated_cost_avoided_usd_total counter",
        ]
    )
    for g in groups:
        lbl = _fmt_labels(model=g["model"], task_tag=g["task_tag"])
        lines.append(f"subcortex_estimated_cost_avoided_usd_total{lbl} {float(g['estimated_cost_usd']):.6f}")

    lines.extend(
        [
            "",
            "# HELP subcortex_cloud_reingestion_cost_usd_total Estimated cloud input cost of ingesting returned local responses (USD).",
            "# TYPE subcortex_cloud_reingestion_cost_usd_total counter",
        ]
    )
    for g in groups:
        lbl = _fmt_labels(model=g["model"], task_tag=g["task_tag"])
        lines.append(
            f"subcortex_cloud_reingestion_cost_usd_total{lbl} {float(g.get('cloud_reingestion_cost_usd') or 0.0):.6f}"
        )

    lines.extend(
        [
            "",
            "# HELP subcortex_context_bloat_calls_total Inspection calls where returned bytes exceeded local bytes read.",
            "# TYPE subcortex_context_bloat_calls_total counter",
        ]
    )
    for g in groups:
        if int(g.get("bloat_calls") or 0) > 0:
            lbl = _fmt_labels(model=g["model"], task_tag=g["task_tag"])
            lines.append(f"subcortex_context_bloat_calls_total{lbl} {int(g['bloat_calls'])}")

    lines.extend(
        [
            "",
            "# HELP subcortex_degenerate_outputs_total Calls flagged as empty, tiny, or refusal degenerate outputs.",
            "# TYPE subcortex_degenerate_outputs_total counter",
        ]
    )
    for g in groups:
        if int(g.get("degenerate_calls") or 0) > 0:
            lbl = _fmt_labels(model=g["model"], task_tag=g["task_tag"])
            lines.append(f"subcortex_degenerate_outputs_total{lbl} {int(g['degenerate_calls'])}")

    lines.extend(
        [
            "",
            "# HELP subcortex_cache_ttl_risk_calls_total Calls exceeding the cloud prompt-cache TTL latency risk threshold.",
            "# TYPE subcortex_cache_ttl_risk_calls_total counter",
        ]
    )
    for g in groups:
        if int(g.get("cache_ttl_risk_calls") or 0) > 0:
            lbl = _fmt_labels(model=g["model"], task_tag=g["task_tag"])
            lines.append(
                f"subcortex_cache_ttl_risk_calls_total{lbl} {int(g['cache_ttl_risk_calls'])}"
            )

    lines.extend(
        [
            "",
            "# HELP subcortex_delegation_skips_total Recorded skipped local delegations by reason_code.",
            "# TYPE subcortex_delegation_skips_total counter",
        ]
    )
    for s in skips:
        lbl = _fmt_labels(reason_code=s["reason_code"])
        lines.append(f"subcortex_delegation_skips_total{lbl} {int(s['skips'])}")

    lines.extend(
        [
            "",
            "# HELP subcortex_latency_ms_sum Total wall-clock latency across delegation calls (ms).",
            "# TYPE subcortex_latency_ms_sum counter",
        ]
    )
    for g in groups:
        lbl = _fmt_labels(model=g["model"], status=g["status"])
        lines.append(f"subcortex_latency_ms_sum{lbl} {float(g['latency_sum_ms']):.2f}")

    lines.extend(
        [
            "",
            "# HELP subcortex_model_rolling_tokens_per_sec Rolling average generation throughput per model.",
            "# TYPE subcortex_model_rolling_tokens_per_sec gauge",
        ]
    )
    for model_name, perf in sorted(model_perf.items()):
        if perf.avg_tokens_per_sec is not None:
            lbl = _fmt_labels(model=model_name)
            lines.append(
                f"subcortex_model_rolling_tokens_per_sec{lbl} {perf.avg_tokens_per_sec:.3f}"
            )

    lines.extend(
        [
            "",
            "# HELP subcortex_model_rolling_ttft_ms Rolling average Time-to-First-Token per model (ms).",
            "# TYPE subcortex_model_rolling_ttft_ms gauge",
        ]
    )
    for model_name, perf in sorted(model_perf.items()):
        if perf.avg_ttft_ms is not None:
            lbl = _fmt_labels(model=model_name)
            lines.append(f"subcortex_model_rolling_ttft_ms{lbl} {perf.avg_ttft_ms:.2f}")

    lines.append("")
    return "\n".join(lines)


class StandaloneMetricsServer:
    """Optional background HTTP server serving /metrics in stdio mode."""

    def __init__(self, telemetry: TelemetryStore, host: str, port: int) -> None:
        self.telemetry = telemetry
        self.host = host
        self.port = port
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> int:
        telemetry_ref = self.telemetry

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path.split("?", 1)[0] == "/metrics":
                    body = render_prometheus_metrics(telemetry_ref).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = http.server.ThreadingHTTPServer((self.host, self.port), _Handler)
        bound_port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="subcortex-metrics",
            daemon=True,
        )
        self._thread.start()
        return bound_port

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
