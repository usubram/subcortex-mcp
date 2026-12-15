"""CLI binary entrypoint (`subcortex` / `subcortex-mcp`)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import webbrowser
from typing import Any

from subcortex import __version__
from subcortex.config import load_config
from subcortex.dashboard import DashboardServer
from subcortex.mcp_server import StreamableHTTPMCPServer, serve_stdio
from subcortex.service import SubcortexService


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.WARNING)
    logging.basicConfig(
        stream=sys.stderr,
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def _print_stats_table(stats: dict[str, Any]) -> None:
    summary = stats["summary"]
    ref = stats.get("reference_pricing", {})
    print(f"subcortex ROI & Telemetry ({stats['period']})")
    print("=" * 64)
    print(f"Telemetry DB : {stats.get('db_path')}")
    print(
        f"Ref Pricing  : {ref.get('model')} "
        f"(${ref.get('input_per_1m_usd')}/1M in, ${ref.get('output_per_1m_usd')}/1M out)"
    )
    print("-" * 64)
    total = summary["total_calls"]
    ok = summary["successful_calls"]
    errs = summary["error_calls"]
    tos = summary["timeout_calls"]
    sr = f"{summary['success_rate'] * 100:.1f}%" if summary["success_rate"] is not None else "n/a"
    rw = f"{summary['rework_rate'] * 100:.1f}%" if summary["rework_rate"] is not None else "n/a"
    fpy = (
        f"{summary['first_pass_yield'] * 100:.1f}%"
        if summary.get("first_pass_yield") is not None
        else "n/a"
    )
    q_yield = (
        f"{summary['quality_adjusted_yield'] * 100:.1f}%"
        if summary.get("quality_adjusted_yield") is not None
        else "n/a"
    )
    print(f"Calls        : {total} total ({ok} ok, {errs} error, {tos} timeout | success {sr})")
    print(
        f"Quality      : first-pass {fpy} (adj {q_yield}), {summary['rework_calls']} rework ({rw}), "
        f"{summary.get('bloat_calls', 0)} bloat, {summary.get('degenerate_calls', 0)} degen, "
        f"{summary['cold_start_calls']} cold, {summary.get('cache_ttl_risk_calls', 0)} ttl-risk"
    )
    print(
        f"Tokens       : {summary['total_tokens']:,} total "
        f"({summary['prompt_tokens']:,} prompt / {summary['completion_tokens']:,} completion)"
    )
    comp = (
        f"{summary['context_compression_ratio']}x"
        if summary["context_compression_ratio"] is not None
        else "n/a"
    )
    net_bytes = summary.get(
        "net_bytes_saved_from_cloud",
        summary["bytes_read_locally"] - summary["bytes_returned_to_cloud"],
    )
    net_bytes_sign = "+" if net_bytes >= 0 else "-"
    print(
        f"Context Offl : {_format_bytes(summary['bytes_read_locally'])} read locally -> "
        f"{_format_bytes(summary['bytes_returned_to_cloud'])} returned "
        f"(net {net_bytes_sign}{_format_bytes(abs(net_bytes))}, {comp})"
    )
    net_usd = summary.get("net_cloud_cost_avoided_usd", summary["estimated_cloud_cost_avoided_usd"])
    reing_usd = summary.get("cloud_reingestion_cost_usd", 0.0)
    print(
        f"Est. Savings : ${net_usd:.4f} net "
        f"(${summary['estimated_cloud_cost_avoided_usd']:.4f} gross - "
        f"${reing_usd:.4f} cloud re-ingest USD)"
    )
    avg_tps = (
        f"{summary['avg_tokens_per_sec']:.1f} tok/s"
        if summary["avg_tokens_per_sec"] is not None
        else "n/a"
    )
    avg_ttft = (
        f"{summary['avg_ttft_ms']:.1f} ms" if summary["avg_ttft_ms"] is not None else "n/a"
    )
    avg_lat = (
        f"{summary['avg_latency_ms']:.1f} ms" if summary["avg_latency_ms"] is not None else "n/a"
    )
    print(f"Performance  : avg {avg_tps} | avg TTFT {avg_ttft} | avg latency {avg_lat}")

    by_model = stats.get("by_model") or []
    if by_model:
        print("\nBy Model:")
        print(
            f"  {'Model':<28} {'Calls':>5} {'Tok/s':>7} {'TTFT(ms)':>9} {'Rework':>6} {'Net($)':>10}"
        )
        for row in by_model:
            tps_s = f"{row['avg_tokens_per_sec']:.1f}" if row["avg_tokens_per_sec"] is not None else "-"
            ttft_s = f"{row['avg_ttft_ms']:.0f}" if row["avg_ttft_ms"] is not None else "-"
            net_row = row.get("net_cloud_cost_avoided_usd", row["estimated_cloud_cost_avoided_usd"])
            print(
                f"  {row['model'][:28]:<28} {row['calls']:>5} {tps_s:>7} {ttft_s:>9} "
                f"{row['rework_calls']:>6} {net_row:>10.4f}"
            )

    by_tag = stats.get("by_task_tag") or []
    if by_tag:
        print("\nBy Task Tag:")
        print(
            f"  {'Task Tag':<22} {'Calls':>5} {'Rework':>6} {'Read Local':>11} {'Net($)':>9} {'Verdict':<14}"
        )
        for row in by_tag:
            net_row = row.get("net_cloud_cost_avoided_usd", row["estimated_cloud_cost_avoided_usd"])
            verdict = row.get("verdict") or "-"
            print(
                f"  {row['task_tag'][:22]:<22} {row['calls']:>5} {row['rework_calls']:>6} "
                f"{_format_bytes(row['bytes_read_locally']):>11} "
                f"{net_row:>9.4f} {verdict:<14}"
            )

    skips = stats.get("skips") or {}
    if skips.get("total_skips", 0) > 0:
        print(f"\nSkipped Delegations ({skips['total_skips']} total):")
        for item in skips.get("by_reason") or []:
            print(f"  {item['reason_code']:<24} {item['count']:>5}")


def _print_capabilities(caps: dict[str, Any]) -> None:
    backend = caps["backend"]
    hw = caps["hardware"]
    print(f"subcortex Capabilities (v{caps['subcortex_version']})")
    print("=" * 64)
    print(
        f"Backend      : {backend['type']} @ {backend['url']} "
        f"({'reachable' if backend['reachable'] else 'UNREACHABLE'})"
    )
    if backend.get("error"):
        print(f"Backend Error: {backend['error']}")
    print(f"Recommended  : {backend.get('recommended_model') or '(none)'}")
    print(f"Host Scope   : {hw['host_scope']} ({hw['platform']})")
    if hw.get("ram_total_mb"):
        print(
            f"System RAM   : {hw['ram_total_mb']} MiB total "
            f"({hw.get('ram_available_mb')} MiB available)"
        )
    for gpu in hw.get("gpus") or []:
        print(
            f"GPU [{gpu['index']}]      : {gpu['name']} "
            f"(VRAM: {gpu.get('vram_free_mb')} / {gpu.get('vram_total_mb')} MiB free)"
        )
    for note in hw.get("notes") or []:
        print(f"Note         : {note}")

    models = caps.get("models") or []
    if models:
        print("\nModels:")
        print(
            f"  {'Name':<24} {'State':<5} {'Tier':<7} {'Params':<7} {'Quant':<7} {'EffCtx':>7} {'GPU%':>5} {'Tok/s':>6}"
        )
        for m in models:
            perf = m.get("observed_performance") or {}
            tps_s = (
                f"{perf['avg_tokens_per_sec']:.1f}"
                if perf.get("avg_tokens_per_sec") is not None
                else "-"
            )
            eff_ctx = m.get("effective_context_length") or m.get("context_window")
            ctx_s = str(eff_ctx) if eff_ctx else "-"
            gpu_s = f"{m['gpu_offload_pct']:.0f}%" if m.get("gpu_offload_pct") is not None else "-"
            tier_s = str(m.get("capability_tier") or "-")
            print(
                f"  {m['name'][:24]:<24} {m['state']:<5} {tier_s:<7} "
                f"{(m.get('parameter_size') or '-'):<7} "
                f"{(m.get('quantization') or '-'):<7} {ctx_s:>7} {gpu_s:>5} {tps_s:>6}"
            )
    else:
        print("\nNo models discovered.")


def _add_serve_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default=None,
        help="MCP transport mode (default: stdio or SUBCORTEX_TRANSPORT).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Bind host for Streamable HTTP transport (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port for Streamable HTTP transport (default: 8765).",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=None,
        help="Optional standalone Prometheus /metrics port when running in stdio mode.",
    )
    parser.add_argument(
        "--no-metrics",
        action="store_true",
        help="Disable Prometheus /metrics endpoint.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to TOML configuration file (overrides XDG config path).",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Logging level written to stderr (DEBUG, INFO, WARNING, ERROR).",
    )


def _run_serve(args: argparse.Namespace) -> int:
    config = load_config(config_path=args.config)
    if args.transport:
        config.transport = args.transport
    if args.host:
        config.host = args.host
    if args.port is not None:
        config.port = args.port
    if args.metrics_port is not None:
        config.metrics_port = args.metrics_port
    if args.no_metrics:
        config.metrics_enabled = False
    if args.log_level:
        config.log_level = args.log_level.upper()

    _configure_logging(config.log_level)
    service = SubcortexService(config)
    try:
        if config.transport == "http":
            server = StreamableHTTPMCPServer(service, host=config.host, port=config.port)
            server.serve_forever()
        else:
            serve_stdio(service)
    finally:
        service.close()
    return 0


def _run_stats(args: argparse.Namespace) -> int:
    config = load_config(config_path=args.config)
    service = SubcortexService(config)
    try:
        # In CLI mode, "session" automatically targets the most recent recorded session.
        stats = service.telemetry.get_stats(
            period=args.period,
            session_id=None,
            model=args.model,
            task_tag=args.task_tag,
        )
        ref_model, ref_pricing = config.resolve_pricing()
        stats["reference_pricing"] = {
            "model": ref_model,
            "input_per_1m_usd": ref_pricing.input_per_1m,
            "output_per_1m_usd": ref_pricing.output_per_1m,
        }
        stats["db_path"] = str(config.db_path)
    finally:
        service.close()

    if args.json:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    else:
        _print_stats_table(stats)
    return 0


def _run_capabilities(args: argparse.Namespace) -> int:
    config = load_config(config_path=args.config)
    service = SubcortexService(config)
    try:
        caps = service.get_local_capabilities()
    finally:
        service.close()

    if args.json:
        print(json.dumps(caps, indent=2, ensure_ascii=False))
    else:
        _print_capabilities(caps)
    return 0


def _run_config(args: argparse.Namespace) -> int:
    config = load_config(config_path=args.config)
    print(json.dumps(config.to_safe_dict(), indent=2, ensure_ascii=False))
    return 0


def _run_dashboard(args: argparse.Namespace) -> int:
    config = load_config(config_path=args.config)
    if args.log_level:
        config.log_level = args.log_level.upper()
    _configure_logging(config.log_level)

    host = args.host or config.host or "127.0.0.1"
    port = args.port if args.port is not None else 8766

    service = SubcortexService(config)
    server = DashboardServer(service, host=host, port=port)
    url = f"http://{host}:{port}"
    print(f"subcortex analytics dashboard running at {url}")
    print(f"Telemetry DB: {config.db_path}")
    print("Press Ctrl+C to stop.")
    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    finally:
        service.close()
    return 0


def _build_main_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subcortex",
        description=(
            "subcortex-mcp: Local LLM Delegation MCP Server & ROI Telemetry.\n"
            "Running `subcortex` without a subcommand starts the MCP server (default: stdio).\n\n"
            "Subcommands:\n"
            "  serve         Start the MCP server (stdio or Streamable HTTP)\n"
            "  dashboard     Launch the interactive local web analytics & ROI dashboard\n"
            "  stats         Show local delegation ROI & performance telemetry\n"
            "  capabilities  Inspect local hardware, models, and observed performance\n"
            "  config        Print resolved effective configuration (secrets redacted)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"subcortex-mcp {__version__}")
    _add_serve_flags(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)

    if args_list and args_list[0] in {"serve", "dashboard", "stats", "capabilities", "config"}:
        cmd = args_list[0]
        rest = args_list[1:]

        if cmd == "serve":
            p = argparse.ArgumentParser(prog="subcortex serve", description="Start the MCP server.")
            _add_serve_flags(p)
            return _run_serve(p.parse_args(rest))

        if cmd == "dashboard":
            p = argparse.ArgumentParser(
                prog="subcortex dashboard",
                description="Launch the local interactive analytics & ROI web dashboard.",
            )
            p.add_argument(
                "--host",
                default=None,
                help="Bind host (default: 127.0.0.1).",
            )
            p.add_argument(
                "--port",
                type=int,
                default=8766,
                help="Bind port (default: 8766).",
            )
            p.add_argument(
                "--open",
                action="store_true",
                help="Automatically open the dashboard URL in your default browser.",
            )
            p.add_argument("--config", default=None, help="Path to TOML configuration file.")
            p.add_argument(
                "--log-level",
                default=None,
                help="Logging level written to stderr (DEBUG, INFO, WARNING, ERROR).",
            )
            return _run_dashboard(p.parse_args(rest))

        if cmd == "stats":
            p = argparse.ArgumentParser(
                prog="subcortex stats",
                description="Query local LLM delegation ROI & performance telemetry.",
            )
            p.add_argument(
                "--period",
                choices=["session", "daily", "weekly", "all"],
                default="daily",
                help="Time period to summarize (default: daily).",
            )
            p.add_argument("--model", default=None, help="Filter by local model name.")
            p.add_argument("--task-tag", default=None, help="Filter by task_tag.")
            p.add_argument("--json", action="store_true", help="Output raw JSON.")
            p.add_argument("--config", default=None, help="Path to TOML configuration file.")
            return _run_stats(p.parse_args(rest))

        if cmd == "capabilities":
            p = argparse.ArgumentParser(
                prog="subcortex capabilities",
                description="Inspect discovered hardware, local models, and rolling performance.",
            )
            p.add_argument("--json", action="store_true", help="Output raw JSON.")
            p.add_argument("--config", default=None, help="Path to TOML configuration file.")
            return _run_capabilities(p.parse_args(rest))

        if cmd == "config":
            p = argparse.ArgumentParser(
                prog="subcortex config",
                description="Print effective resolved configuration.",
            )
            p.add_argument("--config", default=None, help="Path to TOML configuration file.")
            return _run_config(p.parse_args(rest))

    parser = _build_main_parser()
    parsed = parser.parse_args(args_list)
    return _run_serve(parsed)


if __name__ == "__main__":
    sys.exit(main())
