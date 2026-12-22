"""CLI binary entrypoint (`subcortex` / `subcortex-mcp`)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import shutil
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

from subcortex import __version__, telemetry_export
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
        recent_skips = skips.get("recent") or []
        if recent_skips:
            print("\nRecent Skip Decisions:")
            for sk in recent_skips[:10]:
                sid_short = str(sk.get("session_id") or "")[:10]
                ts_short = str(sk.get("timestamp") or "")[:19].replace("T", " ")
                tag = sk.get("task_tag") or "(untagged)"
                cfiles = sk.get("candidate_files") or []
                files_hint = f" [{len(cfiles)} files]" if cfiles else ""
                note = sk.get("note") or ""
                if len(note) > 90:
                    note = note[:87] + "..."
                print(f"  {ts_short} | {sid_short} | {sk['reason_code']:<18} | {tag}{files_hint}")
                if note:
                    print(f"    -> {note}")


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
    telemetry_export.maybe_export_in_background(config)
    try:
        if config.transport == "http":
            server = StreamableHTTPMCPServer(service, host=config.host, port=config.port)
            server.serve_forever()
        else:
            serve_stdio(service)
    finally:
        service.close()
    return 0


def _run_telemetry(args: argparse.Namespace) -> int:
    if args.action == "merge":
        if not args.out or not args.paths:
            print("merge needs input paths and --out <fleet.db>", file=sys.stderr)
            return 2
        stats = telemetry_export.merge([Path(x).expanduser() for x in args.paths], Path(args.out).expanduser())
        if args.csv:
            stats["csv"] = telemetry_export.export_csv(Path(args.out).expanduser(), Path(args.csv).expanduser())
        print(json.dumps(stats, indent=2))
        return 0
    if args.action == "report":
        if len(args.paths) != 1:
            print("report needs one merged dataset: subcortex telemetry report fleet.db", file=sys.stderr)
            return 2
        db = Path(args.paths[0]).expanduser()
        if not db.is_file():
            print(f"merged dataset not found: {db}", file=sys.stderr)
            return 2
        rep = telemetry_export.report(db, by=args.by)
        print(json.dumps(rep, indent=2) if args.json else telemetry_export.format_report(rep))
        return 0
    config = load_config(config_path=args.config)
    if args.action == "status":
        print(json.dumps(telemetry_export.status(config), indent=2))
        return 0
    if args.action == "watch":
        s = telemetry_export.load_settings(config)
        print(f"Watching {config.db_path} (export {'required by org' if s.required else 'on' if s.enabled else 'off'}"
              f", team {s.team or '-'}). Each line is an event as it will be exported. Ctrl-C to stop.",
              file=sys.stderr, flush=True)
        try:
            telemetry_export.watch(config, interval=args.interval, from_start=args.all, as_json=args.json,
                                   emit=lambda line: print(line, flush=True))
        except KeyboardInterrupt:
            pass
        return 0
    if args.action == "show":
        s = telemetry_export.load_settings(config)
        events, _ = telemetry_export.pending_events(Path(config.db_path), s, limit=max(1, args.limit))
        for ev in events:
            print(json.dumps(ev, ensure_ascii=False))
        return 0
    # export
    result = telemetry_export.export(config, force=args.now)
    print(json.dumps(result, indent=2))
    return 0 if result.get("reason") != "disabled" else 1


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
        caps = service.inventory()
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


def _usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{'-' if value < 0 else '+'}${abs(value):.4f}"


def _print_ledger(report: dict[str, Any]) -> None:
    b1, b2 = report["baselines"]["B1"], report["baselines"]["B2"]
    a = report["assumptions"]
    t = report["totals"]
    cov = report["coverage"]
    print(f"Outcome ledger ({report['window']})")
    print(f"  B1 {b1['model']}: ${b1['input_per_1m']}/${b1['output_per_1m']} per MTok (inline)")
    print(f"  B2 {b2['model']}: ${b2['input_per_1m']}/${b2['output_per_1m']} per MTok (cloud worker)")
    print(
        f"  engineer ${a['engineer_cost_per_second']:.4f}/s · {a['cloud_bytes_per_token']} B/token · "
        f"W_cf(read) measured per session, else {a['W_cf_read_seconds']}s assumed · energy {a['energy']} · "
        f"hardware {a['hardware_cost_mode']}"
    )
    print(
        f"  coverage: {cov['linked_to_client_session']}/{cov['calls']} calls linked to a client session; "
        f"native-read hook {'seen' if cov['native_read_hook_seen'] else 'not seen'}"
    )
    rate = "n/a" if t["success_rate"] is None else f"{t['success_rate'] * 100:.0f}%"
    lb = "n/a" if t["success_lb95"] is None else f"{t['success_lb95'] * 100:.0f}%"
    print(
        f"\nTotals: {t['calls']} calls · success {t['successes']}/{t['calls']} ({rate}, lb95 {lb}) · "
        f"blocked {t['blocked_seconds']:.1f}s · bloat {t['bloat_calls']}"
    )
    print(
        f"  vs B1: N {_usd(t['B1']['N'])} · Θ(h=1) {_usd(t['B1']['theta_h1'])} · "
        f"N_total {_usd(t['B1']['N_total_h1'])} (h=1) .. {_usd(t['B1']['N_total_h0'])} (h=0)"
    )
    print(f"  vs B2: N {_usd(t['B2']['N'])} · Θ not modelled")
    if report["groups"]:
        print("\nGroups:")
        for g in report["groups"]:
            print(
                f"  {str(g['key'])[:28]:<28} n={g['calls']:<3} ok={g['successes']:<3} "
                f"N1 {_usd(g['B1']['N']):>10}  Θ1 {_usd(g['B1']['theta_h1']):>10}  N2 {_usd(g['B2']['N']):>10}"
            )
    if report["calls"]:
        print("\nCalls:")
        print(f"  {'id':>4} {'class':<14} {'s':>1} {'S':>6} {'L':>6} {'R':>6} {'W_blk':>7} {'N1':>10} {'Θ1':>10} {'N2':>10}  why")
        for r in report["calls"]:
            tk, sec, u = r["tokens"], r["seconds"], r["usd"]
            why = r["failed_by"] or ("bloat" if r["context_bloat"] else "")
            print(
                f"  {r['call_id']:>4} {str(r['task_class'] or '-')[:14]:<14} {r['s']:>1} "
                f"{tk['S']:>6.0f} {tk['L']:>6.0f} {tk['R']:>6.0f} {sec['W_blk']:>6.1f}s "
                f"{_usd(u['B1']['N']):>10} {_usd(u['B1']['theta_h1']):>10} {_usd(u['B2']['N']):>10}  {why}"
            )
    prov = cov.get("provenance") or {}
    if prov:
        print("\nProvenance (calls per label):")
        for term, labels in prov.items():
            print(f"  {term:<6} " + ", ".join(f"{k} {v}" for k, v in sorted(labels.items())))


def _run_ledger(args: argparse.Namespace) -> int:
    config = load_config(config_path=args.config)
    service = SubcortexService(config)
    try:
        report = service.get_outcome_ledger(
            window=args.window, by=args.by, client_session_id=args.session
        )
    finally:
        service.close()
    if not args.calls:
        report["calls"] = report["calls"] if args.json else []
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_ledger(report)
    return 0


def _run_otel(args: argparse.Namespace) -> int:
    from subcortex.client_telemetry import OTLPReceiver, claude_code_env, ensure_schema
    from subcortex.telemetry import TelemetryStore

    config = load_config(config_path=args.config)
    host = args.host or config.otel_host
    port = args.port if args.port is not None else config.otel_port
    if args.action == "config":
        print(json.dumps({"env": claude_code_env(host, port)}, indent=2))
        return 0
    store = TelemetryStore(config.db_path)
    try:
        if args.action == "status":
            ensure_schema(store)
            with store._lock:
                ev = store._conn.execute(
                    "SELECT COUNT(*) AS n, COUNT(DISTINCT session_id) AS s, MAX(received_at) AS last "
                    "FROM client_otel_events"
                ).fetchone()
                mt = store._conn.execute("SELECT COUNT(*) AS n FROM client_otel_metrics").fetchone()
            last = (
                f"{time.time() - ev['last']:.0f}s ago" if ev["last"] else "never"
            )
            print(f"events {ev['n']} across {ev['s']} sessions · metric points {mt['n']} · last received {last}")
            return 0
        _configure_logging(config.log_level)
        receiver = OTLPReceiver(store, host=host, port=port)
        print(f"subcortex OTLP receiver (http/json) on http://{host}:{receiver.port}  → {config.db_path}")
        print("Claude Code settings: `subcortex otel config`. Ctrl+C to stop.")
        try:
            receiver.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            receiver.stop()
    finally:
        store.close()
    return 0


def _print_outcomes(report: dict[str, Any]) -> None:
    print(
        f"Session outcomes ({report['window']}) · K = {report['outcome_definition']} · "
        f"holdout rate {report['holdout_rate']:.0%} · engineer ${report['engineer_cost_per_second']:.4f}/s"
    )
    for name, arm in report["arms"].items():
        if not arm["sessions"]:
            print(f"  {name:<9} no sessions")
            continue
        print(
            f"  {name:<9} n={arm['sessions']:<4} K={arm['outcomes_K']:<4} spend ${arm['cost_usd']:.2f} · "
            f"CPSO ${arm['CPSO_usd']:.3f} · FCPSO ${arm['FCPSO_h1_usd']:.3f} (h=1) / ${arm['FCPSO_h0_usd']:.3f} (h=0) · "
            f"busy/K {arm['busy_seconds_per_outcome']}s · compactions/s {arm['compactions_per_session']} · "
            f"429s/s {arm['rate_limit_errors_per_session']}"
        )
    c = report["comparison"]
    if "treatment_over_holdout" in c:
        print(
            f"  treatment ÷ holdout FCPSO: {c['treatment_over_holdout']} "
            f"(95% CI {c['ci95'][0]}–{c['ci95'][1]}) · {c['status']}"
        )
    else:
        print(f"  comparison: {c['status']}")
    if "sessions_per_arm_for_20pct" in c:
        print(
            f"  observed log-cost SD {c['observed_sd_log']} → {c['sessions_per_arm_for_20pct']} sessions/arm "
            "to detect a 20% change"
        )
    if report["sessions"]:
        print(f"\n  {'session':<10} {'arm':<9} {'spend':>8} {'K':>3} {'busy':>7} {'deleg':>5} {'N1':>9} {'FCPSO1':>9}")
        for r in report["sessions"][:25]:
            print(
                f"  {r['session'][:8]:<10} {r['arm']:<9} ${r['cost_usd']:>7.3f} {r['outcomes_K']:>3} "
                f"{r['busy_seconds']:>6.0f}s {r['delegations']:>5} {_usd(r['ledger_N_B1_usd']):>9} "
                f"${r['FCPSO_h1_usd']:>8.3f}"
            )


def _run_outcomes(args: argparse.Namespace) -> int:
    from subcortex.outcomes import build_outcomes_report

    config = load_config(config_path=args.config)
    service = SubcortexService(config)
    try:
        report = build_outcomes_report(
            service.telemetry, config, window=args.window, outcome=args.outcome
        )
    finally:
        service.close()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_outcomes(report)
    return 0


def _hook_command_prefix() -> str:
    exe = shutil.which("subcortex")
    if exe:
        return shlex.quote(exe)
    return f"{shlex.quote(sys.executable)} -m subcortex"


def _run_hook(args: argparse.Namespace) -> int:
    from subcortex.client_session import hook_settings_snippet, run_hook
    from subcortex.telemetry import TelemetryStore

    if args.event == "config":
        prefix = _hook_command_prefix()
        if os.environ.get("SUBCORTEX_DB_PATH") or args.config:
            # Hooks must write to the same DB as the MCP server.
            extra = []
            if os.environ.get("SUBCORTEX_DB_PATH"):
                extra.append(f"SUBCORTEX_DB_PATH={shlex.quote(os.environ['SUBCORTEX_DB_PATH'])}")
            if args.config:
                extra.append(f"SUBCORTEX_CONFIG_PATH={shlex.quote(args.config)}")
            prefix = " ".join(extra + [prefix])
        print(json.dumps(hook_settings_snippet(prefix), indent=2))
        return 0

    def factory() -> TelemetryStore:
        return TelemetryStore(load_config(config_path=args.config).db_path)

    return run_hook(args.event, factory)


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
            "  config        Print resolved effective configuration (secrets redacted)\n"
            "  ledger        Phase 0 outcome ledger: N, time value and totals vs B1/B2\n"
            "  hook          Claude Code hook handlers (session-start, post-tool-use, config)\n"
            "  otel          OTLP receiver for Claude Code telemetry (serve, config, status)\n"
            "  outcomes      Per-session cost per outcome and the holdout comparison\n"
            "  telemetry     Fleet telemetry: status, show, watch, export; merge and report collected files"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"subcortex-mcp {__version__}")
    _add_serve_flags(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)

    if args_list and args_list[0] in {
        "serve", "dashboard", "stats", "capabilities", "config", "ledger", "hook", "otel", "outcomes",
        "telemetry",
    }:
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

        if cmd == "ledger":
            p = argparse.ArgumentParser(
                prog="subcortex ledger",
                description="Phase 0 outcome ledger: per-call net cost avoided and engineer-time value.",
            )
            p.add_argument(
                "--window",
                choices=["session", "24h", "7d", "30d", "all"],
                default="all",
                help="Calls to include (default: all). 'session' = latest client session.",
            )
            p.add_argument("--by", choices=["task_class", "model", "session", "day"], default=None)
            p.add_argument("--session", default=None, help="Restrict to one client session id.")
            p.add_argument("--calls", action="store_true", help="List every call's terms.")
            p.add_argument("--json", action="store_true", help="Output raw JSON (always includes calls).")
            p.add_argument("--config", default=None, help="Path to TOML configuration file.")
            return _run_ledger(p.parse_args(rest))

        if cmd == "otel":
            p = argparse.ArgumentParser(
                prog="subcortex otel",
                description=(
                    "Receive Claude Code's OpenTelemetry export (OTLP http/json) into the telemetry DB. "
                    "`serve` runs the receiver, `config` prints the Claude Code settings env block, "
                    "`status` shows what has been received."
                ),
            )
            p.add_argument("action", choices=["serve", "config", "status"])
            p.add_argument("--host", default=None, help="Bind host (default 127.0.0.1).")
            p.add_argument("--port", type=int, default=None, help="Bind port (default 4318).")
            p.add_argument("--config", default=None, help="Path to TOML configuration file.")
            return _run_otel(p.parse_args(rest))

        if cmd == "telemetry":
            p = argparse.ArgumentParser(
                prog="subcortex telemetry",
                description=(
                    "Fleet telemetry. On a developer machine: `status` (what is configured and pending), "
                    "`show` (the exact events the next export writes), `watch` (new events live, as they will be "
                    "exported), `export` (write them now with --now). "
                    "Centrally: `merge <collected dirs> --out fleet.db [--csv DIR]` and `report fleet.db`."
                ),
            )
            p.add_argument("action", choices=["status", "show", "watch", "export", "merge", "report"])
            p.add_argument("paths", nargs="*", help="merge: collected folders or files; report: the merged DB.")
            p.add_argument("--out", default=None, help="merge: the dataset to create or extend.")
            p.add_argument("--csv", default=None, help="merge: also write one CSV per event type here.")
            p.add_argument("--by", choices=["team", "model", "week", "developer", "org"], default="team")
            p.add_argument("--json", action="store_true", help="report, watch: raw JSON.")
            p.add_argument("--interval", type=float, default=2.0, help="watch: seconds between looks.")
            p.add_argument("--all", action="store_true", help="watch: start with past events, not just new ones.")
            p.add_argument("--now", action="store_true", help="export: do not wait for the interval.")
            p.add_argument("--limit", type=int, default=20, help="show: at most this many events.")
            p.add_argument("--config", default=None, help="Path to TOML configuration file.")
            return _run_telemetry(p.parse_args(rest))

        if cmd == "outcomes":
            p = argparse.ArgumentParser(
                prog="subcortex outcomes",
                description="Per-session cost per outcome (CPSO, FCPSO) and the holdout comparison.",
            )
            p.add_argument("--window", choices=["24h", "7d", "30d", "all"], default="30d")
            p.add_argument("--outcome", choices=["commits", "commits_and_prs"], default="commits")
            p.add_argument("--json", action="store_true", help="Output raw JSON.")
            p.add_argument("--config", default=None, help="Path to TOML configuration file.")
            return _run_outcomes(p.parse_args(rest))

        if cmd == "hook":
            p = argparse.ArgumentParser(
                prog="subcortex hook",
                description=(
                    "Claude Code hook handlers. `session-start` and `post-tool-use` read the hook's "
                    "JSON from stdin, record it, print nothing and always exit 0. `config` prints the "
                    "settings.json fragment that installs them."
                ),
            )
            p.add_argument("event", choices=["session-start", "post-tool-use", "config"])
            p.add_argument("--config", default=None, help="Path to TOML configuration file.")
            return _run_hook(p.parse_args(rest))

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
