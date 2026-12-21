"""Analytics queries over telemetry: stats, dashboard, call listings and Prometheus."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from subcortex.telemetry.helpers import _classify_tag_verdict, _percentile, _resolve_row_roi_and_flags, _round_opt, _row_to_call_dict, _safe_mean
from subcortex.telemetry.schema import _BUCKET_SECONDS


class AnalyticsMixin:
    """Read-side queries for stats, the dashboard and exports; mixed into TelemetryStore."""

    _conn: Any
    _lock: Any

    def _period_clause(
        self,
        period: str,
        session_id: str | None,
        now: float | None = None,
    ) -> tuple[str, list[Any]]:
        now_ts = now if now is not None else time.time()
        norm = (period or "daily").strip().lower()
        if norm == "session":
            if session_id:
                return "session_id = ?", [session_id]
            # Fallback for CLI / dashboard `session`: use most recent session_id across calls & skips
            with self._lock:
                row = self._conn.execute(
                    """
                    SELECT session_id FROM (
                        SELECT session_id, created_at FROM delegation_calls
                        UNION ALL
                        SELECT session_id, created_at FROM delegation_skips
                    )
                    ORDER BY created_at DESC
                    LIMIT 1
                    """
                ).fetchone()
            if row:
                return "session_id = ?", [row["session_id"]]
            return "1 = 0", []
        if norm == "1h":
            return "created_at >= ?", [now_ts - 3600.0]
        if norm in {"daily", "24h"}:
            return "created_at >= ?", [now_ts - 86400.0]
        if norm in {"weekly", "7d"}:
            return "created_at >= ?", [now_ts - 7 * 86400.0]
        if norm == "30d":
            return "created_at >= ?", [now_ts - 30 * 86400.0]
        if norm == "all":
            return "1 = 1", []
        raise ValueError(
            f"Unsupported period '{period}'. Expected: session, 1h, daily/24h, weekly/7d, 30d, or all."
        )

    def _build_filters(
        self,
        *,
        period: str,
        session_id: str | None = None,
        model: str | None = None,
        task_tag: str | None = None,
        status: str | None = None,
        rework_only: bool = False,
        search: str | None = None,
        now: float | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        p_clause, p_params = self._period_clause(period, session_id, now=now)
        clauses.append(p_clause)
        params.extend(p_params)

        if session_id and (period or "").strip().lower() != "session":
            clauses.append("session_id = ?")
            params.append(session_id)
        if model:
            clauses.append("model = ?")
            params.append(model)
        if task_tag:
            if task_tag == "(untagged)":
                clauses.append("(task_tag IS NULL OR TRIM(task_tag) = '')")
            else:
                clauses.append("task_tag = ?")
                params.append(task_tag)
        if status and status.lower() in {"ok", "error", "timeout"}:
            clauses.append("status = ?")
            params.append(status.lower())
        if rework_only:
            clauses.append("is_rework = 1")
        if search and search.strip():
            like = f"%{search.strip()}%"
            clauses.append(
                "(model LIKE ? OR COALESCE(task_tag, '') LIKE ? OR files_json LIKE ? "
                "OR COALESCE(instruction_preview, '') LIKE ? OR COALESCE(error_message, '') LIKE ? "
                "OR session_id LIKE ?)"
            )
            params.extend([like, like, like, like, like, like])

        return " AND ".join(clauses), params

    def get_stats(
        self,
        *,
        period: str = "daily",
        session_id: str | None = None,
        model: str | None = None,
        task_tag: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Return aggregated telemetry and ROI summary broken down by model and task_tag."""
        where_sql, params = self._build_filters(
            period=period,
            session_id=session_id,
            model=model,
            task_tag=task_tag,
            now=now,
        )

        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM delegation_calls WHERE {where_sql}",
                params,
            ).fetchall()

        total_calls = len(rows)
        ok_calls = 0
        err_calls = 0
        to_calls = 0
        rework_calls = 0
        first_pass_ok = 0
        cold_calls = 0
        bloat_calls = 0
        degenerate_calls = 0
        ttl_risk_calls = 0
        prompt_toks = 0
        comp_toks = 0
        bytes_local = 0
        bytes_ret = 0
        files_read_count = 0
        cost_usd = 0.0
        reingestion_usd = 0.0
        bloat_cost_usd = 0.0
        degenerate_cost_usd = 0.0
        net_cost_usd = 0.0
        ok_latencies: list[float] = []
        ok_ttfts: list[float] = []
        ok_tps: list[float] = []

        by_model_acc: dict[str, dict[str, Any]] = {}
        by_tag_acc: dict[str, dict[str, Any]] = {}

        for r in rows:
            st = str(r["status"])
            mdl = str(r["model"])
            tag = (r["task_tag"] or "").strip() or "(untagged)"
            is_rw = bool(r["is_rework"])
            is_cold = bool(r["cold_start"])
            p_tok = int(r["prompt_tokens"] or 0)
            c_tok = int(r["completion_tokens"] or 0)
            b_loc = int(r["bytes_read_locally"] or 0)
            b_ret = int(r["bytes_returned_to_cloud"] or 0)
            f_cnt = int(r["files_count"] or 0)
            lat = float(r["total_latency_ms"] or 0.0)
            ttft = float(r["ttft_ms"]) if r["ttft_ms"] is not None else None
            tps = float(r["tokens_per_sec"]) if r["tokens_per_sec"] is not None else None
            gross_c = float(r["estimated_cost_usd"] or 0.0)
            reing_c, net_c, is_bloat, is_ttl, is_deg, _ = _resolve_row_roi_and_flags(r)

            if st == "ok":
                ok_calls += 1
                ok_latencies.append(lat)
                if ttft is not None:
                    ok_ttfts.append(ttft)
                if tps is not None:
                    ok_tps.append(tps)
            elif st == "timeout":
                to_calls += 1
            else:
                err_calls += 1

            if is_rw:
                rework_calls += 1
            if st == "ok" and not is_rw and not is_bloat and not is_deg:
                first_pass_ok += 1
            if is_cold:
                cold_calls += 1
            if is_bloat:
                bloat_calls += 1
                bloat_cost_usd += gross_c
            if is_deg:
                degenerate_calls += 1
                degenerate_cost_usd += gross_c
            if is_ttl:
                ttl_risk_calls += 1

            prompt_toks += p_tok
            comp_toks += c_tok
            bytes_local += b_loc
            bytes_ret += b_ret
            files_read_count += f_cnt
            cost_usd += gross_c
            reingestion_usd += reing_c
            net_cost_usd += net_c

            m_acc = by_model_acc.setdefault(
                mdl,
                {
                    "model": mdl,
                    "calls": 0,
                    "successful_calls": 0,
                    "failed_calls": 0,
                    "rework_calls": 0,
                    "cold_starts": 0,
                    "bloat_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "bytes_read_locally": 0,
                    "bytes_returned_to_cloud": 0,
                    "estimated_cost_usd": 0.0,
                    "cloud_reingestion_cost_usd": 0.0,
                    "net_cost_usd": 0.0,
                    "_ttfts": [],
                    "_tps": [],
                    "_lats": [],
                },
            )
            m_acc["calls"] += 1
            if st == "ok":
                m_acc["successful_calls"] += 1
                m_acc["_lats"].append(lat)
                if ttft is not None:
                    m_acc["_ttfts"].append(ttft)
                if tps is not None:
                    m_acc["_tps"].append(tps)
            else:
                m_acc["failed_calls"] += 1
            if is_rw:
                m_acc["rework_calls"] += 1
            if is_cold:
                m_acc["cold_starts"] += 1
            if is_bloat:
                m_acc["bloat_calls"] += 1
            m_acc["prompt_tokens"] += p_tok
            m_acc["completion_tokens"] += c_tok
            m_acc["bytes_read_locally"] += b_loc
            m_acc["bytes_returned_to_cloud"] += b_ret
            m_acc["estimated_cost_usd"] += gross_c
            m_acc["cloud_reingestion_cost_usd"] += reing_c
            m_acc["net_cost_usd"] += net_c

            t_acc = by_tag_acc.setdefault(
                tag,
                {
                    "tag": tag,
                    "calls": 0,
                    "successful_calls": 0,
                    "failed_calls": 0,
                    "rework_calls": 0,
                    "bloat_calls": 0,
                    "degenerate_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "bytes_read_locally": 0,
                    "bytes_returned_to_cloud": 0,
                    "estimated_cost_usd": 0.0,
                    "cloud_reingestion_cost_usd": 0.0,
                    "net_cost_usd": 0.0,
                    "_lats": [],
                },
            )
            t_acc["calls"] += 1
            if st == "ok":
                t_acc["successful_calls"] += 1
                t_acc["_lats"].append(lat)
            else:
                t_acc["failed_calls"] += 1
            if is_rw:
                t_acc["rework_calls"] += 1
            if is_bloat:
                t_acc["bloat_calls"] += 1
            if is_deg:
                t_acc["degenerate_calls"] += 1
            t_acc["prompt_tokens"] += p_tok
            t_acc["completion_tokens"] += c_tok
            t_acc["bytes_read_locally"] += b_loc
            t_acc["bytes_returned_to_cloud"] += b_ret
            t_acc["estimated_cost_usd"] += gross_c
            t_acc["cloud_reingestion_cost_usd"] += reing_c
            t_acc["net_cost_usd"] += net_c

        compression = round(bytes_local / bytes_ret, 2) if (bytes_local > 0 and bytes_ret > 0) else None
        skips = self.get_skips_summary(
            period=period,
            session_id=session_id,
            task_tag=task_tag,
            now=now,
        )

        by_model_list = [
            {
                "model": m["model"],
                "calls": m["calls"],
                "successful_calls": m["successful_calls"],
                "failed_calls": m["failed_calls"],
                "rework_calls": m["rework_calls"],
                "cold_starts": m["cold_starts"],
                "bloat_calls": m["bloat_calls"],
                "prompt_tokens": m["prompt_tokens"],
                "completion_tokens": m["completion_tokens"],
                "bytes_read_locally": m["bytes_read_locally"],
                "bytes_returned_to_cloud": m["bytes_returned_to_cloud"],
                "estimated_cloud_cost_avoided_usd": round(m["estimated_cost_usd"], 6),
                "cloud_reingestion_cost_usd": round(m["cloud_reingestion_cost_usd"], 6),
                "net_cloud_cost_avoided_usd": round(m["net_cost_usd"], 6),
                "avg_ttft_ms": _round_opt(_safe_mean(m["_ttfts"]), 1),
                "avg_tokens_per_sec": _round_opt(_safe_mean(m["_tps"]), 2),
                "avg_latency_ms": _round_opt(_safe_mean(m["_lats"]), 1),
            }
            for m in sorted(
                by_model_acc.values(),
                key=lambda x: (x["calls"], x["estimated_cost_usd"]),
                reverse=True,
            )
        ]

        by_tag_list = []
        for t in sorted(
            by_tag_acc.values(),
            key=lambda x: (x["calls"], x["estimated_cost_usd"]),
            reverse=True,
        ):
            c = t["calls"]
            sr = round(t["successful_calls"] / c, 4) if c else None
            rw = round(t["rework_calls"] / c, 4) if c else None
            comp = (
                round(t["bytes_read_locally"] / t["bytes_returned_to_cloud"], 2)
                if (t["bytes_read_locally"] > 0 and t["bytes_returned_to_cloud"] > 0)
                else None
            )
            by_tag_list.append(
                {
                    "task_tag": t["tag"],
                    "calls": c,
                    "successful_calls": t["successful_calls"],
                    "failed_calls": t["failed_calls"],
                    "rework_calls": t["rework_calls"],
                    "bloat_calls": t["bloat_calls"],
                    "degenerate_calls": t["degenerate_calls"],
                    "prompt_tokens": t["prompt_tokens"],
                    "completion_tokens": t["completion_tokens"],
                    "bytes_read_locally": t["bytes_read_locally"],
                    "bytes_returned_to_cloud": t["bytes_returned_to_cloud"],
                    "context_compression_ratio": comp,
                    "estimated_cloud_cost_avoided_usd": round(t["estimated_cost_usd"], 6),
                    "cloud_reingestion_cost_usd": round(t["cloud_reingestion_cost_usd"], 6),
                    "net_cloud_cost_avoided_usd": round(t["net_cost_usd"], 6),
                    "avg_latency_ms": _round_opt(_safe_mean(t["_lats"]), 1),
                    "verdict": _classify_tag_verdict(
                        c,
                        sr,
                        rw,
                        t["net_cost_usd"],
                        comp,
                        task_tag=t["tag"],
                        bytes_read_locally=t["bytes_read_locally"],
                        bloat_calls=t["bloat_calls"],
                        degenerate_calls=t["degenerate_calls"],
                    ),
                }
            )

        esc_files_total = skips.get("escalated_files_count", 0)
        q_denom = total_calls + esc_files_total
        quality_adjusted_yield = round(first_pass_ok / q_denom, 4) if q_denom > 0 else None

        return {
            "period": (period or "daily").strip().lower(),
            "filters": {
                "model": model,
                "task_tag": task_tag,
                "session_id": session_id if (period or "").strip().lower() == "session" else None,
            },
            "summary": {
                "total_calls": total_calls,
                "successful_calls": ok_calls,
                "error_calls": err_calls,
                "timeout_calls": to_calls,
                "success_rate": round(ok_calls / total_calls, 4) if total_calls else None,
                "rework_calls": rework_calls,
                "rework_rate": round(rework_calls / total_calls, 4) if total_calls else None,
                "first_pass_yield": round(first_pass_ok / total_calls, 4) if total_calls else None,
                "quality_adjusted_yield": quality_adjusted_yield,
                "cold_start_calls": cold_calls,
                "bloat_calls": bloat_calls,
                "degenerate_calls": degenerate_calls,
                "cache_ttl_risk_calls": ttl_risk_calls,
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
                "files_read_count": files_read_count,
                "bytes_read_locally": bytes_local,
                "bytes_returned_to_cloud": bytes_ret,
                "bytes_saved_from_cloud": max(0, bytes_local - bytes_ret),
                "net_bytes_saved_from_cloud": bytes_local - bytes_ret,
                "context_compression_ratio": compression,
                "estimated_cloud_cost_avoided_usd": round(cost_usd, 6),
                "cloud_reingestion_cost_usd": round(reingestion_usd, 6),
                "bloat_cost_usd": round(bloat_cost_usd, 6),
                "degenerate_cost_usd": round(degenerate_cost_usd, 6),
                "net_cloud_cost_avoided_usd": round(net_cost_usd, 6),
                "avg_latency_ms": _round_opt(_safe_mean(ok_latencies), 1),
                "avg_ttft_ms": _round_opt(_safe_mean(ok_ttfts), 1),
                "avg_tokens_per_sec": _round_opt(_safe_mean(ok_tps), 2),
                "total_skips": skips["total_skips"],
                "escalated_sessions": skips.get("escalated_sessions", 0),
                "escalated_files_count": esc_files_total,
            },
            "by_model": by_model_list,
            "by_task_tag": by_tag_list,
            "skips": skips,
        }

    def _choose_bucket_seconds(
        self,
        period: str,
        bucket: str | None,
        min_ts: float | None,
        max_ts: float | None,
    ) -> int:
        if bucket and bucket.strip().lower() in _BUCKET_SECONDS:
            return _BUCKET_SECONDS[bucket.strip().lower()]
        norm = (period or "7d").strip().lower()
        if norm == "1h":
            return 300  # 5m -> 12 buckets
        if norm in {"24h", "daily"}:
            return 3600  # 1h -> 24 buckets
        if norm in {"7d", "weekly"}:
            return 21600  # 6h -> 28 buckets
        if norm == "30d":
            return 86400  # 1d -> 30 buckets
        if min_ts is not None and max_ts is not None:
            span = max(0.0, max_ts - min_ts)
            if span <= 3600:
                return 300
            if span <= 86400 * 2:
                return 3600
            if span <= 86400 * 14:
                return 21600
        return 86400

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
        now: float | None = None,
    ) -> dict[str, Any]:
        """Compute rich dashboard analytics: net/gross ROI, percentiles, timeseries, heatmap, sessions."""
        now_ts = now if now is not None else time.time()
        norm_period = (period or "7d").strip().lower()
        where_sql, params = self._build_filters(
            period=norm_period,
            session_id=session_id,
            model=model,
            task_tag=task_tag,
            status=status,
            rework_only=rework_only,
            now=now_ts,
        )

        # Tool events filter (matches period and optional session_id)
        te_clause, te_params = self._period_clause(norm_period, session_id, now=now_ts)
        te_clauses = [te_clause]
        te_all_params = list(te_params)
        if session_id and norm_period != "session":
            te_clauses.append("session_id = ?")
            te_all_params.append(session_id)
        te_where = " AND ".join(te_clauses)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT *
                FROM delegation_calls
                WHERE {where_sql}
                ORDER BY created_at ASC
                """,
                params,
            ).fetchall()

            tool_event_rows = self._conn.execute(
                f"""
                SELECT
                    tool_name,
                    COUNT(*) AS calls,
                    SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_calls,
                    SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS error_calls,
                    AVG(latency_ms) AS avg_latency_ms,
                    MAX(created_at) AS last_called_at
                FROM mcp_tool_events
                WHERE {te_where}
                GROUP BY tool_name
                ORDER BY calls DESC
                """,
                te_all_params,
            ).fetchall()

            all_models = [
                str(r["model"])
                for r in self._conn.execute(
                    "SELECT DISTINCT model FROM delegation_calls WHERE model != '' ORDER BY model ASC"
                ).fetchall()
            ]
            all_tags = [
                str(r["tag"])
                for r in self._conn.execute(
                    """
                    SELECT DISTINCT COALESCE(NULLIF(TRIM(task_tag), ''), '(untagged)') AS tag
                    FROM delegation_calls
                    ORDER BY tag ASC
                    """
                ).fetchall()
            ]
            recent_session_opts = [
                {
                    "session_id": str(r["session_id"]),
                    "calls": int(r["calls"]),
                    "skips": int(r["skips"]),
                    "last_call_at": float(r["last_activity_at"]),
                }
                for r in self._conn.execute(
                    """
                    SELECT
                        session_id,
                        SUM(call_inc) AS calls,
                        SUM(skip_inc) AS skips,
                        MAX(created_at) AS last_activity_at
                    FROM (
                        SELECT session_id, created_at, 1 AS call_inc, 0 AS skip_inc FROM delegation_calls
                        UNION ALL
                        SELECT session_id, created_at, 0 AS call_inc, 1 AS skip_inc FROM delegation_skips
                    )
                    GROUP BY session_id
                    ORDER BY last_activity_at DESC
                    LIMIT 40
                    """
                ).fetchall()
            ]

        total_calls = len(rows)
        ok_calls = 0
        error_calls = 0
        timeout_calls = 0
        rework_calls = 0
        first_pass_ok = 0
        cold_start_calls = 0
        bloat_calls = 0
        degenerate_calls = 0
        cache_ttl_risk_calls = 0
        calls_with_files = 0
        prompt_tokens = 0
        completion_tokens = 0
        bytes_read_locally = 0
        bytes_returned_to_cloud = 0
        files_read_count = 0
        gross_cost_usd = 0.0
        rework_cost_usd = 0.0
        bloat_cost_usd = 0.0
        degenerate_cost_usd = 0.0
        cloud_reingestion_cost_usd = 0.0
        net_cost_usd = 0.0
        total_latency_ms = 0.0
        wasted_latency_ms = 0.0
        total_load_ms = 0.0

        ok_latencies: list[float] = []
        ok_ttfts: list[float] = []
        warm_ttfts: list[float] = []
        cold_ttfts: list[float] = []
        ok_tps: list[float] = []
        active_days: set[str] = set()
        unique_sessions: set[str] = set()

        # Heatmap: 7 days (0=Mon..6=Sun) x 24 hours UTC
        heatmap: list[list[dict[str, Any]]] = [
            [{"day": d, "hour": h, "calls": 0, "net_cost_usd": 0.0, "tokens": 0} for h in range(24)]
            for d in range(7)
        ]

        # Grouping accumulators
        by_model_acc: dict[str, dict[str, Any]] = {}
        by_tag_acc: dict[str, dict[str, Any]] = {}
        by_rework_acc: dict[str, dict[str, Any]] = {}
        by_error_acc: dict[str, dict[str, Any]] = {}
        by_session_acc: dict[str, dict[str, Any]] = {}

        min_ts = float(rows[0]["created_at"]) if rows else None
        max_ts = float(rows[-1]["created_at"]) if rows else None
        bucket_secs = self._choose_bucket_seconds(norm_period, bucket, min_ts, max_ts)
        bucket_acc: dict[int, dict[str, Any]] = {}

        def _empty_bucket(b_start: int) -> dict[str, Any]:
            dt = datetime.fromtimestamp(b_start, tz=timezone.utc)
            if bucket_secs >= 86400:
                label = dt.strftime("%Y-%m-%d")
            elif bucket_secs >= 3600:
                label = dt.strftime("%m-%d %H:00")
            else:
                label = dt.strftime("%H:%M")
            return {
                "bucket_start": b_start,
                "timestamp": dt.isoformat(),
                "label": label,
                "calls": 0,
                "ok_calls": 0,
                "failed_calls": 0,
                "rework_calls": 0,
                "cold_starts": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "bytes_read_locally": 0,
                "bytes_returned_to_cloud": 0,
                "gross_cost_usd": 0.0,
                "net_cost_usd": 0.0,
                "_latencies": [],
                "_ttfts": [],
                "_tps": [],
            }

        for r in rows:
            created = float(r["created_at"])
            st = str(r["status"])
            mdl = str(r["model"])
            tag = (r["task_tag"] or "").strip() or "(untagged)"
            sid = str(r["session_id"])
            is_rw = bool(r["is_rework"])
            is_cold = bool(r["cold_start"])
            p_tok = int(r["prompt_tokens"] or 0)
            c_tok = int(r["completion_tokens"] or 0)
            b_loc = int(r["bytes_read_locally"] or 0)
            b_ret = int(r["bytes_returned_to_cloud"] or 0)
            f_cnt = int(r["files_count"] or 0)
            lat = float(r["total_latency_ms"] or 0.0)
            ttft = float(r["ttft_ms"]) if r["ttft_ms"] is not None else None
            load_ms = float(r["load_duration_ms"]) if r["load_duration_ms"] is not None else None
            tps = float(r["tokens_per_sec"]) if r["tokens_per_sec"] is not None else None
            cost = float(r["estimated_cost_usd"] or 0.0)
            reing_c, net_c, is_bloat, is_ttl, is_deg, _ = _resolve_row_roi_and_flags(r)
            is_first_pass = st == "ok" and not is_rw and not is_bloat and not is_deg

            unique_sessions.add(sid)
            dt = datetime.fromtimestamp(created, tz=timezone.utc)
            active_days.add(dt.strftime("%Y-%m-%d"))

            # Heatmap cell
            cell = heatmap[dt.weekday()][dt.hour]
            cell["calls"] += 1
            cell["net_cost_usd"] += net_c
            cell["tokens"] += p_tok + c_tok

            if st == "ok":
                ok_calls += 1
                ok_latencies.append(lat)
                if ttft is not None:
                    ok_ttfts.append(ttft)
                    if is_cold:
                        cold_ttfts.append(ttft)
                    else:
                        warm_ttfts.append(ttft)
                if tps is not None:
                    ok_tps.append(tps)
            elif st == "timeout":
                timeout_calls += 1
            else:
                error_calls += 1

            if is_rw:
                rework_calls += 1
                rework_cost_usd += cost
                rw_key = str(r["rework_reason"] or "unspecified")
                rw_entry = by_rework_acc.setdefault(
                    rw_key, {"reason": rw_key, "calls": 0, "wasted_latency_ms": 0.0, "gross_cost_usd": 0.0}
                )
                rw_entry["calls"] += 1
                rw_entry["wasted_latency_ms"] += lat
                rw_entry["gross_cost_usd"] += cost

            if st != "ok":
                err_key = str(r["error_type"] or st)
                err_entry = by_error_acc.setdefault(
                    err_key, {"error_type": err_key, "calls": 0, "wasted_latency_ms": 0.0}
                )
                err_entry["calls"] += 1
                err_entry["wasted_latency_ms"] += lat

            if st != "ok" or is_rw:
                wasted_latency_ms += lat
            if is_first_pass:
                first_pass_ok += 1
            if is_cold:
                cold_start_calls += 1
            if is_bloat:
                bloat_calls += 1
                bloat_cost_usd += cost
            if is_deg:
                degenerate_calls += 1
                degenerate_cost_usd += cost
            if is_ttl:
                cache_ttl_risk_calls += 1
            if f_cnt > 0:
                calls_with_files += 1
            if load_ms is not None and load_ms > 0:
                total_load_ms += load_ms

            prompt_tokens += p_tok
            completion_tokens += c_tok
            bytes_read_locally += b_loc
            bytes_returned_to_cloud += b_ret
            files_read_count += f_cnt
            gross_cost_usd += cost
            cloud_reingestion_cost_usd += reing_c
            net_cost_usd += net_c
            total_latency_ms += lat

            # Timeseries bucket
            b_start = int(created // bucket_secs) * bucket_secs
            b = bucket_acc.get(b_start)
            if b is None:
                b = _empty_bucket(b_start)
                bucket_acc[b_start] = b
            b["calls"] += 1
            if st == "ok":
                b["ok_calls"] += 1
                b["_latencies"].append(lat)
                if ttft is not None:
                    b["_ttfts"].append(ttft)
                if tps is not None:
                    b["_tps"].append(tps)
            else:
                b["failed_calls"] += 1
            if is_rw:
                b["rework_calls"] += 1
            if is_cold:
                b["cold_starts"] += 1
            b["prompt_tokens"] += p_tok
            b["completion_tokens"] += c_tok
            b["bytes_read_locally"] += b_loc
            b["bytes_returned_to_cloud"] += b_ret
            b["gross_cost_usd"] += cost
            b["net_cost_usd"] += net_c

            # By Model
            m_acc = by_model_acc.setdefault(
                mdl,
                {
                    "model": mdl,
                    "calls": 0,
                    "successful_calls": 0,
                    "failed_calls": 0,
                    "rework_calls": 0,
                    "first_pass_ok": 0,
                    "cold_starts": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "bytes_read_locally": 0,
                    "bytes_returned_to_cloud": 0,
                    "gross_cost_usd": 0.0,
                    "net_cost_usd": 0.0,
                    "_latencies": [],
                    "_ttfts": [],
                    "_warm_ttfts": [],
                    "_cold_ttfts": [],
                    "_tps": [],
                },
            )
            m_acc["calls"] += 1
            if st == "ok":
                m_acc["successful_calls"] += 1
                m_acc["_latencies"].append(lat)
                if ttft is not None:
                    m_acc["_ttfts"].append(ttft)
                    (m_acc["_cold_ttfts"] if is_cold else m_acc["_warm_ttfts"]).append(ttft)
                if tps is not None:
                    m_acc["_tps"].append(tps)
            else:
                m_acc["failed_calls"] += 1
            if is_rw:
                m_acc["rework_calls"] += 1
            if is_first_pass:
                m_acc["first_pass_ok"] += 1
            if is_cold:
                m_acc["cold_starts"] += 1
            m_acc["prompt_tokens"] += p_tok
            m_acc["completion_tokens"] += c_tok
            m_acc["bytes_read_locally"] += b_loc
            m_acc["bytes_returned_to_cloud"] += b_ret
            m_acc["gross_cost_usd"] += cost
            m_acc["net_cost_usd"] += net_c

            # By Task Tag
            t_acc = by_tag_acc.setdefault(
                tag,
                {
                    "task_tag": tag,
                    "calls": 0,
                    "successful_calls": 0,
                    "failed_calls": 0,
                    "rework_calls": 0,
                    "first_pass_ok": 0,
                    "bloat_calls": 0,
                    "degenerate_calls": 0,
                    "cache_ttl_risk_calls": 0,
                    "files_read_count": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "bytes_read_locally": 0,
                    "bytes_returned_to_cloud": 0,
                    "gross_cost_usd": 0.0,
                    "cloud_reingestion_cost_usd": 0.0,
                    "net_cost_usd": 0.0,
                    "_latencies": [],
                },
            )
            t_acc["calls"] += 1
            if st == "ok":
                t_acc["successful_calls"] += 1
                t_acc["_latencies"].append(lat)
            else:
                t_acc["failed_calls"] += 1
            if is_rw:
                t_acc["rework_calls"] += 1
            if is_first_pass:
                t_acc["first_pass_ok"] += 1
            if is_bloat:
                t_acc["bloat_calls"] += 1
            if is_deg:
                t_acc["degenerate_calls"] += 1
            if is_ttl:
                t_acc["cache_ttl_risk_calls"] += 1
            t_acc["files_read_count"] += f_cnt
            t_acc["prompt_tokens"] += p_tok
            t_acc["completion_tokens"] += c_tok
            t_acc["bytes_read_locally"] += b_loc
            t_acc["bytes_returned_to_cloud"] += b_ret
            t_acc["gross_cost_usd"] += cost
            t_acc["cloud_reingestion_cost_usd"] += reing_c
            t_acc["net_cost_usd"] += net_c

            # By Session
            s_acc = by_session_acc.setdefault(
                sid,
                {
                    "session_id": sid,
                    "started_at": created,
                    "last_call_at": created,
                    "calls": 0,
                    "ok_calls": 0,
                    "failed_calls": 0,
                    "rework_calls": 0,
                    "first_pass_ok": 0,
                    "bloat_calls": 0,
                    "degenerate_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "bytes_read_locally": 0,
                    "bytes_returned_to_cloud": 0,
                    "gross_cost_usd": 0.0,
                    "net_cost_usd": 0.0,
                    "total_latency_ms": 0.0,
                    "models": set(),
                    "tags": set(),
                },
            )
            s_acc["started_at"] = min(s_acc["started_at"], created)
            s_acc["last_call_at"] = max(s_acc["last_call_at"], created)
            s_acc["calls"] += 1
            if st == "ok":
                s_acc["ok_calls"] += 1
            else:
                s_acc["failed_calls"] += 1
            if is_rw:
                s_acc["rework_calls"] += 1
            if is_first_pass:
                s_acc["first_pass_ok"] += 1
            if is_bloat:
                s_acc["bloat_calls"] += 1
            if is_deg:
                s_acc["degenerate_calls"] += 1
            s_acc["prompt_tokens"] += p_tok
            s_acc["completion_tokens"] += c_tok
            s_acc["bytes_read_locally"] += b_loc
            s_acc["bytes_returned_to_cloud"] += b_ret
            s_acc["gross_cost_usd"] += cost
            s_acc["net_cost_usd"] += net_c
            s_acc["total_latency_ms"] += lat
            s_acc["models"].add(mdl)
            s_acc["tags"].add(tag)

        # Zero-fill continuous timeseries buckets for bounded windows
        window_spans = {
            "1h": 3600.0,
            "24h": 86400.0,
            "daily": 86400.0,
            "7d": 7 * 86400.0,
            "weekly": 7 * 86400.0,
            "30d": 30 * 86400.0,
        }
        timeseries_list: list[dict[str, Any]] = []
        if norm_period in window_spans:
            span = window_spans[norm_period]
            end_b = int(now_ts // bucket_secs) * bucket_secs
            start_b = int((now_ts - span) // bucket_secs) * bucket_secs
            cur_b = start_b
            while cur_b <= end_b:
                timeseries_list.append(bucket_acc.get(cur_b) or _empty_bucket(cur_b))
                cur_b += bucket_secs
        elif bucket_acc:
            start_b = min(bucket_acc)
            end_b = max(bucket_acc)
            # Only zero-fill if reasonable bucket count (<= 120), else return non-empty sorted buckets
            if ((end_b - start_b) // bucket_secs) <= 120:
                cur_b = start_b
                while cur_b <= end_b:
                    timeseries_list.append(bucket_acc.get(cur_b) or _empty_bucket(cur_b))
                    cur_b += bucket_secs
            else:
                for b_start in sorted(bucket_acc):
                    timeseries_list.append(bucket_acc[b_start])

        final_timeseries: list[dict[str, Any]] = []
        for b in timeseries_list:
            final_timeseries.append(
                {
                    "bucket_start": b["bucket_start"],
                    "timestamp": b["timestamp"],
                    "label": b["label"],
                    "calls": b["calls"],
                    "ok_calls": b["ok_calls"],
                    "failed_calls": b["failed_calls"],
                    "rework_calls": b["rework_calls"],
                    "cold_starts": b["cold_starts"],
                    "prompt_tokens": b["prompt_tokens"],
                    "completion_tokens": b["completion_tokens"],
                    "total_tokens": b["prompt_tokens"] + b["completion_tokens"],
                    "bytes_read_locally": b["bytes_read_locally"],
                    "bytes_returned_to_cloud": b["bytes_returned_to_cloud"],
                    "gross_cost_usd": round(b["gross_cost_usd"], 6),
                    "net_cost_usd": round(b["net_cost_usd"], 6),
                    "avg_latency_ms": _round_opt(_safe_mean(b["_latencies"]), 1),
                    "avg_ttft_ms": _round_opt(_safe_mean(b["_ttfts"]), 1),
                    "avg_tokens_per_sec": _round_opt(_safe_mean(b["_tps"]), 2),
                }
            )

        # Finalize by_model
        by_model_list: list[dict[str, Any]] = []
        for m in sorted(
            by_model_acc.values(), key=lambda x: (x["calls"], x["net_cost_usd"]), reverse=True
        ):
            c = m["calls"]
            b_loc = m["bytes_read_locally"]
            b_ret = m["bytes_returned_to_cloud"]
            by_model_list.append(
                {
                    "model": m["model"],
                    "calls": c,
                    "successful_calls": m["successful_calls"],
                    "failed_calls": m["failed_calls"],
                    "rework_calls": m["rework_calls"],
                    "success_rate": round(m["successful_calls"] / c, 4) if c else None,
                    "rework_rate": round(m["rework_calls"] / c, 4) if c else None,
                    "first_pass_yield": round(m["first_pass_ok"] / c, 4) if c else None,
                    "cold_starts": m["cold_starts"],
                    "prompt_tokens": m["prompt_tokens"],
                    "completion_tokens": m["completion_tokens"],
                    "total_tokens": m["prompt_tokens"] + m["completion_tokens"],
                    "bytes_read_locally": b_loc,
                    "bytes_returned_to_cloud": b_ret,
                    "context_compression_ratio": round(b_loc / b_ret, 2)
                    if (b_loc > 0 and b_ret > 0)
                    else None,
                    "gross_cost_avoided_usd": round(m["gross_cost_usd"], 6),
                    "net_cost_avoided_usd": round(m["net_cost_usd"], 6),
                    "avg_latency_ms": _round_opt(_safe_mean(m["_latencies"]), 1),
                    "p50_latency_ms": _round_opt(_percentile(m["_latencies"], 50), 1),
                    "p95_latency_ms": _round_opt(_percentile(m["_latencies"], 95), 1),
                    "avg_ttft_ms": _round_opt(_safe_mean(m["_ttfts"]), 1),
                    "warm_avg_ttft_ms": _round_opt(_safe_mean(m["_warm_ttfts"]), 1),
                    "cold_avg_ttft_ms": _round_opt(_safe_mean(m["_cold_ttfts"]), 1),
                    "avg_tokens_per_sec": _round_opt(_safe_mean(m["_tps"]), 2),
                }
            )

        # Finalize by_task_tag
        by_tag_list: list[dict[str, Any]] = []
        for t in sorted(
            by_tag_acc.values(), key=lambda x: (x["net_cost_usd"], x["calls"]), reverse=True
        ):
            c = t["calls"]
            sr = round(t["successful_calls"] / c, 4) if c else None
            rw = round(t["rework_calls"] / c, 4) if c else None
            b_loc = t["bytes_read_locally"]
            b_ret = t["bytes_returned_to_cloud"]
            comp = round(b_loc / b_ret, 2) if (b_loc > 0 and b_ret > 0) else None
            by_tag_list.append(
                {
                    "task_tag": t["task_tag"],
                    "calls": c,
                    "successful_calls": t["successful_calls"],
                    "failed_calls": t["failed_calls"],
                    "rework_calls": t["rework_calls"],
                    "bloat_calls": t["bloat_calls"],
                    "degenerate_calls": t["degenerate_calls"],
                    "cache_ttl_risk_calls": t["cache_ttl_risk_calls"],
                    "success_rate": sr,
                    "rework_rate": rw,
                    "first_pass_yield": round(t["first_pass_ok"] / c, 4) if c else None,
                    "files_read_count": t["files_read_count"],
                    "prompt_tokens": t["prompt_tokens"],
                    "completion_tokens": t["completion_tokens"],
                    "total_tokens": t["prompt_tokens"] + t["completion_tokens"],
                    "bytes_read_locally": b_loc,
                    "bytes_returned_to_cloud": b_ret,
                    "context_compression_ratio": comp,
                    "gross_cost_avoided_usd": round(t["gross_cost_usd"], 6),
                    "cloud_reingestion_cost_usd": round(t["cloud_reingestion_cost_usd"], 6),
                    "net_cost_avoided_usd": round(t["net_cost_usd"], 6),
                    "avg_cost_saved_per_call_usd": round(t["net_cost_usd"] / c, 6) if c else 0.0,
                    "avg_latency_ms": _round_opt(_safe_mean(t["_latencies"]), 1),
                    "verdict": _classify_tag_verdict(
                        c,
                        sr,
                        rw,
                        t["net_cost_usd"],
                        comp,
                        task_tag=t["task_tag"],
                        bytes_read_locally=b_loc,
                        bloat_calls=t["bloat_calls"],
                        degenerate_calls=t["degenerate_calls"],
                    ),
                }
            )

        skips = self.get_skips_summary(
            period=norm_period,
            session_id=session_id,
            task_tag=task_tag,
            now=now_ts,
        )
        skips_by_session = skips.get("by_session") or {}

        # Finalize sessions (including skip-only sessions with 0 delegation calls)
        all_session_entries: list[dict[str, Any]] = []
        seen_sids: set[str] = set()
        for s in by_session_acc.values():
            sid = s["session_id"]
            seen_sids.add(sid)
            b_loc = s["bytes_read_locally"]
            b_ret = s["bytes_returned_to_cloud"]
            s_skip = skips_by_session.get(sid) or {}
            plq_skips = int(s_skip.get("prior_low_quality_skips", 0))
            esc_files = int(s_skip.get("escalated_files_count", 0))
            s_denom = s["calls"] + esc_files
            started_ts = min(s["started_at"], float(s_skip["started_at"])) if s_skip else s["started_at"]
            last_ts = max(s["last_call_at"], float(s_skip["last_at"])) if s_skip else s["last_call_at"]
            all_session_entries.append(
                {
                    "_sort_ts": last_ts,
                    "session_id": sid,
                    "started_at": datetime.fromtimestamp(started_ts, tz=timezone.utc).isoformat(),
                    "last_call_at": datetime.fromtimestamp(last_ts, tz=timezone.utc).isoformat(),
                    "duration_seconds": round(max(0.0, last_ts - started_ts), 1),
                    "calls": s["calls"],
                    "ok_calls": s["ok_calls"],
                    "failed_calls": s["failed_calls"],
                    "rework_calls": s["rework_calls"],
                    "bloat_calls": s["bloat_calls"],
                    "degenerate_calls": s["degenerate_calls"],
                    "first_pass_yield": round(s["first_pass_ok"] / s["calls"], 4) if s["calls"] else None,
                    "quality_adjusted_yield": round(s["first_pass_ok"] / s_denom, 4) if s_denom else None,
                    "skip_count": int(s_skip.get("skip_count", 0)),
                    "prior_low_quality_skips": plq_skips,
                    "escalated_files_count": esc_files,
                    "session_escalated": plq_skips > 0,
                    "skip_only": False,
                    "skip_reasons": list(s_skip.get("reasons") or []),
                    "total_tokens": s["prompt_tokens"] + s["completion_tokens"],
                    "bytes_read_locally": b_loc,
                    "bytes_returned_to_cloud": b_ret,
                    "context_compression_ratio": round(b_loc / b_ret, 2)
                    if (b_loc > 0 and b_ret > 0)
                    else None,
                    "gross_cost_avoided_usd": round(s["gross_cost_usd"], 6),
                    "net_cost_avoided_usd": round(s["net_cost_usd"], 6),
                    "total_latency_ms": round(s["total_latency_ms"], 1),
                    "models": sorted(s["models"]),
                    "tags": sorted(s["tags"]),
                }
            )

        # Include skip-only sessions (0 run_local_llm calls, >=1 record_delegation_skip)
        if not model and not status and not rework_only:
            for sid, s_skip in skips_by_session.items():
                if sid in seen_sids:
                    continue
                unique_sessions.add(sid)
                started_ts = float(s_skip["started_at"])
                last_ts = float(s_skip["last_at"])
                plq_skips = int(s_skip.get("prior_low_quality_skips", 0))
                esc_files = int(s_skip.get("escalated_files_count", 0))
                all_session_entries.append(
                    {
                        "_sort_ts": last_ts,
                        "session_id": sid,
                        "started_at": datetime.fromtimestamp(started_ts, tz=timezone.utc).isoformat(),
                        "last_call_at": datetime.fromtimestamp(last_ts, tz=timezone.utc).isoformat(),
                        "duration_seconds": round(max(0.0, last_ts - started_ts), 1),
                        "calls": 0,
                        "ok_calls": 0,
                        "failed_calls": 0,
                        "rework_calls": 0,
                        "bloat_calls": 0,
                        "degenerate_calls": 0,
                        "first_pass_yield": None,
                        "quality_adjusted_yield": 0.0 if esc_files > 0 else None,
                        "skip_count": int(s_skip.get("skip_count", 0)),
                        "prior_low_quality_skips": plq_skips,
                        "escalated_files_count": esc_files,
                        "session_escalated": plq_skips > 0,
                        "skip_only": True,
                        "skip_reasons": list(s_skip.get("reasons") or []),
                        "total_tokens": 0,
                        "bytes_read_locally": 0,
                        "bytes_returned_to_cloud": 0,
                        "context_compression_ratio": None,
                        "gross_cost_avoided_usd": 0.0,
                        "net_cost_avoided_usd": 0.0,
                        "total_latency_ms": 0.0,
                        "models": [],
                        "tags": list(s_skip.get("tags") or []),
                    }
                )

        sessions_list: list[dict[str, Any]] = []
        for entry in sorted(all_session_entries, key=lambda x: x["_sort_ts"], reverse=True)[:50]:
            entry.pop("_sort_ts", None)
            sessions_list.append(entry)

        # Finalize tool_invocations
        tool_invocations = [
            {
                "tool_name": str(r["tool_name"]),
                "calls": int(r["calls"]),
                "ok_calls": int(r["ok_calls"] or 0),
                "error_calls": int(r["error_calls"] or 0),
                "avg_latency_ms": _round_opt(r["avg_latency_ms"], 1),
                "last_called_at": datetime.fromtimestamp(
                    float(r["last_called_at"]), tz=timezone.utc
                ).isoformat()
                if r["last_called_at"] is not None
                else None,
            }
            for r in tool_event_rows
        ]

        # Round heatmap costs
        for row_cells in heatmap:
            for cell in row_cells:
                cell["net_cost_usd"] = round(cell["net_cost_usd"], 6)

        compression = (
            round(bytes_read_locally / bytes_returned_to_cloud, 2)
            if (bytes_read_locally > 0 and bytes_returned_to_cloud > 0)
            else None
        )
        esc_files_total = skips.get("escalated_files_count", 0)
        q_denom = total_calls + esc_files_total
        quality_adjusted_yield = round(first_pass_ok / q_denom, 4) if q_denom > 0 else None

        return {
            "period": norm_period,
            "bucket_seconds": bucket_secs,
            "generated_at": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
            "filters": {
                "model": model,
                "task_tag": task_tag,
                "session_id": session_id,
                "status": status,
                "rework_only": rework_only,
            },
            "summary": {
                "total_calls": total_calls,
                "successful_calls": ok_calls,
                "error_calls": error_calls,
                "timeout_calls": timeout_calls,
                "success_rate": round(ok_calls / total_calls, 4) if total_calls else None,
                "rework_calls": rework_calls,
                "rework_rate": round(rework_calls / total_calls, 4) if total_calls else None,
                "first_pass_ok_calls": first_pass_ok,
                "first_pass_yield": round(first_pass_ok / total_calls, 4) if total_calls else None,
                "quality_adjusted_yield": quality_adjusted_yield,
                "cold_start_calls": cold_start_calls,
                "cold_start_rate": round(cold_start_calls / total_calls, 4) if total_calls else None,
                "bloat_calls": bloat_calls,
                "degenerate_calls": degenerate_calls,
                "cache_ttl_risk_calls": cache_ttl_risk_calls,
                "total_skips": skips["total_skips"],
                "escalated_sessions": skips.get("escalated_sessions", 0),
                "escalated_files_count": esc_files_total,
                "total_load_duration_ms": round(total_load_ms, 1),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "files_read_count": files_read_count,
                "calls_with_files": calls_with_files,
                "pass_by_ref_rate": round(calls_with_files / total_calls, 4) if total_calls else None,
                "bytes_read_locally": bytes_read_locally,
                "bytes_returned_to_cloud": bytes_returned_to_cloud,
                "bytes_saved_from_cloud": max(0, bytes_read_locally - bytes_returned_to_cloud),
                "net_bytes_saved_from_cloud": bytes_read_locally - bytes_returned_to_cloud,
                "context_compression_ratio": compression,
                "gross_cost_avoided_usd": round(gross_cost_usd, 6),
                "rework_cost_usd": round(rework_cost_usd, 6),
                "bloat_cost_usd": round(bloat_cost_usd, 6),
                "degenerate_cost_usd": round(degenerate_cost_usd, 6),
                "cloud_reingestion_cost_usd": round(cloud_reingestion_cost_usd, 6),
                "net_cost_avoided_usd": round(net_cost_usd, 6),
                "avg_cost_saved_per_call_usd": round(net_cost_usd / total_calls, 6)
                if total_calls
                else 0.0,
                "total_latency_ms": round(total_latency_ms, 1),
                "wasted_latency_ms": round(wasted_latency_ms, 1),
                "avg_latency_ms": _round_opt(_safe_mean(ok_latencies), 1),
                "p50_latency_ms": _round_opt(_percentile(ok_latencies, 50), 1),
                "p95_latency_ms": _round_opt(_percentile(ok_latencies, 95), 1),
                "avg_ttft_ms": _round_opt(_safe_mean(ok_ttfts), 1),
                "p50_ttft_ms": _round_opt(_percentile(ok_ttfts, 50), 1),
                "p95_ttft_ms": _round_opt(_percentile(ok_ttfts, 95), 1),
                "warm_avg_ttft_ms": _round_opt(_safe_mean(warm_ttfts), 1),
                "cold_avg_ttft_ms": _round_opt(_safe_mean(cold_ttfts), 1),
                "avg_tokens_per_sec": _round_opt(_safe_mean(ok_tps), 2),
                "unique_sessions": len(unique_sessions),
                "active_days": len(active_days),
                "first_call_at": datetime.fromtimestamp(min_ts, tz=timezone.utc).isoformat()
                if min_ts is not None
                else None,
                "last_call_at": datetime.fromtimestamp(max_ts, tz=timezone.utc).isoformat()
                if max_ts is not None
                else None,
            },
            "timeseries": final_timeseries,
            "activity_heatmap": heatmap,
            "by_model": by_model_list,
            "by_task_tag": by_tag_list,
            "by_rework_reason": sorted(
                [
                    {
                        "reason": v["reason"],
                        "calls": v["calls"],
                        "wasted_latency_ms": round(v["wasted_latency_ms"], 1),
                        "gross_cost_usd": round(v["gross_cost_usd"], 6),
                    }
                    for v in by_rework_acc.values()
                ],
                key=lambda x: x["calls"],
                reverse=True,
            ),
            "by_error_type": sorted(
                [
                    {
                        "error_type": v["error_type"],
                        "calls": v["calls"],
                        "wasted_latency_ms": round(v["wasted_latency_ms"], 1),
                    }
                    for v in by_error_acc.values()
                ],
                key=lambda x: x["calls"],
                reverse=True,
            ),
            "sessions": sessions_list,
            "tool_invocations": tool_invocations,
            "skips": skips,
            "filter_options": {
                "models": all_models,
                "task_tags": all_tags,
                "sessions": recent_session_opts,
            },
        }

    def list_calls(
        self,
        *,
        period: str = "7d",
        session_id: str | None = None,
        model: str | None = None,
        task_tag: str | None = None,
        status: str | None = None,
        rework_only: bool = False,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Return paginated individual delegation call records for inspection or export."""
        safe_limit = max(1, min(int(limit), 5000))
        safe_offset = max(0, int(offset))
        where_sql, params = self._build_filters(
            period=period,
            session_id=session_id,
            model=model,
            task_tag=task_tag,
            status=status,
            rework_only=rework_only,
            search=search,
            now=now,
        )

        with self._lock:
            total_row = self._conn.execute(
                f"SELECT COUNT(*) AS cnt FROM delegation_calls WHERE {where_sql}",
                params,
            ).fetchone()
            rows = self._conn.execute(
                f"""
                SELECT *
                FROM delegation_calls
                WHERE {where_sql}
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, safe_limit, safe_offset],
            ).fetchall()

        return {
            "total": int(total_row["cnt"] or 0),
            "limit": safe_limit,
            "offset": safe_offset,
            "items": [_row_to_call_dict(r) for r in rows],
        }

    def get_call_detail(self, call_id: int) -> dict[str, Any] | None:
        """Return a single delegation call plus neighboring calls in the same session."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM delegation_calls WHERE id = ?",
                (call_id,),
            ).fetchone()
            if row is None:
                return None

            call = _row_to_call_dict(row)
            neighbors_rows = self._conn.execute(
                """
                SELECT id, timestamp, created_at, model, task_tag, status,
                       is_rework, rework_reason, total_latency_ms,
                       prompt_tokens, completion_tokens, estimated_cost_usd,
                       instruction_preview
                FROM delegation_calls
                WHERE session_id = ?
                ORDER BY created_at ASC, id ASC
                LIMIT 40
                """,
                (row["session_id"],),
            ).fetchall()

        neighbors = [
            {
                "id": int(nr["id"]),
                "is_current": int(nr["id"]) == call_id,
                "timestamp": str(nr["timestamp"]),
                "model": str(nr["model"]),
                "task_tag": nr["task_tag"] or "(untagged)",
                "status": str(nr["status"]),
                "is_rework": bool(nr["is_rework"]),
                "rework_reason": nr["rework_reason"],
                "total_latency_ms": round(float(nr["total_latency_ms"] or 0.0), 1),
                "total_tokens": int(nr["prompt_tokens"] or 0) + int(nr["completion_tokens"] or 0),
                "estimated_cost_usd": round(float(nr["estimated_cost_usd"] or 0.0), 6),
                "instruction_preview": nr["instruction_preview"],
            }
            for nr in neighbors_rows
        ]
        call["session_neighbors"] = neighbors
        return call

    def get_prometheus_aggregates(self) -> dict[str, Any]:
        """Return cumulative metrics grouped by model/status/task_tag for Prometheus exposition."""
        with self._lock:
            call_rows = self._conn.execute(
                """
                SELECT
                    model,
                    COALESCE(NULLIF(TRIM(task_tag), ''), 'untagged') AS task_tag,
                    status,
                    COUNT(*) AS calls,
                    SUM(CASE WHEN is_rework = 1 THEN 1 ELSE 0 END) AS rework_calls,
                    SUM(CASE WHEN cold_start = 1 THEN 1 ELSE 0 END) AS cold_starts,
                    SUM(CASE WHEN context_bloat = 1 THEN 1 ELSE 0 END) AS bloat_calls,
                    SUM(CASE WHEN degenerate_output = 1 THEN 1 ELSE 0 END) AS degenerate_calls,
                    SUM(CASE WHEN cache_ttl_risk = 1 THEN 1 ELSE 0 END) AS cache_ttl_risk_calls,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(bytes_read_locally), 0) AS bytes_read_locally,
                    COALESCE(SUM(bytes_returned_to_cloud), 0) AS bytes_returned_to_cloud,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd,
                    COALESCE(SUM(cloud_reingestion_cost_usd), 0.0) AS cloud_reingestion_cost_usd,
                    COALESCE(SUM(total_latency_ms), 0.0) AS latency_sum_ms
                FROM delegation_calls
                GROUP BY model, task_tag, status
                """
            ).fetchall()

            skip_rows = self._conn.execute(
                """
                SELECT reason_code, COUNT(*) AS skips
                FROM delegation_skips
                GROUP BY reason_code
                """
            ).fetchall()

            model_perf = self.get_rolling_model_performance(window=20)

        return {
            "groups": [dict(r) for r in call_rows],
            "skips": [dict(r) for r in skip_rows],
            "model_perf": model_perf,
        }
