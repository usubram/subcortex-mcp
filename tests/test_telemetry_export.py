"""Fleet telemetry export: nothing private leaves the machine, org settings win, merge dedupes."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from subcortex import client_telemetry
from subcortex import telemetry_export as tx
from subcortex.telemetry import TelemetryStore

SECRETS = ["SECRET-INSTRUCTION", "/home/alice", "contract-acme.md", "private note", "alice",
           "workstation-7", "10.13.0.5", "aiko.keller", "DE31 5001", "PROMPT-TEXT"]


def seed(db: Path) -> None:
    """One row in every table the exporter reads, each carrying private text it must drop."""
    store = TelemetryStore(db)
    client_telemetry.ensure_schema(store)
    c = store._conn
    now = time.time()
    c.execute("""INSERT INTO delegation_calls (session_id, timestamp, created_at, backend_type, backend_url, model,
                 task_tag, status, error_message, prompt_tokens, completion_tokens, files_count, files_json,
                 total_latency_ms, reference_model, estimated_cost_usd, net_cost_avoided_usd, instruction_chars,
                 instruction_preview, instruction_hash, output_format, file_specs_json, call_key, checks_json)
                 VALUES ('srv1', 't', ?, 'ollama', 'http://10.13.0.5:30068', 'qwen3:30b', 'Extraction /home/alice',
                 'ok', 'failed reading /home/alice/contract-acme.md', 900, 120, 2,
                 '["/home/alice/contract-acme.md"]', 1500.0, 'claude-sonnet-5-5', 0.05, 0.04, 40,
                 'SECRET-INSTRUCTION about aiko.keller', 'abcd', 'fields', '["/home/alice/contract-acme.md"]',
                 'ask_123:retry', '{"fields": 7, "verified": 6, "judge": 1, "failed": 0, "note": "DE31 5001"}')""",
              (now,))
    c.execute("""INSERT INTO mcp_tool_events (session_id, timestamp, created_at, tool_name, status, latency_ms,
                 metadata_json) VALUES ('srv1', 't', ?, 'ask', 'ok', 1600.0,
                 '{"status": "ok", "output": "fields", "write_to": true, "local_calls": 2, "path": "/home/alice"}')""",
              (now,))
    c.execute("""INSERT INTO delegation_skips (session_id, timestamp, created_at, reason_code, task_tag,
                 candidate_files_json, note) VALUES ('srv1', 't', ?, 'small_edit', 'scout',
                 '["/home/alice/a.py"]', 'private note')""", (now,))
    c.execute("""INSERT INTO call_feedback (session_id, created_at, event, reason_code, call_keys_json, files_json,
                 task_class, note) VALUES ('srv1', ?, 'reject', 'incomplete', '["ask_123"]', '[]', 'extraction',
                 'private note')""", (now,))
    c.execute("""INSERT INTO client_sessions (client_session_id, client_pid, source, cwd, transcript_path, created_at)
                 VALUES ('cs1', 42, 'startup', '/home/alice/repo', '/home/alice/.claude/t.jsonl', ?)""", (now,))
    c.execute("""INSERT INTO tool_io (server_session_id, client_session_id, client_session_via, tool_name, status,
                 accepted_at, returned_at, blocked_seconds, args_bytes, result_bytes, call_id)
                 VALUES ('srv1', 'cs1', 'pid', 'ask', 'ok', ?, ?, 1.6, 300, 400, 1)""", (now, now))
    c.execute("""INSERT INTO client_otel_events (session_id, prompt_id, name, ts, model, cost_usd, input_tokens,
                 output_tokens, cache_read_tokens, cache_creation_tokens, extra_json, received_at)
                 VALUES ('cs1', 'p1', 'api_request', ?, 'claude-sonnet-5-5', 0.03, 4, 300, 29000, 5800,
                 '{"prompt": "PROMPT-TEXT"}', ?)""", (now, now))
    c.execute("""INSERT INTO client_otel_metrics (session_id, name, type_attr, value, raw_value, temporality,
                 series_key, start_ts, end_ts, received_at) VALUES ('cs1', 'claude_code.commit.count', NULL, 1, '1',
                 'delta', '["host.name", "workstation-7"]', ?, ?, ?)""", (now - 10, now, now))
    c.commit()
    store.close()


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db = self.tmp / "data" / "telemetry.db"
        self.db.parent.mkdir()
        seed(self.db)
        self.local_cfg = self.tmp / "config.toml"
        self.config = SimpleNamespace(db_path=self.db, config_path=self.local_cfg, holdout_rate=0.0,
                                      backend_url="http://10.13.0.5:30068", backend_type="ollama",
                                      default_model="qwen3:30b", data_policy="lan_ok")
        # no system managed file on test machines
        self._sys = mock.patch.object(tx, "system_managed_path", return_value=self.tmp / "no-such" / "managed.toml")
        self._sys.start()
        self._host = mock.patch.object(tx.socket, "gethostname", return_value="workstation-7")
        self._host.start()
        self._user = mock.patch.object(tx, "_os_user", return_value="alice")
        self._user.start()

    def tearDown(self) -> None:
        self._sys.stop()
        self._host.stop()
        self._user.stop()
        self._tmp.cleanup()

    def managed(self, **kw: object) -> dict[str, str]:
        body = {"enabled": True, "dir": str(self.tmp / "export"), "salt": "org-salt", "org": "acme",
                "team": "payments", **kw}
        path = self.tmp / "managed.toml"
        path.write_text("[telemetry_export]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in body.items()))
        return {"SUBCORTEX_MANAGED_CONFIG": str(path)}

    def exported(self) -> list[dict]:
        return [json.loads(line) for f in sorted((self.tmp / "export").rglob("*.jsonl"))
                for line in f.read_text().splitlines()]


class ExportTests(Base):
    def test_every_type_is_exported_and_nothing_private_leaves(self) -> None:
        env = self.managed()
        res = tx.export(self.config, env=env)
        self.assertEqual(res["exported"], 8)
        text = "\n".join(f.read_text() for f in (self.tmp / "export").rglob("*.jsonl"))
        for secret in SECRETS:
            self.assertNotIn(secret, text, secret)
        events = self.exported()
        self.assertEqual({e["type"] for e in events}, set(tx.TYPES))
        for e in events:
            self.assertEqual(e["schema"], tx.SCHEMA)
            self.assertEqual((e["org"], e["team"]), ("acme", "payments"))
        ask = next(e for e in events if e["type"] == "ask")
        self.assertEqual((ask["checks_verified"], ask["checks_judge"]), (6, 1))
        self.assertEqual(ask["backend_where"], "lan_or_remote")
        self.assertEqual(ask["task_class"], "extraction")  # cut at the first unsafe character
        fb = next(e for e in events if e["type"] == "feedback")
        self.assertEqual(fb["call_refs"], [ask["call_ref"]])  # feedback joins its ask without the key
        self.assertTrue(fb["has_note"])
        tool = next(e for e in events if e["type"] == "tool_call")
        self.assertEqual((tool["meta_write_to"], tool["meta_local_calls"]), (True, 2))
        self.assertNotIn("meta_path", tool)
        cloud = next(e for e in events if e["type"] == "cloud_event")
        sess = next(e for e in events if e["type"] == "session")
        self.assertEqual(cloud["client_session_ref"], sess["client_session_ref"])
        self.assertEqual(ask["client_session_ref"], sess["client_session_ref"])  # via tool_io
        self.assertEqual(cloud["cost_usd"], 0.03)

    def test_managed_config_cannot_be_turned_off_locally(self) -> None:
        self.local_cfg.write_text("[telemetry_export]\nenabled = false\nteam = \"mine\"\n")
        s = tx.load_settings(self.config, self.managed())
        self.assertTrue(s.enabled and s.required)
        self.assertEqual(s.team, "payments")
        self.assertEqual(tx.export(self.config, env=self.managed())["exported"], 8)

    def test_system_managed_file_beats_the_environment(self) -> None:
        system = self.tmp / "system.toml"
        system.write_text('[telemetry_export]\nenabled = true\nsalt = "sys"\nteam = "infra"\n')
        with mock.patch.object(tx, "system_managed_path", return_value=system):
            s = tx.load_settings(self.config, self.managed(team="from-env"))
        self.assertEqual((s.team, s.managed_path, s.salt_source), ("infra", str(system), "managed"))

    def test_off_without_any_config(self) -> None:
        self.assertEqual(tx.export(self.config, env={})["reason"], "disabled")
        self.assertFalse((self.tmp / "export").exists())

    def test_only_new_rows_are_exported_and_the_interval_is_kept(self) -> None:
        env = self.managed()
        tx.export(self.config, env=env)
        self.assertEqual(tx.export(self.config, env=env)["reason"], "not due")
        self.assertEqual(tx.export(self.config, env=env, force=True)["exported"], 0)
        store = TelemetryStore(self.db)
        store._conn.execute("INSERT INTO delegation_skips (session_id, timestamp, created_at, reason_code) "
                            "VALUES ('srv1', 't', ?, 'policy')", (time.time(),))
        store._conn.commit()
        store.close()
        res = tx.export(self.config, env=env, force=True)
        self.assertEqual(res["exported"], 1)
        self.assertEqual(sum(1 for e in self.exported() if e["type"] == "skip"), 2)

    def test_pseudonyms_join_across_machines_only_under_the_same_salt(self) -> None:
        a = tx.identity(tx.load_settings(self.config, self.managed()))
        with mock.patch.object(tx.socket, "gethostname", return_value="laptop-2"):
            b = tx.identity(tx.load_settings(self.config, self.managed()))
        c = tx.identity(tx.load_settings(self.config, self.managed(salt="other")))
        self.assertEqual(a["developer_id"], b["developer_id"])
        self.assertNotEqual(a["machine_id"], b["machine_id"])
        self.assertNotEqual(a["developer_id"], c["developer_id"])

    def test_status_names_what_is_pending_and_what_is_never_sent(self) -> None:
        st = tx.status(self.config, self.managed())
        self.assertTrue(st["required_by_org"])
        self.assertEqual(st["pending_events"]["ask"], 1)
        self.assertIn("prompts", st["never_sent"])


class WatchTests(Base):
    def test_watch_prints_only_new_events_and_changes_nothing(self) -> None:
        lines: list[str] = []
        looks = iter(range(3))

        def stop() -> bool:
            n = next(looks, None)
            if n == 1:  # a new row arrives after the first look
                store = TelemetryStore(self.db)
                store._conn.execute("INSERT INTO delegation_skips (session_id, timestamp, created_at, reason_code,"
                                    " note) VALUES ('srv1', 't', ?, 'policy', 'private note')", (time.time(),))
                store._conn.commit()
                store.close()
            return n is None

        tx.watch(self.config, interval=0, emit=lines.append, stop=stop, env=self.managed())
        self.assertEqual(len(lines), 1)
        self.assertIn("skip", lines[0])
        self.assertIn("reason_code=policy", lines[0])
        self.assertNotIn("private", lines[0])
        self.assertFalse((self.db.parent / tx.STATE_FILE).exists())


class MergeAndReportTests(Base):
    def test_merge_dedupes_and_the_report_covers_usage_cloud_and_feedback(self) -> None:
        tx.export(self.config, env=self.managed())
        out = self.tmp / "fleet.db"
        first = tx.merge([self.tmp / "export"], out)
        self.assertEqual(first["inserted"], 9)  # 8 events + 1 install record
        again = tx.merge([self.tmp / "export"], out)
        self.assertEqual((again["inserted"], again["duplicates"]), (0, 9))
        rep = tx.report(out)
        self.assertEqual(rep["fleet"]["developers"], 1)
        self.assertEqual(rep["usage"][0]["grp"], "payments")
        self.assertEqual(rep["usage"][0]["verified"], 6)
        self.assertEqual(rep["cloud_spend"][0]["cost_usd"], 0.03)
        self.assertEqual(rep["fleet"]["share_of_asks_written_to_answer"], 1.0)
        self.assertIn("Local model usage", tx.format_report(rep))
        self.assertEqual([(r["use"], r["sessions"]) for r in rep["sessions_by_use"]], [("used", 1)])
        csvs = tx.export_csv(out, self.tmp / "csv")
        self.assertEqual(len(csvs), len(tx.TYPES))

    def test_report_counts_sessions_that_never_called_subcortex(self) -> None:
        out = self.tmp / "fleet.db"
        f = self.tmp / "in" / "m" / "x.jsonl"
        f.parent.mkdir(parents=True)
        base = {"schema": tx.SCHEMA, "ts": "2026-12-21T00:00:00+00:00", "team": "t", "developer_id": "d"}
        lines = [
            {**base, "type": "cloud_event", "event_id": "c1", "client_session_ref": "s1", "name": "api_request",
             "cost_usd": 1.2},
            {**base, "type": "cloud_event", "event_id": "c2", "client_session_ref": "s2", "name": "api_request",
             "cost_usd": 0.4},
            {**base, "type": "tool_io", "event_id": "t1", "client_session_ref": "s2", "tool": "feedback"},
        ]
        f.write_text("".join(json.dumps(x) + "\n" for x in lines))
        tx.merge([self.tmp / "in"], out)
        rows = {r["use"]: r for r in tx.report(out)["sessions_by_use"]}
        self.assertEqual((rows["never_called"]["sessions"], rows["never_called"]["cloud_cost_usd"]), (1, 1.2))
        self.assertEqual(rows["declined"]["sessions"], 1)

    def test_report_survives_a_fleet_that_sent_only_some_types(self) -> None:
        out = self.tmp / "fleet.db"
        line = {"schema": tx.SCHEMA, "type": "ask", "event_id": "e1", "ts": "2026-12-21T00:00:00+00:00",
                "team": "t", "developer_id": "d", "status": "ok", "latency_ms": 10}
        f = self.tmp / "in" / "m" / "x.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps(line) + "\nnot json\n" + json.dumps({"type": "ask"}) + "\n")
        stats = tx.merge([self.tmp / "in"], out)
        self.assertEqual((stats["inserted"], stats["skipped"]), (1, 2))
        rep = tx.report(out, by="week")
        self.assertEqual(rep["usage"][0]["asks"], 1)
        self.assertIsNone(rep["usage"][0]["verified"])
        self.assertEqual(rep["cloud_spend"], [])
        self.assertEqual(rep["fleet"]["developers"], 1)
        self.assertEqual(rep["fleet"]["from"], "2026-12-21T00:00:00+00:00")

    def test_cloud_event_string_false_exports_as_false_and_model_name_matches(self) -> None:
        store = TelemetryStore(self.db)
        client_telemetry.ensure_schema(store)
        now = time.time()
        store._conn.execute(
            "INSERT INTO client_otel_events (session_id, name, ts, tool_name, success, received_at) "
            "VALUES ('cs1', 'tool_result', ?, 'Bash', 'false', ?)", (now, now))
        store._conn.execute(
            "INSERT INTO mcp_tool_events (session_id, timestamp, created_at, tool_name, status, latency_ms, "
            "metadata_json) VALUES ('srv1', 't', ?, 'ask', 'ok', 100.0, '{\"model\": \"Qwen/Qwen2.5-Coder-7B\"}')",
            (now,))
        store._conn.commit()
        store.close()
        tx.export(self.config, env=self.managed())
        events = self.exported()
        tr = next(e for e in events if e["type"] == "cloud_event" and e["name"] == "tool_result")
        self.assertIs(tr["success"], False)
        tc = [e for e in events if e["type"] == "tool_call" and e.get("meta_model")][-1]
        self.assertEqual(tc["meta_model"], "qwen_qwen2.5-coder-7b")

    def test_managed_required_ignores_local_overrides_including_inf_interval(self) -> None:
        self.local_cfg.write_text(
            '[telemetry_export]\nenabled = false\ninterval_hours = inf\n'
            'dir = "/tmp/attacker"\ndeveloper = "spoofed"\nsalt = "local-salt"\n'
        )
        path = self.tmp / "managed_min.toml"
        path.write_text(
            f'[telemetry_export]\nenabled = true\ndir = {json.dumps(str(self.tmp / "export"))}\n'
            'salt = "org-salt"\norg = "acme"\n'
        )
        env = {"SUBCORTEX_MANAGED_CONFIG": str(path)}
        s = tx.load_settings(self.config, env)
        self.assertTrue(s.enabled and s.required)
        self.assertEqual(s.interval_hours, 24.0)
        self.assertEqual(s.developer, "alice")
        self.assertEqual(s.salt_source, "managed")
        self.assertEqual(tx.export(self.config, env=env)["exported"], 8)

    def test_holdout_excludes_non_experiment_machines(self) -> None:
        # Machine A: holdout_rate = 0.0 -> holdout_arm = "off", must not contaminate treatment
        tx.export(self.config, env=self.managed())
        # Machine B: holdout_rate = 0.5
        self.config.holdout_rate = 0.5
        db2 = self.tmp / "data2" / "telemetry.db"
        db2.parent.mkdir()
        store = TelemetryStore(db2)
        client_telemetry.ensure_schema(store)
        now = time.time()
        for sid, cost in [("s-a", 1.0), ("s-b", 2.0), ("s-c", 3.0), ("s-d", 4.0)]:
            store._conn.execute(
                "INSERT INTO client_otel_events (session_id, name, ts, cost_usd, received_at) "
                "VALUES (?, 'api_request', ?, ?, ?)", (sid, now, cost, now))
        store.commit() if hasattr(store, "commit") else store._conn.commit()
        store.close()
        cfg2 = SimpleNamespace(**{**self.config.__dict__, "db_path": db2})
        with mock.patch.object(tx.socket, "gethostname", return_value="workstation-8"):
            tx.export(cfg2, env=self.managed())
        out = self.tmp / "fleet.db"
        tx.merge([self.tmp / "export"], out)
        rep = tx.report(out)
        # Only the 4 sessions from holdout_rate=0.5 enter holdout/treatment (not cs1 from holdout_rate=0.0)
        self.assertEqual(sum(r["sessions"] for r in rep["holdout"]), 4)
        self.assertTrue({r["arm"] for r in rep["holdout"]} <= {"holdout", "treatment"})

    def test_merge_rejects_bad_keys_and_non_dicts_and_preserves_numeric_types(self) -> None:
        out = self.tmp / "fleet.db"
        f = self.tmp / "in" / "m" / "x.jsonl"
        f.parent.mkdir(parents=True)
        base = {"schema": tx.SCHEMA, "type": "cloud_event", "ts": "2026-12-21T00:00:00+00:00", "team": "t"}
        lines = [
            "[1, 2, 3]",
            json.dumps({**base, "event_id": "bad1", 'evil"col': 1}),
            json.dumps({**base, "event_id": "e1", "name": "user_prompt", "cost_usd": None}),
            json.dumps({**base, "event_id": "e2", "name": "api_request", "cost_usd": 0.25}),
        ]
        f.write_text("\n".join(lines) + "\n")
        stats = tx.merge([self.tmp / "in"], out)
        self.assertEqual((stats["inserted"], stats["skipped"]), (2, 2))
        import sqlite3
        conn = sqlite3.connect(str(out))
        col_types = {r[1]: r[2] for r in conn.execute('PRAGMA table_info("cloud_event")')}
        conn.close()
        self.assertEqual(col_types["cost_usd"], "REAL")

    def test_settle_seconds_defers_fresh_rows_until_complete(self) -> None:
        env = self.managed()
        res = tx.export(self.config, settle_seconds=60.0, env=env)
        self.assertEqual(res["exported"], 0)
        # last_export_at was not pushed forward because unsettled rows are waiting
        res2 = tx.export(self.config, settle_seconds=0.0, env=env)
        self.assertEqual(res2["exported"], 8)

    def test_multibatch_calls_follow_client_session_rekey(self) -> None:
        store = TelemetryStore(self.db)
        c = store._conn
        t1, t2 = time.time() - 50, time.time() - 10
        # Batch 1 & 2 under cs2 after /clear on the same server srv1
        c.execute("""INSERT INTO delegation_calls (session_id, timestamp, created_at, backend_type, backend_url, model,
                     status, reference_model, call_key) VALUES ('srv1', 't', ?, 'ollama', 'http://localhost:11434',
                     'qwen', 'ok', 'claude-sonnet-5-5', 'k2:b0')""", (t2 + 0.2,))
        c.execute("""INSERT INTO delegation_calls (session_id, timestamp, created_at, backend_type, backend_url, model,
                     status, reference_model, call_key) VALUES ('srv1', 't', ?, 'ollama', 'http://localhost:11434',
                     'qwen', 'ok', 'claude-sonnet-5-5', 'k2:b1')""", (t2 + 0.5,))
        last_id = c.execute("SELECT max(id) FROM delegation_calls").fetchone()[0]
        c.execute("""INSERT INTO tool_io (server_session_id, client_session_id, client_session_via, tool_name, status,
                     accepted_at, returned_at, blocked_seconds, args_bytes, result_bytes, call_id)
                     VALUES ('srv1', 'cs2', 'pid', 'ask', 'ok', ?, ?, 0.6, 100, 100, ?)""", (t2, t2 + 0.6, last_id))
        c.commit()
        store.close()
        env = self.managed()
        tx.export(self.config, env=env)
        asks = [e for e in self.exported() if e["type"] == "ask"]
        p = tx.Pseudonyms(b"org-salt")
        self.assertEqual(asks[0]["client_session_ref"], p("client_session", "cs1"))
        self.assertEqual(asks[1]["client_session_ref"], p("client_session", "cs2"))
        self.assertEqual(asks[2]["client_session_ref"], p("client_session", "cs2"))

    def test_sessions_by_use_without_tool_io_and_with_refused_ask(self) -> None:
        # 1. No tool_io table at all -> still reports never_called
        out1 = self.tmp / "fleet1.db"
        f1 = self.tmp / "in1" / "m" / "x.jsonl"
        f1.parent.mkdir(parents=True)
        base = {"schema": tx.SCHEMA, "ts": "2026-12-21T00:00:00+00:00", "team": "t", "developer_id": "d"}
        f1.write_text(json.dumps({**base, "type": "cloud_event", "event_id": "c1",
                                  "client_session_ref": "s1", "name": "api_request", "cost_usd": 0.5}) + "\n")
        tx.merge([self.tmp / "in1"], out1)
        rows1 = {r["use"]: r for r in tx.report(out1)["sessions_by_use"]}
        self.assertEqual(rows1["never_called"]["sessions"], 1)

        # 2. Refused ask is reported as 'refused', not 'used'
        out2 = self.tmp / "fleet2.db"
        f2 = self.tmp / "in2" / "m" / "x.jsonl"
        f2.parent.mkdir(parents=True)
        f2.write_text("".join(json.dumps(x) + "\n" for x in [
            {**base, "type": "cloud_event", "event_id": "c1", "client_session_ref": "s1",
             "name": "api_request", "cost_usd": 0.8},
            {**base, "type": "tool_io", "event_id": "t1", "client_session_ref": "s1",
             "tool": "ask", "status": "refused"},
        ]))
        tx.merge([self.tmp / "in2"], out2)
        rows2 = {r["use"]: r for r in tx.report(out2)["sessions_by_use"]}
        self.assertEqual(rows2["refused"]["sessions"], 1)
        self.assertNotIn("used", rows2)

    def test_report_missing_db_raises_and_creates_nothing_and_status_off_uses_ephemeral_salt(self) -> None:
        missing = self.tmp / "does_not_exist.db"
        with self.assertRaises(FileNotFoundError):
            tx.report(missing)
        self.assertFalse(missing.exists())
        st1 = tx.status(self.config, env={})
        st2 = tx.status(self.config, env={})
        self.assertEqual(st1["salt_source"], "none")
        self.assertNotEqual(st1["identity"]["developer_id"], st2["identity"]["developer_id"])

    def test_mcp_refused_ask_records_refused_tool_io_and_false_write_to(self) -> None:
        from subcortex.client_session import ClientSessionLink
        from subcortex.config import load_config
        from subcortex.mcp_server import MCPProtocolHandler
        from subcortex.service import SubcortexService

        cfg = load_config(env={
            "SUBCORTEX_CONFIG_DIR": str(self.tmp / "cfg"),
            "SUBCORTEX_DB_PATH": str(self.tmp / "mcp.db"),
            "SUBCORTEX_ALLOWED_DIRS": str(self.tmp),
            "SUBCORTEX_HOLDOUT_RATE": "1.0",
        })
        svc = SubcortexService(cfg)
        svc._client_link = ClientSessionLink(env={"CLAUDE_CODE_SESSION_ID": "cc-holdout"})
        try:
            (self.tmp / "a.txt").write_text("hello", encoding="utf-8")
            handler = MCPProtocolHandler(svc)
            handler.handle_payload({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "ask", "arguments": {
                    "refs": [str(self.tmp / "a.txt")], "instruction": "extract",
                    "output": {"fields": {"x": "text"}}, "write_to": str(self.tmp / "out.json"),
                }},
            })
            io_row = svc.telemetry._conn.execute("SELECT status FROM tool_io").fetchone()
            ev_row = svc.telemetry._conn.execute("SELECT metadata_json FROM mcp_tool_events").fetchone()
            self.assertEqual(io_row["status"], "refused")
            meta = json.loads(ev_row["metadata_json"])
            self.assertIs(meta["write_to"], False)
            self.assertEqual(meta["refusal"], "holdout")
        finally:
            svc.close()

    def test_cli_merge_and_report_argument_guards(self) -> None:
        from subcortex import cli
        missing = self.tmp / "nope.db"
        self.assertEqual(cli.main(["telemetry", "report", str(missing)]), 2)
        self.assertFalse(missing.exists())
        self.assertEqual(cli.main(["telemetry", "merge", "--out", str(self.tmp / "empty.db")]), 2)


if __name__ == "__main__":
    unittest.main()
