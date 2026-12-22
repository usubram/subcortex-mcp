"""End-to-end tests for MCP stdio transport, Streamable HTTP transport, Prometheus /metrics, and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from subcortex.config import load_config
from subcortex.mcp_server import StreamableHTTPMCPServer
from subcortex.service import SubcortexService
from tests.test_backends import _MockOllamaServer


class EndToEndMCPAndCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.workspace = self.tmp_path / "workspace"
        self.workspace.mkdir()
        (self.workspace / "server.log").write_text(
            "INFO started\nERROR connection refused on port 5432\nERROR timeout\n",
            encoding="utf-8",
        )
        self.db_path = self.tmp_path / "telemetry.db"
        self.ollama = _MockOllamaServer()

    def tearDown(self) -> None:
        self.ollama.close()
        self._tmp.cleanup()

    def _base_env(self) -> dict[str, str]:
        env = dict(os.environ)
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
        env["SUBCORTEX_BACKEND_URL"] = self.ollama.url
        env["SUBCORTEX_BACKEND_TYPE"] = "ollama"
        env["SUBCORTEX_DB_PATH"] = str(self.db_path)
        env["SUBCORTEX_ALLOWED_DIRS"] = str(self.workspace)
        env["SUBCORTEX_REFERENCE_MODEL"] = "claude-sonnet-4-6"
        return env

    def test_mcp_stdio_end_to_end_subprocess(self) -> None:
        messages = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "resources/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "capabilities", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "ask",
                    "arguments": {
                        "instruction": "Count the ERROR lines.",
                        "refs": ["server.log"],
                        "task_class": "log_triage",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "ask",
                    "arguments": {
                        "instruction": "Try reading outside sandbox",
                        "refs": ["/etc/passwd"],
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "stats",
                    "arguments": {"window": "all", "by": "task_class"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "resources/read",
                "params": {"uri": "subcortex://capabilities"},
            },
        ]
        stdin_data = "\n".join(json.dumps(m) for m in messages) + "\n"

        proc = subprocess.run(
            [sys.executable, "-m", "subcortex"],
            input=stdin_data,
            text=True,
            capture_output=True,
            env=self._base_env(),
            timeout=20,
            check=True,
        )

        # Every non-empty stdout line MUST be valid JSON-RPC (stdout strictly clean!)
        out_lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(len(out_lines), 8)  # 8 requests, 1 notification (no response)
        responses = {json.loads(line)["id"]: json.loads(line) for line in out_lines}

        # 1. initialize
        init_res = responses[1]["result"]
        self.assertEqual(init_res["serverInfo"]["name"], "subcortex")
        self.assertEqual(init_res["protocolVersion"], "2025-03-26")

        # 2. tools/list -> generic execution + skip-logging tools
        tools = responses[2]["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["capabilities", "ask", "edit", "feedback", "stats"])
        self.assertEqual([t["name"] for t in tools if t.get("_meta", {}).get("anthropic/alwaysLoad")],
                         ["ask", "edit", "feedback"])
        self.assertLess(len(init_res["instructions"]), 4096)
        # measured accuracy rides in the instructions, so agents need no `capabilities` call
        self.assertIn("measured accuracy", init_res["instructions"].lower())
        # no resources advertised (clients would add resource tools to every prompt); they still answer
        self.assertNotIn("resources", init_res["capabilities"])

        res_uris = [r["uri"] for r in responses[3]["result"]["resources"]]
        self.assertIn("subcortex://capabilities", res_uris)

        # 4. get_local_capabilities
        caps = json.loads(responses[4]["result"]["content"][0]["text"])
        self.assertTrue(caps["backend"]["reachable"])
        self.assertEqual(caps["backend"]["where"], "loopback")
        self.assertTrue(caps["delegation"]["enabled"])
        self.assertIn("qwen2.5-coder:7b", [m["name"] for m in caps["models"] if m["recommended"]])

        ask_res = json.loads(responses[5]["result"]["content"][0]["text"])
        self.assertFalse(responses[5]["result"]["isError"])
        self.assertEqual(ask_res["status"], "ok")
        self.assertEqual(ask_res["result"], {"text": "Hello world!"})
        self.assertEqual(ask_res["model"], "qwen2.5-coder:7b")
        self.assertTrue(ask_res["call_id"].startswith("ask_"))

        self.assertTrue(responses[6]["result"]["isError"])
        err_payload = json.loads(responses[6]["result"]["content"][0]["text"])
        self.assertEqual(err_payload["error_type"], "path_sandbox_violation")

        stats = json.loads(responses[7]["result"]["content"][0]["text"])
        self.assertEqual(stats["totals"]["calls"], 1)
        self.assertEqual(stats["groups"][0]["key"], "log_triage")
        self.assertNotIn("calls", stats)

        cap_resource = json.loads(responses[8]["result"]["contents"][0]["text"])
        self.assertEqual(cap_resource["backend"]["runtime"], "ollama")

        # Also verify CLI subcommands (`stats`, `capabilities`, `config`)
        cli_stats = subprocess.run(
            [sys.executable, "-m", "subcortex", "stats", "--period", "all", "--json"],
            text=True,
            capture_output=True,
            env=self._base_env(),
            timeout=10,
            check=True,
        )
        cli_stats_json = json.loads(cli_stats.stdout)
        self.assertEqual(cli_stats_json["summary"]["total_calls"], 1)

        cli_stats_human = subprocess.run(
            [sys.executable, "-m", "subcortex", "stats", "--period", "all"],
            text=True,
            capture_output=True,
            env=self._base_env(),
            timeout=10,
            check=True,
        )
        self.assertIn("subcortex ROI & Telemetry", cli_stats_human.stdout)
        self.assertIn("log_triage", cli_stats_human.stdout)

        cli_caps = subprocess.run(
            [sys.executable, "-m", "subcortex", "capabilities"],
            text=True,
            capture_output=True,
            env=self._base_env(),
            timeout=10,
            check=True,
        )
        self.assertIn("qwen2.5-coder:7b", cli_caps.stdout)

        # Verify all 3 MCP tools were logged to mcp_tool_events
        from subcortex.telemetry import TelemetryStore

        with TelemetryStore(self.db_path) as store:
            analytics = store.get_dashboard_analytics(period="all")
            by_tool = {t["tool_name"]: t for t in analytics["tool_invocations"]}
            self.assertEqual(by_tool["capabilities"]["calls"], 1)
            self.assertEqual(by_tool["ask"]["calls"], 2)  # 1 ok + 1 sandbox error
            self.assertEqual(by_tool["ask"]["error_calls"], 1)
            self.assertEqual(by_tool["stats"]["calls"], 1)

    def test_streamable_http_and_prometheus_metrics(self) -> None:
        cfg = load_config(
            env={
                "SUBCORTEX_BACKEND_URL": self.ollama.url,
                "SUBCORTEX_BACKEND_TYPE": "ollama",
                "SUBCORTEX_DB_PATH": str(self.db_path),
                "SUBCORTEX_ALLOWED_DIRS": str(self.workspace),
            }
        )
        service = SubcortexService(cfg)
        server = StreamableHTTPMCPServer(service, host="127.0.0.1", port=0)
        port = server.start_background()
        base = f"http://127.0.0.1:{port}"

        try:
            # 1. Initialize -> returns Mcp-Session-Id header
            init_req = urllib.request.Request(
                f"{base}/mcp",
                data=json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-03-26"},
                    }
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
                method="POST",
            )
            with urllib.request.urlopen(init_req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                session_id = resp.headers.get("Mcp-Session-Id")
                self.assertTrue(session_id)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["result"]["serverInfo"]["name"], "subcortex")

            # 2. Notification -> 202 Accepted
            notif_req = urllib.request.Request(
                f"{base}/mcp",
                data=json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode(
                    "utf-8"
                ),
                headers={
                    "Content-Type": "application/json",
                    "Mcp-Session-Id": session_id or "",
                },
                method="POST",
            )
            with urllib.request.urlopen(notif_req, timeout=5) as resp:
                self.assertEqual(resp.status, 202)

            # 3. Tool call with Accept: text/event-stream -> SSE frame
            call_req = urllib.request.Request(
                f"{base}/mcp",
                data=json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "ask",
                            "arguments": {
                                "instruction": "Check logs",
                                "refs": ["server.log"],
                                "task_class": "http_test",
                            },
                        },
                    }
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "Mcp-Session-Id": session_id or "",
                },
                method="POST",
            )
            with urllib.request.urlopen(call_req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                sse_body = resp.read().decode("utf-8")
                self.assertIn("event: message", sse_body)
                self.assertIn("Hello world!", sse_body)

            # 4. Prometheus /metrics
            with urllib.request.urlopen(f"{base}/metrics", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                metrics_text = resp.read().decode("utf-8")
                self.assertIn("subcortex_delegation_calls_total", metrics_text)
                self.assertIn('task_tag="http_test"', metrics_text)

            # 5. /health
            with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            # 6. Disallowed Origin -> 403 Forbidden
            bad_origin_req = urllib.request.Request(
                f"{base}/mcp",
                data=b'{"jsonrpc":"2.0","id":9,"method":"ping"}',
                headers={
                    "Content-Type": "application/json",
                    "Origin": "https://evil.example.com",
                },
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_origin_req, timeout=5)
            try:
                self.assertEqual(ctx.exception.code, 403)
            finally:
                ctx.exception.close()

            # 7. DELETE /mcp terminates session -> 204 No Content
            del_req = urllib.request.Request(
                f"{base}/mcp",
                headers={"Mcp-Session-Id": session_id or ""},
                method="DELETE",
            )
            with urllib.request.urlopen(del_req, timeout=5) as resp:
                self.assertEqual(resp.status, 204)
        finally:
            server.stop()
            service.close()

    def test_preflight_context_overflow_output_cap_and_skip_tool(self) -> None:
        # Write a large file (~6,000 tokens) into workspace
        big_lines = [f"line_{i:04d} = 'abcdefghijklmnopqrstuvwxyz0123456789'\n" for i in range(500)]
        (self.workspace / "big.py").write_text("".join(big_lines), encoding="utf-8")

        # Configure a tight 4096 cold context window via default_num_ctx + cold llama3.1:8b
        cfg = load_config(
            env={
                "SUBCORTEX_BACKEND_URL": self.ollama.url,
                "SUBCORTEX_BACKEND_TYPE": "ollama",
                "SUBCORTEX_DB_PATH": str(self.db_path),
                "SUBCORTEX_ALLOWED_DIRS": str(self.workspace),
                "SUBCORTEX_DEFAULT_NUM_CTX": "4096",
                "SUBCORTEX_DEFAULT_MAX_TOKENS": "512",
                "SUBCORTEX_MAX_OUTPUT_TOKENS": "1500",
            }
        )
        service = SubcortexService(cfg)
        try:
            self.ollama.last_chat_payload = {}
            from subcortex.models import ContextOverflowError, SubcortexError

            # 1. Oversized full-file call must fail fast BEFORE contacting Ollama /api/chat
            with self.assertRaises(ContextOverflowError) as ctx:
                service.delegate(
                    instruction="Scout this file",
                    model="llama3.1:8b",
                    file_paths=["big.py"],
                    task_tag="scout",
                )
            self.assertEqual(self.ollama.last_chat_payload, {})
            details = ctx.exception.details
            self.assertIsNotNone(details)
            assert details is not None
            self.assertEqual(details["effective_context_length"], 4096)
            self.assertEqual(details["files"][0]["lines"], 500)
            self.assertGreater(details["files"][0]["estimated_tokens"], 4000)

            # 2. Retry with a narrow line slice -> succeeds, NOT marked as rework, applies default max_tokens=512
            ok_res = service.delegate(
                instruction="Scout lines 1-40",
                model="llama3.1:8b",
                file_paths=["big.py:1-40"],
                task_tag="scout",
            )
            self.assertFalse(ok_res["quality_signals"]["is_rework"])
            self.assertEqual(ok_res["usage"]["effective_max_tokens"], 512)
            self.assertEqual(self.ollama.last_chat_payload["options"]["num_predict"], 512)

            # 3. Requesting max_tokens above max_output_tokens clamps to 1500 with warning
            clamped_res = service.delegate(
                instruction="Scout lines 41-80",
                model="llama3.1:8b",
                file_paths=["big.py:41-80"],
                task_tag="scout",
                max_tokens=9000,
            )
            self.assertFalse(clamped_res["quality_signals"]["is_rework"])
            self.assertEqual(clamped_res["usage"]["effective_max_tokens"], 1500)
            self.assertTrue(any("clamped to 1500" in w for w in clamped_res["warnings"]))

            # 4. feedback(skip) records a valid reason_code and rejects invalid ones
            skip_res = service.feedback(
                event="skip",
                reason_code="ctx_exceeded",
                task_class="scout",
                files=["big.py"],
                note="File needed full cross-module view",
            )
            self.assertTrue(skip_res["recorded"])
            self.assertIsNotNone(skip_res["skip_id"])
            with self.assertRaises(SubcortexError):
                service.feedback(event="skip", reason_code="not_a_real_reason")
            with self.assertRaises(SubcortexError):
                service.feedback(event="skip", reason_code="bad_citation")  # a reject code

            stats = service.telemetry_stats(period="session")
            self.assertEqual(stats["summary"]["total_skips"], 1)
            self.assertEqual(stats["skips"]["by_reason"][0]["reason_code"], "ctx_exceeded")
        finally:
            service.close()


if __name__ == "__main__":
    unittest.main()
