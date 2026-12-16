"""Tests for the deterministic slicer, slice snapping and the get_file_outline tool.

The core tests run on the stdlib backend (ast) with or without tree-sitter installed; the
multi-language tests run only when the optional `slicer` extra is installed.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from subcortex import slicer
from subcortex.config import load_config
from subcortex.mcp_server import MCPProtocolHandler
from subcortex.models import PathSandboxError
from subcortex.service import SubcortexService
from tests.test_backends import _MockOllamaServer

HAS_TREE_SITTER = all(
    importlib.util.find_spec(m) is not None
    for m in ("tree_sitter", "tree_sitter_python", "tree_sitter_typescript", "tree_sitter_go")
)

PY = """\
import os


@decorator
class Store:
    retries = 3

    def get(self, key):
        value = self._cache.get(key)
        if value is None:
            value = self._load(key)
        return value

    async def _load(self, key):
        return await fetch(key)


def helper(x):
    def inner():
        return x

    return inner
"""
# Store 4-15 · Store.get 8-12 · Store._load 14-15 · helper 18-22 · helper.inner 19-20


def _names(outline: slicer.Outline) -> list[tuple[str, str, int, int]]:
    return [(s.qualname, s.kind, s.line_start, s.line_end) for s in outline.symbols]


class OutlineTests(unittest.TestCase):
    def test_python_outline(self) -> None:
        o = slicer.outline_text("store.py", PY)
        self.assertIn(o.backend, {slicer.AST, slicer.TREE_SITTER})
        self.assertEqual(
            _names(o),
            [
                ("Store", "class", 4, 15),
                ("Store.get", "method", 8, 12),
                ("Store._load", "method", 14, 15),
                ("helper", "function", 18, 22),
                ("helper.inner", "function", 19, 20),
            ],
        )
        self.assertEqual(o.symbols[1].signature, "def get(self, key):")

    def test_unknown_extension_has_no_symbols(self) -> None:
        o = slicer.outline_text("notes.txt", "def f():\n    pass\n")
        self.assertEqual((o.backend, o.language, o.symbols), (slicer.NONE, None, []))

    def test_cache_is_keyed_by_content(self) -> None:
        a = slicer.outline_text("x.py", "def a():\n    pass\n")
        self.assertIs(a, slicer.outline_text("y.py", "def a():\n    pass\n"))
        self.assertIsNot(a, slicer.outline_text("x.py", "def b():\n    pass\n"))


class EnclosingRangeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.symbols = slicer.outline_text("store.py", PY).symbols

    def rng(self, start: int, end: int, **kw: int) -> tuple[int, int]:
        lo, hi, _ = slicer.enclosing_range(self.symbols, start, end, **kw)
        return lo, hi

    def test_slice_inside_method_grows_to_method_not_class(self) -> None:
        self.assertEqual(self.rng(10, 11), (8, 12))

    def test_slice_across_two_methods_takes_both(self) -> None:
        lo, hi, pulled = slicer.enclosing_range(self.symbols, 11, 14)
        self.assertEqual((lo, hi), (8, 15))
        self.assertEqual(pulled, ["Store.get", "Store._load"])

    def test_class_body_outside_methods_is_left_alone(self) -> None:
        self.assertEqual(self.rng(6, 6), (6, 6))

    def test_range_running_past_a_class_takes_the_class(self) -> None:
        self.assertEqual(self.rng(13, 18), (4, 22))

    def test_whole_definitions_and_module_lines_unchanged(self) -> None:
        self.assertEqual(self.rng(8, 12), (8, 12))
        self.assertEqual(self.rng(1, 2), (1, 2))

    def test_growth_past_cap_is_not_applied(self) -> None:
        self.assertEqual(self.rng(10, 11, max_lines=3), (10, 11))


class ServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        (self.tmp / "store.py").write_text(PY, encoding="utf-8")
        self.ollama = _MockOllamaServer()
        cfg = load_config(env={
            "SUBCORTEX_CONFIG_DIR": str(self.tmp / "cfg"),
            "SUBCORTEX_BACKEND_URL": self.ollama.url,
            "SUBCORTEX_BACKEND_TYPE": "ollama",
            "SUBCORTEX_DB_PATH": str(self.tmp / "t.db"),
            "SUBCORTEX_ALLOWED_DIRS": str(self.tmp),
        })
        self.service = SubcortexService(cfg)

    def tearDown(self) -> None:
        self.service.close()
        self.ollama.close()
        self._tmp.cleanup()

    def _sent_prompt(self) -> str:
        return "\n".join(m["content"] for m in self.ollama.last_chat_payload["messages"])

    def test_run_local_llm_snaps_slice_to_whole_method(self) -> None:
        out = self.service.run_local_llm(instruction="Explain.", model="qwen2.5-coder:7b",
                                         file_paths=[f"{self.tmp}/store.py:10-11"])
        prompt = self._sent_prompt()
        self.assertIn("def get(self, key):", prompt)
        self.assertIn("return value", prompt)
        self.assertNotIn("_load(self, key)", prompt)
        self.assertTrue(any("Expanded store.py:10-11 to 8-12" in w for w in out["warnings"]), out["warnings"])

    def test_snap_can_be_turned_off(self) -> None:
        out = self.service.run_local_llm(instruction="Explain.", model="qwen2.5-coder:7b",
                                         file_paths=[f"{self.tmp}/store.py:10-11"], snap_to_symbols=False)
        self.assertNotIn("def get(self, key):", self._sent_prompt())
        self.assertFalse(any("Expanded" in w for w in out["warnings"]))

    def test_outline_tool_over_mcp(self) -> None:
        handler = MCPProtocolHandler(self.service)
        listed, _ = handler.handle_payload({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertIn("get_file_outline", [t["name"] for t in listed["result"]["tools"]])
        response, _ = handler.handle_payload({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "get_file_outline", "arguments": {"file_paths": [f"{self.tmp}/store.py:9-15"]}},
        })
        self.assertFalse(response["result"]["isError"])
        body = json.loads(response["result"]["content"][0]["text"])
        f = body["files"][0]
        self.assertEqual((f["path"], f["language"], f["lines"]), ("store.py", "python", 22))
        self.assertEqual([s["name"] for s in f["symbols"]], ["Store", "Store.get", "Store._load"])
        self.assertEqual(self.ollama.last_chat_payload, {})  # no model involved

    def test_outline_respects_sandbox(self) -> None:
        with self.assertRaises(PathSandboxError):
            self.service.get_file_outline(file_paths=["/etc/hostname"])

    def test_capabilities_report_slicer(self) -> None:
        caps = self.service.get_local_capabilities()
        self.assertIn(caps["slicer"]["languages"]["python"], {slicer.AST, slicer.TREE_SITTER})


@unittest.skipUnless(HAS_TREE_SITTER, "optional slicer extra not installed")
class TreeSitterTests(unittest.TestCase):
    def test_typescript_and_go(self) -> None:
        ts = slicer.outline_text("a.ts", (
            "export interface P { a: number }\n"
            "export const add = (a: number, b: number): number => {\n  return a + b;\n};\n"
            "class K {\n  m(): void {\n    return;\n  }\n}\n"
        ))
        self.assertEqual(ts.backend, slicer.TREE_SITTER)
        self.assertEqual(_names(ts), [("P", "interface", 1, 1), ("add", "function", 2, 4),
                                      ("K", "class", 5, 9), ("K.m", "method", 6, 8)])
        go = slicer.outline_text("a.go", "package m\n\nfunc (s *S) Get() int {\n\treturn 1\n}\n")
        self.assertEqual(_names(go), [("Get", "method", 3, 5)])

    def test_syntax_error_keeps_intact_definitions(self) -> None:
        o = slicer.outline_text("b.py", "class A:\n    def f(self):\n        return 1\n\ndef g(x:\n    return x\n")
        self.assertTrue(o.has_errors)
        self.assertEqual(_names(o)[:2], [("A", "class", 1, 3), ("A.f", "method", 2, 3)])


if __name__ == "__main__":
    unittest.main()
