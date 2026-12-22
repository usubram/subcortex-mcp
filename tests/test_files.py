"""Tests for pass-by-reference file reading, line ranges, globs, and sandbox enforcement."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from subcortex.files import build_prompt_with_files, load_files_from_specs
from subcortex.models import FileReadError, PathSandboxError


class FileSandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.workspace = self.root / "workspace"
        self.outside = self.root / "outside"
        self.workspace.mkdir()
        self.outside.mkdir()

        (self.workspace / "app.py").write_text(
            "line1\nline2\nline3\nline4\nline5\n", encoding="utf-8"
        )
        (self.workspace / "logs").mkdir()
        (self.workspace / "logs" / "a.log").write_text("ERROR alpha\n", encoding="utf-8")
        (self.workspace / "logs" / "b.log").write_text("WARN beta\n", encoding="utf-8")
        (self.workspace / "binary.dat").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00IHDR")
        (self.outside / "secret.txt").write_text("TOP_SECRET_TOKEN", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_read_file_and_line_ranges(self) -> None:
        res = load_files_from_specs(
            [
                "app.py:2-4",
                {"path": "logs/a.log"},
            ],
            allowed_dirs=[self.workspace],
        )
        self.assertEqual(len(res.chunks), 2)
        self.assertEqual(res.chunks[0].content, "line2\nline3\nline4\n")
        self.assertEqual(res.chunks[0].start_line, 2)
        self.assertEqual(res.chunks[0].end_line, 4)
        self.assertEqual(res.chunks[1].content, "ERROR alpha\n")
        self.assertGreater(res.total_bytes, 0)

        prompt = build_prompt_with_files("Summarize errors", res, output_format="json")
        self.assertIn("app.py (lines 2-4)", prompt)
        self.assertIn("  2 | line2", prompt)
        self.assertIn("  3 | line3", prompt)
        self.assertIn("  4 | line4", prompt)
        self.assertIn("  1 | ERROR alpha", prompt)
        self.assertIn("Return valid JSON only", prompt)

        raw_prompt = build_prompt_with_files(
            "Transform text", res, include_line_numbers=False
        )
        self.assertIn("line2\nline3\nline4", raw_prompt)
        self.assertNotIn("  2 | line2", raw_prompt)

    def test_glob_expansion_and_cap(self) -> None:
        res = load_files_from_specs(
            [{"glob": "logs/*.log", "max_files": 1}],
            allowed_dirs=[self.workspace],
        )
        self.assertEqual(len(res.chunks), 1)
        self.assertTrue(any("capped at 1" in w for w in res.warnings))

    def test_blocks_parent_traversal_outside_sandbox(self) -> None:
        with self.assertRaises(PathSandboxError):
            load_files_from_specs(
                ["../outside/secret.txt"],
                allowed_dirs=[self.workspace],
            )

    def test_blocks_absolute_path_outside_sandbox(self) -> None:
        with self.assertRaises(PathSandboxError):
            load_files_from_specs(
                [str(self.outside / "secret.txt")],
                allowed_dirs=[self.workspace],
            )

    def test_blocks_symlink_escape(self) -> None:
        link = self.workspace / "sneaky_link.txt"
        os.symlink(self.outside / "secret.txt", link)
        with self.assertRaises(PathSandboxError):
            load_files_from_specs(
                ["sneaky_link.txt"],
                allowed_dirs=[self.workspace],
            )

    def test_glob_skips_symlink_outside_sandbox(self) -> None:
        link = self.workspace / "logs" / "escape.log"
        os.symlink(self.outside / "secret.txt", link)
        res = load_files_from_specs(["logs/*.log"], allowed_dirs=[self.workspace])
        paths = [c.display_path for c in res.chunks]
        self.assertNotIn("logs/escape.log", paths)
        self.assertEqual(len(res.chunks), 2)
        self.assertTrue(any("outside allowed directories" in w for w in res.warnings))

    def test_rejects_binary_file_and_truncates_oversized_file(self) -> None:
        with self.assertRaises(FileReadError):
            load_files_from_specs(["binary.dat"], allowed_dirs=[self.workspace])

        big = self.workspace / "big.txt"
        big.write_text("A" * 5000, encoding="utf-8")
        res = load_files_from_specs(
            ["big.txt"],
            allowed_dirs=[self.workspace],
            max_file_bytes=1024,
            max_total_bytes=2048,
        )
        self.assertEqual(res.chunks[0].bytes_read, 1024)
        self.assertTrue(res.chunks[0].truncated)
        self.assertTrue(any("truncated" in w for w in res.warnings))

    def test_relative_paths_and_globs_fall_back_to_allowed_root_from_nested_cwd(self) -> None:
        nested = self.workspace / ".agents" / "plugins" / "bench"
        nested.mkdir(parents=True)
        prev = os.getcwd()
        os.chdir(nested)
        try:
            res = load_files_from_specs(["app.py", "logs/*.log"], allowed_dirs=[self.workspace])
        finally:
            os.chdir(prev)
        self.assertEqual(len(res.chunks), 3)
        self.assertEqual(res.chunks[0].content, "line1\nline2\nline3\nline4\nline5\n")


if __name__ == "__main__":
    unittest.main()
