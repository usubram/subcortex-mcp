"""Tests for XDG paths, TOML loading, SUBCORTEX_* env overrides, and pricing table."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from subcortex.config import load_config


class ConfigTests(unittest.TestCase):
    def test_xdg_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "XDG_CONFIG_HOME": f"{tmp}/cfg",
                "XDG_DATA_HOME": f"{tmp}/data",
            }
            cfg = load_config(env=env)
            self.assertEqual(cfg.config_path, Path(tmp) / "cfg" / "subcortex" / "config.toml")
            self.assertEqual(cfg.db_path, Path(tmp) / "data" / "subcortex" / "telemetry.db")
            self.assertEqual(cfg.backend_url, "http://localhost:11434")
            self.assertEqual(cfg.backend_type, "auto")
            self.assertEqual(cfg.reference_model, "claude-sonnet-4-6")

    def test_toml_and_env_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            toml_path = Path(tmp) / "config.toml"
            toml_path.write_text(
                """
[backend]
url = "http://gpu-box:8000/v1"
type = "openai"
default_model = "qwen2.5-coder:14b"
timeout_seconds = 60

[security]
allowed_dirs = ["/tmp/repo-a", "/tmp/repo-b"]
max_file_bytes = 65536

[telemetry]
reference_model = "my-custom-cloud"
rework_window_seconds = 120

[pricing."my-custom-cloud"]
input_per_1m = 4.0
output_per_1m = 20.0
""".strip(),
                encoding="utf-8",
            )

            cfg_toml = load_config(env={"SUBCORTEX_CONFIG_PATH": str(toml_path)})
            self.assertEqual(cfg_toml.backend_url, "http://gpu-box:8000/v1")
            self.assertEqual(cfg_toml.backend_type, "openai")
            self.assertEqual(cfg_toml.default_model, "qwen2.5-coder:14b")
            self.assertEqual(cfg_toml.timeout_seconds, 60.0)
            self.assertEqual(len(cfg_toml.allowed_dirs), 2)
            self.assertEqual(cfg_toml.max_file_bytes, 65536)
            ref_name, pricing = cfg_toml.resolve_pricing()
            self.assertEqual(ref_name, "my-custom-cloud")
            self.assertAlmostEqual(pricing.input_per_1m, 4.0)
            self.assertAlmostEqual(pricing.output_per_1m, 20.0)

            # Env vars override TOML
            env_override = {
                "SUBCORTEX_CONFIG_PATH": str(toml_path),
                "SUBCORTEX_BACKEND_URL": "http://localhost:11434/",
                "SUBCORTEX_BACKEND_TYPE": "ollama",
                "SUBCORTEX_ALLOWED_DIRS": f"/tmp/only-one{os.pathsep}/tmp/two",
                "SUBCORTEX_PRICE_INPUT_PER_1M": "10.0",
                "SUBCORTEX_PRICE_OUTPUT_PER_1M": "50.0",
            }
            cfg_env = load_config(env=env_override)
            self.assertEqual(cfg_env.backend_url, "http://localhost:11434")
            self.assertEqual(cfg_env.backend_type, "ollama")
            self.assertEqual([str(p) for p in cfg_env.allowed_dirs], ["/tmp/only-one", "/tmp/two"])
            _, override_pricing = cfg_env.resolve_pricing()
            self.assertAlmostEqual(override_pricing.input_per_1m, 10.0)
            self.assertAlmostEqual(override_pricing.output_per_1m, 50.0)
            self.assertAlmostEqual(override_pricing.estimate_cost(500_000, 100_000), 10.0)

    def test_safe_dict_redacts_api_key(self) -> None:
        cfg = load_config(env={"SUBCORTEX_API_KEY": "sk-super-secret"})
        safe = cfg.to_safe_dict()
        self.assertTrue(safe["backend"]["api_key_set"])
        self.assertNotIn("sk-super-secret", str(safe))


if __name__ == "__main__":
    unittest.main()
