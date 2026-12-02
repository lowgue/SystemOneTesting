"""Tests for ``scripts/setup_benchmark.py`` and ``scripts/download_models.py``."""

from __future__ import annotations

import importlib.util
import io
import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel_path: str):
    """Load one script module by path for isolated unit testing."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


setup_benchmark = _load_script("setup_benchmark", "scripts/setup_benchmark.py")
download_models = _load_script("download_models", "scripts/download_models.py")


class SetupAndDownloadScriptsTests(TestCase):
    """Verify environment setup and model download script orchestration."""

    def test_parse_selected_models_expands_presets_in_canonical_order(self) -> None:
        """Presets expand without duplicates and unknown keys raise ValueError."""
        self.assertEqual(
            download_models.parse_selected_models(["vision-local", "laya"]),
            ["laya", "d1-omni", "clef-gguf"],
        )
        with self.assertRaises(ValueError):
            download_models.parse_selected_models(["unknown-model"])

    def test_download_models_dry_run_skips_network_calls(self) -> None:
        """``--dry-run`` prints plan summary and returns zero without downloading."""
        stdout = io.StringIO()
        with (
            patch("sys.stdout", stdout),
            patch.dict(os.environ, {"HF_TOKEN": "tok"}, clear=False),
            patch.object(download_models, "download_hf_repo") as dl_hf,
            patch.object(download_models, "download_clef_gguf") as dl_gguf,
        ):
            code = download_models.main(["--models", "laya", "clef-gguf", "--dry-run"])
        self.assertEqual(code, 0)
        dl_hf.assert_not_called()
        dl_gguf.assert_not_called()
        self.assertIn("laya", stdout.getvalue())

    def test_setup_benchmark_installs_requested_backend_without_download(self) -> None:
        """``setup_benchmark.main`` provisions venv and runs pip without downloading weights."""
        calls: list[list[str]] = []
        with (
            patch.object(
                setup_benchmark.subprocess,
                "run",
                side_effect=lambda cmd, **_kw: calls.append(cmd),
            ),
            patch("sys.stdout", io.StringIO()),
        ):
            code = setup_benchmark.main(["--backend", "http", "--venv", str(ROOT / ".venv")])
        self.assertEqual(code, 0)
        self.assertTrue(any("requirements/http.txt" in " ".join(cmd) for cmd in calls))
