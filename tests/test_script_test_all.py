"""Tests for ``scripts/test_all.py`` CLI and DDD domain-layer isolation."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "test_all", ROOT / "scripts" / "test_all.py"
)
test_all = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(test_all)


class TestAllAndArchitectureTests(TestCase):
    """Verify ``scripts/test_all.py`` validation and DDD layer boundaries."""

    def test_skip_benchmark_runs_unittest_and_reports_without_gpu_check(self) -> None:
        """``--skip-benchmark`` runs tests and report generation without inference."""
        commands: list[list[str]] = []
        with (
            patch.object(test_all, "_ensure_venv"),
            patch.object(test_all, "run", side_effect=lambda cmd: commands.append(cmd)),
        ):
            code = test_all.main(["--no-install", "--skip-benchmark"])
        self.assertEqual(code, 0)
        self.assertEqual(len(commands), 2)
        self.assertIn("unittest", commands[0])
        self.assertTrue(commands[1][1].endswith("scripts/report_runs.py"))

    def test_domain_layer_has_no_infrastructure_or_presentation_imports(self) -> None:
        """``vision_bench/domain`` must remain pure without I/O or outer-layer imports."""
        forbidden = {
            "subprocess",
            "urllib",
            "vision_bench.application",
            "vision_bench.infrastructure",
            "vision_bench.presentation",
        }
        domain_dir = ROOT / "vision_bench" / "domain"
        for path in sorted(domain_dir.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            any(alias.name.startswith(pkg) for pkg in forbidden),
                            f"Forbidden import {alias.name} in {path}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    resolved = node.module
                    self.assertFalse(
                        any(resolved.startswith(pkg) for pkg in forbidden)
                        or (node.level >= 2),
                        f"Forbidden relative/outer import {resolved} in {path}",
                    )
