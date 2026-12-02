"""Tests for ``scripts/report_runs.py``."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from vision_bench.infrastructure.storage import write_json

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "report_runs", ROOT / "scripts" / "report_runs.py"
)
report_runs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report_runs)


class ReportRunsScriptTests(TestCase):
    """Verify run discovery, completion checks, and report CLI dispatch."""

    def test_completed_runs_rejects_missing_or_incomplete_status(self) -> None:
        """Incomplete or missing ``status.json`` directories fail explicitly."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing"
            missing.mkdir()
            with self.assertRaises(FileNotFoundError):
                report_runs.completed_runs([missing])

            incomplete = root / "incomplete"
            write_json(incomplete / "status.json", {"status": "running"})
            with self.assertRaises(ValueError):
                report_runs.completed_runs([incomplete])

            done = root / "done"
            write_json(done / "status.json", {"status": "complete"})
            self.assertEqual(report_runs.completed_runs([done]), [done])

    def test_discover_completed_runs_filters_only_complete_runs(self) -> None:
        """Only directories whose ``status.json`` is complete are discovered."""
        with TemporaryDirectory() as directory:
            runs_root = Path(directory)
            write_json(runs_root / "a" / "status.json", {"status": "complete"})
            write_json(runs_root / "b" / "status.json", {"status": "running"})
            with patch.object(report_runs, "RUNS_ROOT", runs_root):
                self.assertEqual(report_runs.discover_completed_runs(), [runs_root / "a"])

    def test_main_returns_zero_when_no_completed_runs_exist(self) -> None:
        """Running with no discovered runs exits cleanly without invoking report."""
        stdout = io.StringIO()
        with (
            patch.object(report_runs, "discover_completed_runs", return_value=[]),
            patch("sys.stdout", stdout),
        ):
            code = report_runs.main([])
        self.assertEqual(code, 0)
        self.assertIn("Nenhuma execução completa", stdout.getvalue())
