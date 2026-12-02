"""Unit tests for image-size sweep resource aggregation and charting."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts import plot_image_size_resources
from vision_bench.presentation.reporting.charts.image_size_resources import (
    aggregate_resources_by_size,
    plot_resources_by_size,
)


def _write_sample_csv(path: Path) -> None:
    """Write a minimal sweep CSV with warmup, errors, and two measured sizes."""
    fieldnames = [
        "phase",
        "round",
        "size_px",
        "cpu_pct_mean",
        "rss_peak_mib",
        "gpu_util_mean",
        "gpu_mem_peak_mib",
        "error",
    ]
    rows = [
        {
            "phase": "warmup",
            "round": "0",
            "size_px": "100",
            "cpu_pct_mean": "99.0",
            "rss_peak_mib": "999.0",
            "gpu_util_mean": "99.0",
            "gpu_mem_peak_mib": "9999.0",
            "error": "",
        },
        {
            "phase": "measure",
            "round": "1",
            "size_px": "100",
            "cpu_pct_mean": "10.0",
            "rss_peak_mib": "200.0",
            "gpu_util_mean": "20.0",
            "gpu_mem_peak_mib": "1000.0",
            "error": "",
        },
        {
            "phase": "measure",
            "round": "2",
            "size_px": "100",
            "cpu_pct_mean": "20.0",
            "rss_peak_mib": "220.0",
            "gpu_util_mean": "30.0",
            "gpu_mem_peak_mib": "1020.0",
            "error": "",
        },
        {
            "phase": "measure",
            "round": "1",
            "size_px": "200",
            "cpu_pct_mean": "30.0",
            "rss_peak_mib": "240.0",
            "gpu_util_mean": "50.0",
            "gpu_mem_peak_mib": "1200.0",
            "error": "",
        },
        {
            "phase": "measure",
            "round": "2",
            "size_px": "200",
            "cpu_pct_mean": "99.0",
            "rss_peak_mib": "999.0",
            "gpu_util_mean": "99.0",
            "gpu_mem_peak_mib": "9999.0",
            "error": "timeout",
        },
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class ImageSizeResourcesChartTests(unittest.TestCase):
    """Verify CSV resource aggregation and PNG chart rendering."""

    def test_aggregate_filters_warmup_and_errors_and_computes_stats(self) -> None:
        """Warmup and error rows are excluded; mean and std are computed per size."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sweep.csv"
            _write_sample_csv(csv_path)

            agg = aggregate_resources_by_size(csv_path)
            self.assertEqual([row.size_px for row in agg], [100, 200])

            first = agg[0]
            self.assertEqual(first.count, 2)
            self.assertAlmostEqual(first.gpu_mem_mean, 1010.0)
            self.assertAlmostEqual(first.gpu_mem_std, 10.0)
            self.assertAlmostEqual(first.gpu_util_mean, 25.0)
            self.assertAlmostEqual(first.cpu_pct_mean, 15.0)
            self.assertAlmostEqual(first.rss_mean, 210.0)

            second = agg[1]
            self.assertEqual(second.count, 1)
            self.assertAlmostEqual(second.gpu_mem_mean, 1200.0)
            self.assertAlmostEqual(second.gpu_mem_std, 0.0)

    def test_plot_creates_png_and_cli_runs(self) -> None:
        """Plotting produces a non-empty PNG and CLI defaults to -resources.png."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sweep.csv"
            _write_sample_csv(csv_path)

            out_path = plot_resources_by_size(csv_path)
            self.assertEqual(out_path, csv_path.with_name("sweep-resources.png"))
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 1000)

            custom_out = Path(tmpdir) / "custom.png"
            rc = plot_image_size_resources.main([str(csv_path), "--output", str(custom_out)])
            self.assertEqual(rc, 0)
            self.assertTrue(custom_out.exists())


if __name__ == "__main__":
    unittest.main()
