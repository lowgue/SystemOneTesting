"""Tests for dataset preparation and archiving scripts under ``scripts/``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel_path: str):
    """Import a dataset script module cleanly without executing main()."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_historical = _load_script(
    "prepare_historical_datasets", "scripts/prepare_historical_datasets.py"
)
archive_laya = _load_script(
    "archive_laya_results", "scripts/datasets/archive_laya_results.py"
)
extract_real_cars = _load_script(
    "extract_real_cars", "scripts/datasets/extract_real_cars.py"
)
download_stanford = _load_script(
    "download_stanford_cars_sample", "scripts/datasets/download_stanford_cars_sample.py"
)
prepare_color = _load_script(
    "prepare_car_color_test_set", "scripts/datasets/prepare_car_color_test_set.py"
)


class DatasetScriptsTests(TestCase):
    """Verify dataset helper scripts import cleanly and transform labels accurately."""

    def test_historical_contract_adds_historical_body_choices(self) -> None:
        """The historical contract extends body criteria with pickup, bus, and motorcycle."""
        contract = prepare_historical._build_historical_contract()
        body_criteria = contract["domains"]["vehicle"]["questions"]["body"]["criteria"]
        self.assertEqual(contract["name"], "historical-tasks-v1")
        for choice in ("pickup", "bus", "motorcycle"):
            self.assertIn(choice, body_criteria)

    def test_archive_laya_builds_20_sample_summary(self) -> None:
        """``build_archive`` aggregates the 20 Laya benchmark records."""
        archive = archive_laya.build_archive(ROOT)
        self.assertEqual(archive["stanford_cars_benchmark"]["num_samples"], 20)
        self.assertGreater(archive["stanford_cars_benchmark"]["mean_latency_ms"], 0)

    def test_extract_real_cars_infers_body_types(self) -> None:
        """``infer_body_type`` maps Stanford Cars names to canonical body labels."""
        self.assertEqual(extract_real_cars.infer_body_type("Audi TT RS Coupe 2012"), "coupe")
        self.assertEqual(extract_real_cars.infer_body_type("Dodge Dakota Crew Cab 2007"), "truck")
        self.assertEqual(extract_real_cars.infer_body_type("Toyota Sequoia SUV 2012"), "suv")
        self.assertEqual(extract_real_cars.infer_body_type("Unknown Prototype"), "other")

    def test_stanford_make_and_body_parser_and_color_script_import(self) -> None:
        """Stanford make/body parsing works and color prep imports without ultralytics."""
        slug, make, body = download_stanford._make_and_body("BMW M6 Convertible 2010")
        self.assertEqual((slug, make, body), ("bmw", "BMW", "convertible"))
        self.assertIn("black", prepare_color.SOURCE_GROUPS)
