"""Configurable question plans for latency-complexity sweeps."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from unittest import TestCase

from vision_bench.application.benchmark import frozen_configuration
from vision_bench.application.dataset_bundle import validate_manifest
from vision_bench.domain.contracts import item_contract, validate_question_plan
from vision_bench.infrastructure.storage import ROOT, load_json


_SPEC = importlib.util.spec_from_file_location(
    "test_all", ROOT / "scripts" / "test_all.py"
)
test_all = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(test_all)


class QuestionPlanTests(TestCase):
    """Check plan selection, validation, and partial ground truth compatibility."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the original and expanded contracts once for all plan tests."""
        cls.base = load_json(
            ROOT / "benchmarks" / "contracts" / "description_ollama_v1.json"
        )
        cls.complexity = load_json(
            ROOT
            / "benchmarks"
            / "contracts"
            / "description_ollama_complexity_v1.json"
        )
        cls.item = {
            "id": "real_audi_1.jpg",
            "domain": "vehicle",
            "rel_path": "benchmarks/datasets/vehicles/images/cars/real_audi_1.jpg",
            "sha256": "a7202789cca67d07693b7ac4388aac7db979a803576f3b7e53dac984a3f7f0a1",
            "expected": {
                "presence": "yes",
                "make": "audi",
                "color": "white",
                "body": "coupe",
            },
        }

    def _keys_for_plan(self, plan: int) -> list[str]:
        """Return the effective question keys of the vehicle domain for a plan."""
        effective = item_contract(self.complexity, self.item, plan)
        return list(effective["domains"]["vehicle"]["questions"])

    def test_two_question_plan_uses_color_and_body(self) -> None:
        """The 2-question plan sends color and body in the declared order."""
        self.assertEqual(self._keys_for_plan(2), ["color", "body"])

    def test_four_question_plan_matches_current_vehicle_contract(self) -> None:
        """The 4-question plan reproduces the current production request."""
        expected = list(self.base["domains"]["vehicle"]["questions"])
        self.assertEqual(self._keys_for_plan(4), expected)

    def test_eight_and_sixteen_plans_add_real_questions(self) -> None:
        """Larger plans use distinct real questions with choice criteria."""
        eight = self._keys_for_plan(8)
        sixteen = self._keys_for_plan(16)
        self.assertEqual(len(eight), 8)
        self.assertEqual(len(sixteen), 16)
        self.assertEqual(len(set(sixteen)), 16)
        self.assertEqual(eight, sixteen[:8])
        new_keys = set(sixteen) - set(self.base["domains"]["vehicle"]["questions"])
        self.assertEqual(len(new_keys), 12)
        for key in new_keys:
            question = self.complexity["domains"]["vehicle"]["questions"][key]
            self.assertEqual(question["type"], "choice")
            self.assertTrue(question["criteria"])
            self.assertIn(key, self.complexity["domains"]["vehicle"]["prompts"])

    def test_plan_overrides_item_task_fields(self) -> None:
        """An explicit plan replaces item-level task_fields for a controlled sweep."""
        narrowed = dict(self.item, task_fields=["presence"])
        effective = item_contract(self.complexity, narrowed, 4)
        keys = list(effective["domains"]["vehicle"]["questions"])
        self.assertEqual(keys, list(self.base["domains"]["vehicle"]["questions"]))

    def test_undefined_plan_is_rejected(self) -> None:
        """A plan that is not declared in the contract fails before inference."""
        with self.assertRaises(ValueError):
            validate_question_plan(self.complexity, 6, "vehicle")

    def test_partial_expected_is_valid_with_question_plans(self) -> None:
        """A dataset with four labels validates against a sixteen-question contract."""
        document = validate_manifest(
            ROOT / "benchmarks" / "datasets" / "vehicles" / "portable.json",
            ROOT,
            self.complexity,
        )
        self.assertEqual(len(document["items"]), 22)

    def test_frozen_configuration_records_question_plan(self) -> None:
        """A resumed run cannot silently change the number of questions."""
        args = SimpleNamespace(
            machine_id="test-machine",
            device="cpu",
            threads=1,
            repetitions=3,
            questions_per_request=8,
            concurrency=1,
            max_edge=1024,
            offline=False,
            seed=1,
        )
        specs = [{"id": "mock-model", "adapter": "mock"}]
        _, _, frozen = frozen_configuration(
            args, specs, self.complexity, {"items": []}, [self.item]
        )
        self.assertEqual(frozen["questions_per_request"], 8)

    def test_every_explicit_plan_uses_the_declaring_contract(self) -> None:
        """Plans 2 and 4 also need the contract that declares their question sets."""
        entry = {"contract": "description_ollama_v1.json"}
        for plan in (2, 4, 8, 16):
            with self.subTest(plan=plan):
                args = SimpleNamespace(questions_per_request=plan)
                resolved = test_all.resolve_contract_path(args, entry)
                self.assertEqual(
                    resolved.name, "description_ollama_complexity_v1.json"
                )
        default_args = SimpleNamespace(questions_per_request=None)
        self.assertEqual(
            test_all.resolve_contract_path(default_args, entry).name,
            "description_ollama_v1.json",
        )
