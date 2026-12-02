"""Tests for the image-size sweep experiments and their script wrappers."""

from __future__ import annotations

import base64
import csv
import importlib.util
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from vision_bench.application import image_size_sweep
from vision_bench.application.image_size_sweep import (
    COLOR_CRITERIA,
    CSV_FIELDS,
    SweepConfig,
    build_payload,
    encode_image,
    parse_answer,
    run_cli,
    run_sweep,
)

ROOT = Path(__file__).resolve().parents[1]


def fake_response(choice: str = "red", logprob: float = -0.25) -> dict:
    """Return one well-formed System One response envelope."""
    return {
        "result": {
            "answers": {
                "color": {
                    "choice": choice,
                    "logprob": logprob,
                    "truncated": False,
                }
            }
        }
    }


def load_script(name: str):
    """Load one experiment script without executing its ``__main__`` block."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ImagePreparationTests(TestCase):
    """Check payload construction, resizing, and answer extraction."""

    def test_build_payload_contains_color_question_only(self) -> None:
        """The payload carries model, state, one image, and the color criteria."""
        payload = build_payload("model-x", "state-y", "data:image/jpeg;base64,abc")
        self.assertEqual(payload["model"], "model-x")
        self.assertEqual(payload["state"], "state-y")
        self.assertEqual(payload["images"], ["data:image/jpeg;base64,abc"])
        self.assertEqual(set(payload["questions"]), {"color"})
        self.assertEqual(payload["questions"]["color"]["type"], "choice")
        self.assertEqual(payload["questions"]["color"]["criteria"], COLOR_CRITERIA)

    def test_encode_image_resizes_to_square_jpeg(self) -> None:
        """Encoding produces a JPEG data URI with the requested square size."""
        with TemporaryDirectory() as directory:
            image_path = Path(directory) / "car.png"
            Image.new("RGB", (40, 20), (200, 10, 10)).save(image_path)
            data_uri, preproc_ms = encode_image(image_path, 30, 50)

        self.assertTrue(data_uri.startswith("data:image/jpeg;base64,"))
        self.assertGreaterEqual(preproc_ms, 0)
        decoded = Image.open(
            io.BytesIO(base64.b64decode(data_uri.split(",", 1)[1]))
        )
        self.assertEqual(decoded.size, (30, 30))

    def test_parse_answer_accepts_wrapped_and_flat_envelopes(self) -> None:
        """Both ``result`` envelopes and flat responses expose choice/logprob."""
        wrapped = parse_answer(fake_response("blue", -0.5))
        flat = parse_answer(fake_response("blue", -0.5)["result"])
        self.assertEqual(wrapped, dict(choice="blue", logprob=-0.5, truncated=False))
        self.assertEqual(flat, wrapped)

    def test_parse_answer_rejects_missing_answers(self) -> None:
        """A response without ``answers.color`` raises instead of silently passing."""
        with self.assertRaises(ValueError):
            parse_answer({"result": {"answers": {}}})


class SerialSweepTests(TestCase):
    """Verify serial runs write warm-up and measured rows to the CSV."""

    def test_serial_sweep_writes_warmup_and_measure_rows(self) -> None:
        """One warm-up plus one measured request produce two complete CSV rows."""
        with TemporaryDirectory() as directory:
            image_path = Path(directory) / "car.png"
            Image.new("RGB", (32, 32), (0, 0, 0)).save(image_path)
            output = Path(directory) / "serial.csv"
            config = SweepConfig(
                image_path=image_path,
                output=output,
                rounds=1,
                warmup=1,
                sizes=(32,),
                sample_gpu=False,
            )
            result = run_sweep(
                config,
                request_fn=lambda url, payload, timeout: fake_response(),
                progress=lambda _: None,
            )

            self.assertEqual(result, output)
            with output.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(list(rows[0]), CSV_FIELDS)
        self.assertEqual([row["phase"] for row in rows], ["warmup", "measure"])
        self.assertEqual([row["round"] for row in rows], ["0", "1"])
        measured = rows[1]
        self.assertEqual(measured["mode"], "serial")
        self.assertEqual(measured["batch_size"], "1")
        self.assertEqual(measured["choice"], "red")
        self.assertEqual(measured["resource_scope"], "client")
        self.assertEqual(len(measured["image_sha256"]), 64)
        self.assertGreater(float(measured["latency_ms"]), 0)
        self.assertGreater(float(measured["throughput_img_s"]), 0)

    def test_warmup_failure_aborts_with_actionable_message(self) -> None:
        """A down server during warm-up raises RuntimeError mentioning the help."""

        def failing_request(url: str, payload: dict, timeout: float) -> dict:
            raise ConnectionRefusedError("connection refused")

        with TemporaryDirectory() as directory:
            image_path = Path(directory) / "car.png"
            Image.new("RGB", (16, 16)).save(image_path)
            config = SweepConfig(
                image_path=image_path,
                output=Path(directory) / "fail.csv",
                rounds=1,
                warmup=1,
                sizes=(16,),
                sample_gpu=False,
            )
            with self.assertRaises(RuntimeError) as context:
                run_sweep(config, request_fn=failing_request, progress=lambda _: None)

        self.assertIn("Warm-up falhou", str(context.exception))
        self.assertIn("ConnectionRefusedError", str(context.exception))

    def test_measured_request_error_is_saved_and_sweep_continues(self) -> None:
        """A failure after warm-up fills the error column without aborting."""

        def failing_request(url: str, payload: dict, timeout: float) -> dict:
            raise TimeoutError("slow server")

        with TemporaryDirectory() as directory:
            image_path = Path(directory) / "car.png"
            Image.new("RGB", (16, 16)).save(image_path)
            output = Path(directory) / "errors.csv"
            config = SweepConfig(
                image_path=image_path,
                output=output,
                rounds=1,
                warmup=0,
                sizes=(16,),
                sample_gpu=False,
            )
            run_sweep(config, request_fn=failing_request, progress=lambda _: None)

            with output.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(len(rows), 1)
        self.assertIn("TimeoutError", rows[0]["error"])
        self.assertEqual(rows[0]["choice"], "")


class BatchSweepTests(TestCase):
    """Verify concurrent batches share timing and resource metadata."""

    def test_batch_requests_run_concurrently_and_share_batch_metrics(self) -> None:
        """Three requests hit the server at the same time and share one batch id."""
        batch_size = 3
        barrier = threading.Barrier(batch_size)
        active = 0
        max_active = 0
        lock = threading.Lock()

        def request(url: str, payload: dict, timeout: float) -> dict:
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                barrier.wait(timeout=5)
                return fake_response()
            finally:
                with lock:
                    active -= 1

        with TemporaryDirectory() as directory:
            image_path = Path(directory) / "car.png"
            Image.new("RGB", (24, 24)).save(image_path)
            output = Path(directory) / "batch.csv"
            config = SweepConfig(
                image_path=image_path,
                output=output,
                rounds=1,
                warmup=0,
                sizes=(24,),
                batch_size=batch_size,
                sample_gpu=False,
            )
            run_sweep(config, request_fn=request, progress=lambda _: None)

            with output.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(max_active, batch_size)
        self.assertEqual(len(rows), batch_size)
        self.assertEqual({row["batch_id"] for row in rows}, {"r1-s24"})
        self.assertEqual({row["batch_size"] for row in rows}, {str(batch_size)})
        self.assertEqual({row["mode"] for row in rows}, {"batch"})
        self.assertEqual(
            {row["resource_scope"] for row in rows}, {"client_batch_shared"}
        )
        self.assertEqual({row["batch_elapsed_ms"] for row in rows}, {rows[0]["batch_elapsed_ms"]})
        self.assertGreater(float(rows[0]["throughput_img_s"]), 0)
        self.assertEqual([row["request_index"] for row in rows], ["0", "1", "2"])


class CliTests(TestCase):
    """Check CLI defaults, environment precedence, and error handling."""

    def test_concentrated_defaults_use_10px_steps_and_serial_mode(self) -> None:
        """The concentrated CLI preserves the original 10 px sweep."""
        captured: dict[str, SweepConfig] = {}

        def capture(config: SweepConfig) -> Path:
            captured["config"] = config
            return config.output

        with TemporaryDirectory() as directory:
            image_path = Path(directory) / "car.png"
            Image.new("RGB", (8, 8)).save(image_path)
            with (
                patch.object(image_size_sweep, "run_sweep", side_effect=capture),
                patch.dict(
                    "os.environ",
                    {
                        "VLLM_SYSTEMONE_URL": "http://example.test/v1/systemone",
                        "VLLM_MODEL": "model-from-env",
                    },
                ),
            ):
                code = run_cli(
                    [str(image_path), "--warmup", "0", "--rounds", "1"],
                    program="concentrated_image_size_expansion.py",
                    default_step=10,
                    default_batch_size=1,
                    description="test",
                )

        self.assertEqual(code, 0)
        config = captured["config"]
        self.assertEqual(len(config.sizes), 91)
        self.assertEqual((config.sizes[0], config.sizes[-1]), (100, 1000))
        self.assertEqual(config.batch_size, 1)
        self.assertEqual(config.url, "http://example.test/v1/systemone")
        self.assertEqual(config.model, "model-from-env")

    def test_batch_cli_defaults_to_eight_concurrent_requests(self) -> None:
        """The batch script sends eight requests per size unless overridden."""
        captured: dict[str, SweepConfig] = {}

        def capture(config: SweepConfig) -> Path:
            captured["config"] = config
            return config.output

        with TemporaryDirectory() as directory:
            image_path = Path(directory) / "car.png"
            Image.new("RGB", (8, 8)).save(image_path)
            with patch.object(image_size_sweep, "run_sweep", side_effect=capture):
                code = run_cli(
                    [str(image_path)],
                    program="image_size_expansion_batch.py",
                    default_step=100,
                    default_batch_size=8,
                    description="test",
                )

        self.assertEqual(code, 0)
        self.assertEqual(captured["config"].batch_size, 8)
        self.assertEqual(len(captured["config"].sizes), 10)

    def test_invalid_step_returns_error_code(self) -> None:
        """A non-positive step is reported without starting the sweep."""
        stderr = io.StringIO()
        with TemporaryDirectory() as directory:
            image_path = Path(directory) / "car.png"
            Image.new("RGB", (8, 8)).save(image_path)
            with (
                patch("sys.stderr", stderr),
                patch.object(image_size_sweep, "run_sweep") as sweep,
            ):
                code = run_cli(
                    [str(image_path), "--step", "0"],
                    program="image_size_expansion.py",
                    default_step=100,
                    default_batch_size=1,
                    description="test",
                )

        self.assertEqual(code, 1)
        self.assertIn("step deve ser", stderr.getvalue())
        sweep.assert_not_called()


class ScriptWrapperTests(TestCase):
    """Ensure each script stays a thin wrapper with the intended defaults."""

    def test_scripts_import_without_side_effects_and_delegate_defaults(self) -> None:
        """Importing is safe and each wrapper forwards its step and batch defaults."""
        expectations = {
            "image_size_expansion": (100, 1),
            "concentrated_image_size_expansion": (10, 1),
            "image_size_expansion_batch": (100, 8),
        }
        for script_name, (step, batch_size) in expectations.items():
            with self.subTest(script=script_name):
                module = load_script(script_name)
                captured: dict[str, object] = {}

                def fake_run_cli(argv, **kwargs):
                    captured.update(kwargs)
                    return 0

                with patch.object(module, "run_cli", side_effect=fake_run_cli):
                    self.assertEqual(module.main([]), 0)
                self.assertEqual(captured["default_step"], step)
                self.assertEqual(captured["default_batch_size"], batch_size)
