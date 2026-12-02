"""Tests for configurable image resolution and JPEG quality preprocessing."""

from __future__ import annotations

import argparse
import base64
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_bench.infrastructure.adapters import SystemOneHTTP, VLLMOpenAI  # noqa: E402
from vision_bench.infrastructure.adapters.image_encoding import encode_image  # noqa: E402
from vision_bench.infrastructure.storage import DEFAULT_CONTRACT, load_json, sha256  # noqa: E402
from vision_bench.presentation.cli import main, parse_image_size  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "test_all", ROOT / "scripts" / "test_all.py"
)
test_all = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(test_all)


def _decode_data_url(data_url: str) -> tuple[str, Image.Image, bytes]:
    """Decode a data URL into its MIME type, opened PIL image, and raw bytes."""
    header, encoded = data_url.split(",", 1)
    mime = header.removeprefix("data:").removesuffix(";base64")
    raw_bytes = base64.b64decode(encoded, validate=True)
    with Image.open(BytesIO(raw_bytes)) as opened:
        opened.load()
        return mime, opened.copy(), raw_bytes


class ImagePreprocessingTests(unittest.TestCase):
    """Verify exact resizing, JPEG quality encoding, CLI parsing, and resume guards."""

    def setUp(self) -> None:
        """Create a temporary non-square dataset fixture for preprocessing tests."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.contract = load_json(DEFAULT_CONTRACT)
        image_path = self.root / "wide.png"
        Image.new("RGB", (240, 120), "navy").save(image_path)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(
            json.dumps(
                {
                    "items": [
                        {
                            "id": "wide",
                            "domain": "vehicle",
                            "rel_path": "wide.png",
                            "sha256": sha256(image_path),
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        self.config = self.root / "models.json"
        self.config.write_text(
            json.dumps({"models": [{"id": "SIMULATED-test", "adapter": "mock"}]}),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        """Clean up temporary test artifacts."""
        self.temp.cleanup()

    def _invoke(self, argv: list[str]) -> tuple[int, str, str]:
        """Run the vision_bench CLI while capturing exit status and streams."""
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_parse_image_size_accepts_valid_and_rejects_invalid_strings(self) -> None:
        """Valid WxH strings return positive pairs and malformed values raise."""
        self.assertEqual(parse_image_size("100x100"), (100, 100))
        self.assertEqual(parse_image_size(" 320X240 "), (320, 240))
        for invalid in ("0x100", "100x0", "100", "100x", "abc", "-10x10"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(argparse.ArgumentTypeError):
                    parse_image_size(invalid)

    def test_encode_image_supports_lossless_png_and_jpeg_quality(self) -> None:
        """encode_image returns PNG by default and converts RGBA inputs for JPEG."""
        rgba = Image.new("RGBA", (100, 100), (20, 40, 60, 128))
        png_b64, png_subtype = encode_image(rgba, None)
        self.assertEqual(png_subtype, "png")
        self.assertTrue(base64.b64decode(png_b64).startswith(b"\x89PNG"))

        jpeg_b64, jpeg_subtype = encode_image(rgba, 40)
        self.assertEqual(jpeg_subtype, "jpeg")
        jpeg_bytes = base64.b64decode(jpeg_b64)
        self.assertTrue(jpeg_bytes.startswith(b"\xff\xd8\xff"))
        with Image.open(BytesIO(jpeg_bytes)) as decoded:
            self.assertEqual(decoded.format, "JPEG")
            self.assertEqual(decoded.size, (100, 100))

        for bad_quality in (0, 96, -5, True):
            with self.subTest(bad_quality=bad_quality):
                with self.assertRaises(ValueError):
                    encode_image(rgba, bad_quality)

    def test_http_and_vllm_adapters_encode_jpeg_when_quality_is_configured(self) -> None:
        """Both HTTP adapters emit JPEG payloads when image_quality is provided."""
        received: list[dict[str, object]] = []

        class Handler(BaseHTTPRequestHandler):
            """Capture incoming payloads and emit valid responses for both protocols."""

            def log_message(self, *_args: object) -> None:
                """Silence HTTP server logs during unit tests."""

            def do_POST(self) -> None:
                """Store request JSON and reply according to the request shape."""
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                received.append(body)
                if "messages" in body:
                    response_body = {"choices": [{"message": {"content": "{}"}}]}
                else:
                    answers = {
                        key: {"type": "choice", "choice": next(iter(q["criteria"]))}
                        for key, q in body["questions"].items()
                    }
                    response_body = {"success": True, "result": {"answers": answers}}
                payload = json.dumps(response_body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1/test"
            image = Image.new("RGB", (100, 100), "white")

            http_adapter = SystemOneHTTP(
                {"id": "http", "adapter": "systemone_http", "url": url},
                self.contract,
                image_quality=55,
            )
            http_adapter.predict(image, "vehicle")
            http_mime, http_decoded, _ = _decode_data_url(received[-1]["images"][0])
            self.assertEqual(http_mime, "image/jpeg")
            self.assertEqual(http_decoded.size, (100, 100))

            raw_b64_adapter = SystemOneHTTP(
                {
                    "id": "http-raw",
                    "adapter": "systemone_http",
                    "url": url,
                    "image_encoding": "base64",
                },
                self.contract,
                image_quality=55,
            )
            raw_b64_adapter.predict(image, "vehicle")
            raw_bytes = base64.b64decode(received[-1]["images"][0], validate=True)
            self.assertTrue(raw_bytes.startswith(b"\xff\xd8\xff"))

            vllm_adapter = VLLMOpenAI(
                {
                    "id": "vllm",
                    "adapter": "vllm_openai",
                    "url": url,
                    "model": "fixture-model",
                },
                self.contract,
                image_quality=55,
            )
            vllm_adapter.predict(image, "vehicle")
            image_url = received[-1]["messages"][0]["content"][1]["image_url"]["url"]
            vllm_mime, vllm_decoded, _ = _decode_data_url(image_url)
            self.assertEqual(vllm_mime, "image/jpeg")
            self.assertEqual(vllm_decoded.size, (100, 100))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_cli_run_applies_exact_image_size_jpeg_quality_and_resume_guard(self) -> None:
        """--image-size 100x100 and --image-quality 50 resize, encode, freeze, and guard resume."""
        received_urls: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            """Record received image data URLs across warmup and measured requests."""

            def log_message(self, *_args: object) -> None:
                """Silence HTTP server logs during unit tests."""

            def do_POST(self) -> None:
                """Record the chat completion image URL and return an empty JSON answer."""
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                received_urls.append(body["messages"][0]["content"][1]["image_url"]["url"])
                payload = json.dumps(
                    {"choices": [{"message": {"content": "{}"}}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            self.config.write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "id": "fixture-vllm",
                                "adapter": "vllm_openai",
                                "url": (
                                    f"http://127.0.0.1:{server.server_port}"
                                    "/v1/chat/completions"
                                ),
                                "model": "fixture-model",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            run_dir = self.root / "run-100x100"
            base_argv = [
                "run",
                "--config",
                str(self.config),
                "--manifest",
                str(self.manifest),
                "--data-root",
                str(self.root),
                "--output",
                str(run_dir),
                "--repetitions",
                "1",
                "--image-size",
                "100x100",
                "--image-quality",
                "50",
            ]
            code, _, error = self._invoke(base_argv)
            self.assertEqual(code, 0, error)
            self.assertGreaterEqual(len(received_urls), 2)
            for data_url in received_urls:
                mime, decoded, _ = _decode_data_url(data_url)
                self.assertEqual(mime, "image/jpeg")
                self.assertEqual(decoded.size, (100, 100))

            frozen = load_json(run_dir / "frozen_config.json")
            self.assertEqual(frozen["image_size"], [100, 100])
            self.assertEqual(frozen["image_quality"], 50)

            code, _, error = self._invoke([*base_argv, "--resume"])
            self.assertEqual(code, 0, error)

            changed_size = [*base_argv[:-4], "--image-size", "128x128", "--image-quality", "50", "--resume"]
            code, _, error = self._invoke(changed_size)
            self.assertEqual(code, 2)
            self.assertIn("configuration changed", error)

            changed_quality = [*base_argv[:-2], "--image-quality", "60", "--resume"]
            code, _, error = self._invoke(changed_quality)
            self.assertEqual(code, 2)
            self.assertIn("configuration changed", error)

            bad_quality = [*base_argv[:-2], "--image-quality", "96"]
            code, _, error = self._invoke(bad_quality)
            self.assertEqual(code, 2)
            self.assertIn("image-quality", error)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_test_all_forwards_image_size_and_quality_flags(self) -> None:
        """benchmark_model forwards --max-edge, --image-size, and --image-quality when set."""
        entry = {
            "id": "clef-flash-vllm",
            "url_env": "VLLM_SYSTEMONE_URL",
            "route": "systemone",
            "contract": "description_ollama_v1.json",
        }
        args = SimpleNamespace(
            repetitions=2,
            vllm_executable=Path("/missing/vllm"),
            max_edge=512,
            image_size=(100, 100),
            image_quality=45,
        )
        captured: list[list[str]] = []

        def complete_run(command: list[str]) -> None:
            """Capture the invoked command and write a complete status marker."""
            captured.append(command)
            output = Path(command[command.index("--output") + 1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "status.json").write_text('{"status":"complete"}', encoding="utf-8")

        with patch.dict("os.environ", {"VLLM_SYSTEMONE_URL": "http://127.0.0.1:8123/v1/systemone"}):
            with (
                patch.object(test_all, "write_model_config"),
                patch.object(test_all, "start_gpu_monitor", return_value=None),
                patch.object(test_all, "run", side_effect=complete_run),
            ):
                test_all.benchmark_model(args, entry, {}, 4, self.root, external=True)

        self.assertEqual(len(captured), 1)
        command = captured[0]
        self.assertIn("--max-edge", command)
        self.assertEqual(command[command.index("--max-edge") + 1], "512")
        self.assertIn("--image-size", command)
        self.assertEqual(command[command.index("--image-size") + 1], "100x100")
        self.assertIn("--image-quality", command)
        self.assertEqual(command[command.index("--image-quality") + 1], "45")

    def test_report_records_image_profile_and_separates_different_resolutions(self) -> None:
        """Reports record image settings and do not pool runs with different image profiles."""
        run_default = self.root / "run-default"
        run_small = self.root / "run-small"
        base = [
            "run",
            "--config",
            str(self.config),
            "--manifest",
            str(self.manifest),
            "--data-root",
            str(self.root),
            "--repetitions",
            "1",
            "--machine-id",
            "same-machine",
        ]
        code, _, error = self._invoke([*base, "--output", str(run_default)])
        self.assertEqual(code, 0, error)
        code, _, error = self._invoke(
            [
                *base,
                "--image-size",
                "100x100",
                "--image-quality",
                "50",
                "--output",
                str(run_small),
            ]
        )
        self.assertEqual(code, 0, error)

        report_dir = self.root / "report"
        code, _, error = self._invoke(
            ["report", str(run_default), str(run_small), "--output", str(report_dir)]
        )
        self.assertEqual(code, 0, error)
        readme = (report_dir / "README.md").read_text(encoding="utf-8")
        self.assertIn("imagem: `max_edge=1024, PNG`", readme)
        self.assertIn("imagem: `100x100, JPEG q50`", readme)
        self.assertNotIn("Todos os modelos · mesmo hardware", readme)


if __name__ == "__main__":
    unittest.main()
