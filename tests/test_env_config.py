"""Tests for ``.env`` loading and shell precedence rules."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from vision_bench.infrastructure.env import load_dotenv


class EnvConfigTests(TestCase):
    """Verify stdlib ``.env`` parsing, precedence, and missing-file handling."""

    def test_missing_dotenv_returns_empty_mapping(self) -> None:
        """Missing ``.env`` files are ignored without raising."""
        with TemporaryDirectory() as directory:
            self.assertEqual(load_dotenv(Path(directory) / ".env"), {})

    def test_parses_quotes_comments_and_export_without_overriding_shell(self) -> None:
        """Shell environment variables take precedence over ``.env`` unless override=True."""
        with TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                "\n".join(
                    [
                        "# Comment line",
                        "",
                        "export VLLM_MODEL=Cloudflare/clef-flash",
                        'VLLM_SYSTEMONE_URL="http://127.0.0.1:8000/v1/systemone"',
                        "HF_TOKEN='secret-token'",
                        "PLAIN_VAL=hello # inline comment",
                    ]
                ),
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"VLLM_MODEL": "shell-model-wins"},
                clear=True,
            ):
                loaded = load_dotenv(env_path)
                self.assertEqual(loaded["VLLM_MODEL"], "Cloudflare/clef-flash")
                self.assertEqual(os.environ["VLLM_MODEL"], "shell-model-wins")
                self.assertEqual(
                    os.environ["VLLM_SYSTEMONE_URL"],
                    "http://127.0.0.1:8000/v1/systemone",
                )
                self.assertEqual(os.environ["HF_TOKEN"], "secret-token")
                self.assertEqual(os.environ["PLAIN_VAL"], "hello")

                load_dotenv(env_path, override=True)
                self.assertEqual(os.environ["VLLM_MODEL"], "Cloudflare/clef-flash")
