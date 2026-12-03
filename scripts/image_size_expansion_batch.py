"""Sweep image sizes with concurrent request batches and save one CSV with metrics."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_bench.application.image_size_sweep import run_cli  # noqa: E402

PROGRAM = "image_size_expansion_batch.py"


def send_request(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """Send one System One / Clef HTTP POST request (editable per script)."""
    # Edite o payload aqui se quiser alterar model, state, questions, etc.:
    body = {
        "model": payload["model"],
        "state": payload["state"],
        "images": payload["images"],
        "questions": payload["questions"],
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.load(response)
    except urllib.error.URLError as error:
        raise RuntimeError(f"Falha ao conectar em {url}: {error.reason}") from None
    except (TimeoutError, OSError) as error:
        raise RuntimeError(f"Falha ao consultar {url} em até {timeout_s:.0f}s: {error}") from None


def main(argv: list[str] | None = None) -> int:
    """Run the batch sweep with 100 px steps and 8 concurrent requests."""
    return run_cli(
        argv,
        program=PROGRAM,
        default_step=100,
        default_batch_size=8,
        description=(
            "Varredura de tamanho de imagem com lotes concorrentes "
            "(100..1000 px, passo 100, batch 8) e métricas de CPU/GPU."
        ),
        request_fn=send_request,
    )


if __name__ == "__main__":
    raise SystemExit(main())
