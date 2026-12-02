"""Sweep image sizes with concurrent request batches and save one CSV with metrics."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_bench.application.image_size_sweep import run_cli  # noqa: E402

PROGRAM = "image_size_expansion_batch.py"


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
    )


if __name__ == "__main__":
    raise SystemExit(main())
