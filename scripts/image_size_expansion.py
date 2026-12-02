"""Sweep image sizes in serial requests and save one CSV with CPU/GPU metrics."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_bench.application.image_size_sweep import run_cli  # noqa: E402

PROGRAM = "image_size_expansion.py"


def main(argv: list[str] | None = None) -> int:
    """Run the serial image-size sweep with 100 px steps."""
    return run_cli(
        argv,
        program=PROGRAM,
        default_step=100,
        default_batch_size=1,
        description=(
            "Varredura serial de tamanho de imagem (100..1000 px, passo 100) "
            "com CSV e métricas de CPU/GPU."
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
