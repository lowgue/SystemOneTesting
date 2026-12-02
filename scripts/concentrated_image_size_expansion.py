"""Sweep image sizes in 10 px steps and save one CSV with CPU/GPU metrics."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_bench.application.image_size_sweep import run_cli  # noqa: E402

PROGRAM = "concentrated_image_size_expansion.py"


def main(argv: list[str] | None = None) -> int:
    """Run the concentrated serial sweep with 10 px steps."""
    return run_cli(
        argv,
        program=PROGRAM,
        default_step=10,
        default_batch_size=1,
        description=(
            "Varredura serial concentrada de tamanho de imagem (100..1000 px, "
            "passo 10) com CSV e métricas de CPU/GPU."
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
