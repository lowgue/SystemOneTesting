"""Plot aggregated CPU, RAM, GPU, and VRAM metrics from a sweep CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_bench.presentation.reporting.charts.image_size_resources import (  # noqa: E402
    plot_resources_by_size,
)


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and render the resource-by-size chart."""
    parser = argparse.ArgumentParser(
        prog="plot_image_size_resources.py",
        description=(
            "Agrega CPU, RAM, GPU e VRAM por tamanho de imagem a partir de um CSV "
            "de varredura e gera o gráfico correspondente."
        ),
    )
    parser.add_argument("csv_path", type=Path, help="Caminho para o CSV gerado pela varredura.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Caminho de saída do PNG (padrão: <csv>-resources.png).",
    )
    args = parser.parse_args(argv)
    out_path = plot_resources_by_size(args.csv_path, output_path=args.output)
    print(f"Gráfico salvo em: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
