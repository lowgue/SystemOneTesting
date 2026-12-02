"""Compare answers and logprobs from two completed System One smoke runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_bench.application.comparison import compare_runs, read_rows  # noqa: E402
from vision_bench.infrastructure.env import load_dotenv  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run a smoke comparison and print a JSON summary; return 0 only on a match."""
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.tolerance < 0:
        parser.error("--tolerance não pode ser negativo.")

    result = compare_runs(
        read_rows(args.baseline), read_rows(args.candidate), args.tolerance
    )
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
