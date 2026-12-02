"""Verified filesystem paths, atomic JSON persistence, JSONL logs, and SHA-256."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = ROOT / "benchmarks/contracts/description_v1.json"


def sha256(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: str | Path) -> Any:
    """Read and decode one UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, obj: Any) -> None:
    """Write formatted JSON atomically through a sibling temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = target.with_suffix(".tmp")
    contents = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    temporary_path.write_text(contents, encoding="utf-8")
    temporary_path.replace(target)


def append_jsonl(
    output_directory: str | Path,
    filename: str,
    row: dict[str, Any],
) -> None:
    """Append and fsync one durable JSON line to a run artifact."""
    path = Path(output_directory) / filename
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read non-empty JSON lines from disk in order."""
    target = Path(path)
    if not target.exists():
        return []
    return [
        json.loads(line)
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def resolve_image(root: str | Path, rel: str) -> Path:
    """Resolve a dataset path while enforcing confinement inside ``root``."""
    base = Path(root).resolve()
    path = (base / rel).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"Image escapes data root: {rel}")
    return path
