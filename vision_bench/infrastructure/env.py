"""Lightweight ``.env`` file loader using only the Python standard library."""

from __future__ import annotations

import os
from pathlib import Path

from .storage import ROOT


def _parse_env_line(raw_line: str) -> tuple[str, str] | None:
    """Parse one ``KEY=VALUE`` assignment line or return None for comments/blanks."""
    line = raw_line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export "):
        line = line[len("export "):].lstrip()
    if "=" not in line:
        return None
    key, value = line.split("=", 1)
    key = key.strip()
    if not key:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    elif " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return key, value


def load_dotenv(
    dotenv_path: Path | None = None,
    *,
    override: bool = False,
) -> dict[str, str]:
    """Load environment variables from ``.env`` without overriding shell exports.

    Returns a dictionary of variables parsed from the file. Missing files are
    ignored silently and yield an empty dictionary.
    """
    target = Path(dotenv_path) if dotenv_path is not None else ROOT / ".env"
    if not target.is_file():
        return {}

    loaded: dict[str, str] = {}
    for line in target.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_line(line)
        if parsed is None:
            continue
        key, value = parsed
        loaded[key] = value
        if override:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)
    return loaded
