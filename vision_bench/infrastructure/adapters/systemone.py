"""System One / Clef HTTP request and payload helpers."""

from __future__ import annotations

import json
from typing import Any
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8000/v1/systemone"
DEFAULT_MODEL = "Cloudflare/clef-flash"


def send_systemone_request(
    url: str, payload: dict[str, Any], timeout_s: float
) -> dict[str, Any]:
    """POST one payload to System One / Clef and return the decoded JSON response.

    Raises ``RuntimeError`` with an actionable message when the endpoint is
    unreachable, which is the most common failure for a missing vLLM server.
    """
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.load(response)
    except urllib.error.URLError as error:
        raise RuntimeError(
            "Não foi possível conectar ao servidor System One em "
            f"{url}. Inicie o servidor com scripts/start_vllm_clef.sh ou "
            "ajuste --url / VLLM_SYSTEMONE_URL. "
            f"Detalhe: {error.reason}"
        ) from None
    except (TimeoutError, OSError) as error:
        raise RuntimeError(
            f"Falha ao consultar {url} em até {timeout_s:.0f}s: {error}"
        ) from None
