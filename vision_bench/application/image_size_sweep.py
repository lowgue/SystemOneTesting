"""Image-size sweep experiments with CSV output and CPU/GPU resource sampling.

The module powers the three experiment scripts in ``scripts/``:

- ``image_size_expansion.py`` (100 px steps, serial);
- ``concentrated_image_size_expansion.py`` (10 px steps, serial);
- ``image_size_expansion_batch.py`` (100 px steps, concurrent batches).

Each request is sent to the System One ``/v1/systemone`` route with a single
``color`` choice question. Measured rows and warm-up rows share one CSV schema
so partial runs can be downloaded and audited.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence, TextIO
import urllib.error
import urllib.request

from PIL import Image

from ..infrastructure.env import load_dotenv
from ..infrastructure.gpu import Resources
from ..infrastructure.storage import ROOT, sha256

DEFAULT_URL = "http://127.0.0.1:8000/v1/systemone"
DEFAULT_MODEL = "Cloudflare/clef-flash"
DEFAULT_STATE = "Describe only the visible attributes of the target in this image."
DEFAULT_QUALITY = 50
DEFAULT_TIMEOUT_S = 60.0
REPORTS_ROOT = ROOT / "charts" / "reports" / "image-size-expansion"

COLOR_CRITERIA = {
    "black": "Black",
    "white": "White",
    "gray_silver": "Gray or silver",
    "red": "Red",
    "blue": "Blue",
    "green": "Green",
    "yellow": "Yellow",
    "orange": "Orange",
    "brown": "Brown",
    "purple": "Purple",
    "pink": "Pink",
    "unknown": "No car or color not identifiable / not visible",
}

CSV_FIELDS = [
    "started_utc",
    "run_id",
    "phase",
    "mode",
    "image",
    "image_sha256",
    "model",
    "url",
    "round",
    "size_px",
    "quality",
    "batch_id",
    "batch_size",
    "request_index",
    "preproc_ms",
    "latency_ms",
    "batch_elapsed_ms",
    "throughput_img_s",
    "choice",
    "logprob",
    "truncated",
    "cpu_pct_mean",
    "cpu_pct_peak",
    "cpu_s",
    "rss_peak_mib",
    "resource_samples",
    "gpu_util_mean",
    "gpu_util_peak",
    "gpu_mem_peak_mib",
    "resource_scope",
    "error",
]

RequestFunction = Callable[[str, dict[str, Any], float], dict[str, Any]]
ProgressFunction = Callable[[str], None]


@dataclass(frozen=True)
class SweepConfig:
    """Inputs for one image-size sweep run."""

    image_path: Path
    output: Path
    url: str = DEFAULT_URL
    model: str = DEFAULT_MODEL
    state: str = DEFAULT_STATE
    rounds: int = 10
    warmup: int = 3
    sizes: Sequence[int] = tuple(range(100, 1001, 100))
    quality: int = DEFAULT_QUALITY
    batch_size: int = 1
    timeout_s: float = DEFAULT_TIMEOUT_S
    server_pid: int | None = None
    sample_gpu: bool = True


def build_payload(model: str, state: str, image_value: str) -> dict[str, Any]:
    """Build one System One request asking only for the target color."""
    return {
        "model": model,
        "state": state,
        "images": [image_value],
        "questions": {
            "color": {
                "type": "choice",
                "criteria": dict(COLOR_CRITERIA),
            }
        },
    }


def encode_image(image_path: Path, size: int, quality: int) -> tuple[str, float]:
    """Resize one image to a square JPEG data URI and return its preparation time."""
    started = time.perf_counter()
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    elapsed_ms = (time.perf_counter() - started) * 1000
    return f"data:image/jpeg;base64,{encoded}", elapsed_ms


def send_systemone_request(
    url: str, payload: dict[str, Any], timeout_s: float
) -> dict[str, Any]:
    """POST one payload and return the decoded JSON response.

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


def parse_answer(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract the color choice, logprob, and truncation flag from one response."""
    result = raw.get("result", raw)
    if not isinstance(result, dict):
        raise ValueError("Resposta sem objeto result")
    answers = result.get("answers")
    if not isinstance(answers, dict) or "color" not in answers:
        raise ValueError("Resposta sem answers.color")
    answer = answers["color"]
    if not isinstance(answer, dict):
        raise ValueError("answers.color não é um objeto")
    return dict(
        choice=answer.get("choice"),
        logprob=answer.get("logprob"),
        truncated=answer.get("truncated"),
    )


class CsvSink:
    """Append measurement rows to one CSV file, flushing after every row."""

    def __init__(self, path: Path) -> None:
        """Create parent directories and write the header."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._stream: TextIO = path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(
            self._stream, fieldnames=CSV_FIELDS, extrasaction="ignore"
        )
        self._writer.writeheader()
        self._stream.flush()

    def write(self, row: dict[str, Any]) -> None:
        """Write one row using the canonical column order."""
        self._writer.writerow({field: _csv_value(row.get(field)) for field in CSV_FIELDS})
        self._stream.flush()

    def close(self) -> None:
        """Close the underlying CSV stream."""
        self._stream.close()

    def __enter__(self) -> CsvSink:
        """Return the opened sink for use in a ``with`` block."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the stream when leaving the ``with`` block."""
        self.close()


def run_sweep(
    config: SweepConfig,
    request_fn: RequestFunction = send_systemone_request,
    progress: ProgressFunction = print,
) -> Path:
    """Run warm-up plus measured rounds and return the CSV path.

    Warm-up failures abort the run because they almost always mean the server
    is down. Failures inside measured requests are written to the CSV with the
    ``error`` column filled, allowing the sweep to continue.
    """
    _validate_config(config)
    image_hash = sha256(config.image_path)
    run_id = config.output.stem
    mode = "serial" if config.batch_size == 1 else "batch"

    with CsvSink(config.output) as sink:
        warmup_size = min(config.sizes)
        for warmup_index in range(config.warmup):
            rows = _run_batch(
                config=config,
                size=warmup_size,
                phase="warmup",
                round_number=0,
                batch_size=1,
                batch_id=f"warmup-{warmup_index}",
                request_fn=request_fn,
                image_hash=image_hash,
                run_id=run_id,
                mode=mode,
            )
            for row in rows:
                sink.write(row)
            if rows and rows[0]["error"]:
                raise RuntimeError(f"Warm-up falhou: {rows[0]['error']}")

        for round_number in range(1, config.rounds + 1):
            for size in config.sizes:
                rows = _run_batch(
                    config=config,
                    size=size,
                    phase="measure",
                    round_number=round_number,
                    batch_size=config.batch_size,
                    batch_id=f"r{round_number}-s{size}",
                    request_fn=request_fn,
                    image_hash=image_hash,
                    run_id=run_id,
                    mode=mode,
                )
                for row in rows:
                    sink.write(row)
                first = rows[0]
                error_note = f" ERRO: {first['error']}" if first["error"] else ""
                progress(
                    f"Round {round_number}/{config.rounds} "
                    f"size={size}x{size} batch={config.batch_size} "
                    f"batch_ms={first['batch_elapsed_ms']:.1f} "
                    f"throughput={first['throughput_img_s']:.2f} img/s"
                    f"{error_note}"
                )
    return config.output


def _run_batch(
    *,
    config: SweepConfig,
    size: int,
    phase: str,
    round_number: int,
    batch_size: int,
    batch_id: str,
    request_fn: RequestFunction,
    image_hash: str,
    run_id: str,
    mode: str,
) -> list[dict[str, Any]]:
    """Preprocess and send ``batch_size`` requests for one size, then build rows."""
    batch_started = time.perf_counter()
    outcomes: list[tuple[dict[str, Any], float, str | None]]
    with Resources(
        server_pid=config.server_pid, sample_gpu=config.sample_gpu
    ) as resources:
        prepared: list[tuple[dict[str, Any], float]] = []
        for _ in range(batch_size):
            image_value, preproc_ms = encode_image(
                config.image_path, size, config.quality
            )
            prepared.append(
                (build_payload(config.model, config.state, image_value), preproc_ms)
            )

        if batch_size == 1:
            outcomes = [_post(config, prepared[0][0], request_fn)]
            scope = "client"
        else:
            with ThreadPoolExecutor(max_workers=batch_size) as executor:
                futures = {
                    executor.submit(_post, config, payload, request_fn): index
                    for index, (payload, _) in enumerate(prepared)
                }
                outcomes = [({}, 0.0, "requisição não concluída")] * batch_size
                for future in as_completed(futures):
                    outcomes[futures[future]] = future.result()
            scope = "client_batch_shared"
    batch_elapsed_ms = (time.perf_counter() - batch_started) * 1000

    throughput = (
        batch_size / (batch_elapsed_ms / 1000) if batch_elapsed_ms > 0 else 0.0
    )
    resource_fields = _resource_fields(resources, scope)
    rows: list[dict[str, Any]] = []
    for index, outcome in enumerate(outcomes):
        raw, latency_ms, error = outcome
        parsed: dict[str, Any] = dict(choice=None, logprob=None, truncated=None)
        if error is None:
            try:
                parsed = parse_answer(raw)
            except (TypeError, ValueError) as parse_error:
                error = f"{type(parse_error).__name__}: {parse_error}"
        rows.append(
            dict(
                started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                run_id=run_id,
                phase=phase,
                mode=mode,
                image=str(config.image_path),
                image_sha256=image_hash,
                model=config.model,
                url=config.url,
                round=round_number,
                size_px=size,
                quality=config.quality,
                batch_id=batch_id,
                batch_size=batch_size,
                request_index=index,
                preproc_ms=prepared[index][1],
                latency_ms=latency_ms,
                batch_elapsed_ms=batch_elapsed_ms,
                throughput_img_s=throughput,
                choice=parsed["choice"],
                logprob=parsed["logprob"],
                truncated=parsed["truncated"],
                error=error,
                **resource_fields,
            )
        )
    return rows


def _post(
    config: SweepConfig,
    payload: dict[str, Any],
    request_fn: RequestFunction,
) -> tuple[dict[str, Any], float, str | None]:
    """Send one request and measure its latency without raising to the pool."""
    started = time.perf_counter()
    try:
        raw = request_fn(config.url, payload, config.timeout_s)
    except Exception as error:  # noqa: BLE001 - recorded in the CSV row
        return {}, (time.perf_counter() - started) * 1000, (
            f"{type(error).__name__}: {error}"
        )
    return raw, (time.perf_counter() - started) * 1000, None


def _resource_fields(resources: Resources, scope: str) -> dict[str, Any]:
    """Reduce a ``Resources`` sampler to the scalar columns of one CSV row."""
    return dict(
        cpu_pct_mean=resources.cpu_pct_mean,
        cpu_pct_peak=resources.cpu_pct_peak,
        cpu_s=resources.cpu_s,
        rss_peak_mib=resources.peak / (1024 * 1024),
        resource_samples=len(resources.samples),
        gpu_util_mean=resources.gpu_util_mean,
        gpu_util_peak=resources.gpu_util_peak,
        gpu_mem_peak_mib=resources.gpu_mem_peak_mib,
        resource_scope=scope,
    )


def _csv_value(value: Any) -> Any:
    """Convert optional values to a CSV-friendly representation."""
    if value is None:
        return ""
    return value


def _validate_config(config: SweepConfig) -> None:
    """Reject inconsistent sweep sizes, counts, quality, and batch settings."""
    if not config.image_path.is_file():
        raise ValueError(f"Imagem não encontrada: {config.image_path}")
    if not config.sizes:
        raise ValueError("Informe ao menos um tamanho de imagem.")
    if any(size < 1 for size in config.sizes):
        raise ValueError("Tamanhos devem ser inteiros positivos.")
    if config.rounds < 0 or config.warmup < 0:
        raise ValueError("rounds e warmup não podem ser negativos.")
    if not 1 <= config.quality <= 95:
        raise ValueError("quality deve estar entre 1 e 95.")
    if config.batch_size < 1:
        raise ValueError("batch-size deve ser um inteiro positivo.")
    if config.timeout_s <= 0:
        raise ValueError("timeout deve ser positivo.")


def build_parser(
    *,
    program: str,
    default_step: int,
    default_batch_size: int,
    description: str,
) -> argparse.ArgumentParser:
    """Create the shared CLI parser for one experiment script."""
    parser = argparse.ArgumentParser(prog=program, description=description)
    parser.add_argument("image", type=Path, help="Caminho da imagem de teste")
    parser.add_argument(
        "--url",
        default=None,
        help="Endpoint System One (padrão: VLLM_SYSTEMONE_URL)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Modelo no payload (padrão: VLLM_MODEL)",
    )
    parser.add_argument("--state", default=DEFAULT_STATE, help="Texto de estado")
    parser.add_argument("--rounds", type=int, default=10, help="Rodadas medidas")
    parser.add_argument("--warmup", type=int, default=3, help="Requisições de warm-up")
    parser.add_argument("--min-size", type=int, default=100, help="Menor lado (px)")
    parser.add_argument("--max-size", type=int, default=1000, help="Maior lado (px)")
    parser.add_argument("--step", type=int, default=default_step, help="Passo (px)")
    parser.add_argument(
        "--quality", type=int, default=DEFAULT_QUALITY, help="JPEG quality (1..95)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=default_batch_size,
        help="Requisições concorrentes por tamanho (1 = serial)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="Timeout por requisição (s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV de saída (padrão: charts/reports/image-size-expansion/)",
    )
    parser.add_argument(
        "--server-pid",
        type=int,
        default=None,
        help="PID do servidor local para somar CPU/RSS ao cliente",
    )
    parser.add_argument(
        "--no-gpu-sample",
        action="store_true",
        help="Não consultar nvidia-smi",
    )
    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    program: str,
    default_step: int,
    default_batch_size: int,
    description: str,
) -> int:
    """Parse arguments, load ``.env``, run the sweep, and print the CSV path."""
    load_dotenv()
    parser = build_parser(
        program=program,
        default_step=default_step,
        default_batch_size=default_batch_size,
        description=description,
    )
    args = parser.parse_args(argv)
    try:
        if args.step <= 0:
            raise ValueError("step deve ser um inteiro positivo.")
        sizes = tuple(range(args.min_size, args.max_size + 1, args.step))
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = args.output or (
            REPORTS_ROOT / f"{Path(program).stem}-{timestamp}.csv"
        )
        config = SweepConfig(
            image_path=args.image,
            output=Path(output),
            url=args.url or os.environ.get("VLLM_SYSTEMONE_URL", DEFAULT_URL),
            model=args.model or os.environ.get("VLLM_MODEL", DEFAULT_MODEL),
            state=args.state,
            rounds=args.rounds,
            warmup=args.warmup,
            sizes=sizes,
            quality=args.quality,
            batch_size=args.batch_size,
            timeout_s=args.timeout,
            server_pid=args.server_pid,
            sample_gpu=not args.no_gpu_sample,
        )
        csv_path = run_sweep(config)
    except (RuntimeError, ValueError) as error:
        print(f"ERRO: {error}", file=sys.stderr)
        return 1

    print(f"\nCSV salvo em: {csv_path}")
    return 0
