"""Process lifecycle, vLLM server management, GPU monitor, and server provenance."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import psutil

from .adapters import endpoint
from .gpu import gpu_memory_usage_mib
from .storage import ROOT, load_json, write_json

BUSY_GPU_THRESHOLD_MIB = 1024


def check_gpu_availability(allow_busy: bool = False) -> None:
    """Abort when another service already holds meaningful GPU memory."""
    usage = gpu_memory_usage_mib(0)
    if usage is None or allow_busy or usage[1] <= BUSY_GPU_THRESHOLD_MIB:
        return
    print(
        f"ERRO: a GPU já está com {usage[1]} MiB em uso. "
        "Encerre outros serviços antes do benchmark, por exemplo com "
        "`sudo systemctl stop ollama` ou `ollama stop <modelo>`. "
        "Para verificar: "
        "`nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv`. "
        "Se quiser continuar mesmo assim, use --allow-busy-gpu.",
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(2)


def find_free_port() -> int:
    """Reserve an available local TCP port number for a temporary vLLM server."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def metrics_url_from_endpoint(url: str) -> str:
    """Derive the vLLM Prometheus ``/metrics`` URL from a served endpoint."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Endpoint vLLM inválido para métricas: {url}")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "/metrics", "", ""))


def load_vllm_manifest(path: Path) -> dict[str, Any]:
    """Validate the manifest describing models served by temporary vLLM processes."""
    manifest = load_json(path)
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Versão de schema não suportada em {path}")
    models = manifest.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(f"Nenhum modelo definido em {path}")
    identifiers: set[str] = set()
    for entry in models:
        for field in (
            "id",
            "adapter",
            "model",
            "served_model",
            "route",
            "contract",
            "url_env",
        ):
            if not entry.get(field):
                raise ValueError(f"Modelo vLLM sem {field}: {entry}")
        if entry["id"] in identifiers:
            raise ValueError(f"ID de modelo vLLM duplicado: {entry['id']}")
        if entry["route"] not in {"systemone", "chat/completions"}:
            raise ValueError(f"Rota vLLM desconhecida: {entry['route']}")
        identifiers.add(entry["id"])
    return manifest


def _signal_process_group(process_id: int, signal_number: int) -> None:
    """Send a signal to a process group, ignoring groups that already exited."""
    try:
        os.killpg(process_id, signal_number)
    except (ProcessLookupError, PermissionError):
        pass


def _process_group_exists(process_id: int) -> bool:
    """Report whether a spawned process group still exists."""
    try:
        os.killpg(process_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop_process_tree(process: subprocess.Popen[Any], timeout: int = 30) -> None:
    """Terminate a child process and every worker in its process group."""
    if process.poll() is not None and not _process_group_exists(process.pid):
        return
    _signal_process_group(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and _process_group_exists(process.pid):
        time.sleep(0.2)
    if _process_group_exists(process.pid):
        _signal_process_group(process.pid, signal.SIGKILL)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def start_vllm_server(
    executable: Path,
    entry: dict[str, Any],
    manifest: dict[str, Any],
    concurrency: int,
    port: int,
    log_stream: Any,
) -> subprocess.Popen[Any]:
    """Start one vLLM model server and wait for its model API to answer."""
    command = [
        str(executable),
        "serve",
        entry["served_model"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        str(manifest.get("max_model_len", 4096)),
        "--gpu-memory-utilization",
        str(manifest.get("gpu_memory_utilization", 0.9)),
        "--max-num-seqs",
        str(concurrency),
        "--trust-remote-code",
    ]
    if manifest.get("kv_cache_dtype"):
        command.extend(["--kv-cache-dtype", str(manifest["kv_cache_dtype"])])
    if manifest.get("enable_prefix_caching"):
        command.append("--enable-prefix-caching")
    if manifest.get("per_request_metrics"):
        command.append("--enable-per-request-metrics")
    if entry.get("logprobs_mode"):
        command.extend(["--logprobs-mode", str(entry["logprobs_mode"])])
    if entry.get("revision"):
        command.extend(["--revision", entry["revision"]])
    server = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=log_stream,
        stderr=log_stream,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError("vLLM saiu antes da API ficar pronta")
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/v1/models", timeout=3
                ):
                    return server
            except (urllib.error.URLError, TimeoutError):
                time.sleep(2)
        raise TimeoutError("Tempo esgotado esperando o servidor vLLM")
    except BaseException:
        stop_process_tree(server)
        raise


def start_gpu_monitor(csv_path: Path) -> subprocess.Popen[Any] | None:
    """Start nvidia-smi telemetry writing one CSV row per second."""
    if not shutil.which("nvidia-smi"):
        return None
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    stream = csv_path.open("w", encoding="utf-8")
    stream.write(
        "timestamp,utilization_gpu_pct,memory_used_MiB,memory_total_MiB,power_W\n"
    )
    stream.flush()
    return subprocess.Popen(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=timestamp,utilization.gpu,memory.used,"
            "memory.total,power.draw",
            "--format=csv,noheader,nounits",
            "--loop=1",
        ],
        stdout=stream,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def stop_gpu_monitor(monitor: subprocess.Popen[Any] | None) -> None:
    """Stop an nvidia-smi monitor and close its CSV output."""
    if monitor is None:
        return
    stop_process_tree(monitor, timeout=10)
    if monitor.stdout is not None:
        monitor.stdout.close()


def write_model_config(path: Path, entry: dict[str, Any]) -> None:
    """Write the temporary single-model configuration consumed by the runner."""
    serving_fields = {"served_model", "route", "contract"}
    spec = {
        key: value for key, value in entry.items() if key not in serving_fields
    }
    write_json(path, {"schema_version": 1, "models": [spec]})


def server_metadata(spec: dict[str, Any]) -> dict[str, Any] | None:
    """Load and verify provenance for a locally managed HTTP inference server."""
    metadata_env = spec.get("server_metadata_env")
    metadata_path = os.environ.get(metadata_env, "") if metadata_env else ""
    if not metadata_path:
        return None

    metadata = load_json(metadata_path)
    if metadata.get("revision") != spec.get("revision"):
        raise ValueError("Clef server metadata revision differs from model config")

    requested_endpoint = urllib.parse.urlsplit(endpoint(spec))
    observed_endpoint = urllib.parse.urlsplit(metadata.get("endpoint", ""))
    is_localhost = requested_endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
    endpoint_matches = (
        requested_endpoint.port == observed_endpoint.port
        and requested_endpoint.path == observed_endpoint.path
    )
    if not is_localhost or not endpoint_matches:
        raise ValueError(
            "Local server resource metadata does not match the requested endpoint"
        )

    if metadata.get("pid"):
        process = psutil.Process(int(metadata["pid"]))
        # Reject stale PID metadata after PID reuse.
        if abs(process.create_time() - metadata.get("process_created_s", 0)) > 0.5:
            raise ValueError("Server PID metadata is stale")
    return metadata
