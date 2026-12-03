"""GPU memory probing, automatic vLLM batch sizing, and CPU/GPU resource sampling."""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import psutil

AUTO_CONCURRENCY_FALLBACK = 4
AUTO_CONCURRENCY_CAP = 64
MIN_SEQUENCE_MEMORY_MIB = 512
RESERVED_MEMORY_MIB = 512
_METRIC_LINE = re.compile(
    r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+"
    r"(?P<value>[-+0-9.eE]+)",
    re.MULTILINE,
)


def gpu_memory_usage_mib(device: int = 0) -> tuple[int, int] | None:
    """Return total and used VRAM in MiB for one NVIDIA device, or None."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    command = [
        executable,
        f"--id={device}",
        "--query-gpu=memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = result.stdout.strip().splitlines()
    if not lines:
        return None
    try:
        total_mib, used_mib = (
            float(value.strip()) for value in lines[0].split(",", maxsplit=1)
        )
    except (TypeError, ValueError):
        return None
    return int(total_mib), max(0, int(used_mib))


def free_gpu_memory_mib(device: int = 0) -> int | None:
    """Return free VRAM in MiB for one NVIDIA device, or None if unavailable."""
    usage = gpu_memory_usage_mib(device)
    if usage is None:
        return None
    total_mib, used_mib = usage
    return max(0, total_mib - used_mib)


def gpu_sample(device: int = 0) -> tuple[float | None, float | None]:
    """Return GPU utilization percentage and used MiB from one nvidia-smi query."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None, None
    command = [
        executable,
        f"--id={device}",
        "--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        values = [float(value.strip()) for value in result.stdout.split(",", maxsplit=1)]
    except (OSError, subprocess.SubprocessError, TypeError, ValueError):
        return None, None
    return values[0], values[1]


def vllm_cache_metrics(metrics_url: str) -> dict[str, float] | None:
    """Read vLLM Prometheus gauges describing live KV-cache pressure."""
    try:
        with urllib.request.urlopen(metrics_url, timeout=5) as response:
            text = response.read().decode("utf-8", errors="replace")
    except (OSError, urllib.error.URLError, TimeoutError):
        return None

    def latest(name: str) -> float | None:
        """Return the last sample for one gauge, ignoring label variations."""
        values = [
            float(match.group("value"))
            for match in _METRIC_LINE.finditer(text)
            if match.group("name") == name
        ]
        return values[-1] if values else None

    running = latest("vllm:num_requests_running")
    usage = latest("vllm:kv_cache_usage_perc")
    if running is None and usage is None:
        return None
    return dict(
        num_requests_running=running if running is not None else 0.0,
        kv_cache_usage_perc=usage if usage is not None else 0.0,
    )


def resolve_concurrency(
    requested: str | int,
    max_concurrency: int = AUTO_CONCURRENCY_CAP,
    device: int = 0,
    *,
    metrics_url: str | None = None,
    server_max_num_seqs: int | None = None,
) -> int:
    """Resolve an explicit batch size or size it from live vLLM/GPU capacity."""
    if max_concurrency < 1:
        raise ValueError("O limite de concorrência deve ser positivo.")
    if server_max_num_seqs is not None and server_max_num_seqs < 1:
        raise ValueError("O limite de sequências do servidor deve ser positivo.")

    if requested == "auto":
        cap = max_concurrency
        if server_max_num_seqs is not None:
            cap = min(cap, server_max_num_seqs)
        if metrics_url:
            metrics = vllm_cache_metrics(metrics_url)
            if metrics:
                running = int(metrics["num_requests_running"])
                usage = metrics["kv_cache_usage_perc"]
                if running > 0 and usage > 0:
                    capacity = running / usage
                    available = int(capacity) - running - 1
                    return max(1, min(cap, available))
        if server_max_num_seqs is not None:
            return max(1, cap)
        free_mib = free_gpu_memory_mib(device)
        if free_mib is None:
            return min(AUTO_CONCURRENCY_FALLBACK, cap)
        usable_mib = max(0, free_mib - RESERVED_MEMORY_MIB)
        return max(1, min(cap, usable_mib // MIN_SEQUENCE_MEMORY_MIB))

    try:
        concurrency = int(requested)
    except (TypeError, ValueError):
        raise ValueError("Concorrência deve ser 'auto' ou um inteiro positivo.") from None
    if concurrency < 1:
        raise ValueError("Concorrência deve ser 'auto' ou um inteiro positivo.")
    return concurrency


class Resources:
    """Sample CPU, resident memory, and GPU use during one measured operation."""

    def __init__(
        self,
        server_pid: int | None = None,
        sample_gpu: bool = True,
        device: int = 0,
        system_wide: bool = False,
    ) -> None:
        """Initialize the process set (or system-wide mode) and optional GPU sampler."""
        self._system_wide = system_wide
        self.processes = [] if system_wide else [psutil.Process()]
        if not system_wide and server_pid is not None:
            server_process = psutil.Process(int(server_pid))
            self.processes.extend(
                [server_process, *server_process.children(recursive=True)]
            )
        self.stop = threading.Event()
        self.peak = 0
        self.samples: list[dict] = []
        self._device = device
        self._gpu_sampler = shutil.which("nvidia-smi") if sample_gpu else None
        self._last_gpu_sample = 0.0
        self._last_cpu = 0.0
        self._last_sample_at = 0.0
        self._started_at = 0.0
        self.cpu_s = 0.0
        self.cpu_pct_mean = 0.0
        self.cpu_pct_peak = 0.0
        self.gpu_util_mean: float | None = None
        self.gpu_util_peak: float | None = None
        self.gpu_mem_peak_mib: float | None = None
        self.before = 0.0
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def cpu(self) -> float:
        """Return accumulated CPU time for the monitored processes or whole system."""
        if self._system_wide:
            times = psutil.cpu_times()
            return float(times.user + times.system)
        total_cpu_seconds = 0.0
        for process in self.processes:
            try:
                times = process.cpu_times()
                total_cpu_seconds += times.user + times.system
            except psutil.NoSuchProcess:
                pass
        return total_cpu_seconds

    def rss(self) -> int:
        """Return resident memory of monitored processes or system-wide used RAM."""
        if self._system_wide:
            return int(psutil.virtual_memory().used)
        total_rss_bytes = 0
        for process in self.processes:
            try:
                total_rss_bytes += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total_rss_bytes

    def poll(self) -> None:
        """Sample process and GPU use until the stop signal is set."""
        while not self.stop.is_set():
            now = time.perf_counter()
            self.peak = max(self.peak, self.rss())
            cpu_total = self.cpu()
            if self._last_sample_at:
                elapsed = now - self._last_sample_at
                cpu_pct = ((cpu_total - self._last_cpu) / elapsed) * 100 if elapsed else 0
                gpu_util, gpu_mem = None, None
                if self._gpu_sampler and now - self._last_gpu_sample >= 0.25:
                    gpu_util, gpu_mem = gpu_sample(self._device)
                    self._last_gpu_sample = now
                self.samples.append(
                    dict(
                        ts_rel_ms=(now - self._started_at) * 1000,
                        cpu_pct_total=cpu_pct,
                        cpu_cores_equiv=cpu_pct / 100,
                        gpu_util_pct=gpu_util,
                        gpu_mem_used_mib=gpu_mem,
                    )
                )
            self._last_cpu = cpu_total
            self._last_sample_at = now
            self.stop.wait(0.05)

    def _summarize(self) -> None:
        """Reduce collected samples to scalar fields for one benchmark row."""
        cpu_values = [sample["cpu_pct_total"] for sample in self.samples]
        gpu_values = [
            sample["gpu_util_pct"]
            for sample in self.samples
            if sample["gpu_util_pct"] is not None
        ]
        memory_values = [
            sample["gpu_mem_used_mib"]
            for sample in self.samples
            if sample["gpu_mem_used_mib"] is not None
        ]
        self.cpu_pct_mean = sum(cpu_values) / len(cpu_values) if cpu_values else 0
        self.cpu_pct_peak = max(cpu_values, default=0)
        self.gpu_util_mean = sum(gpu_values) / len(gpu_values) if gpu_values else None
        self.gpu_util_peak = max(gpu_values, default=None)
        self.gpu_mem_peak_mib = max(memory_values, default=None)

    def __enter__(self) -> Resources:
        """Start sampling and return the active resource object."""
        self.peak = self.rss()
        self.before = self.cpu()
        self._last_cpu = self.before
        self._started_at = time.perf_counter()
        self._last_sample_at = self._started_at
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        """Stop sampling and publish final scalar resource metrics."""
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.rss())
        self.cpu_s = max(0, self.cpu() - self.before)
        self._summarize()
