"""Hardware-aware device, thread, seed, offline-cache, and environment capture."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
from pathlib import Path
import platform
from typing import Any

import psutil

from .storage import ROOT, sha256


def resolve_device(requested: str, has_local_torch_models: bool) -> str:
    """Resolve auto or validate a requested CUDA device for local Torch models."""
    explicit_cuda = requested == "cuda" or (
        requested.startswith("cuda:")
        and requested.split(":", 1)[1].isdigit()
    )
    if requested not in {"auto", "cpu"} and not explicit_cuda:
        raise ValueError(f"Dispositivo inválido: {requested}")
    if not has_local_torch_models:
        if requested.startswith("cuda"):
            raise ValueError("CUDA é controlado pelo servidor para adapters HTTP.")
        return "cpu"
    if requested == "cpu":
        return "cpu"

    try:
        torch = importlib.import_module("torch")
    except ImportError:
        if requested == "auto":
            return "cpu"
        raise RuntimeError("PyTorch não está instalado; instale o backend CUDA.") from None

    if not torch.cuda.is_available():
        if requested == "auto":
            return "cpu"
        raise RuntimeError(
            "CUDA foi solicitado, mas PyTorch não detectou uma GPU compatível. "
            "Confira o driver NVIDIA e instale a build CUDA do PyTorch."
        )

    device_index = (
        0
        if requested == "auto" or requested == "cuda"
        else int(requested.split(":", 1)[1])
    )
    if device_index >= torch.cuda.device_count():
        raise ValueError(f"GPU CUDA {device_index} não existe nesta máquina.")
    return f"cuda:{device_index}"


def resolve_thread_count(requested: str | int) -> int:
    """Use one Torch thread per physical CPU core when the count is automatic."""
    if requested == "auto":
        physical_cores = psutil.cpu_count(logical=False)
        logical_cores = psutil.cpu_count(logical=True)
        return max(1, physical_cores or logical_cores or 1)

    try:
        thread_count = int(requested)
    except (TypeError, ValueError):
        raise ValueError("Threads deve ser 'auto' ou um inteiro positivo.") from None
    if thread_count < 1:
        raise ValueError("Threads deve ser um inteiro positivo.")
    return thread_count


def environment() -> dict[str, Any]:
    """Capture hardware, Python, and installed-package details for reproducibility."""
    packages: dict[str, str | None] = {}
    package_names = [
        "torch",
        "torchvision",
        "transformers",
        "huggingface-hub",
        "pillow",
        "psutil",
        "numpy",
        "matplotlib",
    ]
    for package_name in package_names:
        try:
            packages[package_name] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            packages[package_name] = None

    cpu = platform.processor()
    cpu_info_path = Path("/proc/cpuinfo")
    if cpu_info_path.exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpu_info_path.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )

    installed_packages = dict(
        sorted(
            (distribution.metadata["Name"], distribution.version)
            for distribution in importlib.metadata.distributions()
            if distribution.metadata.get("Name")
        )
    )
    return dict(
        hostname=platform.node(),
        platform=platform.platform(),
        python=platform.python_version(),
        cpu=cpu,
        logical_cpus=psutil.cpu_count(),
        physical_cpus=psutil.cpu_count(logical=False),
        ram_bytes=psutil.virtual_memory().total,
        packages=packages,
        installed_packages=installed_packages,
    )


def code_fingerprints() -> dict[str, str]:
    """Hash project Python files so a resumed run detects source changes."""
    return {
        str(path.relative_to(ROOT)): sha256(path)
        for path in sorted((ROOT / "vision_bench").rglob("*.py"))
    }


def enable_offline_mode(offline: bool) -> None:
    """Set offline model-cache flags when the run requests offline operation."""
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def initialize_torch(
    specs: list[dict[str, Any]], threads: int, seed: int, device: str
) -> None:
    """Set local Torch thread count and random seed when a Torch adapter is used."""
    local_hub_adapters = {"laya", "blip", "d1_omni"}
    if any(spec["adapter"] in local_hub_adapters for spec in specs):
        import torch

        torch.set_num_threads(threads)
        torch.manual_seed(seed)
        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
