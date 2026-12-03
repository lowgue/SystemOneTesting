"""Aggregate and plot CPU, RAM, GPU, and VRAM metrics by image size."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


@dataclass(frozen=True)
class SizeResourceStats:
    """Aggregated resource statistics for a single image resolution."""

    size_px: int
    count: int
    gpu_mem_mean: float | None
    gpu_mem_std: float | None
    gpu_util_mean: float | None
    gpu_util_std: float | None
    cpu_pct_mean: float | None
    cpu_pct_std: float | None
    rss_mean: float | None
    rss_std: float | None


def _parse_float(value: str | None) -> float | None:
    """Parse a CSV numeric string, returning None for empty or invalid values."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        parsed = float(stripped)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _mean_and_std(values: list[float]) -> tuple[float | None, float | None]:
    """Return (mean, population std) for non-empty values, or (None, None)."""
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((item - mean) ** 2 for item in values) / len(values)
    return mean, math.sqrt(variance)


def aggregate_resources_by_size(csv_path: Path) -> list[SizeResourceStats]:
    """Aggregate measured sweep CSV rows by ``size_px``."""
    grouped: dict[int, dict[str, list[float]]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if (row.get("phase") or "").strip() != "measure":
                continue
            if (row.get("error") or "").strip():
                continue
            size_raw = (row.get("size_px") or "").strip()
            if not size_raw:
                continue
            size_px = int(size_raw)
            bucket = grouped.setdefault(
                size_px,
                {
                    "gpu_mem": [],
                    "gpu_util": [],
                    "cpu_pct": [],
                    "rss": [],
                    "rows": [],
                },
            )
            bucket["rows"].append(1.0)
            for key, col in (
                ("gpu_mem", "gpu_mem_peak_mib"),
                ("gpu_util", "gpu_util_mean"),
                ("cpu_pct", "cpu_pct_mean"),
                ("rss", "rss_peak_mib"),
            ):
                val = _parse_float(row.get(col))
                if val is not None:
                    bucket[key].append(val)

    stats: list[SizeResourceStats] = []
    for size_px in sorted(grouped):
        bucket = grouped[size_px]
        gpu_mem_mean, gpu_mem_std = _mean_and_std(bucket["gpu_mem"])
        gpu_util_mean, gpu_util_std = _mean_and_std(bucket["gpu_util"])
        cpu_pct_mean, cpu_pct_std = _mean_and_std(bucket["cpu_pct"])
        rss_mean, rss_std = _mean_and_std(bucket["rss"])
        stats.append(
            SizeResourceStats(
                size_px=size_px,
                count=len(bucket["rows"]),
                gpu_mem_mean=gpu_mem_mean,
                gpu_mem_std=gpu_mem_std,
                gpu_util_mean=gpu_util_mean,
                gpu_util_std=gpu_util_std,
                cpu_pct_mean=cpu_pct_mean,
                cpu_pct_std=cpu_pct_std,
                rss_mean=rss_mean,
                rss_std=rss_std,
            )
        )
    return stats


def _plot_series(
    ax: plt.Axes,
    sizes: list[int],
    means: list[float | None],
    stds: list[float | None],
    *,
    ylabel: str,
    title: str,
    color: str,
    rounds_label: str,
) -> None:
    """Plot a single resource metric with mean line and ± 1 std shaded band."""
    valid = [
        (x, m, s if s is not None else 0.0)
        for x, m, s in zip(sizes, means, stds)
        if m is not None
    ]
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    if not valid:
        ax.text(
            0.5,
            0.5,
            "Sem dados disponíveis",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#666666",
        )
        return

    xs = [item[0] for item in valid]
    ys = [item[1] for item in valid]
    lows = [item[1] - item[2] for item in valid]
    highs = [item[1] + item[2] for item in valid]

    ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.6, color=color, label=f"Média ({rounds_label})")
    ax.fill_between(xs, lows, highs, color=color, alpha=0.16, label="± 1 desvio-padrão")
    ax.legend(loc="upper left", fontsize=8, frameon=True)


def plot_resources_by_size(
    csv_path: Path,
    output_path: Path | None = None,
) -> Path:
    """Render a 4-panel chart (VRAM, GPU, CPU, RAM) aggregated by image size."""
    stats = aggregate_resources_by_size(csv_path)
    if not stats:
        raise ValueError(f"Nenhuma medição válida encontrada em {csv_path}")

    target = output_path or csv_path.with_name(f"{csv_path.stem}-resources.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    sizes = [item.size_px for item in stats]
    max_count = max(item.count for item in stats)
    rounds_label = f"{max_count} rodadas" if max_count != 1 else "1 rodada"

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 13),
        gridspec_kw={"height_ratios": [1.4, 1.0, 1.0, 1.0]},
    )
    fig.suptitle(
        "Relação entre resolução da imagem e uso de recursos (VRAM, GPU, CPU, RAM)",
        fontsize=13,
        fontweight="bold",
    )

    panels = [
        (
            axes[0],
            [item.gpu_mem_mean for item in stats],
            [item.gpu_mem_std for item in stats],
            "VRAM (MiB)",
            "VRAM / GPU MEM (pico por rodada)",
            "#d62728",
        ),
        (
            axes[1],
            [item.gpu_util_mean for item in stats],
            [item.gpu_util_std for item in stats],
            "GPU (%)",
            "Utilização de GPU",
            "#1f77b4",
        ),
        (
            axes[2],
            [item.cpu_pct_mean for item in stats],
            [item.cpu_pct_std for item in stats],
            "CPU (%)",
            "Utilização de CPU",
            "#2ca02c",
        ),
        (
            axes[3],
            [item.rss_mean for item in stats],
            [item.rss_std for item in stats],
            "RAM (MiB)",
            "Memória RAM / RSS (pico)",
            "#9467bd",
        ),
    ]

    for ax, means, stds, ylabel, title, color in panels:
        _plot_series(
            ax,
            sizes,
            means,
            stds,
            ylabel=ylabel,
            title=title,
            color=color,
            rounds_label=rounds_label,
        )
        ax.xaxis.set_major_locator(MultipleLocator(50))
        ax.set_xlabel("Resolução da imagem (largura × altura)")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target
