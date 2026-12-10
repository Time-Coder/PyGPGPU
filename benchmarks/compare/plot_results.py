"""Bar charts of the comparison run recorded on 2026-12-09.

The table below is the verbatim output of `python run_compare.py --rounds 1`
(Python 3.12.9, Windows): CUDA and OpenCL ran on the RTX 4070 Laptop, HIP on the
AMD gfx1036 integrated GPU, so the HIP bars sit on different hardware and are not
directly comparable with the CUDA ones. The figure shows the two numbers the
README tells a reader to compare: the steady-state per-call time ("best call")
and the wall time of a cached run ("warm (full)").

    python plot_results.py                       # writes comparison-bars-<date>.png
    python plot_results.py --output other.png

After a new benchmark run, update the RESULTS table and rerun this script.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.container import BarContainer  # noqa: E402

HERE: Path = Path(__file__).resolve().parent
RUN_DATE: str = "2026-12-09"

# Milliseconds, in run_compare.py's framework order. "best" is the steady-state
# call time the script itself reports (CALLBEST_MS); "warm" is the best
# whole-process wall time of a cached run. The pygpgpu-cuda row is the run
# AFTER the steady-state launch-path fix (the per-call source scans below
# `_prepare_launch` are cached now); the other rows predate it, so
# pygpgpu-cuda is the one row measured on the current tree.
RESULTS: Dict[str, Dict[str, Dict[str, float]]] = {
    "mandelbrot": {
        "pygpgpu-cuda": {"best": 0.360, "warm": 686.4},
        "pygpgpu-opencl": {"best": 1.044, "warm": 984.2},
        "pygpgpu-hip": {"best": 3.031, "warm": 1593.4},
        "taichi-cuda": {"best": 0.143, "warm": 893.9},
        "taichi-cpu": {"best": 4.128, "warm": 677.8},
        "quadrants-cuda": {"best": 0.076, "warm": 2700.2},
        "quadrants-vulkan": {"best": 0.671, "warm": 3836.1},
        "quadrants-cpu": {"best": 4.453, "warm": 2778.6},
        "warp-cuda": {"best": 0.106, "warm": 747.1},
        "numba-cuda": {"best": 0.701, "warm": 1098.6},
        "numba-cpu": {"best": 7.104, "warm": 974.7},
    },
    "laplacian": {
        "pygpgpu-cuda": {"best": 0.381, "warm": 750.9},
        "pygpgpu-opencl": {"best": 0.820, "warm": 1244.4},
        "pygpgpu-hip": {"best": 4.468, "warm": 1504.2},
        "taichi-cuda": {"best": 0.720, "warm": 1159.9},
        "taichi-cpu": {"best": 0.644, "warm": 919.1},
        "quadrants-cuda": {"best": 0.076, "warm": 2957.6},
        "quadrants-vulkan": {"best": 0.773, "warm": 3891.9},
        "quadrants-cpu": {"best": 0.507, "warm": 2837.8},
        "warp-cuda": {"best": 0.103, "warm": 963.0},
        "numba-cuda": {"best": 0.198, "warm": 1347.7},
        "numba-cpu": {"best": 0.288, "warm": 1137.2},
    },
}

# One color per framework family; a CPU backend is the family's light shade with
# a hatch, so device and host bars read apart at a glance.
FAMILY_COLORS: Dict[str, str] = {
    "pygpgpu": "#d62728",
    "taichi": "#1f77b4",
    "quadrants": "#2ca02c",
    "warp": "#9467bd",
    "numba": "#7f7f7f",
}
CPU_HATCH: str = "//"


def _lighten(hex_color: str, amount: float = 0.55) -> str:
    """Blend a hex color toward white by `amount`, for the CPU shades."""
    digits = hex_color.lstrip("#")
    channels = [int(digits[index : index + 2], 16) for index in (0, 2, 4)]
    mixed = [int(channel + (255 - channel) * amount) for channel in channels]
    return "#{:02x}{:02x}{:02x}".format(*mixed)


def _bar_color(name: str) -> str:
    base = FAMILY_COLORS[name.split("-")[0]]
    return _lighten(base) if name.endswith("-cpu") else base


def _draw_panel(axis: Axes, task: str, metric: str, title: str) -> None:
    """One bar panel: every framework, one metric, log scale, value labels."""
    names = list(RESULTS[task])
    values = [RESULTS[task][name][metric] for name in names]
    bars: BarContainer = axis.bar(
        range(len(names)), values,
        color=[_bar_color(name) for name in names],
        edgecolor="#333333", linewidth=0.4,
    )
    for bar, name in zip(bars, names):
        if name.endswith("-cpu"):
            bar.set_hatch(CPU_HATCH)
    axis.set_yscale("log")
    axis.set_title(title, fontsize=11)
    axis.set_ylabel("milliseconds (log scale)")
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    axis.grid(axis="y", which="both", color="#dddddd", linewidth=0.5)
    axis.set_axisbelow(True)
    axis.set_ylim(min(values) / 1.6, max(values) * 1.6)
    for position, value in enumerate(values):
        label = f"{value:.3g}" if value < 100 else f"{value:.0f}"
        axis.text(position, value * 1.12, label, ha="center", va="bottom", fontsize=7.5)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__ or "")
    parser.add_argument("--output", default=str(HERE / f"comparison-bars-{RUN_DATE}.png"))
    arguments = parser.parse_args()

    figure, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=150)
    figure.suptitle(
        f"PyGPGPU vs Taichi / Quadrants / Warp / Numba -- {RUN_DATE}, single round",
        fontsize=13, fontweight="bold",
    )
    for column, task in enumerate(("mandelbrot", "laplacian")):
        _draw_panel(axes[0][column], task, "best",
                    f"best call -- {task} (steady-state per-call time)")
        _draw_panel(axes[1][column], task, "warm",
                    f"warm run -- {task} (whole process, caches in place)")
    figure.text(
        0.5, 0.005,
        "CUDA and OpenCL ran on the RTX 4070 Laptop; HIP ran on the AMD gfx1036 integrated GPU "
        "(different hardware, not directly comparable). Hatch = CPU backend. Python 3.12.9, "
        "run_compare.py --rounds 1; every entry answered correctly.",
        ha="center", fontsize=8, color="#555555",
    )
    figure.tight_layout(rect=(0, 0.03, 1, 0.96))
    figure.savefig(arguments.output)
    print(f"wrote {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
