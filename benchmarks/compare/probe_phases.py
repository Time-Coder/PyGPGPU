"""One-off probe: phase 2 and phase 3's per-call writes and timing.

Times `_build_launch` and `_run_launch` separately and counts each phase's
plan writes, so the rewrite targets the real shares. Run with
D:/Python/312/python.exe from benchmarks/compare. Standalone.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pygpgpu import config  # noqa: E402

config.print_info = False

import numpy as np  # noqa: E402

import common  # noqa: E402
import pygpgpu.numpy as gnp  # noqa: E402
from bench_pygpgpu import laplacian, mandelbrot  # noqa: E402
from pygpgpu.kernel.decorator.launch_plan import LaunchPlan  # noqa: E402

out_m = gnp.zeros((common.MANDEL_HEIGHT, common.MANDEL_WIDTH), dtype=np.float32)
source = gnp.asarray(common.laplacian_input())
out_l = gnp.zeros(source.shape, dtype=source.dtype)

mandelbrot[None](out_m)
laplacian[None](source, out_l)


def phase_us(call, repeat: int = 2000) -> float:
    times = []
    for _ in range(5):
        started = time.perf_counter()
        for _ in range(repeat):
            call()
        times.append((time.perf_counter() - started) / repeat * 1e6)
    return min(times)


def phase1(kernel, args):
    plan = LaunchPlan()
    kernel._prepare_launch(plan, None, args, None, None, None, None, "call")
    return plan


def phase12(kernel, args):
    plan = LaunchPlan()
    kernel._prepare_launch(plan, None, args, None, None, None, None, "call")
    kernel._build_launch(plan, None, args, None, None, None, None, "call")
    return plan


def all3(kernel, args):
    plan = LaunchPlan()
    kernel._prepare_launch(plan, None, args, None, None, None, None, "call")
    kernel._build_launch(plan, None, args, None, None, None, None, "call")
    kernel._run_launch(plan, None, args, None, None, None, None, "call")


p1 = phase_us(lambda: phase1(mandelbrot, (out_m,)))
p12 = phase_us(lambda: phase12(mandelbrot, (out_m,)))
p123 = phase_us(lambda: all3(mandelbrot, (out_m,)))
full = phase_us(lambda: mandelbrot[None](out_m), 1000)
print(f"phase 1    {p1:7.2f} us")
print(f"phase 1+2  {p12:7.2f} us   (phase 2 alone ~{p12 - p1:.1f})")
print(f"phase 1-3  {p123:7.2f} us   (phase 3 alone ~{p123 - p12:.1f})")
print(f"full call  {full:7.2f} us   (entry overhead ~{full - p123:.1f})")

class CountingPlan(LaunchPlan):
    writes = 0
    def __setattr__(self, name, value):
        CountingPlan.writes += 1
        object.__setattr__(self, name, value)

counting = CountingPlan()
mandelbrot._prepare_launch(counting, None, (out_m,), None, None, None, None, "call")
mandelbrot._build_launch(counting, None, (out_m,), None, None, None, None, "call")
counting.writes = 0
mandelbrot._run_launch(counting, None, (out_m,), None, None, None, None, "call")
print(f"phase 3 plan writes: {counting.writes}")
