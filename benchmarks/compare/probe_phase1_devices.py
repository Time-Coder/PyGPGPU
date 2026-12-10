"""One-off probe: phase 1's remaining per-call pieces, timed separately.

The earlier probe showed phase 1 at ~40-50 us with the scans and the object
gate at ~8 us together. This one times the device resolution half
(`_default_target`, `_resolve_device`, `device_limits`) and the plan's write
count for the same path, so the next cut is aimed at the real shares. Run
with D:/Python/312/python.exe from benchmarks/compare. Standalone.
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
from pygpgpu.kernel.decorator.devices import (  # noqa: E402
    _default_target,
    _resolve_device,
)
from pygpgpu.utils import device_limits  # noqa: E402

out_m = gnp.zeros((common.MANDEL_HEIGHT, common.MANDEL_WIDTH), dtype=np.float32)
source = gnp.asarray(common.laplacian_input())
out_l = gnp.zeros(source.shape, dtype=source.dtype)

mandelbrot[None](out_m)
laplacian[None](source, out_l)


def phase_us(call, repeat: int = 3000) -> float:
    times = []
    for _ in range(5):
        started = time.perf_counter()
        for _ in range(repeat):
            call()
        times.append((time.perf_counter() - started) / repeat * 1e6)
    return min(times)


print(f"_default_target(None)         {phase_us(lambda: _default_target(None)):7.2f} us")
print(f"_resolve_device('cuda', None) {phase_us(lambda: _resolve_device('cuda', None)):7.2f} us")
device_obj = _resolve_device("cuda", None)[0]
print(f"device_limits (cached)        {phase_us(lambda: device_limits(device_obj)):7.2f} us")


def phase1(kernel, args):
    plan = LaunchPlan()
    kernel._prepare_launch(plan, None, args, None, None, None, None, "call")

print(f"phase 1 total                 {phase_us(lambda: phase1(mandelbrot, (out_m,)), 2000):7.2f} us")

# Count how many plan writes one phase 1 does.
class CountingPlan(LaunchPlan):
    writes:int = 0
    def __setattr__(self, name, value):
        CountingPlan.writes += 1
        object.__setattr__(self, name, value)

counting = CountingPlan()
mandelbrot._prepare_launch(counting, None, (out_m,), None, None, None, None, "call")
print(f"phase 1 plan writes: {CountingPlan.writes}")
