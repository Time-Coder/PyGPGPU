"""One-off probe: separate launch overhead from kernel execution.

An empty kernel and the two real kernels are timed back to back on the same
backend; the empty kernel's steady-state call is the launch path itself.
Run with D:/Python/312/python.exe from benchmarks/compare. Standalone.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pygpgpu import config, kernel  # noqa: E402

config.print_info = False

import numpy as np  # noqa: E402

import pygpgpu.numpy as gnp  # noqa: E402
import common  # noqa: E402
from bench_pygpgpu import laplacian, mandelbrot  # noqa: E402


@kernel
def noop(out: np.ndarray):
    pass


def best_of(call, repeat: int = 6) -> float:
    times = []
    for _ in range(repeat):
        started = time.perf_counter()
        call()
        times.append((time.perf_counter() - started) * 1000)
    return min(times)


out_m = gnp.zeros((common.MANDEL_HEIGHT, common.MANDEL_WIDTH), dtype=np.float32)
source = gnp.asarray(common.laplacian_input())
out_l = gnp.zeros(source.shape, dtype=source.dtype)

noop[None]
mandelbrot[None](out_m)
laplacian[None](source, out_l)

print(f"empty kernel (launch path only)   {best_of(lambda: noop[None])                 :7.3f} ms")
print(f"mandelbrot                        {best_of(lambda: mandelbrot[None](out_m))    :7.3f} ms")
print(f"laplacian                         {best_of(lambda: laplacian[None](source, out_l)):7.3f} ms")
