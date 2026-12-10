"""One-off probe: A/B the two kernels over many interleaved batches.

Reports the minimum of best-of-20 over 40 batches: the minimum is the sample
least disturbed by the GPU clock, and comparing two builds' minimums in one
session is how a few-microsecond change gets a verdict. Run with
D:/Python/312/python.exe from benchmarks/compare. Standalone.
"""
import statistics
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

out_m = gnp.zeros((common.MANDEL_HEIGHT, common.MANDEL_WIDTH), dtype=np.float32)
source = gnp.asarray(common.laplacian_input())
out_l = gnp.zeros(source.shape, dtype=source.dtype)

mandelbrot[None](out_m)
laplacian[None](source, out_l)


def batch(call, inner: int = 20) -> float:
    best = float("inf")
    for _ in range(inner):
        started = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - started)
    return best * 1000


for _ in range(50):
    mandelbrot[None](out_m)
    laplacian[None](source, out_l)

m = [batch(lambda: mandelbrot[None](out_m)) for _ in range(40)]
l = [batch(lambda: laplacian[None](source, out_l)) for _ in range(40)]

print(f"mandelbrot  min {min(m):7.4f}  median {statistics.median(m):7.4f} ms")
print(f"laplacian   min {min(l):7.4f}  median {statistics.median(l):7.4f} ms")
