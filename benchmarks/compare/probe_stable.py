"""One-off probe: the steady-state call, repeated enough to see a real change.

The short probes swing by 20% between runs (GPU clocks, host scheduler), which
is larger than the savings a micro-optimization makes. This one interleaves the
two kernels and reports the median of many best-of-10 samples, so a change of a
few microseconds is visible. Run with D:/Python/312/python.exe from
benchmarks/compare. Standalone.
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


def one_batch(call, inner: int = 20) -> float:
    best = float("inf")
    for _ in range(inner):
        started = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - started)
    return best * 1000


def measure(call, batches: int = 25) -> tuple:
    samples = [one_batch(call) for _ in range(batches)]
    return statistics.median(samples), min(samples)


# Warm up both, then interleave so drift lands on both equally.
for _ in range(50):
    mandelbrot[None](out_m)
    laplacian[None](source, out_l)

m_samples = []
l_samples = []
for _ in range(25):
    m_samples.append(one_batch(lambda: mandelbrot[None](out_m)))
    l_samples.append(one_batch(lambda: laplacian[None](source, out_l)))

print(f"mandelbrot  median {statistics.median(m_samples):7.4f} ms   min {min(m_samples):7.4f} ms")
print(f"laplacian   median {statistics.median(l_samples):7.4f} ms   min {min(l_samples):7.4f} ms")
