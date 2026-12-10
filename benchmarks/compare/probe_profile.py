"""One-off probe: where a steady-state launch's host time actually goes.

Profiles 300 bare blocking launches of the two kernels with gnp arrays and
prints the hottest cumulative entries. Run with D:/Python/312/python.exe from
benchmarks/compare. Standalone.
"""
import cProfile
import io
import pstats
import sys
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

profiler = cProfile.Profile()
profiler.enable()
for _ in range(300):
    mandelbrot[None](out_m)
    laplacian[None](source, out_l)
profiler.disable()

stream = io.StringIO()
statistics = pstats.Stats(profiler, stream=stream)
statistics.sort_stats("cumulative").print_stats(28)
text = stream.getvalue()
# Keep the header and the table, drop the directory noise pstats prints.
lines = [line for line in text.splitlines()]
print("\n".join(lines[:44]))
