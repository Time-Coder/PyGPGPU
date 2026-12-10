"""One-off probe: how the laplacian bracket shape moves the steady-state call.

Run from benchmarks/compare with D:/Python/312/python.exe. Standalone; keep or
delete freely.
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
from bench_pygpgpu import laplacian  # noqa: E402

source = gnp.asarray(common.laplacian_input())
out = gnp.zeros(source.shape, dtype=source.dtype)

# (blocks, threads) pairs whose product covers 2048*2048 exactly, plus the
# automatic size, which the loop derives itself.
BRACKETS = [
    ("auto (None)", None),
    ("(4096,2048)x(1,1)", ((4096, 2048), (1, 1))),
    ("(64,512)x(64,4)", ((64, 512), (64, 4))),
    ("(32,1024)x(32,2)", ((32, 1024), (32, 2))),
    ("(512,128)x(4,16)", ((512, 128), (4, 16))),
    ("(128,256)x(16,8)", ((128, 256), (16, 8))),
    ("(2048,8)x(1,256)", ((2048, 8), (1, 256))),
]

for label, bracket in BRACKETS:
    times = []
    for _ in range(6):
        started = time.perf_counter()
        laplacian[bracket](source, out)
        times.append((time.perf_counter() - started) * 1000)
    out.to_host(wait=True)
    ok = np.allclose(np.asarray(out), common.laplacian_reference(), atol=1e-3)
    print(f"{label:20s} best {min(times):7.3f} ms  correct {ok}")
