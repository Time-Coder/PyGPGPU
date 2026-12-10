"""One-off probe: what a launch's remaining per-call python time is made of.

Times each candidate separately against the same machine: the two per-call
host-region scans (`_host_created_values`, `_host_region_values`), the object
gate (`convert_object_arguments`), the plan attribute writes, and the whole
phase 1. Run with D:/Python/312/python.exe from benchmarks/compare.
Standalone.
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
from pygpgpu.kernel.decorator.host_regions import (  # noqa: E402
    _host_created_values,
    _host_region_values,
)
from pygpgpu.kernel.objects.convert import convert_object_arguments  # noqa: E402

out_m = gnp.zeros((common.MANDEL_HEIGHT, common.MANDEL_WIDTH), dtype=np.float32)
source = gnp.asarray(common.laplacian_input())
out_l = gnp.zeros(source.shape, dtype=source.dtype)

mandelbrot[None](out_m)
laplacian[None](source, out_l)


def best_of(call, repeat: int = 400) -> float:
    times = []
    for _ in range(repeat):
        started = time.perf_counter()
        call()
        times.append(time.perf_counter() - started)
    return min(times) * 1000


REPEAT = 400

# The two host-region scans, the way phase 1 calls them.
def scan_created(kernel, args):
    _host_created_values(kernel.raw_func, tuple(args), None)

def scan_regions(kernel, args):
    built = _host_created_values(kernel.raw_func, tuple(args), None)[0]
    _host_region_values(kernel.raw_func, tuple(args), None, set(built))

c_m = best_of(lambda: scan_created(mandelbrot, (out_m,)), REPEAT)
r_m = best_of(lambda: scan_regions(mandelbrot, (out_m,)), REPEAT)
c_l = best_of(lambda: scan_created(laplacian, (source, out_l)), REPEAT)
r_l = best_of(lambda: scan_regions(laplacian, (source, out_l)), REPEAT)

# The object gate, exactly the way phase 1 calls it.
def convert(kernel, args):
    from pygpgpu.kernel.objects import ObjectBinding
    convert_object_arguments(kernel.raw_func, args, kernel._resolve_global,
                             kernel._self_param, ObjectBinding(), None,
                             type_map=kernel._type_map, backend="cuda")

v_m = best_of(lambda: convert(mandelbrot, (out_m,)), REPEAT)
v_l = best_of(lambda: convert(laplacian, (source, out_l)), REPEAT)

# 152 plan writes of the kind a launch does, through the vocabulary hook.
plan = LaunchPlan()
NAMES = ("sig", "cache_key", "backend", "device_key", "device_obj",
         "device_max_group", "device_max_items", "arg_types", "args",
         "entry", "kernel_obj", "shape_sources", "work_size_dims",
         "local_sizes", "uses_global_id", "image_samplers", "returns",
         "outer_vars", "launch_meta", "host_region_snapshot")

def plan_writes():
    for round_index in range(8):
        for name in NAMES:
            setattr(plan, name, round_index)

w = best_of(plan_writes, REPEAT)
per_launch_writes = best_of(lambda: setattr(plan, "sig", "x"), REPEAT)

def phase1(kernel, args):
    plan = LaunchPlan()
    kernel._prepare_launch(plan, None, args, None, None, None, None, "call")

p1_m = best_of(lambda: phase1(mandelbrot, (out_m,)), REPEAT)
p1_l = best_of(lambda: phase1(laplacian, (source, out_l)), REPEAT)

print(f"created scan     mandelbrot {c_m:7.3f} ms   laplacian {c_l:7.3f} ms")
print(f"region scan      mandelbrot {r_m:7.3f} ms   laplacian {r_l:7.3f} ms")
print(f"object gate      mandelbrot {v_m:7.3f} ms   laplacian {v_l:7.3f} ms")
print(f"plan 200 writes  {w:7.3f} ms   (one write {per_launch_writes * 1000:.3f} us)")
print(f"phase 1 total    mandelbrot {p1_m:7.3f} ms   laplacian {p1_l:7.3f} ms")
