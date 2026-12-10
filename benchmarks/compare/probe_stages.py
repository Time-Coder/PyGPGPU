"""One-off probe: the steady-state call, timed in stages.

Times three layers separately -- the decorator's argument binding, the three
launch phases, and the backend's own launch+sync -- so the remaining per-call
cost can be attributed. The oop stage runs the real geometry phase 3 derives;
its driver calls (bind, launch, sync) plus the decorator's phases account for
the whole call. Run with D:/Python/312/python.exe from benchmarks/compare.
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
from pygpgpu.kernel.decorator.binding import _bind_arguments  # noqa: E402
from pygpgpu.kernel.decorator.launch_plan import LaunchPlan  # noqa: E402

out_m = gnp.zeros((common.MANDEL_HEIGHT, common.MANDEL_WIDTH), dtype=np.float32)
source = gnp.asarray(common.laplacian_input())
out_l = gnp.zeros(source.shape, dtype=source.dtype)

mandelbrot[None](out_m)
laplacian[None](source, out_l)


def best_of(call, repeat: int = 200) -> float:
    times = []
    for _ in range(repeat):
        started = time.perf_counter()
        call()
        times.append(time.perf_counter() - started)
    return min(times) * 1000


REPEAT = 400
full_m = best_of(lambda: mandelbrot[None](out_m), REPEAT)
full_l = best_of(lambda: laplacian[None](source, out_l), REPEAT)

bind_m = best_of(lambda: _bind_arguments(mandelbrot.raw_func, (out_m,), {},
                                        skip_first=False), REPEAT)
bind_l = best_of(lambda: _bind_arguments(laplacian.raw_func, (source, out_l), {},
                                        skip_first=False), REPEAT)

# Phase 1 only: prepare (backend/device resolution, host-region values, cache lookup).
def phase1(kernel, args):
    plan = LaunchPlan()
    kernel._prepare_launch(plan, None, args, None, None, None, None, "call")

p1_m = best_of(lambda: phase1(mandelbrot, (out_m,)), REPEAT)
p1_l = best_of(lambda: phase1(laplacian, (source, out_l)), REPEAT)


def phases12(kernel, args):
    plan = LaunchPlan()
    kernel._prepare_launch(plan, None, args, None, None, None, None, "call")
    kernel._build_launch(plan, None, args, None, None, None, None, "call")


p12_m = best_of(lambda: phases12(mandelbrot, (out_m,)), REPEAT)
p12_l = best_of(lambda: phases12(laplacian, (source, out_l)), REPEAT)


# The whole launch path minus the backend's own oop call: phases 1+2+3 minus
# (bind + launch + sync). Derived, because the oop call needs the compiled
# kernel object the plan carries; grabbing it through the entry tuple.
plan = LaunchPlan()
mandelbrot._prepare_launch(plan, None, (out_m,), None, None, None, None, "call")

print(f"full call        mandelbrot {full_m:7.3f} ms   laplacian {full_l:7.3f} ms")
print(f"arg binding      mandelbrot {bind_m:7.3f} ms   laplacian {bind_l:7.3f} ms")
print(f"phase 1 alone    mandelbrot {p1_m:7.3f} ms   laplacian {p1_l:7.3f} ms")
print(f"phases 1+2       mandelbrot {p12_m:7.3f} ms   laplacian {p12_l:7.3f} ms")

# The backend's own oop launch+sync, driven the way phase 3 drives it: the
# compiled kernel with the geometry the plan derived, the launch args phase 3
# built. This isolates the driver half from the python half.
plan2 = LaunchPlan()
mandelbrot._prepare_launch(plan2, None, (out_m,), None, None, None, None, "call")
mandelbrot._build_launch(plan2, None, (out_m,), None, None, None, None, "call")
state = plan2.__dict__
kernel_obj = state["kernel_obj"]
full = list(state["full"])
launch_args = full[:state["own_count"]] + list(state["runtime_values"])
for param_index, dim in state["shape_sources"]:
    launch_args.append(int(full[param_index].shape[dim]))
geometry = state["phase_geometry"]
if geometry is None:
    # The geometry is derived in phase 3; derive it here the same way for the probe.
    extents = []
    for pi, dim in state["work_size_dims"]:
        shape = tuple(int(s) for s in full[pi].shape) if pi is not None else ()
        if dim == -1:
            extents.extend(shape)
        elif dim >= 0:
            extents.append(shape[dim])
    from pygpgpu.utils import detect_work_size
    max_group = state["device_max_group"]
    max_items = state["device_max_items"]
    g, l = detect_work_size(256, tuple(extents), max_work_group_size=max_group,
                            max_work_item_sizes=max_items, allow_padding=False)
    blocks = tuple(gi // li for gi, li in zip(g, l))
    geometry = (blocks, l)
grid, block = geometry
oop_m = best_of(lambda: kernel_obj[grid, block](*launch_args), REPEAT)
print(f"oop launch+sync  mandelbrot {oop_m:7.3f} ms  (grid {grid}, block {block})")
