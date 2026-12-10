"""One-off probe: how much of a driver call's cost is the wrapper's own python.

Times the same calls two ways -- the raw ctypes function and the `Func`
wrapper -- so the wrapper's share is measured rather than guessed. This is
what motivated caching the bound entry point on the `Func` instance (see
`pygpgpu/cuda/driver/cuda.py`). Run with D:/Python/312/python.exe from
benchmarks/compare. Standalone.
"""
import sys
import time
from ctypes import POINTER as c_POINTER, c_void_p as c_c_void_p
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pygpgpu import config  # noqa: E402

config.print_info = False

from pygpgpu.cuda.driver import CUDA, CUInfo  # noqa: E402
from pygpgpu.cuda.oop import devices as _devices_mod  # noqa: E402

# Make sure the runtime is up and a context exists to bind.
device = _devices_mod.Devices.device("0")
context = device.default_context
context.make_current()
stream = context.get_sync_stream()


def best_of_us(call, repeat: int = 10000) -> float:
    times = []
    for _ in range(5):
        started = time.perf_counter()
        for _ in range(repeat):
            call()
        times.append((time.perf_counter() - started) / repeat * 1e6)
    return min(times)


def report(label: str, raw: object, wrapper: object) -> None:
    raw_us = best_of_us(raw)
    wrapper_us = best_of_us(wrapper)
    print(f"raw {label:24s} {raw_us:7.2f} us")
    print(f"Func {label:23s} {wrapper_us:7.2f} us")
    print(f"wrapper overhead {label:19s} {wrapper_us - raw_us:7.2f} us")


report("cuStreamQuery",
       lambda: CUInfo.func_signatures["cuStreamQuery"]["dll_func"](stream.id),
       lambda: CUDA.cuStreamQuery(stream.id))
report("cuStreamSynchronize",
       lambda: CUInfo.func_signatures["cuStreamSynchronize"]["dll_func"](stream.id),
       lambda: CUDA.cuStreamSynchronize(stream.id))

ctx_arg = c_POINTER(c_c_void_p)(c_c_void_p())
report("cuCtxGetCurrent",
       lambda: CUInfo.func_signatures["cuCtxGetCurrent"]["dll_func"](ctx_arg),
       lambda: CUDA.cuCtxGetCurrent(ctx_arg))
