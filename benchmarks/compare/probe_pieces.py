"""One-off probe: which of the launch path's own steps cost what.

Times make_current, _wait_ready, bind_entry_point, resolve_call_arguments and
one full Func call, so the wrapper rewrite can target the real shares. Run
with D:/Python/312/python.exe from benchmarks/compare. Standalone.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pygpgpu import config  # noqa: E402

config.print_info = False

from pygpgpu.cuda.oop import devices as _devices_mod  # noqa: E402
from pygpgpu.cuda.driver import CUDA, CUInfo  # noqa: E402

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


def phase_us(call, repeat: int = 2000) -> float:
    times = []
    for _ in range(5):
        started = time.perf_counter()
        for _ in range(repeat):
            call()
        times.append((time.perf_counter() - started) / repeat * 1e6)
    return min(times)


# The pieces a steady-state blocking launch runs, one call each.
print(f"Context.make_current          {phase_us(lambda: context.make_current()):7.2f} us")
print(f"get_sync_stream (main thread) {phase_us(lambda: context.get_sync_stream()):7.2f} us")
print(f"stream.sync (idle)            {phase_us(lambda: stream.sync()):7.2f} us")

# The Func.__call__ pieces.
from pygpgpu.cuda.driver.cuda import _wait_ready  # noqa: E402
from pygpgpu.driver_binding import bind_entry_point, resolve_call_arguments  # noqa: E402
from pygpgpu.cuda.driver.cuda import MetaCUDA  # noqa: E402

query = CUDA.cuStreamQuery
print(f"_wait_ready (event set)       {phase_us(lambda: _wait_ready()):7.2f} us")
print(f"bind_entry_point              {phase_us(lambda: bind_entry_point(MetaCUDA.dll(), 'cuStreamQuery', CUInfo.func_signatures['cuStreamQuery'])):7.2f} us")
print(f"resolve_call_arguments        {phase_us(lambda: resolve_call_arguments((stream.id,), {}, CUInfo.func_signatures['cuStreamQuery'])):7.2f} us")
print(f"one Func call (query)         {phase_us(lambda: query(stream.id)):7.2f} us")

# The arg-binding step in _process_arg: the dict chain for a plain float* param.
base_types = CUInfo.basic_types
print(f"3 dict-membership tests       {phase_us(lambda: ('float' in base_types) or ('float' in CUInfo.vec_types) or ('float' in CUInfo.basic_types)):7.2f} us")
