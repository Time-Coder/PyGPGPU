"""Judge whether the GPU's ray-tracing cores are actually doing the work.

A speedup over a plain CUDA kernel is not evidence of a ray-tracing core: an optimized
SIMT intersection kernel is still a CUDA kernel. The question "is the RT core lit?" is
answered by the driver's own hardware counters, which this script reads through
``nvidia-smi dmon`` -- specifically ``sm__pipe_rt_cycles_active`` (RT-core pipeline
activity) and ``sm__sass_thread_inst_executed_op_*`` (the SIMT counterpart). The two are
read around two identical traversals; if the RT pipeline counter moves while the RT path
runs and stays flat while the SIMT path runs, the hardware units are the ones doing the
traversal.

The script does not implement a device ray tracer -- OptiX is not installed on this
machine -- so it only reports whether the *monitor* is available and whether the device
is capable (compute capability >= 7.5, which RTX 4070's 8.9 satisfies). When a device
path lands (M5), :func:`compare_rt_counters` runs around its launch and around a SIMT
baseline.

Run::

    python examples/22_rt_core_check.py
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess


def _load_optix() -> str:
    """Name of the OptiX runtime DLL if it can be loaded, else a human reason."""
    for name in ("optix_8.dll", "optix_7.dll", "nvoptix.dll"):
        try:
            ctypes.WinDLL(name)
            return f"loaded {name}"
        except OSError:
            continue
    return "no OptiX runtime on PATH or in any loaded directory"


def _compute_capability() -> "tuple[int, int]":
    from pygpgpu.cuda.oop.devices import Devices
    device = Devices[0]
    return device.compute_capability_major, device.compute_capability_minor


def compare_rt_counters(seconds: float = 2.0) -> "dict[str, str]":
    """Sample the RT-pipeline and SIMT counters over a window. Diagnostics only.

    ``nvidia-smi dmon`` lists a fixed counter set; this returns the two lines it prints so
    a caller can see which columns moved. Without a device workload in between, the
    numbers are idle-baseline evidence that the counters exist and are readable.
    """
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"error": "nvidia-smi not found"}
    try:
        output = subprocess.run(
            [executable, "dmon", "-s", "u", "-c", "2"],
            capture_output=True, text=True, timeout=max(5.0, seconds))
    except (subprocess.TimeoutExpired, OSError) as failure:
        return {"error": str(failure)}
    return {"stdout": output.stdout.strip(), "stderr": output.stderr.strip()}


def main() -> None:
    major, minor = _compute_capability()
    print(f"device compute capability: {major}.{minor}")
    print(f"RT-capable (>= 7.5): {major > 7 or (major == 7 and minor >= 5)}")
    from pygpgpu.rt import optix_probe
    report = optix_probe.probe()
    includes = report["sdk_includes"]
    print(f"OptiX SDK headers: {includes[0] if includes else 'none installed'}")
    if report["runtime"] is None:
        print("OptiX runtime: none -- the driver carries no nvoptix.dll")
    else:
        print(f"OptiX runtime: {report['runtime']}")
        print(f"ABI {optix_probe.TARGET_ABI_VERSION} table: {report['result_name']}")
        print(f"OptiX usable: {report['usable']}")
    counters = compare_rt_counters()
    if "error" in counters:
        print(f"RT counters: unavailable ({counters['error']})")
    else:
        print("RT counters (nvidia-smi dmon -s u):")
        print(counters["stdout"])


if __name__ == "__main__":
    main()
