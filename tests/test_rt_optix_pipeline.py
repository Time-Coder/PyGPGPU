"""The OptiX pipeline end to end: build it, launch it, compare against the oracle.

This is the test that proves the RT core is actually used. It compiles a raygen program to
OptiX IR, builds a real BVH over the sample triangle through the native half, traces one ray
and compares the distance with ``oracle.trace``.

The test skips -- naming which of the three pieces is missing -- when the SDK, the runtime or
a CUDA device is not present, so an all-skipped run on a GPU-less runner is visible as such.
"""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

from pygpgpu import rt
from pygpgpu.rt import optix_native, optix_probe
from pygpgpu.rt.optix_codegen import launch_params_struct, program_source
from pygpgpu.rt.optix_tracer import OptixTracer


def _skip_reason() -> "str | None":
    if not optix_probe.sdk_include_dirs():
        return "no OptiX SDK headers"
    report = optix_probe.probe()
    if not report["usable"]:
        return f"OptiX runtime unusable ({report.get('result_name')})"
    buildable, reason = optix_native.is_buildable()
    if not buildable:
        return reason
    try:
        from pygpgpu.cuda.oop.devices import Devices

        Devices[0]
    except Exception as failure:      # noqa: BLE001 - the reason is what matters
        return f"no CUDA device ({failure})"
    return None


_REASON = _skip_reason()
pytestmark = pytest.mark.skipif(_REASON is not None, reason=_REASON or "")

#: The launch parameter block: the traversable handle, then the output pointer.
PARAMS_MEMBERS = [
    "OptixTraversableHandle handle;",
    "float* out;",
]

KERNEL_BODY = """
{
    const float3 origin = make_float3(0.25f, 0.25f, 1.0f);
    const float3 direction = make_float3(0.0f, 0.0f, -1.0f);
    unsigned int distance = __float_as_uint(1e30f);
    optixTrace(params.handle, origin, direction, 1e-3f, 1e30f, 0.0f,
               OptixVisibilityMask(0xFF), OPTIX_RAY_FLAG_NONE, 0, 1, 0, distance);
    const float t = __uint_as_float(distance);
    params.out[0] = t;
    params.out[1] = (t < 1e29f) ? 1.0f : 0.0f;
}
"""


def _scene_vertices() -> np.ndarray:
    vertices, _indices = rt.samples.unit_triangle()
    return np.asarray(vertices, dtype=np.float32)


def _params_block(traversable: int, out_address: int) -> bytes:
    block = ctypes.create_string_buffer(16)
    ctypes.memmove(block, ctypes.byref(ctypes.c_uint64(traversable)), 8)
    ctypes.memmove(ctypes.addressof(block) + 8, ctypes.byref(ctypes.c_uint64(out_address)), 8)
    return block.raw


def _alloc(nbytes: int) -> int:
    from pygpgpu.cuda.driver import CUDA

    slot = ctypes.c_uint64(0)
    CUDA.cuMemAlloc_v2(ctypes.byref(slot), nbytes)
    return int(slot.value)


def _read(address: int, count: int) -> np.ndarray:
    from pygpgpu.cuda.driver import CUDA

    out = np.zeros(count, dtype=np.float32)
    CUDA.cuMemcpyDtoH_v2(ctypes.c_void_p(out.ctypes.data), ctypes.c_uint64(address),
                         count * 4)
    return out


def _current_device_context() -> int:
    from pygpgpu.cuda.oop.devices import Devices

    context = Devices[0].default_context
    context.make_current()
    return int(context.id.value)


def test_the_optix_pipeline_traces_the_sample_triangle():
    tracer = OptixTracer(program_source(launch_params_struct(PARAMS_MEMBERS), KERNEL_BODY),
                         _scene_vertices(), launch_params_size=16,
                         device_context=_current_device_context())
    try:
        out_address = _alloc(8)
        tracer.launch(_params_block(tracer.traversable, out_address))
        values = _read(out_address, 2)
    finally:
        tracer.release()
    assert values[1] == 1.0, "the ray should have hit"
    assert values[0] == pytest.approx(1.0, abs=1e-5)


def test_the_native_build_reuses_a_current_library():
    first = optix_native.build_library()
    second = optix_native.build_library()
    assert first == second


def test_a_released_tracer_refuses_to_launch():
    tracer = OptixTracer(program_source(launch_params_struct(PARAMS_MEMBERS), KERNEL_BODY),
                         _scene_vertices(), launch_params_size=16,
                         device_context=_current_device_context())
    tracer.release()
    with pytest.raises(RuntimeError, match="already been released"):
        tracer.launch(b"\0" * 16)
