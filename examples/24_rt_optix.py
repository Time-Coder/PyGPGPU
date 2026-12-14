"""Ray tracing on the RTX cores through OptiX, end to end.

The `trace` builtin in a `@kernel` body runs a linear loop over the scene's triangles today:
correct, and slow on a large mesh. This script uses the OptiX pipeline directly instead --
the same device program shape a future `trace` backend will generate -- and shows the pieces
a caller needs:

1. write a raygen program (your kernel body) and a closest-hit program that fills the payload;
2. compile them to OptiX IR with `nvcc --optix-ir`;
3. build the pipeline and the scene's acceleration structure (the native half);
4. launch and read the result out of the parameter block.

Run it::

    python examples/24_rt_optix.py

It prints a small image's worth of rays and the per-ray distances, and the acceleration
structure's size, which is what the RT cores traverse.
"""
from __future__ import annotations

import ctypes

import numpy as np

from pygpgpu.cuda.driver import CUDA
from pygpgpu.cuda.oop.devices import Devices
from pygpgpu.rt import optix_native, optix_probe
from pygpgpu.rt.optix_codegen import launch_params_struct
from pygpgpu.rt.optix_tracer import OptixTracer

#: The kernel body the raygen carries: trace one ray per work item and write the distance.
#: `optixGetLaunchIndex().x` is the work item, which is where a `@kernel` body's magic loop
#: position comes from once this becomes a backend.
PROGRAM = """
#include <optix.h>

struct Params
{
    OptixTraversableHandle handle;
    float* distances;
};

__constant__ Params params;

extern "C" __global__ void __raygen__main()
{
    const unsigned int index = optixGetLaunchIndex().x;
    const float3 origin = make_float3(params.origins[index * 3 + 0],
                                      params.origins[index * 3 + 1],
                                      params.origins[index * 3 + 2]);
    const float3 direction = make_float3(0.0f, 0.0f, -1.0f);
    unsigned int distance = __float_as_uint(1e30f);
    optixTrace(params.handle, origin, direction, 1e-3f, 1e30f, 0.0f,
               OptixVisibilityMask(0xFF), OPTIX_RAY_FLAG_NONE, 0, 1, 0, distance);
    params.distances[index] = __uint_as_float(distance);
}

extern "C" __global__ void __closesthit__main()
{
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
}
"""


def _current_context() -> int:
    context = Devices[0].default_context
    context.make_current()
    return int(context.id.value)


def _alloc(nbytes: int) -> int:
    slot = ctypes.c_uint64(0)
    CUDA.cuMemAlloc_v2(ctypes.byref(slot), nbytes)
    return int(slot.value)


def _upload(address: int, values: np.ndarray) -> None:
    data = np.ascontiguousarray(values)
    CUDA.cuMemcpyHtoD_v2(ctypes.c_uint64(address), ctypes.c_void_p(data.ctypes.data),
                         data.nbytes)


def main() -> None:
    if not optix_probe.sdk_include_dirs():
        print("no OptiX SDK installed; see docs/rt-progress.md for the install steps")
        return
    report = optix_probe.probe()
    print(f"OptiX runtime:   {report['runtime']}")
    print(f"ABI table:       {report['result_name']}")
    buildable, reason = optix_native.is_buildable()
    if not buildable:
        print(f"cannot build the native half: {reason}")
        return

    # A small scene: a grid of cubes, each a 12-triangle mesh.
    cube_vertices = np.array([
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
    ], np.float32)
    faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 5, 4], [0, 1, 5],
        [3, 6, 2], [3, 7, 6], [0, 7, 3], [0, 4, 7], [1, 6, 5], [1, 2, 6],
    ], np.uint32)

    blocks: list = []
    side = 8
    for index in range(side * side):
        offset = np.array([(index % side) - side / 2.0, (index // side) - side / 2.0, 0.0],
                          np.float32)
        blocks.append(cube_vertices[faces].reshape(-1, 3) + offset)
    triangles = np.ascontiguousarray(np.concatenate(blocks), dtype=np.float32)
    print(f"scene:           {len(triangles) // 3} triangles")

    rays = 64
    origins = np.zeros((rays, 3), np.float32)
    origins[:, 0] = np.linspace(-4.0, 4.0, rays)
    origins[:, 1] = 0.0
    origins[:, 2] = 6.0

    params_members = [
        "OptixTraversableHandle handle;",
        "const float* origins;",
        "float* distances;",
    ]
    source = PROGRAM.replace(
        "struct Params\n{\n    OptixTraversableHandle handle;\n    float* distances;\n};",
        launch_params_struct(params_members))

    tracer = OptixTracer(source, triangles, launch_params_size=(8 + 8 + 8),
                         device_context=_current_context())
    try:
        origin_buffer = _alloc(origins.nbytes)
        _upload(origin_buffer, origins)
        distance_buffer = _alloc(rays * 4)

        block = ctypes.create_string_buffer(24)
        ctypes.memmove(block, ctypes.byref(ctypes.c_uint64(tracer.traversable)), 8)
        ctypes.memmove(ctypes.addressof(block) + 8,
                       ctypes.byref(ctypes.c_uint64(origin_buffer)), 8)
        ctypes.memmove(ctypes.addressof(block) + 16,
                       ctypes.byref(ctypes.c_uint64(distance_buffer)), 8)
        tracer.launch(block.raw, width=rays)

        distances = np.zeros(rays, np.float32)
        CUDA.cuMemcpyDtoH_v2(ctypes.c_void_p(distances.ctypes.data),
                             ctypes.c_uint64(distance_buffer), distances.nbytes)
    finally:
        tracer.release()

    hits = int(np.count_nonzero(distances < 1e29))
    print(f"rays:            {rays}")
    print(f"hits:            {hits}")
    print(f"first distances: {distances[:8].round(3).tolist()}")


if __name__ == "__main__":
    main()
