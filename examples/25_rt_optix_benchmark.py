"""The linear traversal against the OptiX one, on the same scene.

``examples/23_rt_performance.py`` measures the `trace` builtin, which loops over every
triangle. This compares it with the RT cores on the same geometry, so the cost of not
having an acceleration structure is a number rather than an assumption.

Run it::

    python examples/25_rt_optix_benchmark.py
"""
from __future__ import annotations

import ctypes
import time

import numpy as np

from pygpgpu import float3, kernel, rt, trace
from pygpgpu.cuda.driver import CUDA
from pygpgpu.cuda.oop.devices import Devices
from pygpgpu.rt import optix_native, optix_probe
from pygpgpu.rt.optix_codegen import launch_params_struct
from pygpgpu.rt.optix_tracer import OptixTracer

PROGRAM = """
#include <optix.h>

struct Params
{
    OptixTraversableHandle handle;
    const float* origins;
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


@kernel
def linear(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = h.t if h else -1.0


def _scene(blocks: int) -> "tuple[rt.Scene, np.ndarray]":
    vertices, indices = rt.samples.cube()
    cube = rt.Triangles(vertices, indices)
    side = int(np.ceil(np.sqrt(blocks)))
    instances = []
    for index in range(blocks):
        move = np.eye(4, dtype=np.float32)
        move[0, 3] = (index % side) - side / 2.0
        move[1, 3] = (index // side) - side / 2.0
        instances.append(rt.Instance(cube, transform=move, id=index))
    scene = rt.Scene(instances)
    triangles = np.concatenate([
        (np.asarray(vertices)[np.asarray(indices)] @ np.asarray(instance.transform)[:3, :3].T
         + np.asarray(instance.transform)[:3, 3])
        for instance in instances
    ]).astype(np.float32)
    return scene, triangles


def main() -> None:
    if not optix_probe.sdk_include_dirs() or not optix_native.is_buildable()[0]:
        print("OptiX is not available here")
        return
    blocks = 64
    rays = 200_000
    scene, triangles_world = _scene(blocks)
    print(f"triangles: {len(triangles_world) // 3}")

    generator = np.random.default_rng(0)
    origins = np.zeros(rays, dtype=float3)
    directions = np.zeros(rays, dtype=float3)
    for index in range(rays):
        origins[index] = float3(float(generator.uniform(-5, 5)),
                                float(generator.uniform(-5, 5)), 6.0)
        directions[index] = float3(0.0, 0.0, -1.0)

    out = np.zeros(rays, np.float32)
    linear["cuda"](out, scene, origins, directions)
    start = time.perf_counter()
    linear["cuda"](out, scene, origins, directions)
    linear_seconds = time.perf_counter() - start
    print(f"linear traversal: {linear_seconds * 1000:7.1f} ms  "
          f"{rays / linear_seconds / 1e6:.2f} Mray/s")

    context = Devices[0].default_context
    context.make_current()
    source = PROGRAM.replace(
        "struct Params\n{\n    OptixTraversableHandle handle;\n    const float* origins;\n"
        "    float* distances;\n};",
        launch_params_struct(["OptixTraversableHandle handle;",
                              "const float* origins;", "float* distances;"]))
    tracer = OptixTracer(source, triangles_world, launch_params_size=24,
                         device_context=int(context.id.value))
    try:
        origins_flat = np.ascontiguousarray(
            np.stack([np.asarray([o.x, o.y, o.z], np.float32) for o in origins]))
        origin_slot = ctypes.c_uint64(0)
        CUDA.cuMemAlloc_v2(ctypes.byref(origin_slot), origins_flat.nbytes)
        CUDA.cuMemcpyHtoD_v2(origin_slot, ctypes.c_void_p(origins_flat.ctypes.data),
                             origins_flat.nbytes)
        distance_slot = ctypes.c_uint64(0)
        CUDA.cuMemAlloc_v2(ctypes.byref(distance_slot), rays * 4)

        block = ctypes.create_string_buffer(24)
        ctypes.memmove(block, ctypes.byref(ctypes.c_uint64(tracer.traversable)), 8)
        ctypes.memmove(ctypes.addressof(block) + 8, ctypes.byref(origin_slot), 8)
        ctypes.memmove(ctypes.addressof(block) + 16, ctypes.byref(distance_slot), 8)
        tracer.launch(block.raw, width=rays)
        start = time.perf_counter()
        tracer.launch(block.raw, width=rays)
        optix_seconds = time.perf_counter() - start

        distances = np.zeros(rays, np.float32)
        CUDA.cuMemcpyDtoH_v2(ctypes.c_void_p(distances.ctypes.data), distance_slot,
                             distances.nbytes)
    finally:
        tracer.release()
    print(f"optix traversal:  {optix_seconds * 1000:7.1f} ms  "
          f"{rays / optix_seconds / 1e6:.2f} Mray/s")
    print(f"speedup:          {linear_seconds / optix_seconds:.1f}x")

    linear_hits = out >= 0.0
    optix_hits = distances < 1e29
    agreement = float(np.mean(linear_hits == optix_hits))
    print(f"hit agreement:    {agreement:.4f}")


if __name__ == "__main__":
    main()
