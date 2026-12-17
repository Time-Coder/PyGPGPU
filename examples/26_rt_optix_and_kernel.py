"""Trace many rays through a scene on the RT cores with a ``@kernel`` body.

``scene_trace`` below is a ``@kernel`` whose body calls ``trace``. On CUDA with OptiX
usable the compiler lowers the body to an OptiX raygen program and its ``trace`` calls run
on the RT cores through ``optixTrace``; without OptiX (or on a backend without a raygen
lowering) the same kernel falls back to the linear device traversal, whose cost is linear
in the triangle count. The call site and the ``Hit`` fields are identical either way.

Run it::

    python examples/26_rt_optix_and_kernel.py
"""
from __future__ import annotations

import time

import numpy as np

from pygpgpu import float3, kernel, rt, trace


@kernel
def scene_trace(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = h.t if h else -1.0


def _scene(blocks: int) -> rt.Scene:
    vertices, indices = rt.samples.cube()
    cube = rt.Triangles(vertices, indices)
    side = int(np.ceil(np.sqrt(blocks)))
    instances = []
    for index in range(blocks):
        move = np.eye(4, dtype=np.float32)
        move[0, 3] = (index % side) - side / 2.0
        move[1, 3] = (index // side) - side / 2.0
        instances.append(rt.Instance(cube, transform=move, id=index))
    return rt.Scene(instances)


def main() -> None:
    scene = _scene(64)
    rays = 20_000
    generator = np.random.default_rng(0)
    origins_flat = np.stack([
        generator.uniform(-5, 5, rays),
        generator.uniform(-5, 5, rays),
        np.full(rays, 6.0),
    ], axis=1).astype(np.float32)
    directions_flat = np.tile(np.array([[0.0, 0.0, -1.0]], np.float32), (rays, 1))

    origins = np.zeros(rays, dtype=float3)
    directions = np.zeros(rays, dtype=float3)
    for index in range(rays):
        origins[index] = float3(*origins_flat[index])
        directions[index] = float3(*directions_flat[index])

    out = np.zeros(rays, np.float32)
    scene_trace["cuda"](out, scene, origins, directions)          # compile, then time
    start = time.perf_counter()
    scene_trace["cuda"](out, scene, origins, directions)
    kernel_seconds = time.perf_counter() - start
    hits = int(np.count_nonzero(out >= 0.0))
    print(f"@kernel trace: {kernel_seconds * 1000:7.1f} ms  "
          f"{rays / kernel_seconds / 1e6:6.2f} Mray/s  hits={hits}/{rays}")


if __name__ == "__main__":
    main()
