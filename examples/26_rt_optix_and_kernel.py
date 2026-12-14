"""Trace many rays through a scene on the RT cores with a ``@kernel`` body.

Two spellings reach the RT cores, and the difference between them is the point of this
example:

* ``scene_trace`` below is a ``@kernel``: the `trace` builtin walks the scene's triangles
  inside the work item. It runs on every backend (CUDA, HIP, OpenCL, Metal) and needs no
  OptiX, and its cost is linear in the triangle count.
* ``rt.trace_optix`` builds a BVH once and lets the RT cores traverse it. It is what a
  renderer's inner loop wants on a large scene, at the cost of depending on OptiX.

Both answer the same ``rt.Hit`` records, which is why the script prints them side by side.

Run it::

    python examples/26_rt_optix_and_kernel.py
"""
from __future__ import annotations

import time

import numpy as np

from pygpgpu import float3, kernel, rt, trace

from pygpgpu.rt import optix_trace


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
    flat = np.stack([
        np.stack([generator.uniform(-5, 5, rays),
                  generator.uniform(-5, 5, rays),
                  np.full(rays, 6.0)], axis=1).astype(np.float32),
        np.tile(np.array([[0.0, 0.0, -1.0]], np.float32), (rays, 1)),
    ], axis=1)
    origins_flat = flat[:, 0]
    directions_flat = flat[:, 1]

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
    print(f"@kernel trace:   {kernel_seconds * 1000:7.1f} ms  "
          f"{rays / kernel_seconds / 1e6:6.2f} Mray/s")

    usable, reason = optix_trace.available()
    if not usable:
        print(f"rt.trace_optix:  unavailable ({reason})")
        return
    records = optix_trace.trace_optix(scene, origins_flat, directions_flat)   # build once
    start = time.perf_counter()
    records = optix_trace.trace_optix(scene, origins_flat, directions_flat)
    optix_seconds = time.perf_counter() - start
    print(f"rt.trace_optix:  {optix_seconds * 1000:7.1f} ms  "
          f"{rays / optix_seconds / 1e6:6.2f} Mray/s")

    kernel_hits = out >= 0.0
    optix_hits = records["hit"] > 0.0
    print(f"hit agreement:   {float(np.mean(kernel_hits == optix_hits)):.4f}")


if __name__ == "__main__":
    main()
