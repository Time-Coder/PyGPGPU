"""Measure the device traversal: rays per second over a fixed scene.

Run it to see the cost of the linear loop, which is the baseline an acceleration structure
would have to beat:

    python examples/23_rt_performance.py
"""
from __future__ import annotations

import time

import numpy as np

from pygpgpu import float3, kernel, rt, trace


@kernel
def shoot(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = h.t if h else -1.0


def _scene(instances: int = 64) -> rt.Scene:
    vertices, indices = rt.samples.cube()
    cube = rt.Triangles(vertices, indices)
    placed = []
    side = int(np.ceil(np.sqrt(instances)))
    for index in range(instances):
        move = np.eye(4, dtype=np.float32)
        move[0, 3] = (index % side) - side / 2.0
        move[1, 3] = (index // side) - side / 2.0
        placed.append(rt.Instance(cube, transform=move, id=index))
    return rt.Scene(placed)


def main() -> None:
    scene = _scene()
    rays = 200_000
    origins = np.zeros(rays, dtype=float3)
    directions = np.zeros(rays, dtype=float3)
    generator = np.random.default_rng(0)
    for index in range(rays):
        origins[index] = float3(float(generator.uniform(-5, 5)), float(generator.uniform(-5, 5)), 6.0)
        directions[index] = float3(0.0, 0.0, -1.0)
    hits = np.zeros(rays, np.float32)
    shoot["cuda"](hits, scene, origins, directions)          # compile, then time a warm run
    start = time.perf_counter()
    shoot["cuda"](hits, scene, origins, directions)
    elapsed = time.perf_counter() - start
    triangles = len(scene) * 12
    print(f"triangles per ray: {triangles}")
    print(f"rays:              {rays}")
    print(f"elapsed:           {elapsed * 1000:.1f} ms")
    print(f"throughput:        {rays / elapsed / 1e6:.2f} Mray/s")
    print(f"hit rate:          {float(np.mean(hits >= 0.0)):.3f}")


if __name__ == "__main__":
    main()
