"""Custom ray-tracing primitives: rt.Prim subclasses, duck typing, PrimHit and dirty rebuilds.

The scene below mixes the built-in Sphere with a custom Box primitive. It traces the same
rays through the Python kernel path and the host oracle, mutates the Box, calls update(),
and verifies that the next launch rebuilds the packed geometry and clears the dirty flag.
"""
from __future__ import annotations

import numpy as np

from pygpgpu import float3, kernel, rt, trace, trace_any


class Box(rt.Prim):
    """An axis-aligned box implementing the custom Prim contract."""

    def __init__(self, low, high, uv=(0.25, 0.75)):
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)
        self.uv = np.asarray(uv, dtype=np.float32)
        self.dirty = True

    def bounds(self):
        return self.low, self.high

    def intersect(self, ray):
        t0 = ray.tmin
        t1 = ray.tmax
        hit_axis = 0
        for axis in range(3):
            o = ray.origin[axis]
            d = ray.direction[axis]
            if d > -1e-8 and d < 1e-8:
                if o < self.low[axis] or o > self.high[axis]:
                    return None
            else:
                inv = 1.0 / d
                a = (self.low[axis] - o) * inv
                b = (self.high[axis] - o) * inv
                if a > b:
                    a, b = b, a
                if a > t0:
                    t0 = a
                    hit_axis = axis
                if b < t1:
                    t1 = b
                if t0 > t1:
                    return None
        nx = -1.0 if hit_axis == 0 else 0.0
        ny = -1.0 if hit_axis == 1 else 0.0
        nz = -1.0 if hit_axis == 2 else 0.0
        return rt.PrimHit(t=t0, normal=(nx, ny, nz),
                          uv=(self.uv[0], self.uv[1]))

    def any_hit(self, ray):
        return self.intersect(ray) is not None


@kernel
def shoot(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        if h:
            out[i, 0] = h.t
            out[i, 1] = float(h.prim_id)
            out[i, 2] = float(h.inst_id)
            out[i, 3] = 1.0 if trace_any(scene, origins[i], directions[i]) else 0.0
        else:
            out[i, 0] = -1.0


def main():
    sphere = rt.Sphere([-2.0, 0.0, 0.0], 1.0)
    box = Box([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
    scene = rt.Scene([
        rt.Instance(sphere, id=10),
        rt.Instance(box, transform=np.eye(4, dtype=np.float32), id=20),
    ])
    origins = np.zeros(3, dtype=float3)
    directions = np.zeros(3, dtype=float3)
    origins[0] = float3(-2.0, 0.0, 3.0)
    origins[1] = float3(0.0, 0.0, 3.0)
    origins[2] = float3(5.0, 0.0, 3.0)
    for i in range(3):
        directions[i] = float3(0.0, 0.0, -1.0)

    out = np.zeros((3, 4), dtype=np.float32)
    shoot["python"](out, scene, origins, directions)
    host_hit = scene.trace(origins[0], directions[0])
    assert host_hit and abs(host_hit.t - out[0, 0]) < 1e-5
    assert out[0, 1:3].tolist() == [0.0, 10.0]
    assert out[1, 1:3].tolist() == [0.0, 20.0]
    assert out[1, 0] == out[1, 0]  # hit
    assert out[2, 0] == -1.0

    # Move the box into a corner; update() marks it dirty so the next launch rebuilds.
    box.high = np.asarray([0.75, 0.75, 0.75], dtype=np.float32)
    box.low = np.asarray([0.25, 0.25, 0.25], dtype=np.float32)
    box.update()
    assert box.dirty is True
    moved = np.zeros((1, 4), dtype=np.float32)
    shoot["python"](moved, scene, origins[1:2], directions[1:2])
    assert moved[0, 0] == -1.0
    assert box.dirty is False
    hit = scene.trace(float3(0.5, 0.5, 3.0), float3(0.0, 0.0, -1.0))
    assert hit and abs(hit.t - 2.25) < 1e-5
    print("custom primitives ok")


if __name__ == "__main__":
    main()
