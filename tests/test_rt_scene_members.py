"""A renderer object can own an ``rt.Scene`` member and trace through it."""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt


class WrappedScene:
    def __init__(self, scene):
        self.rt_scene = scene

    def hit_distance(self, ray: rt.Ray) -> float:
        hit = self.rt_scene.trace(ray)
        return hit.t if hit else -1.0


@kernel
def measure(out, scene, ray):
    out[0] = scene.hit_distance(ray)


def test_nested_scene_member_traversal(backend, runner):
    if backend == "opencl":
        pytest.skip("OpenCL has no ray-tracing implementation")
    vertices, indices = rt.samples.unit_triangle()
    scene = WrappedScene(rt.Scene([rt.Instance(rt.Triangles(vertices, indices))]))
    out = np.zeros(1, np.float32)
    runner(measure, out, scene, rt.Ray(float3(0.25, 0.25, 1.0), float3(0.0, 0.0, -1.0)))
    assert out[0] == pytest.approx(1.0)
    runner(measure, out, scene, rt.Ray(float3(5.0, 5.0, 1.0), float3(0.0, 0.0, -1.0)))
    assert out[0] == pytest.approx(-1.0)
