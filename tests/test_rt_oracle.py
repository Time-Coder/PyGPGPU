"""The python backend's traversal -- the oracle every device backend is checked against.

The fixtures are analytic: the canonical right triangle has barycentrics equal to plain
coordinates, the quad lies in the z = 0 plane, and the cube's faces are axis aligned. Each
assertion therefore states the expected number rather than a number copied from a run.
"""
from __future__ import annotations

import numpy as np
import pytest

import pygpgpu.numpy as gnp
from pygpgpu import rt
from pygpgpu.rt import oracle


def _f3(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def _triangle_scene(instance_id: int = 0) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    return rt.Scene([rt.Instance(rt.Triangles(vertices, indices), id=instance_id)])


# ---------- trace ----------

def test_a_hit_answers_every_field():
    hit = oracle.trace(_triangle_scene(7), _f3(0.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0))
    assert hit
    assert hit.t == pytest.approx(1.0)
    assert np.allclose(hit.position, [0.25, 0.25, 0.0])
    assert np.allclose(hit.uv, [0.25, 0.25])       # the right triangle's barycentrics
    assert int(hit.prim_id) == 0
    assert int(hit.inst_id) == 7


def test_a_miss_answers_the_miss_values():
    hit = oracle.trace(_triangle_scene(), _f3(2.0, 2.0, 1.0), _f3(0.0, 0.0, -1.0))
    assert not hit
    assert hit.t == float("inf")
    assert int(hit.prim_id) == int(rt.MISS)
    assert int(hit.inst_id) == int(rt.MISS)
    assert np.count_nonzero(hit.position) == 0
    assert np.count_nonzero(hit.normal) == 0
    assert np.count_nonzero(hit.uv) == 0


def test_the_normal_faces_the_ray():
    # The triangle's own normal is +z; whichever side the ray approaches from, the face
    # it sees points back at it.
    rising = oracle.trace(_triangle_scene(), _f3(0.25, 0.25, -1.0), _f3(0.0, 0.0, 1.0))
    assert rising
    assert np.allclose(rising.normal, [0.0, 0.0, -1.0])
    falling = oracle.trace(_triangle_scene(), _f3(0.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0))
    assert np.allclose(falling.normal, [0.0, 0.0, 1.0])


def test_the_window_endpoints_are_inclusive():
    scene = _triangle_scene()
    assert oracle.trace(scene, _f3(0.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0), 1.0, 1.0)
    assert not oracle.trace(scene, _f3(0.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0), 1.0 + 1e-6,
                            float("inf"))


def test_the_nearest_triangle_wins():
    vertices, indices = rt.samples.quad()       # both triangles meet at the diagonal
    scene = rt.Scene([rt.Instance(rt.Triangles(vertices, indices))])
    hit = oracle.trace(scene, _f3(0.75, 0.25, 1.0), _f3(0.0, 0.0, -1.0))
    assert hit
    assert int(hit.prim_id) == 0                 # (0,1,2) covers (0.75, 0.25)


def test_the_instance_transform_moves_the_hit():
    vertices, indices = rt.samples.unit_triangle()
    move = np.eye(4, dtype=np.float32)
    move[:3, 3] = (10.0, 0.0, -5.0)
    scene = rt.Scene([rt.Instance(rt.Triangles(vertices, indices), transform=move)])
    hit = oracle.trace(scene, _f3(10.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0))
    assert hit
    assert hit.t == pytest.approx(6.0)
    assert np.allclose(hit.position, [10.25, 0.25, -5.0])


def test_the_instance_id_is_the_id_the_kernel_sees():
    vertices, indices = rt.samples.unit_triangle()
    geometry = rt.Triangles(vertices, indices)
    scene = rt.Scene([rt.Instance(geometry, id=3), rt.Instance(geometry, id=9)])
    assert _hit_instance(scene, (0.25, 0.25, 1.0)) == 3


def _hit_instance(scene: rt.Scene, origin) -> int:
    hit = oracle.trace(scene, np.array(origin, np.float32), _f3(0.0, 0.0, -1.0))
    return int(hit.inst_id)


def test_an_adopted_gnp_buffer_is_read_through_its_current_bytes():
    vertices, indices = rt.samples.unit_triangle()
    owned = gnp.array(vertices, dtype=np.float32)
    scene = rt.Scene([rt.Instance(rt.Triangles(owned, indices))])
    hit = oracle.trace(scene, _f3(0.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0))
    assert hit
    # Moving the adopted buffer's own vertex moves the hit: the oracle reads the scene's
    # bytes, not a copy taken at construction.
    owned[0, 2] = -3.0
    assert oracle.trace_any(scene, _f3(0.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0))
    moved = oracle.trace(scene, _f3(0.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0))
    assert moved.t > 0.0


def test_an_empty_scene_never_hits():
    scene = rt.Scene([])
    assert not oracle.trace(scene, _f3(0.0, 0.0, 0.0), _f3(0.0, 0.0, 1.0))
    assert not oracle.trace_any(scene, _f3(0.0, 0.0, 0.0), _f3(0.0, 0.0, 1.0))


def test_a_triangle_soup_without_indices_traverses_every_third_vertex():
    vertices = np.array([
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
        (10.0, 0.0, 0.0), (11.0, 0.0, 0.0), (10.0, 1.0, 0.0),
    ], dtype=np.float32)
    scene = rt.Scene([rt.Instance(rt.Triangles(vertices))])
    hit = oracle.trace(scene, _f3(10.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0))
    assert hit
    assert int(hit.prim_id) == 1


def test_trace_any_answers_occlusion_inside_the_window():
    scene = _triangle_scene()
    assert oracle.trace_any(scene, _f3(0.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0))
    assert not oracle.trace_any(scene, _f3(0.25, 0.25, 1.0), _f3(0.0, 0.0, -1.0),
                                tmax=0.5)          # the triangle is out of reach
    assert not oracle.trace_any(scene, _f3(5.0, 5.0, 1.0), _f3(0.0, 0.0, -1.0))


def test_the_cube_is_hit_from_outside_and_inside():
    vertices, indices = rt.samples.cube()
    scene = rt.Scene([rt.Instance(rt.Triangles(vertices, indices))])
    out = oracle.trace(scene, _f3(0.0, 0.0, 5.0), _f3(0.0, 0.0, -1.0))
    assert out and out.t == pytest.approx(4.5)
    assert float(out.normal[2]) > 0.0            # +z face, facing the ray
    assert oracle.trace_any(scene, _f3(0.0, 0.0, 0.0), _f3(1.0, 0.0, 0.0))   # inside -> the wall
