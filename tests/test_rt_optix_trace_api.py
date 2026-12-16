"""``rt.trace_optix`` against ``rt.trace_linear``: the RT cores answer the same records.

The two traversals share nothing but the scene: one walks the triangles in the interpreter,
the other builds a BVH and lets OptiX traverse it. Agreement is therefore a real check of
the OptiX path, not two spellings of one implementation.

Skipped where OptiX is not installed; the linear half runs everywhere, so this file always
contributes something on a GPU-less runner.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import rt

_USABLE, _REASON = rt.optix_trace.available()
_needs_optix = pytest.mark.skipif(not _USABLE, reason=_REASON or "OptiX is not usable")


def _scene(*, instances: int = 1, instance_id: int = 3) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    geometry = rt.Triangles(vertices, indices)
    placed = []
    for index in range(instances):
        move = np.eye(4, dtype=np.float32)
        move[0, 3] = float(index)
        placed.append(rt.Instance(geometry, transform=move,
                                  id=instance_id + index))
    return rt.Scene(placed)


def _rays(*points: "tuple[float, float, float]") -> np.ndarray:
    return np.asarray(points, dtype=np.float32)


def test_the_linear_reference_answers_its_fields():
    scene = _scene()
    records = rt.trace_linear(scene, _rays((0.25, 0.25, 1.0)), _rays((0.0, 0.0, -1.0)))
    assert records.shape == (1,)
    assert float(records["t"][0]) == pytest.approx(1.0)
    assert int(records["prim_id"][0]) == 0
    assert int(records["inst_id"][0]) == 3


def test_the_linear_reference_answers_a_miss():
    scene = _scene()
    records = rt.trace_linear(scene, _rays((5.0, 5.0, 1.0)), _rays((0.0, 0.0, -1.0)))
    assert float(records["t"][0]) == float("inf")
    assert int(records["prim_id"][0]) == int(rt.MISS)
    assert int(records["inst_id"][0]) == int(rt.MISS)


def test_mismatched_ray_counts_are_refused():
    scene = _scene()
    with pytest.raises(ValueError, match="same count"):
        rt.trace_linear(scene, _rays((0.0, 0.0, 0.0)),
                        _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0)))


def test_an_empty_ray_list_answers_an_empty_records_array():
    records = rt.trace_linear(_scene(), np.zeros((0, 3), np.float32),
                              np.zeros((0, 3), np.float32))
    assert records.shape == (0,)


@_needs_optix
def test_optix_agrees_with_the_linear_reference_on_one_triangle():
    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0), (0.75, 0.10, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0))

    optix = rt.optix_trace.trace_optix(scene, origins, directions)
    linear = rt.trace_linear(scene, origins, directions)
    assert np.array_equal(optix["t"], linear["t"])
    assert np.array_equal(optix["prim_id"], linear["prim_id"])
    assert np.array_equal(optix["inst_id"], linear["inst_id"])
    assert np.array_equal(optix["hit"], linear["hit"])


@_needs_optix
def test_optix_agrees_on_a_multi_instance_scene():
    # Two instances of one triangle, offset by one unit on x: the second is the only one a
    # ray at x = 1.25 reaches, which is what makes the instance mapping meaningful.
    scene = _scene(instances=2, instance_id=10)
    origins = _rays((0.25, 0.25, 1.0), (1.25, 0.25, 1.0), (3.25, 0.25, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0))

    optix = rt.optix_trace.trace_optix(scene, origins, directions)
    linear = rt.trace_linear(scene, origins, directions)
    assert np.array_equal(optix["t"], linear["t"])
    assert np.array_equal(optix["inst_id"], linear["inst_id"])
    assert int(optix["inst_id"][0]) == 10
    assert int(optix["inst_id"][1]) == 11
    assert int(optix["inst_id"][2]) == int(rt.MISS)


@_needs_optix
def test_optix_reports_the_hit_point_along_the_ray():
    scene = _scene()
    records = rt.optix_trace.trace_optix(scene, _rays((0.25, 0.25, 1.0)),
                                         _rays((0.0, 0.0, -1.0)))
    assert np.allclose(records["position"][0], [0.25, 0.25, 0.0], atol=1e-6)


@_needs_optix
def test_an_empty_ray_list_needs_no_pipeline():
    records = rt.optix_trace.trace_optix(_scene(), np.zeros((0, 3), np.float32),
                                         np.zeros((0, 3), np.float32))
    assert records.shape == (0,)


# The search window, which is what makes a batch a shadow-ray pass: the triangle sits at
# z = 0 and the ray starts at z = 1, so the one real hit is at t = 1.

def test_the_batch_apis_default_to_the_builtins_window():
    # Both batch tracers document the "same pair ``trace`` takes", so a drifted default would
    # answer a different hit set than a kernel body for the very same rays.
    import inspect

    from pygpgpu import trace as kernel_trace

    def window_of(callable_object) -> "tuple[float, float]":
        parameters = inspect.signature(callable_object).parameters
        return (parameters["tmin"].default, parameters["tmax"].default)

    reference = window_of(kernel_trace)
    assert reference == (1e-3, float("inf"))
    assert window_of(rt.trace_linear) == reference
    assert window_of(rt.optix_trace.trace_optix) == reference

def test_the_linear_reference_honours_a_short_tmax():
    scene = _scene()
    records = rt.trace_linear(scene, _rays((0.25, 0.25, 1.0)), _rays((0.0, 0.0, -1.0)),
                              tmax=0.5)
    assert float(records["hit"][0]) == 0.0
    assert int(records["prim_id"][0]) == int(rt.MISS)


def test_the_linear_reference_honours_a_near_tmin():
    scene = _scene()
    records = rt.trace_linear(scene, _rays((0.25, 0.25, 1.0)), _rays((0.0, 0.0, -1.0)),
                              tmin=1.5)
    assert float(records["hit"][0]) == 0.0


def test_the_linear_reference_keeps_a_hit_inside_the_window():
    scene = _scene()
    records = rt.trace_linear(scene, _rays((0.25, 0.25, 1.0)), _rays((0.0, 0.0, -1.0)),
                              tmin=0.5, tmax=2.0)
    assert float(records["hit"][0]) == 1.0
    assert float(records["t"][0]) == pytest.approx(1.0)


@_needs_optix
def test_optix_honours_a_short_tmax_exactly_as_the_reference_does():
    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (0.25, 0.25, 1.0), (0.25, 0.25, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0))

    # A batch is one window, so the three rows are three separate calls rather than one.
    for window in ({"tmax": 0.5}, {"tmin": 1.5}, {"tmin": 0.5, "tmax": 2.0}):
        optix = rt.optix_trace.trace_optix(scene, origins, directions, **window)
        linear = rt.trace_linear(scene, origins, directions, **window)
        assert np.array_equal(optix["hit"], linear["hit"])
        assert np.array_equal(optix["t"], linear["t"])
        assert np.array_equal(optix["prim_id"], linear["prim_id"])


@_needs_optix
def test_optix_answers_a_shadow_ray_occluded_beyond_the_light():
    # A shadow ray from the surface toward a light 0.5 away: the triangle is behind the
    # query point in the same direction, at t = 1, so a window ending at 0.5 is unoccluded.
    scene = _scene()
    records = rt.optix_trace.trace_optix(scene, _rays((0.25, 0.25, 1.0)),
                                         _rays((0.0, 0.0, -1.0)), tmax=0.5)
    assert float(records["hit"][0]) == 0.0
    assert int(records["inst_id"][0]) == int(rt.MISS)


@_needs_optix
def test_an_infinite_tmax_is_the_unbounded_spelling():
    scene = _scene()
    unbounded = rt.optix_trace.trace_optix(scene, _rays((0.25, 0.25, 1.0)),
                                           _rays((0.0, 0.0, -1.0)),
                                           tmax=float("inf"))
    assert float(unbounded["hit"][0]) == 1.0
    assert float(unbounded["t"][0]) == pytest.approx(1.0)


@_needs_optix
def test_a_window_that_cannot_contain_anything_is_refused():
    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0))
    directions = _rays((0.0, 0.0, -1.0))
    with pytest.raises(ValueError, match="greater than tmin"):
        rt.optix_trace.trace_optix(scene, origins, directions, tmin=2.0, tmax=1.0)
    with pytest.raises(ValueError, match="must not be negative"):
        rt.optix_trace.trace_optix(scene, origins, directions, tmin=-1.0)


# The normal and the barycentrics are what a shading pass reads, so the two paths have to
# answer the same ones -- a record without them is unusable outside the demo.

@_needs_optix
def test_optix_reports_the_same_normal_and_barycentrics_as_the_reference():
    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (0.60, 0.20, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0))

    optix = rt.optix_trace.trace_optix(scene, origins, directions)
    linear = rt.trace_linear(scene, origins, directions)
    assert np.allclose(optix["normal"], linear["normal"], atol=1e-6)
    assert np.allclose(optix["uv"], linear["uv"], atol=1e-6)
    # The fixture's winding faces +z, and the rays travel -z, so nothing is flipped.
    assert np.allclose(optix["normal"][0], [0.0, 0.0, 1.0], atol=1e-6)
    assert np.allclose(optix["uv"][0], [0.25, 0.25], atol=1e-6)


@_needs_optix
def test_optix_face_forwards_the_normal_like_the_reference_does():
    # A ray from behind the triangle: the winding's normal still points +z, so both paths
    # have to flip it to face the ray.
    scene = _scene()
    optix = rt.optix_trace.trace_optix(scene, _rays((0.25, 0.25, -1.0)),
                                       _rays((0.0, 0.0, 1.0)))
    linear = rt.trace_linear(scene, _rays((0.25, 0.25, -1.0)), _rays((0.0, 0.0, 1.0)))
    assert np.allclose(optix["normal"][0], linear["normal"][0], atol=1e-6)
    assert np.allclose(optix["normal"][0], [0.0, 0.0, -1.0], atol=1e-6)


@_needs_optix
def test_a_miss_leaves_the_normal_and_the_barycentrics_zero():
    scene = _scene()
    records = rt.optix_trace.trace_optix(scene, _rays((5.0, 5.0, 1.0)),
                                         _rays((0.0, 0.0, -1.0)))
    assert np.allclose(records["normal"][0], 0.0)
    assert np.allclose(records["uv"][0], 0.0)


@_needs_optix
def test_the_normal_is_the_transformed_triangles_own():
    # The normal is computed on the device from the world-space corners the acceleration
    # structure was built on, so a rotated instance is the case that would expose a list the
    # transform never reached. A quarter turn about x puts the triangle in the y = 0 plane
    # with its winding's normal along +y, and a ray travelling -y sees its front.
    vertices, indices = rt.samples.unit_triangle()
    turn = np.array([[1.0, 0.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0, 0.0],
                     [0.0, -1.0, 0.0, 0.0],
                     [0.0, 0.0, 0.0, 1.0]], np.float32)
    scene = rt.Scene([rt.Instance(rt.Triangles(vertices, indices), transform=turn, id=1)])
    origins = _rays((0.25, 1.0, -0.25), (0.25, -1.0, -0.25))
    directions = _rays((0.0, -1.0, 0.0), (0.0, 1.0, 0.0))

    optix = rt.optix_trace.trace_optix(scene, origins, directions)
    linear = rt.trace_linear(scene, origins, directions)
    assert np.allclose(optix["normal"], linear["normal"], atol=1e-6)
    assert np.allclose(optix["uv"], linear["uv"], atol=1e-6)
    # From above the face is front-on (+y); from below it is flipped to face the ray (-y).
    assert np.allclose(optix["normal"][0], [0.0, 1.0, 0.0], atol=1e-6)
    assert np.allclose(optix["normal"][1], [0.0, -1.0, 0.0], atol=1e-6)
