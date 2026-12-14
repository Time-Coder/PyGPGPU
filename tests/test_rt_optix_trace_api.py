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
