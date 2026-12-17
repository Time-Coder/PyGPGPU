"""Multiple ``rt.Scene`` parameters in one OptiX-traced kernel.

Each scene gets its own GAS, instance table, Params handle/vertex fields and SBT
hitgroup record (with its own closest-hit program). The cache key covers every scene's
revision, and a change to one scene rebuilds its acceleration structure.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import oracle, optix_tracer

F3 = float3


def _triangle_scene(offset_x: float = 0.0, instance_id: int = 3) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    move = np.eye(4, dtype=np.float32)
    move[0, 3] = offset_x
    return rt.Scene([rt.Instance(rt.Triangles(vertices, indices), transform=move,
                                 id=instance_id)])


def _rays(*points: "tuple[float, float, float]") -> np.ndarray:
    values = np.zeros(len(points), dtype=F3)
    for index, point in enumerate(points):
        values[index] = F3(*point)
    return values


def _optix_ready() -> bool:
    usable, _reason = optix_tracer.available()
    return bool(usable and _probe_backend("cuda"))


def _meta(kernel_object: object) -> dict:
    entries = list(getattr(kernel_object, "_cache").values())
    assert entries
    return entries[0][8]


@kernel
def trace_two(out, scene_a, scene_b, origins, directions):
    for i in range(out.shape[0]):
        ha = trace(scene_a, origins[i], directions[i])
        hb = scene_b.trace(origins[i], directions[i])
        out[i, 0] = ha.t if ha else -1.0
        out[i, 1] = hb.t if hb else -1.0
        out[i, 2] = float(ha.inst_id) if ha else -1.0
        out[i, 3] = float(hb.inst_id) if hb else -1.0
        out[i, 4] = ha.normal[2] if ha else 0.0
        out[i, 5] = hb.normal[2] if hb else 0.0


@kernel
def trace_two_swapped(out, scene_b, scene_a, origins, directions):
    for i in range(out.shape[0]):
        ha = trace(scene_b, origins[i], directions[i])
        hb = trace(scene_a, origins[i], directions[i])
        out[i] = (ha.t if ha else -1.0) + (hb.t if hb else -1.0)


def _expected(scene_a: rt.Scene, scene_b: rt.Scene) -> np.ndarray:
    origins = np.array([[0.25, 0.25, 1.0], [1.25, 0.25, 1.0], [5.0, 5.0, 1.0]],
                       dtype=np.float32)
    directions = np.array([[0.0, 0.0, -1.0]] * 3, dtype=np.float32)
    rows = []
    for origin, direction in zip(origins, directions):
        ha = oracle.trace(scene_a, origin, direction)
        hb = oracle.trace(scene_b, origin, direction)
        rows.append([
            ha.t if ha else -1.0, hb.t if hb else -1.0,
            float(ha.inst_id) if ha else -1.0, float(hb.inst_id) if hb else -1.0,
            ha.normal[2] if ha else 0.0, hb.normal[2] if hb else 0.0,
        ])
    return np.array(rows, dtype=np.float32)


def test_two_scenes_trace_together_on_the_python_backend():
    scene_a = _triangle_scene(0.0, instance_id=3)
    scene_b = _triangle_scene(1.0, instance_id=9)
    origins = _rays((0.25, 0.25, 1.0), (1.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros((3, 6), np.float32)
    trace_two["python"](out, scene_a, scene_b, origins, directions)
    assert np.allclose(out, _expected(scene_a, scene_b))
    swapped = np.zeros(3, np.float32)
    trace_two_swapped["python"](swapped, scene_b, scene_a, origins, directions)
    expected = _expected(scene_a, scene_b)
    assert np.allclose(swapped, [row[1] + row[0] for row in expected.tolist()])


def test_two_scenes_trace_together_on_optix_and_a_swap_uses_each_scene():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    scene_a = _triangle_scene(0.0, instance_id=3)
    scene_b = _triangle_scene(1.0, instance_id=9)
    origins = _rays((0.25, 0.25, 1.0), (1.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros((3, 6), np.float32)
    trace_two["cuda"](out, scene_a, scene_b, origins, directions)
    expected = _expected(scene_a, scene_b)
    assert np.allclose(out, expected)
    if _optix_ready():
        meta = _meta(trace_two)
        assert meta["optix_enabled"] is True
        assert meta["optix_scene_count"] == 2
        assert meta["optix_reason"] == ""
        source = meta["optix_source"]
        assert "_pygpgpu_handle_1" in source
        assert "__closesthit__scene1" in source
    swapped = np.zeros(3, np.float32)
    trace_two_swapped["cuda"](swapped, scene_b, scene_a, origins, directions)
    assert np.allclose(swapped, [row[1] + row[0] for row in expected.tolist()])
    if _optix_ready():
        assert _meta(trace_two_swapped)["optix_enabled"] is True


def test_changing_only_the_second_scene_rebuilds_the_optix_entry():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    scene_a = _triangle_scene(0.0, instance_id=3)
    scene_b = _triangle_scene(1.0, instance_id=9)
    origins = _rays((0.25, 0.25, 1.0), (1.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros((3, 6), np.float32)
    trace_two["cuda"](out, scene_a, scene_b, origins, directions)
    assert out[1, 1] == pytest.approx(1.0)

    move = np.eye(4, dtype=np.float32)
    move[0, 3] = 2.0
    scene_b.instances[0].transform = move
    out2 = np.zeros((3, 6), np.float32)
    trace_two["cuda"](out2, scene_a, scene_b, origins, directions)
    expected = _expected(scene_a, scene_b)
    assert np.allclose(out2, expected)
    assert out2[1, 1] == -1.0
    assert out2[0, 0] == pytest.approx(1.0)
    if _optix_ready():
        assert _meta(trace_two)["optix_enabled"] is True
