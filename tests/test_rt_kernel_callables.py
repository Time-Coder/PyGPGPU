"""OptiX continuation callables: tracing Python helpers promoted without a decorator."""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import optix_tracer

F3 = float3


def _scene() -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    return rt.Scene([rt.Instance(rt.Triangles(vertices, indices), id=3)])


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


def pure_scale(value: float) -> float:
    return value * 2.0 + 1.0


@kernel
def with_pure_helper(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = pure_scale(h.t if h else -1.0)


def helper_trace(scene, origin, direction):
    h = trace(scene, origin, direction)
    return h.t if h else -1.0


@kernel
def with_tracing_helper(out, scene, origins, directions):
    for i in range(out.shape[0]):
        out[i] = helper_trace(scene, origins[i], directions[i])


def helper_bias(scene, origin, direction, bias):
    h = trace(scene, origin, direction)
    return (h.t if h else -1.0) + bias


@kernel
def with_specializations(out, scene, origins, directions):
    for i in range(out.shape[0]):
        out[i, 0] = helper_bias(scene, origins[i], directions[i], 1.0)
        out[i, 1] = helper_bias(scene, origins[i], directions[i], 2)
        out[i, 2] = helper_bias(scene, origins[i], directions[i], np.float32(3.0))


def inner_trace(scene, origin, direction):
    h = trace(scene, origin, direction)
    return h.t if h else -1.0


def outer_trace(scene, origin, direction):
    return inner_trace(scene, origin, direction) * 2.0


@kernel
def with_nested_helper(out, scene, origins, directions):
    for i in range(out.shape[0]):
        out[i] = outer_trace(scene, origins[i], directions[i])


def tail_trace(scene, origin, direction, n):
    if n <= 0:
        h = trace(scene, origin, direction)
        return h.t if h else -1.0
    return tail_trace(scene, origin, direction, n - 1)


@kernel
def with_recursive_helper(out, scene, origins, directions, n):
    for i in range(out.shape[0]):
        out[i] = tail_trace(scene, origins[i], directions[i], n)


def _origins() -> np.ndarray:
    return _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))


def _directions() -> np.ndarray:
    return _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))


def test_a_pure_helper_stays_an_ordinary_device_function():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    out = np.zeros(2, np.float32)
    with_pure_helper["python"](out, _scene(), _origins(), _directions())
    assert out.tolist() == pytest.approx([3.0, -1.0])
    out[:] = 0.0
    with_pure_helper["cuda"](out, _scene(), _origins(), _directions())
    assert out.tolist() == pytest.approx([3.0, -1.0])
    if _optix_ready():
        meta = _meta(with_pure_helper)
        assert meta["optix_enabled"] is True
        assert meta["optix_callables"] == []
        assert "__continuation_callable__" not in meta["optix_source"]


def test_a_tracing_helper_is_promoted_to_a_callable():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    out = np.zeros(2, np.float32)
    with_tracing_helper["python"](out, _scene(), _origins(), _directions())
    assert out.tolist() == pytest.approx([1.0, -1.0])
    out[:] = 0.0
    with_tracing_helper["cuda"](out, _scene(), _origins(), _directions())
    assert out.tolist() == pytest.approx([1.0, -1.0])
    if _optix_ready():
        meta = _meta(with_tracing_helper)
        assert meta["optix_enabled"] is True
        assert len(meta["optix_callables"]) == 1
        assert meta["optix_callables"][0].startswith("__continuation_callable__")
        assert "optixContinuationCall<" in meta["optix_source"]


def test_multiple_helper_specializations_get_distinct_slots():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    out = np.zeros((2, 3), np.float32)
    with_specializations["python"](out, _scene(), _origins(), _directions())
    expected = np.array([[2.0, 3.0, 4.0], [0.0, 1.0, 2.0]], dtype=np.float32)
    assert np.allclose(out, expected)
    out[:] = 0.0
    with_specializations["cuda"](out, _scene(), _origins(), _directions())
    assert np.allclose(out, expected)
    if _optix_ready():
        meta = _meta(with_specializations)
        assert meta["optix_enabled"] is True
        # float and int are two monomorphized specializations and slots; the two
        # float-typed call sites share one callable specialization.
        assert len(meta["optix_callables"]) == 2
        assert len(set(meta["optix_callables"])) == 2
        source = meta["optix_source"]
        assert "optixContinuationCall<float>(0" in source
        assert "optixContinuationCall<float>(1" in source


def test_a_helper_calling_another_tracing_helper_is_transitively_promoted():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    out = np.zeros(2, np.float32)
    with_nested_helper["python"](out, _scene(), _origins(), _directions())
    assert out.tolist() == pytest.approx([2.0, -2.0])
    out[:] = 0.0
    with_nested_helper["cuda"](out, _scene(), _origins(), _directions())
    assert out.tolist() == pytest.approx([2.0, -2.0])
    if _optix_ready():
        meta = _meta(with_nested_helper)
        assert meta["optix_enabled"] is True
        assert len(meta["optix_callables"]) == 2


def test_a_tail_recursive_tracing_helper_stays_a_callable():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    out = np.zeros(2, np.float32)
    with_recursive_helper["python"](out, _scene(), _origins(), _directions(), 3)
    assert out.tolist() == pytest.approx([1.0, -1.0])
    out[:] = 0.0
    with_recursive_helper["cuda"](out, _scene(), _origins(), _directions(), 3)
    assert out.tolist() == pytest.approx([1.0, -1.0])
    if _optix_ready():
        assert _meta(with_recursive_helper)["optix_enabled"] is True
