"""A ``@kernel`` body whose ``trace`` calls run on the RT cores through OptiX.

The compilation lowers the body twice: the linear CUDA loop stays as the fallback, and an
OptiX raygen program is built when OptiX is usable. These tests pin the OptiX path's
answers field by field against the oracle, the shadow-ray window, the asynchronous
launch, and the named fallback when OptiX is unavailable.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import Future, float3, kernel, rt, trace, trace_any
from pygpgpu.rt import oracle, optix_tracer

F3 = float3

_OPTIX_USABLE, _OPTIX_REASON = optix_tracer.available()
if _OPTIX_USABLE:
    from pygpgpu.kernel.decorator import _probe_backend

    if _probe_backend("cuda") is None:
        _OPTIX_USABLE, _OPTIX_REASON = False, "no cuda device"
_needs_optix = pytest.mark.skipif(not _OPTIX_USABLE,
                                  reason=_OPTIX_REASON or "OptiX is not usable")


def _rays(*points: "tuple[float, float, float]") -> np.ndarray:
    values = np.zeros(len(points), dtype=F3)
    for index, point in enumerate(points):
        values[index] = F3(*point)
    return values


def _plain(rays: np.ndarray) -> np.ndarray:
    return np.stack([rays["x"], rays["y"], rays["z"]], axis=1).astype(np.float32)


def _directions(count: int) -> np.ndarray:
    return _rays(*[(0.0, 0.0, -1.0)] * count)


def _scene(*, instances: int = 1, instance_id: int = 3) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    geometry = rt.Triangles(vertices, indices)
    placed = []
    for index in range(instances):
        move = np.eye(4, dtype=np.float32)
        move[0, 3] = float(index)
        placed.append(rt.Instance(geometry, transform=move, id=instance_id + index))
    return rt.Scene(placed)


def _launch_meta(kernel_object: object) -> dict:
    entries = list(getattr(kernel_object, "_cache").values())
    assert entries, "the kernel should have compiled on the call"
    return entries[0][8]


@kernel
def record(out_t, out_ids, out_uv, out_normal, scene, origins, directions):
    for i in range(out_t.shape[0]):
        h = trace(scene, origins[i], directions[i])
        if h:
            out_t[i] = h.t
            out_ids[i, 0] = float(h.prim_id)
            out_ids[i, 1] = float(h.inst_id)
            out_uv[i, 0] = h.uv[0]
            out_uv[i, 1] = h.uv[1]
            out_normal[i, 0] = h.normal[0]
            out_normal[i, 1] = h.normal[1]
            out_normal[i, 2] = h.normal[2]
        else:
            out_t[i] = -1.0
            out_ids[i, 0] = -1.0
            out_ids[i, 1] = -1.0
            out_uv[i, 0] = 0.0
            out_uv[i, 1] = 0.0
            out_normal[i, 0] = 0.0
            out_normal[i, 1] = 0.0
            out_normal[i, 2] = 0.0


def _run_record(scene: rt.Scene, origins: np.ndarray,
                directions: np.ndarray) -> "tuple[np.ndarray, ...]":
    count = origins.shape[0]
    out_t = np.zeros(count, np.float32)
    out_ids = np.zeros((count, 2), np.float32)
    out_uv = np.zeros((count, 2), np.float32)
    out_normal = np.zeros((count, 3), np.float32)
    record["cuda"](out_t, out_ids, out_uv, out_normal, scene, origins, directions)
    return out_t, out_ids, out_uv, out_normal


@_needs_optix
def test_the_kernel_uses_optix_when_it_is_available():
    origins = _rays((0.25, 0.25, 1.0))
    out_t, out_ids, _uv, _normal = _run_record(_scene(), origins, _directions(1))
    meta = _launch_meta(record)
    assert meta["optix_enabled"] is True
    assert meta["optix_reason"] == ""
    source = meta["optix_source"]
    assert "__raygen__main" in source
    assert "__closesthit__main" in source
    assert "__miss__main" in source
    assert "optixTrace" in source
    assert out_t[0] == pytest.approx(1.0)
    assert out_ids[0].tolist() == [0.0, 3.0]


@_needs_optix
def test_every_record_field_agrees_with_the_oracle():
    scene = _scene(instances=1, instance_id=10)
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0), (0.75, 0.10, 1.0))
    directions = _directions(3)
    out_t, out_ids, out_uv, out_normal = _run_record(scene, origins, directions)
    origins_plain, directions_plain = _plain(origins), _plain(directions)
    for index in range(origins.shape[0]):
        hit = oracle.trace(scene, origins_plain[index], directions_plain[index])
        if not hit:
            assert out_t[index] == -1.0
            assert out_ids[index].tolist() == [-1.0, -1.0]
            assert not np.any(out_uv[index])
            assert not np.any(out_normal[index])
            continue
        assert out_t[index] == pytest.approx(hit.t, abs=1e-6)
        assert out_ids[index].tolist() == [float(hit.prim_id), float(hit.inst_id)]
        assert np.allclose(out_uv[index], hit.uv, atol=1e-6)
        assert np.allclose(out_normal[index], hit.normal, atol=1e-6)


@_needs_optix
def test_a_multi_instance_scene_reports_the_instance_it_hit():
    scene = _scene(instances=2, instance_id=10)
    origins = _rays((0.25, 0.25, 1.0), (1.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _directions(3)
    out_t, out_ids, out_uv, out_normal = _run_record(scene, origins, directions)
    origins_plain, directions_plain = _plain(origins), _plain(directions)
    hits = [oracle.trace(scene, origins_plain[i], directions_plain[i])
            for i in range(3)]
    assert out_t[0] == pytest.approx(hits[0].t, abs=1e-6)
    assert out_t[1] == pytest.approx(hits[1].t, abs=1e-6)
    assert out_t[2] == -1.0
    assert out_ids[0].tolist() == [0.0, 10.0]
    assert out_ids[1, 1] == 11.0
    assert out_ids[2].tolist() == [-1.0, -1.0]
    assert np.allclose(out_uv[0], hits[0].uv, atol=1e-6)
    assert np.allclose(out_uv[1], hits[1].uv, atol=1e-6)
    assert np.allclose(out_normal[0], hits[0].normal, atol=1e-6)
    assert np.allclose(out_normal[1], hits[1].normal, atol=1e-6)


@_needs_optix
def test_a_mirrored_instance_keeps_the_face_forwarded_normal():
    vertices, indices = rt.samples.unit_triangle()
    mirror = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
    scene = rt.Scene([rt.Instance(rt.Triangles(vertices, indices),
                                  transform=mirror, id=5)])
    origins = _rays((-0.25, 0.25, 1.0))
    out_t, out_ids, out_uv, out_normal = _run_record(
        scene, origins, _directions(1))
    hit = oracle.trace(scene, _plain(origins)[0],
                       _plain(_directions(1))[0])
    assert hit
    assert out_t[0] == pytest.approx(hit.t, abs=1e-6)
    assert out_ids[0].tolist() == [float(hit.prim_id), float(hit.inst_id)]
    assert np.allclose(out_normal[0], hit.normal, atol=1e-6)
    assert np.allclose(out_uv[0], hit.uv, atol=1e-6)


@kernel
def occluded(out, scene, origins, directions, tmin, tmax):
    for i in range(out.shape[0]):
        out[i] = 1.0 if trace_any(scene, origins[i], directions[i], tmin, tmax) else 0.0


@_needs_optix
def test_trace_any_honours_the_tmin_tmax_window():
    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _directions(3)
    origins_plain, directions_plain = _plain(origins), _plain(directions)
    for tmin, tmax in ((1e-3, 0.5), (1e-3, 2.0), (1.5, 3.0)):
        out = np.zeros(3, np.float32)
        occluded["cuda"](out, scene, origins, directions, tmin, tmax)
        expected = [
            1.0 if oracle.trace_any(scene, origins_plain[i], directions_plain[i],
                                    tmin=tmin, tmax=tmax) else 0.0
            for i in range(3)]
        assert out.tolist() == expected


@kernel
def distance(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = h.t


@_needs_optix
def test_a_miss_answers_infinite_distance_and_an_async_launch_settles():
    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _directions(2)
    out = np.zeros(2, np.float32)
    distance["cuda"](out, scene, origins, directions)
    assert out[0] == pytest.approx(1.0)
    assert np.isinf(out[1])
    assert _launch_meta(distance)["optix_enabled"] is True

    future = distance.launch(out, scene, origins, directions)
    assert isinstance(future, Future)
    assert future.result() is None
    assert out[0] == pytest.approx(1.0)
    assert np.isinf(out[1])


@_needs_optix
def test_a_loop_free_trace_body_also_runs_as_a_raygen_program():
    @kernel
    def one_ray(out, scene):
        h = trace(scene, F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
        out[0] = h.t if h else -1.0

    out = np.zeros(1, np.float32)
    one_ray["cuda"](out, _scene())
    assert out[0] == pytest.approx(1.0)
    assert _launch_meta(one_ray)["optix_enabled"] is True


@_needs_optix
def test_a_scalar_float3_ray_argument_runs_in_the_raygen_program():
    @kernel
    def from_scalar(out, scene, origin, direction, count):
        for i in range(count):
            h = trace(scene, origin, direction)
            out[i] = h.t if h else -1.0

    out = np.zeros(2, np.float32)
    from_scalar["cuda"](out, _scene(), F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0), 2)
    assert _launch_meta(from_scalar)["optix_enabled"] is True
    assert out.tolist() == [1.0, 1.0]


@_needs_optix
def test_a_returned_value_travels_back_from_the_raygen_program():
    @kernel
    def first_hit(scene, origins, directions):
        for i in range(origins.shape[0]):
            h = trace(scene, origins[i], directions[i])
            return h.t if h else -1.0

    origins = _rays((0.25, 0.25, 1.0), (0.25, 0.25, 1.0))
    result = first_hit["cuda"](_scene(), origins, _directions(2))
    assert _launch_meta(first_hit)["optix_enabled"] is True
    assert result == pytest.approx(1.0)


def _factorial(n: int, acc: int) -> int:
    if n <= 1:
        return acc
    return _factorial(n - 1, acc * n)


def _doubled_down(x: int, acc: int) -> int:
    if x <= 0:
        return acc
    result = _doubled_down(x - 1, acc)
    return result * 2


def _fibonacci(n: int) -> int:
    if n < 2:
        return n
    return _fibonacci(n - 1) + _fibonacci(n - 2)


@_needs_optix
def test_tail_recursion_is_converted_to_a_loop_inside_the_raygen_program():
    @kernel
    def with_tail(out, scene, origins, directions, n):
        for i in range(out.shape[0]):
            h = trace(scene, origins[i], directions[i])
            out[i] = h.t * _factorial(n, 1) if h else -1.0

    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    out = np.zeros(2, np.float32)
    with_tail["cuda"](out, _scene(), origins, _directions(2), 5)
    assert _launch_meta(with_tail)["optix_enabled"] is True
    assert out[0] == pytest.approx(120.0)
    assert out[1] == -1.0


@_needs_optix
def test_suspended_recursion_is_converted_to_a_loop_inside_the_raygen_program():
    @kernel
    def with_suspended(out, scene, origins, directions, depth):
        for i in range(out.shape[0]):
            h = trace(scene, origins[i], directions[i])
            out[i] = h.t + _doubled_down(depth, 1) if h else -1.0

    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    out = np.zeros(2, np.float32)
    with_suspended["cuda"](out, _scene(), origins, _directions(2), 3)
    assert _launch_meta(with_suspended)["optix_enabled"] is True
    assert out[0] == pytest.approx(9.0)
    assert out[1] == -1.0


@_needs_optix
def test_native_recursion_falls_back_to_the_linear_cuda_loop():
    @kernel
    def with_native(out, scene, origins, directions, n):
        for i in range(out.shape[0]):
            h = trace(scene, origins[i], directions[i])
            out[i] = h.t * _fibonacci(n) if h else -1.0

    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    out = np.zeros(2, np.float32)
    with_native["cuda"](out, _scene(), origins, _directions(2), 8)
    meta = _launch_meta(with_native)
    assert meta["optix_enabled"] is False
    assert "native recursion" in meta["optix_reason"]
    assert out[0] == pytest.approx(21.0)
    assert out[1] == -1.0


def test_optix_unavailable_falls_back_to_the_linear_cuda_loop(monkeypatch):
    from pygpgpu.kernel.decorator import _probe_backend

    if _probe_backend("cuda") is None:
        pytest.skip("no cuda device")
    monkeypatch.setattr(optix_tracer, "available",
                        lambda: (False, "forced unavailable for the test"))

    @kernel
    def forced_linear(out, scene, origins, directions):
        for i in range(out.shape[0]):
            h = trace(scene, origins[i], directions[i])
            out[i] = h.t if h else -1.0

    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    out = np.zeros(2, np.float32)
    forced_linear["cuda"](out, scene, origins, _directions(2))
    meta = _launch_meta(forced_linear)
    assert meta["optix_enabled"] is False
    assert "forced unavailable" in meta["optix_reason"]
    assert out[0] == pytest.approx(1.0)
    assert out[1] == -1.0
