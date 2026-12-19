"""First-class ``rt.Ray``: host, interpreter oracle, linear CUDA and OptiX.

``Ray(origin, direction, tmin=1e-3, tmax=inf)`` is the same fixed record on the host and
in a kernel body. ``trace(scene, ray)`` / ``scene.trace(ray)`` and their ``trace_any``
twins are overloads of the origin/direction spellings and lower through the same path.
"""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace, trace_any
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import oracle, optix_tracer

F3 = float3


def _scene(*, instance_id: int = 3) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    return rt.Scene([rt.Instance(rt.Triangles(vertices, indices), id=instance_id)])


def _rays(*points: "tuple[float, float, float]") -> np.ndarray:
    values = np.zeros(len(points), dtype=F3)
    for index, point in enumerate(points):
        values[index] = F3(*point)
    return values


def test_host_ray_construction_fields_and_at(triangle_scene=None):
    ray = rt.Ray([0.0, 1.0, 2.0], (3.0, 0.0, -1.0), tmin=0.5, tmax=4.0)
    assert isinstance(ray, ctypes.Structure)
    assert ctypes.sizeof(rt.Ray) == 32
    assert ray.origin.tolist() == [0.0, 1.0, 2.0]
    assert ray.direction.tolist() == [3.0, 0.0, -1.0]
    assert ray.tmin == pytest.approx(0.5)
    assert ray.tmax == pytest.approx(4.0)
    assert ray.at(0.5).tolist() == [1.5, 1.0, 1.5]
    defaults = rt.Ray(F3(1.0, 2.0, 3.0), F3(0.0, 0.0, -1.0))
    assert defaults.tmin == pytest.approx(1e-3)
    assert np.isinf(defaults.tmax)
    assert "Ray" in repr(ray)


def test_host_ray_validation_refuses_wrong_origin_shape():
    with pytest.raises(ValueError, match="three components"):
        rt.Ray([1.0, 2.0], [0.0, 0.0, -1.0])


def test_host_scene_trace_accepts_ray_and_keeps_shorthand():
    scene = _scene(instance_id=7)
    hit_ray = rt.Ray(F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
    miss_ray = rt.Ray(F3(5.0, 5.0, 1.0), F3(0.0, 0.0, -1.0))
    hit = scene.trace(hit_ray)
    assert hit
    assert hit.t == pytest.approx(1.0)
    assert int(hit.inst_id) == 7
    assert scene.trace(miss_ray).hit == 0.0
    assert scene.trace_any(hit_ray) is True
    assert scene.trace_any(miss_ray) is False
    # The record's own window is honoured.
    assert scene.trace_any(rt.Ray(F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0),
                                  tmax=0.5)) is False
    # The origin/direction shorthand still works.
    assert scene.trace(F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0)).hit == 1.0


def test_trace_with_a_ray_rejects_a_second_window_argument():
    scene = _scene()
    ray = rt.Ray([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    with pytest.raises(TypeError, match="carries its own"):
        oracle.trace(scene, ray, tmax=2.0)
    with pytest.raises(TypeError, match="carries its own"):
        oracle.trace_any(scene, ray, 0.0, 2.0)


@kernel
def via_scene_ray(out, scene, origins, directions):
    for i in range(out.shape[0]):
        ray = rt.Ray(origins[i], directions[i])
        h = scene.trace(ray)
        out[i] = h.t if h else -1.0


@kernel
def via_free_ray(out, scene, origins, directions):
    for i in range(out.shape[0]):
        ray = rt.Ray(origins[i], directions[i], tmin=1e-3, tmax=100.0)
        h = trace(scene, ray)
        out[i] = h.t if h else -1.0


@kernel
def windowed_ray(out, scene):
    ray = rt.Ray(F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0), tmax=0.5)
    blocked = trace_any(scene, ray)
    out[0] = 1.0 if blocked else 0.0
    ray2 = rt.Ray(F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0), tmax=2.0)
    out[1] = 1.0 if scene.trace_any(ray2) else 0.0


@kernel
def reuse_ray_and_shadow(out, scene):
    ray = rt.Ray(F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
    first = scene.trace(ray)
    second = trace(scene, ray)
    out[0] = first.t if first else -1.0
    out[1] = second.t if second else -1.0
    if first:
        # A local Ray built from components of the hit.
        shadow = rt.Ray(
            F3(first.position[0] + first.normal[0] * 5e-3,
               first.position[1] + first.normal[1] * 5e-3,
               first.position[2] + first.normal[2] * 5e-3),
            F3(0.0, 0.0, -1.0), tmax=5.0)
        out[2] = 1.0 if trace_any(scene, shadow) else 0.0


def _expected(scene: rt.Scene) -> "list[float]":
    origins = ((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    values = []
    for origin in origins:
        hit = oracle.trace(scene, F3(*origin), F3(0.0, 0.0, -1.0))
        values.append(hit.t if hit else -1.0)
    return values


def _cuda_ready() -> bool:
    return _probe_backend("cuda")

def test_ray_kernel_on_python_backend():
    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros(2, np.float32)
    via_scene_ray["python"](out, scene, origins, directions)
    assert out.tolist() == pytest.approx(_expected(scene))
    out[:] = 0.0
    via_free_ray["python"](out, scene, origins, directions)
    assert out.tolist() == pytest.approx(_expected(scene))
    window = np.zeros(2, np.float32)
    windowed_ray["python"](window, scene)
    assert window.tolist() == [0.0, 1.0]
    reused = np.zeros(3, np.float32)
    reuse_ray_and_shadow["python"](reused, scene)
    assert reused[0] == pytest.approx(1.0)
    assert reused[1] == pytest.approx(1.0)
    assert reused[2] == 1.0


def test_ray_kernel_on_cuda_matches_the_oracle():
    if not _cuda_ready():
        pytest.skip("no cuda device")
    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros(2, np.float32)
    via_scene_ray["cuda"](out, scene, origins, directions)
    assert out.tolist() == pytest.approx(_expected(scene))
    out[:] = 0.0
    via_free_ray["cuda"](out, scene, origins, directions)
    assert out.tolist() == pytest.approx(_expected(scene))
    window = np.zeros(2, np.float32)
    windowed_ray["cuda"](window, scene)
    assert window.tolist() == [0.0, 1.0]
    reused = np.zeros(3, np.float32)
    reuse_ray_and_shadow["cuda"](reused, scene)
    assert reused[0] == pytest.approx(1.0)
    assert reused[1] == pytest.approx(1.0)
    assert reused[2] == 1.0


def test_ray_kernel_lowers_to_optix_when_available():
    usable, _reason = optix_tracer.available()
    if not usable or not _cuda_ready():
        pytest.skip("OptiX is not usable here")
    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros(2, np.float32)
    via_free_ray["cuda"](out, scene, origins, directions)
    meta = next(iter(via_free_ray._cache.values()))[8]
    assert meta["optix_enabled"] is True
    assert out.tolist() == pytest.approx(_expected(scene))


def test_ray_with_a_time_window_byte_layout():
    dtype = rt.ray_dtype()
    assert dtype.names == ("origin", "direction", "tmin", "tmax")
    assert dtype.itemsize == 32
    ray = rt.Ray([1.0, 2.0, 3.0], [0.0, 0.0, -1.0], tmin=0.25, tmax=9.0)
    raw = ctypes.string_at(ctypes.addressof(ray), ctypes.sizeof(ray))
    restored = rt.Ray.from_buffer_copy(raw)
    assert restored.origin.tolist() == [1.0, 2.0, 3.0]
    assert restored.direction.tolist() == [0.0, 0.0, -1.0]
    assert restored.tmin == pytest.approx(0.25)
    assert restored.tmax == pytest.approx(9.0)


@kernel
def mutate_ray_fields(out, ray):
    current = ray
    current.tmin = 0.01
    current.tmax = 9.0
    current.origin = float3(2.0, 0.0, 0.0)
    current.direction = float3(0.0, 0.0, -1.0)
    out[0] = current.origin[0]
    out[1] = current.tmin
    out[2] = current.tmax


def test_ray_field_mutation_reuses_the_record(backend, runner):
    if backend == "opencl":
        pytest.skip("OpenCL does not accept an rt.Ray host record here")
    ray = rt.Ray([0.0, 1.0, 3.0], [0.0, 0.0, -1.0])
    out = np.zeros(3, np.float32)
    runner(mutate_ray_fields, out, ray)
    assert out.tolist() == pytest.approx([2.0, 0.01, 9.0])
    assert ray.origin.tolist() == pytest.approx([2.0, 0.0, 0.0])
    assert ray.direction.tolist() == pytest.approx([0.0, 0.0, -1.0])
