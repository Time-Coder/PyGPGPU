"""The same ray-tracing ``@kernel`` bodies on every available tracing backend.

CUDA (OptiX/linear), HIP (HIP RT), Metal (Metal Ray Tracing on a supporting Mac)
and the ``python`` serial oracle all run one user spelling. The tests below
compare every ``Hit`` field, misses, transforms and mirrors, ``tmin``/``tmax``
windows, ``trace_any``, the ``Ray`` overload, tracing helpers and multiple scenes
against the oracle. OpenCL is covered by its named refusal in
``tests/test_rt_trace.py``.
"""
from __future__ import annotations

import platform

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace, trace_any
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import metal_scene, oracle

F3 = float3


def _tracing_device_backends():
    backends = []
    if _probe_backend("cuda"):
        backends.append("cuda")
    if _probe_backend("hip"):
        from pygpgpu.hip.oop.devices import Devices
        from pygpgpu.rt import hiprt

        device = Devices[0]
        if hiprt.available(device.arch)[0]:
            backends.append("hip")
    if _probe_backend("metal") and metal_scene.available()[0]:
        backends.append("metal")
    return backends


_BACKENDS = ["python"] + _tracing_device_backends()


def _scene(*, offset: float = 0.0, instance_id: int = 3,
           mirror: bool = False) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    move = np.eye(4, dtype=np.float32)
    move[0, 3] = offset
    if mirror:
        move[0, 0] = -1.0
    return rt.Scene([rt.Instance(rt.Triangles(vertices, indices),
                                 transform=move, id=instance_id)])


def _rays(*points: "tuple[float, float, float]") -> np.ndarray:
    values = np.zeros(len(points), dtype=F3)
    for index, point in enumerate(points):
        values[index] = F3(*point)
    return values


def _plain(rays: np.ndarray) -> np.ndarray:
    return np.stack([rays["x"], rays["y"], rays["z"]], axis=1).astype(np.float32)


@kernel
def full_record(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        if h:
            out[i, 0] = h.t
            out[i, 1] = float(h.prim_id)
            out[i, 2] = float(h.inst_id)
            out[i, 3] = h.uv[0]
            out[i, 4] = h.uv[1]
            out[i, 5] = h.normal[0]
            out[i, 6] = h.normal[1]
            out[i, 7] = h.normal[2]
            out[i, 8] = h.position[0]
            out[i, 9] = h.position[1]
            out[i, 10] = h.position[2]
            out[i, 11] = 1.0
        else:
            out[i, 0] = -1.0
            out[i, 11] = 0.0


@kernel
def window_and_any(out, scene, origins, directions, tmin, tmax):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i], tmin, tmax)
        out[i, 0] = h.t if h else -1.0
        out[i, 1] = 1.0 if trace_any(scene, origins[i], directions[i], tmin, tmax) else 0.0


@kernel
def ray_overload(out, scene, origins, directions):
    for i in range(out.shape[0]):
        ray = rt.Ray(origins[i], directions[i], tmax=2.0)
        a = trace(scene, ray)
        b = scene.trace(ray)
        out[i, 0] = a.t if a else -1.0
        out[i, 1] = b.t if b else -1.0
        out[i, 2] = 1.0 if trace_any(scene, ray) else 0.0


def tracing_helper(scene, origin, direction):
    h = trace(scene, origin, direction)
    return h.t if h else -1.0


@kernel
def helper_kernel(out, scene, origins, directions):
    for i in range(out.shape[0]):
        out[i] = tracing_helper(scene, origins[i], directions[i])


@kernel
def two_scenes(out, first, second, origins, directions):
    for i in range(out.shape[0]):
        a = trace(first, origins[i], directions[i])
        b = second.trace(origins[i], directions[i])
        out[i, 0] = a.t if a else -1.0
        out[i, 1] = b.t if b else -1.0
        out[i, 2] = float(a.inst_id) if a else -1.0
        out[i, 3] = float(b.inst_id) if b else -1.0


def _expected_record(scene: rt.Scene, origins: np.ndarray,
                     directions: np.ndarray) -> np.ndarray:
    rows = []
    for origin, direction in zip(_plain(origins), _plain(directions)):
        hit = oracle.trace(scene, origin, direction)
        if not hit:
            rows.append([-1.0] + [0.0] * 10 + [0.0])
            continue
        rows.append([
            hit.t, float(hit.prim_id), float(hit.inst_id),
            float(hit.uv[0]), float(hit.uv[1]),
            float(hit.normal[0]), float(hit.normal[1]), float(hit.normal[2]),
            float(hit.position[0]), float(hit.position[1]), float(hit.position[2]),
            1.0,
        ])
    return np.array(rows, dtype=np.float32)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_every_tracing_backend_matches_the_oracle_record_fields(backend):
    scene = _scene(offset=0.0, instance_id=10)
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0), (0.75, 0.10, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros((3, 12), np.float32)
    full_record[backend](out, scene, origins, directions)
    expected = _expected_record(scene, origins, directions)
    assert np.allclose(out[:, 0], expected[:, 0], atol=1e-5)
    assert np.array_equal(out[:, 1:3], expected[:, 1:3])
    assert np.allclose(out[:, 3:], expected[:, 3:], atol=1e-5)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_every_tracing_backend_honours_transforms_mirrors_and_windows(backend):
    moved = _scene(offset=1.0, instance_id=9)
    origins = _rays((0.25, 0.25, 1.0), (1.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros((3, 12), np.float32)
    full_record[backend](out, moved, origins, directions)
    expected = _expected_record(moved, origins, directions)
    assert np.array_equal(out[:, 11], expected[:, 11])
    assert np.allclose(out[:, :11], expected[:, :11], atol=1e-5)

    mirrored = _scene(mirror=True, instance_id=5)
    m_origins = _rays((-0.25, 0.25, 1.0))
    m_dirs = _rays((0.0, 0.0, -1.0))
    m_out = np.zeros((1, 12), np.float32)
    full_record[backend](m_out, mirrored, m_origins, m_dirs)
    m_expected = _expected_record(mirrored, m_origins, m_dirs)
    assert np.allclose(m_out[:], m_expected, atol=1e-5)

    scene = _scene()
    for tmin, tmax in ((1e-3, 0.5), (1e-3, 2.0), (1.5, 3.0)):
        records = np.zeros((3, 2), np.float32)
        window_and_any[backend](records, scene, origins, directions, tmin, tmax)
        for index, (origin, direction) in enumerate(zip(_plain(origins),
                                                       _plain(directions))):
            hit = oracle.trace(scene, origin, direction, tmin=tmin, tmax=tmax)
            any_hit = oracle.trace_any(scene, origin, direction, tmin=tmin,
                                       tmax=tmax)
            assert records[index, 0] == pytest.approx(hit.t if hit else -1.0,
                                                      abs=1e-5)
            assert records[index, 1] == (1.0 if any_hit else 0.0)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_every_tracing_backend_runs_ray_overload_helpers_and_two_scenes(backend):
    first = _scene(offset=0.0, instance_id=3)
    second = _scene(offset=1.0, instance_id=9)
    origins = _rays((0.25, 0.25, 1.0), (1.25, 0.25, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    ray_out = np.zeros((2, 3), np.float32)
    ray_overload[backend](ray_out, first, origins, directions)
    assert ray_out.tolist() == [[1.0, 1.0, 1.0], [-1.0, -1.0, 0.0]]

    helper_out = np.zeros(2, np.float32)
    helper_kernel[backend](helper_out, first, origins, directions)
    assert helper_out.tolist() == pytest.approx([1.0, -1.0])

    pair = np.zeros((2, 4), np.float32)
    two_scenes[backend](pair, first, second, origins, directions)
    assert pair.tolist() == [[1.0, -1.0, 3.0, -1.0], [-1.0, 1.0, -1.0, 9.0]]


def test_metal_capability_probe_names_the_platform_requirement():
    usable, reason = metal_scene.available()
    if platform.system() != "Darwin":
        assert not usable
        assert "requires macOS" in reason
    elif not usable:
        assert reason
