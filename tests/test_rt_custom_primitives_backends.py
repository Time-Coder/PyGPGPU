"""Custom primitives across every available tracing backend, against the oracle."""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace, trace_any
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import metal_scene, oracle, optix_tracer


class BackendSphere(rt.Prim):
    def __init__(self, center=(0.0, 0.0, 0.0), radius=1.0, uv=(0.25, 0.75)):
        self.center = np.asarray(center, dtype=np.float32)
        self.radius = float(radius)
        self.uv = np.asarray(uv, dtype=np.float32)
        self.dirty = True

    def bounds(self):
        r = self.radius
        return self.center - r, self.center + r

    def intersect(self, ray):
        ox = ray.origin[0] - self.center[0]
        oy = ray.origin[1] - self.center[1]
        oz = ray.origin[2] - self.center[2]
        dx = ray.direction[0]
        dy = ray.direction[1]
        dz = ray.direction[2]
        a = dx * dx + dy * dy + dz * dz
        if a <= 0.0:
            return None
        b = ox * dx + oy * dy + oz * dz
        c = ox * ox + oy * oy + oz * oz - self.radius * self.radius
        disc = b * b - a * c
        if disc < 0.0:
            return None
        root = np.sqrt(disc)
        t0 = (-b - root) / a
        t1 = (-b + root) / a
        if t0 >= ray.tmin and t0 <= ray.tmax:
            t = t0
        elif t1 >= ray.tmin and t1 <= ray.tmax:
            t = t1
        else:
            return None
        nx = (ox + dx * t) / self.radius
        ny = (oy + dy * t) / self.radius
        nz = (oz + dz * t) / self.radius
        return rt.PrimHit(t=t, normal=(nx, ny, nz), uv=(self.uv[0], self.uv[1]))

    def any_hit(self, ray):
        return self.intersect(ray) is not None


class BackendBox(rt.Prim):
    def __init__(self, low=(-0.5, -0.5, -0.5), high=(0.5, 0.5, 0.5)):
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)
        self.dirty = True

    def bounds(self):
        return self.low, self.high

    def intersect(self, ray):
        t0 = ray.tmin
        t1 = ray.tmax
        n0 = 0.0
        n1 = 0.0
        n2 = 0.0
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
                    if axis == 0:
                        n0 = -1.0
                        n1 = 0.0
                        n2 = 0.0
                    elif axis == 1:
                        n0 = 0.0
                        n1 = -1.0
                        n2 = 0.0
                    else:
                        n0 = 0.0
                        n1 = 0.0
                        n2 = -1.0
                if b < t1:
                    t1 = b
                if t0 > t1:
                    return None
        return rt.PrimHit(t=t0, normal=(n0, n1, n2),
                          uv=(self.low[0], self.high[2]))

    def any_hit(self, ray):
        return self.intersect(ray) is not None


class DuckBox:
    """Pure duck-typed custom primitive (no rt.Prim inheritance)."""

    def __init__(self, low, high):
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)

    def bounds(self):
        return self.low, self.high

    def intersect(self, ray):
        return BackendBox.intersect(self, ray)

    def any_hit(self, ray):
        return self.intersect(ray) is not None


def _tracing_backends():
    backends = ["python"]
    if _probe_backend("cuda"):
        backends.append("cuda")
    if _probe_backend("hip"):
        from pygpgpu.rt import hiprt
        from pygpgpu.hip.oop.devices import Devices
        if hiprt.available(getattr(Devices[0], "arch", ""))[0]:
            backends.append("hip")
    if _probe_backend("metal") and metal_scene.available()[0]:
        backends.append("metal")
    return backends


_BACKENDS = _tracing_backends()
_OPTIX_USABLE, _OPTIX_REASON = optix_tracer.available()
_METAL_USABLE, _METAL_REASON = metal_scene.available()


@kernel
def record(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        if h:
            out[i, 0] = h.t
            out[i, 1] = float(h.prim_id)
            out[i, 2] = float(h.inst_id)
            out[i, 3] = h.normal[0]
            out[i, 4] = h.normal[1]
            out[i, 5] = h.normal[2]
            out[i, 6] = h.position[0]
            out[i, 7] = h.position[1]
            out[i, 8] = h.position[2]
            out[i, 9] = h.uv[0]
            out[i, 10] = h.uv[1]
            out[i, 11] = 1.0
        else:
            out[i, 0] = -1.0
            out[i, 11] = 0.0


@kernel
def window_any(out, scene, origins, directions, tmin, tmax):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i], tmin, tmax)
        out[i, 0] = h.t if h else -1.0
        out[i, 1] = 1.0 if trace_any(
            scene, origins[i], directions[i], tmin, tmax) else 0.0


@kernel
def ray_method(out, scene, origins, directions):
    for i in range(out.shape[0]):
        ray = rt.Ray(origins[i], directions[i], tmax=4.0)
        a = scene.trace(ray)
        out[i, 0] = a.t if a else -1.0
        out[i, 1] = 1.0 if scene.trace_any(ray) else 0.0


def tracing_helper(scene, origin, direction):
    h = trace(scene, origin, direction)
    return h.t if h else -1.0


@kernel
def helper(out, scene, origins, directions):
    for i in range(out.shape[0]):
        out[i] = tracing_helper(scene, origins[i], directions[i])


def _rays(*points):
    values = np.zeros(len(points), dtype=float3)
    for index, point in enumerate(points):
        values[index] = float3(*point)
    return values


def _expected(scene, origins, directions):
    rows = []
    for source, target in zip(_plain(origins), _plain(directions)):
        hit = oracle.trace(scene, source, target)
        if not hit:
            rows.append([-1.0] + [0.0] * 10 + [0.0])
            continue
        rows.append([
            hit.t, float(hit.prim_id), float(hit.inst_id),
            float(hit.normal[0]), float(hit.normal[1]), float(hit.normal[2]),
            float(hit.position[0]), float(hit.position[1]), float(hit.position[2]),
            float(hit.uv[0]), float(hit.uv[1]), 1.0,
        ])
    return np.array(rows, dtype=np.float32)


def _plain(rays):
    return np.stack([rays["x"], rays["y"], rays["z"]], axis=1).astype(np.float32)


def _compare(backend, scene, origins, directions):
    out = np.zeros((origins.shape[0], 12), dtype=np.float32)
    record[backend](out, scene, origins, directions)
    expected = _expected(scene, origins, directions)
    assert np.allclose(out[:, 0], expected[:, 0], atol=1e-5)
    assert np.array_equal(out[:, 1:3], expected[:, 1:3])
    assert np.allclose(out[:, 3:], expected[:, 3:], atol=1e-5)
    return out


@pytest.mark.parametrize("backend", _BACKENDS)
def test_custom_primitive_trace_fields_match_oracle_on_every_backend(backend):
    move = np.eye(4, dtype=np.float32)
    move[:3, 3] = (2.0, -1.0, 0.0)
    scene = rt.Scene([rt.Instance(
        BackendSphere([0, 0, 0], 1.0, uv=(0.2, 0.8)), transform=move, id=17)])
    origins = _rays((2.0, -1.0, 3.0), (5.0, 0.0, 3.0), (2.3, -0.8, 3.0))
    directions = _rays((0, 0, -1), (0, 0, -1), (0, 0, -1))
    _compare(backend, scene, origins, directions)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_custom_primitive_scale_transform_and_windows_match_oracle(backend):
    scale = np.array([[2.0, 0.0, 0.0, 1.0],
                      [0.0, 1.0, 0.0, 0.5],
                      [0.0, 0.0, 0.5, -0.5],
                      [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    scene = rt.Scene([rt.Instance(BackendSphere(), transform=scale, id=5)])
    origins = _rays((1.0, 0.5, 3.0), (5.0, 5.0, 3.0))
    directions = _rays((0, 0, -1), (0, 0, -1))
    _compare(backend, scene, origins, directions)
    for tmin, tmax in ((1e-3, 0.5), (1e-3, 5.0), (0.5, 5.0)):
        out = np.zeros((2, 2), np.float32)
        window_any[backend](out, scene, origins, directions, tmin, tmax)
        for index, (origin, direction) in enumerate(zip(_plain(origins),
                                                        _plain(directions))):
            hit = oracle.trace(scene, origin, direction, tmin=tmin, tmax=tmax)
            blocked = oracle.trace_any(scene, origin, direction, tmin=tmin,
                                       tmax=tmax)
            assert out[index, 0] == pytest.approx(hit.t if hit else -1.0, abs=1e-5)
            assert out[index, 1] == (1.0 if blocked else 0.0)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_heterogeneous_primitives_ids_and_duck_typing_on_every_backend(backend):
    prims = [BackendSphere([0, 0, 1], 0.25, uv=(0.1, 0.9)),
             BackendBox([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])]
    move = np.eye(4, dtype=np.float32)
    move[0, 3] = 2.0
    first = rt.Instance(prims, transform=move, id=21)
    second = rt.Instance(DuckBox([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]), id=22)
    scene = rt.Scene([first, second])
    origins = _rays((2.0, 0.0, 3.0), (1.6, 0.0, 3.0), (0.0, 0.0, 3.0),
                    (5.0, 5.0, 3.0))
    directions = _rays((0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1))
    out = _compare(backend, scene, origins, directions)
    assert out[0, 1:3].tolist() == [0.0, 21.0]
    assert out[1, 1:3].tolist() == [1.0, 21.0]
    assert out[2, 1:3].tolist() == [0.0, 22.0]
    assert out[3, 11] == 0.0


@pytest.mark.parametrize("backend", _BACKENDS)
def test_prim_scene_methods_ray_record_and_tracing_helper(backend):
    scene = rt.Scene([rt.Instance(BackendSphere(), id=3)])
    origins = _rays((0.0, 0.0, 3.0), (5.0, 0.0, 3.0))
    directions = _rays((0, 0, -1), (0, 0, -1))
    ray_out = np.zeros((2, 2), np.float32)
    ray_method[backend](ray_out, scene, origins, directions)
    assert np.allclose(ray_out, [[2.0, 1.0], [-1.0, 0.0]])
    helper_out = np.zeros(2, np.float32)
    helper[backend](helper_out, scene, origins, directions)
    assert np.allclose(helper_out, [2.0, -1.0])


@pytest.mark.parametrize("backend", _BACKENDS)
def test_prim_update_rebuilds_device_data_on_every_backend(backend):
    prim = BackendSphere([0, 0, 0], 1.0)
    scene = rt.Scene([rt.Instance(prim, id=8)])
    origins = _rays((0.0, 0.0, 3.0), (0.0, 0.0, 3.0))
    directions = _rays((0, 0, -1), (0, 0, -1))
    first = np.zeros((2, 12), np.float32)
    record[backend](first, scene, origins, directions)
    assert first[0, 0] == pytest.approx(2.0)
    assert first[0, 3:6] == pytest.approx([0.0, 0.0, 1.0])
    assert prim.dirty is False
    prim.center = np.asarray([0.0, 0.0, 0.75], dtype=np.float32)
    prim.radius = 0.25
    prim.update()
    record[backend](first, scene, origins, directions)
    assert first[0, 0] == pytest.approx(2.0)
    assert prim.dirty is False
    assert first[0, 3:6] == pytest.approx([0.0, 0.0, 1.0])
    prim.center = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    prim.radius = 0.5
    prim.dirty = True
    record[backend](first, scene, origins, directions)
    assert first[0, 0] == pytest.approx(1.5)
    assert first[0, 6:9] == pytest.approx([0.0, 0.0, 1.5])
    assert prim.dirty is False


@pytest.mark.parametrize("backend", _BACKENDS)
def test_prim_instance_transform_refit_moves_hits_on_every_backend(backend):
    prim = BackendSphere([0, 0, 0], 1.0)
    instance = rt.Instance(prim, id=4)
    scene = rt.Scene([instance])
    origins = _rays((0.0, 0.0, 3.0))
    directions = _rays((0, 0, -1))
    first = np.zeros((1, 12), np.float32)
    record[backend](first, scene, origins, directions)
    assert first[0, 0] == pytest.approx(2.0)
    move = np.eye(4, dtype=np.float32)
    move[0, 3] = 3.0
    instance.transform = move
    moved = np.zeros((1, 12), np.float32)
    record[backend](moved, scene, _rays((3.0, 0.0, 3.0)), directions)
    assert moved[0, 0] == pytest.approx(2.0)
    assert moved[0, 6:9] == pytest.approx([3.0, 0.0, 1.0])
    assert prim.dirty is False


@pytest.mark.parametrize("backend", _BACKENDS)
def test_custom_sphere_inside_outgoing_and_second_root_match_oracle(backend):
    scene = rt.Scene([rt.Instance(BackendSphere([0.0, 0.0, 0.0], 1.0), id=12)])
    origins = _rays((0.0, 0.0, 3.0), (0.0, 0.0, 0.0), (5.0, 0.0, 3.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0))
    out = _compare(backend, scene, origins, directions)
    assert out[0, 0] == pytest.approx(2.0)
    assert out[0, 3:6] == pytest.approx([0.0, 0.0, 1.0])
    assert out[1, 0] == pytest.approx(1.0)
    assert out[1, 3:6] == pytest.approx([0.0, 0.0, -1.0])
    assert out[2, 0] == -1.0 and out[2, 11] == 0.0
    window_origins = _rays((0.0, 0.0, 3.0), (0.0, 0.0, 0.0))
    window_directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    far = np.zeros((2, 2), np.float32)
    window_any[backend](far, scene, window_origins, window_directions, 3.0, 5.0)
    assert np.allclose(far, [[4.0, 1.0], [-1.0, 0.0]], atol=1e-5)
    inside = np.zeros((2, 2), np.float32)
    window_any[backend](inside, scene, window_origins, window_directions, 0.5, 1.5)
    assert np.allclose(inside, [[-1.0, 0.0], [1.0, 1.0]], atol=1e-5)
    gap = np.zeros((2, 2), np.float32)
    window_any[backend](gap, scene, window_origins, window_directions, 1.1, 1.9)
    assert np.allclose(gap, [[-1.0, 0.0], [-1.0, 0.0]], atol=1e-5)


@pytest.mark.skipif(not _OPTIX_USABLE or not _probe_backend("cuda"),
                    reason=_OPTIX_REASON or "no cuda device")
def test_cuda_optix_handles_custom_primitives_and_linear_fallback_agrees(monkeypatch):
    @kernel
    def optix_prim(out, scene, origins, directions):
        for i in range(out.shape[0]):
            h = trace(scene, origins[i], directions[i])
            out[i] = h.t if h else -1.0

    scene = rt.Scene([rt.Instance(BackendSphere(), transform=np.eye(4), id=2)])
    origins = _rays((0.0, 0.0, 3.0), (5.0, 0.0, 3.0))
    directions = _rays((0, 0, -1), (0, 0, -1))
    out = np.zeros(2, np.float32)
    optix_prim["cuda"](out, scene, origins, directions)
    meta = next(iter(optix_prim._cache.values()))[8]
    assert meta["optix_enabled"] is True
    assert out.tolist() == pytest.approx([2.0, -1.0])
    assert "__intersection__prim_" in meta["optix_source"]
    assert "__closesthit__prim_" in meta["optix_source"]
    monkeypatch.setattr(optix_tracer, "available",
                        lambda: (False, "forced unavailable for custom prim test"))

    @kernel
    def linear_prim(out, scene, origins, directions):
        for i in range(out.shape[0]):
            h = trace(scene, origins[i], directions[i])
            out[i] = h.t if h else -1.0

    linear_out = np.zeros(2, np.float32)
    linear_prim["cuda"](linear_out, scene, origins, directions)
    linear_meta = next(iter(linear_prim._cache.values()))[8]
    assert linear_meta["optix_enabled"] is False
    assert "forced unavailable" in linear_meta["optix_reason"]
    assert linear_out.tolist() == pytest.approx([2.0, -1.0])


@pytest.mark.skipif(not (_METAL_USABLE and _probe_backend("metal")),
                    reason=_METAL_REASON or "Metal Ray Tracing is not usable")
def test_metal_custom_primitive_matches_the_oracle_when_available():
    scene = rt.Scene([rt.Instance(BackendSphere(), id=6)])
    origins = _rays((0.0, 0.0, 3.0), (5.0, 0.0, 3.0))
    directions = _rays((0, 0, -1), (0, 0, -1))
    _compare("metal", scene, origins, directions)


def test_opencl_refuses_custom_primitive_trace_by_name():
    if not _probe_backend("opencl"):
        pytest.skip("no opencl device to ask for the named refusal")
    scene = rt.Scene([rt.Instance(BackendSphere(), id=1)])
    out = np.zeros(1, np.float32)
    with pytest.raises(SyntaxError, match="no opencl implementation"):
        record["opencl"](out, scene, _rays((0, 0, 3)), _rays((0, 0, -1)))
