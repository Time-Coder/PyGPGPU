"""HIP RT native custom-primitive dispatch: source layout and device behaviour."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace, trace_any
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import hiprt, hiprt_prim_code, oracle, prim_pack
from pygpgpu.rt.reconcile import Action


class _Sphere(rt.Prim):
    def __init__(self, center=(0.0, 0.0, 0.0), radius=1.0, uv=(0.25, 0.75)):
        self.center = np.asarray(center, dtype=np.float32)
        self.radius = float(radius)
        self.uv = np.asarray(uv, dtype=np.float32)

    def bounds(self):
        return self.center - self.radius, self.center + self.radius

    def intersect(self, ray):
        ox = ray.origin[0] - self.center[0]
        oy = ray.origin[1] - self.center[1]
        oz = ray.origin[2] - self.center[2]
        b = ox * ray.direction[0] + oy * ray.direction[1] + oz * ray.direction[2]
        c = ox * ox + oy * oy + oz * oz - self.radius * self.radius
        disc = b * b - c
        if disc < 0.0:
            return None
        t = -b - np.sqrt(disc)
        if t < ray.tmin or t > ray.tmax:
            return None
        return rt.PrimHit(t=t, normal=(ox / self.radius, oy / self.radius,
                                       oz / self.radius),
                          uv=(self.uv[0], self.uv[1]))

    def any_hit(self, ray):
        return self.intersect(ray) is not None


class _RejectSphere(_Sphere):
    def any_hit(self, ray):
        return False


class _Box(rt.Prim):
    def __init__(self, low=(-0.5, -0.5, -0.5), high=(0.5, 0.5, 0.5)):
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)

    def bounds(self):
        return self.low, self.high

    def intersect(self, ray):
        t0 = ray.tmin
        t1 = ray.tmax
        for axis in range(3):
            o = ray.origin[axis]
            d = ray.direction[axis]
            if abs(d) < 1e-8:
                if o < self.low[axis] or o > self.high[axis]:
                    return None
                continue
            a = (self.low[axis] - o) / d
            b = (self.high[axis] - o) / d
            if a > b:
                a, b = b, a
            t0 = max(t0, a)
            t1 = min(t1, b)
            if t0 > t1:
                return None
        return rt.PrimHit(t=t0, normal=(0.0, 0.0, -1.0), uv=(0.5, 0.5))

    def any_hit(self, ray):
        return self.intersect(ray) is not None


def _rays(*points):
    values = np.zeros(len(points), dtype=float3)
    for index, point in enumerate(points):
        values[index] = float3(*point)
    return values


@kernel
def _record(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i, 0] = h.t if h else -1.0
        out[i, 1] = float(h.prim_id) if h else -1.0
        out[i, 2] = float(h.inst_id) if h else -1.0
        out[i, 3] = 1.0 if trace_any(scene, origins[i], directions[i]) else 0.0
        out[i, 4] = h.position[2] if h else 0.0
        out[i, 5] = h.normal[2] if h else 0.0


@kernel
def _multi(out, scene_a, scene_b, origins, directions):
    for i in range(out.shape[0]):
        ha = trace(scene_a, origins[i], directions[i])
        hb = trace(scene_b, origins[i], directions[i])
        out[i, 0] = ha.t if ha else -1.0
        out[i, 1] = hb.t if hb else -1.0
        out[i, 2] = 1.0 if trace_any(scene_a, origins[i], directions[i]) else 0.0
        out[i, 3] = 1.0 if trace_any(scene_b, origins[i], directions[i]) else 0.0


def test_hiprt_descriptor_field_order_matches_the_generated_struct():
    scene = rt.Scene([rt.Instance(_Sphere(), id=1)])
    pack = prim_pack.build_prim_pack(scene, "hip", Action.REBUILD, None)
    manifest = pack.manifest
    assert manifest is not None
    callback = SimpleNamespace(name="cb", shape_args=[])
    callbacks = {(0, "intersect"): callback, (0, "any_hit"): callback}
    pieces = hiprt_prim_code.build_hiprt_prim_pieces(
        "scene", manifest, callbacks, {0: "StructName"}, "Ray", "PrimHit",
        lambda name: name)
    descriptor = pieces[0]
    fields = []
    inside = False
    for line in descriptor.splitlines():
        text = line.strip()
        if text.startswith("struct "):
            inside = True
            continue
        if inside and text == "};":
            break
        if inside and text.endswith(";"):
            name = text[:-1].split()[-1].lstrip("*")
            fields.append(name)
    assert fields == prim_pack.descriptor_field_names(manifest)
    assert fields[:5] == ["_dispatch", "class_ids", "inst", "pid", "inv"]
    assert fields[5] == "data_0"
    flat = "\n".join(pieces)
    assert hiprt_prim_code.helper_name("scene", manifest) in flat
    assert hiprt_prim_code.dispatch_name("scene", manifest) in flat
    assert "hiprtSceneTraversalClosest" in flat
    assert "hiprtSceneTraversalAnyHit" in flat


def _hip_ready():
    if not _probe_backend("hip"):
        return False
    from pygpgpu.hip.oop.devices import Devices

    return bool(hiprt.available(getattr(Devices[0], "arch", ""))[0])


def _skip_reason():
    if not _hip_ready():
        return "HIP RT is not usable on this machine"
    return ""


_REASON = _skip_reason()
_NEEDS_HIPRT = pytest.mark.skipif(bool(_REASON), reason=_REASON or "")


def _oracle_rows(scene, origins, directions):
    rows = []
    for i in range(len(origins)):
        o = (origins[i]["x"], origins[i]["y"], origins[i]["z"])
        d = (directions[i]["x"], directions[i]["y"], directions[i]["z"])
        hit = oracle.trace(scene, o, d)
        any_hit = oracle.trace_any(scene, o, d)
        if not hit:
            rows.append([-1.0, -1.0, -1.0, 1.0 if any_hit else 0.0, 0.0, 0.0])
            continue
        rows.append([hit.t, float(hit.prim_id), float(hit.inst_id),
                     1.0 if any_hit else 0.0, hit.position[2], hit.normal[2]])
    return np.array(rows, np.float32)


@_NEEDS_HIPRT
def test_hiprt_mixed_triangle_and_primitive_scene_matches_the_oracle():
    vertices, indices = rt.samples.unit_triangle()
    triangles = rt.Instance(rt.Triangles(vertices, indices), id=1)
    move = np.eye(4, dtype=np.float32)
    move[0, 3] = 2.0
    sphere = rt.Instance(_Sphere(), transform=move, id=17)
    scene = rt.Scene([triangles, sphere])
    origins = _rays((0.25, 0.25, 2.0), (2.0, 0.0, 3.0), (1.6, 0.0, 3.0), (5.0, 5.0, 3.0))
    directions = _rays((0, 0, -1), (0, 0, -1), (1, 0, -1), (0, 0, -1))
    out = np.zeros((4, 6), np.float32)
    _record["hip"](out, scene, origins, directions)
    expected = _oracle_rows(scene, origins, directions)
    assert np.allclose(out[:, 0], expected[:, 0], atol=1e-5)
    assert np.array_equal(out[:, 1:3], expected[:, 1:3])
    assert np.allclose(out[:, 3:], expected[:, 3:], atol=1e-5)
    assert out[0, 1:3].tolist() == [0.0, 1.0]
    assert out[1, 1:3].tolist() == [0.0, 17.0]


@_NEEDS_HIPRT
def test_hiprt_any_hit_rejection_differs_from_intersect_hit():
    scene = rt.Scene([rt.Instance(_RejectSphere(), id=5)])
    origins = _rays((0.0, 0.0, 3.0))
    directions = _rays((0.0, 0.0, -1.0))
    out = np.zeros((1, 6), np.float32)
    _record["hip"](out, scene, origins, directions)
    assert out[0, 0] == pytest.approx(2.0)
    assert out[0, 3] == 0.0


@_NEEDS_HIPRT
def test_hiprt_two_prim_scenes_trace_independently():
    scene_a = rt.Scene([rt.Instance(_Sphere([0, 0, 0], 1.0), id=3)])
    scene_b = rt.Scene([rt.Instance(_Box(), id=4)])
    origins = _rays((0.0, 0.0, 3.0), (0.0, 0.0, 3.0))
    directions = _rays((1, 0, -1), (0, 0, -1))
    out = np.zeros((2, 4), np.float32)
    _multi["hip"](out, scene_a, scene_b, origins, directions)
    rows = []
    for i in range(2):
        o = (origins[i]["x"], origins[i]["y"], origins[i]["z"])
        d = (directions[i]["x"], directions[i]["y"], directions[i]["z"])
        ha = oracle.trace(scene_a, o, d)
        hb = oracle.trace(scene_b, o, d)
        rows.append([ha.t if ha else -1.0, hb.t if hb else -1.0,
                     1.0 if oracle.trace_any(scene_a, o, d) else 0.0,
                     1.0 if oracle.trace_any(scene_b, o, d) else 0.0])
    assert np.allclose(out, np.array(rows, np.float32), atol=1e-5)
