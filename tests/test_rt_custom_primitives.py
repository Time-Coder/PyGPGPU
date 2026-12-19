"""Custom primitives (``rt.Prim`` / ``rt.PrimHit``): host model and oracle."""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace, trace_any
from pygpgpu.rt import oracle, prim_pack


class CountingSphere(rt.Prim):
    def __init__(self, center=(0.0, 0.0, 0.0), radius=1.0, dirty=False):
        self.center = np.asarray(center, dtype=np.float32)
        self.radius = float(radius)
        self.bounds_calls = 0
        self.dirty = dirty

    def bounds(self):
        self.bounds_calls += 1
        r = self.radius
        return self.center - r, self.center + r

    def intersect(self, ray):
        ox = ray.origin[0] - self.center[0]
        oy = ray.origin[1] - self.center[1]
        oz = ray.origin[2] - self.center[2]
        dx = ray.direction[0]
        dy = ray.direction[1]
        dz = ray.direction[2]
        b = ox * dx + oy * dy + oz * dz
        c = ox * ox + oy * oy + oz * oz - self.radius * self.radius
        disc = b * b - c
        if disc < 0.0:
            return None
        t = -b - np.sqrt(disc)
        if t < ray.tmin or t > ray.tmax:
            return None
        return rt.PrimHit(
            t=t,
            normal=((ox + dx * t) / self.radius, (oy + dy * t) / self.radius,
                    (oz + dz * t) / self.radius),
            uv=(0.25, 0.75))

    def any_hit(self, ray):
        return self.intersect(ray) is not None


class DuckSphere:
    """A custom primitive that does not inherit ``rt.Prim``."""

    def __init__(self, center=(0.0, 0.0, 0.0), radius=1.0):
        self.center = np.asarray(center, dtype=np.float32)
        self.radius = float(radius)

    def bounds(self):
        return self.center - self.radius, self.center + self.radius

    def intersect(self, ray):
        return CountingSphere.intersect(self, ray)

    def any_hit(self, ray):
        return self.intersect(ray) is not None


class WeightedSphere(DuckSphere):
    def __init__(self, center=(0.0, 0.0, 0.0), radius=1.0, weight=0.5):
        DuckSphere.__init__(self, center, radius)
        self.weights = np.array([weight, weight], dtype=np.float32)

    def intersect(self, ray):
        w = self.weights[0] + self.weights[1]
        hit = super().intersect(ray)
        if hit is None:
            return None
        return rt.PrimHit(t=hit.t, normal=hit.normal, uv=(w, w))


class Box(rt.Prim):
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
                if b < t1:
                    t1 = b
                if t0 > t1:
                    return None
        return rt.PrimHit(t=t0, normal=(-1.0, 0.0, 0.0), uv=(0.0, 0.5))

    def any_hit(self, ray):
        return self.intersect(ray) is not None


@kernel
def shoot(out, scene, origins, directions, tmax):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i], 1e-3, tmax)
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
        else:
            out[i, 0] = -1.0


@kernel
def occluded(out, scene, origins, directions, tmax):
    for i in range(out.shape[0]):
        out[i] = 1.0 if trace_any(scene, origins[i], directions[i], 1e-3, tmax) else 0.0


def _rays(*points):
    values = np.zeros(len(points), dtype=float3)
    for index, point in enumerate(points):
        values[index] = float3(*point)
    return values


def _origin_rows(rays):
    return np.stack([rays["x"], rays["y"], rays["z"]], axis=1).astype(np.float32)


def _f3(*values):
    return np.array(values, dtype=np.float32)


# ---------- host model ----------


def test_prim_base_defaults_and_update():
    prim = rt.Prim()
    assert prim.dirty is False
    with pytest.raises(NotImplementedError):
        prim.bounds()
    with pytest.raises(NotImplementedError):
        prim.intersect(rt.Ray(_f3(0, 0, 0), _f3(0, 0, 1)))
    with pytest.raises(NotImplementedError):
        prim.any_hit(rt.Ray(_f3(0, 0, 0), _f3(0, 0, 1)))
    prim.update()
    assert prim.dirty is True


def test_geometry_types_are_not_framework_exports():
    """Spheres and other shapes belong to renderers, not the rt module."""
    assert not hasattr(rt, "Sphere")
    assert "Sphere" not in rt.__all__


def test_prim_hit_carries_local_fields_with_optional_uv():
    hit = rt.PrimHit(t=2.5, normal=(0.0, 0.0, 1.0), uv=(0.25, 0.5))
    assert hit.t == pytest.approx(2.5)
    assert np.allclose(hit.normal, [0.0, 0.0, 1.0])
    assert np.allclose(hit.uv, [0.25, 0.5])
    assert hit._hit == 1
    default_uv = rt.PrimHit(t=1.0, normal=[1.0, 0.0, 0.0])
    assert np.allclose(default_uv.uv, [0.0, 0.0])
    miss = rt.prim_hit_miss()
    assert miss._hit == 0
    assert rt.prim_hit_dtype().names == ("t", "normal", "uv", "_hit")


def test_instance_accepts_prim_subclass_duck_type_and_sequences():
    single = rt.Instance(CountingSphere(), id=1)
    assert single.geometry_prims() == [single.geometry]
    duck = rt.Instance(DuckSphere(), id=2)
    assert duck.geometry_prims() == [duck.geometry]
    pair = rt.Instance([CountingSphere(), Box()], id=3)
    assert len(pair.geometry_prims()) == 2
    with pytest.raises(TypeError, match="bounds, intersect, any_hit"):
        rt.Instance(object())
    bad = type("Bad", (), {"bounds": lambda self: (0, 0)})()
    with pytest.raises(TypeError, match="intersect"):
        rt.Instance(bad)
    with pytest.raises(ValueError, match="empty"):
        rt.Instance([])
    with pytest.raises(TypeError, match="rt.Triangles"):
        rt.Instance("not geometry")


def test_prim_subclass_and_duck_oracle_agree_with_hit_contract():
    for prim in (CountingSphere(), DuckSphere()):
        scene = rt.Scene([rt.Instance(prim, id=7)])
        hit = oracle.trace(scene, _f3(0, 0, 3), _f3(0, 0, -1))
        assert hit
        assert hit.t == pytest.approx(2.0)
        assert np.allclose(hit.position, [0, 0, 1])
        assert np.allclose(hit.normal, [0, 0, 1])
        assert np.allclose(hit.uv, [0.25, 0.75])
        assert int(hit.prim_id) == 0
        assert int(hit.inst_id) == 7
        assert oracle.trace_any(scene, _f3(0, 0, 3), _f3(0, 0, -1)) is True
        assert oracle.trace_any(scene, _f3(0, 0, 3), _f3(0, 0, -1), tmax=1.5) is False
        miss = oracle.trace(scene, _f3(5, 0, 3), _f3(0, 0, -1))
        assert not miss
        assert miss.t == float("inf")
        assert int(miss.prim_id) == int(rt.MISS)


def test_oracle_honours_transform_window_face_forward_and_ray_record():
    move = np.eye(4, dtype=np.float32)
    move[:3, 3] = (2.0, 0.0, 0.0)
    move[0, 0] = -1.0
    instance = rt.Instance(CountingSphere(), transform=move, id=11)
    scene = rt.Scene([instance])
    hit = oracle.trace(scene, _f3(2.0, 0.0, 3.0), _f3(0, 0, -1))
    assert hit.t == pytest.approx(2.0)
    assert int(hit.inst_id) == 11
    assert np.allclose(hit.position, [2.0, 0.0, 1.0])
    assert np.allclose(hit.normal, [0.0, 0.0, 1.0])
    # ray record overload, facing from the other side flips the normal
    upward = rt.Ray(_f3(2.0, 0.0, -3.0), _f3(0, 0, 1), tmax=10.0)
    rising = oracle.trace(scene, upward)
    assert rising and np.allclose(rising.normal, [0.0, 0.0, -1.0])
    # inclusive window endpoints
    assert oracle.trace(scene, _f3(2, 0, 3), _f3(0, 0, -1), 2.0, 2.0)
    assert not oracle.trace(scene, _f3(2, 0, 3), _f3(0, 0, -1), 1e-3, 1.999)
    # transform-only refit moves the hit without rebuilding the primitive
    move[:3, 3] = (4.0, 0.0, 0.0)
    instance.transform = move
    moved = oracle.trace(scene, _f3(4.0, 0.0, 3.0), _f3(0, 0, -1))
    assert moved and moved.t == pytest.approx(2.0)


def test_heterogeneous_prims_report_list_prim_id_and_instance_id():
    prims = [WeightedSphere([0, 0, 1], 0.25, 0.5), Box([-0.5, -0.5, -0.5],
                                                        [0.5, 0.5, 0.5])]
    move = np.eye(4, dtype=np.float32)
    move[0, 3] = 2.0
    first = rt.Instance(prims, transform=move, id=21)
    second = rt.Instance(Box([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]), id=22)
    scene = rt.Scene([first, second])
    hit_sphere = oracle.trace(scene, _f3(2.0, 0.0, 3.0), _f3(0, 0, -1))
    assert hit_sphere
    assert int(hit_sphere.prim_id) == 0 and int(hit_sphere.inst_id) == 21
    assert hit_sphere.t == pytest.approx(1.75)
    assert np.allclose(hit_sphere.uv, [1.0, 1.0])
    hit_box = oracle.trace(scene, _f3(1.6, 0.0, 3.0), _f3(0, 0, -1))
    assert hit_box
    assert int(hit_box.prim_id) == 1 and int(hit_box.inst_id) == 21
    hit_second = oracle.trace(scene, _f3(0.0, 0.0, 3.0), _f3(0, 0, -1))
    assert hit_second and int(hit_second.prim_id) == 0
    assert int(hit_second.inst_id) == 22


def test_singular_instance_transform_error_is_uniform_across_pack_and_oracle():
    singular = np.zeros((4, 4), dtype=np.float32)
    prim = CountingSphere()
    scene = rt.Scene([rt.Instance(prim, transform=singular)])
    with pytest.raises(ValueError) as rebuild:
        prim_pack.build_prim_pack(scene, "python", rt.Action.REBUILD, None)
    message = str(rebuild.value)
    assert "primitive CountingSphere" in message
    assert "position 0" in message and "singular" in message
    with pytest.raises(ValueError) as nearest:
        oracle.trace(scene, _f3(0, 0, 3), _f3(0, 0, -1))
    with pytest.raises(ValueError) as any_hit:
        oracle.trace_any(scene, _f3(0, 0, 3), _f3(0, 0, -1))
    assert str(nearest.value) == message
    assert str(any_hit.value) == message
    # The refit path raises the very same formatted refusal.
    instance = rt.Instance(CountingSphere())
    refit_scene = rt.Scene([instance])
    pack = prim_pack.build_prim_pack(refit_scene, "python", rt.Action.REBUILD, None)
    instance.transform = singular
    with pytest.raises(ValueError) as refit:
        prim_pack.build_prim_pack(refit_scene, "python", rt.Action.REFIT, pack)
    assert str(refit.value) == message

