"""Custom primitive audit regressions: type-map identity and deferred dirty clearing."""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import prim_pack


class AuditSphere(rt.Prim):
    def __init__(self, dirty=False):
        self.center = np.zeros(3, dtype=np.float32)
        self.radius = 1.0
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
        b = ox * ray.direction[0] + oy * ray.direction[1] + oz * ray.direction[2]
        c = ox * ox + oy * oy + oz * oz - self.radius * self.radius
        disc = b * b - c
        if disc < 0.0:
            return None
        t = -b - np.sqrt(disc)
        if t < ray.tmin or t > ray.tmax:
            return None
        return rt.PrimHit(
            t=t,
            normal=((ox + ray.direction[0] * t) / self.radius,
                    (oy + ray.direction[1] * t) / self.radius,
                    (oz + ray.direction[2] * t) / self.radius),
            uv=(0.25, 0.75))

    def any_hit(self, ray):
        return self.intersect(ray) is not None


class WidthPrim(rt.Prim):
    def __init__(self):
        self.count = 3
        self.scale = 0.5
        self.bounds_calls = 0

    def bounds(self):
        self.bounds_calls += 1
        return (np.asarray([-1.0, -1.0, -1.0], np.float32),
                np.asarray([1.0, 1.0, 1.0], np.float32))

    def intersect(self, ray):
        if self.count > 0:
            return rt.PrimHit(t=self.scale, normal=(0.0, 0.0, 1.0))
        return None

    def any_hit(self, ray):
        return self.intersect(ray) is not None


@kernel
def _width_narrow(out, scene):
    for i in range(out.shape[0]):
        h = trace(scene, float3(0.0, 0.0, 3.0), float3(0.0, 0.0, -1.0))
        out[i] = h.t if h else -1.0


@kernel(int=np.int64, float=np.float64)
def _width_wide(out, scene):
    for i in range(out.shape[0]):
        h = trace(scene, float3(0.0, 0.0, 3.0), float3(0.0, 0.0, -1.0))
        out[i] = h.t if h else -1.0


def _compiling_backend():
    if _probe_backend("cuda"):
        return "cuda"
    if _probe_backend("hip"):
        from pygpgpu.rt import hiprt
        from pygpgpu.hip.oop.devices import Devices
        if hiprt.available(getattr(Devices[0], "arch", ""))[0]:
            return "hip"
    return None


def test_type_map_is_part_of_pack_manifest_and_kernel_identity():
    wide_map = {"int": "long", "float": "double"}
    prim = WidthPrim()
    scene = rt.Scene([rt.Instance(prim, id=3)])
    narrow_out = np.zeros(1, np.float32)
    wide_out = np.zeros(1, np.float32)
    _width_narrow["python"](narrow_out, scene)
    _width_wide["python"](wide_out, scene)
    _width_narrow["python"](narrow_out, scene)
    assert narrow_out[0] == pytest.approx(0.5)
    assert wide_out[0] == pytest.approx(0.5)
    assert prim.bounds_calls == 2
    narrow_pack = scene.prim_pack("python", None)
    wide_pack = scene.prim_pack("python", None, wide_map)
    assert narrow_pack is not None and wide_pack is not None
    assert narrow_pack is not wide_pack
    assert narrow_pack.type_map_key != wide_pack.type_map_key
    assert narrow_pack.signature != wide_pack.signature
    narrow_manifest = narrow_pack.manifest
    wide_manifest = wide_pack.manifest
    assert narrow_manifest is not None and wide_manifest is not None
    assert narrow_manifest.digest != wide_manifest.digest
    narrow_dtype = narrow_manifest.classes[0].struct_dtype
    wide_dtype = wide_manifest.classes[0].struct_dtype
    assert narrow_dtype.fields is not None and wide_dtype.fields is not None
    assert narrow_dtype["count"].itemsize == 4
    assert narrow_dtype["scale"].itemsize == 4
    assert wide_dtype["count"].itemsize == 8
    assert wide_dtype["scale"].itemsize == 8


def test_type_map_changes_device_kernel_cache_identity():
    backend = _compiling_backend()
    if backend is None:
        pytest.skip("no CUDA/HIP device to compile custom primitive callbacks")
    wide_map = {"int": "long", "float": "double"}
    scene = rt.Scene([rt.Instance(WidthPrim(), id=3)])
    narrow_out = np.zeros(1, np.float32)
    wide_out = np.zeros(1, np.float32)
    _width_narrow[backend](narrow_out, scene)
    _width_wide[backend](wide_out, scene)
    assert narrow_out[0] == pytest.approx(0.5)
    assert wide_out[0] == pytest.approx(0.5)
    assert len(_width_narrow._cache) == 1
    assert len(_width_wide._cache) == 1
    packs = list(scene._prim_packs.values())
    assert len(packs) == 2
    by_map = {pack.type_map_key: pack.manifest.digest for pack in packs}
    assert set(by_map) == {"", prim_pack.type_map_key(wide_map)}
    narrow_key = next(iter(_width_narrow._cache))
    wide_key = next(iter(_width_wide._cache))
    assert narrow_key != wide_key
    assert by_map[""] in narrow_key
    assert by_map[prim_pack.type_map_key(wide_map)] in wide_key
    assert prim_pack.type_map_key(wide_map) in wide_key


@kernel
def _hit_once(out, scene):
    for i in range(out.shape[0]):
        h = trace(scene, float3(0.0, 0.0, 3.0), float3(0.0, 0.0, -1.0))
        out[i] = h.t if h else -1.0


@kernel
def _fail_before_trace(out, scene, fail):
    for i in range(out.shape[0]):
        if fail:
            raise RuntimeError("simulated launch failure")
        h = trace(scene, float3(0.0, 0.0, 3.0), float3(0.0, 0.0, -1.0))
        out[i] = h.t if h else -1.0


def test_dirty_survives_python_launch_failure_and_rebuilds_on_retry():
    prim = AuditSphere(dirty=True)
    scene = rt.Scene([rt.Instance(prim, id=1)])
    out = np.zeros(1, np.float32)
    with pytest.raises(RuntimeError, match="simulated launch failure"):
        _fail_before_trace["python"](out, scene, True)
    assert prim.bounds_calls == 1
    assert prim.dirty is True
    _fail_before_trace["python"](out, scene, False)
    assert prim.bounds_calls == 2
    assert prim.dirty is False
    assert out[0] == pytest.approx(2.0)


@kernel
def _translate_refusal(out, scene, x):
    for i in range(out.shape[0]):
        out[i] = float(x.shape[-1])


def test_dirty_survives_translation_failure_and_rebuilds_on_retry():
    backend = _compiling_backend()
    if backend is None:
        pytest.skip("no CUDA/HIP device to translate custom primitive callbacks")
    prim = AuditSphere(dirty=True)
    scene = rt.Scene([rt.Instance(prim, id=1)])
    out = np.zeros(1, np.float32)
    with pytest.raises(SyntaxError, match="shape"):
        _translate_refusal[backend](out, scene, np.zeros((2, 3), np.float32))
    assert prim.bounds_calls == 1
    assert prim.dirty is True
    _hit_once[backend](out, scene)
    assert prim.bounds_calls == 2
    assert prim.dirty is False
    assert out[0] == pytest.approx(2.0)
