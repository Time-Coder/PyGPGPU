"""Custom primitives: Python backend launches, dirty epochs, refusals and cache identity."""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace, trace_any
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import prim_pack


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


# ---------- python backend launch and dirty rebuild ----------


def test_python_kernel_traces_custom_primitives_and_rebuilds_on_dirty():
    prim = CountingSphere(dirty=True)
    move = np.eye(4, dtype=np.float32)
    move[0, 3] = 2.0
    instance = rt.Instance(prim, transform=move, id=9)
    scene = rt.Scene([instance])
    origins = _rays((2.0, 0.0, 3.0), (5.0, 0.0, 3.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros((2, 11), dtype=np.float32)
    shoot["python"](out, scene, origins, directions, 10.0)
    assert out[0, 0] == pytest.approx(2.0)
    assert out[0, 1] == 0.0 and out[0, 2] == 9.0
    assert np.allclose(out[0, 3:6], [0.0, 0.0, 1.0])
    assert np.allclose(out[0, 6:9], [2.0, 0.0, 1.0])
    assert out[1, 0] == -1.0
    assert prim.bounds_calls == 1
    assert prim.dirty is False
    # unchanged relaunch does not re-call bounds()
    shoot["python"](out, scene, origins, directions, 10.0)
    assert prim.bounds_calls == 1
    # mutating the primitive requires update() or dirty; then the pack rebuilds
    prim.center = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    prim.radius = 0.5
    prim.update()
    assert prim.dirty is True
    moved_out = np.zeros((2, 11), dtype=np.float32)
    shoot["python"](moved_out, scene, origins, directions, 10.0)
    assert moved_out[0, 0] == pytest.approx(1.5)
    assert prim.bounds_calls == 2
    assert prim.dirty is False
    # direct dirty assignment follows the same rebuild path
    prim.dirty = True
    shoot["python"](moved_out, scene, origins, directions, 10.0)
    assert prim.bounds_calls == 3
    assert prim.dirty is False
    # transform-only edit refits without calling bounds()
    prim.center = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    prim.dirty = True
    shoot["python"](moved_out, scene, origins, directions, 10.0)
    assert prim.bounds_calls == 4
    move[:3, 3] = (0.0, 0.0, 0.0)
    instance.transform = move
    origin_rows = _rays((0.0, 0.0, 3.0), (5.0, 0.0, 3.0))
    shoot["python"](moved_out, scene, origin_rows, directions, 10.0)
    assert prim.bounds_calls == 4
    assert moved_out[0, 0] == pytest.approx(1.5)


def test_python_trace_any_matches_primitive_windows():
    scene = rt.Scene([rt.Instance(CountingSphere(), id=1)])
    origins = _rays((0, 0, 3), (0, 0, 3), (5, 0, 3))
    directions = _rays((0, 0, -1), (0, 0, -1), (0, 0, -1))
    for tmax, expected in ((10.0, [1.0, 1.0, 0.0]), (1.5, [0.0, 0.0, 0.0])):
        out = np.zeros(3, np.float32)
        occluded["python"](out, scene, origins, directions, tmax)
        assert out.tolist() == expected


def test_dirty_epoch_is_tracked_per_scene_and_device():
    class Dev:
        def __init__(self, name):
            self.name = name

    dev_a, dev_b = Dev("a"), Dev("b")
    prim = CountingSphere(dirty=False)
    scene = rt.Scene([rt.Instance(prim)])
    assert scene.reconcile("python", dev_a) is rt.Action.REBUILD
    scene.reconciled("python", dev_a)
    assert scene.reconcile("python", dev_b) is rt.Action.REBUILD
    scene.reconciled("python", dev_b)
    prim.update()
    assert prim.dirty is True
    assert scene.reconcile("python", dev_a) is rt.Action.REBUILD
    scene.reconciled("python", dev_a)
    assert prim.dirty is False
    # device b has not consumed the epoch yet even though dirty was cleared
    assert scene.reconcile("python", dev_b) is rt.Action.REBUILD
    scene.reconciled("python", dev_b)
    assert scene.reconcile("python", dev_a) is rt.Action.NONE
    assert scene.reconcile("python", dev_b) is rt.Action.NONE
    # the same primitive shared by a second scene is also rebuilt there
    shared = CountingSphere(dirty=False)
    scene1 = rt.Scene([rt.Instance(shared)])
    scene2 = rt.Scene([rt.Instance(shared)])
    scene1.reconciled("python", dev_a)
    scene2.reconciled("python", dev_a)
    shared.update()
    assert scene1.reconcile("python", dev_a) is rt.Action.REBUILD
    scene1.reconciled("python", dev_a)
    assert shared.dirty is False
    assert scene2.reconcile("python", dev_a) is rt.Action.REBUILD


def test_transform_only_change_reconciles_to_refit():
    prim = CountingSphere(dirty=False)
    instance = rt.Instance(prim)
    scene = rt.Scene([instance])
    scene.reconciled("python", None)
    scene._states[scene._key("python", None)] = rt.SceneState.snapshot(scene.instances)
    assert scene.reconcile("python", None) is rt.Action.NONE
    move = np.eye(4, dtype=np.float32)
    move[0, 3] = 3.0
    instance.transform = move
    assert scene.reconcile("python", None) is rt.Action.REFIT


# ---------- refusals and unsupported state ----------


def test_unsupported_primitive_attribute_and_bounds_are_refused():
    class StringAttr(rt.Prim):
        def __init__(self):
            self.name = "sphere"

        def bounds(self):
            return (-1, -1, -1), (1, 1, 1)

        def intersect(self, ray):
            return rt.PrimHit(t=float(len(self.name)), normal=(0, 0, 1))

        def any_hit(self, ray):
            return True

    scene = rt.Scene([rt.Instance(StringAttr())])
    with pytest.raises((SyntaxError, TypeError, ValueError), match="name|structure member"):
        prim_pack.build_prim_pack(scene, "python", rt.Action.REBUILD, None)

    class BadBounds(rt.Prim):
        def bounds(self):
            return (0.0, 0.0), (1.0, 1.0)

        def intersect(self, ray):
            return None

        def any_hit(self, ray):
            return False

    scene = rt.Scene([rt.Instance(BadBounds())])
    with pytest.raises(ValueError, match="3-component"):
        prim_pack.build_prim_pack(scene, "python", rt.Action.REBUILD, None)

    class MissingAttr(rt.Prim):
        def bounds(self):
            return (-1, -1, -1), (1, 1, 1)

        def intersect(self, ray):
            return rt.PrimHit(t=self.ghost, normal=(0, 0, 1))

        def any_hit(self, ray):
            return True

    scene = rt.Scene([rt.Instance(MissingAttr())])
    with pytest.raises(AttributeError, match="ghost"):
        prim_pack.build_prim_pack(scene, "python", rt.Action.REBUILD, None)


def test_singular_instance_transform_is_refused_for_primitive_geometry():
    prim = CountingSphere()
    scene = rt.Scene([rt.Instance(prim, transform=np.zeros((4, 4), dtype=np.float32))])
    with pytest.raises(ValueError, match="singular"):
        prim_pack.build_prim_pack(scene, "python", rt.Action.REBUILD, None)


def test_lambda_callback_attribute_shape_is_refused():
    class LambdaPrim:
        def __init__(self):
            self.center = np.zeros(3, np.float32)
            self.intersect = lambda ray: None

        def bounds(self):
            return self.center - 1.0, self.center + 1.0

        def any_hit(self, ray):
            return False

    scene = rt.Scene([rt.Instance(LambdaPrim())])
    with pytest.raises(TypeError, match="plain Python method"):
        prim_pack.build_prim_pack(scene, "python", rt.Action.REBUILD, None)


_OUTER_WEIGHTS = np.array([0.2, 0.5], dtype=np.float32)


class OuterReadPrim(rt.Prim):
    def bounds(self):
        return (-1, -1, -1), (1, 1, 1)

    def intersect(self, ray):
        if _OUTER_WEIGHTS[0] > 0.0:
            return rt.PrimHit(t=1.0, normal=(0, 0, 1))
        return None

    def any_hit(self, ray):
        return True


@kernel
def touch_prim(out, scene):
    for i in range(out.shape[0]):
        h = trace(scene, float3(0, 0, 3), float3(0, 0, -1))
        out[i] = h.t if h else -1.0


def _first_compiling_backend():
    if _probe_backend("cuda"):
        return "cuda"
    if _probe_backend("hip"):
        from pygpgpu.rt import hiprt
        from pygpgpu.hip.oop.devices import Devices
        if hiprt.available(getattr(Devices[0], "arch", ""))[0]:
            return "hip"
    return None


def test_callback_outer_scope_state_is_refused_by_name():
    backend = _first_compiling_backend()
    if backend is None:
        pytest.skip("no CUDA/HIP device to translate custom primitive callbacks")
    scene = rt.Scene([rt.Instance(OuterReadPrim())])
    with pytest.raises(SyntaxError, match="outer-scope"):
        touch_prim[backend](np.zeros(1, np.float32), scene)


def test_callback_source_change_invalidates_kernel_cache(tmp_path: Path):
    backend = _first_compiling_backend()
    if backend is None:
        pytest.skip("no CUDA/HIP device to compile a custom primitive callback")
    source = '''import numpy as np
from pygpgpu import rt, sqrt

class TempPrim(rt.Prim):
    def __init__(self):
        self.center = np.zeros(3, dtype=np.float32)
        self.radius = 1.0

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
        return rt.PrimHit(t=2.0, normal=(0.0, 0.0, 1.0), uv=(%s))

    def any_hit(self, ray):
        return True
'''
    path = tmp_path / "prim_cache_mod.py"
    module_name = "prim_cache_mod"
    # Two edits of the same file can land in the same clock second with the same byte
    # size, and Python's timestamp-based .pyc check then reuses the first load's bytecode
    # (the stale-code trap, not what this test is about). Writing no bytecode keeps every
    # load reading the source text this test just wrote.
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        path.write_text(source % "1.0, 2.0", encoding="utf-8")
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        scene = rt.Scene([rt.Instance(module.TempPrim())])
        out = np.zeros((1, 2), np.float32)

        @kernel
        def shade_uv(out, scene):
            for i in range(out.shape[0]):
                h = trace(scene, float3(0, 0, 3), float3(0, 0, -1))
                if h:
                    out[i, 0] = h.uv[0]
                    out[i, 1] = h.uv[1]

        shade_uv[backend](out, scene)
        assert out.tolist() == [[1.0, 2.0]]
        assert len(shade_uv._cache) == 1
        # rewrite the callback source, load a fresh function object, keep the same module
        # identity so only the callback source changes the manifest digest
        sys.modules.pop(module_name, None)
        path.write_text(source % "3.0, 4.0", encoding="utf-8")
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        scene2 = rt.Scene([rt.Instance(module.TempPrim())])
        shade_uv[backend](out, scene2)
        assert out.tolist() == [[3.0, 4.0]]
        assert len(shade_uv._cache) == 2
    finally:
        sys.dont_write_bytecode = previous_bytecode
