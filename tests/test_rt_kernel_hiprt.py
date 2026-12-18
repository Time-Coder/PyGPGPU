"""HIP RT backend for ``trace`` / ``trace_any``.

HIP kernels traverse a host-built HIP RT scene; these tests pin the binding
layout against the installed headers, the shared hit contract, per-scene
reconciliation (transform refit vs geometry rebuild), and the named refusal when
HIP RT is unavailable on a HIP machine.
"""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

from pygpgpu import float3, get_global_id, kernel, rt, trace, trace_any
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import hiprt, hiprt_scene, oracle

F3 = float3


def _hip_device() -> "object | None":
    if not _probe_backend("hip"):
        return None
    from pygpgpu.hip.oop.devices import Devices

    return Devices[0]


def _hip_ready() -> bool:
    device = _hip_device()
    if device is None:
        return False
    usable, _reason = hiprt.available(getattr(device, "arch", ""))
    return bool(usable)


def _scene(*, instance_id: int = 3) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    return rt.Scene([rt.Instance(rt.Triangles(vertices, indices), id=instance_id)])


def _rays(*points: "tuple[float, float, float]") -> np.ndarray:
    values = np.zeros(len(points), dtype=F3)
    for index, point in enumerate(points):
        values[index] = F3(*point)
    return values


@kernel
def record_hip(out, scene, origins, directions):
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
            out[i, 8] = 1.0
        else:
            out[i, 0] = -1.0
            out[i, 8] = 0.0


@kernel
def any_hit_hip(out, scene, origins, directions, tmax):
    for i in range(out.shape[0]):
        out[i] = 1.0 if trace_any(scene, origins[i], directions[i], 1e-3, tmax) else 0.0


@kernel
def ray_hip(out, scene, origins, directions):
    for i in range(out.shape[0]):
        ray = rt.Ray(origins[i], directions[i])
        a = trace(scene, ray)
        b = scene.trace(ray)
        out[i, 0] = a.t if a else -1.0
        out[i, 1] = b.t if b else -1.0


def helper_trace(scene, origin, direction):
    h = trace(scene, origin, direction)
    return h.t if h else -1.0


@kernel
def helper_hip(out, scene, origins, directions):
    for i in range(out.shape[0]):
        out[i] = helper_trace(scene, origins[i], directions[i])


@kernel
def two_scenes_hip(out, first, second, origins, directions):
    for i in range(out.shape[0]):
        a = trace(first, origins[i], directions[i])
        b = second.trace(origins[i], directions[i])
        out[i, 0] = a.t if a else -1.0
        out[i, 1] = b.t if b else -1.0


@kernel(domain="out")
def gid_hip(out, scene, origins, directions):
    i = get_global_id(0)
    h = trace(scene, origins[i], directions[i])
    out[i] = h.t if h else -1.0


@kernel
def plain_scene_hip(out, scene):
    for i in range(out.shape[0]):
        out[i] = 1.0


@kernel
def unavailable_trace_hip(out, scene):
    h = trace(scene, F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
    out[0] = h.t if h else -1.0


@kernel
def empty_scene_hip(out, scene):
    h = trace(scene, F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
    out[0] = h.t if h else -1.0


def test_hiprt_binding_layouts_match_the_headers():
    expected = {
        "context": 16, "options": 8, "geometry": 128,
        "instance": 16, "scene": 80, "frame": 64, "func_data_set": 16,
    }
    assert {key: value[0] for key, value in hiprt._LAYOUT_SIZES.items()} == expected
    assert {key: value[1] for key, value in hiprt._LAYOUT_SIZES.items()} == expected
    assert hiprt._GeometryBuildInput.nodeList.offset == 56
    assert hiprt._GeometryBuildInput.primitive.offset == 8
    assert hiprt._SceneBuildInput.nodeList.offset == 32
    assert hiprt._SceneBuildInput.instanceCount.offset == 56
    assert hiprt._SceneBuildInput.frameType.offset == 64
    assert hiprt._HiprtInstance.data.offset == 8
    assert ctypes.sizeof(hiprt._TriangleMeshPrimitive) == 48
    assert ctypes.sizeof(hiprt._AABBListPrimitive) == 16
    assert hiprt._AABBListPrimitive.aabbs.offset == 0
    assert hiprt._AABBListPrimitive.aabbCount.offset == 8
    assert hiprt._AABBListPrimitive.aabbStride.offset == 12
    assert ctypes.sizeof(hiprt._FuncDataSet) == 16
    assert hiprt._FuncDataSet.intersectFuncData.offset == 0
    assert hiprt._FuncDataSet.filterFuncData.offset == 8


@pytest.mark.skipif(not _hip_ready(), reason="HIP RT is not usable on this machine")
def test_hiprt_trace_fields_and_windows_match_the_oracle():
    scene = _scene(instance_id=7)
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0), (0.75, 0.10, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros((3, 9), np.float32)
    record_hip["hip"](out, scene, origins, directions)
    for index in range(3):
        hit = oracle.trace(
            scene,
            np.array([origins[index].x, origins[index].y, origins[index].z]),
            np.array([directions[index].x, directions[index].y,
                      directions[index].z]))
        if not hit:
            assert out[index, 8] == 0.0
            assert out[index, 0] == -1.0
            continue
        assert out[index, 8] == 1.0
        assert out[index, 0] == pytest.approx(hit.t, abs=1e-5)
        assert out[index, 1:3].tolist() == [float(hit.prim_id), 7.0]
        assert np.allclose(out[index, 3:5], hit.uv, atol=1e-5)
        assert np.allclose(out[index, 5:8], hit.normal, atol=1e-5)
    blocked = np.zeros(2, np.float32)
    any_hit_hip["hip"](blocked, scene, origins[:2], directions[:2], 0.5)
    assert blocked.tolist() == [0.0, 0.0]
    any_hit_hip["hip"](blocked, scene, origins[:2], directions[:2], 2.0)
    assert blocked.tolist() == [1.0, 0.0]


@pytest.mark.skipif(not _hip_ready(), reason="HIP RT is not usable on this machine")
def test_hiprt_mirror_transform_ray_helper_two_scenes_and_gid():
    vertices, indices = rt.samples.unit_triangle()
    mirror = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
    mirrored = rt.Scene([rt.Instance(rt.Triangles(vertices, indices),
                                     transform=mirror, id=5)])
    origins = _rays((-0.25, 0.25, 1.0))
    directions = _rays((0.0, 0.0, -1.0))
    out = np.zeros((1, 9), np.float32)
    record_hip["hip"](out, mirrored, origins, directions)
    hit = oracle.trace(mirrored, np.array([-0.25, 0.25, 1.0]),
                       np.array([0.0, 0.0, -1.0]))
    assert out[0, 0] == pytest.approx(hit.t, abs=1e-5)
    assert out[0, 1:3].tolist() == [0.0, 5.0]
    assert np.allclose(out[0, 5:8], hit.normal, atol=1e-5)
    assert np.allclose(out[0, 3:5], hit.uv, atol=1e-5)

    scene = _scene(instance_id=3)
    out = np.zeros((1, 2), np.float32)
    miss_origins = _rays((-0.25, 0.25, 1.0))
    ray_hip["hip"](out, scene, miss_origins, directions)
    assert out[0, 0] == -1.0 and out[0, 1] == -1.0
    hit_origins = _rays((0.25, 0.25, 1.0))
    ray_hip["hip"](out, scene, hit_origins, directions)
    assert out[0].tolist() == pytest.approx([1.0, 1.0])

    helper_out = np.zeros(1, np.float32)
    helper_hip["hip"](helper_out, scene, hit_origins, directions)
    assert helper_out[0] == pytest.approx(1.0)

    second = rt.Scene([rt.Instance(
        rt.Triangles(vertices, indices),
        transform=np.array([[1, 0, 0, 1], [0, 1, 0, 0],
                            [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32),
        id=9)])
    pair = np.zeros((2, 2), np.float32)
    pair_origins = _rays((0.25, 0.25, 1.0), (1.25, 0.25, 1.0))
    pair_dirs = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    two_scenes_hip["hip"](pair, scene, second, pair_origins, pair_dirs)
    assert pair.tolist() == [[1.0, -1.0], [-1.0, 1.0]]

    gid_out = np.zeros(2, np.float32)
    gid_hip["hip"](gid_out, scene, pair_origins, pair_dirs)
    assert gid_out.tolist() == [1.0, -1.0]

    empty = np.zeros(1, np.float32)
    empty_scene_hip["hip"](empty, rt.Scene([]))
    assert empty.tolist() == [-1.0]


@pytest.mark.skipif(not _hip_ready(), reason="HIP RT is not usable on this machine")
def test_hiprt_refits_transforms_and_rebuilds_geometry():
    device = _hip_device()
    assert device is not None
    vertices, indices = rt.samples.unit_triangle()
    move = np.eye(4, dtype=np.float32)
    scene = rt.Scene([rt.Instance(rt.Triangles(vertices, indices),
                                  transform=move.copy(), id=3)])
    origins = _rays((0.25, 0.25, 1.0))
    directions = _rays((0.0, 0.0, -1.0))
    out = np.zeros((1, 9), np.float32)
    record_hip["hip"](out, scene, origins, directions)
    assert out[0, 0] == pytest.approx(1.0)
    binding = hiprt_scene.scene_binding(scene, "hip", device)
    assert isinstance(binding, hiprt_scene.HiprtSceneBinding)
    assert binding is scene.binding("hip", device)
    handle = binding.handle
    assert handle != 0

    move[2, 3] = -2.0
    scene.instances[0].transform = move
    out2 = np.zeros((1, 9), np.float32)
    record_hip["hip"](out2, scene, origins, directions)
    assert out2[0, 0] == pytest.approx(3.0)
    assert scene.binding("hip", device) is binding
    assert binding.handle == handle

    scene.instances[0].transform = np.eye(4, dtype=np.float32)
    changed = vertices.copy()
    changed[:, 2] = 0.5
    scene.instances[0].geometry = rt.Triangles(changed, indices)
    out3 = np.zeros((1, 9), np.float32)
    record_hip["hip"](out3, scene, origins, directions)
    assert out3[0, 0] == pytest.approx(0.5)
    rebuilt = scene.binding("hip", device)
    assert isinstance(rebuilt, hiprt_scene.HiprtSceneBinding)
    assert rebuilt is not binding
    assert binding.released


def test_hiprt_unavailable_refuses_trace_but_runs_a_plain_scene_kernel(monkeypatch):
    if _hip_device() is None:
        pytest.skip("no hip device")
    monkeypatch.setattr(hiprt, "available",
                        lambda arch=None: (False, "simulated missing HIP RT"))
    scene = _scene()
    plain = np.zeros(1, np.float32)
    plain_scene_hip["hip"](plain, scene)
    assert plain.tolist() == [1.0]
    with pytest.raises(SyntaxError, match="no hip implementation.*simulated missing HIP RT"):
        unavailable_trace_hip["hip"](np.zeros(1, np.float32), _scene())
