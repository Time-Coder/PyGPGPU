"""``Scene.trace`` / ``Scene.trace_any``: the OOP shorthand for the two builtins.

On the host the methods run the interpreter oracle; inside a ``@kernel`` body the
translator recognizes ``scene.trace(...)`` as the same builtin call ``trace(scene, ...)``
and lowers it through the selected backend (linear CUDA or the OptiX raygen program) with
no separate device spelling.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt
from pygpgpu.rt import oracle
from pygpgpu.rt.optix_tracer import available as optix_available

F3 = float3


def _scene(*, instances: int = 1, instance_id: int = 3) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    geometry = rt.Triangles(vertices, indices)
    placed = []
    for index in range(instances):
        move = np.eye(4, dtype=np.float32)
        move[0, 3] = float(index)
        placed.append(rt.Instance(geometry, transform=move, id=instance_id + index))
    return rt.Scene(placed)


def _rays(*points: "tuple[float, float, float]") -> np.ndarray:
    values = np.zeros(len(points), dtype=F3)
    for index, point in enumerate(points):
        values[index] = F3(*point)
    return values


def _plain(rays: np.ndarray) -> np.ndarray:
    return np.stack([rays["x"], rays["y"], rays["z"]], axis=1).astype(np.float32)


def test_host_scene_trace_and_trace_any_match_the_oracle():
    scene = _scene(instance_id=7)
    first = F3(0.25, 0.25, 1.0)
    second = F3(5.0, 5.0, 1.0)
    direction = F3(0.0, 0.0, -1.0)

    hit = scene.trace(first, direction)
    expected = oracle.trace(scene, first, direction)
    assert hit.hit == expected.hit == 1.0
    assert hit.t == pytest.approx(expected.t)
    assert int(hit.inst_id) == int(expected.inst_id) == 7

    miss = scene.trace(second, direction)
    assert not miss
    assert miss.t == float("inf")

    assert scene.trace_any(first, direction) is True
    assert scene.trace_any(second, direction) is False
    assert scene.trace_any(first, direction, tmax=0.5) is False
    assert scene.trace_any(first, direction, tmin=0.5, tmax=2.0) is True
    assert scene.trace(first, direction, tmax=0.5).hit == 0.0


def test_kernel_scene_methods_run_on_every_backend(backend):
    if backend not in ("python", "cuda"):
        pytest.skip(f"ray tracing has no {backend} implementation yet")

    @kernel
    def via_scene(out, scene, origins, directions):
        for i in range(out.shape[0]):
            h = scene.trace(origins[i], directions[i])
            out[i] = h.t if h else -1.0

    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros(2, np.float32)
    via_scene[backend](out, scene, origins, directions)
    assert out[0] == pytest.approx(1.0)
    assert out[1] == -1.0

    if backend == "cuda":
        usable, _reason = optix_available()
        if usable:
            meta = next(iter(via_scene._cache.values()))[8]
            assert meta["optix_enabled"] is True


def test_kernel_scene_trace_any_accepts_positional_and_keyword_window(backend):
    if backend not in ("python", "cuda"):
        pytest.skip(f"ray tracing has no {backend} implementation yet")

    @kernel
    def shadow(out, scene, origins, directions):
        for i in range(out.shape[0]):
            out[i, 0] = 1.0 if scene.trace_any(origins[i], directions[i], tmax=0.5) else 0.0
            out[i, 1] = 1.0 if scene.trace_any(
                origins[i], directions[i], 1e-3, 2.0) else 0.0

    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros((2, 2), np.float32)
    shadow[backend](out, scene, origins, directions)
    assert out.tolist() == [[0.0, 1.0], [0.0, 0.0]]


def test_a_scene_method_body_is_lowered_to_optix_when_available():
    usable, _reason = optix_available()
    if not usable:
        pytest.skip("OptiX is not usable here")
    from pygpgpu.kernel.decorator import _probe_backend

    if _probe_backend("cuda") is None:
        pytest.skip("no cuda device")

    @kernel
    def method_optix(out, scene, origins, directions):
        for i in range(out.shape[0]):
            h = scene.trace(origins[i], directions[i])
            out[i] = h.t if h else -1.0

    scene = _scene()
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros(2, np.float32)
    method_optix["cuda"](out, scene, origins, directions)
    meta = next(iter(method_optix._cache.values()))[8]
    assert meta["optix_enabled"] is True
    assert out[0] == pytest.approx(1.0)
    assert out[1] == -1.0
