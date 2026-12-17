"""OptiX body-shape coverage: gid-style bodies, multi-pass bodies and named fallbacks."""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, get_global_id, kernel, rt, trace
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import optix_tracer

F3 = float3


def _scene() -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    return rt.Scene([rt.Instance(rt.Triangles(vertices, indices), id=3)])


def _rays(*points: "tuple[float, float, float]") -> np.ndarray:
    values = np.zeros(len(points), dtype=F3)
    for index, point in enumerate(points):
        values[index] = F3(*point)
    return values


def _optix_ready() -> bool:
    usable, _reason = optix_tracer.available()
    return bool(usable and _probe_backend("cuda"))


def _meta(kernel_object: object) -> dict:
    entries = list(getattr(kernel_object, "_cache").values())
    assert entries
    return entries[0][8]


@kernel(domain="out")
def gid_trace(out, scene, origins, directions):
    i = get_global_id(0)
    h = trace(scene, rt.Ray(origins[i], directions[i]))
    out[i] = h.t if h else -1.0


@kernel
def bracket_trace(out, scene, origins, directions):
    i = get_global_id(0)
    h = trace(scene, origins[i], directions[i])
    out[i] = h.t if h else -1.0


def test_gid_domain_trace_matches_oracle_and_uses_optix():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros(2, np.float32)
    gid_trace["python"](out, _scene(), origins, directions)
    assert out.tolist() == pytest.approx([1.0, -1.0])
    out[:] = 0.0
    gid_trace["cuda"](out, _scene(), origins, directions)
    assert out.tolist() == pytest.approx([1.0, -1.0])
    if _optix_ready():
        meta = _meta(gid_trace)
        assert meta["optix_enabled"] is True
        assert meta["optix_reason"] == ""


def test_gid_bracket_trace_matches_oracle_and_uses_optix():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    out = np.zeros(2, np.float32)
    bracket_trace[(1, 2)](out, _scene(), origins, directions)
    assert out.tolist() == pytest.approx([1.0, -1.0])
    if _optix_ready():
        assert _meta(bracket_trace)["optix_enabled"] is True


@kernel
def trace_two_pass(temporary, out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = h.t if h else -1.0
    for i in range(temporary.shape[0]):
        temporary[i] = out[i] * 2.0


@kernel
def trace_two_pass_gap(out, scene, origins, directions, scale):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = h.t if h else -1.0
    scale = scale + 1.0
    for i in range(out.shape[0]):
        out[i] = out[i] * scale


def test_multi_phase_body_runs_each_pass_under_optix():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    temporary = np.zeros(2, np.float32)
    out = np.zeros(2, np.float32)
    trace_two_pass["cuda"](temporary, out, _scene(), origins, directions)
    assert out.tolist() == pytest.approx([1.0, -1.0])
    assert temporary.tolist() == pytest.approx([2.0, -2.0])
    if _optix_ready():
        meta = _meta(trace_two_pass)
        assert meta["optix_enabled"] is True
        assert len(meta["optix_phase_sources"]) == 2
    scaled = np.zeros(2, np.float32)
    trace_two_pass_gap["cuda"](scaled, _scene(), origins, directions, 2.0)
    assert scaled.tolist() == pytest.approx([3.0, -3.0])
    if _optix_ready():
        assert _meta(trace_two_pass_gap)["optix_enabled"] is True
        assert len(_meta(trace_two_pass_gap)["optix_phase_sources"]) == 2
    scaled_py = np.zeros(2, np.float32)
    trace_two_pass_gap["python"](scaled_py, _scene(), origins, directions, 2.0)
    assert scaled_py.tolist() == pytest.approx([3.0, -3.0])


def test_multi_phase_body_runs_each_pass_non_blocking():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    origins = _rays((0.25, 0.25, 1.0), (5.0, 5.0, 1.0))
    directions = _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0))
    temporary = np.zeros(2, np.float32)
    out = np.zeros(2, np.float32)
    future = trace_two_pass["cuda"].launch(
        temporary, out, _scene(), origins, directions)
    future.result(timeout=60)
    assert out.tolist() == pytest.approx([1.0, -1.0])
    assert temporary.tolist() == pytest.approx([2.0, -2.0])
    if _optix_ready():
        assert _meta(trace_two_pass)["optix_enabled"] is True
