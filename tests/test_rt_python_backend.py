"""The ``python`` backend's answer to ``trace`` / ``trace_any``.

This test exercises the two builtins through a real ``@kernel`` body on the interpreter
backend: a Scene travels as an opaque argument (no structure is synthesized), the loop
runs serially, and each call reaches the brute-force oracle. It is the spelling the device
backends will have to reproduce, so it is pinned before any device path exists.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import kernel, rt, trace, trace_any


@kernel
def shade(out, scene, origins, directions):
    for i in range(out.shape[0]):
        hit = trace(scene, origins[i], directions[i])
        if hit:
            out[i] = hit.t
        else:
            out[i] = -1.0


@kernel
def occluded(out, scene, origins, directions):
    for i in range(out.shape[0]):
        if trace_any(scene, origins[i], directions[i], 1e-3, 10.0):
            out[i] = 1.0
        else:
            out[i] = 0.0


def _scene() -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    return rt.Scene([rt.Instance(rt.Triangles(vertices, indices))])


def test_trace_runs_from_a_kernel_body_on_the_python_backend():
    origins = np.array([[0.25, 0.25, 1.0], [2.0, 2.0, 1.0]], dtype=np.float32)
    directions = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    out = np.zeros(2, dtype=np.float32)
    shade["python"](out, _scene(), origins, directions)
    assert out[0] == pytest.approx(1.0)
    assert out[1] == pytest.approx(-1.0)


def test_trace_any_runs_from_a_kernel_body_on_the_python_backend():
    origins = np.array([[0.25, 0.25, 1.0], [2.0, 2.0, 1.0]], dtype=np.float32)
    directions = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    out = np.zeros(2, dtype=np.float32)
    occluded["python"](out, _scene(), origins, directions)
    assert out.tolist() == [1.0, 0.0]
