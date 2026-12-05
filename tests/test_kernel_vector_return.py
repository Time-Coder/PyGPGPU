"""A vector BUILT in the body and returned: every backend answers the value (K-23).

`return float3(...)` raised `AttributeError: type object 'float3' has no attribute
'component_count'` on cuda alone. The cause was host-side, not device-side: the work-size
detection asked a trailing vector dimension for `.component_count()`, and CUDA/HIP's tables
hold pygf's COMPACT 3-component layouts, which have no such attribute -- while OpenCL's
padded classes do. So the shape was never mis-detected on any backend; cuda simply crashed
asking the question.

A `float3` returned from a helper is the README Mandelbrot's shape, and returning an
element read from a `float3` ARRAY already worked everywhere -- only the value BUILT in the
body failed.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, float4, kernel


@kernel
def build_float3(out):
    for i in range(1):
        return float3(1.5, 2.5, 3.5)


@kernel
def build_float4(out):
    for i in range(1):
        return float4(1.5, 2.5, 3.5, 4.5)


@kernel
def build_float3_from_input(a, out):
    for i in range(a.shape[0]):
        return float3(a[i], a[i] * 2.0, a[i] * 3.0)


def test_a_float3_built_in_the_body_is_returned(backend):
    """The reproducer: cuda raised an internal AttributeError, every other backend answered."""
    answer = build_float3[backend](np.zeros(1, dtype=np.float32))
    assert (answer.x, answer.y, answer.z) == (1.5, 2.5, 3.5)


def test_a_float4_built_in_the_body_is_returned(backend):
    """The width that already worked must keep working."""
    answer = build_float4[backend](np.zeros(1, dtype=np.float32))
    assert (answer.x, answer.y, answer.z, answer.w) == (1.5, 2.5, 3.5, 4.5)


def test_a_float3_built_from_input_is_returned(backend):
    """A vector built from data, not literals -- the helper-return shape."""
    a = np.array([2.0], dtype=np.float32)
    answer = build_float3_from_input[backend](a, np.zeros(1, dtype=np.float32))
    assert (answer.x, answer.y, answer.z) == (2.0, 4.0, 6.0)


def test_the_backends_agree_on_the_returned_vector(gpu_backend):
    """The oracle's value is the reference every device must match."""
    expected = build_float3["python"](np.zeros(1, dtype=np.float32))
    answer = build_float3[gpu_backend](np.zeros(1, dtype=np.float32))
    assert (answer.x, answer.y, answer.z) == (expected.x, expected.y, expected.z)


def test_no_backend_raises_an_internal_attribute_error(gpu_backend):
    """The defect's shape: an internal AttributeError from a host-side attribute lookup."""
    try:
        build_float3[gpu_backend](np.zeros(1, dtype=np.float32))
    except AttributeError as error:  # pragma: no cover - the regression this pins
        pytest.fail(f"'{gpu_backend}' raised an internal AttributeError: {error}")
