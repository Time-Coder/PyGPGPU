"""A float stored into an integer slot: the oracle stores the way the device does (K-27).

`image[i, 0] = 255 * color.r` -- the README Mandelbrot's last three lines -- stored 382.5
into a uint8. Every device answered 126 and the python backend raised
`OverflowError: Python integer 382 out of bounds for uint8`, so the ORACLE could not run a
documented example. The defect reference called the device's answer "clamping"; measured, it
is not: the C conversion truncates toward zero and then reduces modulo the destination's
width (382 -> 126, 300 -> 44, -1 -> 255), and this is what the interpreter now does too.

Only a FLOAT value is touched. An integer source keeps numpy's own behaviour, which is the
same modular wrap the device's integer store performs. A non-finite value answers 0: C
leaves the conversion of a value outside the destination's range undefined, and the
backends disagree with each other there (see K-21), so 0 is as defined as it can be made.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel


@kernel
def palette_store(a, image):
    for i in range(a.shape[0]):
        color = float3(a[i] * 1.0, a[i] * 2.0, a[i] * 3.0)
        image[i, 0] = 255 * color.r
        image[i, 1] = 255 * color.g
        image[i, 2] = 255 * color.b


@kernel
def store_one(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]


def test_the_mandelbrot_palette_store_runs_on_the_oracle():
    """The defect itself: python raised OverflowError where every device answered."""
    a = np.array([0.1, 0.5], dtype=np.float32)
    image = np.zeros((2, 3), dtype=np.uint8)
    palette_store["python"](a, image)  # must not raise
    assert image.tolist() == [[25, 51, 76], [127, 255, 126]]


def test_the_oracle_matches_every_device_on_the_palette_store(gpu_backend):
    """The oracle's answer is the reference: each device must agree with it, not the reverse."""
    a = np.array([0.1, 0.5], dtype=np.float32)
    expected = np.zeros((2, 3), dtype=np.uint8)
    palette_store["python"](a, expected)
    got = np.zeros((2, 3), dtype=np.uint8)
    palette_store[gpu_backend](a, got)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("value,dtype", [
    (300.0, np.uint8), (-1.0, np.uint8), (382.5, np.uint8), (1.9, np.int32),
    (-1.9, np.int32), (127.9, np.int8), (-129.5, np.int8),
], ids=["300-u8", "-1-u8", "382.5-u8", "1.9-i32", "-1.9-i32", "127.9-i8", "-129.5-i8"])
def test_the_oracle_matches_every_device(backend, value, dtype):
    """Truncate toward zero, then wrap modulo the width -- on the oracle and on every device."""
    src = np.array([value], dtype=np.float64)
    out = np.zeros(1, dtype=dtype)
    store_one[backend](src, out)
    reference = np.zeros(1, dtype=dtype)
    store_one["python"](src, reference)
    assert out[0] == reference[0], f"'{backend}' answered {out[0]}, the oracle {reference[0]}"


def test_a_float_inside_the_range_still_truncates_toward_zero():
    """The ordinary case is unchanged: 1.9 is 1 and -1.9 is -1."""
    out = np.zeros(2, dtype=np.int32)
    store_one["python"](np.array([1.9, -1.9], dtype=np.float64), out)
    assert out.tolist() == [1, -1]


@kernel
def store_int(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]


def test_an_integer_source_keeps_numpy_s_own_rule(gpu_backend):
    """Only a float value takes the new path; an integer store wraps, as it always did."""
    src = np.array([300], dtype=np.int32)
    reference = np.zeros(1, dtype=np.uint8)
    store_int["python"](src, reference)
    got = np.zeros(1, dtype=np.uint8)
    store_int[gpu_backend](src, got)
    assert reference[0] == 44, reference[0]
    assert got[0] == reference[0], f"'{gpu_backend}' answered {got[0]}, the oracle {reference[0]}"
