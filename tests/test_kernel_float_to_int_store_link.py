"""A float-to-int store links on PoCL (K-21).

`out[i] = a[i] + 0.0` -- float32 in, int32 out, one of the most ordinary lines a user writes --
failed to LINK on the PoCL CPU device with `__fixsfti` undefined. pocl's Windows build does
not carry the compiler runtime's float-to-int conversion helper, and the store was emitted as
a double cast, `(int)(long long)(expr)`: for an integer source the inner hop is a no-op, but
for a float source it is a float-to-64-bit-integer conversion, the call that needs the helper.

Three things compounded it, and this file pins all three: `clBuildProgram` returned success
(pocl defers the native link), the failure surfaced at the enqueue as an unrelated
`CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST`, and no test ran a float-to-int store on PoCL.

The fix is the direct cast for a float source. The hop stays for every integer source, where
it performs the reduction the wrap needs; it is only the float-to-64-bit conversion that
PoCL lacks.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import kernel


@kernel
def float_to_int32(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + 0.0


@kernel
def float_to_int64(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] * 1.5


@kernel
def float_to_uint8(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] * 100.0


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint8], ids=["int32", "int64", "uint8"])
def test_a_float_to_int_store_answers_on_every_backend(backend, dtype):
    """The defect itself: PoCL failed to link; every backend must answer the value.

    The expected values are built with numpy's own ITEM ASSIGNMENT (`holder[:] =
    values`) rather than `astype`: on aarch64 numpy 2.x the two disagree for a
    negative float into an unsigned slot (astype saturates to 0, assignment keeps
    the C wrap -- 255), and the package's rule everywhere is the wrap, which is
    what both the interpreter backend's plain store and the device's cast answer.
    On x86 the two spellings agree, so the values are unchanged there.
    """
    values = np.array([1.9, -1.9, 3.0], dtype=np.float32)
    out = np.zeros(3, dtype=dtype)
    float_to_int32[backend](values, out)
    expected = np.empty(3, dtype=dtype)
    expected[:] = values
    np.testing.assert_array_equal(out, expected)


def test_a_float_to_int64_store_answers_on_every_backend(backend):
    a = np.array([1.9, -1.9, 3.0], dtype=np.float32)
    out = np.zeros(3, dtype=np.int64)
    float_to_int64[backend](a, out)
    np.testing.assert_array_equal(out, np.array([2, -2, 4], dtype=np.int64))


def test_a_float_to_narrow_int_store_still_wraps(backend):
    """The direct cast keeps the wrap: 300 into a uint8 answers 44, -100 answers 156."""
    a = np.array([3.0, -1.0], dtype=np.float32)
    out = np.zeros(2, dtype=np.uint8)
    float_to_uint8[backend](a, out)
    np.testing.assert_array_equal(out, np.array([44, 156], dtype=np.uint8))


def test_the_generated_source_has_no_64_bit_hop_for_a_float_source(gpu_backend):
    """The structural fact the fix rests on, pinned where it lives.

    Read from the translator directly rather than from a cache file: the file also holds
    unrelated kernels from the same test module, and the hop is still correct for THEM.
    """
    a = np.array([1.9], dtype=np.float32)
    out = np.zeros(1, dtype=np.int32)
    float_to_int32[gpu_backend](a, out)
    import inspect

    from pygpgpu.kernel.translator.store_wrap import _StoreWrapMixin

    source = inspect.getsource(_StoreWrapMixin._wrap_for_store)
    assert "long long" in source, "the integer-source hop must stay"
    assert "is_float(source_type)" in source, (
        "a float source must take the direct cast, not the 64-bit hop")
