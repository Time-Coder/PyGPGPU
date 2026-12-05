"""`np.array([Pair(...)], dtype=Pair)` builds a (3, 2) array, not a struct array (K-33).

Numpy reads each `Pair` instance as a SEQUENCE and lays its members out as a row, so a
3-element list of 2-member structures becomes a (3, 2) array of one-field records and
`rows[0]` is a sub-array rather than a structure. Every device then refused `rows[i].i` with
"too few indices for 'rows'", and the python backend raised `ValueError: setting an array
element with a sequence` on the same line -- two different errors, neither mentioning that
the array was built wrong.

The refusal names the construction and the spelling that works: `np.zeros(n, dtype=Pair)`
filled element by element (what example 14 uses), or `np.array(..., dtype=np.dtype(Pair))`.
"""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

from pygpgpu import kernel


class Pair(ctypes.Structure):
    _fields_ = [("i", ctypes.c_int), ("f", ctypes.c_float)]


@kernel
def read_pair_field(rows, out):
    for i in range(out.shape[0]):
        out[i] = rows[i].i


@kernel
def read_pair_subscript(rows, out):
    for i in range(out.shape[0]):
        out[i] = rows[i]["i"]


def test_numpy_builds_a_2d_array_from_a_list_of_structures():
    """The trap itself, pinned so the refusal's premise cannot rot."""
    rows = np.array([Pair(1, 1.5), Pair(2, 2.5), Pair(3, 3.5)], dtype=Pair)
    assert rows.shape == (3, 2), rows.shape


def test_the_misbuilt_array_is_refused_naming_the_construction(gpu_backend):
    """One refusal that says what numpy did, not two unrelated errors.

    A `ValueError`, not a `SyntaxError`: this is a wrong *value* for an argument, and the
    launch trims it to the caller's frame the way it trims a SyntaxError.
    """
    rows = np.array([Pair(1, 1.5), Pair(2, 2.5), Pair(3, 3.5)], dtype=Pair)
    out = np.zeros(3, dtype=np.int32)
    with pytest.raises(ValueError) as caught:
        read_pair_field[gpu_backend](rows, out)
    message = str(caught.value)
    assert "(3, 2)" in message, f"the refusal must name the shape, got: {message}"
    assert "np.zeros(" in message, "the refusal must name the spelling that works"
    assert "too few indices" not in message, (
        "the refusal must name the construction, not the subscript that failed")


def test_a_properly_built_struct_array_still_works(gpu_backend):
    """`np.zeros(n, dtype=Pair)` filled element by element is the documented spelling."""
    rows = np.zeros(3, dtype=Pair)
    for index in range(3):
        rows[index]["i"] = index + 1
    out = np.zeros(3, dtype=np.int32)
    read_pair_field[gpu_backend](rows, out)
    np.testing.assert_array_equal(out, np.array([1, 2, 3], dtype=np.int32))


def test_a_dtype_object_builds_the_right_shape():
    """The other working spelling: `np.dtype(Pair)` has `.fields`, so numpy keeps the rows."""
    rows = np.array([Pair(1, 1.5), Pair(2, 2.5), Pair(3, 3.5)], dtype=np.dtype(Pair))
    assert rows.shape == (3,), rows.shape
