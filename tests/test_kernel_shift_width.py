"""A shift count at or past the operand's width: one answer on every backend (K-19).

C leaves a shift by >= the width UNDEFINED, so each compiler invented one: an int32
`1 << 32` was 0 on python and cuda but 1 on hip and on both OpenCL runtimes, and `8 >> 32`
was 0 versus 8. Nothing reported it, and the count arrives as DATA -- the shape a hash, an
RNG or a bit-packer uses -- so one kernel answered different numbers per device.

The defined answer is numpy's, because numpy is what the python backend runs for the same
expression and the oracle is python's:

- a count inside `[0, width)` is the ordinary C operator, unchanged;
- a count at or past the width, or a negative one, answers `0` for `<<` and the sign fill
  for `>>` (`0` for a non-negative operand, `-1` for a negative one).

The width is the PROMOTED one: `np.int32(1) << np.int64(32)` is 4294967296 because the pair
promotes to 64 bits, and `np.int8(1) << np.int32(8)` is 256 because it promotes to 32. A
helper emitted per (operation, width) carries the rule (`translator/shifts.py`), which is
what makes the four backends agree rather than four compilers disagree.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import kernel


@kernel
def shift_left(a, k, out):
    for i in range(out.shape[0]):
        out[i] = a[i] << k[i]


@kernel
def shift_right(a, k, out):
    for i in range(out.shape[0]):
        out[i] = a[i] >> k[i]


@kernel
def shift_left_augmented(a, k, out):
    for i in range(out.shape[0]):
        out[i] = a[i]
        out[i] <<= k[i]


@kernel
def shift_right_augmented(a, k, out):
    for i in range(out.shape[0]):
        out[i] = a[i]
        out[i] >>= k[i]


@kernel
def shift_left_literal(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] << 32


def _wrap(value: int, bits: int, signed: bool = True) -> int:
    """Python's arbitrary-precision answer wrapped into `bits`, the store's own rule."""
    modulus = 1 << bits
    if signed:
        return ((value + (modulus >> 1)) % modulus) - (modulus >> 1)
    return value % modulus


def _want_left(value: int, count: int, bits: int, signed: bool = True) -> int:
    if count < 0 or count >= bits:
        return 0
    return _wrap(int(value) << count, bits, signed)


def _want_right(value: int, count: int, bits: int, signed: bool = True) -> int:
    if count < 0 or count >= bits:
        return 0 if (value >= 0 or not signed) else -1
    return _wrap(int(value) >> count, bits, signed)


def _run(kernel_object, a, k, dtype, backend):
    out = np.zeros(len(a), dtype=dtype)
    kernel_object[backend](np.asarray(a, dtype=dtype), np.asarray(k, dtype=np.int32), out)
    return out.tolist()


# The documented reproducer's exact rows: x = [1, 8, 1, -8], counts [32, 32, 33, 40].
DOCUMENTED_A = [1, 8, 1, -8]
DOCUMENTED_K = [32, 32, 33, 40]


def test_a_count_at_or_past_the_width_answers_the_same_everywhere(backend):
    """The reproducer: python and cuda said [0,0,0,-1], hip and opencl said [1,8,2,-1]."""
    # Left shift on rows 0 and 2, right shift on 1 and 3 -- the reproducer's own dispatch.
    left = _run(shift_left, DOCUMENTED_A[:1] + DOCUMENTED_A[2:3],
                DOCUMENTED_K[:1] + DOCUMENTED_K[2:3], np.int32, backend)
    right = _run(shift_right, DOCUMENTED_A[1:2] + DOCUMENTED_A[3:4],
                 DOCUMENTED_K[1:2] + DOCUMENTED_K[3:4], np.int32, backend)
    assert left == [0, 0], f"`<<` past the width answered {left} on '{backend}'"
    assert right == [0, -1], f"`>>` past the width answered {right} on '{backend}'"


@pytest.mark.parametrize("kernel_object,values,counts,bits,signed", [
    (shift_left, [1, 1, 8, -8, 1, 8, -8, 1],
     [31, 32, 31, 31, 33, 32, 40, -1], 32, True),
    (shift_right, [1, 1, 8, -8, 1, 8, -8, 1],
     [31, 32, 31, 31, 33, 32, 40, -1], 32, True),
    (shift_left, [1, 8, 1, 255], [32, 32, 31, 40], 32, False),
    (shift_right, [1, 8, 1, 255], [32, 32, 31, 40], 32, False),
    (shift_left, [1, 8, -8, 1], [32, 40, 63, 64], 64, True),
    (shift_right, [1, 8, -8, 1], [32, 40, 63, 64], 64, True),
])
def test_every_width_and_sign_answers_the_defined_rule(backend, kernel_object, values,
                                                       counts, bits, signed):
    """Every width, both signs, a negative count, and a count one below the width."""
    dtype = {32: np.uint32 if not signed else np.int32,
             64: np.int64}[bits]
    got = _run(kernel_object, values, counts, dtype, backend)
    want = [(_want_left if kernel_object is shift_left else _want_right)(
        value, count, bits, signed) for value, count in zip(values, counts)]
    assert got == want, f"'{backend}' answered {got}, the rule says {want}"


def test_a_count_inside_the_width_is_unchanged(backend):
    """The guard must not touch the ordinary case, which already agreed everywhere."""
    values = [1, 8, -8, 3]
    counts = [1, 2, 3, 4]
    got_left = _run(shift_left, values, counts, np.int32, backend)
    got_right = _run(shift_right, values, counts, np.int32, backend)
    assert got_left == [_want_left(v, k, 32) for v, k in zip(values, counts)]
    assert got_right == [_want_right(v, k, 32) for v, k in zip(values, counts)]


def test_the_augmented_spelling_takes_the_same_rule(backend):
    """`x <<= k` and `x >>= k` must not keep the bare operator the binary form dropped."""
    values = [1, 8, -8, 1]
    counts = [32, 32, 40, -1]
    got_left = _run(shift_left_augmented, values, counts, np.int32, backend)
    got_right = _run(shift_right_augmented, values, counts, np.int32, backend)
    assert got_left == [_want_left(v, k, 32) for v, k in zip(values, counts)]
    assert got_right == [_want_right(v, k, 32) for v, k in zip(values, counts)]


def test_a_literal_count_takes_the_same_rule(backend):
    """A literal 32 on an int32 is the same out-of-range count, not a separate answer.

    The interpreter used to raise `OverflowError` here while every device answered, and
    opencl folded `<< 32` to a no-op: three answers for one spelling.
    """
    out = np.zeros(4, dtype=np.int32)
    shift_left_literal[backend](np.array([1, 8, -8, 3], dtype=np.int32), out)
    assert out.tolist() == [0, 0, 0, 0], (
        f"a literal `<< 32` on int32 answered {out.tolist()} on '{backend}'")


def test_the_promoted_width_decides_the_bound(backend):
    """A wider count widens the result, so a count past 32 is INSIDE an int64 shift."""
    values = [1, 1]
    counts = [32, 40]
    got = _run(shift_left, values, counts, np.int64, backend)
    assert got == [_want_left(v, k, 64) for v, k in zip(values, counts)]
    assert got[0] == 4294967296, (
        "an int32 value shifted by an int64 count promotes to 64 bits, so 32 is in range")
