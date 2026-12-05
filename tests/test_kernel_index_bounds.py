"""An index past a buffer's end: refused when provable, and never a write outside the view.

The defect (K-20): an atomic or plain index past the end of its buffer wrote into unknown
device memory and returned normally, so `bins[image[i]] += 1` with every value out of range
left `bins` untouched and no error. The mirror image was worse on the oracle: a NEGATIVE
index made the python backend write through numpy's wrap-around into the bytes BEFORE the
caller's view -- `atomic_add(bins, -2, 1)` on an 8-element view of a 24-element buffer
modified `big[14]`, data the caller never handed to the kernel.

Two things are pinned, and the boundary between them is the point:

- **A provable literal index is refused at translation**, with both numbers. Only the
  extents a launch already knows can be proven -- a private array created in the body has a
  constant shape, a work-group buffer's declared shape travels with its value, a baked shape
  is a literal -- so `scratch[8]` on `np.zeros(4)` refuses while `x[100]` on a parameter
  array does not: a parameter's extent is a launch value.
- **A data-driven index is still the caller's responsibility.** No per-access guard is
  emitted, which is what Taichi and Warp both do and say: Taichi "disables bounds checking
  by default and continues without generating a warning", and Warp treats an out-of-bounds
  access from invalid array contents as "a robustness issue rather than a vulnerability"
  because validating every access "adds computational cost". A guard would charge every
  kernel for the caller's own bug.

- **The interpreter must not corrupt memory the device leaves alone.** A negative atomic
  offset now drops the write on the python backend too, so the oracle agrees with every
  device instead of writing outside the caller's view.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import atomic_add, kernel


@kernel
def past_a_private_array(x):
    for i in range(x.shape[0]):
        scratch = np.zeros(4, dtype=np.int32)
        scratch[8] = x[i]
        x[i] = scratch[0]
    return x


@kernel
def in_range_private_array(x):
    for i in range(x.shape[0]):
        scratch = np.zeros(4, dtype=np.int32)
        scratch[3] = x[i]
        x[i] = scratch[3]
    return x


@kernel
def before_a_private_array(x):
    for i in range(x.shape[0]):
        scratch = np.zeros(4, dtype=np.int32)
        scratch[-9] = x[i]
        x[i] = scratch[0]
    return x


@kernel
def negative_index_from_the_end(x):
    for i in range(x.shape[0]):
        scratch = np.zeros(4, dtype=np.int32)
        scratch[-1] = x[i]
        x[i] = scratch[-1]
    return x


@kernel
def past_a_parameter_array(x):
    for i in range(x.shape[0]):
        x[100] = 1
    return x


@kernel
def data_driven_index(image, bins):
    for i in range(image.shape[0]):
        bins[image[i]] += 1


@kernel
def negative_atomic(bins):
    for i in range(1):
        atomic_add(bins, -2, 1)


def test_a_literal_index_past_a_known_extent_is_refused(gpu_backend):
    """`scratch[8]` on `np.zeros(4)`: provable before the launch, so refused with numbers."""
    with pytest.raises(SyntaxError) as caught:
        past_a_private_array[gpu_backend](np.arange(4, dtype=np.int32))
    message = str(caught.value)
    assert "8" in message and "4" in message, (
        f"the refusal must name both numbers, got: {message}")
    assert "past the end" in message


def test_a_literal_index_before_a_known_extent_is_refused(gpu_backend):
    """A negative index past the start names no element at all, so it is refused too."""
    with pytest.raises(SyntaxError) as caught:
        before_a_private_array[gpu_backend](np.arange(4, dtype=np.int32))
    assert "before the start" in str(caught.value)


def test_an_in_range_literal_index_still_runs(gpu_backend):
    """The check must not touch an index that is inside the extent."""
    values = np.arange(4, dtype=np.int32)
    answer = in_range_private_array[gpu_backend](values)
    np.testing.assert_array_equal(answer, values)


def test_a_from_the_end_index_still_folds(gpu_backend):
    """`scratch[-1]` is python's last element and keeps folding to the extent."""
    values = np.arange(4, dtype=np.int32)
    answer = negative_index_from_the_end[gpu_backend](values)
    np.testing.assert_array_equal(answer, values)


def test_a_parameter_array_index_is_left_to_the_caller(gpu_backend):
    """A parameter's extent is a launch value, so nothing can be proven: no refusal.

    This is the boundary the decision rests on -- a guard here would charge every access in
    every kernel for the caller's own bug, which is what Taichi and Warp both decline to do.
    """
    values = np.arange(4, dtype=np.int32)
    past_a_parameter_array[gpu_backend](values)


def test_a_data_driven_index_is_left_to_the_caller(gpu_backend):
    """`bins[image[i]]` is the caller's bounds, exactly as before."""
    image = np.arange(8, 16, dtype=np.int32)
    bins = np.zeros(8, dtype=np.int32)
    data_driven_index[gpu_backend](image, bins)
    np.testing.assert_array_equal(bins, np.zeros(8, dtype=np.int32))


def test_a_negative_atomic_index_does_not_write_outside_the_view(backend):
    """The oracle used to write through numpy's wrap-around into the bytes before the view."""
    big = np.zeros(24, dtype=np.int32)
    view = big[8:16]
    negative_atomic[backend](view)
    assert view.tolist() == [0] * 8, "the view must be untouched"
    assert big.tolist() == [0] * 24, (
        f"a negative atomic offset wrote outside the caller's view: {big.tolist()}")


def test_a_negative_atomic_index_agrees_with_every_device(backend):
    """The devices always dropped the write; the interpreter now drops it too."""
    big = np.zeros(24, dtype=np.int32)
    view = big[8:16]
    negative_atomic[backend](view)
    assert not big.any(), (
        f"'{backend}' left bytes outside the view modified: {big.tolist()}")
