"""A record array's attribute spelling works on the oracle too (K-34).

`rec[i]` on a numpy record array answers an `np.void`, which supports the subscript spelling
(`rec[i]["i"]`) but has no attribute access at all -- so `rec[i].i` raised
`AttributeError: 'numpy.void' object has no attribute 'i'` on the interpreter while every
device backend answered the value. A record array is one of the two shapes the package
documents for structures, and the attribute spelling is what a reader of numpy's own docs
reaches for.

This is the same family as K-27: the device is right and the oracle refuses a documented
spelling. The interpreter views the array as a subclass whose elements answer both spellings;
the view writes through to the caller's own memory, so the oracle's answer stays python's.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import kernel


@kernel
def read_record_attr(rec, out):
    for i in range(out.shape[0]):
        out[i] = rec[i].i + rec[i].f


@kernel
def read_record_subscript(rec, out):
    for i in range(out.shape[0]):
        out[i] = rec[i]["i"] + rec[i]["f"]


@kernel
def write_record_attr(rec):
    for i in range(rec.shape[0]):
        rec[i].i = rec[i].i * 2


@kernel
def write_record_subscript(rec):
    for i in range(rec.shape[0]):
        rec[i]["i"] = rec[i]["i"] * 2


def _records():
    rec = np.zeros(3, dtype=[("i", np.int32), ("f", np.float32)])
    rec["i"] = [1, 2, 3]
    rec["f"] = [1.5, 2.5, 3.5]
    return rec


def test_the_attribute_spelling_reads_on_the_oracle():
    """The defect itself: python raised AttributeError where every device answered."""
    out = np.zeros(3, dtype=np.float32)
    read_record_attr["python"](_records(), out)
    np.testing.assert_allclose(out, np.array([2.5, 4.5, 6.5], dtype=np.float32))


def test_both_spellings_agree_on_every_backend(backend):
    """The attribute and the subscript spelling are the same read."""
    out_attr = np.zeros(3, dtype=np.float32)
    out_sub = np.zeros(3, dtype=np.float32)
    read_record_attr[backend](_records(), out_attr)
    read_record_subscript[backend](_records(), out_sub)
    np.testing.assert_allclose(out_attr, out_sub)
    np.testing.assert_allclose(out_attr, np.array([2.5, 4.5, 6.5], dtype=np.float32))


@pytest.mark.parametrize("kernel_object", [write_record_attr, write_record_subscript],
                         ids=["attribute", "subscript"])
def test_a_field_store_reaches_the_caller(backend, kernel_object):
    """A store through either spelling lands in the caller's array, on every backend."""
    rec = _records()
    kernel_object[backend](rec)
    np.testing.assert_array_equal(rec["i"], np.array([2, 4, 6], dtype=np.int32))


def test_the_oracle_no_longer_raises_an_attribute_error():
    """The shape of the defect: an AttributeError from numpy's own `np.void`."""
    try:
        read_record_attr["python"](_records(), np.zeros(3, dtype=np.float32))
    except AttributeError as error:  # pragma: no cover - the regression this pins
        pytest.fail(f"the oracle still refuses the attribute spelling: {error}")
