"""The magic loop's own index cannot be assigned (K-30).

The index is emitted as `const int i = <this work item's position>`, so `i = i + 1` reached
the DEVICE compiler -- "expression must be a modifiable lvalue" -- with the generated file
named and no position in the user's source. Every backend failed in a different compiler.

The refusal is the honest answer. Python rebinds the loop variable as an ordinary local, so
the reproducer's `i = i + 1` moves the local and the following `out[i] = -1.0` addresses an
element past the end -- python raises `IndexError`, which a device cannot do. Letting the
index be mutable would also let one work item write a NEIGHBOUR's element, the same reason
`out[i + 1] = out[i]` is refused (K-04). Reading the index, and aliasing it to another name
(`j = i`), are the spellings that work and stay legal.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import kernel


@kernel
def rebind_index(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]
        i = i + 1
        out[i] = -1.0


@kernel
def rebind_index_augmented(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]
        i += 1
        out[i] = -1.0


@kernel
def read_index(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + i


@kernel
def alias_index(a, out):
    for i in range(out.shape[0]):
        j = i
        out[j] = a[j]


@pytest.mark.parametrize("kernel_object", [rebind_index, rebind_index_augmented],
                         ids=["assign", "augmented"])
def test_rebinding_the_loop_index_is_refused(gpu_backend, kernel_object):
    """The refusal must come from the translator, naming the reason and the fix."""
    with pytest.raises(SyntaxError) as caught:
        kernel_object[gpu_backend](np.arange(4, dtype=np.float32),
                                   np.zeros(4, dtype=np.float32))
    message = str(caught.value)
    assert "magic loop's own index" in message, message
    assert "j = i" in message, "the message must name the aliasing spelling that works"


def test_reading_the_index_still_works(gpu_backend):
    """The normal case: the index is read, and every backend already matched python."""
    a = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    read_index[gpu_backend](a, out)
    np.testing.assert_allclose(out, a + np.arange(4, dtype=np.float32))


def test_aliasing_the_index_still_works(gpu_backend):
    """`j = i` is a separate local and stays legal."""
    a = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    alias_index[gpu_backend](a, out)
    np.testing.assert_allclose(out, a)


def test_the_oracle_raises_for_the_reproducer():
    """Why the refusal exists: python's own answer is an IndexError, not a value."""
    a = np.arange(3, dtype=np.float32)
    out = np.zeros(3, dtype=np.float32)
    with pytest.raises(IndexError):
        for i in range(out.shape[0]):
            out[i] = a[i]
            i = i + 1
            out[i] = -1.0
