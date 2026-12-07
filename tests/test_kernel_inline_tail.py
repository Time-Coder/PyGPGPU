"""K-08: a local assigned after the block's last magic loop refuses.

The block is translated as a kernel body, so the statements after its last magic
loop are the host tail -- run in the launch's own namespace, where a plain-name
assignment binds a local the caller's frame never sees, while python reading the
same block as ordinary code would bind it. The refusal names the spellings that
reach the caller; a block's `return` is refused outright (see
`test_kernel_inline_kernels_refusals.py`), so the tail has no second channel out.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import inline, kernel


def test_a_local_assigned_after_the_loop_is_refused()->None:
    """The reference's exact K-08 reproducer: `total = 5.0` after the loop."""

    total:float = 0.0
    out:np.ndarray = np.zeros(4, dtype=np.float32)
    with pytest.raises(SyntaxError, match="host tail"):
        with inline, kernel(default_device="python"):
            for i in range(out.shape[0]):
                out[i] = 1.0
            total = 5.0
    assert total == 0.0


def test_an_augmented_tail_assignment_is_refused_too()->None:
    """`total += 1.0` is the same lost local, spelled in place."""

    total:float = 0.0
    out:np.ndarray = np.zeros(4, dtype=np.float32)
    with pytest.raises(SyntaxError, match="host tail"):
        with inline, kernel(default_device="python"):
            for i in range(out.shape[0]):
                out[i] = 1.0
            total += 1.0
    assert total == 0.0


def test_a_tail_element_store_still_reaches_the_caller(backend)->None:
    """`out[0] = 5.0` in the tail writes the caller's own array: no refusal."""

    out:np.ndarray = np.zeros(4, dtype=np.float32)
    a:np.ndarray = np.arange(4, dtype=np.float32)
    with inline, kernel(default_device=backend):
        for i in range(out.shape[0]):
            out[i] = a[i]
        out[0] = 5.0
    assert out.tolist() == [5.0, 1.0, 2.0, 3.0]
