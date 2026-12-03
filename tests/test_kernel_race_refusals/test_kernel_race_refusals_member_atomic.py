"""K-09: an augmented store to a structure member is the device atomic.

`p.count += 1` and `self.count += 1` name a field of ONE structure shared by
every work item, so the update is a read-modify-write on a launch-wide
location: the device atomic over the member's own address, the same answer
`global X += 1` already gives. An operator with no atomic counterpart refuses
with the reason, and the python backend runs the augmented store as written.
"""

import numpy as np
import pytest

from pygpgpu import kernel

# ---------------------------------------------------------------------------
# K-09: an augmented store to a structure member is the device atomic
# ---------------------------------------------------------------------------

class _Counter:
    def __init__(self):
        self.count = 0
        self.mass = 0.0


def test_k09_a_member_augassign_is_the_atomic(gpu_backend):
    """`p.count += 1` in the loop compiles and answers python's total."""

    @kernel
    def k(p, x):
        for i in range(x.shape[0]):
            p.count += 1

    p = _Counter()
    k[gpu_backend](p, np.ones(4, np.int32))
    assert p.count == 4


def test_k09_a_receiver_member_augassign_is_the_atomic(gpu_backend):
    """`self.count += 1` is the same launch-wide update, atomically."""

    class Holder:
        def __init__(self):
            self.count = 0

        @kernel
        def fill(self, x):
            for i in range(x.shape[0]):
                self.count += 1

    h = Holder()
    h.fill[gpu_backend](np.ones(4, np.int32))
    assert h.count == 4


def test_k09_a_float_member_accumulates(gpu_backend):
    """`p.mass += x[i]` rides the portable float CAS helper."""

    @kernel
    def k(p, x):
        for i in range(x.shape[0]):
            p.mass += x[i]

    p = _Counter()
    k[gpu_backend](p, np.arange(4, dtype=np.float32))
    assert p.mass == 6.0


def test_k09_the_python_backend_still_runs_the_body():
    """The interpreter backend runs the augmented store as written."""

    @kernel
    def k(p, x):
        for i in range(x.shape[0]):
            p.count += 1

    p = _Counter()
    k["python"](p, np.ones(4, np.int32))
    assert p.count == 4


def test_k09_an_operator_with_no_atomic_is_refused(gpu_backend):
    """`p.count *= 2` has no device atomic: refused with the reason."""

    @kernel
    def k(p, x):
        for i in range(x.shape[0]):
            p.count *= 2

    p = _Counter()
    with pytest.raises(SyntaxError, match="no device atomic"):
        k[gpu_backend](p, np.ones(4, np.int32))
