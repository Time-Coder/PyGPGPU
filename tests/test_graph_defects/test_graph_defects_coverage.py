"""G-04: a bracket smaller than the loop domain left elements unwritten.

The check is the plain launch path's own coverage rule, applied to the
node's frozen bracket and the compiled entry's launch dimensions.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel
from _helpers.test_graph_defects_helpers import _device


@kernel
def fill2(out):
    for i in range(out.shape[0]):
        out[i] = 2.0


def test_g04_a_small_bracket_is_refused(gpu_backend):
    """A bracket covering fewer work items than the loop traverses refuses."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out):
        fill2[(4,)](out)

    out = np.zeros(8, np.float32)
    with pytest.raises(ValueError, match="would never be visited"):
        pipeline[backend](out)


def test_g04_a_larger_bracket_covers(gpu_backend):
    """A bracket at or above the domain is fine; the bounds guard skips excess."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out):
        fill2[(4,)](out)

    out = np.zeros(2, np.float32)
    pipeline[backend](out)
    np.testing.assert_array_equal(out, np.full(2, 2.0, dtype=np.float32))


def test_g04_the_plain_call_refuses_the_same_shape(gpu_backend):
    """The check is the plain launch path's own rule -- the two agree."""
    backend: str = _device(gpu_backend)

    out = np.zeros(8, np.float32)
    with pytest.raises(ValueError, match="would never be visited"):
        fill2[backend][(4,)](out)


def test_g04_a_counted_domain_agrees_with_its_bracket(gpu_backend):
    """A counted domain (`range(n)` over a parameter) reads the call's n."""
    backend: str = _device(gpu_backend)

    @kernel
    def fill_counted(out, n):
        for i in range(n):
            out[i] = 2.0

    @graph
    def pipeline(out, n):
        fill_counted[(8,)](out, n)

    out = np.zeros(8, np.float32)
    pipeline[backend](out, np.int32(8))
    np.testing.assert_array_equal(out, np.full(8, 2.0, dtype=np.float32))
    # A shorter call with the same frozen bracket covers too little: the
    # counted domain's n is the call's own, and 4 work items cannot visit 8.
    with pytest.raises(ValueError, match="would never be visited"):
        pipeline[backend](np.zeros(8, np.float32), np.int32(16))
