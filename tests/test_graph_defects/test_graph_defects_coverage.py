"""G-04: a bracket smaller than the loop domain left elements unwritten.

The check is the plain launch path's own coverage rule, applied to the
node's frozen bracket and the compiled entry's launch dimensions. It must
fire whichever way the node's kernel was compiled -- by this warm-up, by
another graph, or by a plain call: the warm-up's already-compiled branch
once skipped the coverage facts, and a kernel compiled elsewhere then
never refused.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel
from _helpers.test_graph_defects_helpers import _device


def test_g04_a_small_bracket_is_refused(gpu_backend):
    """A bracket covering fewer work items than the loop traverses refuses."""
    backend: str = _device(gpu_backend)

    @kernel
    def fill(out):
        for i in range(out.shape[0]):
            out[i] = 2.0

    @graph
    def pipeline(out):
        fill[(4,)](out)

    out = np.zeros(8, np.float32)
    with pytest.raises(ValueError, match="would never be visited"):
        pipeline[backend](out)
    np.testing.assert_array_equal(out, np.zeros(8, dtype=np.float32))


def test_g04_a_larger_bracket_covers(gpu_backend):
    """A bracket at or above the domain is fine; the bounds guard skips excess."""
    backend: str = _device(gpu_backend)

    @kernel
    def fill(out):
        for i in range(out.shape[0]):
            out[i] = 2.0

    @graph
    def pipeline(out):
        fill[(4,)](out)

    out = np.zeros(2, np.float32)
    pipeline[backend](out)
    np.testing.assert_array_equal(out, np.full(2, 2.0, dtype=np.float32))


def test_g04_the_plain_call_refuses_the_same_shape(gpu_backend):
    """The check is the plain launch path's own rule -- the two agree."""
    backend: str = _device(gpu_backend)

    @kernel
    def fill(out):
        for i in range(out.shape[0]):
            out[i] = 2.0

    out = np.zeros(8, np.float32)
    with pytest.raises(ValueError, match="would never be visited"):
        fill[backend][(4,)](out)


def test_g04_refused_after_another_graph_compiled_the_kernel(gpu_backend):
    """A kernel ANOTHER GRAPH already compiled still refuses a small bracket.

    The warm-up's already-compiled branch used to skip the node's coverage
    facts (`_coverage_dims` stayed None), so both the instantiation's check
    and every call's re-run passed the node by: the launch wrote 4 of 8
    elements and returned. The refusal must not depend on which path put
    the kernel in the cache first.
    """
    backend: str = _device(gpu_backend)

    @kernel
    def fill(out):
        for i in range(out.shape[0]):
            out[i] = 2.0

    @graph
    def first(out):
        fill[(4,)](out)

    @graph
    def second(out):
        fill[(4,)](out)

    # The first graph compiles the kernel: the second graph's warm-up then
    # takes the already-compiled branch for its node.
    first[backend](np.zeros(4, np.float32))
    out = np.zeros(8, np.float32)
    with pytest.raises(ValueError, match="would never be visited"):
        second[backend](out)
    # The refusal fires before anything touches the device: the caller's
    # array keeps its zeros.
    np.testing.assert_array_equal(out, np.zeros(8, dtype=np.float32))


def test_g04_refused_after_a_plain_call_compiled_the_kernel(gpu_backend):
    """A kernel a PLAIN CALL already compiled still refuses a small bracket.

    Same warm-up skip branch, a different first compiler: the plain call's
    entry fits the node's layout, so the warm-up skips the prepare and the
    check must still come from the entry it finds.
    """
    backend: str = _device(gpu_backend)

    @kernel
    def fill(out):
        for i in range(out.shape[0]):
            out[i] = 2.0

    @graph
    def pipeline(out):
        fill[(4,)](out)

    fill[backend][(4,)](np.zeros(4, np.float32))
    out = np.zeros(8, np.float32)
    with pytest.raises(ValueError, match="would never be visited"):
        pipeline[backend](out)
    np.testing.assert_array_equal(out, np.zeros(8, dtype=np.float32))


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
