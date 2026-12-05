"""G-17: a creation's device buffer is initialized once, at instantiation.

The plan freezes a creation's shape and dtype, and the oracle builds a fresh
`np.zeros` per call (`empty` reads as zeros, whose answer must not depend on
uninitialized memory) -- but the executor allocated its graph-lifetime buffer
with the driver's raw allocator and never wrote a byte, so the device read
whatever pages the allocation landed on. A fresh allocation that happened to
land on zeroed pages passed, which is why single runs looked correct while
repeated ones read garbage. The executor now writes the oracle's answer once at
instantiation: `np.zeros` as zeros, `np.full` as its fill value.
"""
import numpy as np

from pygpgpu import graph, kernel
from _helpers.test_graph_defects_helpers import _device


@kernel
def fill(out):
    for i in range(out.shape[0]):
        out[i] = 1.0


@kernel
def copy(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]


@kernel
def add_value(a, v, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + v


def test_g17_a_zeros_creation_reads_zeros(gpu_backend):
    """`tmp = np.zeros(...)` reads zeros on the device, not the pages it landed on."""
    backend: str = _device(gpu_backend)

    @graph
    def g(out):
        tmp = np.zeros(4, dtype=np.float32)
        fill[(1, 4)](tmp)
        copy[(1, 4)](tmp, out)

    out = np.full(4, 7.0, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 1.0, dtype=np.float32))


def test_g17_the_answer_is_stable_across_repeated_calls(gpu_backend):
    """The pages-garbage shape showed up on the SECOND call: pin it explicitly."""
    backend: str = _device(gpu_backend)

    @graph
    def g(out):
        tmp = np.zeros(4, dtype=np.float32)
        copy[(1, 4)](tmp, out)

    out = np.full(4, 7.0, np.float32)
    for _round in range(4):
        out = np.full(4, 7.0, np.float32)
        g[backend](out)
        np.testing.assert_array_equal(out, np.zeros(4, dtype=np.float32))


def test_g17_a_full_creation_carries_its_fill(gpu_backend):
    """`np.full`'s fill value is what the device buffer holds, not just zeros."""
    backend: str = _device(gpu_backend)

    @graph
    def g(out):
        tmp = np.full(4, 2.5, dtype=np.float32)
        copy[(1, 4)](tmp, out)

    out = np.zeros(4, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 2.5, dtype=np.float32))


def test_g17_a_creation_fed_to_arithmetic_reads_its_fill(gpu_backend):
    """A scalar node argument composes with a filled creation's contents."""
    backend: str = _device(gpu_backend)

    @graph
    def g(out):
        tmp = np.full(4, 3.0, dtype=np.float32)
        add_value[(1, 4)](tmp, 1.0, out)

    out = np.zeros(4, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 4.0, dtype=np.float32))
