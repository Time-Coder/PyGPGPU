"""G-01 and G-02: the warm-up compiled without executing, and the executor
cache matches a node's kernel by layout AND element dtype.

`G-01`'s tests read the FIRST call's result on purpose -- the extra run the
old warm-up made happened only on the call that built an executor.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel
from pygpgpu import (atomic_add, barrier, blockIdx, get_local_id,
                     local_array_per_group)
from _helpers.test_graph_defects_helpers import _device


@kernel
def bump(a):
    for i in range(a.shape[0]):
        a[i] += 1.0


@kernel
def fill2(out):
    for i in range(out.shape[0]):
        out[i] = 2.0


@kernel
def fill_i(out):
    for i in range(out.shape[0]):
        out[i] = 3


# ---------------------------------------------------------------------------
# G-01: the first call ran every node kernel one extra time
# ---------------------------------------------------------------------------


def test_g01_warm_up_runs_no_kernel(gpu_backend):
    """The executor-building call answers the kernel's effect exactly once.

    The warm-up used to launch every node's kernel for real on the caller's
    own arrays before the graph launched them, so the first call (the one
    that built an executor) doubled the effect and every later call was
    correct. The warm-up now compiles only -- nothing runs outside the
    graph's own launch.
    """
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(a):
        bump[(1, 4)](a)

    a = np.zeros(4, np.float32)
    # The FIRST call: this is the one whose executor build used to run the
    # kernel once before the graph did.
    pipeline[backend](a)
    np.testing.assert_array_equal(a, np.full(4, 1.0, dtype=np.float32))
    # A later call on the same executor is unchanged by the fix, but the
    # contract holds there too.
    pipeline[backend](a)
    np.testing.assert_array_equal(a, np.full(4, 2.0, dtype=np.float32))


def test_g01_atomic_sum_is_counted_once(gpu_backend):
    """The doubling also hit an atomic sum: four ones summed to eight."""
    backend: str = _device(gpu_backend)

    @kernel
    def acc(x, total):
        for i in range(x.shape[0]):
            total[0] += x[i]

    @graph
    def pipeline(x, total):
        acc[(1, 4)](x, total)

    x = np.ones(4, np.float32)
    total = np.zeros(1, np.float32)
    pipeline[backend](x, total)
    assert float(total[0]) == 4.0


def test_g01_shared_histogram_counts_once(gpu_backend):
    """The doubling also hit a shared-memory histogram: every bin counted twice."""
    backend: str = _device(gpu_backend)

    @kernel
    def hist(x, bins):
        shared = local_array_per_group(2, np.int32)
        lane = int(x[get_local_id(0)]) % 2
        if get_local_id(0) == 0:
            shared[blockIdx][0] = 0
            shared[blockIdx][1] = 0
        barrier()
        atomic_add(shared[blockIdx], lane, 1)
        barrier()
        if get_local_id(0) == 0:
            atomic_add(bins, (blockIdx.x, 0), shared[blockIdx][0])
            atomic_add(bins, (blockIdx.x, 1), shared[blockIdx][1])

    @graph
    def pipeline(x, bins):
        hist[(4, 4)](x, bins)

    x = np.array([0, 1, 0, 1], np.int32)
    bins = np.zeros((4, 2), np.int32)
    pipeline[backend](x, bins)
    # Every group counted its own two even and two odd elements exactly once.
    np.testing.assert_array_equal(bins, np.full((4, 2), 2, dtype=np.int32))


# ---------------------------------------------------------------------------
# G-02: a second dtype reused the first dtype's compiled kernel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("first_dtype,second_dtype", [
    (np.float32, np.int32),
    (np.float64, np.float32),
    (np.int32, np.float32),
])
def test_g02_second_dtype_compiles_its_own_specialization(gpu_backend, first_dtype,
                                                          second_dtype):
    """Every dtype order answers the second dtype's own kernel.

    The executor-cache match keyed on pointer names only, and every dtype
    specialization of one kernel spells the same names -- so the second
    dtype's executor picked the first dtype's compiled kernel and
    reinterpreted the bytes (2.0f's bit pattern as int32, and so on). The
    match now checks each pointer parameter's element dtype against the
    call's array, and the warm-up compiles the missing specialization.
    """
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out):
        fill2[(1, 4)](out)

    first = np.zeros(4, first_dtype)
    pipeline[backend](first)
    np.testing.assert_array_equal(first, np.full(4, 2, dtype=first_dtype))
    second = np.zeros(4, second_dtype)
    pipeline[backend](second)
    np.testing.assert_array_equal(second, np.full(4, 2, dtype=second_dtype))


def test_g02_dtype_mix_across_nodes(gpu_backend):
    """Two nodes of one graph over different dtypes each answer their own."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(f, i):
        fill2[(1, 4)](f)
        fill_i[(1, 4)](i)

    f = np.zeros(4, np.float64)
    i = np.zeros(4, np.int32)
    pipeline[backend](f, i)
    np.testing.assert_array_equal(f, np.full(4, 2, dtype=np.float64))
    np.testing.assert_array_equal(i, np.full(4, 3, dtype=np.int32))
