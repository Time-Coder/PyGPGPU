"""The recorded @graph defects: each test is a defect reference reproducer.

The graph's warm-up, executor-cache match and build-time vet are the three
places these were lost, and each test here runs the reproducer its defect ID
carries on every device backend (plus the python oracle where the shape
reaches it). `G-01`'s test reads the FIRST call's result on purpose -- the
extra run happened only on the call that built an executor.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel
from pygpgpu import (atomic_add, barrier, blockIdx, get_local_id,
                     local_array_per_group)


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
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @graph
    def pipeline(a):
        bump[(4,)](a)

    a = np.zeros(4, np.float32)
    # The FIRST call: this is the one whose executor build used to run the
    # kernel once before the graph did.
    pipeline[gpu_backend](a)
    np.testing.assert_array_equal(a, np.full(4, 1.0, dtype=np.float32))
    # A later call on the same executor is unchanged by the fix, but the
    # contract holds there too.
    pipeline[gpu_backend](a)
    np.testing.assert_array_equal(a, np.full(4, 2.0, dtype=np.float32))


def test_g01_atomic_sum_is_counted_once(gpu_backend):
    """The doubling also hit an atomic sum: four ones summed to eight."""
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def acc(x, total):
        for i in range(x.shape[0]):
            total[0] += x[i]

    @graph
    def pipeline(x, total):
        acc[(4,)](x, total)

    x = np.ones(4, np.float32)
    total = np.zeros(1, np.float32)
    pipeline[gpu_backend](x, total)
    assert float(total[0]) == 4.0


def test_g01_shared_histogram_counts_once(gpu_backend):
    """The doubling also hit a shared-memory histogram: every bin counted twice."""
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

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
    pipeline[gpu_backend](x, bins)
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
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @graph
    def pipeline(out):
        fill2[(4,)](out)

    first = np.zeros(4, first_dtype)
    pipeline[gpu_backend](first)
    np.testing.assert_array_equal(first, np.full(4, 2, dtype=first_dtype))
    second = np.zeros(4, second_dtype)
    pipeline[gpu_backend](second)
    np.testing.assert_array_equal(second, np.full(4, 2, dtype=second_dtype))


def test_g02_dtype_mix_across_nodes(gpu_backend):
    """Two nodes of one graph over different dtypes each answer their own."""
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @graph
    def pipeline(f, i):
        fill2[(4,)](f)
        fill_i[(4,)](i)

    f = np.zeros(4, np.float64)
    i = np.zeros(4, np.int32)
    pipeline[gpu_backend](f, i)
    np.testing.assert_array_equal(f, np.full(4, 2, dtype=np.float64))
    np.testing.assert_array_equal(i, np.full(4, 3, dtype=np.int32))


# ---------------------------------------------------------------------------
# G-07: an unsupported node kernel raised only after it already ran once
# ---------------------------------------------------------------------------


def test_g07_side_effect_free_refusal(gpu_backend):
    """A refused node kernel leaves the caller's data untouched.

    The warm-up's real launch wrote the caller's array and the kernel's
    module global before the error surfaced; a compile-only warm-up (and a
    build-time refusal, once G-08 lands) runs nothing.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def writes_global(out):
        global G07_COUNTER
        for i in range(out.shape[0]):
            out[i] = 1.0
            G07_COUNTER += 1

    @graph
    def pipeline(out):
        writes_global[(4,)](out)

    out = np.zeros(4, np.float32)
    # The refusal carries no side effect: whatever error the call raises,
    # the array is still zeros and the counter still zero.
    with pytest.raises(Exception):
        pipeline[gpu_backend](out)
    np.testing.assert_array_equal(out, np.zeros(4, np.float32))
    assert G07_COUNTER == 0


G07_COUNTER = 0
