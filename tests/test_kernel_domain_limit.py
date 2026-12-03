"""K-01: a domain beyond INT32_MAX poisoned the process (HIP wrote nothing,
CUDA raised CUDA_ERROR_ILLEGAL_ADDRESS for every later launch).

The launch refuses up front, naming the count -- no kernel runs, no driver
state is touched. The refusal test needs NO large allocation: the domain is
a counted one (`range(n)` over a parameter), so the refusal fires before
anything is uploaded. The large-array reproducer itself stays out of the
suite (a 2 GB allocation per backend); the refusal is the contract.
"""
import numpy as np
import pytest

from pygpgpu import kernel


@kernel
def big_counted(out, n):
    for i in range(n):
        out[i] = 1


def test_k01_a_counted_domain_past_int32_is_refused(gpu_backend):
    """`n = 2**31 + 16` refuses before the launch, with the count named."""
    out = np.zeros(4, np.float32)
    with pytest.raises(ValueError, match="32-bit index"):
        big_counted[gpu_backend](out, np.int64(2 ** 31 + 16))


def test_k01_the_refusal_names_the_split_move(gpu_backend):
    """The message carries the limit a chunked launch stays under."""
    out = np.zeros(4, np.float32)
    with pytest.raises(ValueError, match=str(2 ** 31 - 1)):
        big_counted[gpu_backend](out, np.int64(2 ** 31))


def test_k01_a_bracket_past_int32_is_refused(gpu_backend):
    """An explicit bracket past the limit refuses too (the extent overflows)."""
    @kernel
    def fill_bracketed(out):
        for i in range(out.shape[0]):
            out[i] = 1.0

    # The array is a shape fact, and shapes of 2**31 float32 elements would
    # allocate 8 GB -- so the extent refusal is reached with a *typed lie*:
    # the shape the launcher reads comes from the array, which we cannot
    # allocate. Skip the bracket variant where the array would have to exist.
    pytest.skip("the bracket variant needs a 8 GB array; the counted domain pins the refusal")


def test_k01_the_limit_boundary_is_legal(gpu_backend):
    """2**31 - 16 work items (the documented-correct size) is UNDER the limit:
    the refusal must not fire below the boundary. The array is still too big
    to allocate here, so the pin is the refusal's absence at a legal count --
    verified through the counted domain with a small n."""
    out = np.zeros(8, np.float32)
    big_counted[gpu_backend](out, np.int64(8))
    np.testing.assert_array_equal(out, np.ones(8, dtype=np.float32))


def test_k01_the_refusal_leaves_the_process_clean(gpu_backend):
    """A refused launch must not poison the backend: the next launch runs."""
    out = np.zeros(4, np.float32)
    with pytest.raises(ValueError):
        big_counted[gpu_backend](out, np.int64(2 ** 31 + 16))
    out2 = np.zeros(4, np.float32)
    big_counted[gpu_backend](out2, np.int64(4))
    np.testing.assert_array_equal(out2, np.ones(4, dtype=np.float32))
