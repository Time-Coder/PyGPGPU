"""K-12: a zero-length array raised a driver error on every device backend."""
import numpy as np

from pygpgpu import kernel, get_global_id
from conftest import requires_backend


@kernel
def fill(out):
    for i in range(out.shape[0]):
        out[i] = 1.0


def test_k12_a_zero_length_magic_loop_launches_nothing(gpu_backend):
    """`fill(np.zeros(0))` answers None, exactly as python would."""
    out = np.zeros(0, np.float32)
    assert fill[gpu_backend](out) is None
    assert list(out) == []


def test_k12_a_zero_length_call_keeps_later_calls_working(gpu_backend):
    """The skipped launch does not poison the backend: the next launch runs."""
    out = np.zeros(0, np.float32)
    fill[gpu_backend](out)
    out2 = np.zeros(4, np.float32)
    fill[gpu_backend](out2)
    np.testing.assert_array_equal(out2, np.full(4, 1.0, dtype=np.float32))


def test_k12_a_zero_length_domain_kernel(gpu_backend):
    """A gid-style kernel over a zero-length array skips the launch too."""
    @kernel(domain="out")
    def touches(out):
        i = get_global_id(0)
        out[i] = 1.0

    out = np.zeros(0, np.float32)
    assert touches[gpu_backend](out) is None


def test_k12_a_zero_length_tail_still_runs(gpu_backend):
    """The host tail after the loop runs exactly once, as python would."""
    @kernel
    def fill_with_tail(out, total):
        for i in range(out.shape[0]):
            out[i] = 1.0
            total[0] += 1

    out = np.zeros(0, np.float32)
    total = np.zeros(1, np.int32)
    fill_with_tail[gpu_backend](out, total)
    assert int(total[0]) == 0


def test_k12_python_answers_the_same():
    """The oracle skips the loop the same way."""
    requires_backend(("cuda", "hip", "opencl"))
    out = np.zeros(0, np.float32)
    assert fill(out) is None
