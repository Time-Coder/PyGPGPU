"""K-15: a host region reading the magic loop's own variable.

The tail and the gaps run on the host, where the loop never ran: the name
is unbound there while python still holds the loop's last value. Refused
at translation unless the region binds the name itself first.
"""
import numpy as np
import pytest

from pygpgpu import kernel


# ---------------------------------------------------------------------------
# K-15: a host region reading the magic loop's own variable
# ---------------------------------------------------------------------------

def test_k15_the_tail_reading_the_loop_variable_is_refused(gpu_backend):
    """`out[0] = i` after the loop runs on the host, where `i` was never bound."""

    @kernel
    def k(out):
        for i in range(out.shape[0]):
            out[i] = 1.0
        out[0] = i

    with pytest.raises(SyntaxError, match="magic loop's own variable"):
        k[gpu_backend](np.zeros(4, np.float32))


def test_k15_an_ndindex_target_read_in_the_tail_is_refused(gpu_backend):
    """Every name the loop unpacks is the loop's own on the host side too."""

    @kernel
    def k(out):
        for i, j in np.ndindex(out.shape[0], out.shape[1]):
            out[i, j] = 1.0
        out[0, 0] = j

    with pytest.raises(SyntaxError, match="magic loop's own variable"):
        k[gpu_backend](np.zeros((2, 3), np.float32))


def test_k15_a_gap_reading_the_previous_loop_variable_is_refused(gpu_backend):
    """The statements between two loops are host code between two launches."""

    @kernel
    def k(a, b):
        for i in range(a.shape[0]):
            a[i] = 1.0
        b[0] = i
        for i in range(b.shape[0] - 1):
            b[i + 1] = 2.0

    with pytest.raises(SyntaxError, match="magic loop's own variable"):
        a = np.zeros(4, np.float32)
        b = np.zeros(4, np.float32)
        k[gpu_backend](a, b)


def test_k15_a_region_that_binds_the_name_first_stays_legal(gpu_backend):
    """The tail rebinding the name reads its own value: python agrees."""

    @kernel
    def k(out):
        for i in range(out.shape[0]):
            out[i] = 1.0
        i = 5
        out[0] = i

    out = np.zeros(4, np.float32)
    k[gpu_backend](out)
    assert out.tolist() == [5.0, 1.0, 1.0, 1.0]


def test_k15_the_python_backend_still_runs_the_body():
    """python holds the loop's last value after the loop -- the oracle's answer."""

    @kernel
    def k(out):
        for i in range(out.shape[0]):
            out[i] = 1.0
        out[0] = i

    out = np.zeros(4, np.float32)
    k["python"](out)
    assert out.tolist() == [3.0, 1.0, 1.0, 1.0]
