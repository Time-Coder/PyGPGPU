"""K-04: a loop-carried array dependency refuses.

`x[i] = x[i + 1]` writes one element and reads another of the same array:
python's sequential answer depends on the order, and the work items run
in parallel with nothing ordering them. The same index stays legal, and
so does reading a separate array or a private one.
"""
import numpy as np
import pytest

from pygpgpu import kernel


# ---------------------------------------------------------------------------
# K-04: a write to one element of an array that reads another
# ---------------------------------------------------------------------------

def test_k04_a_shift_is_refused(gpu_backend):
    """`x[i] = x[i + 1]` is a loop-carried dependency: the work items race."""

    @kernel
    def shift(x):
        for i in range(x.shape[0] - 1):
            x[i] = x[i + 1]

    with pytest.raises(SyntaxError, match="reads a different element"):
        shift[gpu_backend](np.zeros(8, np.float32))


def test_k04_the_augmented_spelling_is_refused_too(gpu_backend):
    """`x[i] += x[i + 1]` reads a neighbour in the value: the same race."""

    @kernel
    def k(x):
        for i in range(x.shape[0] - 1):
            x[i] += x[i + 1]

    with pytest.raises(SyntaxError, match="reads a different element"):
        k[gpu_backend](np.zeros(8, np.float32))


def test_k04_a_forward_write_is_refused_too(gpu_backend):
    """`out[i + 1] = out[i] + 1` matched python only by scheduling luck."""

    @kernel
    def k(out):
        for i in range(out.shape[0] - 1):
            out[i + 1] = out[i] + 1.0

    with pytest.raises(SyntaxError, match="reads a different element"):
        k[gpu_backend](np.zeros(8, np.float32))


def test_k04_the_same_index_stays_legal(gpu_backend):
    """`out[i] = out[i] * 2` touches one element: per item, race-free."""

    @kernel
    def k(x):
        for i in range(x.shape[0]):
            x[i] = x[i] * 2.0

    x = np.arange(4, dtype=np.float32)
    k[gpu_backend](x)
    assert x.tolist() == [0.0, 2.0, 4.0, 6.0]


def test_k04_a_gather_stays_legal(gpu_backend):
    """`out[idx[i]] = out[idx[i]] * 2`: the same index, spelled through a table."""

    @kernel
    def k(idx, x):
        for i in range(x.shape[0]):
            x[idx[i]] = x[idx[i]] * 2.0

    idx = np.array([0, 1, 2, 3], np.int32)
    x = np.arange(4, dtype=np.float32)
    k[gpu_backend](idx, x)
    assert x.tolist() == [0.0, 2.0, 4.0, 6.0]


def test_k04_reading_a_separate_array_stays_legal(gpu_backend):
    """`y[i] = x[i + 1]`: the shift the defect asks for, spelled race-free."""

    @kernel
    def k(x, y):
        for i in range(y.shape[0] - 1):
            y[i] = x[i + 1]

    x = np.arange(8, dtype=np.float32)
    y = np.zeros(8, np.float32)
    k[gpu_backend](x, y)
    assert y.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0]


def test_k04_a_private_array_is_the_item_s_own(gpu_backend):
    """A private array created inside the body is per item: its shift is legal."""

    @kernel
    def k(x, out):
        for i in range(out.shape[0]):
            tmp = np.zeros(8, dtype=np.float32)
            for j in range(7):
                tmp[j] = tmp[j + 1]
            out[i] = tmp[0]

    out = np.zeros(4, np.float32)
    k[gpu_backend](np.zeros(4, np.float32), out)
    assert out.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_k04_a_scatter_is_not_this_refusal(gpu_backend):
    """`out[idx[i]] = x[i]` writes its own element and reads another array."""

    @kernel
    def k(idx, x, out):
        for i in range(x.shape[0]):
            out[idx[i]] = x[i]

    idx = np.array([0, 1, 2, 3], np.int32)
    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, np.float32)
    k[gpu_backend](idx, x, out)
    assert out.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_k04_the_python_backend_still_runs_the_body():
    """The interpreter backend keeps python's own sequential semantics."""

    @kernel
    def shift(x):
        for i in range(x.shape[0] - 1):
            x[i] = x[i + 1]

    x = np.arange(8, dtype=np.float32)
    shift["python"](x)
    assert x.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0]
