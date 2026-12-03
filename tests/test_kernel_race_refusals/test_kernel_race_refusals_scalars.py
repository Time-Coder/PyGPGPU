"""K-02 and K-03: the running-scalar refusals.

A scalar parameter assigned inside the magic loop is rebound per work
item (K-02), and a running value read inside the loop either races the
atomic updates to its carried slot or restarts from the initializer per
work item (K-03). Both refuse at translation, with the legal spellings
named; the python backend keeps running the body as written.
"""
import numpy as np
import pytest

from pygpgpu import kernel


# ---------------------------------------------------------------------------
# K-02: a scalar parameter rebound inside the magic loop
# ---------------------------------------------------------------------------

def test_k02_a_parameter_rebind_is_refused(gpu_backend):
    """`v = v * 2.0` inside the loop refuses: the rebind is per work item."""

    @kernel
    def k(v, out):
        for i in range(out.shape[0]):
            v = v * 2.0
            out[i] = v

    with pytest.raises(SyntaxError, match="one copy per work item"):
        k[gpu_backend](2.0, np.zeros(4, np.float32))


def test_k02_the_augmented_spelling_is_refused_too(gpu_backend):
    """`v += x[i]` on a scalar parameter is the same rebind, spelled differently."""

    @kernel
    def k(v, x, out):
        for i in range(x.shape[0]):
            v += x[i]
        out[0] = v

    with pytest.raises(SyntaxError, match="one copy per work item"):
        k[gpu_backend](0.0, np.ones(4, np.float32), np.zeros(1, np.float32))


def test_k02_a_parameter_write_below_a_nested_loop_is_refused(gpu_backend):
    """The rebind races across work items wherever it sits inside the body."""

    @kernel
    def k(v, x, out):
        for i in range(x.shape[0]):
            for j in range(2):
                v = v * 2.0
            out[i] = v

    with pytest.raises(SyntaxError, match="one copy per work item"):
        k[gpu_backend](1.0, np.ones(2, np.float32), np.zeros(2, np.float32))


def test_k02_the_python_backend_still_runs_the_body():
    """The interpreter backend runs the body as written (the oracle)."""
    # The `python` backend never translates, so the refusal must not fire there.
    @kernel
    def k(v, out):
        for i in range(out.shape[0]):
            v = v * 2.0
            out[i] = v

    out = np.zeros(4, np.float32)
    k["python"](2.0, out)
    assert out.tolist() == [4.0, 8.0, 16.0, 32.0]


def test_k02_a_parameter_read_outside_the_loop_stays_legal(gpu_backend):
    """Reading a scalar parameter inside the loop was never the defect."""

    @kernel
    def k(scale, x, out):
        for i in range(x.shape[0]):
            out[i] = x[i] * scale

    out = np.zeros(4, np.float32)
    k[gpu_backend](3.0, np.ones(4, np.float32), out)
    assert out.tolist() == [3.0, 3.0, 3.0, 3.0]


def test_k02_a_carried_local_is_still_the_supported_spelling(gpu_backend):
    """`total = 0.0` above, `total += ...` inside, read after: one shared slot."""

    @kernel
    def k(x, out, total):
        acc = 0.0
        for i in range(x.shape[0]):
            acc += x[i]
        out[0] = acc
        total[0] = acc

    out = np.zeros(1, np.float32)
    total = np.zeros(1, np.float32)
    k[gpu_backend](np.ones(8, np.float32), out, total)
    assert out.tolist() == [8.0]
    assert total.tolist() == [8.0]
# ---------------------------------------------------------------------------
# K-03: a running value read inside the loop
# ---------------------------------------------------------------------------

def test_k03_a_running_value_read_in_the_loop_is_refused(gpu_backend):
    """`acc` is only read inside the loop: per item it restarts from 0.0."""

    @kernel
    def prefix(x, out):
        acc = 0.0
        for i in range(x.shape[0]):
            acc += x[i]
            out[i] = acc

    with pytest.raises(SyntaxError, match="restarts|work item"):
        prefix[gpu_backend](np.ones(4, np.float32), np.zeros(4, np.float32))


def test_k03_the_spelled_out_rmw_is_refused_too(gpu_backend):
    """`acc = acc + x[i]` carries the entry value just as `acc +=` does."""

    @kernel
    def prefix(x, out):
        acc = 0.0
        for i in range(x.shape[0]):
            acc = acc + x[i]
            out[i] = acc

    with pytest.raises(SyntaxError, match="restarts|work item"):
        prefix[gpu_backend](np.ones(4, np.float32), np.zeros(4, np.float32))


def test_k03_a_carried_slot_read_in_the_loop_is_refused(gpu_backend):
    """The slot is shared and atomically updated: an in-loop read races."""

    @kernel
    def prefix(x, out, total):
        acc = 0.0
        for i in range(x.shape[0]):
            acc += x[i]
            out[i] = acc
        total[0] = acc

    with pytest.raises(SyntaxError, match="races"):
        prefix[gpu_backend](np.ones(4, np.float32), np.zeros(4, np.float32),
                            np.zeros(1, np.float32))


def test_k03_a_carried_slot_read_in_a_later_loop_stays_legal(gpu_backend):
    """A pass that only reads a stable value sees no race: no refusal.

    The carried scalar's final value travels through the array the body wrote it
    to -- a later pass reads the array, not the slot.
    """

    @kernel
    def k(x, out, total):
        acc = 0.0
        for i in range(x.shape[0]):
            acc += x[i]
        total[0] = acc
        for i in range(x.shape[0]):
            out[i] = total[0] + x[i]

    out = np.zeros(4, np.float32)
    total = np.zeros(1, np.float32)
    k[gpu_backend](np.ones(4, np.float32), out, total)
    assert out.tolist() == [5.0, 5.0, 5.0, 5.0]
    assert total.tolist() == [4.0]


def test_k03_a_per_item_accumulator_stays_legal(gpu_backend):
    """The standard reduction resets the accumulator inside the body."""

    @kernel
    def row_sums(m, out):
        for i in range(m.shape[0]):
            acc = 0.0
            for j in range(m.shape[1]):
                acc += m[i, j]
            out[i] = acc

    m = np.ones((3, 4), np.float32)
    out = np.zeros(3, np.float32)
    row_sums[gpu_backend](m, out)
    assert out.tolist() == [4.0, 4.0, 4.0]


def test_k03_an_accumulator_reinitialized_in_the_body_stays_legal(gpu_backend):
    """A dead initializer above the loop, overwritten first thing inside: legal."""

    @kernel
    def k(x, out):
        acc = 0.0
        for i in range(x.shape[0]):
            acc = 0.0
            acc += x[i]
            out[i] = acc

    out = np.zeros(4, np.float32)
    k[gpu_backend](np.full(4, 2.0, np.float32), out)
    assert out.tolist() == [2.0, 2.0, 2.0, 2.0]


def test_k03_the_python_backend_still_runs_the_body():
    """The interpreter backend keeps python's own sequential semantics."""

    @kernel
    def prefix(x, out):
        acc = 0.0
        for i in range(x.shape[0]):
            acc += x[i]
            out[i] = acc

    out = np.zeros(4, np.float32)
    prefix["python"](np.ones(4, np.float32), out)
    assert out.tolist() == [1.0, 2.0, 3.0, 4.0]
