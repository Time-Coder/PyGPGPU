"""K-05 and K-09: the structure-member rules.

A plain store to a member races (one structure per launch), so it refuses
unless a launch-wide guard covers it (K-05); an augmented store is the
device atomic over the member's own address (K-09).
"""
import numpy as np
import pytest

from pygpgpu import kernel


# ---------------------------------------------------------------------------
# K-05: a plain store to a structure member inside the loop
# ---------------------------------------------------------------------------

class _Particle:
    def __init__(self):
        self.mass = 0.0
        self.count = 0


def test_k05_an_object_member_store_in_the_loop_is_refused(gpu_backend):
    """`p.mass = x[i]` races: the structure is one location for the launch."""

    @kernel
    def k(p, x):
        for i in range(x.shape[0]):
            p.mass = x[i]

    p = _Particle()
    with pytest.raises(SyntaxError, match="stores race"):
        k[gpu_backend](p, np.arange(4, dtype=np.float32))


def test_k05_a_receiver_member_store_in_the_loop_is_refused(gpu_backend):
    """`self.mass = x[i]` races the same way: one receiver, many work items."""

    class Holder:
        def __init__(self):
            self.mass = 0.0

        @kernel
        def fill(self, x):
            for i in range(x.shape[0]):
                self.mass = x[i]

    h = Holder()
    with pytest.raises(SyntaxError, match="stores race"):
        h.fill[gpu_backend](np.arange(4, dtype=np.float32))


def test_k05_a_member_store_outside_the_loop_stays_legal(gpu_backend):
    """Statements above the loop run once on the host: no race, no refusal."""

    @kernel
    def k(p, x):
        p.mass = 1.5
        for i in range(x.shape[0]):
            x[i] = p.mass

    p = _Particle()
    x = np.zeros(4, np.float32)
    k[gpu_backend](p, x)
    assert p.mass == 1.5
    assert x.tolist() == [1.5, 1.5, 1.5, 1.5]


def test_k05_a_guarded_member_store_stays_legal(gpu_backend):
    """`if i == 0:` lets exactly one work item store: the launch-wide spelling."""

    @kernel
    def k(p, x):
        for i in range(x.shape[0]):
            if i == 0:
                p.mass = x[0]

    p = _Particle()
    k[gpu_backend](p, np.arange(4, dtype=np.float32))
    assert p.mass == 0.0


def test_k05_a_member_element_store_stays_legal(gpu_backend):
    """`p.hits[i] = ...` is an element store: per item, race-free."""

    class Record:
        def __init__(self):
            self.hits = np.zeros(4, np.float32)

    @kernel
    def k(p, x):
        for i in range(x.shape[0]):
            p.hits[i] = x[i] * 2.0

    r = Record()
    x = np.arange(4, dtype=np.float32)
    k[gpu_backend](r, x)
    assert r.hits.tolist() == [0.0, 2.0, 4.0, 6.0]
