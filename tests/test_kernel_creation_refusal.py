"""K-16: a creation sized with `int(...)` refuses with the documented message.

`n = int(x.shape[0])` above the loop is a *call*, so the lifting scan never runs it
on the host and the launch's creation builder cannot build what depends on it. The
translator used to resolve the creation from the region discovery instead -- which
runs every above-loop statement -- and bound it as a parameter the launch never
filled: the shape check then died with a bare `IndexError: list index out of range`.
The translator now resolves creations from the same source the launch builds them
from, so the documented refusal fires, and the spellings that work keep working.
"""
import numpy as np
import pytest

from pygpgpu import kernel


def test_a_creation_sized_with_int_refuses_with_the_message(gpu_backend):
    """`n = int(x.shape[0])` feeding `np.zeros(n)` refuses at translation."""

    @kernel
    def k(x, out):
        n = int(x.shape[0])
        tmp = np.zeros(n, np.float32)
        for i in range(out.shape[0]):
            out[i] = tmp[i]

    with pytest.raises(SyntaxError, match="cannot be created here"):
        k[gpu_backend](np.arange(4, dtype=np.float32), np.zeros(4, np.float32))


def test_a_creation_sized_with_int_still_runs_on_python():
    """The interpreter backend runs the body as written."""

    @kernel
    def k(x, out):
        n = int(x.shape[0])
        tmp = np.zeros(n, np.float32)
        for i in range(out.shape[0]):
            out[i] = tmp[i]

    out = np.zeros(4, np.float32)
    k["python"](np.arange(4, dtype=np.float32), out)
    assert out.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_a_literal_extent_still_builds(gpu_backend):
    """`n = 5; arr = np.zeros(n)` is the lifted spelling and still travels."""

    @kernel
    def k(x, out):
        n = 5
        arr = np.full(n, 3.0, np.float32)
        for i in range(out.shape[0]):
            out[i] = arr[i] + x[i]

    out = np.zeros(4, np.float32)
    k[gpu_backend](np.arange(4, dtype=np.float32), out)
    assert out.tolist() == [3.0, 4.0, 5.0, 6.0]


def test_a_shape_extent_still_builds(gpu_backend):
    """`rows = x.shape[0]` is attribute access, which the host can run."""

    @kernel
    def k(x, out):
        rows = x.shape[0]
        arr = np.zeros(rows, np.float32)
        for i in range(out.shape[0]):
            arr[i] = x[i] * 2.0
            out[i] = arr[i]

    out = np.zeros(4, np.float32)
    k[gpu_backend](np.arange(4, dtype=np.float32), out)
    assert out.tolist() == [0.0, 2.0, 4.0, 6.0]


def test_host_scalars_a_creation_does_not_need_still_bind(gpu_backend):
    """`lo, hi = bounds(1)` above the loop: the host statement still travels."""

    def bounds(v):
        return (v, v * 2)

    @kernel
    def k(x, out):
        lo, hi = bounds(1)
        for i in range(out.shape[0]):
            out[i] = x[i] + lo + hi

    out = np.zeros(4, np.float32)
    k[gpu_backend](np.arange(4, dtype=np.float32), out)
    assert out.tolist() == [3.0, 4.0, 5.0, 6.0]


def test_a_two_pass_body_with_a_gap_creation_still_builds(gpu_backend):
    """A creation between two magic loops travels as its own object."""

    @kernel
    def k(x, out):
        mid = np.zeros(x.shape[0], np.float32)
        for i in range(x.shape[0]):
            mid[i] = x[i] + 1.0
        for i in range(x.shape[0]):
            out[i] = mid[i] * 2.0

    out = np.zeros(4, np.float32)
    k[gpu_backend](np.arange(4, dtype=np.float32), out)
    assert out.tolist() == [2.0, 4.0, 6.0, 8.0]
