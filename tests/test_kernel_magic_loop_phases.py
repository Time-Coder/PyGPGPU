"""A body with several magic loops is several passes, one kernel per pass.

The tests moved here from test_kernel_nested_launch.py share one subject: the launch runs
each phase in order, and the statements between two loops are host code between two device
launches. The nested-launch tests (the child launch itself) stay in
test_kernel_nested_launch.py; this file is what happens when a *body* carries more than one
loop of its own.
"""
from __future__ import annotations

import numpy as np

from pygpgpu import kernel
from conftest import requires_backend


def test_two_magic_loops_are_two_passes():
    """Each magic loop becomes its own kernel, launched in order over one domain.

    Before this, only the first loop became the work-item dispatch and the second was emitted
    as an ordinary serial loop *inside* every work item -- so N items each ran the whole
    phase and raced on the same array, and a shape that happened to agree still read as
    correct.
    """
    requires_backend('cuda')

    @kernel
    def two_phases(a: np.ndarray, b: np.ndarray):
        for i in range(a.shape[0]):
            b[i] = a[i] * 2
        for i in range(a.shape[0]):
            b[i] = b[i] + 1

    values = np.arange(4, dtype=np.int32)
    for backend in ("python", "cuda"):
        result = np.zeros(4, dtype=np.int32)
        two_phases[backend](values, result)
        np.testing.assert_array_equal(result, np.array([1, 3, 5, 7], dtype=np.int32))


def test_three_phases_run_in_order():
    """Three loops are three passes, each seeing what the previous one wrote."""
    requires_backend('cuda')

    @kernel
    def three_phases(a: np.ndarray, b: np.ndarray):
        for i in range(a.shape[0]):
            b[i] = a[i] * 2
        for i in range(a.shape[0]):
            b[i] = b[i] + 1
        for i in range(a.shape[0]):
            b[i] = b[i] * 3

    values = np.arange(4, dtype=np.int32)
    for backend in ("python", "cuda"):
        result = np.zeros(4, dtype=np.int32)
        three_phases[backend](values, result)
        np.testing.assert_array_equal(result, np.array([3, 9, 15, 21], dtype=np.int32))


def test_a_host_only_expression_between_two_loops_runs_on_the_host():
    """The gap is python code: `np.sum(x)` over a real array has no device form at all.

    Before this, a gap statement was copied into the pass that reads it and recomputed by
    every work item -- which is wrong for a value python computes once, and impossible when
    the expression cannot be translated.
    """
    requires_backend('cuda')

    @kernel
    def host_computed(a: np.ndarray, b: np.ndarray):
        for i in range(a.shape[0]):
            b[i] = a[i]
        total = int(np.sum(a))
        for i in range(a.shape[0]):
            b[i] = b[i] + total

    values = np.arange(1, 5, dtype=np.int32)
    for backend in ("python", "cuda"):
        result = np.zeros(4, dtype=np.int32)
        host_computed[backend](values, result)
        np.testing.assert_array_equal(result, values + int(values.sum()))


def test_two_values_between_two_loops_build_on_each_other():
    """The second gap statement reads what the first computed, on the host."""
    requires_backend('cuda')

    @kernel
    def chained(a: np.ndarray, b: np.ndarray):
        for i in range(a.shape[0]):
            b[i] = a[i]
        base = int(np.max(a))
        extra = base + 1
        for i in range(a.shape[0]):
            b[i] = b[i] + extra

    values = np.arange(1, 5, dtype=np.int32)
    for backend in ("python", "cuda"):
        result = np.zeros(4, dtype=np.int32)
        chained[backend](values, result)
        np.testing.assert_array_equal(result, values + (int(values.max()) + 1))


def test_a_scalar_assigned_between_two_loops_reaches_the_second():
    """A plain assignment between the passes is copied into the pass that reads it."""
    requires_backend('cuda')

    @kernel
    def scaled(a: np.ndarray, b: np.ndarray):
        for i in range(a.shape[0]):
            b[i] = a[i] * 2
        factor = 10
        for i in range(a.shape[0]):
            b[i] = b[i] + factor

    values = np.arange(4, dtype=np.int32)
    for backend in ("python", "cuda"):
        result = np.zeros(4, dtype=np.int32)
        scaled[backend](values, result)
        np.testing.assert_array_equal(result, np.array([10, 12, 14, 16], dtype=np.int32))


def test_an_array_created_between_two_loops_is_a_parameter():
    """A creation between the passes is built once and travels as an argument."""
    requires_backend('cuda')

    @kernel
    def with_middle(a: np.ndarray, b: np.ndarray):
        for i in range(a.shape[0]):
            b[i] = a[i] * 2
        middle: np.ndarray = np.zeros(4, dtype=np.int32)
        for i in range(a.shape[0]):
            b[i] = b[i] + middle[i] + 1

    values = np.arange(4, dtype=np.int32)
    for backend in ("python", "cuda"):
        result = np.zeros(4, dtype=np.int32)
        with_middle[backend](values, result)
        np.testing.assert_array_equal(result, np.array([1, 3, 5, 7], dtype=np.int32))


def test_an_array_created_above_the_first_loop_is_shared():
    """A creation above the first pass is read by every pass after it."""
    requires_backend('cuda')

    @kernel
    def shared_table(a: np.ndarray, b: np.ndarray):
        table: np.ndarray = np.arange(4, dtype=np.int32)
        for i in range(a.shape[0]):
            b[i] = table[i] * 2
        for i in range(a.shape[0]):
            b[i] = b[i] + table[i]

    values = np.arange(4, dtype=np.int32)
    for backend in ("python", "cuda"):
        result = np.zeros(4, dtype=np.int32)
        shared_table[backend](values, result)
        np.testing.assert_array_equal(result, np.array([0, 3, 6, 9], dtype=np.int32))


def test_phases_may_index_different_arrays():
    """A later pass may need a shape the first one never named."""
    requires_backend('cuda')

    @kernel
    def phases(a: np.ndarray, b: np.ndarray, c: np.ndarray):
        for i in range(a.shape[0]):
            b[i] = a[i] * 2
        for i in range(c.shape[0]):
            c[i] = b[i] + 100

    values = np.arange(4, dtype=np.int32)
    for backend in ("python", "cuda"):
        inner = np.zeros(4, dtype=np.int32)
        outer = np.zeros(2, dtype=np.int32)
        phases[backend](values, inner, outer)
        np.testing.assert_array_equal(outer, np.array([100, 102], dtype=np.int32))


def test_an_ordinary_loop_inside_the_work_item_stays_allowed():
    """A `for` in the loop body is an ordinary loop and must keep working."""
    requires_backend('cuda')

    @kernel
    def sums(out: np.ndarray, row: np.ndarray):
        for i in range(out.shape[0]):
            total = 0
            for j in range(4):
                total = total + row[j]
            out[i] = total

    result = np.zeros(2, dtype=np.int32)
    sums["cuda"](result, np.array([1, 2, 3, 4], dtype=np.int32))
    assert result.tolist() == [10, 10]


@kernel
def repeated_phases(a: np.ndarray, b: np.ndarray):
    """Two passes, so the generated file holds two kernels of this body."""
    for i in range(a.shape[0]):
        a[i] = a[i] * 2
    for i in range(a.shape[0]):
        b[i] = a[i] + 1


class PhaseMethod:

    def __init__(self) -> None:
        self.height: int = 2
        self.width: int = 2
        self.scale: float = 2.0
        self.a = np.zeros((2, 2), dtype=np.float32)
        self.b = np.zeros((2, 2), dtype=np.float32)

    def scale_of(self, i: int, j: int) -> float:
        return self.scale

    @kernel
    def draw(self):
        for i, j in np.ndindex(self.height, self.width):
            self.a[i, j] = float(i) + float(j)
        for i, j in np.ndindex(self.height, self.width):
            self.b[i, j] = self.a[i, j] * self.scale_of(i, j)


def test_a_method_with_two_magic_loops_runs_both_passes(gpu_backend):
    """A method's passes read the receiver structure and each other's fields.

    The receiver travels as a structure parameter, and a multi-pass body is one kernel
    per pass: before the phases shared the receiver signature, a method body with a second
    loop failed the argument-count check, and the launch read the loop extents from the
    wrong translator.
    """
    view = PhaseMethod()
    view.draw[gpu_backend]()
    np.testing.assert_array_equal(
        view.b, np.array([[0.0, 2.0], [2.0, 4.0]], dtype=np.float32))


def test_a_recompile_does_not_duplicate_the_later_passes(gpu_backend):
    """Re-rendering a multi-pass body must refresh its pieces, not append extra copies.

    The source writer merges one piece per definition, keyed by the signature line, so a
    multi-phase body has to be written as one piece per pass. Joining the passes into one
    piece made the merge replace only the first pass's group and leave the file's later
    passes in place; the file then held those passes twice and the next compile refused it
    ("function ... has already been defined"), which is what a second run of this test file
    used to hit.
    """
    values = np.arange(4, dtype=np.float32)
    result = np.zeros(4, dtype=np.float32)
    repeated_phases[gpu_backend](values, result)
    np.testing.assert_array_equal(result, np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float32))

    repeated_phases._cache.clear()  # force a full re-render of both passes
    values = np.arange(4, dtype=np.float32)
    result = np.zeros(4, dtype=np.float32)
    repeated_phases[gpu_backend](values, result)
    np.testing.assert_array_equal(result, np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float32))
