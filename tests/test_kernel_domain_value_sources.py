"""A top-level `for` is the work-item dispatch, and its iterator sets the geometry.

The rule is positional (see `dispatch_domain`), so what decides the launch is *where* the
loop is and *what it iterates*, never a classification of its count:

* `range(<count>)` over a parameter, a module global, a closure cell or a receiver member
  (`self.width`, `cls.width`) is one work item per value the range yields -- all four are
  values the call supplies, so the launch refreshes them on every call;
* `range(8)` is eight work items too: a "walk" is written inside the work-item body (nested)
  or in a device helper, not at the top level;
* `range(start, stop)` / `range(start, stop, step)` are the same domain -- the extent is
  `len(range(...))`, computed on the host from the call's own values, and the index is
  `start + gid * step`, so a downward range lands on the right values;
* `for x in <array>` is one work item per element.

The exception is a **gid-style body** -- one that computes its own work item at its own level
-- which has no dispatch at all and keeps its loops.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import get_global_id, kernel

COUNT = 12


# ---------------------------------------------------------------------------
# Every spelling of a call-time count is a domain
# ---------------------------------------------------------------------------


@kernel
def module_global_count(out: np.ndarray):
    """The count is a module global."""
    for i in range(COUNT):
        out[i] = float(i) * 2.0


def _make_closure_kernel(count: int):
    """A kernel whose count is a closure cell: `count` lives in this function's scope."""
    @kernel
    def closure_count(out: np.ndarray):
        for i in range(count):
            out[i] = float(i) + 100.0

    return closure_count


class _Sized:
    """The count is a receiver member, on an instance and on the class."""

    width = 6

    def __init__(self, width: int) -> None:
        self.width = width

    @kernel
    def fill_instance(self, out: np.ndarray):
        for i in range(self.width):
            out[i] = 7.0

    @kernel
    @classmethod
    def fill_class(cls, out: np.ndarray):
        for i in range(cls.width):
            out[i] = 9.0


def test_a_module_global_sizes_the_launch(runner):
    out = np.zeros(COUNT, dtype=np.float32)
    runner(module_global_count, out)
    np.testing.assert_allclose(out, np.arange(COUNT, dtype=np.float32) * 2.0)


def test_a_closure_cell_sizes_the_launch(runner):
    """`count` is a free variable: python resolves it in the enclosing scope, the device
    receives it as a parameter, and the launch reads its value as the extent."""
    built = _make_closure_kernel(5)
    out = np.zeros(5, dtype=np.float32)
    runner(built, out)
    np.testing.assert_allclose(out, np.arange(5, dtype=np.float32) + 100.0)


def test_a_receiver_member_sizes_the_launch(runner):
    sized = _Sized(4)
    out = np.zeros(4, dtype=np.float32)
    runner(sized.fill_instance, out)
    np.testing.assert_allclose(out, np.full(4, 7.0, dtype=np.float32))


def test_a_class_member_sizes_the_launch(runner):
    out = np.zeros(6, dtype=np.float32)
    runner(_Sized.fill_class, out)
    np.testing.assert_allclose(out, np.full(6, 9.0, dtype=np.float32))


def test_the_count_is_read_per_call(runner):
    """A module global is re-read on every launch, so a changed value re-sizes the grid."""
    saved: int = COUNT
    try:
        for count in (3, 9, 3):
            globals()["COUNT"] = count
            out = np.zeros(count, dtype=np.float32)
            runner(module_global_count, out)
            np.testing.assert_allclose(out, np.arange(count, dtype=np.float32) * 2.0)
    finally:
        globals()["COUNT"] = saved


# ---------------------------------------------------------------------------
# The iterator's own shape sets the geometry
# ---------------------------------------------------------------------------


@kernel
def literal_count(out: np.ndarray):
    """A literal count is a domain: the position decides, not the bound."""
    for i in range(4):
        out[i] = float(i) + 1.0


@kernel
def counted_locally(out: np.ndarray):
    """A local the body binds is a domain too -- `range(last)` is the top-level loop."""
    last = 3
    for i in range(last):
        out[i] = float(i) + 10.0


@kernel
def start_stop(out: np.ndarray, n: int):
    for i in range(0, n):
        out[i] = float(i)


@kernel
def minus_one(out: np.ndarray, n: int):
    """The extent is `len(range(n - 1))`: an expression over the call's own values."""
    for i in range(n - 1):
        out[i] = float(i) * 10.0


@kernel
def strided(out: np.ndarray, n: int):
    """A strided range: the index is `start + gid * step`, not the work item's position."""
    for i in range(0, n, 2):
        out[i] = float(i) + 100.0


@kernel
def downwards(out: np.ndarray):
    """A negative step iterates down; the guard has to test the other end."""
    for i in range(5, 0, -1):
        out[i] = float(i)


@kernel
def element_dispatch(values: np.ndarray, out: np.ndarray):
    """`for x in <array>` is one work item per element."""
    for v in values:
        out[0] = 100.0 + v


@kernel
def runtime_step(out: np.ndarray, start: int, stop: int, step: int):
    """A step the call supplies: the guard has to know which end it stops at."""
    for i in range(start, stop, step):
        out[i] = float(i) + 1.0


def test_a_literal_count_is_a_domain_at_the_top_level(runner):
    out = np.zeros(4, dtype=np.float32)
    runner(literal_count, out)
    np.testing.assert_allclose(out, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))


def test_a_local_count_is_a_domain_at_the_top_level(runner):
    out = np.zeros(3, dtype=np.float32)
    runner(counted_locally, out)
    np.testing.assert_allclose(out, np.arange(3, dtype=np.float32) + 10.0)


def test_a_start_stop_range_is_the_number_of_iterations(runner):
    n = 6
    out = np.zeros(n, dtype=np.float32)
    runner(start_stop, out, np.int32(n))
    np.testing.assert_allclose(out, np.arange(n, dtype=np.float32))


def test_an_arithmetic_extent_is_computed_on_the_host(runner):
    out = np.zeros(8, dtype=np.float32)
    runner(minus_one, out, np.int32(4))
    np.testing.assert_allclose(out, np.array([0.0, 10.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0]))


def test_a_strided_range_lands_on_the_range_values(runner):
    out = np.zeros(8, dtype=np.float32)
    runner(strided, out, np.int32(7))
    np.testing.assert_allclose(
        out, np.array([100.0, 0.0, 102.0, 0.0, 104.0, 0.0, 106.0, 0.0], dtype=np.float32))


def test_a_negative_step_iterates_downwards(runner):
    out = np.zeros(6, dtype=np.float32)
    runner(downwards, out)
    np.testing.assert_allclose(out, np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32))


def test_a_runtime_step_dispatches_both_directions(runner):
    """The sign is a call-time value, so the guard tests both ends at once.

    `step > 0 ? i >= stop : i <= stop` is the only spelling that stays correct without
    knowing the sign at compile time; getting it wrong writes nothing for a downward range
    and past the end for an upward one.
    """
    for start, stop, step in ((0, 6, 2), (5, 0, -1)):
        out = np.zeros(8, dtype=np.float32)
        runner(runtime_step, out, np.int32(start), np.int32(stop), np.int32(step))
        wanted = set(range(int(start), int(stop), int(step)))
        written = {index for index, value in enumerate(out) if value}
        assert written == wanted, (written, wanted)
        for index in wanted:
            assert out[index] == pytest.approx(float(index) + 1.0)


def test_an_element_loop_dispatches_one_work_item_per_element(runner):
    values = np.arange(4, dtype=np.float32)
    out = np.zeros(1, dtype=np.float32)
    runner(element_dispatch, values, out)
    # Every work item stores `100 + v` into one slot, so the answer is whichever ran last;
    # what this pins is that the *element* is right for the item that ran.
    assert out[0] == pytest.approx(100.0 + values[int(out[0]) - 100])


def test_an_empty_range_launches_one_skipped_work_item(runner):
    """`range(0)` is a zero-length domain: the launch has to be legal and write nothing."""
    out = np.zeros(4, dtype=np.float32)
    runner(minus_one, out, np.int32(1))
    np.testing.assert_allclose(out, np.zeros(4, dtype=np.float32))


# ---------------------------------------------------------------------------
# What stays a walk
# ---------------------------------------------------------------------------


@kernel
def nested_walks(out: np.ndarray, limit: int):
    """A loop inside the work-item body is per-item code, whatever it iterates."""
    for i in range(out.shape[0]):
        steps = 0
        for k in range(0, limit):
            steps += 1
        out[i] = float(steps)


def test_a_nested_loop_is_still_a_walk(runner):
    limit = 5
    out = np.zeros(4, dtype=np.float32)
    runner(nested_walks, out, np.int32(limit))
    np.testing.assert_allclose(out, np.full(4, float(limit), dtype=np.float32))


@kernel(domain="out")
def gid_style_walk(out: np.ndarray):
    """A gid-style body has no dispatch, so its top-level loop is its own walk."""
    slot = get_global_id(0)
    total = 0
    for k in range(4):
        total += 1
    out[slot] = float(total)


def test_a_gid_style_body_keeps_its_own_loops(runner):
    out = np.zeros(2, dtype=np.float32)
    runner(gid_style_walk, out)
    np.testing.assert_allclose(out, np.full(2, 4.0, dtype=np.float32))


# ---------------------------------------------------------------------------
# The refusal that keeps a slot from being read as a value
# ---------------------------------------------------------------------------


@kernel
def writable_outer_count(out: np.ndarray):
    """`total` is declared `global`, so it travels as a writable slot, not as a value."""
    global total                                  # noqa: PLW0603 - the spelling under test
    for i in range(total):
        out[i] = 1.0


total = 4


def test_a_writable_outer_count_is_refused_by_name(gpu_backend):
    """The launch sizes a grid from a value; a `global` name is a location the device writes."""
    out = np.zeros(4, dtype=np.float32)
    with pytest.raises(SyntaxError) as caught:
        writable_outer_count[gpu_backend](out)
    message: str = str(caught.value)
    assert "writable slot" in message, message
    assert "range(...)" in message, message


# ---------------------------------------------------------------------------
# The generated source
# ---------------------------------------------------------------------------


def test_an_outer_count_reaches_the_generated_source_as_a_guard():
    """The emitted head is a gid plus a guard over the count, not a `for` loop."""
    from pygpgpu.kernel.translator import FunctionTranslator, infer_ctype

    raw = module_global_count.raw_func
    argument_types = [infer_ctype(np.zeros(4, np.float32))]
    translator = FunctionTranslator(raw, argument_types, "opencl",
                                    lambda name: raw.__globals__.get(name), {},
                                    is_kernel=True)
    translator.translate()
    body: str = "\n".join(source for _, source in translator.render_kernels("k"))
    assert "get_global_id(0)" in body
    assert "if (i >= COUNT)" in body, body
    assert "for (int" not in body, body
    assert translator.work_size_dims == [("COUNT", -2)]


def test_an_arithmetic_extent_carries_a_host_expression():
    """`range(n - 1)` has no single-argument extent, so the launch computes `len(range(...))`."""
    from pygpgpu.kernel.translator import FunctionTranslator, infer_ctype

    raw = minus_one.raw_func
    argument_types = [infer_ctype(np.zeros(8, np.float32)), infer_ctype(np.int32(4))]
    translator = FunctionTranslator(raw, argument_types, "opencl",
                                    lambda name: raw.__globals__.get(name), {},
                                    is_kernel=True)
    translator.translate()
    assert translator.work_size_dims == [("", -5)]
    assert translator.dispatch_count_code is not None
