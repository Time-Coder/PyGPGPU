"""A gid-style body keeps its own loops; a non-gid body's top-level loop IS the dispatch.

The dispatch is positional (see `dispatch_domain`): a top-level `for` in a kernel body is
the work-item dispatch, whatever its iterator says. The exception is a body that computes
its own work-item id at its own level (`lane = get_global_id(0)`, `i = blockIdx.x * ...`) --
its whole body already *is* one work item, so its top-level loops are its own walks. That is
the shape the work-group memory pattern needs:

    lane = get_global_id(0)
    for j in range(lane * 4, lane * 4 + 4):   # a walk, one per work item
        acc += x[j]
    buf = local_array_per_group(256, np.int32)   # device-only builtin
    buf[blockIdx][lane] = acc
    barrier()

Both halves of the old bug are pinned here. `body_tail` used to take the **last `ast.For` of
any kind** as the boundary between device code and the host tail, and `_outside_loops`
returned the whole body when it saw no dispatch loop at all -- so the loop was mistaken for
the dispatch and everything after it (the shared-memory declaration included) became the
host *tail*, where `local_array_per_group` ran with no work item.
"""
from __future__ import annotations

import numpy as np

from pygpgpu import barrier, blockIdx, get_global_id, kernel, local_array_per_group

ITEMS = 1024
LANES = 256


@kernel
def shared_sum_with_serial_loop(x: np.ndarray, out: np.ndarray):
    """Each work item sums its own four elements, then one lane adds the group's slots."""
    lane = get_global_id(0)

    acc = 0
    for j in range(lane * 4, lane * 4 + 4):
        acc += x[j]

    # A literal shape: the buffer is a fixed-size __shared__/__local array.
    buf = local_array_per_group(256, np.int32)
    buf[blockIdx][lane] = acc
    barrier()

    if lane == 0:
        total = 0
        for k in range(256):
            total += buf[blockIdx][k]
        out[0] = total


@kernel
def counted_sum(x: np.ndarray, out: np.ndarray, n: int):
    """The same work with no gid: the top-level loop is the dispatch."""
    for i in range(n):
        out[i] = x[i] * 2.0


def test_a_serial_loop_above_the_dispatch_keeps_the_body_on_the_device(gpu_backend):
    """`local_array_per_group` must reach the device, not the host tail."""
    x = np.arange(1, ITEMS + 1, dtype=np.int32)
    out = np.zeros(1, dtype=np.int32)
    shared_sum_with_serial_loop[gpu_backend][(1, LANES)](x, out)
    assert int(out[0]) == int(x.sum()), (int(out[0]), int(x.sum()))


def test_a_gid_style_body_has_no_dispatch_loop():
    """A body that computes its own work item keeps every top-level loop as a walk."""
    from pygpgpu.kernel.translator import (_dispatch_indexes, _is_gid_style,
                                           parse_kernel_body)

    body = parse_kernel_body(shared_sum_with_serial_loop.raw_func).body[0].body
    assert _is_gid_style(body)
    assert _dispatch_indexes(body) == []


def test_a_non_gid_body_dispatches_on_its_top_level_loop():
    """Without a work-item id, the top-level `for` is the launch -- count spelling aside."""
    from pygpgpu.kernel.translator import (_dispatch_indexes, _is_gid_style,
                                           parse_kernel_body)

    body = parse_kernel_body(counted_sum.raw_func).body[0].body
    assert not _is_gid_style(body)
    assert [type(body[index]).__name__ for index in _dispatch_indexes(body)] == ["For"]


def test_the_count_of_a_dispatch_is_its_iteration_count(runner):
    """`range(n)` is n work items, and the index is the range's own value."""
    n = 64
    x = np.arange(n, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    runner(counted_sum, x, out, np.int32(n))
    np.testing.assert_allclose(out, x * 2.0)


def test_a_nested_loop_is_still_a_walk(runner):
    """A `for` inside the dispatch body runs per work item, whatever its count is."""

    @kernel
    def nested(values: np.ndarray, out: np.ndarray):
        for i in range(out.shape[0]):
            total = 0
            for k in range(4):
                total += values[i]
            out[i] = total

    values = np.ones(8, dtype=np.float32)
    out = np.zeros(8, dtype=np.float32)
    runner(nested, values, out)
    np.testing.assert_allclose(out, np.full(8, 4.0, dtype=np.float32))
