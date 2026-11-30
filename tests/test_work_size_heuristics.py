# The work-size heuristics, unit-tested.
#
# `utils/work_size.py` chooses every automatic launch shape this package makes, and the
# failure it hides is silent: a work size that covers the wrong extent still computes,
# the kernel still runs, and the answer is wrong on the device. The bracket tests
# (`test_work_size_bracket.py`) pin the caller-facing spelling; these pin the
# heuristics themselves -- pure host functions, no device needed:
#
# - `detect_work_size`: the local size divides every extent (no work item past the
#   array without a guard), the budget clamps to the device's real limits, and the
#   padding variant rounds the global up to a local multiple;
# - `local_size_for_global`: same division rule for the caller-supplied global;
# - `blocks_to_global`: the CUDA bracket's one translation, and the rank check.
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from pygpgpu.utils.work_size import (  # noqa: E402
    blocks_to_global,
    detect_global_size,
    detect_work_size,
    local_size_for_global,
)


def _divides_every(local: "tuple[int, ...]", shape: "tuple[int, ...]") -> bool:
    return all(extent % size == 0 for extent, size in zip(shape, local))


# ------------------------------------------------------------- detect_work_size

@pytest.mark.parametrize("shape", [(1000,), (100_000,), (997,), (4096, 256), (2, 3, 5)])
def test_the_local_size_divides_every_extent(shape: "tuple[int, ...]") -> None:
    """Without padding the global equals the shape: nothing runs past the array."""
    global_ws, local_ws = detect_work_size(256, shape, allow_padding=False)
    assert _divides_every(local_ws, shape)
    assert global_ws == tuple(shape)


def test_the_budget_clamps_to_the_device_group_limit() -> None:
    """A requested 256-thread group on a device that allows 60 clamps to 60."""
    _global_ws, local_ws = detect_work_size(256, (100_000,), max_work_group_size=60)
    assert sum(local_ws) <= 60
    assert _divides_every(local_ws, (100_000,))


@pytest.mark.parametrize("shape,limits", [
    ((100_000,), (32, 32, 64)),          # 1-D clamps against axis 0's limit
    ((1000, 512), (32, 32, 64)),         # 2-D clamps against axes 0 and 1
    ((8, 8, 128), (32, 32, 64)),         # 3-D, one axis at its own limit
])
def test_the_budget_clamps_to_the_per_axis_limits(
        shape: "tuple[int, ...]", limits: "tuple[int, ...]") -> None:
    """OpenCL's per-axis CL_KERNEL_MAX_WORK_ITEM_SIZES bound one axis each, not the
    sum -- and a 1-D launch reads only the first axis's limit."""
    _global_ws, local_ws = detect_work_size(
        256, shape,
        max_work_group_size=max(limits), max_work_item_sizes=limits)
    assert all(size <= limit for size, limit in zip(local_ws, limits))
    assert _divides_every(local_ws, shape)


def test_padding_rounds_the_global_up_to_a_local_multiple() -> None:
    """A prime extent pads: the guard (which every @kernel emits) skips the excess."""
    global_ws, local_ws = detect_work_size(256, (997,), allow_padding=True)
    assert _divides_every(local_ws, global_ws)
    assert global_ws[0] >= 997
    assert global_ws[0] % local_ws[0] == 0


def test_a_small_shape_gets_a_small_group() -> None:
    """A 4-element array must not launch a 256-wide group on 4 work items."""
    _global_ws, local_ws = detect_work_size(256, (4,))
    assert sum(local_ws) <= 4


# --------------------------------------------------------- local_size_for_global

def test_the_local_size_divides_a_caller_supplied_global() -> None:
    for shape in [(100_000,), (1000, 512), (997,)]:
        local_ws = local_size_for_global(shape, 256)
        assert _divides_every(local_ws, shape)


def test_local_size_for_global_clamps_to_the_device() -> None:
    local_ws = local_size_for_global((100_000,), 256, max_work_group_size=48)
    assert sum(local_ws) <= 48
    assert _divides_every(local_ws, (100_000,))


def test_an_empty_global_answers_an_empty_local() -> None:
    assert local_size_for_global(()) == ()


def test_a_zero_local_is_refused_by_detect_global_size() -> None:
    with pytest.raises(ValueError, match="cannot be zero"):
        detect_global_size((0,), (100,))


# ---------------------------------------------------------------- blocks_to_global

def test_the_bracket_maps_onto_opencl_its_own_way() -> None:
    """`(blocks, threads)` -> `global = blocks * threads`, `local = threads`."""
    global_ws, local_ws = blocks_to_global((4, 256), (16, 1))
    assert global_ws == (64, 256)
    assert local_ws == (16, 1)


def test_a_rank_mismatch_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="mixes a"):
        blocks_to_global((4,), (16, 1))


def test_the_derived_global_really_divides_by_the_local() -> None:
    """The quotient IS the block count -- the fact that removes the divisibility
    check, pinned so a future edit cannot silently break it."""
    global_ws, local_ws = blocks_to_global((625, 160), (160, 1))
    assert all(g % l == 0 for g, l in zip(global_ws, local_ws))
