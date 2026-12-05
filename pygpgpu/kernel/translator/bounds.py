# An index the translator can PROVE is past its buffer's end.
#
# A data-driven index (`bins[image[i]] += 1`) cannot be checked without paying a compare on
# every access in every kernel, which is why Taichi and Warp both leave an out-of-range index
# undefined and say so: Taichi "disables bounds checking by default and continues without
# generating a warning", and Warp treats an out-of-bounds access from invalid array contents
# as "a robustness issue rather than a vulnerability" because "validating contents on every
# operation adds computational cost". `_python_index` has said the same thing since it was
# written.
#
# What a translation-time check CAN do is refuse the index whose answer is knowable before
# the launch runs: a literal index against an extent the launch already knows. A buffer
# created in the body has a constant shape, a work-group buffer's declared shape travels with
# its value, and a baked shape is a literal the launch specialized on -- so `a[8]` on
# `np.zeros(4)` is refused with the numbers, where `a[k]` is left alone.
from __future__ import annotations
from typing import Optional, Tuple

from .notation import (
    BLOCK_ARRAY,
    WORK_GROUP_VALUES,
)


def provable_extent(binding:object, dim:int=0)->Optional[int]:
    """The extent of a binding the translator knows as a number, or None.

    Only the three sources that carry a literal: a per-work-item array created in the body
    (`("bodyarr", total, shape, element)`), a block-local buffer's own declaration
    (`("blockarr", ctype, c_name, total, extents)`), and a per-group slice whose remaining
    axes are already known (`("block_slice", ctype, remaining, offset)`). A parameter array's
    extent is a launch value, so it answers None and the index is left alone.
    """
    if not isinstance(binding, tuple) or not binding:
        return None
    head:object = binding[0]
    if head == "bodyarr" and len(binding) == 4:
        shape:Tuple[int, ...] = binding[2]
        return shape[dim] if 0 <= dim < len(shape) else None
    if head == BLOCK_ARRAY and len(binding) == 5:
        extents:Tuple[int, ...] = binding[4]
        return extents[dim] if 0 <= dim < len(extents) else None
    if head in WORK_GROUP_VALUES and len(binding) == 4:
        remaining:Tuple[int, ...] = binding[2]
        return remaining[dim] if 0 <= dim < len(remaining) else None
    return None


def out_of_range_reason(index:int, extent:int, name:str)->Optional[str]:
    """The refusal for a literal index this launch can prove is past `extent`.

    `None` when the index is in range, which includes every negative index inside
    `[-extent, -1]`: those are python's from-the-end spelling and `_python_index` already
    folds them. A negative index PAST the end has no element to name, so it refuses too
    rather than clamping to slot 0 and answering a number python never defined.
    """
    if -extent <= index < extent:
        return None
    if index >= extent:
        return (f"index {index} is past the end of '{name}', which holds {extent} "
                f"element(s): valid indices are 0..{extent - 1}"
                if extent > 0 else
                f"index {index} addresses '{name}', which holds no elements at all")
    return (f"index {index} is before the start of '{name}', which holds {extent} "
            f"element(s): valid indices are -{extent}..{extent - 1}")
