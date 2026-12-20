"""Resolving a launch's magic-loop extents on the host.

The extents are read from `plan.full` (the launch's packed device arguments) and the
compiled `work_size_dims` metadata: an array axis, a literal count, an `@kernel(domain=...)`
shape, a receiver member or a dispatch expression (`range(x.shape[0] - 1)`). They are
needed twice: to derive the launch geometry and, for the fpga backend, to fill the hidden
`_hls_count` work-loop bound. Computing them before the first `_build_phase_args` call
lets both read the same list.
"""
from __future__ import annotations

from typing import List, Tuple

from .dispatch_count import _dispatch_count
from ..translator import _unpack_count_message


def resolve_loop_extents(plan: object) -> List[int]:
    """The extents the magic loop (or the declared domain) traverses, fastest first."""
    extents: List[int] = []
    if not plan.work_size_dims:
        return extents
    # A dim of -1 is an `@kernel(domain=...)` declaration: that array contributes
    # all of its dimensions, matching what np.ndindex(x.shape) would give. An entry
    # with no parameter index is a literal count, as in np.ndindex(2, 3).
    plan.member_index = 0
    for plan.pi, dim in plan.work_size_dims:
        if dim == -5:
            # The extent is what `len(<the dispatch's iterator>)` answers for THIS
            # call: `range(x.shape[0] - 1)`, `range(0, n, 2)`, `range(8)` -- the
            # count of iterations, which is no single argument's value.
            extents.append(_dispatch_count(plan))
            continue
        if plan.pi is None:
            extents.append(dim)
            continue
        if dim == -2:
            # A host-side integer supplied as an argument, used as an extent:
            # `np.ndindex(self.image_height, self.image_width)`.
            extents.append(int(plan.full[plan.pi]))
            continue
        if dim == -3:
            # The extent is a receiver-struct member: full[pi] is the ctypes
            # structure the caller handed over, and the member holds the count.
            plan.member_name = plan.launch_meta.get("work_size_members", [])[plan.member_index]
            plan.member_index += 1
            extents.append(int(getattr(plan.full[plan.pi], plan.member_name)))
            continue
        shape: Tuple[int, ...] = tuple(int(s) for s in plan.full[plan.pi].shape)
        if dim >= 0:
            if dim >= len(shape):
                # The loop asks for an axis the array does not have. numpy raises
                # this as an unpacking error from the `for` itself, so the launch
                # says it in the same words instead of letting an index slip out.
                raise ValueError(
                    f"{_unpack_count_message(dim + 1, len(shape))}: "
                    f"'{plan.launch_meta['param_names'].get(plan.pi, 'the array')}' has shape "
                    f"{shape}")
            extents.append(shape[dim])
        else:
            extents.extend(shape)
    return extents


def hls_work_count(plan: object) -> int:
    """The value the fpga top's hidden `_hls_count` parameter receives.

    A caller's bracket states the work-item total outright (and the coverage check has
    already refused one smaller than a magic loop's domain); without one the count is
    the product of the loop's extents, which for a `@kernel(domain=...)` or a literal
    count is the only place the domain exists. A gid-style body's bracket is its whole
    domain, so the same rule answers it.
    """
    supplied = getattr(plan, "global_size", None)
    if supplied:
        total = 1
        for size in supplied:
            total *= int(size)
        return total
    total = 1
    for extent in getattr(plan, "loop_extents", None) or ():
        total *= int(extent)
    return total
