# The bracket-vs-domain coverage check a @graph node's launch applies.
#
# A launch enumerating fewer work items than the node's magic loop traverses
# stops short of part of the domain and silently leaves it untouched -- the
# plain launch path refuses the same shape (`_phase3` spells its own message
# over the same derivation, in the launch's own terms), and the graph node
# refuses it with this module's answer. The domain derives from the compiled
# entry's launch dimensions (the same markers the plain path reads) resolved
# against the graph's own facts: a mapped parameter's call value, a receiver
# member's instance value, or a body creation's warm-up array. The check runs
# at executor instantiation, where the first call's values are in hand; a
# same-signature call carries the same shapes, so one answer covers them all.
from __future__ import annotations

from typing import Dict, List, Optional, Tuple


def _node_domain(node: object, work_size_dims: "List[object]",
                 param_names: Dict[int, str], values: Tuple[object, ...],
                 instance: object, member_names: List[str]) -> "List[int]":
    """The extents the node's magic loop traverses, in launch order.

    The same derivation the plain launch path runs in `_phase3` over
    `plan.full`, resolved from the graph's own facts: a mapped parameter's
    value (array shape or a counted extent), a receiver member's instance
    value, or a literal. The dimensions spell the same markers the plain
    path reads -- `>= 0` an axis of the array at `full[pi]`, `-1` the whole
    shape (`domain=`), `-2` an integer supplied as an argument, `-3` a
    receiver-struct member, `pi is None` a literal count. The loop may
    traverse more than three axes: the caller folds the total.
    """
    extents: List[int] = []
    member_index: int = 0
    for entry_dim in work_size_dims:
        pair: Tuple[Optional[int], int] = entry_dim  # ty: ignore[invalid-assignment]
        parameter_index: Optional[int] = pair[0]
        dim: int = pair[1]
        if dim == -5:
            raise ValueError(
                f"{getattr(node, 'name', 'this graph node')}(): its dispatch's extent is "
                f"computed on the host from the call's values (`len(<the iterator>)`, as in "
                f"`range(n - 1)`), which a graph node cannot re-derive from its own mapping. "
                f"State the work size on the call instead: "
                f"`k[(blocks, threads)](...)`")
        if parameter_index is None:
            extents.append(dim)
            continue
        name: str = param_names.get(parameter_index, "")
        if dim == -3:
            # A receiver-struct member holds the count: the plain path reads
            # it off the packed structure, which carries the instance's own
            # value -- reading the member off the instance answers the same
            # number.
            member: str = member_names[member_index]
            member_index += 1
            extents.append(int(getattr(instance, member)))
            continue
        value: object = self_value_of(node, name, values, instance)
        if dim == -2:
            extents.append(int(value))  # ty: ignore[invalid-argument-type]
            continue
        shape: Tuple[int, ...] = tuple(int(s) for s in value.shape)  # ty: ignore[unresolved-attribute]
        if dim >= 0:
            extents.append(shape[dim])
        else:
            extents.extend(shape)
    return extents


def self_value_of(node: object, name: str, values: Tuple[object, ...],
                  instance: object) -> object:
    """The value one device parameter name carries at a graph node's launch."""
    if name in node.arg_params:  # ty: ignore[unresolved-attribute]
        return values[node.arg_params[name]]  # ty: ignore[unresolved-attribute]
    if name.startswith("_self_") and instance is not None:
        return getattr(instance, name[len("_self_"):])
    if name in node.arg_members:  # ty: ignore[unresolved-attribute]
        # A receiver member fed as an ARGUMENT: the launch binds the graph's
        # own buffer for it and reads the member off the instance, the same
        # derivation `bindings._extent_source` bakes in -- it answers
        # ("member", name) for exactly this parameter. The lookup used to
        # fall through to the KeyError below, so a node whose loop domain IS
        # a member argument died in the warm-up, before any executor
        # existed, with a bare KeyError naming no fix (G-18).
        return getattr(instance, node.arg_members[name])  # ty: ignore[unresolved-attribute]
    if name in node.arg_created:  # ty: ignore[unresolved-attribute]
        # A body creation: the plan freezes its shape, but the extent reads
        # the first call's fresh array -- its shape IS the plan's frozen one
        # on every call, so the warm-up's fresh zeros answer honestly.
        return _warm_creation_value(name, node)
    raise KeyError(f"the node's domain names '{name}', which no argument maps")


def _warm_creation_value(name: str, node: object) -> object:
    """The creation array one warm-up value carries, by kernel parameter name."""
    value: object = getattr(node, "_warm_values", {}).get(name)
    if value is None:
        raise KeyError(f"the creation '{name}' has no warm-up value")
    return value


def _bracket_work_items(work_sizes: object, kernel_name: str) -> int:
    """The total work items one node bracket supplies, CUDA's pair spelling."""
    if isinstance(work_sizes, int) and not isinstance(work_sizes, bool):
        return int(work_sizes)
    if isinstance(work_sizes, tuple):
        if len(work_sizes) == 1:
            return int(work_sizes[0])
        if len(work_sizes) == 2 and all(isinstance(part, int) for part in work_sizes):
            return int(work_sizes[0]) * int(work_sizes[1])
    raise ValueError(
        f"the bracket {work_sizes!r} is not a work size for the node launching "
        f"'{kernel_name}': a graph node takes `[total]` or `[(blocks, threads)]`")


def _node_coverage_from_entry(node: object, cache_entry: Tuple,
                              values: Tuple[object, ...],
                              instance: object) -> None:
    """`_node_coverage` over a compiled cache entry's recorded facts.

    The entry carries the launch dimensions (`[2]`) and the parameter-name
    table (`[8]["param_names"]`); the receiver-member extents (`-3` markers)
    name their members in the same order the meta records them.
    """
    launch_meta: Dict[str, object] = cache_entry[8]
    param_names: Dict[int, str] = launch_meta.get("param_names") or {}  # ty: ignore[invalid-assignment]
    member_names: List[str] = list(launch_meta.get("work_size_members") or [])  # ty: ignore[invalid-argument-type]
    _node_coverage(node, cache_entry[2],
                   param_names, member_names,
                   values, instance)


def _node_coverage(node: object, work_size_dims: object,
                   param_names: object, member_names: object,
                   values: Tuple[object, ...], instance: object) -> None:
    """The bracket-vs-domain coverage check, the plain launch path's own rule.

    A launch enumerating fewer work items than the magic loop traverses
    stops short of part of the domain and silently leaves it untouched --
    the same refusal `Kernel.__call__` makes (the plain path's message is
    spelled in `_phase3`; the graph's names the node and the bracket). A
    larger bracket is fine: the per-axis bounds guard skips the excess.
    A gid-style body states its domain with the bracket alone
    (`work_size_dims` empty), and there is nothing to compare. The check
    runs at instantiation AND per call: a counted domain (`range(n)` over a
    parameter) reads the call's own n, so a later call of the same
    signature may carry a bigger n than its bracket covers -- the executor
    cache keys scalars by type, and only the VALUE decides this check.
    """
    dims: List[object] = list(work_size_dims or [])  # ty: ignore[invalid-argument-type]
    names: Dict[int, str] = param_names if isinstance(param_names, dict) else {}
    members: List[str] = list(member_names or [])  # ty: ignore[invalid-argument-type]
    if not dims:
        return
    extents: List[int] = _node_domain(node, dims, names,
                                      values, instance, members)
    if not extents:
        return
    needed: int = 1
    for extent in extents:
        needed *= int(extent)
    kernel_name: str = node.kernel.raw_func.__name__  # ty: ignore[unresolved-attribute]
    supplied: int = _bracket_work_items(node.work_sizes, kernel_name)  # ty: ignore[unresolved-attribute]
    if supplied < needed:
        raise ValueError(
            f"the node launching '{kernel_name}' spells the "
            f"bracket {node.work_sizes!r} ({supplied} work items), but its magic "  # ty: ignore[unresolved-attribute]
            f"loop traverses {tuple(extents)} ({needed} of them), so the rest of "
            f"the domain would never be visited. Any launch shape is accepted as "
            f"long as it covers {needed} work items; a larger bracket is fine, "
            f"and the plain call refuses the same shape with the same rule")
