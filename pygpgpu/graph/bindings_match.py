"""The layout-match half of the graph executor bindings, split by subject.

``bindings.py`` owns the scalar/extent arithmetic every executor shares; these are
the functions that decide whether a kernel's compiled cache entry is the one a node
launches -- the pointer layout, the element dtypes and the byte counts the executor's
buffers are sized from. Keeping them in their own module is what keeps ``bindings.py``
inside the file-size budget; they are re-exported there, so every existing import
site keeps working.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .. import numpy as gnp
from ..kernel import PyKernel
from .plan import GraphConditional, GraphPlan

# The pointer-dtype tables live in `bindings_tables` so this module and the executor
# bindings can both read them without an import cycle.
from .bindings_tables import (
    _comparable_dtype,
    _is_shared_buffer_param,
    _pointer_dtype_of,
)


def _array_extents_from_values(plan: GraphPlan, param_names: List[str],
                               values: Tuple[object, ...]) -> Dict[int, Tuple[int, np.dtype]]:
    """`(nbytes, dtype)` per graph ARRAY parameter, from the first call's values.

    A graph parameter is an ARRAY when some node's compiled kernel declares a
    pointer argument fed by it -- pointer-ness lives on the compiled layout,
    which the warm-up left in the kernel's cache; a parameter that only feeds
    scalars gets no buffer and never takes part in the copy rounds. The plan's
    nodes must have `device_kernel` resolved BEFORE this runs. A CONDITIONAL
    body's nodes count: a branch may run on any call, so its arrays are
    allocated (and read back) regardless of whether it did.
    """
    wanted: set = set()
    for node in plan.nodes:
        if isinstance(node, GraphConditional):
            node_iterable: List[object] = [b for body in node.bodies for b in body]
        else:
            node_iterable = [node]
        for walked in node_iterable:
            device_kernel: object = walked.device_kernel  # ty: ignore[unresolved-attribute]
            for name, arg_info in device_kernel.args.items():  # ty: ignore[unresolved-attribute]
                if arg_info.is_ptr and name in walked.arg_params:  # ty: ignore[unresolved-attribute]
                    wanted.add(walked.arg_params[name])  # ty: ignore[unresolved-attribute]
    extents: Dict[int, Tuple[int, np.dtype]] = {}
    for graph_index in sorted(wanted):
        value: object = values[graph_index]
        if isinstance(value, gnp.ndarray):
            extents[graph_index] = (value.data.nbytes, value.dtype)
        elif isinstance(value, np.ndarray):
            extents[graph_index] = (value.nbytes, value.dtype)
        else:
            raise TypeError(
                f"the graph parameter '{param_names[graph_index]}' feeds a kernel's "
                f"pointer argument but the call passed a "
                f"{type(value).__name__}: an array argument is an array")
    return extents


def _member_arrays_of(node: object, instance: object) -> set:
    """The kernel params fed by an NDARRAY receiver member (pointer carriers).

    A member argument is a scalar fact until the instance's value says
    otherwise: a scalar member fills a value slot, an ndarray member binds
    the graph's own buffer and is a pointer carrier -- which is what the
    layout match and the executor's buffer set both need. The first call's
    instance is the fact, the same way a graph parameter's array-ness is.
    """
    if instance is None:
        return set()
    return {param for param, member in node.arg_members.items()  # ty: ignore[unresolved-attribute]
            if isinstance(getattr(instance, member, None), np.ndarray)}


def _node_arg_dtypes(node: object, values: Tuple[object, ...],
                     instance: object,
                     created_by_name: Dict[str, object]) -> Dict[str, np.dtype]:
    """The element dtype each kernel argument's ARRAY source carries.

    The mapping a layout match checks the compiled entry against: a
    parameter fed by a graph parameter takes the call value's dtype, one fed
    by a body creation the plan's frozen dtype, one fed by a receiver member
    the instance's array dtype. A parameter whose argument is a scalar (or
    absent from all three maps) is not in the answer -- the match leaves its
    dtype unchecked.
    """
    expected: Dict[str, np.dtype] = {}
    for kernel_param, graph_index in node.arg_params.items():  # ty: ignore[unresolved-attribute]
        value: object = values[graph_index]
        if isinstance(value, np.ndarray):
            expected[kernel_param] = value.dtype
    for kernel_param, created_name in node.arg_created.items():  # ty: ignore[unresolved-attribute]
        created: object = created_by_name.get(created_name)
        if created is not None:
            expected[kernel_param] = created.dtype  # ty: ignore[unresolved-attribute]
    for kernel_param, member in node.arg_members.items():  # ty: ignore[unresolved-attribute]
        member_value: object = getattr(instance, member, None)
        if isinstance(member_value, np.ndarray):
            expected[kernel_param] = member_value.dtype
    return expected


def _matching_cache_entry(kernel: "PyKernel", node: object, array_params: set,
                          member_arrays: set, device_keys: "List[str]",
                          expected_dtypes: Dict[str, np.dtype],
                          scene_pointers: Optional[Dict[str, List[str]]] = None
                          ) -> Optional[Tuple]:
    """The kernel's cache ENTRY one node launches, or None.

    The ONE match every reader of the cache shares -- the warm-up's
    already-compiled probe and coverage-facts fetch, each executor's
    `_device_kernel`, and the coverage check the warm-up applies -- so the
    readers can never disagree: an entry is this node's when its key names
    one of the devices the graph runs on AND its parameter layout fits the
    node's mapping AND every pointer parameter whose source array is in
    hand declares that array's element dtype. The dtype half is what keeps
    a second dtype from reusing the first dtype's specialization ([G-02] of
    the defect reference): one kernel's dtype specializations spell the
    SAME pointer names, so the layout alone matched the first entry and the
    launch reinterpreted the bytes. The full entry travels (the compiled
    oop Kernel is [0]), because the coverage check reads the launch
    dimensions it records beside the kernel. ``scene_pointers`` names, per
    node SCENE parameter, the pointers its flattening declares this call
    (see `_fits_layout`).
    """
    for cache_key, entry in kernel._cache.items():
        parts: List[str] = cache_key.split("|", 2)
        if len(parts) < 2 or parts[1] not in device_keys:
            continue
        if _fits_layout(entry[0], node, array_params, member_arrays,
                        expected_dtypes, scene_pointers):
            return entry
    return None


def _fits_layout(device_kernel: object, node: object, array_params: set,
                 member_arrays: Optional[set] = None,
                 expected_dtypes: Optional[Dict[str, np.dtype]] = None,
                 scene_pointers: Optional[Dict[str, List[str]]] = None) -> bool:
    """Whether a cache entry's parameter list fits the node's declared mapping.

    A magic-loop kernel's signature carries the shape extents of its arrays
    (`_out_shape0`), which the translator derives from the body's own
    arguments. The entry a warm launch left fits when its POINTER arguments
    are exactly the mapped parameters that carry ARRAYS, in declaration
    order -- the scalar extents trail them and the launch fills their slots
    per call. Array-ness is the decorator's first-call fact (a graph
    parameter can be a scalar one node passes as a value); the kernel's own
    parameter order comes from its raw function, because the PyKernel
    carries no parsed layout. A BODY CREATION is always an array (the plan's
    own buffer, sized by the frozen shape), so a parameter fed by one counts
    the same way a mapped array parameter does -- and so does a parameter
    fed by an NDARRAY receiver member (`member_arrays`, from the first
    call's instance: the executor binds its own buffer for it). A
    METHOD-KERNEL node leads its signature with the receiver struct pointer
    and trails the caller's arrays with its `_self_<attr>` member arrays --
    the executor binds both from the per-call instance -- so they join the
    expected list in the order the entry spells them.

    `expected_dtypes` adds the dtype half of the match: for every kernel
    parameter whose source array is in hand (a graph parameter's call value,
    a body creation's plan dtype, a receiver member's instance array), the
    entry's pointer must declare that array's element dtype. Every dtype
    specialization of one kernel spells the same pointer names, so without
    it the first specialization in the cache won for a second dtype and the
    launch reinterpreted the bytes (the graph cache's G-02).

    A node SCENE parameter (`rt.Scene`) is one kernel parameter that the
    launch flattens into several device pointers -- its triangle arrays and,
    for custom primitives, the pack's arrays. `scene_pointers` names them
    per scene parameter, read from the scene's manifest THIS call, so a
    scene parameter matches exactly the entry compiled for its primitive
    layout: an entry with a pack the scene no longer carries (or without the
    pack it now needs) does not fit.
    """
    from .vet import _positional_params
    member_arrays = member_arrays if member_arrays is not None else set()
    scenes = scene_pointers if scene_pointers is not None else {}
    raw_order: List[str] = _positional_params(node.kernel.raw_func)  # ty: ignore[unresolved-attribute]
    mapped: List[str] = []
    for name in raw_order:
        is_scene: bool = name in scenes
        is_mapped_array: bool = (
            (name in node.arg_params  # ty: ignore[unresolved-attribute]
             and node.arg_params[name] in array_params)  # ty: ignore[unresolved-attribute]
            or name in node.arg_created  # ty: ignore[unresolved-attribute]
            or name in member_arrays)
        if is_scene:
            mapped.extend(scenes[name])
        elif is_mapped_array:
            mapped.append(name)
    entry_pointers: List[str] = [name for name, arg in device_kernel.args.items()  # ty: ignore[unresolved-attribute]
                                 if arg.is_ptr and not _is_shared_buffer_param(name)]
    if expected_dtypes:
        for name, arg in device_kernel.args.items():  # ty: ignore[unresolved-attribute]
            if not arg.is_ptr:
                continue
            expected: Optional[np.dtype] = expected_dtypes.get(name)
            if expected is None:
                continue
            declared: Optional[np.dtype] = _pointer_dtype_of(arg)
            if declared is not None \
                    and _comparable_dtype(declared) != _comparable_dtype(expected):
                return False
    self_param: str = getattr(node.kernel, "_self_param", "") or ""  # ty: ignore[unresolved-attribute]
    if getattr(node.kernel, "_is_method", False) and self_param:  # ty: ignore[unresolved-attribute]
        # The receiver's pointers are whatever the entry spells: the struct
        # pointer is present only when the kernel has scalar members (a
        # body that reads only ndarray members carries no struct), and the
        # member arrays follow the caller's params. What must hold is that
        # the NON-receiver pointers equal the mapped list in order, and the
        # struct pointer is there exactly when the warm-up packed one.
        write_back: object = getattr(node.kernel, "_receiver_write_back", None)  # ty: ignore[unresolved-attribute]
        attrs: object = write_back[2] if write_back else ()  # ty: ignore[not-subscriptable]
        struct_attrs: List[str] = [str(attr) for attr in attrs]  # ty: ignore[not-iterable]
        other_ptrs: List[str] = [name for name in entry_pointers
                                 if name != self_param
                                 and not name.startswith(f"_{self_param}_")]
        struct_present: bool = self_param in entry_pointers
        return other_ptrs == mapped and struct_present == bool(struct_attrs)
    return entry_pointers == mapped


__all__ = ["_array_extents_from_values", "_fits_layout", "_matching_cache_entry",
           "_member_arrays_of", "_node_arg_dtypes"]
