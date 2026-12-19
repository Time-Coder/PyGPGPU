# The backend-neutral half of a graph executor: the scalar/extent helpers, the
# layout match, and the pool a stream-starved launch queues behind.
#
# The CUDA and HIP executors are structurally identical -- what differs is the
# ABI (the node-params struct and the entry-point names), and both reach the
# SAME neutral facts from here: the extents a translator derives from its
# arrays, the ctypes carriers one scalar parameter needs, the layout match
# that keeps a wrong cache entry from being mistaken for a node's kernel, and
# the byte counts the graph's own buffers are sized with. Everything here is a
# pure function of its arguments -- no graph state -- which is what makes it
# shareable: the executors own the graph lifecycle and the per-call bindings,
# and this module owns the arithmetic.
from __future__ import annotations

import ctypes
from ctypes import (c_void_p)
from typing import Dict, List, Optional, Tuple

import numpy as np


from .literals import _UNRESOLVED
from .plan import GraphConditional, GraphPlan  # noqa: F401 (re-exported for callers)
from .bindings_tables import (  # noqa: F401 (the pointer-dtype tables, shared with the match)
    _PTR_ELEMENT_DTYPES,
    _SCALAR_SLOT_TYPES,
    _SHARED_BUFFER_PARAM,
    _comparable_dtype,
    _is_shared_buffer_param,
    _pointer_dtype_of,
)
from .bindings_match import (  # noqa: F401 (re-exported: the match half of this module)
    _array_extents_from_values,
    _fits_layout,
    _matching_cache_entry,
    _member_arrays_of,
    _node_arg_dtypes,
)


def _extent_source(node: object, name: str) -> "Optional[object]":
    """The array an extent scalar derives from, or None for a body scalar.

    The translator names the extents it derives after the array they bound:
    `_out_shape0` is `out.shape[0]`, `_out_tail1` is the sub-array extent
    after a partial index, `_out_stride2` a flattening stride. The prefix is
    the mangled array name (`naming.device_name`), which for the plain
    identifiers a graph body names is the name itself. A mapped graph
    parameter answers `('param', index)`; a BODY CREATION answers
    `('created', name)` -- the launch reads the shape from the plan's
    CreatedBuffer (its frozen extents), never from the per-call values.
    Anything that does not parse as an extent of a mapped parameter is a
    body scalar the caller passed.
    """
    for kernel_param, graph_index in node.arg_params.items():  # ty: ignore[unresolved-attribute]
        prefix: str = f"_{kernel_param}_shape"
        if name.startswith(prefix):
            suffix: str = name[len(prefix):]
            if suffix.isdigit() and _is_reshapeable(node, kernel_param):
                return ("param", graph_index)
        tail_prefix: str = f"_{kernel_param}_tail"
        if name.startswith(tail_prefix) or name.startswith(f"_{kernel_param}_stride"):
            if _is_reshapeable(node, kernel_param):
                return ("param", graph_index)
    for kernel_param, created_name in node.arg_created.items():  # ty: ignore[unresolved-attribute]
        prefix: str = f"_{kernel_param}_shape"
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            return ("created", created_name)
        tail_prefix: str = f"_{kernel_param}_tail"
        if name.startswith(tail_prefix) or name.startswith(f"_{kernel_param}_stride"):
            return ("created", created_name)
    for kernel_param, member_name in node.arg_members.items():  # ty: ignore[unresolved-attribute]
        # A RECEIVER-MEMBER array (`self.table` feeding `v`): its extents
        # derive from the call's instance per launch -- the same answer the
        # plain path bakes from the caller's array.
        prefix: str = f"_{kernel_param}_shape"
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            return ("member", member_name)
        tail_prefix: str = f"_{kernel_param}_tail"
        if name.startswith(tail_prefix) or name.startswith(f"_{kernel_param}_stride"):
            return ("member", member_name)
    return None


def _is_reshapeable(node: object, kernel_param: str) -> bool:
    """Whether the extent's array is itself a graph parameter the values carry."""
    return kernel_param in node.arg_params  # ty: ignore[unresolved-attribute]


def _extent_of_shape(name: str, shape: Tuple[int, ...]) -> object:
    """`_extent_of` over an already-frozen shape (a plan creation's)."""
    if "_shape" in name:
        dim: int = int(name.rsplit("_shape", 1)[1])
        return int(shape[dim])
    if "_tail" in name:
        count: int = int(name.rsplit("_tail", 1)[1])
        return int(np.prod(shape[count:], dtype=np.int64)) if count < len(shape) else 1
    if "_stride" in name:
        stride_marker: str = name.rsplit("_stride", 1)[1]
        if stride_marker.isdigit():
            axis: int = int(stride_marker)
            strides: Tuple[int, ...] = _contiguous_strides(shape)
            return int(strides[axis]) if axis < len(strides) else 1
        return 1
    raise NotImplementedError(f"the extent '{name}' has no derivation")


def _extent_of(name: str, array_value: object) -> object:
    """The number one extent parameter carries, from its source array's shape."""
    shape: Tuple[int, ...] = tuple(array_value.shape)  # ty: ignore[unresolved-attribute]
    if "_shape" in name:
        dim: int = int(name.rsplit("_shape", 1)[1])
        return int(shape[dim])
    if "_tail" in name:
        count: int = int(name.rsplit("_tail", 1)[1])
        return int(np.prod(shape[count:], dtype=np.int64)) if count < len(shape) else 1
    if "_stride" in name:
        # The row-major stride of the flattening (the plain path spells it the
        # same way): strides over the remaining axes, fastest first.
        stride_marker: str = name.rsplit("_stride", 1)[1]
        if stride_marker.isdigit():
            axis: int = int(stride_marker)
            strides: Tuple[int, ...] = _contiguous_strides(shape)
            return int(strides[axis]) if axis < len(strides) else 1
        return 1
    raise NotImplementedError(f"the extent '{name}' has no derivation")


def graph_index_of(node: object, name: str) -> int:
    """The graph parameter index one kernel argument reads (the decorator's mapping)."""
    return node.arg_params[name]  # ty: ignore[unresolved-attribute]


def _contiguous_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    """The C-contiguous strides of a shape, fastest axis first (elements, not bytes)."""
    strides: List[int] = []
    running: int = 1
    for extent in reversed(shape):
        strides.append(running)
        running *= extent
    return tuple(strides)


def const_slot_value(node: object, name: str, frozen: object,
                     plan: Optional[object]) -> object:
    """The value one build-time scalar argument carries THIS call (G-10).

    A literal argument stays frozen -- python would answer the same literal
    every call, because a literal cannot change. A module constant (or
    arithmetic over one) re-folds its own expression against the defining
    module's CURRENT globals, through the folder of the scope the expression
    was spelled in: a spliced subgraph node's own expressions were spelled in
    the CALLEE's module, the call-site constants the parent passed in the
    PARENT'S -- `plan.const_folders[node.name]` names the callee's folder
    when the plan carries one for this node, and `plan.const_folder` (the
    parent's own) is the fallback. The same lookup the python oracle performs
    by simply running the body is what makes the device agree with it on a
    changed constant. The frozen snapshot answers when the re-fold cannot
    (the name the expression carried was deleted, or the folder is absent on
    a plan built before the fact).
    """
    exprs: Dict[str, object] = getattr(node, "const_exprs", None) or {}
    expr: object = exprs.get(name)
    if expr is None or plan is None:
        return frozen
    folders: Dict[str, object] = getattr(plan, "const_folders", None) or {}
    folder: object = folders.get(getattr(node, "name", None))
    if folder is None:
        folder = getattr(plan, "const_folder", None)
    if folder is None:
        return frozen
    value: object = folder.literal_object(expr)  # ty: ignore[unresolved-attribute]
    return frozen if value is _UNRESOLVED else value


def creation_initial_value(created: object, plan: Optional[object]) -> np.ndarray:
    """The bytes a creation's device buffer must hold at instantiation (G-17).

    The oracle reads `np.zeros` per call (`empty` reads as zeros, whose answer must
    not depend on uninitialized memory) and `np.full`'s fill value; the executor's
    buffer is long-lived, so the ONE write it gets at instantiation has to say the
    same thing. A fresh allocation that happens to land on zeroed pages used to pass,
    which is why single runs looked correct while repeated ones read garbage.
    """
    array: np.ndarray = np.zeros(created.shape, dtype=created.dtype)  # ty: ignore[unresolved-attribute]
    fill: object = (plan.creation_fill.get(created.name, 0)  # ty: ignore[unresolved-attribute]
                    if plan is not None else 0)
    if fill:
        array[...] = fill
    return np.ascontiguousarray(array)


def _scalar_slot(base_type: str) -> object:
    """The ctypes carrier one scalar parameter's value lives in."""
    try:
        return _SCALAR_SLOT_TYPES[base_type]()
    except KeyError:
        raise NotImplementedError(
            f"a graph node's scalar parameter of type '{base_type}' has no ctypes "
            f"carrier yet") from None


# The device type name one pointer parameter declares -> the numpy dtype its
# elements carry. This is a fact of the DEVICE vocabulary every backend
# agrees on (a vector is a layout of its components), so one neutral table
# serves the match for cuda, hip and opencl alike. The `char`...`ulong`
# widths are the same ctypes classes the scalar slots use, and `long` is
# 64 bits on every backend this table serves (the CUDA C spelling that makes
# it 32 bits is rewritten to `long long` before it reaches a kernel's
# parameter list -- see `translator._CUDA_TYPE_NAMES`).
# The value is the ctypes scalar class each name binds, and the dtype is taken from an
# *instance*: numpy 2.5.5's stubs narrowed `dtype.__new__` and refuse a bare ctypes class
# argument, while `np.dtype(instance)` stays accepted -- and at runtime both spellings
# answer the same dtype (`np.dtype(c_int8) is np.dtype(c_int8())` -> int8).
def _fill_scalar(slot: object, value: object) -> None:
    """One scalar slot per call: the value the node's parameters point at."""
    if isinstance(value, (bool, np.bool_)):
        slot.value = int(value)  # ty: ignore[unresolved-attribute]
    elif isinstance(value, np.float16) and isinstance(slot, ctypes.c_uint16):
        # A `half` slot carries the fp16 STORAGE BITS, not the value: numpy's
        # float16 is IEEE binary16, so the pattern is the reinterpretation --
        # the plain launch path binds the same bits for a declared `half`
        # parameter's host array.
        slot.value = int(value.view(np.uint16))  # ty: ignore[unresolved-attribute]
    elif isinstance(value, (int, np.integer)):
        slot.value = int(value)  # ty: ignore[unresolved-attribute]
    elif isinstance(value, (float, np.floating)):
        slot.value = float(value)  # ty: ignore[unresolved-attribute]
    elif isinstance(value, np.void):
        # A structure value travels through its raw bytes (the plain path's
        # from_buffer_copy spelling); a slot for one is a ctypes record.
        ctypes_type: type = type(slot)
        slot = ctypes_type.from_buffer_copy(value.tobytes())  # ty: ignore[unresolved-attribute]
    else:
        slot.value = value  # ty: ignore[unresolved-attribute]


def _host_pointer(host: object) -> c_void_p:
    """The host pointer one device-to-host copy writes into."""
    if not host.flags["C_CONTIGUOUS"]:  # ty: ignore[unresolved-attribute]
        raise ValueError(
            "a graph's output array must be contiguous: the read-back copies "
            "straight into the caller's memory")
    return host.ctypes.data_as(c_void_p)  # ty: ignore[unresolved-attribute]


# The worker pool a stream-starved launch queues behind (shared by both
# backends; the continuation work is one launch, so a few workers serve every
# graph in the process). No annotation on purpose: this name is REBOUND inside
# `_deferred_workers` under a `global` declaration, and a module-level ANNOTATED
# assignment of the same name plus that declaration is a compile-time SyntaxError
# on 3.7 ("annotated name ... can't be global") -- the real 3.7 interpreter caught
# what the ty probe's 3.7 mode does not model. The type is object; the executor is
# created on first use.

_WORKERS = None


def _deferred_workers() -> object:
    from concurrent import futures as _futures
    global _WORKERS
    if _WORKERS is None:
        _WORKERS = _futures.ThreadPoolExecutor(max_workers=4,
                                               thread_name_prefix="pygpgpu-graphs")
    return _WORKERS
