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
import re
from ctypes import (c_double, c_float, c_int8, c_int16, c_int32, c_int64,
                    c_ubyte, c_uint16, c_uint32, c_uint64, c_ushort, c_void_p)
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .. import numpy as gnp

from .literals import _UNRESOLVED
from ..kernel import PyKernel
from .plan import GraphConditional, GraphPlan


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
                          expected_dtypes: Dict[str, np.dtype]) -> Optional[Tuple]:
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
    dimensions it records beside the kernel.
    """
    for cache_key, entry in kernel._cache.items():
        parts: List[str] = cache_key.split("|", 2)
        if len(parts) < 2 or parts[1] not in device_keys:
            continue
        if _fits_layout(entry[0], node, array_params, member_arrays,
                        expected_dtypes):
            return entry
    return None


def _fits_layout(device_kernel: object, node: object, array_params: set,
                 member_arrays: Optional[set] = None,
                 expected_dtypes: Optional[Dict[str, np.dtype]] = None) -> bool:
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
    """
    from .vet import _positional_params
    member_arrays = member_arrays if member_arrays is not None else set()
    raw_order: List[str] = _positional_params(node.kernel.raw_func)  # ty: ignore[unresolved-attribute]
    mapped: List[str] = [name for name in raw_order
                         if (name in node.arg_params  # ty: ignore[unresolved-attribute]
                             and node.arg_params[name] in array_params)  # ty: ignore[unresolved-attribute]
                         or name in node.arg_created  # ty: ignore[unresolved-attribute]
                         or name in member_arrays]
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


_SCALAR_SLOT_TYPES: Dict[str, Callable] = {
    "char": c_int8, "uchar": c_ubyte,
    "short": c_int16, "ushort": c_ushort,
    "int": c_int32, "uint": c_uint32,
    "long": c_int64, "ulong": c_uint64,
    "float": c_float, "double": c_double,
    # A graph node binds a scalar the same way the plain launch does: python's
    # bool travels as a one-byte carrier (the package's own rule -- a bool
    # kernel parameter is a `uchar`), and `half` is a 16-bit float in storage
    # (`c_uint16` is exactly what the Metal scalar table spells it as). A
    # node's *value* fills the raw 16 bits, so a caller passes an fp16 pattern
    # as `np.uint16`/`np.float16` viewed bits, the same hand-packing the plain
    # path asks for.
    "bool": c_ubyte, "half": c_uint16,
}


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
_PTR_ELEMENT_DTYPES: Dict[str, np.dtype] = {
    name: np.dtype(cls()) for name, cls in _SCALAR_SLOT_TYPES.items()
}


def _comparable_dtype(dtype: np.dtype) -> np.dtype:
    """The dtype the layout match compares: python's bool travels as uchar.

    A bool array's kernel parameter is declared `uchar` (the host converts
    the elements, see AGENTS.md), so a `bool` argument and a `uchar` pointer
    name the same element width -- normalizing the expected side to the
    device's spelling keeps that agreement from reading as a mismatch.
    """
    if dtype == np.bool_:
        return np.dtype(np.uint8)
    return dtype


def _pointer_dtype_of(arg_info: object) -> Optional[np.dtype]:
    """The element dtype one compiled pointer parameter declares, or None.

    A name the table does not carry (a structure, a vector, `half`) leaves
    the dtype check off for that parameter -- the layout match then decides
    on the pointer list alone, exactly as it did before this check existed.
    """
    base_type_str: str = arg_info.base_type_str  # ty: ignore[unresolved-attribute]
    return _PTR_ELEMENT_DTYPES.get(base_type_str)


_SHARED_BUFFER_PARAM: str = r"_local[0-9]+"


def _is_shared_buffer_param(name: str) -> bool:
    """Whether a compiled pointer parameter is a work-group storage buffer.

    `local_array_per_group`/`shared_array_per_block` declare one `__local`
    parameter per buffer on OpenCL (`_local0`, ...), named by the translator
    and bound by the backend itself, never by a node's argument mapping --
    a mapped list can never carry one, so counting it in the pointer list
    made every shared-buffer kernel's layout match answer False.
    """
    return re.fullmatch(_SHARED_BUFFER_PARAM, name) is not None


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
