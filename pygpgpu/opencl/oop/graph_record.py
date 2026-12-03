# The OpenCL graph executor's RECORDING half: resolving the extension's entry
# points, building the per-node bindings, and writing one command per plan
# node into a `cl_command_buffer_khr`.
#
# The per-call half (upload / one enqueue / read-back) lives in graph_exec.py;
# this module owns everything that runs ONCE per (plan, backend, device,
# argument signature), at executor construction. The three facts probed
# against a real implementation (pocl carries the extension at version 0.9.4
# without listing it in CL_DEVICE_EXTENSIONS -- the symbol resolution is the
# honest probe, not the extension string) shape every call here:
# (1) the recording calls take `command_queue = NULL` (0.9.x semantics: the
#     buffer's own queue list is used; passing a queue answers
#     CL_INVALID_COMMAND_QUEUE), (2) a mutable handle out-parameter is refused
#     by a runtime without `cl_khr_command_buffer_mutable_dispatch` (answers
#     CL_INVALID_VALUE), and (3) one command per KERNEL HANDLE: a body that
#     launches one kernel twice must give each record its own handle
#     (`clCreateKernel` on the program; `clCloneKernel` crashes inside pocl
#     once the normal launch path has run -- an access violation with no
#     python frame involved).
from __future__ import annotations

from ctypes import c_size_t, c_int32, c_uint64, pointer, sizeof
from typing import Dict, List, Optional, Tuple

import numpy as np

from ...graph.plan import GraphPlan
from ...cuda.oop.graph_base import ReceiverState, _pad_struct
from ...graph.bindings import (_array_extents_from_values,
                               const_slot_value,
                               creation_initial_value,
                               _extent_of, _extent_of_shape, _extent_source,
                               _fill_scalar, _fits_layout,
                               _member_arrays_of, _node_arg_dtypes,
                               _scalar_slot,
                               graph_index_of)
from ..driver import CL, cl_int, cl_kernel, cl_kernel_arg_address_qualifier, cl_mem
from ..driver.clinfo_sig_command_buffer import (
    cl_command_buffer_khr, cl_mutable_command_khr, cl_sync_point_khr,
    CL_COMMAND_BUFFER_SIMULTANEOUS_USE_KHR,
)
from .buffer import Buffer
from .command_queue import CommandQueue
from .context import Context
from .platform import Platform


class _PlatformEntryPoints:
    """The resolved extension entry points one graph executor calls.

    Resolution goes through `Platform.extension_function_for`, which answers
    None for a runtime that does not implement the function -- that is the
    capability probe, and the executor refuses with the device's extension
    state named when a needed point is absent.
    """

    def __init__(self, platform: Platform, need_mutable: bool) -> None:
        self.create: object = platform.extension_function_for("clCreateCommandBufferKHR")
        if self.create is None:
            raise NotImplementedError(
                "the graph driver binding for 'opencl' needs the "
                "cl_khr_command_buffer extension and this platform does not "
                "export clCreateCommandBufferKHR (its device extension list "
                "decides what a probe reports)")
        self.finalize: object = platform.extension_function_for("clFinalizeCommandBufferKHR")
        self.enqueue: object = platform.extension_function_for("clEnqueueCommandBufferKHR")
        self.command_ndrange: object = platform.extension_function_for("clCommandNDRangeKernelKHR")
        self.release: object = platform.extension_function_for("clReleaseCommandBufferKHR")
        self.update_mutable: Optional[object] = \
            platform.extension_function_for("clUpdateMutableCommandsKHR")
        if need_mutable and self.update_mutable is None:
            raise NotImplementedError(
                "this graph needs per-call argument updates and the platform "
                "does not implement cl_khr_command_buffer_mutable_dispatch "
                "(clUpdateMutableCommandsKHR does not resolve): a graph whose "
                "node scalars change between calls needs that extension; "
                "arrays work without it because their cl_mem handles are "
                "recorded once and the upload round refreshes their contents")


def _dispatch_of(work_sizes: Optional[object], kernel: object) -> Tuple[Tuple[int, int, int],
                                                                        Tuple[int, int, int]]:
    """The (global, local) triple a node's bracket names, OpenCL's own pair.

    The bracket is CUDA's spelling on every backend -- `(blocks, threads)`,
    or a bare item count -- and `utils.blocks_to_global` is the one place
    that translation lives: `global = blocks * threads`, `local = threads`.
    Passing the blocks count straight through as the global work size ran
    `blocks` work items instead of `blocks * threads`, which the histogram
    shape exposed (four groups of four ran as one group of four).

    The graph freezes the launch geometry, so a node's bracket is REQUIRED --
    the automatic-size machinery reads argument shapes per call, and a shape
    that changed between calls would either refuse or silently launch the old
    grid. The graph path demands the bracket be spelled in the body.
    """
    from ...utils import blocks_to_global
    if work_sizes is None:
        raise ValueError(
            f"the graph node launching '{kernel.raw_func.__name__}' carries no "
            f"work-size bracket: a graph freezes the launch geometry, so every "
            f"kernel call inside a @graph body spells one "
            f"(`kernel[(blocks, threads)](...)`) or "
            f"`kernel[total](...)` for a bare item count")
    sizes: object = work_sizes
    if isinstance(sizes, int) or (isinstance(sizes, tuple) and len(sizes) == 1):
        # A bare item count: one work item per item.
        total: int = int(sizes[0]) if isinstance(sizes, tuple) else int(sizes)
        return (total, 1, 1), (1, 1, 1)
    if not isinstance(sizes, tuple):
        raise ValueError(f"the bracket {sizes!r} is not a work size")
    if len(sizes) == 2 and all(isinstance(part, int) for part in sizes):
        blocks: int = int(sizes[0])
        threads: int = int(sizes[1])
        global_size, local_size = blocks_to_global((blocks,), (threads,))
        return ((global_size[0], 1, 1), (local_size[0], 1, 1))
    raise ValueError(
        f"the bracket {sizes!r} is not a graph launch shape: a graph node takes "
        f"`[total]` or `[(blocks, threads)]`")


class GraphBuffer:
    """A device buffer owned by a graph for its whole lifetime.

    Not a pool buffer: the context's buffers are handed out per launch and
    released on completion, and a recorded command's `cl_mem` must survive
    between calls. The backing `Buffer` is created directly and never returned
    to a pool; `set_data` re-records the host pointer per call, which is what
    points the read-back round at the right array.
    """

    def __init__(self, context: Context, nbytes: int,
                 data: Optional[np.ndarray] = None) -> None:
        # `data` is the creation buffer's ONE write (G-17): the context's
        # `create_buffer` copies it at allocation (CL_MEM_COPY_HOST_PTR), so a
        # `np.zeros`/`np.full` creation says on the device what the oracle reads
        # per call. `None` keeps the old uninitialized allocation, which is what
        # the array parameters want -- their contents are uploaded per call.
        self.buffer: Buffer = context.create_buffer(data, nbytes, 0)
        self.nbytes: int = nbytes


class _NodeBinding:
    """One node's recorded state: the cl_mem handles and scalar slots it baked.

    The recorded command's arguments are frozen (see the module docstring),
    so a binding holds the ctypes carriers the recorded kernel handle was
    bound with: one `_scalar_slot` per scalar parameter (a per-call update
    re-fills it through mutable dispatch when the extension is present) and
    one `cl_mem` per pointer parameter (its contents are refreshed by the
    upload round; the handle never changes).

    The scalar slots live here for the graph's lifetime -- `clSetKernelArg`
    copied the value into the recorded command, so a carrier that died would
    leave nothing to update; and when mutable dispatch IS present, the update
    needs a live carrier to point `arg_value` at.
    """

    def __init__(self) -> None:
        self.scalar_order: List[Tuple[str, object, Optional[int]]] = []
        self.array_order: List[Tuple[str, GraphBuffer]] = []
        self.mutable_command: Optional[cl_mutable_command_khr] = None


def _array_extents(plan: GraphPlan, param_names: List[str],
                   first_values: Tuple[object, ...]) -> Dict[int, Tuple[int, object]]:
    """The per-parameter byte counts, from the first call's values."""
    return _array_extents_from_values(plan, param_names, first_values)


def record_plan(plan: GraphPlan, context: Context, param_names: List[str],
                first_values: Tuple[object, ...], array_params: set,
                instance: object = None
                ) -> "Tuple[cl_command_buffer_khr, List[_NodeBinding], Dict[int, GraphBuffer], _PlatformEntryPoints, Dict[int, ReceiverState], Dict[str, GraphBuffer]]":
    """Record one command per plan node; answer the finalized buffer and state.

    The order is the plan's topological order, and each command's wait list
    names the sync points of the nodes it follows -- the extension's OWN
    edges, so the replay needs no host ordering. The recording queue is
    spelled None on every command (0.9.x runtimes answer
    CL_INVALID_COMMAND_QUEUE for a non-NULL queue, and 1.0 defines NULL as
    "the buffer's own queue list" -- one spelling for both). The whole
    recording runs on a synchronous queue taken and released here: a command
    buffer is created against the queue list it will replay on.
    """
    entry_points: _PlatformEntryPoints = _PlatformEntryPoints(context.platform,
                                                              need_mutable=False)
    created_by_name: Dict[str, object] = {created.name: created
                                          for created in plan.created}
    # Resolve every node's compiled kernel FIRST: `_array_extents_from_values`
    # reads `node.device_kernel` for the pointer-argument facts, the same
    # attribute the CUDA and HIP executors set. The local sizes travel too:
    # a shared-buffer parameter (`__local int* _local0`) binds by SIZE with
    # a NULL value at record time, and the compiled entry's `_local_sizes`
    # -- one entry per `_local{i}`, in declaration order -- is where the
    # byte counts live.
    for node in plan.nodes:
        node.device_kernel: object = _device_kernel(node, context, array_params,
                                                    instance, first_values,
                                                    created_by_name)
    array_extents: Dict[int, Tuple[int, object]] = \
        _array_extents_from_values(plan, param_names, first_values)
    array_buffers: Dict[int, GraphBuffer] = {}
    created_buffers: Dict[str, GraphBuffer] = {}
    member_arg_buffers: Dict[str, GraphBuffer] = {}

    def array_buffer(graph_index: int, created_name: Optional[str],
                     member_name: Optional[str] = None) -> GraphBuffer:
        """The buffer one node argument reads: a parameter's, a creation's, or a member's.

        A graph parameter's buffer is keyed by its parameter index; a body
        creation's by its plan name, sized by the plan's frozen shape; a
        receiver-member ARRAY argument's by its member NAME, sized from the
        first call's instance (its bytes are the instance's, refreshed per
        call). The three keys never collide -- a creation name that shadowed
        a parameter was refused at build.
        """
        if member_name is not None:
            if member_name not in member_arg_buffers:
                array_value: object = getattr(instance, member_name)
                nbytes: int = int(np.prod(array_value.shape, dtype=np.int64)) \
                    * array_value.dtype.itemsize
                member_arg_buffers[member_name] = GraphBuffer(context, nbytes)
            return member_arg_buffers[member_name]
        if created_name is not None:
            if created_name not in created_buffers:
                created: object = created_by_name[created_name]
                # G-17: the creation's buffer is created WITH its content -- the
                # context's own COPY_HOST_PTR allocation -- so `np.zeros`/`np.full`
                # read the same on the device as the oracle does per call.
                created_buffers[created_name] = GraphBuffer(
                    context, created.nbytes,
                    data=creation_initial_value(created, plan))  # ty: ignore[unresolved-attribute]
            return created_buffers[created_name]
        if graph_index not in array_buffers:
            nbytes, _dtype = array_extents[graph_index]
            array_buffers[graph_index] = GraphBuffer(context, nbytes)
        return array_buffers[graph_index]

    device: object = context.devices[0]
    queue: CommandQueue = context.get_sync_queue(device)
    try:
        # Properties: [CL_COMMAND_BUFFER_FLAGS_KHR, SIMULTANEOUS_USE, 0]. A
        # replayable graph is a simultaneous-use one by definition -- the
        # decorator's cache hands the same executor every same-signature
        # call, and nothing here waits between calls.
        properties = (c_uint64 * 3)(0x1293, CL_COMMAND_BUFFER_SIMULTANEOUS_USE_KHR, 0)
        error_code = c_int32(0)
        buffer_id: cl_command_buffer_khr = \
            entry_points.create(1, _queue_ptr(queue), properties, pointer(error_code))
        if error_code.value != 0 or not buffer_id:
            raise RuntimeError(f"clCreateCommandBufferKHR failed: {error_code.value}")

        bindings: List[_NodeBinding] = []
        sync_points: Dict[int, int] = {}
        for index, node in enumerate(plan.nodes):
            binding: _NodeBinding = _NodeBinding()
            handle: cl_kernel = _fresh_kernel(node.device_kernel)
            _bind_node(node, binding, handle, array_buffer, first_values,
                       created_by_name, instance, context, plan)
            parent_syncs: List[int] = [sync_points[parent]
                                       for parent in sorted(node.parents)]
            wait_array = (cl_sync_point_khr * len(parent_syncs))(*parent_syncs) \
                if parent_syncs else None
            sync_out = cl_sync_point_khr(0)
            grid, block = _dispatch_of(node.work_sizes, node.kernel)
            global_size = (c_size_t * 3)(grid[0], grid[1], grid[2])
            local_size = (c_size_t * 3)(block[0], block[1], block[2])
            entry_points.command_ndrange(
                buffer_id,
                None,  # the buffer's own queue list
                None,  # properties
                handle,
                3,
                None,  # global_work_offset
                global_size,
                local_size,
                len(parent_syncs),
                wait_array,
                pointer(sync_out),
                None,  # mutable_handle: only with the mutable-dispatch extension
            )
            if sync_out.value == 0:
                raise RuntimeError(
                    f"clCommandNDRangeKernelKHR failed recording "
                    f"'{node.name}' (sync point 0, no error surfaced by the "
                    f"runtime -- pocl answers errors on the next call)")
            sync_points[index] = sync_out.value
            bindings.append(binding)
        receiver_states: Dict[int, ReceiverState] = {}
        for bound_binding in bindings:
            if bound_binding.receiver_state is not None:
                receiver_states[id(bound_binding.receiver_state)] = \
                    bound_binding.receiver_state
        entry_points.finalize(buffer_id)
        return (buffer_id, bindings, array_buffers, entry_points,
                receiver_states, member_arg_buffers)
    finally:
        context.release_sync_queue(queue)


def _queue_ptr(queue: CommandQueue) -> object:
    from ..driver.clinfo_sig_command_buffer import ptr_cl_command_queue
    return ptr_cl_command_queue(queue.id)


def _fresh_kernel(device_kernel: object) -> cl_kernel:
    """One independent kernel handle for one recorded command.

    A command buffer records one command per KERNEL HANDLE, and a body that
    launches one kernel twice would otherwise record the same handle twice
    -- pocl 0.9.x collapses those into ONE command (measured: the second
    record answers success with a sync point, and neither errors nor
    writes). A fresh `clCreateKernel` on the node's program carries an EMPTY
    argument storage, which is exactly what a record needs: the arguments
    the node binds are the ones ITS record bakes. The recorded command
    retains the handle, and `clReleaseCommandBufferKHR` drops that reference
    with the buffer.
    """
    program: object = device_kernel.program
    error_code = cl_int(0)
    handle: cl_kernel = CL.clCreateKernel(program.id,
                                          device_kernel.name.encode("utf-8"),
                                          pointer(error_code))
    if error_code.value != 0:
        raise RuntimeError(
            f"clCreateKernel for '{device_kernel.name}' failed: "
            f"{error_code.value}")
    return handle


def _bind_node(node: object, binding: _NodeBinding, handle: cl_kernel,
               array_buffer, first_values: Tuple[object, ...],
               created_by_name: Dict[str, object],
               instance: object = None, context: object = None,
               plan: object = None) -> None:
    """Bind every node argument onto the handle the record names.

    Arrays go through the graph's own `cl_mem` handles; scalars through
    ctypes carriers the binding keeps alive. A scalar extent the translator
    derived is filled from the FIRST call's array (the shapes a graph
    freezes -- a differently-shaped call is a new signature and
    re-instantiates), a body scalar from the first call's value: both are
    facts the decorator hands over, and a runtime with mutable dispatch
    would refresh them per call instead.
    """
    device_kernel: object = node.device_kernel
    names: List[str] = list(device_kernel.args)
    # A method-kernel node's receiver: the struct and member-array pointers
    # bind to graph-owned buffers the executor refreshes per call (the
    # OpenCL buffers' CONTENTS refresh -- a `cl_mem` handle is the
    # recording's, whose bytes change freely).
    receiver: Optional[ReceiverState] = None
    self_param: str = getattr(node.kernel, "_self_param", "") or ""
    if getattr(node.kernel, "_is_method", False) and self_param:
        # A body that reads only ndarray members carries no struct: the
        # warm-up's record is absent, and the state degrades to the member
        # arrays alone (a one-byte pad stands in for the struct buffer).
        write_back: object = getattr(node.kernel, "_receiver_write_back", None)  # ty: ignore[unresolved-attribute]
        struct_class: object = type(write_back[1]) if write_back else _pad_struct()
        struct_attrs: List[str] = list(write_back[2]) if write_back else []
        receiver = ReceiverState(struct_class, struct_attrs,
                                 instance, context, self_param)
        for arg_name, arg_info in device_kernel.args.items():
            if arg_info.is_ptr and arg_name.startswith(f"_{self_param}_"):
                member: str = arg_name[len(f"_{self_param}_"):]
                receiver.size_member(arg_name, getattr(instance, member))
    for name, arg_info in device_kernel.args.items():
        index: int = names.index(name)
        if arg_info.address_qualifier == cl_kernel_arg_address_qualifier.CL_KERNEL_ARG_ADDRESS_LOCAL:
            # A work-group storage buffer (`__local int* _local0`): a
            # recorded command binds it by SIZE with a NULL value -- the
            # runtime allocates the storage per group at replay, which is
            # the only spelling a `cl_mem` handle cannot carry (the storage
            # is per dispatch, not a buffer object). The byte counts are the
            # compiled entry's `_local_sizes`, one per `_local{i}` in
            # declaration order, which `_device_kernel` resolved alongside
            # the kernel.
            ordinal: int = int(name[len("_local"):])
            local_sizes: List[int] = getattr(node, "local_sizes", []) or []
            nbytes: int = local_sizes[ordinal] if ordinal < len(local_sizes) else 0
            CL.clSetKernelArg(handle, index, max(nbytes, 1), None)
            continue
        if arg_info.is_ptr:
            if receiver is not None and (name == self_param
                                         or name.startswith(f"_{self_param}_")):
                buffer: GraphBuffer = (receiver.struct_buffer if name == self_param
                                       else receiver.member_buffer(name))
            elif name in node.arg_members:
                # A receiver-member ARRAY argument (`self.table`): the
                # recording binds its own graph-lifetime buffer for the
                # member -- its CONTENTS refresh per call (the `cl_mem`
                # handle is the recording's, whose bytes change freely).
                buffer = array_buffer(0, None, node.arg_members[name])
            else:
                created_name: Optional[str] = node.arg_created.get(name)  # ty: ignore[unresolved-attribute]
                if created_name is not None:
                    # A body creation: the recording names the executor's own
                    # buffer, sized by the plan's frozen shape (the same
                    # graph-lifetime owner the parameters' buffers are).
                    buffer = array_buffer(-1, created_name)
                else:
                    graph_index: int = graph_index_of(node, name)
                    buffer = array_buffer(graph_index, None)
            binding.array_order.append((name, buffer))
            binding.receiver_state = receiver
            mem_id: cl_mem = cl_mem(buffer.buffer.id.value)
            CL.clSetKernelArg(handle, index, sizeof(cl_mem), pointer(mem_id))
        else:
            source_array: "Optional[object]" = _extent_source(node, name)
            slot: object = _scalar_slot(arg_info.base_type_str)
            if name in node.arg_consts:
                # A build-time scalar the call site passed directly
                # (`fill[(4,)](out, 2.0)`): baked with the recording. The
                # value is the CURRENT one (G-10): the recording happens at
                # instantiation, and a changed module constant answers the
                # changed value -- a new executor, keyed on the frozen
                # signature this value feeds, one more recording.
                _fill_scalar(slot, const_slot_value(node, name,
                                                    node.arg_consts[name],
                                                    plan))
            elif name in node.arg_members:
                # A receiver member (`self.factor` scalar, or an ndarray
                # member's SHAPE EXTENT): the scalar VALUE bakes into the
                # recording (this backend's frozen-argument executor; the
                # decorator's cache key carries the member values, see
                # `_frozen_member_signature`), and an extent derives from
                # the first call's array -- the instance is frozen with it.
                member_value: object = getattr(instance, node.arg_members[name])
                if isinstance(member_value, np.ndarray):
                    _fill_scalar(slot, _extent_of(name, member_value))
                else:
                    _fill_scalar(slot, member_value)
            elif source_array is not None and isinstance(source_array, tuple) \
                    and source_array[0] == "created":
                # A shape/stride extent of a BODY CREATION: the plan's own
                # frozen shape (the buffer is the recording's, so its shape
                # is a fact of the plan, not of the call).
                created: object = created_by_name[source_array[1]]
                _fill_scalar(slot,
                             _extent_of_shape(name, tuple(created.shape)))
            elif source_array is None:
                # A body scalar: the graph parameter the call passed it as.
                _fill_scalar(slot, first_values[node.arg_params[name]])
            else:
                # A shape/stride extent: derived from its source array's
                # first-call shape (the plain launch path bakes the same
                # derivation).
                array_value: object = first_values[source_array[1]]
                _fill_scalar(slot, _extent_of(name, array_value))
            binding.scalar_order.append((name, slot, source_array))
            CL.clSetKernelArg(handle, index, sizeof(type(slot)), pointer(slot))


def _device_kernel(node: object, context: Context, array_params: set,
                   instance: object = None,
                   first_values: Tuple[object, ...] = (),
                   created_by_name: Optional[Dict[str, object]] = None) -> object:
    """The compiled oop Kernel one node launches, from PyKernel's cache.

    The decorator's device path compiles every node's kernel (the kernel's
    own prepare phase) BEFORE building the executor, so by the time this
    runs the entry exists. The shared match keeps a cache entry whose
    device, parameter layout or parameter dtypes do not fit the node
    (another specialization of the same kernel spells the same pointer
    names) from being mistaken for this node's kernel. The entry must
    belong to THIS context: a graph records on one platform's runtime, and
    another platform's kernel handle is a foreign pointer its runtime never
    saw.
    """
    kernel: object = node.kernel
    # The cache key spells the device NAME (`_resolve_device` answers
    # `devices[i].name`, and the compiled entry is keyed on it), and the
    # graph's context may hold several devices -- any one of them whose
    # entry fits is this node's kernel, because the recording runs on the
    # context's platform runtime.
    device_names: List[str] = [device.name for device in context.devices]
    member_arrays: set = _member_arrays_of(node, instance)
    expected_dtypes: Dict[str, np.dtype] = _node_arg_dtypes(
        node, first_values, instance, created_by_name or {})
    for cache_key, cache_entry in kernel._cache.items():
        parts: List[str] = cache_key.split("|", 2)
        if len(parts) < 2 or parts[1] not in device_names:
            continue
        if _fits_layout(cache_entry[0], node, array_params, member_arrays,
                        expected_dtypes):
            # The shared-buffer byte counts (`_local_sizes`, one per
            # `_local{i}` in declaration order) travel beside the kernel:
            # the recorder binds a `__local` parameter with its SIZE and a
            # NULL value, which is the one spelling a recorded command can
            # carry for storage the runtime allocates per group.
            node.local_sizes: List[int] = list(cache_entry[3])
            return cache_entry[0]
    raise RuntimeError(
        f"the graph node launching '{kernel.raw_func.__name__}' has no compiled "
        f"kernel for this device: a @graph's device path compiles the "
        f"kernels its body calls first -- if you reach this, the warm-up "
        f"missed this node")
