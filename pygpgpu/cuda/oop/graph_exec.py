# The CUDA graph executor: one instantiated graph per plan+signature, updated per call.
#
# The plan (`pygpgpu/graph/plan.py`) is the structure; this layer materializes
# it on the device. The economics are the point of a graph: instantiate ONCE
# per (plan, argument signature, device), then every call updates each node's
# kernel parameters through `cuGraphExecKernelNodeSetParams` and enqueues the
# whole DAG with ONE `cuGraphLaunch` -- one host operation instead of one per
# kernel. Stream capture is not used anywhere: the launch paths this package
# runs synchronize and read back, which would invalidate a capture, and an
# explicit graph fails at the same points a capture would fail silently.
#
# Buffers are the one thing this layer owns outright. A graph node bakes a
# DEVICE POINTER into the graph, so a pooled buffer cannot back a node: the
# pool hands the block to whichever launch asks next, and between two graph
# calls another kernel would be writing the bytes the graph reads. Every
# array a graph's kernels touch therefore gets a GRAPH buffer -- allocated
# once at instantiation, kept for the graph's lifetime -- and the graph owns
# the copies: one round of uploads before the launch, one round of read-backs
# after it. A gnp array resident on the device skips the upload entirely, so
# the graph launch is one enqueue and nothing else.
#
# Per-call pointer stability is the subtle part. `kernelParams` is an array
# of POINTERS to the argument values, and the driver copies the array's
# CONTENTS at update time -- so the slots it points at must stay alive past
# the call. Every slot a node's parameters name lives on this object (scalar
# slots are ctypes values; a pointer argument's slot is the graph buffer's
# device pointer, alive as long as the buffer is), and the per-call pointer
# ARRAY is rebuilt into a holder that lives on the binding for the update
# call's duration.
from __future__ import annotations

from ctypes import c_void_p, cast, pointer, POINTER
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..driver import CUDA
from ..driver.cuinfo_sig_graph import CUDA_KERNEL_NODE_PARAMS
from ...graph.plan import GraphPlan
from ...graph.bindings import (_array_extents_from_values, _deferred_workers,
                               _extent_of, _extent_of_shape, _extent_source,
                               _fill_scalar, _fits_layout, _host_pointer,
                               _scalar_slot, graph_index_of)
from .buffer import Buffer
from .context import Context
from .stream import Stream
from ... import numpy as gnp
from .graph_lowlevel import _add_kernel_node, _instantiate, _new_graph


def _dispatch_of(work_sizes: Optional[object], kernel: object) -> Tuple[Tuple[int, int, int],
                                                                        Tuple[int, int, int]]:
    """The (grid, block) triple a node's bracket names, CUDA's pair spelling.

    The graph freezes the launch geometry, so a node's bracket is REQUIRED --
    the automatic-size machinery reads argument shapes per call, and a shape
    that changed between calls would either refuse or silently launch the old
    grid. The graph path demands the bracket be spelled in the body.
    """
    if work_sizes is None:
        raise ValueError(
            f"the graph node launching '{kernel.raw_func.__name__}' carries no "
            f"work-size bracket: a graph freezes the launch geometry, so every "
            f"kernel call inside a @graph body spells one "
            f"(`kernel[(blocks, threads)](...)`) or "
            f"`kernel[total](...)` for a bare item count")
    sizes: object = work_sizes
    if isinstance(sizes, int) or (isinstance(sizes, tuple) and len(sizes) == 1):
        # A bare item count: one thread per item, matching the plain path's
        # spelling (blocks = total, threads = 1).
        total: int = int(sizes[0]) if isinstance(sizes, tuple) else int(sizes)
        return (total, 1, 1), (1, 1, 1)
    if not isinstance(sizes, tuple):
        raise ValueError(f"the bracket {sizes!r} is not a work size")
    if len(sizes) == 2 and all(isinstance(part, int) for part in sizes):
        blocks: int = int(sizes[0])
        threads: int = int(sizes[1])
        return (blocks, 1, 1), (threads, 1, 1)
    raise ValueError(
        f"the bracket {sizes!r} is not a graph launch shape: a graph node takes "
        f"`[total]` or `[(blocks, threads)]`")


class GraphBuffer:
    """A device buffer owned by a graph for its whole lifetime.

    Not a pool buffer: `context.get_buffer` hands out blocks a launch releases
    on completion, and a graph's baked pointers must survive between calls.
    The backing `Buffer` is created directly and never returned to the pool.
    The buffer's `_host_ptr` is re-bound per call (`set_data` does it for the
    upload; `bind_data` for a read-only argument), which is what points the
    device-to-host copy of the read-back round at the right array.
    """

    def __init__(self, context: Context, nbytes: int) -> None:
        self.buffer: Buffer = context.create_buffer(nbytes)
        self.nbytes: int = nbytes


class _NodeBinding:
    """One node's per-call binding state: the slots the parameters point at.

    `kernel_params` is rebuilt per call (the driver copies the array's
    contents at update time); `scalar_slots` and `array_slots` are the stable
    storage the pointers name -- the ctypes objects live as long as this
    binding does, which is as long as the graph does.
    """

    def __init__(self) -> None:
        self.scalar_order: List[Tuple[str, object, Optional[int]]] = []
        self.array_order: List[Tuple[str, GraphBuffer]] = []
        # The PERSISTENT c_void_p objects whose addresses the parameter array
        # holds: a `cast(pointer(c_void_p(...)), c_void_p)` built inline dies
        # at the end of the expression, leaving every pointer in the array
        # dangling -- the illegal-address launch this class existed to avoid.
        # The device pointer of each array slot and each scalar slot lives on
        # this list for the graph's lifetime.
        self.pointers: List[object] = []
        self.params: CUDA_KERNEL_NODE_PARAMS = CUDA_KERNEL_NODE_PARAMS()
        self.params.extra = None
        self.params.sharedMemBytes = 0
        # The pointer array the LAST SetParams (or Add) baked must stay alive:
        # the driver reads it during the update call only, but ctypes would
        # free an unreferenced array the moment the call returns, and the NEXT
        # call's rebuild would be too late if this binding's params struct is
        # the one the graph's baked state points through.
        self.param_array: Optional[object] = None


class GraphExecCUDA:
    """One instantiated CUDA graph, bound to one plan and one device.

    `written_params` is the set of graph parameter indexes at least one node
    WRITES (the audit's IO facts), which decides the read-back round; the
    decorator's device path derives it from the same analysis. The first
    call's arrays freeze the per-parameter byte counts: a later call with a
    differently-sized array is a signature change and re-instantiates (the
    decorator's cache keys on the signature, so it builds a new executor
    instead of reaching this one).
    """

    def __init__(self, plan: "GraphPlan", context: Context, param_names: List[str],
                 first_values: Tuple[object, ...], written_params: set,
                 array_params: set) -> None:
        """`first_values` freezes the per-parameter byte counts at instantiation.

        A later call with a differently-sized array is a signature change; the
        decorator's cache keys on the signature, so it builds a NEW executor
        instead of reaching this one with mismatched buffers. `array_params`
        is the set of graph parameter indexes that carry ARRAYS (the
        decorator's first-call flags) -- the fact that decides whether a node
        argument is a pointer or a scalar carrier.
        """
        self.plan: "GraphPlan" = plan
        self.context: Context = context
        self._graph: int = 0
        self._exec: int = 0
        self._nodes: List[int] = []
        self._bindings: List[_NodeBinding] = []
        self._array_buffers: Dict[int, GraphBuffer] = {}
        # The body's own creations (`tmp = np.zeros(4, ...)`): name -> the
        # graph-lifetime buffer the executor allocated for it, sized by the
        # plan's frozen shape. Its bytes never travel home -- the caller
        # never sees them -- so no read-back entry is made for one.
        self._created_buffers: Dict[str, GraphBuffer] = {}
        self._created_by_name: Dict[str, object] = {
            created.name: created for created in plan.created}
        self._written_by: set = written_params
        self._array_params: set = array_params
        self._resolve_device_kernels()
        self._array_extents: Dict[int, Tuple[int, np.dtype]] = \
            _array_extents_from_values(plan, param_names, first_values)
        self._instantiate()

    def _resolve_device_kernels(self) -> None:
        """Resolve every node's compiled oop Kernel before anything else reads it."""
        for node in self.plan.nodes:
            node.device_kernel: object = self._device_kernel(node)

    def invoke(self, values: Tuple[object, ...], nonblocking: bool) -> object:
        """One graph call: update, upload, launch, read back, answer a Future.

        The launch runs on the context's ASYNC pool (the same pool every
        non-blocking launch uses), and the read-backs are queued behind the
        graph on the same stream -- so the completion future settles after
        every copy has landed, the same contract `Kernel.launch` gives.
        """
        stream: Optional[Stream] = self.context.get_async_stream(blocking=False)
        if stream is None:
            # Every pooled stream is in flight: queue behind them, like the
            # kernel path's _launch_when_free. The chain worker's pattern
            # (bind context, take a blocking stream) is what runs here.
            from ...futures import Future
            future: Future = Future()

            def run_when_free() -> None:
                self.context.make_current()
                queued: Stream = self.context.get_async_stream(blocking=True)
                try:
                    self.launch(values, queued)
                except BaseException as error:
                    future.set_exception(error)
                finally:
                    self.context.release_async_stream(queued)
                future.set_result(None)

            _deferred_workers().submit(run_when_free)
            return future
        try:
            self.launch(values, stream)
        except BaseException:
            self.context.release_async_stream(stream)
            raise
        future: object = stream.create_future()

        def relay(done: object) -> None:
            self.context.release_async_stream(stream)

        future.add_done_callback(relay)
        if not nonblocking:
            # The blocking spelling gives `Kernel.__call__`'s contract: by the
            # time this answers, the graph and every read-back copy behind it
            # have landed (the future settles on the stream's completion,
            # which orders the whole stream -- launch and copies alike).
            future.result()
        return future

    # ---------- instantiation ----------

    def _instantiate(self) -> None:
        context = self.context
        context.make_current()
        self._graph = _new_graph()
        id_by_index: Dict[int, int] = {}
        self._nodes = []
        for index, node in enumerate(self.plan.nodes):
            parent_ids: List[int] = [id_by_index[parent]
                                     for parent in sorted(node.parents)]
            binding: _NodeBinding = _NodeBinding()
            grid, block = _dispatch_of(node.work_sizes, node.kernel)
            device_kernel: object = node.device_kernel
            binding.params.func = device_kernel.id
            (binding.params.gridDimX, binding.params.gridDimY,
             binding.params.gridDimZ) = grid
            (binding.params.blockDimX, binding.params.blockDimY,
             binding.params.blockDimZ) = block
            kernel_params: List[c_void_p] = []
            for name, arg_info in device_kernel.args.items():
                if not arg_info.is_ptr:
                    slot: object = _scalar_slot(arg_info.base_type_str)
                    source_array: Optional[int] = _extent_source(node, name)
                    binding.scalar_order.append((name, slot, source_array))
                    holder: object = pointer(slot)
                    binding.pointers.append(holder)
                    kernel_params.append(cast(holder, c_void_p))
                else:
                    buffer: GraphBuffer = self._node_buffer(node, name)
                    binding.array_order.append((name, buffer))
                    # The c_void_p holder is PERSISTENT (see binding.pointers):
                    # an inline temp would dangle before the launch ran.
                    holder: object = pointer(c_void_p(buffer.buffer.id.value))
                    binding.pointers.append(holder)
                    kernel_params.append(cast(holder, c_void_p))
            binding.param_array = (c_void_p * len(kernel_params))(*kernel_params)
            binding.params.kernelParams = cast(binding.param_array, POINTER(c_void_p))
            node_id: int = _add_kernel_node(self._graph, binding.params, parent_ids)
            id_by_index[index] = node_id
            self._nodes.append(node_id)
            self._bindings.append(binding)
        self._exec = _instantiate(self._graph)

    def _device_kernel(self, node: object) -> object:
        """The compiled oop Kernel one node launches, from PyKernel's cache.

        The decorator's device path warm-launches every node's kernel with the
        graph's own arguments BEFORE building the executor (a real bracketed
        launch is what compiles the kernel and fills the cache), so by the
        time this runs the entry exists. The layout check keeps a cache entry
        whose parameter list does not fit the node's mapping (a shape extent
        the body's arguments no longer carry) from being mistaken for this
        node's kernel.
        """
        kernel: object = node.kernel
        device_key: str = self.context.device.name
        for cache_key, entry in kernel._cache.items():
            if cache_key.startswith(f"cuda|{device_key}|") \
                    and _fits_layout(entry[0], node, self._array_params):
                return entry[0]
        raise RuntimeError(
            f"the graph node launching '{kernel.raw_func.__name__}' has no compiled "
            f"kernel for this device: a @graph's device path warm-launches the "
            f"kernels its body calls first -- if you reach this, the warm-up "
            f"missed this node")

    def _array_buffer(self, graph_index: int) -> GraphBuffer:
        if graph_index not in self._array_buffers:
            nbytes, _dtype = self._array_extents[graph_index]
            self._array_buffers[graph_index] = GraphBuffer(self.context, nbytes)
        return self._array_buffers[graph_index]

    def _node_buffer(self, node: object, name: str) -> GraphBuffer:
        """The device buffer one node's array argument reads and writes.

        A graph parameter's buffer is keyed by its parameter index; a body
        creation's by its plan name (`node.arg_created`). The two never
        collide -- a creation name that shadowed a parameter was refused at
        build -- and a creation's buffer is created ONCE per executor with
        the plan's frozen size, the same graph-lifetime owner the
        parameters' buffers are.
        """
        created_name: Optional[str] = node.arg_created.get(name)  # ty: ignore[unresolved-attribute]
        if created_name is not None:
            if created_name not in self._created_buffers:
                created: object = self._created_by_name[created_name]
                self._created_buffers[created_name] = GraphBuffer(
                    self.context, created.nbytes)  # ty: ignore[unresolved-attribute]
            return self._created_buffers[created_name]
        return self._array_buffer(graph_index_of(node, name))

    # ---------- per call ----------

    def launch(self, values: List[object], stream: Stream) -> None:
        """Update every node's parameters, upload, launch once, read back.

        The whole graph is ONE enqueue: the upload round runs before it (gnp
        arrays already on the device skip it), the read-back round is queued
        behind it on the same stream, so a future attached to this stream's
        completion settles after every copy has landed.
        """
        context = self.context
        context.make_current()
        uploaded: Dict[int, object] = {}
        self._stream: Stream = stream
        for index, node in enumerate(self.plan.nodes):
            binding: _NodeBinding = self._bindings[index]
            kernel_params: List[c_void_p] = []
            for name, slot, source_array in binding.scalar_order:
                # A body scalar comes from the caller -- or from the plan's
                # own snapshot, when the call site passed a build-time scalar
                # (`fill[(4,)](out, 2.0)`); a shape/stride extent the
                # translator derived comes from its SOURCE ARRAY's shape (a
                # graph parameter's value, or the plan's own frozen shape
                # when the array is a body creation).
                if name in node.arg_consts:
                    _fill_scalar(slot, node.arg_consts[name])
                elif source_array is None:
                    _fill_scalar(slot, values[node.arg_params[name]])
                elif isinstance(source_array, tuple) and source_array[0] == "created":
                    created: object = self._created_by_name[source_array[1]]
                    _fill_scalar(slot,
                                 _extent_of_shape(name,
                                                  tuple(created.shape)))  # ty: ignore[unresolved-attribute]
                else:
                    array_value: object = values[source_array[1]]
                    _fill_scalar(slot, _extent_of(name, array_value))
            for slot_position, (name, slot, _source) in enumerate(binding.scalar_order):
                kernel_params.append(cast(binding.pointers[slot_position], c_void_p))
            array_base: int = len(binding.scalar_order)
            for slot_position, (name, buffer) in enumerate(binding.array_order):
                created_name: Optional[str] = node.arg_created.get(name)
                if created_name is not None:
                    # A body creation: its buffer is the executor's own, no
                    # upload and no read-back -- the caller never sees it.
                    kernel_params.append(
                        cast(binding.pointers[array_base + slot_position],
                             c_void_p))
                    continue
                graph_index: int = node.arg_params[name]
                value: object = values[graph_index]
                if graph_index not in uploaded:
                    self._upload(buffer, value)
                    uploaded[graph_index] = value
                kernel_params.append(cast(binding.pointers[array_base + slot_position],
                                          c_void_p))
            binding.param_array = (c_void_p * len(kernel_params))(*kernel_params)
            binding.params.kernelParams = cast(
                binding.param_array, POINTER(c_void_p))
            CUDA.cuGraphExecKernelNodeSetParams_v2(self._exec, self._nodes[index],
                                                   pointer(binding.params))
        CUDA.cuGraphLaunch(self._exec, stream.id)
        # The read-back round: every array at least one node WRITES comes home
        # once, behind the launch on the SAME stream -- a completion attached
        # to the stream therefore covers the copies too.
        for graph_index, buffer in self._array_buffers.items():
            if graph_index not in self._written_by:
                continue
            host: object = values[graph_index]
            if isinstance(host, gnp.ndarray):
                # Device-resident: the array's deferred machinery pulls the
                # bytes home when the host reads them (to_host on the gnp).
                host._mark_device_written(buffer.buffer)
            else:
                buffer.buffer.read(stream, host_ptr=_host_pointer(host))

    def _upload(self, buffer: GraphBuffer, value: object) -> None:
        """Queue one array's bytes to the graph's buffer on the launch stream.

        The launch stream is the right queue: the upload must complete before
        the graph's kernels read the buffer, and a stream orders them.
        """
        if isinstance(value, gnp.ndarray):
            return  # device-resident: the graph reads the array's own buffer
        buffer.buffer.set_data(self._stream, value)

    def destroy(self) -> None:
        if self._exec:
            CUDA.cuGraphExecDestroy(self._exec)
            self._exec = 0
        if self._graph:
            CUDA.cuGraphDestroy(self._graph)
            self._graph = 0
