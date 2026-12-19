# The HIP graph executor: the CUDA executor's structure over ROCm's own ABI.
#
# The two graph layers are structurally identical -- the plan is the structure,
# instantiate once, update the nodes per call, launch once -- and the same
# ctypes traps apply (a dangling inline pointer, a parameter array that must
# outlive the update call). What differs is the ABI, and it differs exactly
# where copying the CUDA layer would break: `hipKernelNodeParams` spells its
# fields ALPHABETICALLY (`blockDim, extra, func, gridDim, kernelParams,
# sharedMemBytes`) and carries `dim3` STRUCTS where CUDA spells flat
# `gridDimX/Y/Z` fields, and every entry point is `hipGraph*` without the
# `_v2` suffix. The structs come from `hipinfo_sig_graph`, built from ROCm's
# own headers -- the same rule the hipBLAS enum values follow (HIP's values,
# never aliased to CUDA's).
from __future__ import annotations

import threading
from ctypes import c_void_p, cast, pointer, POINTER
from typing import Dict, List, Optional, Set, Tuple

from ... import numpy as gnp
from ...futures import Future
from ...graph.plan import GraphConditional, GraphPlan

import numpy as np

from ...graph.bindings import (_array_extents_from_values, _deferred_workers,
                               const_slot_value,
                               creation_initial_value,
                               _extent_of, _extent_of_shape, _extent_source,
                               _fill_scalar, _host_pointer,
                               _matching_cache_entry, _member_arrays_of,
                               _node_arg_dtypes,
                               _scalar_slot, graph_index_of)
from .graph_base import GraphBuffer
from ...graph.scene_binding import _GraphSceneMixin
from .graph_scene import bind_scene_pointer, scene_match_pointers, scene_scalar_source
from ...cuda.oop.graph_base import ReceiverState, _dispatch_of
from ..driver import HIP
from ..driver.hipinfo_sig_graph import hipKernelNodeParams, hipDim3
from .context import Context
from .graph_lowlevel import _add_kernel_node, _instantiate, _new_graph
from .graph_receiver import _GraphReceiverMixin
from .stream import Stream
from ...cuda.oop.graph_coverage import check_call_coverage as _check_call_coverage
from ...cuda.oop.graph_gnp import _GraphGnpMixin


class _NodeBinding:
    """One node's per-call binding state: the slots the parameters point at.

    The same lifetime rules the CUDA layer pins: every pointer the parameter
    array names lives in `pointers` for the graph's lifetime (an inline temp
    dangles before the launch runs), and the array itself in `param_array`
    (the driver copies its contents at update time, so it must outlive the
    call).
    """

    def __init__(self) -> None:
        self.scalar_order: List[Tuple[str, object, Optional[object]]] = []
        self.array_order: List[Tuple[str, Optional[GraphBuffer]]] = []
        # The pointer holder one array parameter's slot owns, by kernel
        # parameter name: `pointers` follows the DEVICE parameter order
        # (`args.items()`), which is not "scalars first, arrays after" --
        # a per-call re-point of an array slot (a gnp argument binds the
        # array's own buffer) needs the holder by NAME, not by offset.
        self.array_pointers: Dict[str, object] = {}
        self.scene_order: List[Tuple[str, str, int]] = []
        self.scene_names: Set[str] = set()
        self.pointers: List[object] = []
        self.params: hipKernelNodeParams = hipKernelNodeParams()  # (scalars + scene order)        self.params.extra = None
        self.params.sharedMemBytes = 0
        self.param_array: Optional[object] = None


class GraphExecHIP(_GraphGnpMixin, _GraphSceneMixin, _GraphReceiverMixin):
    """One instantiated HIP graph, bound to one plan and one device.

    `written_params` is the set of graph parameter indexes at least one node
    WRITES (the audit's IO facts), which decides the read-back round. The
    first call's arrays freeze the per-parameter byte counts: a later call
    with a differently-sized array is a signature change and re-instantiates
    (the decorator's cache keys on the signature, so it builds a new executor
    instead of reaching this one). `array_params` is the set of graph
    parameter indexes that carry ARRAYS -- the fact that decides whether a
    node argument is a pointer or a scalar carrier. The receiver-side state
    (`_receiver_state_for` / `_member_arg_buffer`) comes from the composed
    `_GraphReceiverMixin` (`graph_receiver.py`), whose shape the CUDA
    executor spells inline.
    """

    def __init__(self, plan: "GraphPlan", context: Context, param_names: List[str],
                 first_values: Tuple[object, ...], written_params: set,
                 array_params: set, instance: object = None) -> None:
        if any(isinstance(node, GraphConditional) for node in plan.nodes):
            raise NotImplementedError(
                "a runtime `if` in a graph body needs conditional graph nodes: "
                "only cuda carries them (CUDA 12.4+'s cuGraphAddNode) -- hip's "
                "graph API has no conditional node, and neither does opencl's "
                "command buffer")
        self.plan: "GraphPlan" = plan
        self.context: Context = context
        self._graph: int = 0
        self._exec: int = 0
        self._nodes: List[int] = []
        self._bindings: List[_NodeBinding] = []
        self._array_buffers: Dict[int, GraphBuffer] = {}
        # The gnp parameters' own device bindings, keyed by graph parameter
        # index: `(mem_obj, upload event)` -- the array's OWN buffer, which
        # the node pointer is re-pointed at per call and whose family the
        # read-back marks written (the G-05 fix; a graph-owned buffer the
        # family has no binding for would leave the host bytes stale).
        self._gnp_bindings: Dict[int, Tuple[object, object]] = {}
        # The body's own creations (`tmp = np.zeros(4, ...)`): name -> the
        # graph-lifetime buffer the executor allocated for it, sized by the
        # plan's frozen shape. Its bytes never travel home -- the caller
        # never sees them -- so no read-back entry is made for one.
        self._created_buffers: Dict[str, GraphBuffer] = {}
        self._created_by_name: Dict[str, object] = {
            created.name: created for created in plan.created}
        # The receiver-flow states, keyed by kernel (the CUDA executor's
        # fact): every node launching one method kernel binds the same
        # graph-owned struct and member buffers.
        self._receiver_states: Dict[int, ReceiverState] = {}
        # One graph-lifetime buffer per receiver-member NAME, shared by the
        # `_self_<attr>` parameters and the member arguments alike (the
        # CUDA executor's fact).
        self._member_buffers: Dict[str, GraphBuffer] = {}
        self._written_members: Set[str] = set()
        self._instance: object = instance
        self._written_by: set = written_params
        self._array_params: set = array_params
        self._first_values: Tuple[object, ...] = first_values
        # The per-call launch section is serialized (the CUDA executor's own
        # fact): the slots, the pointer array and the params struct are THIS
        # executor's state, and two threads calling one graph object
        # interleaved the fill and the SetParams (the G-06 argument mixing).
        self._launch_lock: threading.Lock = threading.Lock()
        self._init_scenes()
        self._resolve_device_kernels()
        self._array_extents: Dict[int, Tuple[int, object]] = \
            _array_extents_from_values(plan, param_names, first_values)
        self._instantiate()

    def _resolve_device_kernels(self) -> None:
        """Resolve every node's compiled oop Kernel before anything else reads it."""
        for node in self.plan.nodes:
            node.device_kernel: object = self._device_kernel(node)

    def invoke(self, values: Tuple[object, ...], nonblocking: bool,
               instance: object = None) -> object:
        """One graph call: update, upload, launch, read back, answer a Future.

        The launch runs on the context's asynchronous queue (the same pool
        every non-blocking launch uses), and the read-backs are queued behind
        the graph on the same stream -- so the completion future settles after
        every copy has landed, the same contract `Kernel.launch` gives.
        """
        stream: Optional[Stream] = self.context.get_async_stream(blocking=False)
        if stream is None:
            # Every pooled queue is in flight: queue behind them, like the
            # kernel path's _launch_when_free. The worker binds the context
            # (a driver call from a fresh thread needs it) before the first
            # driver call it makes.
            future: Future = Future()

            def run_when_free() -> None:
                self.context.make_current()
                queued: Stream = self.context.get_async_stream(blocking=True)
                try:
                    _check_call_coverage(self.plan, values, instance)
                    # One graph object, one per-call state: the slots the
                    # update fills, the pointer array it rebuilds and the
                    # params struct it names live on THIS executor, so two
                    # threads launching the same graph hold the launch lock
                    # across the whole fill-SetParams-launch section -- the
                    # interleaving that mixed two calls' arguments (G-06).
                    with self._launch_lock:
                        self.launch(values, queued, instance)
                except BaseException as error:
                    future.set_exception(error)
                finally:
                    self.context.release_async_stream(queued)
                future.set_result(None)

            _deferred_workers().submit(run_when_free)
            return future
        _check_call_coverage(self.plan, values, instance)
        try:
            with self._launch_lock:
                self.launch(values, stream, instance)
        except BaseException:
            self.context.release_async_stream(stream)
            raise
        future: object = stream.create_future()

        def relay(done: object) -> None:
            self.write_members_home(instance)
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
            receiver: Optional[ReceiverState] = self._receiver_state_for(node)
            binding: _NodeBinding = self._kernel_binding(node, receiver)
            node_id: int = _add_kernel_node(self._graph, binding.params, parent_ids)
            id_by_index[index] = node_id
            self._nodes.append(node_id)
            self._bindings.append(binding)
        self._exec = _instantiate(self._graph)

    def _kernel_binding(self, node: object,
                        receiver: Optional[ReceiverState]) -> _NodeBinding:
        """One kernel node's binding, with the receiver pointers spelled.

        The receiver struct and member-array parameters bind to the
        receiver state's graph-owned buffers; the per-call launch refreshes
        their contents from the instance before the graph launches.
        """
        binding: _NodeBinding = _NodeBinding()
        binding.receiver_state = receiver
        grid, block = _dispatch_of(node.work_sizes, node.kernel)
        device_kernel: object = node.device_kernel
        binding.params.func = device_kernel.id
        binding.params.gridDim = hipDim3(grid[0], grid[1], grid[2])
        binding.params.blockDim = hipDim3(block[0], block[1], block[2])
        self_param: str = getattr(node.kernel, "_self_param", "") or ""
        kernel_params: List[c_void_p] = []
        for name, arg_info in device_kernel.args.items():
            if not arg_info.is_ptr:
                slot: object = _scalar_slot(arg_info.base_type_str)
                source_array: Optional[object] = scene_scalar_source(
                    node, name, tuple(self._first_values)) or _extent_source(node, name)
                binding.scalar_order.append((name, slot, source_array))
                holder: object = pointer(slot)
                binding.pointers.append(holder)
                kernel_params.append(cast(holder, c_void_p))
            elif receiver is not None and (name == self_param
                                           or name.startswith(f"_{self_param}_")):
                buffer: GraphBuffer = receiver.struct_buffer if name == self_param \
                    else receiver.member_buffer(name)
                binding.array_order.append((name, buffer))
                holder: object = pointer(c_void_p(buffer.buffer.id.value))
                binding.array_pointers[name] = holder
                binding.pointers.append(holder)
                kernel_params.append(cast(holder, c_void_p))
            elif bind_scene_pointer(binding, node, name, tuple(self._first_values),
                                    kernel_params):
                pass  # a scene-derived pointer: its holder was recorded
            elif name in node.arg_members:
                # A receiver-member ARRAY argument (`self.table`): the
                # executor's own graph-lifetime buffer for the member,
                # refreshed per call by the receiver round.
                arg_buffer: GraphBuffer = self._member_arg_buffer(
                    node.arg_members[name])
                binding.array_order.append((name, arg_buffer))
                holder = pointer(c_void_p(arg_buffer.buffer.id.value))
                binding.array_pointers[name] = holder
                binding.pointers.append(holder)
                kernel_params.append(cast(holder, c_void_p))
            else:
                buffer: GraphBuffer = self._node_buffer(node, name)
                binding.array_order.append((name, buffer))
                # The c_void_p holder is PERSISTENT (see binding.pointers):
                # an inline temp would dangle before the launch ran.
                holder: object = pointer(c_void_p(buffer.buffer.id.value))
                binding.array_pointers[name] = holder
                binding.pointers.append(holder)
                kernel_params.append(cast(holder, c_void_p))
        binding.param_array = (c_void_p * len(kernel_params))(*kernel_params)
        binding.params.kernelParams = cast(binding.param_array, POINTER(c_void_p))
        return binding

    def _device_kernel(self, node: object) -> object:
        """The compiled oop Kernel one node launches, from PyKernel's cache.

        The decorator's device path compiles every node's kernel (the
        kernel's own prepare phase) BEFORE building the executor, so by the
        time this runs the entry exists. The shared match keeps a cache
        entry whose device, parameter layout or parameter dtypes do not fit
        the node (another specialization of the same kernel spells the same
        pointer names) from being mistaken for this node's kernel.
        """
        kernel: object = node.kernel
        device_key: str = self.context.device.name
        member_arrays: set = _member_arrays_of(node, self._instance)
        expected_dtypes: Dict[str, np.dtype] = _node_arg_dtypes(
            node, self._first_values, self._instance, self._created_by_name)
        entry: object = _matching_cache_entry(
            kernel, node, self._array_params, member_arrays, [device_key],
            expected_dtypes,
            scene_match_pointers(node, tuple(self._first_values), self.context.device))
        if entry is not None:
            return entry[0]
        raise RuntimeError(
            f"the graph node launching '{kernel.raw_func.__name__}' has no compiled "
            f"kernel for this device: a @graph's device path compiles the "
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
        creation's by its plan name (`node.arg_created`); the two never collide
        because a creation name shadowing a parameter was refused at build, and a
        creation's buffer is created ONCE per executor with the frozen plan size.
        """
        created_name: Optional[str] = node.arg_created.get(name)
        if created_name is not None:
            if created_name not in self._created_buffers:
                created: object = self._created_by_name[created_name]
                buffer: GraphBuffer = GraphBuffer(self.context, created.nbytes)
                # G-17: the buffer's one write -- the oracle's `np.zeros`/`np.full`
                # answer, written once at instantiation, never per call.
                buffer.initialize(creation_initial_value(created, self.plan))
                self._created_buffers[created_name] = buffer
            return self._created_buffers[created_name]
        return self._array_buffer(graph_index_of(node, name))

    # ---------- per call ----------

    def launch(self, values: List[object], stream: Stream,
               instance: object = None) -> None:
        """Update every node's parameters, upload, launch once, read back.

        The whole graph is ONE enqueue: the upload round runs before it (gnp
        arrays already on the device skip it), the read-back round is queued
        behind it on the same stream, so a future attached to this stream's
        completion settles after every copy has landed. A receiver-flow
        method graph's struct and member buffers are refreshed from THIS
        call's instance before the launch, on the same stream.
        """
        context = self.context
        context.make_current()
        uploaded: Dict[int, object] = {}
        self._stream: Stream = stream
        self._reset_scene_round()
        for state in self._receiver_states.values():
            state.pack(instance)
            state.struct_buffer.buffer.set_data(
                stream, np.frombuffer(state.as_bytes(), dtype=np.uint8))
        for member in self._touched_members():
            if member not in self._member_buffers:
                # A scalar member (the struct pack carries it) or a member
                # whose first-call value was not an array: no buffer was
                # allocated, and the slot fill reads the instance directly.
                continue
            member_array: object = getattr(instance, member)
            self._member_buffers[member].buffer.set_data(stream, member_array)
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
                    _fill_scalar(slot, const_slot_value(node, name,
                                                        node.arg_consts[name],
                                                        self.plan))
                elif name in node.arg_members:
                    # A receiver member (`self.factor`): the call's own
                    # instance, read fresh per launch -- the same value the
                    # struct pack and the oracle read.
                    _fill_scalar(slot, getattr(instance, node.arg_members[name]))
                elif isinstance(source_array, tuple) and source_array[0] == "scene":
                    _fill_scalar(slot, self._scene_scalar(node, name, source_array[1],
                                                          values, instance))
                elif isinstance(source_array, tuple) and source_array[0] == "member":
                    # A shape/stride extent of a receiver-member ARRAY: from
                    # the call's instance, the same derivation the plain
                    # path bakes from the caller's array.
                    _fill_scalar(slot,
                                 _extent_of(name,
                                            getattr(instance, source_array[1])))
                elif source_array is None:
                    _fill_scalar(slot, values[node.arg_params[name]])
                elif isinstance(source_array, tuple) and source_array[0] == "created":
                    created: object = self._created_by_name[source_array[1]]
                    _fill_scalar(slot,
                                 _extent_of_shape(name,
                                                  tuple(created.shape)))
                else:
                    array_value: object = values[source_array[1]]
                    _fill_scalar(slot, _extent_of(name, array_value))
            for slot_position, (_name, _slot, _source) in enumerate(binding.scalar_order):
                kernel_params.append(cast(binding.pointers[slot_position], c_void_p))
            array_base: int = len(binding.scalar_order)
            self_param: str = getattr(node.kernel, "_self_param", "") or ""
            for slot_position, (name, buffer) in enumerate(binding.array_order):
                if name in binding.scene_names:
                    kernel_params.append(
                        cast(binding.pointers[array_base + slot_position], c_void_p))
                    continue
                created_name: Optional[str] = node.arg_created.get(name)
                if created_name is not None:
                    # A body creation: its buffer is the executor's own, no
                    # upload and no read-back -- the caller never sees it.
                    kernel_params.append(
                        cast(binding.pointers[array_base + slot_position],
                             c_void_p))
                    continue
                if name in node.arg_members:
                    # A receiver-member ARRAY argument: its graph-owned
                    # buffer is bound and refreshed by the receiver round
                    # above -- no upload, no read-back (read-only through a
                    # graph; a kernel writing through it refused at build).
                    kernel_params.append(
                        cast(binding.pointers[array_base + slot_position],
                             c_void_p))
                    continue
                if binding.receiver_state is not None \
                        and (name == self_param
                             or name.startswith(f"_{self_param}_")):
                    # A receiver pointer: the receiver round above refreshed
                    # its contents from this call's instance.
                    kernel_params.append(
                        cast(binding.pointers[array_base + slot_position],
                             c_void_p))
                    continue
                graph_index: int = node.arg_params[name]
                value: object = values[graph_index]
                if graph_index not in uploaded:
                    self._upload(binding.array_pointers[name],
                                 value, graph_index)
                    uploaded[graph_index] = value
                elif graph_index in self._gnp_bindings:
                    # The upload ran once (the array's own binding), but
                    # EVERY node binding this parameter must name that
                    # buffer -- a second node's slot still holds the
                    # executor's own address, and its kernel would read the
                    # graph buffer the upload skipped.
                    self._repoint_gnp(binding, name, graph_index)
                kernel_params.append(cast(binding.pointers[array_base + slot_position],
                                          c_void_p))
            self._upload_scene_round(node, binding, values, instance)
            binding.param_array = (c_void_p * len(kernel_params))(*kernel_params)
            binding.params.kernelParams = cast(binding.param_array, POINTER(c_void_p))
            HIP.hipGraphExecKernelNodeSetParams(self._exec, self._nodes[index],
                                                pointer(binding.params))
        HIP.hipGraphLaunch(self._exec, stream.id)
        self._commit_scene_round()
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
                # The binding the launch ran on is the array's OWN, which is
                # what makes the epoch bump land on the copy the kernel
                # actually wrote (the G-05 zeros -- a graph-owned buffer the
                # family has no binding for would answer the check with no
                # candidates and the host bytes would go stale).
                self._mark_gnp_written(graph_index, host)
            else:
                buffer.buffer.read(stream, host_ptr=_host_pointer(host))
        self._queue_member_write_back(stream, instance)

    def _gnp_upload_target(self) -> Tuple[str, object]:
        return "hip", self.context.device

    def destroy(self) -> None:
        if self._exec:
            HIP.hipGraphExecDestroy(self._exec)
            self._exec = 0
        if self._graph:
            HIP.hipGraphDestroy(self._graph)
            self._graph = 0

