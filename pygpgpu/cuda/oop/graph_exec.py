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
from ...graph.plan import GraphConditional, GraphPlan
from ...graph.bindings import (_array_extents_from_values, _deferred_workers,
                               _extent_of, _extent_of_shape,
                               _fill_scalar, _host_pointer,
                               _matching_cache_entry, _member_arrays_of,
                               _node_arg_dtypes,
                               graph_index_of)
from .graph_base import (GraphBuffer, ReceiverState, _NodeBinding,
                         _pad_struct)
from .context import Context
from .stream import Stream
from ... import numpy as gnp
from .graph_lowlevel import _add_kernel_node, _instantiate, _new_graph
from .graph_conditional import _ConditionalBind, _ConditionalGraphMixin
from .graph_coverage import check_call_coverage as _check_call_coverage
from .graph_gnp import _GraphGnpMixin

class GraphExecCUDA(_GraphGnpMixin, _ConditionalGraphMixin):
    """One instantiated CUDA graph, bound to one plan and one device.

    `written_params` is the set of graph parameter indexes at least one node
    WRITES (the audit's IO facts), which decides the read-back round; the
    decorator's device path derives it from the same analysis. The first
    call's arrays freeze the per-parameter byte counts: a later call with a
    differently-sized array is a signature change and re-instantiates (the
    decorator's cache keys on the signature, so it builds a new executor
    instead of reaching this one). Runtime conditionals (`if flag:`)
    materialize through the `_ConditionalGraphMixin` half, and a gnp
    array's own-binding upload through the `_GraphGnpMixin` half (its
    `_gnp_upload_target` is cuda and this context's device).
    """

    def _gnp_upload_target(self) -> Tuple[str, object]:
        return "cuda", self.context.device

    def __init__(self, plan: "GraphPlan", context: Context, param_names: List[str],
                 first_values: Tuple[object, ...], written_params: set,
                 array_params: set, instance: object = None) -> None:
        """`first_values` freezes the per-parameter byte counts at instantiation.

        A later call with a differently-sized array is a signature change; the
        decorator's cache keys on the signature, so it builds a NEW executor
        instead of reaching this one with mismatched buffers. `array_params`
        is the set of graph parameter indexes that carry ARRAYS (the
        decorator's first-call flags) -- the fact that decides whether a node
        argument is a pointer or a scalar carrier. `instance` is the first
        call's receiver: a receiver-flow method graph's member buffers are
        sized from it (a differently-sized member is a signature change the
        decorator's cache keys separately).
        """
        self.plan: "GraphPlan" = plan
        self.context: Context = context
        self._graph: int = 0
        self._exec: int = 0
        self._nodes: List[int] = []
        self._bindings: List[Optional[_NodeBinding]] = []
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
        # The runtime conditionals (`if flag:`): one entry per conditional,
        # carrying the handle, the generated condition-setter node's binding
        # and every body's node bindings (see `_ConditionalBind`).
        self._conditionals: List[_ConditionalBind] = []
        # The receiver-flow states, keyed by kernel: every node launching
        # one method kernel binds the same graph-owned struct and member
        # buffers, refreshed per call from the instance.
        self._receiver_states: Dict[int, ReceiverState] = {}
        # A receiver-member ARGUMENT (`self.table` feeding a pointer
        # parameter): one graph-lifetime buffer per member NAME, sized from
        # the first call's array, refreshed per call by the receiver round.
        self._member_arg_buffers: Dict[str, GraphBuffer] = {}
        self._instance: object = instance
        self._written_by: set = written_params
        self._array_params: set = array_params
        self._param_names: List[str] = param_names
        self._first_values: Tuple[object, ...] = first_values
        self._resolve_device_kernels()
        self._array_extents: Dict[int, Tuple[int, np.dtype]] = \
            _array_extents_from_values(plan, param_names, first_values)
        self._instantiate()

    def _resolve_device_kernels(self) -> None:
        """Resolve every node's compiled oop Kernel before anything else reads it."""
        for node in self._all_kernel_nodes():
            node.device_kernel: object = self._device_kernel(node)

    def _all_kernel_nodes(self) -> "List[object]":
        """Every kernel node: the outer ones plus each conditional body's."""
        nodes: List[object] = []
        for node in self.plan.nodes:
            if isinstance(node, GraphConditional):
                for body in node.bodies:
                    nodes.extend(body)
            else:
                nodes.append(node)
        return nodes

    def invoke(self, values: Tuple[object, ...], nonblocking: bool,
               instance: object = None) -> object:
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
                    _check_call_coverage(self.plan, values, instance)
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
            self.launch(values, stream, instance)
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
            if isinstance(node, GraphConditional):
                node_id: int = self._add_conditional(node, id_by_index)
                id_by_index[index] = node_id
                self._nodes.append(node_id)
                self._bindings.append(None)
                continue
            parent_ids: List[int] = [id_by_index[parent]
                                     for parent in sorted(node.parents)]
            receiver: Optional[ReceiverState] = self._receiver_state_for(node)
            binding: _NodeBinding = self._kernel_binding(node, receiver)
            node_id: int = _add_kernel_node(self._graph, binding.params, parent_ids)
            id_by_index[index] = node_id
            self._nodes.append(node_id)
            self._bindings.append(binding)
        self._exec = _instantiate(self._graph)

    def _receiver_state_for(self, node: object) -> Optional[ReceiverState]:
        """The receiver state one method-kernel node binds, or None.

        Keyed by KERNEL: two nodes launching the same method kernel share
        the struct and member buffers (their contents are the instance's,
        identical for both). The struct class and member names come from the
        kernel's own warm-up record (`_receiver_write_back`), which the
        decorator's warm-up left on the kernel with the first call's
        instance.
        """
        kernel: object = node.kernel
        if not getattr(kernel, "_is_method", False):
            return None
        cached: Optional[ReceiverState] = self._receiver_states.get(id(kernel))
        if cached is not None:
            return cached
        # A body that reads only ndarray members carries no struct: the
        # warm-up's record is absent, and the state degrades to the member
        # arrays alone (a one-byte pad stands in for the struct buffer).
        write_back: object = getattr(kernel, "_receiver_write_back", None)
        struct_class: object = type(write_back[1]) if write_back \
            else _pad_struct()
        struct_attrs: List[str] = list(write_back[2]) if write_back else []
        state: ReceiverState = ReceiverState(struct_class, struct_attrs,
                                             self._instance, self.context,
                                             kernel._self_param)
        # The member array buffers, sized from the first call's instance.
        self_param: str = kernel._self_param
        for name, arg_info in node.device_kernel.args.items():
            if arg_info.is_ptr and name.startswith(f"_{self_param}_"):
                member: str = name[len(f"_{self_param}_"):]
                array_value: object = getattr(self._instance, member)
                state.size_member(name, array_value)
        self._receiver_states[id(kernel)] = state
        return state

    def _member_arg_buffer(self, member: str) -> GraphBuffer:
        """The graph-owned buffer one receiver-member ARRAY argument binds.

        Keyed by member NAME: two nodes feeding the same member bind one
        buffer (its bytes are the instance's, identical for both). Sized
        from the first call's array -- a differently-shaped member is a
        different instantiation the decorator's cache keys separately.
        """
        buffer: Optional[GraphBuffer] = self._member_arg_buffers.get(member)
        if buffer is None:
            array_value: object = getattr(self._instance, member)
            nbytes: int = int(np.prod(array_value.shape, dtype=np.int64)) \
                * array_value.dtype.itemsize
            buffer = GraphBuffer(self.context, nbytes)
            self._member_arg_buffers[member] = buffer
        return buffer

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
        entry: object = _matching_cache_entry(kernel, node, self._array_params,
                                              member_arrays, [device_key],
                                              expected_dtypes)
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

    def launch(self, values: List[object], stream: Stream,
               instance: object = None) -> None:
        """Update every node's parameters, upload, launch once, read back.

        The whole graph is ONE enqueue: the upload round runs before it (gnp
        arrays already on the device skip it), the read-back round is queued
        behind it on the same stream, so a future attached to this stream's
        completion settles after every copy has landed. A conditional's
        bodies participate fully: the setter node's value slot is filled
        from the condition parameter, and every body node's params are
        updated the same way the outer nodes' are (their SetParams names
        the nested node handles, which belong to the graph the exec was
        instantiated from).
        """
        context = self.context
        context.make_current()
        uploaded: Dict[int, object] = {}
        self._stream: Stream = stream
        # The receiver's members first: a method-kernel node's struct and
        # member-array buffers are refreshed from THIS call's instance, so
        # the graph reads the receiver the caller passed (two instances
        # share one executor; the upload happens per call, before the
        # launch, on the same stream the launch runs on).
        for state in self._receiver_states.values():
            state.pack(instance)
            state.struct_buffer.buffer.set_data(
                stream, np.frombuffer(state.as_bytes(), dtype=np.uint8))
            for arg_name, member in state.members():
                member_array: object = getattr(instance, member)
                state.member_buffer(arg_name).buffer.set_data(stream, member_array)
        # The receiver-member ARGUMENTS (`self.table` feeding a pointer
        # parameter): their graph-owned buffers refresh from THIS call's
        # instance too, before the launch, on the same stream -- every node
        # that reads the member sees the fresh bytes.
        for member, arg_buffer in self._member_arg_buffers.items():
            arg_buffer.buffer.set_data(stream, getattr(instance, member))
        # The setter nodes first: the condition value the branch reads is
        # this call's, filled from the graph parameter and updated on the
        # setter node before the launch.
        for bind in self._conditionals:
            _fill_scalar(bind.value_slot, values[bind.param_index])
            CUDA.cuGraphExecKernelNodeSetParams_v2(self._exec, bind.setter_id,
                                                   pointer(bind.setter_params))
        for index, node in enumerate(self.plan.nodes):
            if isinstance(node, GraphConditional):
                self._update_conditional_bodies(node,
                                                self._conditionals[
                                                    self._conditional_ordinal(
                                                        node, index)],
                                                values, uploaded, instance)
                continue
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
                elif name in node.arg_members:
                    # A receiver member (`self.factor`): the call's own
                    # instance, read fresh per launch -- the same value the
                    # struct pack and the oracle read.
                    _fill_scalar(slot, getattr(instance, node.arg_members[name]))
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
                                                  tuple(created.shape)))  # ty: ignore[unresolved-attribute]
                else:
                    array_value: object = values[source_array[1]]
                    _fill_scalar(slot, _extent_of(name, array_value))
            for slot_position, (name, slot, _source) in enumerate(binding.scalar_order):
                kernel_params.append(cast(binding.pointers[slot_position], c_void_p))
            array_base: int = len(binding.scalar_order)
            self_param: str = getattr(node.kernel, "_self_param", "") or ""
            for slot_position, (name, buffer) in enumerate(binding.array_order):
                created_name: Optional[str] = node.arg_created.get(name)
                if created_name is not None:
                    # A body creation: its buffer is the executor's own, no
                    # upload and no read-back -- the caller never sees it.
                    kernel_params.append(
                        cast(binding.pointers[array_base + slot_position],
                             c_void_p))
                    continue
                if binding.receiver_state is not None \
                        and (name == self_param
                             or name.startswith(f"_{self_param}_")):
                    # A receiver pointer (the struct, or a member array): the
                    # receiver round above refreshed its contents from this
                    # call's instance -- no upload here, and the caller never
                    # sees the bytes (members are read-only through a graph).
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
                    binding.array_pointers[name][0] = \
                        int(hash(self._gnp_bindings[graph_index][0]))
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
        # to the stream therefore covers the copies too. A CONDITIONAL body's
        # writes count (the branch may run on any call), which is what
        # `written_params_of` already carries.
        for graph_index, buffer in self._array_buffers.items():
            if graph_index not in self._written_by:
                continue
            host: object = values[graph_index]
            if isinstance(host, gnp.ndarray):
                # Device-resident: the array's deferred machinery pulls the
                # bytes home when the host reads them (to_host on the gnp).
                # The binding the launch ran on is the array's OWN, which is
                # what makes the epoch bump land on the copy the kernel
                # actually wrote -- a graph-owned buffer the family has no
                # binding for would answer the check with no candidates and
                # the host bytes would go stale (the G-05 zeros).
                self._mark_gnp_written(graph_index, host)
            else:
                buffer.buffer.read(stream, host_ptr=_host_pointer(host))

    def destroy(self) -> None:
        if self._exec:
            CUDA.cuGraphExecDestroy(self._exec)
            self._exec = 0
        if self._graph:
            CUDA.cuGraphDestroy(self._graph)
            self._graph = 0
