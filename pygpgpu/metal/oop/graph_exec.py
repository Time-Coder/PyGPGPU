# The Metal graph executor: a plan materialized as per-node command buffers.
#
# Metal has no native graph API (no equivalent of `cuGraphLaunch` or a recorded
# command buffer), so this executor materializes the plan the honest way: every
# node is ONE command buffer on ONE queue, submitted in the plan's topological
# order. A queue runs its buffers in order, so the DAG's edges are the
# submission order -- the same guarantee the OpenCL recording builds from the
# extension's sync points, expressed with what Metal actually offers.
#
# The buffer economics are the CUDA executor's: a node's arguments travel
# through graph-lifetime buffers (`_MetalGraphBuffer`), one upload round before
# the first dispatch and one read-back round after the last, because the bytes
# a second call's dispatches read must not depend on what the pool handed out
# in between. A gnp array keeps its OWN binding (the dispatch binds the array's
# own buffer), the same rule the CUDA/HIP executors apply.
#
# Two scope limits, both named where this executor builds:
# * a runtime `if` refuses here (opencl and hip refuse it too; only cuda
#   carries conditional nodes),
# * a method-kernel node refuses here: the receiver struct's per-call pack
#   and member write-back round is a shape this executor does not carry yet
#   -- the plain (non-method) graph is the surface this serves.
from __future__ import annotations

import inspect
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from ...graph.plan import GraphConditional, GraphPlan
from ...graph.bindings import (_array_extents_from_values, _deferred_workers,
                               creation_initial_value, graph_index_of,
                               _scalar_slot, _fill_scalar, const_slot_value,
                               _extent_source, _extent_of, _extent_of_shape,
                               _matching_cache_entry, _member_arrays_of,
                               _node_arg_dtypes)
from .buffer import Buffer
from .context import Context
from ... import numpy as gnp


class _MetalGraphBuffer:
    """One graph-lifetime device buffer, in the shape the rounds read.

    The CUDA/HIP `GraphBuffer` carries `.buffer` (the device Buffer); Metal's
    context answers the Buffer directly, so this class spells the same face
    and owns it for the executor's lifetime -- never returned to the pool,
    because a dispatch between two calls may still read it.
    """

    def __init__(self, context: Context, nbytes: int) -> None:
        self.buffer: Buffer = context.create_buffer(int(nbytes))
        self.nbytes: int = int(nbytes)

    def initialize(self, data: np.ndarray) -> None:
        """The buffer's ONE write, at instantiation (the oracle's zeros/full)."""
        self.buffer.set_data(None, data)


class GraphExecMetal:
    """One plan materialized on one Metal device, one command buffer per node."""

    def __init__(self, plan: GraphPlan, context: Context, param_names: List[str],
                 first_values: Tuple[object, ...], written_params: set,
                 array_params: set, instance: object = None,
                 written_members: Optional[set] = None) -> None:
        if any(isinstance(node, GraphConditional) for node in plan.nodes):
            raise NotImplementedError(
                "a runtime `if` in a graph body needs conditional graph nodes: "
                "only cuda carries them (CUDA 12.4+'s cuGraphAddNode) -- metal "
                "has no conditional command, and neither does hip's graph API "
                "or opencl's command buffer")
        for node in plan.nodes:
            if getattr(node.kernel, "_is_method", False):
                raise NotImplementedError(
                    f"the graph node '{node.name}' launches a method kernel: "
                    f"metal's graph executor does not carry the receiver "
                    f"round yet -- launch module-level kernels instead (the "
                    f"plain graph path is what metal serves)")
        self.plan: GraphPlan = plan
        self.context: Context = context
        self._written_by: set = written_params
        self._array_params: set = array_params
        self._param_names: List[str] = param_names
        self._first_values: Tuple[object, ...] = first_values
        self._array_buffers: Dict[int, _MetalGraphBuffer] = {}
        self._created_buffers: Dict[str, _MetalGraphBuffer] = {}
        self._created_by_name: Dict[str, object] = {
            created.name: created for created in plan.created}
        self._gnp_bindings: Dict[int, Tuple[object, object]] = {}
        # The per-call section is serialized: the slot fills and the uploads
        # are THIS executor's state, and two threads calling one graph object
        # interleaved the fill and the dispatch (the G-06 mixing; the same
        # lock every other executor holds).
        self._launch_lock: threading.Lock = threading.Lock()
        self._resolve_device_kernels()
        self._array_extents: Dict[int, Tuple[int, np.dtype]] = \
            _array_extents_from_values(plan, param_names, first_values)
        # The buffers are created once, here: the upload round fills them and
        # the read-back round drains them, and the dispatches between two
        # calls read these bytes -- the pool's buffers could be anywhere.
        for graph_index in self._array_extents:
            nbytes, _dtype = self._array_extents[graph_index]
            self._array_buffers[graph_index] = _MetalGraphBuffer(context, nbytes)
        for node in self._all_kernel_nodes():
            for name, created_name in node.arg_created.items():
                if created_name in self._created_buffers:
                    continue
                created: object = self._created_by_name[created_name]
                buffer: _MetalGraphBuffer = _MetalGraphBuffer(context, created.nbytes)
                # G-17: the buffer's one write -- the oracle's answer,
                # written once at instantiation, never per call.
                buffer.initialize(creation_initial_value(created, plan))
                self._created_buffers[created_name] = buffer
        # The coverage check runs at instantiation, the first call's values in
        # hand -- the same belt every other executor applies.
        from ...cuda.oop.graph_coverage import check_call_coverage
        check_call_coverage(plan, first_values, instance)

    def _all_kernel_nodes(self) -> "List[object]":
        return [node for node in self.plan.nodes
                if not isinstance(node, GraphConditional)]

    def _resolve_device_kernels(self) -> None:
        """Resolve every node's compiled Metal kernel before anything reads it."""
        for node in self._all_kernel_nodes():
            node.device_kernel: object = self._device_kernel(node)

    def _device_kernel(self, node: object) -> object:
        """The compiled MetalKernel one node launches, from PyKernel's cache."""
        kernel: object = node.kernel
        device_key: str = self.context.device.name
        member_arrays: set = _member_arrays_of(node, None)
        expected_dtypes: Dict[str, np.dtype] = _node_arg_dtypes(
            node, self._first_values, None, self._created_by_name)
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

    def _node_buffer(self, node: object, name: str) -> _MetalGraphBuffer:
        """The graph buffer one node's array argument reads and writes."""
        created_name: Optional[str] = node.arg_created.get(name)
        if created_name is not None:
            return self._created_buffers[created_name]
        return self._array_buffers[graph_index_of(node, name)]

    # ---------- per call ----------

    def invoke(self, values: Tuple[object, ...], nonblocking: bool,
               instance: object = None) -> object:
        """One graph call: upload, dispatch every node, read back, answer a Future.

        The blocking spelling answers a settled future (the dispatches were
        waited for inline); the non-blocking one settles after the queue's
        completion future -- the same contract `Kernel.launch` gives, which
        the read-back round's placement inside that wait preserves.
        """
        from ...futures import Future
        future: Future = Future()
        if nonblocking:
            queue: Optional[object] = self.context.get_async_queue(blocking=False)
            if queue is None:
                return self._invoke_deferred(values)
            try:
                with self._launch_lock:
                    self.launch(values, queue, instance, wait=False)
            except BaseException:
                self.context.release_async_queue(queue)
                raise
            # One `wait_until_completed` covered the whole round (the last
            # commit's wait orders the queue's own earlier buffers), so the
            # future settles here -- the copies have landed.
            future.set_result(None)
            self.context.release_async_queue(queue)
            return future
        queue = self.context.get_async_queue(blocking=True)
        try:
            with self._launch_lock:
                self.launch(values, queue, instance, wait=True)
        finally:
            self.context.release_async_queue(queue)
        future.set_result(None)
        return future

    def _invoke_deferred(self, values: Tuple[object, ...]) -> object:
        """A queue-starved launch: queue behind the pool, the CUDA path's shape."""
        from ...futures import Future
        future: Future = Future()

        def run_when_free() -> None:
            queued: object = self.context.get_async_queue(blocking=True)
            try:
                with self._launch_lock:
                    self.launch(values, queued, None, wait=True)
                future.set_result(None)
            except BaseException as error:
                future.set_exception(error)
            finally:
                self.context.release_async_queue(queued)

        _deferred_workers().submit(run_when_free)
        return future

    def launch(self, values: Tuple[object, ...], queue: object,
               instance: object = None, wait: bool = True) -> None:
        """Upload, dispatch every node in the plan's order, read back.

        Every dispatch waits for its own command buffer (the synchronous
        bound-call path), so by the time `launch` returns the whole round has
        landed and the read-back copies are plain memmoves -- `wait` states
        that contract for the caller's spelling; both spellings answer a
        settled future today, because the per-node wait IS the ordering.
        """
        # The upload round: every array parameter travels once, into its
        # graph buffer. A gnp array keeps its own binding instead (the buffer
        # the family tracks), which is what the dispatch binds and what the
        # read-back marks written.
        for graph_index, buffer in self._array_buffers.items():
            value: object = values[graph_index]
            self._upload(graph_index, value)
        # The dispatch round: one synchronous launch per node, in the plan's
        # topological order. Each launch waits for its own command buffer
        # (`waitUntilCompleted`), so a node's dispatch starts only after the
        # previous one's bytes have landed -- and the upload round's copies
        # ran on the same queue before the first dispatch, so the queue
        # orders them too. ONE queue runs everything in order, which is what
        # turns the submission order into the DAG's edges.
        for node in self._all_kernel_nodes():
            self._dispatch_node(node, values, queue)
        # The read-back round: every array at least one node WRITES comes
        # home once, after the dispatches landed. A gnp array marks its own
        # binding written (the family's epoch bump), the same rule the CUDA
        # executor's G-05 fix spells.
        for graph_index, buffer in self._array_buffers.items():
            if graph_index not in self._written_by:
                continue
            host: object = values[graph_index]
            if isinstance(host, gnp.ndarray):
                mem_obj: object = self._gnp_bindings.get(
                    graph_index, (None, None))[0]
                if mem_obj is not None:
                    host._mark_device_written(mem_obj)
                continue
            buffer.buffer.read(queue, host_ptr=int(host.ctypes.data))

    def _upload(self, graph_index: int, value: object) -> None:
        """Queue one array parameter's bytes, before the dispatch round.

        A gnp array uploads through its OWN binding (the flags say what the
        audit's write set declared: `Readed | Writed` for a written
        parameter, `Readed` otherwise -- the same derivation the CUDA
        executor's `_upload` runs), and the dispatch binds the binding's
        buffer; a plain array fills the executor's graph buffer.
        """
        if isinstance(value, gnp.ndarray):
            from ...constants import KernelFlags
            kernel_flags: KernelFlags = (KernelFlags.Readed | KernelFlags.Writed
                                         if graph_index in self._written_by
                                         else KernelFlags.Readed)
            mem_obj: object
            event: object
            mem_obj, event = value._to_device(
                None, f"graph-parameter-{graph_index}", kernel_flags=kernel_flags,
                backend="metal", device=self.context.device)
            self._gnp_bindings[graph_index] = (mem_obj, event)
            return
        self._array_buffers[graph_index].buffer.set_data(None, value)

    def _dispatch_node(self, node: object, values: Tuple[object, ...],
                       queue: object) -> None:
        """One node's launch: bind from the graph buffers, encode, commit.

        The dispatch takes the SYNCHRONOUS bound-call path (`kernel[bracket]
        (*args)`): it waits for its own command buffer, which for one node is
        exactly the ordering the graph needs -- the next node's encode starts
        only after this one's bytes have landed. The upload round's copies
        ran before the first dispatch on the SAME queue, so the queue orders
        them too.
        """
        kernel: object = node.device_kernel
        signature_parameters = inspect.signature(node.kernel.raw_func).parameters
        args: List[object] = []
        for name, arg_info in kernel.args.items():
            if arg_info.is_ptr:
                # A pointer argument binds its graph-owned buffer directly:
                # a body creation, a graph array parameter, or (gnp) the
                # array's own binding -- whose bytes the upload round
                # refreshed, so the object the dispatch names holds the
                # call's values either way.
                created_name: Optional[str] = node.arg_created.get(name)
                if created_name is not None:
                    args.append(self._created_buffers[created_name].buffer)
                elif name in node.arg_params:
                    graph_index: int = node.arg_params[name]
                    binding: Tuple[object, object] = self._gnp_bindings.get(
                        graph_index, (None, None))
                    if binding[0] is not None:
                        args.append(binding[0])
                    else:
                        args.append(self._array_buffers[graph_index].buffer)
                else:
                    args.append(self._node_buffer(node, name).buffer)
                continue
            # A scalar: fill a slot from the call's values (or the plan's
            # snapshot), the fill `_fill_node_params` runs on the other
            # backends, spelled inline for this one's positional call shape.
            slot: object = _scalar_slot(arg_info.base_type_str)
            if name in node.arg_consts:
                _fill_scalar(slot, const_slot_value(node, name,
                                                    node.arg_consts[name],
                                                    self.plan))
            elif name in node.arg_params:
                _fill_scalar(slot, values[node.arg_params[name]])
            else:
                source_array: object = _extent_source(node, name)
                if isinstance(source_array, tuple) and source_array[0] == "created":
                    created: object = self._created_by_name[source_array[1]]
                    _fill_scalar(slot,
                                 _extent_of_shape(name, tuple(created.shape)))
                elif isinstance(source_array, tuple) and source_array[0] == "param":
                    array_value: object = values[source_array[1]]
                    _fill_scalar(slot, _extent_of(name, array_value))
                else:
                    _fill_scalar(slot, signature_parameters[name].default)
            args.append(slot.value)
        # The bracket is the plan's frozen geometry, CUDA's pair spelling
        # (`blocks, threads`); a bare count froze as one. Metal's dispatch is
        # `(threadgroups, threads)`, so the pair passes through unchanged.
        work_sizes: object = node.work_sizes
        if isinstance(work_sizes, int) or (
                isinstance(work_sizes, tuple) and len(work_sizes) == 1):
            total: int = int(work_sizes[0] if isinstance(work_sizes, tuple)
                             else work_sizes)
            bracket: Tuple[int, int] = (total, 1)
        else:
            bracket = (int(work_sizes[0]), int(work_sizes[1]))
        kernel[bracket](*args)
