# The OpenCL graph executor: one `cl_command_buffer_khr` per plan and device.
#
# The extension (`cl_khr_command_buffer`, finalized in OpenCL 3.1.2) records a
# sequence of commands with `clCommandNDRangeKernelKHR` and replays the whole
# sequence with ONE `clEnqueueCommandBufferKHR` -- the same
# instantiate-once/replay-many shape the CUDA and HIP executors give the graph.
# The plan's edges are the extension's OWN edges: each recorded command answers
# a `cl_sync_point_khr`, and a dependent command's wait list names the sync
# points of the commands it must follow -- so the audit's DAG maps onto the
# recorded order directly, and the replay needs no host ordering at all.
#
# This module owns the PER-CALL half: upload every array, enqueue the finalized
# command buffer once, read every written array back. The RECORDING half (the
# entry-point resolution, the per-node bindings, the command buffer's
# construction) lives in graph_record.py, together with the facts probed
# against a real implementation. One of them decides this module's shape too:
# without `cl_khr_command_buffer_mutable_dispatch` every scalar a node
# launches with is BAKED into the recording, so the decorator caches one
# executor per scalar VALUE on this backend (see _signature_of_frozen) and the
# upload round only refreshes array CONTENTS -- a recorded command names a
# `cl_mem` handle, whose bytes change freely.
from __future__ import annotations

import threading
from ctypes import pointer
from typing import Dict, List, Optional, Tuple

from ... import numpy as gnp
import numpy as np
from ...futures import Future
from ...graph.plan import GraphConditional, GraphPlan
from ...graph.bindings import _deferred_workers, graph_index_of, _host_pointer
from ...graph.coverage import _node_coverage
from ..driver import CL
from ..driver.cltypes import cl_event
from ..driver.clinfo_sig_command_buffer import ptr_cl_command_queue
from .command_queue import CommandQueue
from .context import Context
from .device import Device
from .event import Event
from ...cuda.oop.graph_base import ReceiverState
from .graph_record import GraphBuffer, _NodeBinding, record_plan


def _deliver(caller: Future, completion: object) -> None:
    """Mirror one future's outcome onto the caller's."""
    try:
        result = completion.result()
    except BaseException as error:
        caller.set_exception(error)
    else:
        caller.set_result(result)


class GraphExecOpenCL:
    """One recorded OpenCL command buffer, bound to one plan and one device.

    `written_params` is the set of graph parameter indexes at least one node
    WRITES (the audit's IO facts), which decides the read-back round. The
    first call's arrays freeze the per-parameter byte counts: a later call
    with a differently-sized array is a signature change and re-instantiates
    (the decorator's cache keys on the signature, so it builds a new executor
    instead of reaching this one). `array_params` is the set of graph
    parameter indexes that carry ARRAYS -- the fact that decides whether a
    node argument is a pointer or a scalar carrier.
    """

    def __init__(self, plan: GraphPlan, context: Context, param_names: List[str],
                 first_values: Tuple[object, ...], written_params: set,
                 array_params: set, instance: object = None,
                 written_members: Optional[set] = None) -> None:
        if any(isinstance(node, GraphConditional) for node in plan.nodes):
            raise NotImplementedError(
                "a runtime `if` in a graph body needs conditional graph nodes: "
                "only cuda carries them (CUDA 12.4+'s cuGraphAddNode) -- opencl's "
                "command buffer has no conditional command, and neither does "
                "hip's graph API")
        self.plan: GraphPlan = plan
        self.context: Context = context
        self._first_values: Tuple[object, ...] = first_values
        self._array_params: set = array_params
        self._written_by: set = written_params
        self._bindings: List[_NodeBinding] = []
        self._array_buffers: Dict[int, GraphBuffer] = {}
        # The per-call rounds are serialized: `set_data` re-binds the graph
        # buffers' host pointers for the upload, and the read-back re-binds
        # them again for THIS call -- executor state two concurrent calls
        # would interleave (the G-06 mixing; see the CUDA executor's lock).
        self._launch_lock: threading.Lock = threading.Lock()
        self._buffer, self._bindings, self._array_buffers, self._entry_points, \
            receiver_states, self._member_buffers, self._written_members = \
            record_plan(plan, context, param_names, first_values, array_params,
                        instance, written_members)
        self._receiver_states: Dict[int, ReceiverState] = receiver_states
        # The first call's receiver: the write-back round reads the member
        # arrays off it (a differently-shaped member is a different
        # instantiation the decorator's cache keys separately, so this
        # executor always sees one member shape).
        self._instance: object = instance

    def _check_call_coverage(self, values: Tuple[object, ...],
                             instance: object) -> None:
        """The per-call coverage re-run: a counted domain reads the call's own n.

        The frozen-arguments executor bakes the scalar VALUES, so a changed n
        re-instantiates and the instantiation's own check fires first -- this
        is the same belt the cuda and hip executors run per call.
        """
        for node in self.plan.nodes:
            dims: object = node._coverage_dims
            if dims is None or node.work_sizes is None:
                # A bracket-less node compares nothing: its geometry was
                # derived FROM its own domain at the warm-up (section 8.3),
                # so any "supplied < needed" answer would be a number
                # against itself -- and the derivation read THIS call's
                # signature, which is what the executor cache keys on.
                continue
            _node_coverage(node, dims, node._coverage_param_names,
                           node._coverage_member_names, values, instance)

    def invoke(self, values: Tuple[object, ...], nonblocking: bool,
               instance: object = None) -> object:
        """One graph call: upload, one enqueue, read back, answer a Future.

        The enqueue runs on the context's asynchronous queue (the same pool
        every non-blocking launch uses), and the read-backs are queued behind
        the command buffer on the same queue -- so the completion future
        settles after every copy has landed, the same contract `Kernel.launch`
        gives. The blocking spelling waits here: by the time `__call__`
        answers, every copy has landed and the caller's arrays are current
        (the same contract `Kernel.__call__` gives, and the read-back
        callbacks are run on THIS thread, since OpenCL's completion callbacks
        are not ordered against a queue wait).
        """
        device: Device = self.context.devices[0]
        queue: Optional[CommandQueue] = self.context.get_async_queue(device, blocking=False)
        if queue is None:
            # Every pooled queue is in flight: finish the call on a worker,
            # the same shape the kernel path's _launch_when_free gives. A
            # blocking call waits on the future; a non-blocking one answers
            # it at once.
            future: Future = Future()

            def run_when_free() -> None:
                worker_queue: CommandQueue = self.context.get_async_queue(device, blocking=True)
                try:
                    self._check_call_coverage(values, instance)
                    # One graph object, one per-call state: the upload round's
                    # set_data re-binds the graph buffers' host pointers, and
                    # the read-back round re-binds them again for THIS call --
                    # two threads interleaving those rounds mixed their
                    # arrays (the G-06 mixing; this backend measured correct
                    # in the reference's runs, and the lock keeps it so).
                    with self._launch_lock:
                        events: List[Event] = self.launch(values, worker_queue, instance)
                    if not nonblocking:
                        worker_queue.wait()
                        self._drain(events)
                        self.write_members_home(instance)
                        future.set_result(None)
                        return
                except BaseException as error:
                    future.set_exception(error)
                    return
                finally:
                    self.context.release_async_queue(worker_queue)
                completion: object = Event.create_future(events)

                def relay(pending: object) -> None:
                    self.context.release_async_queue(worker_queue)

                completion.add_done_callback(relay)
                _deliver(future, completion)

            _deferred_workers().submit(run_when_free)
            if nonblocking:
                return future
            future.result()
            return None
        self._check_call_coverage(values, instance)
        try:
            with self._launch_lock:
                events: List[Event] = self.launch(values, queue, instance)
        except BaseException:
            self.context.release_async_queue(queue)
            raise
        if not nonblocking:
            try:
                queue.wait()
                self._drain(events)
                self.write_members_home(instance)
            finally:
                self.context.release_async_queue(queue)
            return None
        completion: object = Event.create_future(events)

        def relay(pending: object) -> None:
            self.write_members_home(instance)
            self.context.release_async_queue(queue)

        completion.add_done_callback(relay)
        return completion

    @staticmethod
    def _drain(events: List[Event]) -> None:
        """Run every registered completion callback on THIS thread, now.

        A copy that lands after the wait hands the caller a buffer whose
        kernel writes have not been moved home yet: OpenCL's completion
        callbacks are not ordered against the queue wait, so a synchronous
        graph call runs them inline, exactly what `Kernel.__call__` does.
        """
        for event in events:
            for callback in list(event.on_completed_callbacks):
                callback(event, event.status)
            event.on_completed_callbacks.clear()

    def launch(self, values: List[object], queue: CommandQueue,
               instance: object = None) -> List[Event]:
        """Upload every array, enqueue the command buffer once, read back.

        The copies run OUTSIDE the command buffer, on the same queue: the
        uploads are enqueued before it and the read-backs after, and a queue
        orders its own commands -- so the recorded kernels read the uploaded
        bytes and the read-back lands after every node has run. The command
        buffer itself is ONE enqueue carrying the whole DAG. A receiver-flow
        method graph's struct and member buffers refresh here too: a
        `cl_mem` handle is the recording's, and its CONTENTS change freely
        (what the upload round already does for every array).
        """
        uploaded: Dict[int, object] = {}
        upload_events: List[Event] = []
        # The receiver round first: a method-kernel node's struct and member
        # buffers refresh from THIS call's instance (the recording's
        # `cl_mem` handles are the binding's, whose bytes change freely --
        # what the array upload round already relies on). Each member's
        # bytes upload ONCE -- the per-member table is shared by every
        # kernel that touches it.
        self._receiver_states: Dict[int, ReceiverState] = getattr(
            self, "_receiver_states", {})
        for state in self._receiver_states.values():
            state.pack(instance)
            event: object = state.struct_buffer.buffer.set_data(
                queue, np.frombuffer(state.as_bytes(), dtype=np.uint8))
            if event is not None:
                upload_events.append(event)
        for member in self._touched_members():
            if member not in self._member_buffers:
                # A scalar member (the struct pack carries it) or a member
                # whose first-call value was not an array: no buffer was
                # allocated, and the slot fill reads the instance directly.
                continue
            member_event: object = self._member_buffers[member].buffer.set_data(
                queue, getattr(instance, member))
            if member_event is not None:
                upload_events.append(member_event)
        for index, node in enumerate(self.plan.nodes):
            binding: _NodeBinding = self._bindings[index]
            self_param: str = getattr(node.kernel, "_self_param", "") or ""
            for name, buffer in binding.array_order:
                if binding.receiver_state is not None and self_param \
                        and (name == self_param
                             or name.startswith(f"_{self_param}_")):
                    # A receiver pointer: refreshed by the receiver round
                    # above, from this call's instance.
                    continue
                if name in node.arg_members:
                    # A receiver-member ARRAY argument: refreshed by the
                    # receiver round above, read-only through the graph.
                    continue
                created_name: Optional[str] = node.arg_created.get(name)
                if created_name is not None:
                    # A body creation: its buffer is the recording's own, no
                    # upload and no read-back -- the caller never sees it.
                    continue
                graph_index: int = graph_index_of(node, name)
                if graph_index in uploaded:
                    continue
                value: object = values[graph_index]
                if isinstance(value, gnp.ndarray):
                    # Device-resident: the recorded handle is the GRAPH's
                    # own cl_mem, and without mutable dispatch it can never
                    # change -- so the array's CONTENTS travel instead: the
                    # host bytes (made current first, the same read the
                    # plain path's host access pays) upload into the
                    # recorded buffer, and the read-back round below DMA-s
                    # the graph's bytes back into the array's own host view.
                    # Binding the recorded command to the array's own cl_mem
                    # is not an option a frozen recording can spell (G-05).
                    value._ensure_host_bytes()
                    event: object = buffer.buffer.set_data(
                        queue, value.view(np.ndarray))
                    if event is not None:
                        upload_events.append(event)
                else:
                    event = buffer.buffer.set_data(queue, value)
                    if event is not None:
                        upload_events.append(event)
                uploaded[graph_index] = value
        if upload_events:
            Event.wait(upload_events)

        event_id = cl_event(0)
        # The replay is ONE enqueue of the whole recorded DAG. The entry point
        # goes through the platform's own resolution (an extension function,
        # not an ICD-loader export) -- the same object the record path used.
        self._entry_points.enqueue(1, ptr_cl_command_queue(queue.id),
                                   self._buffer, 0, None, pointer(event_id))
        replay_event: Event = Event(self.context, event_id,
                                    CL.clEnqueueCommandBufferKHR)

        # The read-back round: every array at least one node WRITES comes home
        # once, behind the replay on the same queue. `bind_data` re-points the
        # read-back at THIS call's array before the copy is enqueued.
        read_events: List[Event] = []
        for graph_index, buffer in self._array_buffers.items():
            if graph_index not in self._written_by:
                continue
            host: object = values[graph_index]
            if isinstance(host, gnp.ndarray):
                # Device-resident: the graph's bytes DMA straight into the
                # array's own host view -- the recorded handle is the
                # graph's cl_mem (a frozen recording cannot name the
                # array's), and after the invoke's wait the host view IS
                # current, which is what the family's host read answers
                # (the G-05 fix; the epoch machinery stays untouched).
                host._ensure_host_bytes()
                buffer.buffer.bind_data(host.view(np.ndarray))
                read_events.append(buffer.buffer.read(queue))
                continue
            buffer.buffer.bind_data(host)
            read_events.append(buffer.buffer.read(queue))

        self._queue_member_write_back(queue, read_events, instance)
        return [replay_event] + read_events

    def _touched_members(self) -> List[str]:
        """Every receiver-member NAME the executor's nodes carry an array for.

        The audit's own scan (`touched_members_of`), the same answer the
        CUDA and HIP executors spell.
        """
        from ...graph.audit import touched_members_of
        return touched_members_of(self.plan)

    def _queue_member_write_back(self, queue: CommandQueue,
                                 read_events: List[Event],
                                 instance: object) -> None:
        """Queue the member write-back copies behind the replay.

        A member a node WRITES comes home to the instance the call passed:
        an ndarray member's buffer reads straight into the caller's array, a
        scalar member's struct reads into the holder's own memory -- the
        host copy (`write_members_home`) runs after the wait, on the same
        rule the array read-backs are drained by.
        """
        for state in self._receiver_states.values():
            scalar_written: List[str] = [member for member in
                                         state.struct_attrs
                                         if member in self._written_members]
            if scalar_written:
                read_events.append(state.struct_buffer.buffer.read(
                    queue, host_ptr=_host_pointer(state.holder_view())))
        for member in sorted(self._written_members):
            if member not in self._member_buffers:
                continue
            host: object = getattr(instance, member, None)
            if not isinstance(host, np.ndarray):
                continue
            buffer: GraphBuffer = self._member_buffers[member]
            read_events.append(buffer.buffer.read(
                queue, host_ptr=_host_pointer(host)))

    def write_members_home(self, instance: object = None) -> None:
        """The host half of the member write-back: holder members onto the instance.

        Runs after the read-back events have landed (the blocking call
        waits and drains them inline; the completion future settles behind
        them): each receiver state copies the scalar members its kernel
        wrote from its packed holder onto the CALL's own instance.
        """
        if instance is None:
            return
        for state in self._receiver_states.values():
            scalar_written: List[str] = [member for member in
                                         state.struct_attrs
                                         if member in self._written_members]
            if scalar_written:
                state.copy_written_members_home(scalar_written, instance)

    def destroy(self) -> None:
        if self._buffer is not None:
            self._entry_points.release(self._buffer)
            self._buffer = None
