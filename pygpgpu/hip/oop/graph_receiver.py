# The receiver-side methods of a graph executor, as a mixin the class composes.
#
# The receiver state a method-kernel node packs its instance through, and
# the graph-owned buffer a receiver-member ARRAY argument binds -- both are
# per-executor state the launch's refresh round reads. They live beside the
# CUDA executor's own copies (`graph_exec.py` spells them inline there);
# this module is where a fourth backend's executor would take them from.
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Set

import numpy as np

from ...cuda.oop.graph_base import ReceiverState, _pad_struct, \
    _make_member_buffer_of

if TYPE_CHECKING:
    from .context import Context
    from ...cuda.oop.graph_base import GraphBuffer


class _GraphReceiverMixin:
    """The receiver state and member-argument buffer of one graph executor.

    The executor's own state is declared here as annotations (`_instance`,
    `_context`, the two buffer tables); the composed class carries the real
    definitions and the MRO gives them to `self`.
    """

    _instance: object
    context: Context
    _receiver_states: dict
    _member_buffers: dict
    _written_members: Set[str]

    def _receiver_state_for(self, node: object) -> Optional[ReceiverState]:
        """The receiver state one method-kernel node binds, or None.

        Keyed by KERNEL, the same fact the CUDA executor pins: two nodes
        launching the same method kernel share the struct and member
        buffers (their contents are the instance's, identical for both).
        The ndarray member buffers come from the executor's per-member
        table (`_make_member_buffer_of`), the same route the CUDA executor
        spells inline -- one buffer per member NAME, shared by every
        kernel that touches the member.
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
        struct_attrs: list = list(write_back[2]) if write_back else []
        state: ReceiverState = ReceiverState(
            struct_class, struct_attrs, self._instance, self.context,
            kernel._self_param,
            _make_member_buffer_of(self._member_buffers, self.context))
        self_param: str = kernel._self_param
        for name, arg_info in node.device_kernel.args.items():
            if arg_info.is_ptr and name.startswith(f"_{self_param}_"):
                member: str = name[len(f"_{self_param}_"):]
                array_value: object = getattr(self._instance, member)
                state.size_member(name, array_value)
        self._receiver_states[id(kernel)] = state
        return state

    def _member_arg_buffer(self, member: str):
        """The graph-owned buffer one receiver-member ARRAY argument binds.

        The per-member table, the same answer the CUDA executor spells
        inline: one buffer per member NAME, shared with the receiver
        states' `_self_<attr>` parameters.
        """
        from .graph_exec import GraphBuffer
        buffer = self._member_buffers.get(member)
        if buffer is None:
            array_value: object = getattr(self._instance, member)
            nbytes: int = int(np.prod(array_value.shape, dtype=np.int64)) \
                * array_value.dtype.itemsize
            buffer = GraphBuffer(self.context, nbytes)
            self._member_buffers[member] = buffer
        return buffer

    def _touched_members(self) -> List[str]:
        """Every receiver-member NAME the executor's nodes carry an array for.

        The audit's own scan (`touched_members_of`), the same answer the
        CUDA executor spells through its `_MemberWriteBackMixin`.
        """
        from ...graph.audit import touched_members_of
        return touched_members_of(self.plan)

    def set_written_members(self, members: Set[str]) -> None:
        """The receiver members the audit says nodes write (the write-back set)."""
        self._written_members = set(members)

    def _scalar_written_of(self, state: object) -> List[str]:
        """The state's scalar members that this call's nodes write."""
        return [member for member in state.struct_attrs
                if member in self._written_members]

    def _queue_member_write_back(self, stream: object,
                                 instance: object) -> List[object]:
        """Queue the member write-back copies behind the launch.

        The CUDA executor's own round (its `_MemberWriteBackMixin`), spelled
        over HIP's shared buffer implementation: an ndarray member reads
        straight into the caller's array, a scalar member's struct reads
        into the holder's own memory and `write_members_home` lands the
        values on the CALL's instance once the copies complete.
        """
        from ...graph.bindings import _host_pointer
        events: List[object] = []
        for state in self._receiver_states.values():
            scalar_written: List[str] = self._scalar_written_of(state)
            if scalar_written:
                events.append(state.struct_buffer.buffer.read(
                    stream, host_ptr=_host_pointer(state.holder_view())))
        for member in sorted(self._written_members):
            if member not in self._member_buffers:
                continue
            host: object = getattr(instance, member, None)
            if not isinstance(host, np.ndarray):
                continue
            buffer: GraphBuffer = self._member_buffers[member]
            events.append(buffer.buffer.read(stream,
                                             host_ptr=_host_pointer(host)))
        return events

    def write_members_home(self, instance: object = None) -> None:
        """The host half of the member write-back: holder members onto the instance.

        Runs after the device-to-host copies have landed: each receiver
        state copies the scalar members its kernel wrote from its packed
        holder onto the CALL's own instance. An ndarray member's copy
        landed in the caller's own array during the read.
        """
        if instance is None:
            return
        for state in self._receiver_states.values():
            scalar_written: List[str] = self._scalar_written_of(state)
            if scalar_written:
                state.copy_written_members_home(scalar_written, instance)
