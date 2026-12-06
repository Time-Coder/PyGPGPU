# The member write-back half of a CUDA graph executor, as a mixin the class
# composes.
#
# A member a node WRITES comes home to the instance the call passed: an
# ndarray member's per-member buffer reads straight into the caller's array,
# a scalar member's struct reads into the holder's own memory and the host
# copy lands the values on the instance once the copies complete. The
# refresh round (the per-call upload) lives in the executor's own launch;
# this mixin owns the write-back, the touched-member scan and the buffer
# lookup -- the same subject split the HIP executor carries in its
# `_GraphReceiverMixin`.
from __future__ import annotations

from typing import Dict, List, Set

import numpy as np

from ...graph.audit import touched_members_of
from ...graph.bindings import _host_pointer
from .graph_base import GraphBuffer


class _MemberWriteBackMixin:
    """The member write-back half of one graph executor.

    The executor's own state is declared here as annotations -- the pattern
    `_GraphGnpMixin` established -- so `ty` resolves what `self` reads; the
    composed class carries the real definitions and the MRO gives them to
    `self`.
    """

    plan: object
    _receiver_states: dict
    _member_buffers: Dict[str, GraphBuffer]
    _written_members: Set[str]
    _member_arg_buffers: Dict[str, GraphBuffer]

    def set_written_members(self, members: Set[str]) -> None:
        """The receiver members the audit says nodes write (the write-back set)."""
        self._written_members = set(members)

    def _touched_members(self) -> List[str]:
        """Every receiver-member NAME the executor's nodes carry an array for.

        The audit's own scan (`touched_members_of`): the `_self_<attr>`
        parameters AND the member-ARGUMENT facts -- both bind the per-member
        table's buffer, and the refresh uploads each member's bytes ONCE
        per call.
        """
        return touched_members_of(self.plan)

    def _member_buffer(self, member: str) -> GraphBuffer:
        """The graph-owned buffer one receiver-member NAME's bytes live in."""
        if member not in self._member_buffers:
            raise RuntimeError(
                f"the member '{member}' has no graph buffer: the receiver "
                f"round refreshes only members a node's kernel carries")
        return self._member_buffers[member]
    def _scalar_written_of(self, state: object) -> List[str]:
        """The state's scalar members that this call's nodes write."""
        return [member for member in state.struct_attrs
                if member in self._written_members]

    def _queue_member_write_back(self, stream: object,
                                 instance: object) -> List[object]:
        """Queue the member write-back copies behind the launch.

        A member a node WRITES comes home to the instance the call passed:
        an ndarray member's buffer reads straight into the caller's array, a
        scalar member's struct reads into the holder's own memory and the
        host copy (`write_members_home`) lands the values on that instance
        once the copy has completed -- queued on the same stream as the
        launch and the array read-backs, so the settle callback covers them.
        The answer is the events the copies were recorded with (empty when
        nothing is written).
        """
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

        Runs after the device-to-host copies have landed (the completion
        future settles behind them): each receiver state copies the scalar
        members its kernel wrote from its packed holder onto the CALL's own
        instance. An ndarray member's copy landed in the caller's own array
        during the read -- nothing to do for it here. `instance` is the call
        that queued the copies (the executor's first-call instance is only
        the buffer-sizing fact); the relay callback carries it.
        """
        if instance is None:
            return
        for state in self._receiver_states.values():
            scalar_written: List[str] = self._scalar_written_of(state)
            if scalar_written:
                state.copy_written_members_home(scalar_written, instance)
