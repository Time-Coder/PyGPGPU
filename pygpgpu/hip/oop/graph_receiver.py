# The receiver-side methods of a graph executor, as a mixin the class composes.
#
# The receiver state a method-kernel node packs its instance through, and
# the graph-owned buffer a receiver-member ARRAY argument binds -- both are
# per-executor state the launch's refresh round reads. They live beside the
# CUDA executor's own copies (`graph_exec.py` spells them inline there);
# this module is where a fourth backend's executor would take them from.
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

from ...cuda.oop.graph_base import ReceiverState, _pad_struct

if TYPE_CHECKING:
    from .context import Context


class _GraphReceiverMixin:
    """The receiver state and member-argument buffer of one graph executor.

    The executor's own state is declared here as annotations (`_instance`,
    `_context`, the two buffer tables); the composed class carries the real
    definitions and the MRO gives them to `self`.
    """

    _instance: object
    context: Context
    _receiver_states: dict
    _member_arg_buffers: dict

    def _receiver_state_for(self, node: object) -> Optional[ReceiverState]:
        """The receiver state one method-kernel node binds, or None.

        Keyed by KERNEL, the same fact the CUDA executor pins: two nodes
        launching the same method kernel share the struct and member
        buffers (their contents are the instance's, identical for both).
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
        state: ReceiverState = ReceiverState(struct_class, struct_attrs,
                                             self._instance, self.context,
                                             kernel._self_param)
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

        Keyed by member NAME (the CUDA executor's fact): two nodes feeding
        the same member bind one buffer. Sized from the first call's array
        -- a differently-shaped member is a different instantiation the
        decorator's cache keys separately.
        """
        from .graph_exec import GraphBuffer
        buffer = self._member_arg_buffers.get(member)
        if buffer is None:
            array_value: object = getattr(self._instance, member)
            nbytes: int = int(np.prod(array_value.shape, dtype=np.int64)) \
                * array_value.dtype.itemsize
            buffer = GraphBuffer(self.context, nbytes)
            self._member_arg_buffers[member] = buffer
        return buffer
