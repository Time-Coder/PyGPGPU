# The OpenCL graph executor's per-member storage: one graph-owned buffer per
# receiver-member NAME, and one ReceiverState per KERNEL.
#
# The CUDA and HIP executors carry the same facts through
# `graph_base._make_member_buffer_of` and the executor's own
# `_receiver_state_for`; OpenCL's recording half keeps them beside the record
# because its GraphBuffer takes `(data, size, flags)` -- a buffer created
# WITHOUT data, which the refresh round's upload fills per call. Both tables
# are the recording's own state: the recorded commands bake the `cl_mem`
# handles, whose CONTENTS change freely.
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

from ...cuda.oop.graph_base import ReceiverState, _pad_struct


def member_buffer_route(context: object,
                        member_buffers: "Dict[str, object]"
                        ) -> Callable:
    """The per-member buffer route: one graph-owned buffer per member NAME.

    The same shape the CUDA and HIP executors spell through
    `_make_member_buffer_of` -- OpenCL's GraphBuffer takes
    `(data, size, flags)`, so the buffer is created WITHOUT data (the
    refresh round's upload fills it per call).
    """
    from .graph_record import GraphBuffer

    def member_buffer_of(member: str, array: object = None) -> object:
        buffer: Optional[object] = member_buffers.get(member)
        if buffer is not None:
            return buffer
        if array is None:
            raise RuntimeError(
                f"the member '{member}' has no buffer yet: the first call's "
                f"array is what sizes it")
        nbytes: int = int(np.prod(array.shape, dtype=np.int64) or 1) \
            * array.dtype.itemsize
        buffer = GraphBuffer(context, nbytes)
        member_buffers[member] = buffer
        return buffer

    return member_buffer_of


def receiver_state_route(context: object, instance: object,
                         member_buffer_of: Callable,
                         state_by_kernel: "Dict[int, ReceiverState]"
                         ) -> Callable:
    """One ReceiverState per KERNEL, the CUDA and HIP executors' fact.

    Two nodes launching one method kernel share the struct and member
    buffers -- the struct is the members' device-side carrier, so two nodes
    of a kernel that writes a member must chain through the same bytes for
    an ordered pair to answer the python oracle's numbers. A body that
    reads only ndarray members carries no struct: the warm-up's record is
    absent, and the state degrades to the member arrays alone (a one-byte
    pad stands in for the struct buffer).
    """

    def receiver_state_for(node: object) -> Optional[ReceiverState]:
        kernel: object = node.kernel
        self_param: str = getattr(kernel, "_self_param", "") or ""
        if not getattr(kernel, "_is_method", False) or not self_param:
            return None
        cached: Optional[ReceiverState] = \
            state_by_kernel.get(id(kernel))
        if cached is not None:
            return cached
        write_back: object = getattr(kernel, "_receiver_write_back", None)
        struct_class: object = type(write_back[1]) if write_back \
            else _pad_struct()
        struct_attrs = list(write_back[2]) if write_back else []
        state = ReceiverState(struct_class, struct_attrs,
                              instance, context, self_param,
                              member_buffer_of)
        for arg_name, arg_info in node.device_kernel.args.items():
            if arg_info.is_ptr and arg_name.startswith(f"_{self_param}_"):
                member: str = arg_name[len(f"_{self_param}_"):]
                state.size_member(arg_name, getattr(instance, member))
        state_by_kernel[id(kernel)] = state
        return state

    return receiver_state_for
