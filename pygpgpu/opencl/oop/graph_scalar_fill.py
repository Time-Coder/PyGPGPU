"""Fill one node's scalar slots, by the source the extent came from (OpenCL's recording).

The fill walks the scalar half of `_bind_node`, and each scalar's VALUE
depends on the source its device name answers (`_extent_source`):

* a build-time scalar (`fill[(4,)](out, 2.0)`) is baked from the plan's
  snapshot, re-read per call for a non-literal constant (G-10);
* a receiver member (`self.factor`, or an ndarray member's shape extent)
  bakes from the instance -- the executor cache key carries the member
  values (`_frozen_member_signature`), so the recording freezes with it;
* a body creation's shape extent is the plan's own frozen shape;
* a receiver-member ARRAY's shape extent derives from the member on the
  instance (G-18's case: the extent's device name `_a_shape0` is not a
  kernel parameter, so it never reaches the member-value branch);
* a body scalar is the graph parameter the call passed it as;
* any other extent derives from its source array's first-call shape (the
  plain launch path bakes the same derivation).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ...graph.bindings import (
    _extent_of,
    _extent_of_shape,
    _fill_scalar,
    const_slot_value,
)


def fill_scalar_slots(node: object, plan: object,
                      set_arg, name: str, slot: object,
                      source_array: "Optional[object]",
                      first_values: Tuple[object, ...],
                      created_by_name: dict,
                      instance: object) -> object:
    """Fill `slot` from the source `name` answers, then bind it at `index`.

    `set_arg` is the driver's own `clSetKernelArg` call with the handle and
    the scalar's width spelled; the slot stays on the binding (the caller's
    `scalar_order`), which is what keeps the carrier alive for the
    recording's lifetime. Returns the `source_array` the binding records.
    """
    if name in node.arg_consts:
        # A build-time scalar the call site passed directly
        # (`fill[(4,)](out, 2.0)`): baked with the recording. The value is
        # the CURRENT one (G-10): the recording happens at instantiation,
        # and a changed module constant answers the changed value -- a new
        # executor, keyed on the frozen signature this value feeds, one
        # more recording.
        _fill_scalar(slot, const_slot_value(node, name,
                                            node.arg_consts[name], plan))
    elif name in node.arg_members:
        # A receiver member (`self.factor` scalar, or an ndarray member's
        # SHAPE EXTENT): the scalar VALUE bakes into the recording (this
        # backend's frozen-argument executor; the decorator's cache key
        # carries the member values, see `_frozen_member_signature`), and
        # an extent derives from the first call's array -- the instance is
        # frozen with it.
        member_value: object = getattr(instance, node.arg_members[name])
        if isinstance(member_value, np.ndarray):
            _fill_scalar(slot, _extent_of(name, member_value))
        else:
            _fill_scalar(slot, member_value)
    elif source_array is not None and isinstance(source_array, tuple) \
            and source_array[0] == "created":
        # A shape/stride extent of a BODY CREATION: the plan's own frozen
        # shape (the buffer is the recording's, so its shape is a fact of
        # the plan, not of the call).
        created: object = created_by_name[source_array[1]]
        _fill_scalar(slot, _extent_of_shape(name, tuple(created.shape)))
    elif source_array is not None and isinstance(source_array, tuple) \
            and source_array[0] == "member":
        # A shape/stride extent of a receiver-member ARRAY (`self.table`
        # feeding the kernel's domain parameter): derived from the member's
        # array on the instance -- the same answer the CUDA executor's
        # per-call fill gives. The extent's device name (`_a_shape0`) is
        # not a kernel parameter, so the member-value branch above never
        # fires for it -- it fell through to the param branch and died on a
        # string index before the member-source case existed (G-18).
        member_array: object = getattr(instance, source_array[1])
        if isinstance(member_array, np.ndarray):
            _fill_scalar(slot, _extent_of(name, member_array))
        else:
            _fill_scalar(slot, member_array)
    elif source_array is None:
        # A body scalar: the graph parameter the call passed it as.
        _fill_scalar(slot, first_values[node.arg_params[name]])
    else:
        # A shape/stride extent: derived from its source array's first-call
        # shape (the plain launch path bakes the same derivation).
        array_value: object = first_values[source_array[1]]
        _fill_scalar(slot, _extent_of(name, array_value))
    set_arg(slot)
    return source_array
