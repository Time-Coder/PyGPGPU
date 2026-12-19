# One graph node's per-call parameter update, shared by the CUDA executor's
# own launch and the conditional bodies' update.
#
# The two walks were the same code spelled twice (the scalar fill, the
# array upload decision and the pointer-array rebuild); extracting the one
# walk keeps them from drifting, and the launch's per-call section fits the
# line ceiling with it. A `_NodeBinding`'s slots and pointer holders are
# executor state -- the caller holds `_launch_lock` across the whole update
# (the G-06 serialization), and this module reads and writes that state
# under it.
from __future__ import annotations

from ctypes import c_void_p, cast, POINTER
from typing import Dict, List

from ...graph.bindings import _extent_of, _extent_of_shape, _fill_scalar, const_slot_value
from ...graph.plan import GraphNode
from .graph_base import _NodeBinding
from .graph_gnp import _GraphGnpMixin


def _fill_node_params(executor: "_GraphGnpMixin", binding: _NodeBinding,
                      node: GraphNode, values: List[object],
                      instance: object, uploaded: Dict[int, object]) -> None:
    """Fill one node's slots, upload its arrays, rebuild its pointer array.

    The slot CONTENTS fill by source, in the order `scalar_order` then
    `array_order` spell: a build-time scalar from the plan's snapshot, a
    receiver member from THIS call's instance, a shape/stride extent from
    its source array; then the arrays -- a body creation and a receiver
    pointer carry no upload, and a graph parameter uploads once per
    parameter per call (a gnp array through its OWN binding, which
    re-points every node slot that names it). The parameter ARRAY is the
    holders themselves, in DEVICE parameter order -- the order `pointers`
    was built in (`args.items()`); the old walk concatenated a
    scalar-prefix loop and an array loop and enumerated the same list by
    accident, and naming the holders directly says what the order is.
    """
    for name, slot, source_array in binding.scalar_order:
        # A body scalar comes from the caller -- or from the plan's own
        # snapshot, when the call site passed a build-time scalar
        # (`fill[(4,)](out, 2.0)`); a shape/stride extent the translator
        # derived comes from its SOURCE ARRAY's shape (a graph parameter's
        # value, or the plan's own frozen shape when the array is a body
        # creation).
        if name in node.arg_consts:
            _fill_scalar(slot, const_slot_value(node, name, node.arg_consts[name],
                                                executor.plan))
        elif name in node.arg_members:
            # A receiver member (`self.factor`): the call's own instance,
            # read fresh per launch -- the same value the struct pack and
            # the oracle read.
            _fill_scalar(slot, getattr(instance, node.arg_members[name]))
        elif isinstance(source_array, tuple) and source_array[0] == "scene":
            # A scene-derived scalar: the node's scene, flattened THIS call.
            _fill_scalar(slot, executor._scene_scalar(
                node, name, source_array[1], values, instance))  # ty: ignore[unresolved-attribute]
        elif isinstance(source_array, tuple) and source_array[0] == "member":
            # A shape/stride extent of a receiver-member ARRAY: from the
            # call's instance, the same derivation the plain path bakes
            # from the caller's array.
            _fill_scalar(slot,
                         _extent_of(name,
                                    getattr(instance, source_array[1])))
        elif source_array is None:
            _fill_scalar(slot, values[node.arg_params[name]])
        elif isinstance(source_array, tuple) and source_array[0] == "created":
            created: object = executor._created_by_name[source_array[1]]
            _fill_scalar(slot,
                         _extent_of_shape(name,
                                          tuple(created.shape)))
        else:
            array_value: object = values[source_array[1]]
            _fill_scalar(slot, _extent_of(name, array_value))
    self_param: str = getattr(node.kernel, "_self_param", "") or ""
    for name, buffer in binding.array_order:
        if name in binding.scene_names:
            # A scene-derived pointer: uploaded below, from the flattening.
            continue
        created_name: object = node.arg_created.get(name)
        if created_name is not None:
            # A body creation: its buffer is the executor's own, no upload
            # and no read-back -- the caller never sees it.
            continue
        if binding.receiver_state is not None \
                and (name == self_param
                     or name.startswith(f"_{self_param}_")):
            # A receiver pointer (the struct, or a member array): the
            # receiver round refreshed its contents from this call's
            # instance -- no upload here, and the caller never sees the
            # bytes (members are read-only through a graph).
            continue
        if name in node.arg_members:
            # A receiver-member ARRAY argument: its graph-owned buffer is
            # bound and refreshed by the receiver round above -- no upload,
            # no read-back (read-only through a graph; a kernel writing
            # through it refused at build).
            continue
        graph_index: int = node.arg_params[name]
        value: object = values[graph_index]
        if graph_index not in uploaded:
            executor._upload(binding.array_pointers[name],
                             value, graph_index)
            uploaded[graph_index] = value
        elif graph_index in executor._gnp_bindings:
            # The upload ran once (the array's own binding), but EVERY node
            # binding this parameter must name that buffer -- a second
            # node's slot still holds the executor's own address, and its
            # kernel would read the graph buffer the upload skipped.
            executor._repoint_gnp(binding, name, graph_index)
        for name, scene_param, graph_index in binding.scene_order:
            executor._upload_scene(binding.array_pointers[name], node, name,
                                   scene_param, graph_index, values, instance)  # ty: ignore[unresolved-attribute]
    kernel_params: List[c_void_p] = [cast(holder, c_void_p)
                                     for holder in binding.pointers]
    binding.param_array = (c_void_p * len(kernel_params))(*kernel_params)
    binding.params.kernelParams = cast(
        binding.param_array, POINTER(c_void_p))
