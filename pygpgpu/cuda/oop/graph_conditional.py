# The runtime-conditional half of the CUDA graph executor: `if flag:`.
#
# The plan records one GraphConditional per runtime `if` (the bodies are
# body-local node lists); this module carries the device state of one
# (`_ConditionalBind`) and the mixin that materializes and updates it. The
# ABI is CUDA 12.4+'s: `cuGraphConditionalHandleCreate` makes the handle,
# `cuGraphAddNode` takes the `CUgraphNodeParams` whose conditional member
# spells handle/type/size, and CUDA hands the body graphs back through
# `phGraph_out` -- which the driver REPLACES with its own array during the
# call, so the bodies are read from the params struct afterwards. The
# condition VALUE has no host-side setter: a generated kernel
# (`cudaGraphSetConditional`) sits upstream of the node and carries it, so
# the branch the launches take is decided per call on the device. The class
# mixes into GraphExecCUDA, whose state (`_graph`, `_exec`, `_bindings`,
# `_array_buffers`, ...) the methods read through `self`; the shared shapes
# it needs come from `graph_base`, which is why there is no import cycle.
from __future__ import annotations

from ctypes import (POINTER, c_uint, c_ulonglong, c_void_p, byref, cast,
                    pointer)
from typing import Dict, List, Optional

from ..driver import CUDA
from ..driver.cutypes import CUcontext, CUgraph
from ..driver.cuinfo_sig_graph import CUDA_KERNEL_NODE_PARAMS, CUgraphNodeParams
from ...graph.plan import GraphConditional
from ...graph.bindings import (_extent_of, _extent_of_shape, _extent_source,
                               _fill_scalar, _scalar_slot)
from .cond_set import _cond_set_function
from .graph_base import (GraphBuffer, ReceiverState, _NodeBinding,
                         _dispatch_of)
from .graph_lowlevel import _add_conditional_node, _add_kernel_node


class _ConditionalBind:
    """One runtime `if`'s device state: handle, setter node, per-body bindings.

    The setter node is a KERNEL node carrying the generated
    `__pygpgpu_cond_set` function; its two parameters are the handle (by
    value, persistent holder -- the same dangling-pointer discipline every
    parameter array here obeys) and the per-call condition value. The
    conditional node itself needs NO per-call update: the handle and the
    body graphs are frozen, and the value flows through the setter.
    """

    def __init__(self, handle: object, value_slot: object, param_index: int,
                 setter_id: int, setter_params: object,
                 setter_holders: List[object], body_ids: List[Dict[int, int]],
                 bindings: "List[List[_NodeBinding]]") -> None:
        self.handle: object = handle
        self.value_slot: object = value_slot
        self.param_index: int = param_index
        self.setter_id: int = setter_id
        self.setter_params: object = setter_params
        self.setter_holders: List[object] = setter_holders
        self.body_ids: List[Dict[int, int]] = body_ids
        self.bindings: List[List[_NodeBinding]] = bindings
        # The nested body graphs CUDA handed back through `phGraph_out`;
        # alive for the graph's lifetime (the doc's own contract), together
        # with the params struct whose field carries the driver's array.
        self.body_graphs: List[int] = []
        self.body_graph_array: object = None


class _ConditionalGraphMixin:
    """The runtime-conditional materialization GraphExecCUDA composes."""

    def _add_conditional(self, node: GraphConditional,
                         id_by_index: Dict[int, int]) -> int:
        """Materialize one runtime `if`: setter node, handle, conditional node, bodies."""
        conditional_context: object = self.context
        handle: c_void_p = c_void_p()
        # flags = 0: the condition value is NOT re-defaulted at launch --
        # the setter node writes it before the conditional reads it, every
        # call, which is what makes the per-call condition honest.
        code: int = CUDA.cuGraphConditionalHandleCreate(
            byref(handle), CUgraph(self._graph),
            CUcontext(conditional_context.id.value),
            c_uint(0), c_uint(0))
        if code != 0:
            raise RuntimeError(
                f"cuGraphConditionalHandleCreate failed with {code}: conditional "
                f"graph nodes need CUDA 12.4 or newer")
        setter_function: object = _cond_set_function(self.context)

        setter_params: CUDA_KERNEL_NODE_PARAMS = CUDA_KERNEL_NODE_PARAMS()
        setter_params.func = setter_function
        setter_params.gridDimX = setter_params.gridDimY = setter_params.gridDimZ = 1
        setter_params.blockDimX = setter_params.blockDimY = setter_params.blockDimZ = 1
        setter_params.sharedMemBytes = 0
        setter_params.extra = None
        handle_holder: c_ulonglong = c_ulonglong(handle.value or 0)
        value_slot: c_uint = c_uint(0)
        setter_holders: List[object] = [pointer(handle_holder), pointer(value_slot)]
        setter_params.kernelParams = cast(
            (c_void_p * 2)(*[cast(h, c_void_p) for h in setter_holders]),
            POINTER(c_void_p))
        parent_ids: List[int] = [id_by_index[parent]
                                 for parent in sorted(node.parents)]
        setter_id: int = _add_kernel_node(self._graph, setter_params, parent_ids)

        param_index: int = self._param_names.index(node.condition_param)
        if param_index in self._array_params:
            raise ValueError(
                f"the runtime `if` reads '{node.condition_param}', which the call "
                f"supplies as an ARRAY: the condition is a scalar the setter node "
                f"carries per call (pass the value as a python int)")
        params: CUgraphNodeParams = CUgraphNodeParams()
        params.type = 13  # CU_GRAPH_NODE_TYPE_CONDITIONAL
        params.conditional.handle = c_void_p(handle.value)
        params.conditional.type = 0  # CU_GRAPH_COND_TYPE_IF
        params.conditional.size = len(node.bodies)
        # The array CUDA populates with the body graphs. The driver REPLACES
        # the pointer with its own CUDA-owned array during the node's
        # creation (the doc's "CUDA-owned" wording) -- the body graphs are
        # read from `params.conditional.phGraph_out` AFTER the call, not
        # from the array this field pointed at before it.
        body_graph_array = (CUgraph * len(node.bodies))()
        params.conditional.phGraph_out = cast(body_graph_array, POINTER(CUgraph))
        params.conditional.ctx = CUcontext(conditional_context.id.value)
        node_id: int = _add_conditional_node(self._graph, [setter_id], params)
        populated: List[int] = [
            int(params.conditional.phGraph_out[i] or 0)
            for i in range(len(node.bodies))]
        # Keep the params alive: the driver's array is valid for the
        # conditional node's lifetime, and the params struct is what carries
        # the pointer to it.
        self._conditional_params: List[object] = getattr(
            self, "_conditional_params", [])
        self._conditional_params.append(params)

        bind: _ConditionalBind = _ConditionalBind(
            handle=handle, value_slot=value_slot, param_index=param_index,
            setter_id=setter_id, setter_params=setter_params,
            setter_holders=setter_holders, body_ids=[], bindings=[])
        bind.body_graph_array = params
        for body_index, body in enumerate(node.bodies):
            body_graph: int = populated[body_index]
            body_ids: Dict[int, int] = {}
            body_bindings: List[_NodeBinding] = []
            for body_index_inner, body_node in enumerate(body):
                body_parents: List[int] = [body_ids[parent]
                                           for parent in sorted(body_node.parents)]
                body_binding: _NodeBinding = self._kernel_binding(
                    body_node, self._receiver_state_for(body_node))
                inner_id: int = _add_kernel_node(body_graph, body_binding.params,
                                                 body_parents)
                body_ids[body_index_inner] = inner_id
                body_bindings.append(body_binding)
            bind.body_ids.append(body_ids)
            bind.bindings.append(body_bindings)
            bind.body_graphs.append(body_graph)
        self._conditionals.append(bind)
        return node_id

    def _kernel_binding(self, node: object,
                        receiver: Optional[ReceiverState]) -> _NodeBinding:
        """One kernel node's binding: slots, holders and the params struct.

        Shared by the outer instantiation and the conditional bodies -- the
        only difference is WHICH graph the node lands in, which the caller
        spells when it adds the node. A METHOD-KERNEL node's receiver
        pointers (`self` and its `_self_<attr>` member arrays) bind to the
        graph-owned buffers the receiver state carries, whose contents the
        per-call launch refreshes from the instance.
        """
        binding: _NodeBinding = _NodeBinding()
        binding.receiver_state = receiver
        binding.member_order = []
        grid, block = _dispatch_of(node.work_sizes, node.kernel)
        device_kernel: object = node.device_kernel
        binding.params.func = device_kernel.id
        (binding.params.gridDimX, binding.params.gridDimY,
         binding.params.gridDimZ) = grid
        (binding.params.blockDimX, binding.params.blockDimY,
         binding.params.blockDimZ) = block
        self_param: str = getattr(node.kernel, "_self_param", "") or ""
        kernel_params: List[c_void_p] = []
        for name, arg_info in device_kernel.args.items():
            if not arg_info.is_ptr:
                slot: object = _scalar_slot(arg_info.base_type_str)
                source_array: Optional[object] = _extent_source(node, name)
                binding.scalar_order.append((name, slot, source_array))
                holder: object = pointer(slot)
                binding.pointers.append(holder)
                kernel_params.append(cast(holder, c_void_p))
            elif receiver is not None and name == self_param:
                # The receiver struct: the graph-owned buffer the per-call
                # launch packs the instance's members into.
                buffer: GraphBuffer = receiver.struct_buffer
                binding.array_order.append((name, buffer))
                holder: object = pointer(c_void_p(buffer.buffer.id.value))
                binding.array_pointers[name] = holder
                binding.pointers.append(holder)
                kernel_params.append(cast(holder, c_void_p))
            elif receiver is not None and name.startswith(f"_{self_param}_"):
                # An ndarray member (`_self_table`): its own graph-owned
                # buffer, refreshed per call from the instance's attribute.
                member: str = name[len(f"_{self_param}_"):]
                member_buffer: GraphBuffer = receiver.member_buffer(name)
                binding.array_order.append((name, member_buffer))
                binding.member_order.append((name, member))
                holder: object = pointer(c_void_p(member_buffer.buffer.id.value))
                binding.array_pointers[name] = holder
                binding.pointers.append(holder)
                kernel_params.append(cast(holder, c_void_p))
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
                buffer2: GraphBuffer = self._node_buffer(node, name)
                binding.array_order.append((name, buffer2))
                holder: object = pointer(c_void_p(buffer2.buffer.id.value))
                binding.array_pointers[name] = holder
                binding.pointers.append(holder)
                kernel_params.append(cast(holder, c_void_p))
        binding.param_array = (c_void_p * len(kernel_params))(*kernel_params)
        binding.params.kernelParams = cast(binding.param_array, POINTER(c_void_p))
        return binding

    def _conditional_ordinal(self, node: GraphConditional, index: int) -> int:
        """Which `_conditionals` entry one plan node answers (outer, in order)."""
        ordinal: int = 0
        for position, plan_node in enumerate(self.plan.nodes):
            if position == index:
                return ordinal
            if isinstance(plan_node, GraphConditional):
                ordinal += 1
        raise KeyError(f"the conditional at {index} carries no binding")

    def _update_conditional_bodies(self, node: GraphConditional, bind: object,
                                   values: List[object],
                                   uploaded: Dict[int, object],
                                   instance: object = None) -> None:
        """One conditional's bodies: fill slots, upload, SetParams on nested nodes.

        The nested node handles belong to the graph the exec was instantiated
        from, which is what makes `cuGraphExecKernelNodeSetParams_v2` accept
        them -- the same per-call update the outer nodes take. A
        receiver-member scalar (`self.factor`) fills from the call's
        instance, exactly like an outer node's.
        """
        for body_index, body in enumerate(node.bodies):
            body_binding: _NodeBinding
            for node_position, body_node in enumerate(body):
                body_binding = bind.bindings[body_index][node_position]
                kernel_params: List[c_void_p] = []
                for name, slot, source_array in body_binding.scalar_order:
                    if name in body_node.arg_consts:
                        _fill_scalar(slot, body_node.arg_consts[name])
                    elif name in body_node.arg_members:
                        _fill_scalar(slot,
                                     getattr(instance,
                                             body_node.arg_members[name]))
                    elif isinstance(source_array, tuple) and source_array[0] == "member":
                        _fill_scalar(
                            slot,
                            _extent_of(name,
                                       getattr(instance, source_array[1])))
                    elif source_array is None:
                        _fill_scalar(slot, values[body_node.arg_params[name]])
                    elif isinstance(source_array, tuple) and source_array[0] == "created":
                        created: object = self._created_by_name[source_array[1]]
                        _fill_scalar(
                            slot,
                            _extent_of_shape(name, tuple(created.shape)))  # ty: ignore[unresolved-attribute]
                    else:
                        array_value: object = values[source_array[1]]
                        _fill_scalar(slot, _extent_of(name, array_value))
                for slot_position, (_name, _slot, _source) in \
                        enumerate(body_binding.scalar_order):
                    kernel_params.append(
                        cast(body_binding.pointers[slot_position], c_void_p))
                array_base: int = len(body_binding.scalar_order)
                for slot_position, (name, buffer) in \
                        enumerate(body_binding.array_order):
                    created_name: Optional[str] = body_node.arg_created.get(name)
                    if created_name is not None:
                        kernel_params.append(
                            cast(body_binding.pointers[array_base + slot_position],
                                 c_void_p))
                        continue
                    if name in body_node.arg_members:
                        # A receiver-member ARRAY argument: refreshed by the
                        # receiver round, read-only through the graph.
                        kernel_params.append(
                            cast(body_binding.pointers[array_base + slot_position],
                                 c_void_p))
                        continue
                    graph_index: int = body_node.arg_params[name]
                    value: object = values[graph_index]
                    if graph_index not in uploaded:
                        self._upload(body_binding.array_pointers[name],
                                     value, graph_index)
                        uploaded[graph_index] = value
                    kernel_params.append(
                        cast(body_binding.pointers[array_base + slot_position],
                             c_void_p))
                body_binding.param_array = \
                    (c_void_p * len(kernel_params))(*kernel_params)
                body_binding.params.kernelParams = cast(
                    body_binding.param_array, POINTER(c_void_p))
                CUDA.cuGraphExecKernelNodeSetParams_v2(
                    self._exec, bind.body_ids[body_index][node_position],
                    pointer(body_binding.params))
