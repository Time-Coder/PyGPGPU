# The device path of a `@graph` call, as a mixin `GraphKernel` composes.
#
# The executor cache (keyed like a kernel's, on the argument SIGNATURE), the
# backend selection the bare call and the bracket selectors read, and the
# plan build+audit. All of it reads the host object's own state through
# `self` -- the same shape the builder's mixins declare -- so the class-level
# annotations here name exactly what the real definitions carry. The warm-up
# that puts every node's kernel in its cache (and resolves the coverage
# facts each launch is checked against) is its own mixin, in `warmup.py`.
from __future__ import annotations

from types import FunctionType
from typing import Dict, List, Optional, Set, Tuple, cast

import numpy as np

from ..image import Image
from ..kernel.decorator.devices import DefaultDeviceEntries, _graph_target
from .audit import _member_touches_of, written_members_of, written_params_of
from .bindings import const_slot_value
from .plan import GraphPlan
from .scene_binding import is_scene as _scene_is
from .selection import (_graph_device_index, _opencl_flat_devices,
                        _opencl_graph_device_index, _signature_of,
                        _signature_of_frozen, _signature_of_instance)
from .warmup import _all_kernel_nodes, _array_param_set_of


def _member_names_of(plan: GraphPlan) -> "Set[str]":
    """Every receiver member one plan touches, by NAME.

    The union of the node-level member facts -- the struct attrs a method
    kernel packs, its `_self_<attr>` array parameters, its member-ARGUMENT
    names -- is what the audit's scalar/array split is computed over, and
    the caller resolves each name against the first call's instance.
    """
    names: Set[str] = set()
    for walked in _all_kernel_nodes(plan):
        names |= _member_touches_of(walked)
    return names


class _DevicePathMixin:
    """The executor cache, warm-up, backend selection and plan build.

    The host object's own state (the parameter list, the executor and
    plan caches, the receiver facts) is declared here as annotations; the
    composed class carries the real definitions and the MRO gives them to
    `self`.
    """

    _name: str
    _params: List[str]
    _receiver_name: Optional[str]
    _default_devices: Optional[DefaultDeviceEntries]
    _plan: Optional[GraphPlan]
    _array_flags: Optional[List[bool]]
    _scene_flags: Optional[List[bool]]
    _executors: Dict[str, object]
    _is_method: bool
    raw_func: FunctionType

    def _executor_for(self, bound: Tuple[object, ...], backend: str,
                      device: Optional[int], instance: object = None) -> object:
        """The per-(graph, backend, device, signature) executor, cached like a kernel.

        The cache key is the argument SIGNATURE -- dtypes and shapes, not
        values: a graph freezes device pointers and launch geometry, so a
        larger array or a new dtype is a different instantiation. Values may
        change freely (SetParams update them per call). A receiver-flow
        method graph adds its members' shapes: the executor binds
        graph-owned buffers sized by the first call's member arrays, so a
        differently-sized member is a different instantiation the same way a
        differently-sized parameter is.
        """
        # The plan is a fact of the graph (built once, cached): the key and
        # the executor construction both read it, and `_invoke` has usually
        # built it already.
        plan: GraphPlan = self._plan_for(bound, instance)
        receiver_signature: str = ""
        if instance is not None:
            receiver_signature = _signature_of_instance(instance)
        if backend == "opencl":
            # A frozen-arguments executor: without mutable dispatch the scalar
            # VALUES are baked into the recording, so the cache key carries
            # them (see _signature_of_frozen) -- and the receiver members a
            # call site passed, whose values bake the same way.
            key: str = (f"{backend}|{device}|{_signature_of_frozen(bound, backend)}"
                        f"{receiver_signature}"
                        f"{self._frozen_member_signature(plan, instance)}"
                        f"{self._frozen_const_signature(plan)}")
        else:
            key: str = (f"{backend}|{device}|{_signature_of(bound, backend)}"
                        f"{receiver_signature}")
        executor: object = self._executors.get(key)
        if executor is None:
            if backend not in ("cuda", "hip", "opencl", "metal"):
                raise NotImplementedError(
                    f"the graph driver binding for '{backend}' is not wired yet")
            # The context first: the device keys the warm-up compiles on and
            # the skip probe reads are the executor context's own device's,
            # so a compile cannot land on a different device than the launch.
            context: object = self._context_of(backend, device)
            if backend == "opencl":
                device_keys: List[str] = [chosen.name for chosen in context.devices]  # ty: ignore[unresolved-attribute]
            else:
                device_keys = [context.device.name]  # ty: ignore[unresolved-attribute]
            self._warm_kernels(plan, bound, backend, device_keys, instance)  # ty: ignore[unresolved-attribute]
            # A scene is never read back: its arrays are the traversal's input
            # (see `written_params_of`).
            written: set = written_params_of(plan, self._scene_param_set())
            # One import and one construction per branch: the executor and its
            # context are the branch's OWN classes (a shared scope would make
            # both names unions, and every cross pairing a type error). The
            # context is the branch's own Context -- the same object every
            # backend's `Devices` table answers -- spelled as the branch
            # declares it.
            if backend == "cuda":
                from ..cuda.oop.graph_exec import GraphExecCUDA
                from ..cuda.oop.context import Context as _CudaContext
                executor = GraphExecCUDA(plan, cast(_CudaContext, context),
                                         self._params, bound,
                                         written,
                                         self._array_param_set(), instance)
                executor.set_written_members(written_members_of(plan))
            elif backend == "hip":
                from ..hip.oop.graph_exec import GraphExecHIP
                from ..hip.oop.context import Context as _HipContext
                executor = GraphExecHIP(plan, cast(_HipContext, context),
                                        self._params, bound,
                                        written,
                                        self._array_param_set(), instance)
                executor.set_written_members(written_members_of(plan))
            elif backend == "metal":
                # No native graph API: the executor materializes the plan as
                # one command buffer per node on one queue, the submission
                # order standing in for the DAG's edges. A runtime `if` and
                # a method-kernel node refuse inside, with their reasons.
                from ..metal.oop.graph_exec import GraphExecMetal
                from ..metal.oop.context import Context as _MetalContext
                executor = GraphExecMetal(plan, cast(_MetalContext, context),
                                          self._params, bound,
                                          written_params_of(plan),
                                          self._array_param_set(), instance,
                                          written_members_of(plan))
            else:
                # The OpenCL executor probes the extension itself: a runtime
                # without cl_khr_command_buffer refuses here with its own
                # reason, the capability check the contract asks for.
                from ..opencl.oop.graph_exec import GraphExecOpenCL
                from ..opencl.oop.context import Context as _OpenCLContext
                executor = GraphExecOpenCL(plan, cast(_OpenCLContext, context),
                                           self._params, bound,
                                           written,
                                           self._array_param_set(), instance,
                                           written_members_of(plan))
            self._executors[key] = executor
        return executor

    def _array_param_set(self) -> set:
        """The graph parameter indexes that carry ARRAYS (from the first call's flags)."""
        return _array_param_set_of(self._array_flags)

    def _scene_param_set(self) -> set:
        """The graph parameter indexes that carry an ``rt.Scene`` (the first call's fact).

        A scene is the one object argument a node may take: the launch flattens it
        into the traversal's own device parameters, so the plan's node mapping still
        names it as ONE kernel parameter, and no node ever writes it.
        """
        return {index for index, flag in enumerate(self._scene_flags or []) if flag}

    @staticmethod
    def _vet_object_arguments(plan: GraphPlan, bound: Tuple[object, ...],
                              param_names: List[str]) -> None:
        """Refuse a node argument that would travel as a python object.

        A structure-like value becomes the same synthesized structure its
        plain-call twin gets: the compiled kernel declares a struct POINTER
        the plan's node mapping cannot bind (the plan carries arrays, build
        -time scalars, creations and receiver members -- not objects), and
        the launch would fail to match a compiled entry. The refusal runs at
        the plan's first build, on every backend the oracle included, and
        names the graph-parameter spelling that works.

        A scalar (python or numpy) and an array (numpy or gnp) are the two
        kinds every executor binds; anything else an object makes of the
        value is refused here. An ``rt.Scene`` is the one object allowed: a
        node kernel takes it as its traversal input, and the launch flattens
        it into the device parameters the compiled kernel declares
        (`graph/scene_binding.py`).
        """
        for node in _all_kernel_nodes(plan):
            for kernel_param, graph_index in node.arg_params.items():
                value: object = bound[graph_index]
                if isinstance(value, np.ndarray):
                    continue
                if isinstance(value, (bool, int, float, complex, np.generic)):
                    continue
                if _scene_is(value):
                    continue
                raise ValueError(
                    f"the graph parameter '{param_names[graph_index]}' feeds "
                    f"'{node.name}' as '{kernel_param}', and the call passed a "
                    f"{type(value).__name__}: a python object cannot be a node "
                    f"argument -- the compiled kernel would carry a struct "
                    f"pointer the plan's argument mapping does not bind. Pass "
                    f"the members as scalars or arrays instead")

    @staticmethod
    def _frozen_const_signature(plan: GraphPlan) -> str:
        """The constant VALUES a frozen-arguments executor bakes (G-10).

        OpenCL without mutable dispatch bakes every scalar into the
        recording, a module-constant argument among them -- so a changed
        constant is a different instantiation: the key carries the value
        the re-read answers THIS call, the same rule
        `_signature_of_frozen` applies to a call-site scalar, and the
        same answer costs one more recording.
        """
        parts: List[str] = []
        for node in _all_kernel_nodes(plan):
            for name, _expr in sorted(node.const_exprs.items()):
                value: object = const_slot_value(
                    node, name, node.arg_consts.get(name), plan)
                parts.append(f"{name}={value!r}")
        return "".join(parts)

    @staticmethod
    def _frozen_member_signature(plan: GraphPlan, instance: object) -> str:
        """The receiver-member VALUES a frozen-arguments executor bakes.

        OpenCL without mutable dispatch bakes every scalar into the
        recording, a receiver-member argument among them -- so a changed
        member is a different instantiation, the same rule
        `_signature_of_frozen` applies to a call-site scalar.
        """
        if instance is None:
            return ""
        names: Set[str] = set()
        for node in _all_kernel_nodes(plan):
            names.update(node.arg_members.values())
        if not names:
            return ""
        parts: List[str] = []
        for name in sorted(names):
            value: object = getattr(instance, name)
            if isinstance(value, np.ndarray):
                # An array member's buffer CONTENTS refresh per call -- the
                # dtype and shape are what the instantiation bakes (the
                # buffer's size), exactly what `_signature_of_instance`
                # records.
                parts.append(f"{name}={value.dtype.str}{value.shape}")
            else:
                parts.append(f"{name}={value!r}")
        return "|frozen-members:" + "|".join(parts)

    def _opencl_device_key(self, device: Optional[int]) -> str:
        """The device a graph's opencl selector resolved to (its cache-key name)."""
        devices: List[object] = _opencl_flat_devices()
        index: int = 0 if device is None else device
        device_obj: object = devices[index]
        return device_obj.name  # ty: ignore[unresolved-attribute]

    def _context_of(self, backend: str, device: Optional[int]) -> object:
        if backend == "cuda":
            from ..cuda.oop.devices import Devices
            devices: List[object] = list(Devices)
        elif backend == "hip":
            from ..hip.oop.devices import Devices
            devices = list(Devices)
        elif backend == "metal":
            from ..metal.oop.devices import Devices as _MetalDevices
            devices = list(_MetalDevices)
        else:
            # OpenCL: `device` indexes the flat cross-platform device list
            # (`list_devices` spells it that way), and a graph records on one
            # platform's runtime -- so the context is the selected device's
            # OWN platform's default. A bare selector (no index) walks the
            # devices in order and answers the first whose PLATFORM resolves
            # the command-buffer extension -- the probe the contract asks
            # for; a runtime without the extension refuses with the reason
            # the executor names when its entry points do not resolve.
            flat: List[object] = _opencl_flat_devices()
            if not flat:
                raise ValueError("no opencl device is available for a graph launch")
            index = _opencl_graph_device_index(0 if device is None else device)
            chosen: object = flat[index]
            return chosen.platform.default_context  # ty: ignore[unresolved-attribute]
        if not devices:
            raise ValueError(f"no {backend} device is available for a graph launch")
        index = 0 if device is None else device
        return devices[index].default_context  # ty: ignore[unresolved-attribute]

    def _plan_for(self, bound: Tuple[object, ...],
                  instance: object = None) -> GraphPlan:
        """Build and audit the plan once; the answer is static per graph."""
        if self._plan is None:
            for value in bound:
                if isinstance(value, Image):
                    raise ValueError(
                        f"an image argument cannot travel through a graph yet: "
                        f"'{self._name}' takes one")
            self._array_flags = [isinstance(value, np.ndarray) for value in bound]
            # Which parameters are scenes: never read back, and flattened per
            # node by the executors rather than bound as one value.
            self._scene_flags = [_scene_is(value) for value in bound]
            receiver_name: Optional[str] = None
            receiver_owner: Optional[object] = None
            if self._is_method and instance is not None:
                # The owner class is the receiver's own: an instance names
                # its type, a class names itself -- more direct than the
                # qualname trick (which cannot see a function-local class,
                # the shape every test-local graph spells) and always in
                # hand at the plan's first build.
                receiver_name = self._receiver_name
                receiver_owner = (instance if isinstance(instance, type)
                                  else type(instance))
            from .build import BodyBuilder
            builder: BodyBuilder = BodyBuilder(self.raw_func, self._params,
                                               receiver_name, receiver_owner,
                                               bound_values=bound,
                                               bound_instance=instance)
            plan: GraphPlan = builder.build()
            from .audit import audit
            # The receiver members whose value is an ndarray (the first
            # call's fact): an ARRAY member flows device-side through the
            # executor's per-member buffer, a SCALAR member lives inside
            # each kernel's packed struct -- the two take different audit
            # rules, and the member write-back round reads the fact too.
            array_members: Set[str] = set()
            if instance is not None:
                for member in _member_names_of(plan):
                    if isinstance(getattr(instance, member, None), np.ndarray):
                        array_members.add(member)
            audit(plan, self._array_flags, self._params, array_members)
            plan.reduce()
            # A python object ARGUMENT is a struct pointer the plan's node
            # mapping cannot bind: refused at the plan's first build, on every
            # backend the oracle included (its body would otherwise run the
            # spelling the device refuses).
            self._vet_object_arguments(plan, bound, self._params)
            self._plan = plan
            self._kernel_map = dict(builder.kernels)
            self._subgraph_map = dict(builder.subgraphs)
        return self._plan

    def _probe(self) -> "Tuple[str, Optional[int]]":
        """The bare call's backend: the kernel call's own selection walk.

        The walk (`devices._graph_target`) reads `config.default_device`,
        then this graph's own `@graph(default_device=...)` list, then the
        built-in probe order -- the same fallback chain a bracket-less
        KERNEL call walks, with one graph-side fact applied: a graph
        launches on cuda, hip or opencl only, so a metal entry is skipped
        and the walk goes on, and the interpreter is answered only when a
        list NAMES it (the no-silent-fallback policy: the oracle is serial,
        so it is never a silent default). The device half of a named entry
        resolves to the backend's own numbering (`_graph_device_index`).
        """
        backend: str
        device_sel: Optional[str]
        backend, device_sel = _graph_target(self._default_devices)
        if backend == "python":
            return "python", None
        return backend, _graph_device_index(backend, device_sel)
