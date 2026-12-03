# The device path of a `@graph` call, as a mixin `GraphKernel` composes.
#
# The executor cache (keyed like a kernel's, on the argument SIGNATURE), the
# warm-up that puts every node's kernel in its cache, the backend selection
# the bare call and the bracket selectors read, and the plan build+audit.
# All of it reads the host object's own state through `self` -- the same
# shape the builder's mixins declare -- so the class-level annotations here
# name exactly what the real definitions carry.
from __future__ import annotations

import inspect
from types import FunctionType
from typing import Dict, List, Optional, Set, Tuple, cast

import numpy as np

from ..image import Image
from ..kernel import PyKernel
from .audit import param_io, written_params_of
from .bindings import const_slot_value, _member_arrays_of, _matching_cache_entry, _node_arg_dtypes
from .coverage import _node_coverage
from .plan import CreatedBuffer, GraphConditional, GraphNode, GraphPlan
from .selection import (_has_compiled_kernel, _opencl_flat_devices,
                        _opencl_graph_device_index, _signature_of,
                        _signature_of_frozen, _signature_of_instance)
from .vet import _positional_params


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
    _plan: Optional[GraphPlan]
    _array_flags: Optional[List[bool]]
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
            key: str = (f"{backend}|{device}|{_signature_of_frozen(bound)}"
                        f"{receiver_signature}"
                        f"{self._frozen_member_signature(plan, instance)}"
                        f"{self._frozen_const_signature(plan)}")
        else:
            key: str = f"{backend}|{device}|{_signature_of(bound)}{receiver_signature}"
        executor: object = self._executors.get(key)
        if executor is None:
            if backend not in ("cuda", "hip", "opencl"):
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
            self._warm_kernels(plan, bound, backend, device_keys, instance)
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
                                         written_params_of(plan),
                                         self._array_param_set(), instance)
            elif backend == "hip":
                from ..hip.oop.graph_exec import GraphExecHIP
                from ..hip.oop.context import Context as _HipContext
                executor = GraphExecHIP(plan, cast(_HipContext, context),
                                        self._params, bound,
                                        written_params_of(plan),
                                        self._array_param_set(), instance)
            else:
                # The OpenCL executor probes the extension itself: a runtime
                # without cl_khr_command_buffer refuses here with its own
                # reason, the capability check the contract asks for.
                from ..opencl.oop.graph_exec import GraphExecOpenCL
                from ..opencl.oop.context import Context as _OpenCLContext
                executor = GraphExecOpenCL(plan, cast(_OpenCLContext, context),
                                           self._params, bound,
                                           written_params_of(plan),
                                           self._array_param_set(), instance)
            self._executors[key] = executor
        return executor

    def _warm_kernels(self, plan: GraphPlan, bound: Tuple[object, ...],
                      backend: str, device_keys: List[str],
                      instance: object = None) -> None:
        """Compile every node's kernel WITHOUT executing it.

        A graph node needs the device handle (`CUfunction`) and the parsed
        argument layout in its kernel's cache, and only the kernel's own
        compile puts both there. The warm-up therefore runs the kernel's
        PREPARE phase only -- the backend/device resolution, the argument
        typing and the compile -- and never the launch: the old warm-up ran
        each node's kernel for real on the caller's own arrays, so the
        graph's first call answered every kernel's effect twice (the
        reference's G-01), and an unsupported node kernel managed one real
        run before its error surfaced (G-07). The prepare phase's only host
        work is the host-region discovery run, which executes on isolated
        copies, and the created-value evaluation, which builds new arrays --
        neither touches the caller's data.

        The device keys name the devices the executor resolves its context
        from, so a kernel is compiled on the device the graph launches it
        on, and the skip probe (`_has_compiled_kernel`) reads the same
        keys -- a compile for another device of the backend does not satisfy
        this node.
        """
        array_params: set = self._array_param_set()
        for node in self._all_kernel_nodes(plan):
            kernel: PyKernel = node.kernel
            member_arrays: set = _member_arrays_of(node, instance)
            created_by_name: Dict[str, object] = {
                created.name: created for created in plan.created}
            expected_dtypes: Dict[str, np.dtype] = _node_arg_dtypes(
                node, bound, instance, created_by_name)
            if _has_compiled_kernel(kernel, node, array_params, backend,
                                    member_arrays, device_keys,
                                    expected_dtypes):
                continue
            # The node's own positional arguments, in the kernel's declaration
            # order: a mapped graph parameter takes the call's value, a
            # build-time scalar the plan snapshotted, an omitted scalar its
            # default (an array default was refused at build). The values are
            # what the TYPES are read from -- nothing is launched -- so the
            # caller's arrays pass unchanged. A method kernel's receiver
            # param is absent from that list (the binder skipped it); the
            # INSTANCE supplies it instead -- the same first call's receiver
            # the executor's buffers are sized from.
            signature_parameters = inspect.signature(kernel.raw_func).parameters
            values: List[object] = []
            for name in _positional_params(kernel.raw_func):
                if name == kernel._self_param:
                    continue
                if name in node.arg_params:
                    values.append(bound[node.arg_params[name]])
                elif name in node.arg_members:
                    # A receiver member (`self.factor`): the same value the
                    # per-call fill reads -- the instance's, at this first
                    # call.
                    values.append(getattr(instance, node.arg_members[name]))
                elif name in node.arg_created:
                    # A body creation: a fresh numpy array of the plan's
                    # frozen shape, whose dtype is the one the node's
                    # signature carries.
                    created: CreatedBuffer = self._created_by_name(
                        plan, node.arg_created[name])
                    values.append(np.zeros(created.shape, dtype=created.dtype))
                elif name in node.arg_consts:
                    values.append(node.arg_consts[name])
                else:
                    values.append(signature_parameters[name].default)
            warm_instance: object = instance if getattr(kernel, "_is_method", False) \
                else None
            # One prepare, no launch: `plan.entry` lands in the kernel's
            # `_cache` at the end of the prepare phase (`_prepare_launch`),
            # which is the fact `_has_compiled_kernel` and the executor's
            # `_device_kernel` both read. The device key selects the device
            # the graph launches on (the same `_resolve_device` call the
            # real launch path makes).
            from ..kernel.decorator.launch_plan import LaunchPlan  # noqa: PLC0415 (import cycle)
            warm_plan: object = LaunchPlan()
            device_sel: str = device_keys[0]
            kernel._prepare_launch(warm_plan, warm_instance, tuple(values),
                                   backend, device_sel, None, None, "call")
            # The warm values travel with the node: a body creation's extent
            # reads the fresh array the warm-up built (its shape IS the
            # plan's frozen shape), which the domain derivation resolves by
            # device parameter name.
            node._warm_values = {
                name: value for name, value
                in zip(_positional_params(kernel.raw_func), values)
                if name != kernel._self_param}
            # The coverage facts the entry records (its launch dimensions and
            # the parameter-name table): the per-call invoke re-runs the
            # check with them, because a counted domain reads the call's own
            # n and only the VALUE decides the comparison.
            entry: object = _matching_cache_entry(
                kernel, node, array_params, member_arrays, device_keys,
                expected_dtypes)
            if entry is not None:
                node._coverage_dims = entry[2]
                node._coverage_param_names = entry[8].get("param_names") or {}
                node._coverage_member_names = list(
                    entry[8].get("work_size_members") or [])
        # The coverage check runs for EVERY node, skip or warm: a bracket
        # smaller than the loop's domain leaves part of the domain unwritten,
        # which the plain launch refuses with its own check -- the same rule,
        # resolved from the compiled entry's launch dimensions and the first
        # call's values. `_coverage_dims` stays None for a node whose kernel
        # has no launch dimensions (a gid-style body states its domain with
        # the bracket alone).
        for node in self._all_kernel_nodes(plan):
            if node._coverage_dims is None:
                continue
            _node_coverage(node, node._coverage_dims,
                           node._coverage_param_names,
                           node._coverage_member_names,
                           bound, instance)

    def _array_param_set(self) -> set:
        """The graph parameter indexes that carry ARRAYS (from the first call's flags)."""
        flags: List[bool] = self._array_flags or []
        return set(index for index, flag in enumerate(flags) if flag)

    @staticmethod
    def _all_kernel_nodes(plan: GraphPlan) -> "List[GraphNode]":
        """Every kernel node the plan carries, outer and conditional bodies.

        A branch may run on any call, so its nodes warm, bind and read back
        exactly like the outer ones -- the executor walks the same lists.
        """
        nodes: List[GraphNode] = []
        for node in plan.nodes:
            if isinstance(node, GraphConditional):
                for body in node.bodies:
                    nodes.extend(body)
            else:
                nodes.append(node)
        return nodes

    @staticmethod
    def _created_by_name(plan: GraphPlan, name: str) -> CreatedBuffer:
        """The plan's CreatedBuffer one body creation name answers."""
        for created in plan.created:
            if created.name == name:
                return created
        raise KeyError(f"the plan carries no creation named '{name}'")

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
        value is refused here.
        """
        for node in _DevicePathMixin._all_kernel_nodes(plan):
            for kernel_param, graph_index in node.arg_params.items():
                value: object = bound[graph_index]
                if isinstance(value, np.ndarray):
                    continue
                if isinstance(value, (bool, int, float, complex, np.generic)):
                    continue
                raise ValueError(
                    f"the graph parameter '{param_names[graph_index]}' feeds "
                    f"'{node.name}' as '{kernel_param}', and the call passed a "
                    f"{type(value).__name__}: a python object cannot be a node "
                    f"argument -- the compiled kernel would carry a struct "
                    f"pointer the plan's argument mapping does not bind. Pass "
                    f"the members as scalars or arrays instead")

    @staticmethod
    def _vet_member_arguments(plan: GraphPlan, instance: object) -> None:
        """Refuse a kernel that WRITES through a receiver-member argument.

        A member argument is read-only through a graph: the executor binds
        the graph's OWN buffer (refreshed from the instance per launch), so
        a write through it would be invisible to the caller's array and
        overwritten by the next call's refresh -- the same silence the
        method-kernel member-write refusal exists for. The routes that work
        are the graph parameter (the caller's own object, written in place)
        and a method kernel's `_self_<attr>` body reads. Runs at the plan's
        first build, with the first call's instance -- on every backend, the
        oracle included, so both agree on what the body means.
        """
        if instance is None:
            return
        for node in _DevicePathMixin._all_kernel_nodes(plan):
            for kernel_param, member in node.arg_members.items():
                if not isinstance(getattr(instance, member, None), np.ndarray):
                    continue
                _reads: Set[str]
                writes: Set[str]
                _reads, writes = param_io(node.kernel)
                if kernel_param in writes:
                    raise ValueError(
                        f"'{node.name}' writes through receiver member "
                        f"'{member}' (as '{kernel_param}'): a member argument "
                        f"is read-only through a graph -- the buffer is the "
                        f"graph's own, and a write would never reach the "
                        f"caller's array. Carry the product in a graph "
                        f"parameter")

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
        for node in _DevicePathMixin._all_kernel_nodes(plan):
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
        for node in _DevicePathMixin._all_kernel_nodes(plan):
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
                                               receiver_name, receiver_owner)
            plan: GraphPlan = builder.build()
            from .audit import audit
            audit(plan, self._array_flags, self._params)
            plan.reduce()
            # A python object ARGUMENT is a struct pointer the plan's node
            # mapping cannot bind: refused at the plan's first build, on every
            # backend the oracle included (its body would otherwise run the
            # spelling the device refuses).
            self._vet_object_arguments(plan, bound, self._params)
            # A receiver-member argument (`self.factor` feeding a scalar
            # parameter) is a SCALAR fact: an ndarray member is a data flow
            # no edge declares. The first call's instance is in hand here --
            # the same first-call fact the owner class is -- and the refusal
            # runs on EVERY backend, the oracle included (its body would
            # otherwise run the spelling the device refuses).
            self._vet_member_arguments(plan, instance)
            self._plan = plan
            self._kernel_map = dict(builder.kernels)
        return self._plan

    def _probe(self) -> "Tuple[str, Optional[int]]":
        """The bare call's backend: the first cuda/hip/opencl-graph device the probe finds."""
        from ..kernel.decorator.devices import list_devices
        for selector in list_devices():
            backend: str
            _, _, suffix = selector.partition(":")
            if selector.startswith("cuda:"):
                backend = "cuda"
            elif selector.startswith("hip:"):
                backend = "hip"
            elif selector.startswith("opencl:"):
                # The suffix indexes the FLAT device list across platforms
                # (`list_devices` spells it that way); a graph records on one
                # platform's runtime, so the probe answers the first device
                # whose PLATFORM resolves the extension. The executor's own
                # probe is the honest check -- a platform without
                # cl_khr_command_buffer is skipped here, and a runtime that
                # exports the symbol but no device carries is the platform
                # that answers.
                try:
                    return "opencl", _opencl_graph_device_index(int(suffix))
                except (ValueError, IndexError):
                    continue
            else:
                continue  # metal has no graph API
            try:
                return backend, int(suffix)
            except ValueError:
                continue
        raise ValueError(
            "graphs run on cuda, hip or opencl (the cl_khr_command_buffer "
            "extension), and no device of any of them is available; select "
            "'python' for the serial interpreter run")
