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
from typing import Dict, List, Optional, Tuple, cast

import numpy as np

from ..image import Image
from ..kernel import PyKernel
from .audit import written_params_of
from .plan import GraphConditional, GraphPlan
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
        receiver_signature: str = ""
        if instance is not None:
            receiver_signature = _signature_of_instance(instance)
        if backend == "opencl":
            # A frozen-arguments executor: without mutable dispatch the scalar
            # VALUES are baked into the recording, so the cache key carries
            # them (see _signature_of_frozen).
            key: str = f"{backend}|{device}|{_signature_of_frozen(bound)}{receiver_signature}"
        else:
            key: str = f"{backend}|{device}|{_signature_of(bound)}{receiver_signature}"
        executor: object = self._executors.get(key)
        if executor is None:
            if backend not in ("cuda", "hip", "opencl"):
                raise NotImplementedError(
                    f"the graph driver binding for '{backend}' is not wired yet")
            plan: GraphPlan = self._plan_for(bound, instance)
            self._warm_kernels(plan, bound, backend, device, instance)
            context: object = self._context_of(backend, device)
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
                      backend: str, device: Optional[int],
                      instance: object = None) -> None:
        """Compile every node's kernel with one real bracketed launch.

        A graph node needs the device handle (`CUfunction`) and the parsed
        argument layout, and only a real launch puts both in the kernel's
        cache. The warm-up runs the kernel with the graph's own arguments and
        the node's bracket -- the launch the graph would run anyway, paid once
        at instantiation; the graph's first call overwrites whatever the
        warm-up wrote.
        """
        array_params: set = self._array_param_set()
        devices: List[object] = []
        opencl_index: Optional[int] = None
        if backend == "opencl":
            devices = _opencl_flat_devices()
            # The same device `_context_of` resolves: a bare selector walks
            # from the given index until a platform carries the extension.
            opencl_index = _opencl_graph_device_index(0 if device is None
                                                      else device)
        for node in self._all_kernel_nodes(plan):
            kernel: PyKernel = node.kernel  # ty: ignore[unresolved-attribute]
            if _has_compiled_kernel(kernel, node, array_params, backend):
                continue
            # The node's own positional arguments, in the kernel's declaration
            # order: a mapped graph parameter takes the call's value, a
            # build-time scalar the plan snapshotted, an omitted scalar its
            # default (an array default was refused at build). The warm-up is
            # a real launch of the node, so it must carry every argument the
            # node's own call carries. A method kernel's receiver param is
            # absent from that list (the binder skipped it); the INSTANCE
            # supplies it instead -- the same first call's receiver the
            # executor's buffers are sized from.
            signature_parameters = inspect.signature(kernel.raw_func).parameters
            values: List[object] = []
            for name in _positional_params(kernel.raw_func):
                if name == kernel._self_param:  # ty: ignore[unresolved-attribute]
                    continue
                if name in node.arg_params:  # ty: ignore[unresolved-attribute]
                    values.append(bound[node.arg_params[name]])  # ty: ignore[unresolved-attribute]
                elif name in node.arg_created:  # ty: ignore[unresolved-attribute]
                    # A body creation: a fresh numpy array of the plan's
                    # frozen shape, exactly what the node's real launch
                    # would carry (the device buffer the executor binds is
                    # the same size).
                    created: object = self._created_by_name(plan, node.arg_created[name])  # ty: ignore[unresolved-attribute]
                    values.append(np.zeros(created.shape,  # ty: ignore[unresolved-attribute]
                                           dtype=created.dtype))  # ty: ignore[unresolved-attribute]
                elif name in node.arg_consts:  # ty: ignore[unresolved-attribute]
                    values.append(node.arg_consts[name])  # ty: ignore[unresolved-attribute]
                else:
                    values.append(signature_parameters[name].default)
            warm_instance: object = instance if getattr(kernel, "_is_method", False) \
                else None
            if backend == "opencl":
                # The device must travel as the device selector (the kernel
                # launch machinery splits `backend_sel` from `device_sel`):
                # the warm-up is what puts the compiled kernel in the cache
                # under the right `opencl|<device>|` key, so its device and
                # the executor's must be the same one.
                device_obj: object = devices[opencl_index or 0]
                device_sel: str = device_obj.name  # ty: ignore[unresolved-attribute]
                kernel._invoke(warm_instance, tuple(values), backend, device_sel,
                               None, None)
                continue
            kernel._invoke(warm_instance, tuple(values), backend, None,
                           None, None)

    def _array_param_set(self) -> set:
        """The graph parameter indexes that carry ARRAYS (from the first call's flags)."""
        flags: List[bool] = self._array_flags or []
        return set(index for index, flag in enumerate(flags) if flag)

    @staticmethod
    def _all_kernel_nodes(plan: GraphPlan) -> "List[object]":
        """Every kernel node the plan carries, outer and conditional bodies.

        A branch may run on any call, so its nodes warm, bind and read back
        exactly like the outer ones -- the executor walks the same lists.
        """
        nodes: List[object] = []
        for node in plan.nodes:
            if isinstance(node, GraphConditional):
                for body in node.bodies:
                    nodes.extend(body)
            else:
                nodes.append(node)
        return nodes

    @staticmethod
    def _created_by_name(plan: GraphPlan, name: str) -> object:
        """The plan's CreatedBuffer one body creation name answers."""
        for created in plan.created:
            if created.name == name:
                return created
        raise KeyError(f"the plan carries no creation named '{name}'")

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
