# The @graph decorator and the object it produces.
#
# A graph body is a fixed DAG of kernel launches, spelled in ordinary python:
# bare calls chain (the spine, python's own order), `fa = k.launch(...)` starts
# a parallel limb, `fa.wait()` / `fa.result()` declare a persistent dependence,
# `with fa, fb:` a scoped one, and a literal `for` unrolls. The body is never
# translated and never executed at build time -- the builder walks it once
# (refusing or recording), and the python backend runs it as written, where the
# tokens are real futures and the waits are real blocking joins.
from __future__ import annotations

import inspect
from types import CodeType, FunctionType
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING, cast

import numpy as np

from ..futures import Future
from ..image import Image
from ..kernel import PyKernel
from ..kernel.decorator.binding import _bind_arguments
from ..kernel.decorator.devices import list_devices
from .audit import audit, written_params_of
from .build import BodyBuilder
from .call_forms import _BoundGraphMethod, _GraphCall
from .plan import GraphConditional, GraphPlan
from .python_path import compile_body, launch_body, run_body
from .selection import (_has_compiled_kernel, _opencl_flat_devices,
                        _opencl_graph_device_index, _signature_of,
                        _signature_of_frozen)
from .vet import _positional_params


def graph(func: FunctionType) -> GraphKernel:
    """Decorate a function whose body is a fixed DAG of kernel launches.

    Inside the body: bare calls chain in python's order (each also waits for
    everything declared before it, so a plain sequential body is a linear
    chain); `fa = kernel.launch(...)` starts a parallel limb and binds a token;
    `fa.wait()` / `fa.result()` make every following launch depend on `fa`;
    `with fa, fb:` scopes that dependence to the block; a literal `for`
    unrolls; a build-time-decidable `if` folds. The plan is built and audited
    once -- the audit refuses a graph whose declared edges miss an ordering
    its arrays require.
    """
    return GraphKernel(func)

if TYPE_CHECKING:
    from ..cuda.oop.graph_exec import GraphExecCUDA


# The OpenCL graph-device helper: the flat cross-platform device list in
# `list_devices`' order, and the first device whose PLATFORM resolves the
# cl_khr_command_buffer extension, live in `selection.py` beside the bracket
# resolution and the executor-cache signatures.

class GraphKernel:
    """A @graph function: the plan is built and audited once, then reused.

    `pipeline(...)` runs it; `pipeline.launch(...)` answers a
    :class:`pygpgpu.futures.Future`; `pipeline["cuda"]` / `pipeline["hip"]`
    select the backend a device launch needs (with an optional `:N` device
    index), and `pipeline["python"]` runs the body serially on the interpreter
    -- the oracle every other backend must agree with.
    """

    def __init__(self, func: FunctionType) -> None:
        import inspect

        # The receiver spellings a method graph may carry: the decorator
        # unwraps `@classmethod`/`@staticmethod` in either order (the
        # classmethod's wrapper proves the receiver is the class, a plain
        # `def f(self, ...)` body spells it), and marks the method so the
        # descriptor protocol below knows to bind. A method GRAPH is binding
        # syntax only: the receiver never enters the plan (its body calls
        # module-level kernels with graph parameters, which is what a graph
        # node is), so binding is what `__get__` answers.
        self._is_classmethod: bool = False
        self._is_method: bool = False
        if isinstance(func, classmethod):
            func = func.__func__  # ty: ignore[unresolved-attribute]
            self._is_classmethod = True
            self._is_method = True
        elif isinstance(func, staticmethod):
            func = func.__func__  # ty: ignore[unresolved-attribute]
        else:
            arg_names: List[str] = list(
                func.__code__.co_varnames[:func.__code__.co_argcount])
            self._is_method = bool(arg_names and arg_names[0] in ("self", "cls"))

        parameters: object = inspect.signature(func).parameters
        positional: List[str] = [name for name, parameter in parameters.items()
                                 if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                                       inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        if self._is_method:
            # The receiver never enters the plan: strip it from the graph's
            # own parameter list, the same strip a bound kernel method does.
            positional = positional[1:]
        for name in positional:
            if parameters[name].kind is inspect.Parameter.KEYWORD_ONLY:
                raise ValueError(
                    f"@graph '{func.__name__}' takes positional parameters only: "
                    f"the plan maps the body's arguments onto them by position")
        self.raw_func: FunctionType = func
        self._name: str = func.__name__
        self._params: List[str] = positional
        self._plan: Optional[GraphPlan] = None
        self._array_flags: Optional[List[bool]] = None
        self._kernel_map: Dict[str, PyKernel] = {}
        self._body_code_obj: Optional[CodeType] = None
        self._executors: Dict[str, object] = {}

    def __repr__(self) -> str:
        return f"GraphKernel({self._name})"

    def __get__(self, obj: object, objtype: Optional[type] = None) -> object:
        """Descriptor protocol: an instance access binds, a class access answers self.

        A classmethod graph binds the CLASS (through the `@classmethod`
        wrapper's `__get__(None, Kls)` when that spelling is outermost, or
        directly here when the graph is the outermost decorator); an instance
        method graph binds the instance; everything else answers self, so
        class access and re-access on an already-bound form keep working.
        """
        if self._is_classmethod:
            receiver: object = (objtype if objtype is not None
                                else (obj if isinstance(obj, type)
                                      else type(obj)))
            return _BoundGraphMethod(self, receiver)
        if obj is None or not self._is_method:
            return self
        return _BoundGraphMethod(self, obj)

    def __getitem__(self, item: object) -> "_GraphCall":
        return _GraphCall(self, item)

    def __call__(self, *args: object, **kwargs: object) -> object:
        backend, device = self._probe()
        args, kwargs = self._strip_receiver(args, kwargs)
        return self._invoke(args, kwargs, nonblocking=False,
                            backend=backend, device=device)

    def launch(self, *args: object, **kwargs: object) -> Future:
        """Launch without blocking, answering the plan's one future."""
        backend, device = self._probe()
        args, kwargs = self._strip_receiver(args, kwargs)
        result: object = self._invoke(args, kwargs, nonblocking=True,
                                      backend=backend, device=device)
        if not isinstance(result, Future):
            raise RuntimeError("the graph's non-blocking launch answered no future")
        return result

    def _strip_receiver(self, args: Tuple[object, ...],
                        kwargs: Dict[str, object]
                        ) -> "Tuple[Tuple[object, ...], Dict[str, object]]":
        """Drop the receiver an unbound method call carries in ``args[0]``.

        The class form (`Klass.method(obj, x)` / the `@classmethod` wrapper's
        direct call `K.g(obj, out)`) reaches `__call__` with the receiver
        prepended; the bound form has already had it dropped by `__get__`. A
        classmethod graph whose first argument is the CLASS it was called on
        is the wrapper's own prepend -- an instance is never a class, so the
        two shapes cannot be confused.
        """
        if not self._is_method or not args:
            return args, kwargs
        if self._is_classmethod and not isinstance(args[0], type):
            return args, kwargs
        return args[1:], kwargs

    # ---------- invocation ----------

    def _invoke(self, args: Tuple[object, ...], kwargs: Dict[str, object],
                nonblocking: bool, backend: str,
                device: Optional[int]) -> object:
        # A method graph's `raw_func` still spells the receiver as its first
        # parameter (the body's own text); the caller never passes it (the
        # bound form dropped it in `__get__`, the class form in
        # `_strip_receiver`), so the binding skips it -- the same
        # `skip_first` a bound kernel method's binding takes.
        bound: Tuple[object, ...] = _bind_arguments(self.raw_func, args, kwargs,
                                                    skip_first=self._is_method)
        # The plan and the audit run on EVERY backend: a shape the device would
        # refuse is refused here too, before the body executes anything.
        plan: GraphPlan = self._plan_for(bound)
        if backend == "python":
            if nonblocking:
                return self._launch_python(bound)
            return self._run_python(bound)
        executor: "GraphExecCUDA" = cast("GraphExecCUDA",
                                         self._executor_for(bound, backend, device))
        future: object = executor.invoke(bound, nonblocking)
        # A body `return` hands back the graph parameters it named: the values
        # ARE the caller's own objects, and the executor's read-back round has
        # already pulled the launches' writes home (or marked a gnp array
        # device-written, whose next host read pulls the bytes). The
        # non-blocking spelling answers the executor's Future -- `.result()`
        # is the join, not the delivery, because the arrays travel through
        # the caller's own references -- and the blocking spelling rebuilds
        # the return statement's shape from the plan.
        if nonblocking:
            return future
        if not plan.returned_params:
            return None
        values: List[object] = [bound[self._params.index(name)]
                                for name in plan.returned_params]
        if plan.return_is_tuple:
            return tuple(values)
        return values[0]

    def _executor_for(self, bound: Tuple[object, ...], backend: str,
                      device: Optional[int]) -> object:
        """The per-(graph, backend, device, signature) executor, cached like a kernel.

        The cache key is the argument SIGNATURE -- dtypes and shapes, not
        values: a graph freezes device pointers and launch geometry, so a
        larger array or a new dtype is a different instantiation. Values may
        change freely (SetParams update them per call).
        """
        if backend == "opencl":
            # A frozen-arguments executor: without mutable dispatch the scalar
            # VALUES are baked into the recording, so the cache key carries
            # them (see _signature_of_frozen).
            key: str = f"{backend}|{device}|{_signature_of_frozen(bound)}"
        else:
            key: str = f"{backend}|{device}|{_signature_of(bound)}"
        executor: object = self._executors.get(key)
        if executor is None:
            if backend not in ("cuda", "hip", "opencl"):
                raise NotImplementedError(
                    f"the graph driver binding for '{backend}' is not wired yet")
            plan: GraphPlan = self._plan_for(bound)
            self._warm_kernels(plan, bound, backend, device)
            if backend == "cuda":
                from ..cuda.oop.graph_exec import GraphExecCUDA as _Executor
                from ..cuda.oop.context import Context as _Context
            elif backend == "hip":
                from ..hip.oop.graph_exec import GraphExecHIP as _Executor
                from ..hip.oop.context import Context as _Context
            else:
                # The OpenCL executor probes the extension itself: a runtime
                # without cl_khr_command_buffer refuses here with its own
                # reason, the capability check the contract asks for.
                from ..opencl.oop.graph_exec import GraphExecOpenCL as _Executor
                from ..opencl.oop.context import Context as _Context
            context: _Context = cast(_Context, self._context_of(backend, device))
            executor = _Executor(plan, context, self._params,  # ty: ignore[invalid-argument-type]
                                 bound, written_params_of(plan),
                                 self._array_param_set())
            self._executors[key] = executor
        return executor

    def _warm_kernels(self, plan: GraphPlan, bound: Tuple[object, ...],
                      backend: str, device: Optional[int]) -> None:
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
            # node's own call carries.
            signature_parameters = inspect.signature(kernel.raw_func).parameters
            values: List[object] = []
            for name in _positional_params(kernel.raw_func):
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
                    values.append(signature_parameters[name].default)
            if backend == "opencl":
                # The device must travel as the device selector (the kernel
                # launch machinery splits `backend_sel` from `device_sel`):
                # the warm-up is what puts the compiled kernel in the cache
                # under the right `opencl|<device>|` key, so its device and
                # the executor's must be the same one.
                device_obj: object = devices[opencl_index or 0]
                device_sel: str = device_obj.name  # ty: ignore[unresolved-attribute]
                kernel._invoke(None, tuple(values), backend, device_sel,
                               None, None)
                continue
            kernel._invoke(None, tuple(values), backend, None,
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
            index: int = _opencl_graph_device_index(0 if device is None else device)
            chosen: object = flat[index]
            return chosen.platform.default_context  # ty: ignore[unresolved-attribute]
        if not devices:
            raise ValueError(f"no {backend} device is available for a graph launch")
        index = 0 if device is None else device
        return devices[index].default_context  # ty: ignore[unresolved-attribute]

    def _plan_for(self, bound: Tuple[object, ...]) -> GraphPlan:
        """Build and audit the plan once; the answer is static per graph."""
        if self._plan is None:
            for value in bound:
                if isinstance(value, Image):
                    raise ValueError(
                        f"an image argument cannot travel through a graph yet: "
                        f"'{self._name}' takes one")
            self._array_flags = [isinstance(value, np.ndarray) for value in bound]
            builder: BodyBuilder = BodyBuilder(self.raw_func, self._params)
            plan: GraphPlan = builder.build()
            audit(plan, self._array_flags, self._params)
            plan.reduce()
            self._plan = plan
            self._kernel_map = dict(builder.kernels)
        return self._plan

    # ---------- backend selection ----------

    def _probe(self) -> "Tuple[str, Optional[int]]":
        """The bare call's backend: the first cuda/hip/opencl-graph device the probe finds."""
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

    # ---------- the python backend ----------

    def _kernel_names(self) -> List[str]:
        """Every name the body reads as a local: its params, kernels, creations.

        The synthetic function's parameter list in `_run_python`'s call order
        -- the plan must be built first, because the creations are its facts.
        """
        names: List[str] = list(self._params) + [name for name in self._kernel_map
                                                 if name not in self._params]
        if self._plan is not None:
            names.extend(created.name for created in self._plan.created)
        return names

    def _python_kernels(self) -> List[object]:
        """Every kernel the body names, as its `["python"]` bracket, in name order."""
        return [self._kernel_map[name]["python"] for name in self._kernel_map
                if name not in self._params]

    def _python_creations(self) -> List[object]:
        """A fresh numpy array per body creation, filled as the spelling asks.

        The oracle runs the body once per call, so its intermediates are
        per-call objects exactly as python's would be -- never the
        executor's long-lived device buffers. `empty` is zeros here: the
        oracle's answer must not depend on uninitialized memory.
        """
        arrays: List[object] = []
        for created in (self._plan.created if self._plan is not None else []):
            array: object = np.zeros(created.shape, dtype=created.dtype)
            fill: object = (self._plan.creation_fill.get(created.name, 0)
                            if self._plan is not None else 0)
            if fill:
                array[...] = fill
            arrays.append(array)
        return arrays

    def _run_python(self, bound: Tuple[object, ...]) -> object:
        """Run the body as written: serial kernels, real futures, real joins.

        The launches inside the body are the interpreter's -- the oracle must
        stay serial and device-free -- and a body `return` answers the call
        natively, the value the plan's `returned_params` spell on the device
        path. The compiled unit and the call live in `python_path.py`.
        """
        if self._body_code_obj is None:
            self._body_code_obj = compile_body(self.raw_func, self._kernel_names())
        return run_body(self.raw_func, self._body_code_obj, self._kernel_names(),
                        bound, self._python_kernels(), self._python_creations())

    def _launch_python(self, bound: Tuple[object, ...]) -> Future:
        if self._body_code_obj is None:
            self._body_code_obj = compile_body(self.raw_func, self._kernel_names())
        return launch_body(self.raw_func, self._body_code_obj,
                           self._kernel_names(), bound, self._python_kernels(),
                           self._python_creations())

