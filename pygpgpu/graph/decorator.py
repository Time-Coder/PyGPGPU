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

import ast
from types import CodeType, FunctionType
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING, cast

import numpy as np

from ..futures import Future
from ..image import Image
from ..kernel import PyKernel
from ..kernel.decorator.binding import _bind_arguments
from ..kernel.decorator.devices import list_devices
from ..kernel.translator.source_text import parse_kernel_body
from .audit import audit, written_params_of
from .build import BodyBuilder, _function_body, _positional_params
from .plan import GraphPlan

if TYPE_CHECKING:
    from ..cuda.oop.graph_exec import GraphExecCUDA


def _signature_of(values: Tuple[object, ...]) -> str:
    """The per-call signature a graph executor is cached against: dtypes and shapes.

    Two calls with the same signature share one instantiated graph (values are
    updated per call); a changed dtype or a changed shape instantiates another.
    Scalars enter by their python type, arrays by dtype and shape -- the exact
    parts a graph bakes in (the scalar SLOTS are fixed-width carriers, the
    buffers are fixed-size device allocations).
    """
    parts: List[str] = []
    for value in values:
        if isinstance(value, np.ndarray):
            parts.append(f"{value.dtype.str}{value.shape}")
        elif isinstance(value, bool):
            parts.append("bool")
        elif isinstance(value, int):
            parts.append("int")
        elif isinstance(value, float):
            parts.append("float")
        else:
            parts.append(type(value).__name__)
    return "|".join(parts)


def _signature_of_frozen(values: Tuple[object, ...]) -> str:
    """The signature a FROZEN-arguments executor is cached against.

    A backend without per-call argument updates (OpenCL without
    cl_khr_command_buffer_mutable_dispatch) bakes the scalar VALUES into the
    recorded commands, so a changed scalar is a different executor -- the
    cache key carries the scalar values themselves, and a repeat call with
    the same values replays the same recording. Arrays still enter by dtype
    and shape: their recorded `cl_mem` handles are the executor's own
    buffers, whose contents the upload round refreshes per call.
    """
    parts: List[str] = []
    for value in values:
        if isinstance(value, np.ndarray):
            parts.append(f"{value.dtype.str}{value.shape}")
        elif isinstance(value, (bool, int, float, np.integer, np.floating)):
            parts.append(f"{type(value).__name__}={value}")
        else:
            parts.append(type(value).__name__)
    return "|".join(parts)


# The OpenCL graph-device helper: the flat cross-platform device list in
# `list_devices`' order, and the first device whose PLATFORM resolves the
# cl_khr_command_buffer extension. Both live here so the decorator keeps no
# OpenCL-shaped knowledge of its own.

def _opencl_flat_devices() -> "List[object]":
    """Every OpenCL device, platform by platform (`list_devices`' numbering)."""
    from ..opencl.oop.platforms import Platforms
    devices: "List[object]" = []
    for platform in Platforms:
        devices.extend(platform.devices)
    return devices


def _opencl_graph_device_index(start: int) -> int:
    """The flat device index of the first device whose platform carries the extension.

    `start` is where the probe's walk reached; a device whose platform does
    not resolve clCreateCommandBufferKHR is skipped, and a walk that finds
    nothing raises IndexError (the caller turns it into "next selector").
    """
    devices: "List[object]" = _opencl_flat_devices()
    for index in range(start, len(devices)):
        platform: object = devices[index].platform  # ty: ignore[unresolved-attribute]
        if platform.extension_function_for("clCreateCommandBufferKHR") is not None:  # ty: ignore[unresolved-attribute]
            return index
    raise IndexError("no opencl device's platform carries cl_khr_command_buffer")


# The OpenCL graph-device helper's bracket-resolution twin: a graph bracket
# names a device by the SAME flat numbering a kernel bracket uses, so a call
# like `pipeline['opencl:2'](...)` selects device 2 of the flat list and its
# platform's runtime records the command buffer.

def _opencl_device_for_selector(selector: str) -> object:
    """The OpenCL Device a `opencl:*` bracket selector names."""
    devices: "List[object]" = _opencl_flat_devices()
    _, _, suffix = selector.partition(":")
    if suffix and suffix.strip().isdigit():
        index: int = int(suffix)
    else:
        # A name substring: the same matching a kernel bracket does, through
        # Platforms.device (it answers for a Device instance unchanged).
        from ..opencl.oop.platforms import Platforms
        return Platforms.device(selector)
    if not (0 <= index < len(devices)):
        raise ValueError(
            f"opencl device index {index} out of range (0..{len(devices)-1})")
    return devices[index]


def _opencl_device_index_for(suffix: str) -> int:
    """The flat device index one bracket suffix names (digits) or matches (a name)."""
    devices: "List[object]" = _opencl_flat_devices()
    if suffix.strip().isdigit():
        index: int = int(suffix)
        if not (0 <= index < len(devices)):
            raise ValueError(
                f"opencl device index {index} out of range (0..{len(devices)-1})")
        return index
    # A name substring: the same matching a kernel bracket does.
    from ..opencl.oop.platforms import Platforms
    device: object = Platforms.device(suffix)
    for index, candidate in enumerate(devices):
        if candidate is device:
            return index
    raise ValueError(f"opencl device '{suffix}' not found")


def _has_compiled_kernel(kernel: PyKernel, node: object, array_params: set,
                         backend: str) -> bool:
    """Whether the kernel's cache already holds an entry that fits this node."""
    from .bindings import _fits_layout
    for cache_key, entry in kernel._cache.items():
        if cache_key.startswith(f"{backend}|") \
                and _fits_layout(entry[0], node, array_params):
            return True
    return False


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

        for parameter in inspect.signature(func).parameters.values():
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
                raise ValueError(
                    f"@graph '{func.__name__}' takes positional parameters only: "
                    f"the plan maps the body's arguments onto them by position")
        self.raw_func: FunctionType = func
        self._name: str = func.__name__
        self._params: List[str] = _positional_params(func)
        self._plan: Optional[GraphPlan] = None
        self._array_flags: Optional[List[bool]] = None
        self._kernel_map: Dict[str, PyKernel] = {}
        self._body_code_obj: Optional[CodeType] = None
        self._executors: Dict[str, object] = {}

    def __repr__(self) -> str:
        return f"GraphKernel({self._name})"

    def __getitem__(self, item: object) -> "_GraphCall":
        return _GraphCall(self, item)

    def __call__(self, *args: object, **kwargs: object) -> object:
        backend, device = self._probe()
        return self._invoke(args, kwargs, nonblocking=False,
                            backend=backend, device=device)

    def launch(self, *args: object, **kwargs: object) -> Future:
        """Launch without blocking, answering the plan's one future."""
        backend, device = self._probe()
        result: object = self._invoke(args, kwargs, nonblocking=True,
                                      backend=backend, device=device)
        if not isinstance(result, Future):
            raise RuntimeError("the graph's non-blocking launch answered no future")
        return result

    # ---------- invocation ----------

    def _invoke(self, args: Tuple[object, ...], kwargs: Dict[str, object],
                nonblocking: bool, backend: str,
                device: Optional[int]) -> object:
        bound: Tuple[object, ...] = _bind_arguments(self.raw_func, args, kwargs)
        # The plan and the audit run on EVERY backend: a shape the device would
        # refuse is refused here too, before the body executes anything.
        self._plan_for(bound)
        if backend == "python":
            if nonblocking:
                return self._launch_python(bound)
            return self._run_python(bound)
        executor: "GraphExecCUDA" = cast("GraphExecCUDA",
                                         self._executor_for(bound, backend, device))
        return executor.invoke(bound, nonblocking)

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
        for node in plan.nodes:
            kernel: PyKernel = node.kernel
            if _has_compiled_kernel(kernel, node, array_params, backend):
                continue
            values: List[object] = [bound[index]
                                    for index in node.arg_params.values()]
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

    def _body_code(self) -> CodeType:
        """The body compiled as a module: no argument binding, names from locals."""
        if self._body_code_obj is None:
            statements: List[ast.stmt] = _function_body(parse_kernel_body(self.raw_func))
            module: ast.Module = ast.Module(body=statements, type_ignores=[])
            filename: str = getattr(self.raw_func.__code__, "co_filename", "<graph>")
            self._body_code_obj = compile(module, filename, "exec")
        return self._body_code_obj

    def _run_python(self, bound: Tuple[object, ...]) -> object:
        """Run the body as written: serial kernels, real futures, real joins.

        The kernel names are bound to their `["python"]` bracket: the graph's
        serial run is the oracle, so the launches INSIDE it must be the
        interpreter's too -- a bare kernel call would probe for a device and
        run there, and the oracle would no longer be serial or device-free.
        The tokens are real futures, so `wait`/`result` block and `with`
        joins.
        """
        namespace: Dict[str, object] = dict(zip(self._params, bound))
        namespace.update({name: kernel["python"]
                          for name, kernel in self._kernel_map.items()})
        exec(self._body_code(), self.raw_func.__globals__,
             namespace)  # noqa: S102 - the graph body itself
        return None

    def _launch_python(self, bound: Tuple[object, ...]) -> Future:
        from ..kernel.python_backend.frame import _pool

        future: Future = Future()

        def run() -> None:
            try:
                future.set_result(self._run_python(bound))
            except BaseException as error:
                future.set_exception(error)

        _pool().submit(run)
        return future


class _GraphCall:
    """A backend-selected graph: `pipeline['cuda'](...)`, `pipeline['python'](...)`."""

    def __init__(self, graph: GraphKernel, selector: object) -> None:
        self._graph: GraphKernel = graph
        self._backend: str = ""
        self._device: Optional[int] = None
        if not isinstance(selector, str):
            raise ValueError(
                "a graph has no work size of its own: the brackets belong to the "
                "kernel calls inside the body")
        parts: List[str] = selector.split(":", 1)
        if parts[0] == "python":
            self._backend = "python"
            return
        if parts[0] in ("cuda", "hip"):
            self._backend = parts[0]
            if len(parts) == 2:
                self._device = int(parts[1])
            return
        if parts[0] in ("opencl", "ocl", "cl"):
            self._backend = "opencl"
            if len(parts) == 2:
                # The suffix is the flat cross-platform device index (the
                # numbering `list_devices` spells) or a name substring; both
                # resolve to one Device, and the graph records on its
                # platform's runtime.
                self._device = _opencl_device_index_for(parts[1])
            return
        raise ValueError(
            f"'{selector}' has no graph API: a graph launches on cuda, hip or "
            f"opencl (the cl_khr_command_buffer extension), or runs serially "
            f"on 'python'")

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self._graph._invoke(args, kwargs, nonblocking=False,
                                   backend=self._backend, device=self._device)

    def launch(self, *args: object, **kwargs: object) -> Future:
        result: object = self._graph._invoke(args, kwargs, nonblocking=True,
                                             backend=self._backend,
                                             device=self._device)
        if not isinstance(result, Future):
            raise RuntimeError("the graph's non-blocking launch answered no future")
        return result


def graph(func: FunctionType) -> GraphKernel:
    """Decorate a function whose body is a fixed DAG of kernel launches.

    Inside the body: bare calls chain in python's order (each also waits for
    everything declared before it, so a plain sequential body is a linear
    chain); `fa = kernel.launch(...)` starts a parallel limb and binds a token;
    `fa.wait()` / `fa.result()` make every following launch depend on `fa`;
    `with fa, fb:` scopes that dependence to the block; a literal `for`
    unrolls. The plan is built and audited once -- the audit refuses a graph
    whose declared edges miss an ordering its arrays require.
    """
    return GraphKernel(func)
