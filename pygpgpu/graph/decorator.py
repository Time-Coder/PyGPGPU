# The @graph decorator and the object it produces.
#
# A graph body is a fixed DAG of kernel launches, spelled in ordinary python:
# bare calls chain (the spine, python's own order), `fa = k.launch(...)` starts
# a parallel limb, `fa.wait()` / `fa.result()` declare a persistent dependence,
# `with fa, fb:` a scoped one, and a literal `for` unrolls. The body is never
# translated and never executed at build time -- the builder walks it once
# (refusing or recording), and the python backend runs it as written, where the
# tokens are real futures and the waits are real blocking joins.
#
# The class is composed of three subjects: the descriptor and call forms here,
# the device path (executor cache, warm-up, backend selection, plan build) in
# `device_path.py`, and the python-oracle path in `oracle_path.py` -- the
# mixins read the host object's state through `self`, the way the builder's
# own mixins do.
from __future__ import annotations

import inspect
from functools import partial
from types import CodeType, FunctionType
from typing import (Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING,
                    Union, cast, overload)

from ..futures import Future
from ..kernel import PyKernel
from ..kernel.decorator.binding import _bind_arguments
from ..kernel.decorator.devices import (DefaultDeviceEntries,
                                        _parse_default_device_value)
from .call_forms import _BoundGraphMethod, _GraphCall
from .device_path import _DevicePathMixin
from .warmup import _WarmupMixin
from .oracle_path import _OraclePathMixin
from .plan import GraphPlan

if TYPE_CHECKING:
    from ..cuda.oop.graph_exec import GraphExecCUDA


# The device setting every public spelling accepts: `default_device=` and its
# alias `device=`.
_GraphDeviceValue = Union[str, Sequence[str]]


@overload
def graph(func: FunctionType) -> GraphKernel: ...
@overload
def graph(func: None = None, *,
          default_device: Optional[_GraphDeviceValue] = None,
          device: Optional[_GraphDeviceValue] = None) -> partial: ...
def graph(func: Optional[FunctionType] = None, *,
          default_device: Optional[_GraphDeviceValue] = None,
          device: Optional[_GraphDeviceValue] = None) -> object:
    """The `@graph` decorator, and the `default_device=` spelling of it.

    Called with a function it decorates (`@graph`); called with options only
    it returns a decorator factory, exactly as `@kernel(...)` does::

        @graph(default_device=["cuda", "python"])
        def pipeline(out):
            fill[(1, 4)](out, 2.0)

    Inside the body: bare calls chain in python's order (each also waits for
    everything declared before it, so a plain sequential body is a linear
    chain); `fa = kernel.launch(...)` starts a parallel limb and binds a token;
    `fa.wait()` / `fa.result()` make every following launch depend on `fa`;
    `with fa, fb:` scopes that dependence to the block; a literal `for`
    unrolls; a build-time-decidable `if` folds. The plan is built and audited
    once -- the audit refuses a graph whose declared edges miss an ordering
    its arrays require.

    `default_device=` names what this graph's bracket-less calls run on, the
    same selector strings `@kernel(default_device=...)` takes -- one
    (``"cuda:0"``, a bare device name) or a list tried in order. A graph that
    named one walks its own list and ignores the process-wide setting;
    `g["cuda"]` / `g["python"]` still override it. `device=` is the same
    option under a shorter name; passing both is refused. ``None`` leaves the
    choice to `config.default_device`.

    The interpreter is never chosen unless a list NAMES it -- the
    no-silent-fallback policy unchanged: it is the oracle, serial, and a
    racy shape the device refuses still computes there.
    """
    if device is not None:
        if default_device is not None:
            raise TypeError(
                "@graph() takes one device setting: use `default_device=` or its "
                "alias `device=`, not both (they mean the same thing)")
        default_device = device
    entries: Optional[DefaultDeviceEntries] = (
        _parse_default_device_value(default_device, "@graph(default_device=...)")
        or None)
    if func is not None:
        return GraphKernel(func, default_devices=entries)
    return partial(GraphKernel, default_devices=entries)


class GraphKernel(_DevicePathMixin, _WarmupMixin, _OraclePathMixin):
    """A @graph function: the plan is built and audited once, then reused.

    `pipeline(...)` runs it; `pipeline.launch(...)` answers a
    :class:`pygpgpu.futures.Future`; `pipeline["cuda"]` / `pipeline["hip"]`
    select the backend a device launch needs (with an optional `:N` device
    index), and `pipeline["python"]` runs the body serially on the interpreter
    -- the oracle every other backend must agree with.
    """

    def __init__(self, func: FunctionType,
                 default_devices: Optional[DefaultDeviceEntries] = None) -> None:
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
        for name, parameter in parameters.items():
            # A `*args`/`**kwargs` parameter has no position the plan could
            # map a body argument onto: the walk used to reach the call site
            # and report the argument expression it could not evaluate
            # (the G-16 row) -- the signature is the cause, and decoration
            # is where it refuses.
            if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                raise ValueError(
                    f"@graph '{func.__name__}' takes no *{name}: the plan maps "
                    f"the body's arguments onto named parameters by position, "
                    f"and a *args parameter has none")
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                raise ValueError(
                    f"@graph '{func.__name__}' takes no **{name}: the plan maps "
                    f"the body's arguments onto named parameters by position, "
                    f"and a **kwargs parameter has none")
        for name in positional:
            if parameters[name].kind is inspect.Parameter.KEYWORD_ONLY:
                raise ValueError(
                    f"@graph '{func.__name__}' takes positional parameters only: "
                    f"the plan maps the body's arguments onto them by position")
        self.raw_func: FunctionType = func
        self._name: str = func.__name__
        self._params: List[str] = positional
        # The receiver-flow facts of a method graph: the receiver PARAMETER's
        # name (`self`/`cls`) and the owner class its `.<kernel>` calls
        # resolve through. Resolved lazily: the class object may not exist
        # when the decorator runs (the class body is still executing).
        raw_arg_names: List[str] = list(
            func.__code__.co_varnames[:func.__code__.co_argcount])
        self._receiver_name: Optional[str] = (raw_arg_names[0]
                                              if self._is_method else None)
        self._receiver_owner: Optional[object] = None
        # The graph's own default-device entries (`@graph(default_device=...)`,
        # parsed when the decorator ran): a graph that named them walks this
        # list at call time instead of config.default_device, exactly what a
        # kernel's own list does for its bracket-less calls. None follows the
        # process-wide setting; a bracket on the call still overrides both.
        self._default_devices: Optional[DefaultDeviceEntries] = default_devices
        self._plan: Optional[GraphPlan] = None
        self._array_flags: Optional[List[bool]] = None
        self._kernel_map: Dict[str, PyKernel] = {}
        # The graphs this body calls (section 8.4): the callee names the
        # oracle binds, each to its own `["python"]` form -- the serial
        # reference runs the callee's body through the same proxy a kernel's
        # bracket rides, so a body selector on a subgraph call cannot
        # re-decide the backend.
        self._subgraph_map: Dict[str, object] = {}
        self._body_code_obj: Optional[CodeType] = None
        self._executors: Dict[str, object] = {}

    def _receiver_owner_of(self) -> object:
        """The class a method graph's receiver `.<kernel>` calls resolve through.

        The graph function's qualified name is `K.pipeline`, and the module
        globals hold the class that attribute belongs to -- the same
        resolution a kernel's own classmethod spelling uses. A function-local
        class lives in no module globals; the descriptor's last binding is
        the only record of what the receiver named there.
        """
        if self._receiver_owner is not None:
            return self._receiver_owner
        qualname: str = getattr(self.raw_func, "__qualname__", "") or ""
        if "." in qualname and "<" not in qualname:
            owner: object = self.raw_func.__globals__.get(qualname.rsplit(".", 1)[0])
            if isinstance(owner, type):
                self._receiver_owner = owner
                return owner
        last: object = getattr(self, "_last_receiver", None)
        if isinstance(last, type):
            self._receiver_owner = last
            return last
        raise TypeError(
            f"{self._name}() is a method graph; call it on an instance (or on "
            f"its class for a classmethod graph), which binds the receiver the "
            f"body's `self.<kernel>` calls resolve through")

    def __repr__(self) -> str:
        return f"GraphKernel({self._name})"

    def __get__(self, obj: object, objtype: Optional[type] = None) -> object:
        """Descriptor protocol: an instance access binds, a class access answers self.

        A classmethod graph binds the CLASS (through the `@classmethod`
        wrapper's `__get__(None, Kls)` when that spelling is outermost, or
        directly here when the graph is the outermost decorator); an instance
        method graph binds the instance; everything else answers self, so
        class access and re-access on an already-bound form keep working.
        The bound receiver is also what a receiver-flow method graph feeds
        its body's `self.<kernel>` nodes from.
        """
        if self._is_classmethod:
            receiver: object = (objtype if objtype is not None
                                else (obj if isinstance(obj, type)
                                      else type(obj)))
            self._last_receiver = receiver
            return _BoundGraphMethod(self, receiver)
        if obj is None or not self._is_method:
            return self
        self._last_receiver = obj
        return _BoundGraphMethod(self, obj)

    def __getitem__(self, item: object) -> "_GraphCall":
        # A METHOD graph's bracket on the bare GraphKernel (reached through a
        # `@classmethod`-wrapped graph's `__func__`, where python's own
        # descriptor returned a MethodType that cannot carry the bracket)
        # resolves the receiver the way `_strip_receiver` does: the owner
        # class for a classmethod graph, the descriptor's last binding for
        # an instance-method one. Without it the call reached the build with
        # no receiver at all, and every `self.<kernel>` node refused (the
        # G-14 shape).
        if self._is_method:
            receiver: object = self._receiver_owner_of()
            return _GraphCall(self, item, receiver)
        return _GraphCall(self, item)

    def __call__(self, *args: object, **kwargs: object) -> object:
        backend, device = self._probe()
        args, kwargs, receiver = self._strip_receiver(args, kwargs)
        return self._invoke(args, kwargs, nonblocking=False,
                            backend=backend, device=device, instance=receiver)

    def launch(self, *args: object, **kwargs: object) -> Future:
        """Launch without blocking, answering the plan's one future."""
        backend, device = self._probe()
        args, kwargs, receiver = self._strip_receiver(args, kwargs)
        result: object = self._invoke(args, kwargs, nonblocking=True,
                                      backend=backend, device=device,
                                      instance=receiver)
        if not isinstance(result, Future):
            raise RuntimeError("the graph's non-blocking launch answered no future")
        return result

    def _strip_receiver(self, args: Tuple[object, ...],
                        kwargs: Dict[str, object]
                        ) -> "Tuple[Tuple[object, ...], Dict[str, object], object]":
        """Drop the receiver an unbound method call carries in ``args[0]``.

        The class form (`Klass.method(obj, x)` / the `@classmethod` wrapper's
        direct call `K.g(obj, out)`) reaches `__call__` with the receiver
        prepended; the bound form has already had it dropped by `__get__`. A
        classmethod graph whose first argument is the CLASS it was called on
        is the wrapper's own prepend -- an instance is never a class, so the
        two shapes cannot be confused. The receiver RETURNS here: a
        receiver-flow method graph feeds its `self.<kernel>` nodes from it.
        """
        if not self._is_method or not args:
            return args, kwargs, None
        if self._is_classmethod and not isinstance(args[0], type):
            return args, kwargs, None
        return args[1:], kwargs, args[0]

    # ---------- invocation ----------

    def _invoke(self, args: Tuple[object, ...], kwargs: Dict[str, object],
                nonblocking: bool, backend: str,
                device: Optional[int], instance: object = None) -> object:
        # A method graph's `raw_func` still spells the receiver as its first
        # parameter (the body's own text); the caller never passes it (the
        # bound form dropped it in `__get__`, the class form in
        # `_strip_receiver`), so the binding skips it -- the same
        # `skip_first` a bound kernel method's binding takes.
        bound: Tuple[object, ...] = _bind_arguments(self.raw_func, args, kwargs,
                                                    skip_first=self._is_method)
        # The plan and the audit run on EVERY backend: a shape the device would
        # refuse is refused here too, before the body executes anything.
        plan: GraphPlan = self._plan_for(bound, instance)
        if backend == "python":
            if nonblocking:
                return self._launch_python(bound, instance)
            return self._run_python(bound, instance)
        executor: "GraphExecCUDA" = cast("GraphExecCUDA",
                                         self._executor_for(bound, backend, device,
                                                            instance))
        future: Future = cast(Future, executor.invoke(bound, nonblocking, instance))
        # A body `return` hands back the graph parameters it named: the values
        # ARE the caller's own objects, and the executor's read-back round has
        # already pulled the launches' writes home (or marked a gnp array
        # device-written, whose next host read pulls the bytes). The blocking
        # spelling rebuilds the return statement's shape from the plan and
        # answers it; the non-blocking spelling DELIVERS the same shape on
        # the future -- `.result()` is the delivery, not just the join: the
        # executor future settles when the launch and its copies have landed,
        # and a relay then hands the return shape over (the G-11 split, where
        # a device answered None while python answered the array).
        if nonblocking:
            if not plan.returned_params:
                return future
            delivered: Future = Future()
            values: List[object] = [bound[self._params.index(name)]
                                    for name in plan.returned_params]
            answer: object = (tuple(values) if plan.return_is_tuple
                              else values[0])

            def relay(_settled: object) -> None:
                delivered.set_result(answer)

            future.add_done_callback(relay)
            return delivered
        if not plan.returned_params:
            return None
        values: List[object] = [bound[self._params.index(name)]
                                for name in plan.returned_params]
        if plan.return_is_tuple:
            return tuple(values)
        return values[0]
