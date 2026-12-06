# The python-oracle path of a `@graph` call, as a mixin `GraphKernel` composes.
#
# The python backend is the oracle: the body is compiled as a module and
# exec'd with the kernel names bound to their `["python"]` brackets -- a bare
# kernel call would probe for a device, and the oracle would stop being
# serial or device-free. The tokens are real futures, so the waits are real
# blocking joins. These four helpers gather what the compiled body reads;
# the two runners spell the blocking and the non-blocking call.
from __future__ import annotations

import warnings
from types import CodeType, FunctionType
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

from ..futures import Future
from ..kernel import PyKernel
from .callees import GraphBodySelectorWarning
from .plan import GraphPlan
from .python_path import compile_body, launch_body, run_body

if TYPE_CHECKING:
    # Annotation-only names: the runtime imports stay lazy (the kernel
    # decorator's proxies are host objects, and the oracle only wraps one;
    # the graph host object is the module `decorator` -- importing it at
    # the top level would close a cycle through `build`).
    from ..kernel.decorator.call_proxies import _KernelCall

    class _GraphInvoke:
        """The `_invoke`-carrying host object a subgraph proxy delegates to."""

        def _invoke(self, *args: object, **kwargs: object) -> object:
            raise NotImplementedError


class _OraclePathMixin:
    """The kernel names, the `["python"]` brackets and the two runners.

    The host object's own state is declared here as annotations; the
    composed class carries the real definitions and the MRO gives them to
    `self`.
    """

    _receiver_name: Optional[str]
    _params: List[str]
    _kernel_map: Dict[str, PyKernel]
    _subgraph_map: Dict[str, object]
    _plan: Optional[GraphPlan]
    _body_code_obj: Optional[CodeType]
    raw_func: FunctionType

    def _kernel_names(self) -> List[str]:
        """Every name the body reads as a local: receiver, params, kernels, creations.

        The synthetic function's parameter list in `_run_python`'s call order
        -- the plan must be built first, because the kernels and the
        creations are its facts. The receiver name leads (the body's own
        first parameter spelling), bound from the call's instance. A receiver
        KERNEL is not in the list: the body reaches it through the receiver
        (`self.<kernel>` is an attribute read on the receiver parameter, and
        "self.scale" is not an identifier), so the receiver value itself
        carries the bracket -- see `_python_receiver`.
        """
        names: List[str] = ([self._receiver_name] if self._receiver_name else [])
        names += list(self._params)
        names += [name for name in self._kernel_map
                  if name not in self._params and "." not in name]
        names += [name for name in self._subgraph_map
                  if name not in self._params]
        if self._plan is not None:
            names.extend(created.name for created in self._plan.created)
        return names

    def _python_kernels(self) -> List[object]:
        """Every callee the body names, as its serial form, in name order.

        A receiver kernel (`self.<kernel>`, a dotted key) is not here: the
        body never reads that key as a name, so the bracket travels on the
        receiver value instead (`_python_receiver`). Each kernel bracket
        rides the `_PythonBracket` proxy, each GRAPH callee the
        `_PythonSubgraph` proxy: a body's device selector
        (`k["cuda"](...)`, `inner["cuda"](...)`) is ignored with the same
        warning the build emits -- the oracle stays the serial,
        device-free reference, and the selector's presence cannot re-decide
        the backend the oracle runs on (section 8.3's consequence 1, and
        the same rule at a subgraph boundary, 8.4). The order matches
        `_kernel_names`'s: the body's kernels, then the subgraphs.
        """
        kernels: List[object] = [
            _PythonBracket(self._kernel_map[name]["python"])
            for name in self._kernel_map
            if name not in self._params and "." not in name]
        kernels.extend(_PythonSubgraph(callee)
                       for name, callee in self._subgraph_map.items()
                       if name not in self._params)
        return kernels

    def _python_receiver(self, instance: object) -> object:
        """The receiver the oracle body sees: a method kernel reaches its `["python"]` bracket.

        The body spells `self.<kernel>` -- an attribute read on the receiver
        parameter -- and the real instance answers with the bound device
        form, so a receiver node's oracle launch went through the instance,
        probed for a device and ran on it: the same run the oracle is
        supposed to be the serial reference FOR, and on a machine without a
        graph device a refusal (G-20). The proxy answers the method kernels
        the plan recorded with their `["python"]` brackets and reads every
        other attribute off the instance, which is what a member read
        (`self.factor`, `self.data`) wants.
        """
        if instance is None or self._receiver_name is None:
            return instance
        kernels: Dict[str, "_KernelCall"] = {}
        for name, kernel_object in self._kernel_map.items():
            if "." not in name:
                continue
            attribute:str = name.split(".", 1)[1]
            # The bound form is what `self.<kernel>` reads on the real instance,
            # and the bracket rides on it: the raw kernel's own bracket would
            # ask the body to pass the receiver explicitly, which it does not.
            bound: object = kernel_object.__get__(instance)["python"]
            kernels[attribute] = bound  # ty: ignore[invalid-assignment]
        if not kernels:
            return instance
        return _OracleReceiver(instance, kernels)

    def _python_creations(self) -> List[object]:
        """A fresh numpy array per body creation, filled as the spelling asks.

        The oracle runs the body once per call, so its intermediates are
        per-call objects exactly as python's would be -- never the
        executor's long-lived device buffers. `empty` is zeros here: the
        oracle's answer must not depend on uninitialized memory.
        """
        arrays: List[object] = []
        if self._plan is None:
            return arrays
        for created in self._plan.created:
            array: np.ndarray = np.zeros(created.shape, dtype=created.dtype)
            fill: object = self._plan.creation_fill.get(created.name, 0)
            if fill:
                array[...] = fill
            arrays.append(array)
        return arrays

    def _run_python(self, bound: Tuple[object, ...],
                    instance: object = None) -> object:
        """Run the body as written: serial kernels, real futures, real joins.

        The launches inside the body are the interpreter's -- the oracle must
        stay serial and device-free -- and a body `return` answers the call
        natively, the value the plan's `returned_params` spell on the device
        path. The compiled unit and the call live in `python_path.py`; a
        receiver-flow method graph binds the instance as the body's own
        first parameter spelling.
        """
        if self._body_code_obj is None:
            self._body_code_obj = compile_body(self.raw_func, self._kernel_names())
        receiver_values: List[object] = ([self._python_receiver(instance)]
                                         if instance is not None else [])
        return run_body(self.raw_func, self._body_code_obj, self._kernel_names(),
                        tuple(receiver_values + list(bound)),
                        self._python_kernels(), self._python_creations())

    def _launch_python(self, bound: Tuple[object, ...],
                       instance: object = None) -> Future:
        if self._body_code_obj is None:
            self._body_code_obj = compile_body(self.raw_func, self._kernel_names())
        receiver_values: List[object] = ([self._python_receiver(instance)]
                                         if instance is not None else [])
        return launch_body(self.raw_func, self._body_code_obj,
                           self._kernel_names(), tuple(receiver_values + list(bound)),
                           self._python_kernels(), self._python_creations())


class _OracleReceiver:
    """The receiver an oracle body sees: the plan's method kernels as python brackets.

    Attribute reads that are not a kernel go to the real instance, which is
    what every member read (`self.factor`, `self.data`) wants; a kernel name
    answers its `["python"]` bracket wrapped in the `_PythonBracket` proxy,
    so `self.scale[(4,)](x, out)` and `self.scale["cuda"][(4,)](x, out)` both
    run the interpreter exactly as a non-method graph's spelling does.
    The two fields are set through `object.__setattr__` so they resolve
    normally and `__getattr__` is only ever asked for a body name.
    """

    _instance: object
    _kernels: Dict[str, "_KernelCall"]

    def __init__(self, instance: object,
                 kernels: Dict[str, "_KernelCall"]) -> None:
        object.__setattr__(self, "_instance", instance)
        object.__setattr__(self, "_kernels", kernels)

    def __getattr__(self, name: str) -> object:
        if name in self._kernels:
            return _PythonBracket(self._kernels[name])
        return getattr(self._instance, name)


class _PythonBracket:
    """The `["python"]` bracket an oracle body sees, selector-proof.

    A `_KernelCall`'s `__getitem__` lets a later string bracket OVERRIDE the
    backend -- the spelling a body selector is -- so a body's
    `k["cuda"][(1, 4)](...)` would turn the oracle's serial run into a device
    launch. The proxy absorbs every string bracket (with the same warning
    the build emits: the selector has no effect on the oracle) and forwards
    every work-size bracket to the wrapped call unchanged, which is what
    keeps `k[(1, 4)](...)` reaching the interpreter with the launch shape it
    spelled.
    """

    _call: "_KernelCall"

    def __init__(self, call: "_KernelCall") -> None:
        self._call: "_KernelCall" = call

    def __getitem__(self, item: object) -> "_PythonBracket":
        if isinstance(item, str):
            warnings.warn(
                f"the selector {item!r} has no effect on the python oracle: "
                f"the oracle runs the body serially, and the device is the "
                f"top-level call's decision -- the selector is ignored",
                GraphBodySelectorWarning, stacklevel=1)
            return self
        return _PythonBracket(self._call[item])

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self._call(*args, **kwargs)

    def launch(self, *args: object, **kwargs: object) -> object:
        return self._call.launch(*args, **kwargs)


class _PythonSubgraph:
    """The serial form a subgraph callee's name answers in an oracle body.

    The oracle runs the PARENT's body as written, and its `inner(x, out)`
    statement calls the callee graph -- which must run serially too, not
    probe for a device (the oracle is the serial, device-free reference).
    The proxy delegates to the callee's own `backend="python"` invocation,
    whose tokens are real futures, so the parent's waits join the callee's
    own launches. A string bracket on the callee (`inner["cuda"](x, out)`)
    is absorbed with the same warning `_PythonBracket` spells -- the device
    is the top-level call's decision -- and a work-size bracket refuses with
    the build's own message (the oracle must agree with the refusal).
    """

    _sub: "_GraphInvoke"

    def __init__(self, subgraph: object) -> None:
        self._sub: "_GraphInvoke" = subgraph  # ty: ignore[invalid-assignment]

    def __getitem__(self, item: object) -> "_PythonSubgraph":
        if isinstance(item, str):
            warnings.warn(
                f"the selector {item!r} has no effect on the python oracle: "
                f"the oracle runs the body serially, and the device is the "
                f"top-level call's decision -- the selector is ignored",
                GraphBodySelectorWarning, stacklevel=1)
            return self
        raise SyntaxError(
            "the work-size bracket on a subgraph call has no spelling: a "
            "graph has no work size of its own -- the brackets belong to the "
            "kernel calls inside its body")

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self._sub._invoke(args, kwargs, nonblocking=False,
                                 backend="python", device=None, instance=None)

    def launch(self, *args: object, **kwargs: object) -> object:
        return self._sub._invoke(args, kwargs, nonblocking=True,
                                 backend="python", device=None, instance=None)
