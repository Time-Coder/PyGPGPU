# The python-oracle path of a `@graph` call, as a mixin `GraphKernel` composes.
#
# The python backend is the oracle: the body is compiled as a module and
# exec'd with the kernel names bound to their `["python"]` brackets -- a bare
# kernel call would probe for a device, and the oracle would stop being
# serial or device-free. The tokens are real futures, so the waits are real
# blocking joins. These four helpers gather what the compiled body reads;
# the two runners spell the blocking and the non-blocking call.
from __future__ import annotations

from types import CodeType, FunctionType
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..futures import Future
from ..kernel import PyKernel
from .plan import GraphPlan
from .python_path import compile_body, launch_body, run_body


class _OraclePathMixin:
    """The kernel names, the `["python"]` brackets and the two runners.

    The host object's own state is declared here as annotations; the
    composed class carries the real definitions and the MRO gives them to
    `self`.
    """

    _receiver_name: Optional[str]
    _params: List[str]
    _kernel_map: Dict[str, PyKernel]
    _plan: Optional[GraphPlan]
    _body_code_obj: Optional[CodeType]
    raw_func: FunctionType

    def _kernel_names(self) -> List[str]:
        """Every name the body reads as a local: receiver, params, kernels, creations.

        The synthetic function's parameter list in `_run_python`'s call order
        -- the plan must be built first, because the kernels and the
        creations are its facts. The receiver name leads (the body's own
        first parameter spelling), bound from the call's instance.
        """
        names: List[str] = ([self._receiver_name] if self._receiver_name else [])
        names += list(self._params) + [name for name in self._kernel_map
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
        receiver_values: List[object] = ([instance] if instance is not None else [])
        return run_body(self.raw_func, self._body_code_obj, self._kernel_names(),
                        tuple(receiver_values + list(bound)),
                        self._python_kernels(), self._python_creations())

    def _launch_python(self, bound: Tuple[object, ...],
                       instance: object = None) -> Future:
        if self._body_code_obj is None:
            self._body_code_obj = compile_body(self.raw_func, self._kernel_names())
        receiver_values: List[object] = ([instance] if instance is not None else [])
        return launch_body(self.raw_func, self._body_code_obj,
                           self._kernel_names(), tuple(receiver_values + list(bound)),
                           self._python_kernels(), self._python_creations())
