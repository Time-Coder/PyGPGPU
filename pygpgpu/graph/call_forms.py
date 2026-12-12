# The call forms of a @graph object: the backend bracket, the bound method.
#
# `pipeline['cuda'](...)` selects the backend a device launch needs and
# `pipeline['python'](...)` the oracle; a method graph's `__get__` answers a
# `_BoundGraphMethod`, whose receiver is binding syntax only. Both forms
# delegate to `GraphKernel._invoke` -- this module spells the SELECTION, the
# invocation path and its return-value rebuild live on the decorator.
from __future__ import annotations

from typing import List, Optional, TYPE_CHECKING

from ..futures import Future
from .selection import _opencl_device_index_for

if TYPE_CHECKING:
    from .decorator import GraphKernel


class _GraphCall:
    """A backend-selected graph: `pipeline['cuda'](...)`, `pipeline['python'](...)`.

    A receiver-flow method graph binds its receiver into the call
    (`h.pipeline['cuda'](...)` -- the bracket on the bound form carries the
    bound receiver the same way the bound call does).
    """

    def __init__(self, graph: GraphKernel, selector: object,
                 instance: object = None) -> None:
        self._graph: GraphKernel = graph
        self._instance: object = instance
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

    def __getitem__(self, item: object) -> "_GraphCall":
        """A second bracket on an already-selected graph, or the misspelling a reader means.

        `pipeline['cuda'][(4,)]` looks like a kernel call's two brackets, and the
        second one is a WORK SIZE here as surely as it is on a kernel -- but a
        graph has no work size of its own (the body's node brackets freeze the
        geometry), so the old answer was `TypeError: '_GraphCall' object is not
        subscriptable`, which names no cause. The graph-level spelling for a
        work size does not exist; the message names that and points at the
        spelling that does. A string still re-selects (backend then device),
        which is what `pipeline['cuda']['0']`'s shape asks for.
        """
        if not isinstance(item, str):
            raise ValueError(
                f"a graph has no work size of its own ({item!r} reads as one): the "
                f"brackets belong to the kernel calls inside the body, spelled "
                f"`kernel[(blocks, threads)](...)` there -- and this graph call "
                f"already selected '{self._backend or 'a backend'}', so a second "
                f"bracket cannot add a launch shape")
        backend, device = self._backend, self._device
        # Re-parse the selector, keeping the first bracket's choices where the
        # second does not name them.
        parsed = _GraphCall(self._graph, item, self._instance)
        parsed._backend = parsed._backend or backend
        parsed._device = parsed._device if parsed._backend else device
        return parsed

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self._graph._invoke(args, kwargs, nonblocking=False,
                                   backend=self._backend, device=self._device,
                                   instance=self._instance)

    def launch(self, *args: object, **kwargs: object) -> Future:
        result: object = self._graph._invoke(args, kwargs, nonblocking=True,
                                             backend=self._backend,
                                             device=self._device,
                                             instance=self._instance)
        if not isinstance(result, Future):
            raise RuntimeError("the graph's non-blocking launch answered no future")
        return result


class _BoundGraphMethod:
    """A method graph bound to its receiver: `obj.pipeline(...)`.

    Reached through `GraphKernel.__get__`. The receiver travels with every
    call: a receiver-flow method graph feeds its body's `self.<kernel>`
    nodes from it, and the executor packs the instance's members per call.
    It carries `__self__` the way a python `MethodType` does, so tests and
    callers can read what it bound.
    """

    def __init__(self, graph: GraphKernel, receiver: object) -> None:
        self._graph: GraphKernel = graph
        self.__self__: object = receiver

    @property
    def __func__(self) -> "GraphKernel":
        """The graph the bound form wraps (a `MethodType` answers the same way).

        A caller holding only the bound form reaches the graph's own surface through
        it -- `bound.__func__[backend](...)`, `bound.__func__._name` -- exactly as the
        kernel side's `_BoundKernelMethod.__func__` does. CPython 3.12 leaves a
        `classmethod`-wrapped graph's descriptor access answering this bound form
        where 3.13+ answers a real `method` whose `__func__` is the graph, so without
        this the same spelling worked on one interpreter and raised on the other.
        """
        return self._graph

    def __repr__(self) -> str:
        return f"<bound graph {self._graph._name} of {self.__self__!r}>"

    def __call__(self, *args: object, **kwargs: object) -> object:
        backend, device = self._graph._probe()
        return self._graph._invoke(args, kwargs, nonblocking=False,
                                   backend=backend, device=device,
                                   instance=self.__self__)

    def launch(self, *args: object, **kwargs: object) -> Future:
        backend, device = self._graph._probe()
        result: object = self._graph._invoke(args, kwargs, nonblocking=True,
                                             backend=backend, device=device,
                                             instance=self.__self__)
        if not isinstance(result, Future):
            raise RuntimeError("the graph's non-blocking launch answered no future")
        return result

    def __getitem__(self, item: object) -> "_GraphCall":
        return _GraphCall(self._graph, item, self.__self__)
