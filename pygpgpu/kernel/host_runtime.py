"""Host-side support for the dual-sided builtins in ``builtins.py``.

The builtin functions are the user-facing API and nothing else lives there. What they need
in order to run in the interpreter is here:

* the per-thread frame the ``python`` backend installs for one launch, so two concurrent
  launches never see each other's work item, and
* the small helpers their bodies are made of (reading a work item, a launch extent, and
  one flat read-modify-write for the atomics).

A device backend never executes any of this: it emits the corresponding OpenCL C or CUDA
call instead (see ``device_builtins.py``).
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Optional, Tuple, TYPE_CHECKING, Union

if TYPE_CHECKING:
    # The frame is owned by the python backend, which imports this module -- naming it
    # here would close the cycle, so the annotations below are strings.
    import numpy as np
    from .python_backend import PythonFrame

# Installed by the python backend for the duration of one kernel call, on the calling
# thread only.
_FRAME = threading.local()


def set_host_frame(frame: Optional["PythonFrame"]) -> None:
    """Install the active python-backend frame for this thread (None clears it)."""
    _FRAME.frame = frame


def get_host_frame() -> Optional["PythonFrame"]:
    """The frame installed by the python backend on this thread, or None."""
    return getattr(_FRAME, "frame", None)


def _dimension(dim: object, what: str) -> int:
    """Validate a work-size dimension argument.

    A `ValueError`, not a SyntaxError: this check runs at LAUNCH time on the python
    backend, where `dim` may be a runtime value (a variable, a call result) the
    translator never saw -- the device side refused a constant dim at translation
    (`_emit_builtin`'s own message), and this is the runtime counterpart of
    `device_builtins.index.dim_component`'s ValueError for the same fact.
    """
    if not isinstance(dim, int) or isinstance(dim, bool) or dim not in (0, 1, 2):
        raise ValueError(
            f"{what}(dim) requires a dimension of 0, 1 or 2, got {dim!r}") from None
    return dim


def require_frame(what: str) -> "PythonFrame":
    """The current launch's frame, or a message explaining why there is none."""
    frame: Optional["PythonFrame"] = get_host_frame()
    if frame is None:
        raise SyntaxError(
            f"{what}() is only available inside a @kernel function body: on a device "
            f"backend it maps to a device builtin, and on the python backend it needs the "
            f"work item of the launch being run serially") from None
    return frame


def work_item(dim: int, what: str) -> int:
    """The global id of the current work item along ``dim``."""
    frame: "PythonFrame" = require_frame(what)
    axis: int = _dimension(dim, what)
    if frame.coords is None:
        raise SyntaxError(
            f"{what}({axis}) has no meaning in a serial python run: the python backend "
            f"executes a magic-loop kernel as one plain call, so there is no current work "
            f"item. Use the loop variable instead (the magic loop gives the same index).") from None
    if axis >= len(frame.coords):
        raise ValueError(
            f"{what}({axis}) is out of range: this launch has {len(frame.coords)} "
            f"work-size dimension(s)")
    return frame.coords[axis]


def local_extent(dim: int, what: str) -> int:
    """How many work items a group holds along ``dim``."""
    frame: "PythonFrame" = require_frame(what)
    axis: int = _dimension(dim, what)
    return frame.local_size[axis] if axis < len(frame.local_size) else 1


def work_size_extent(dim: int, what: str) -> Tuple[int, int]:
    """The (global, local) extents of the launch along ``dim``."""
    frame: "PythonFrame" = require_frame(what)
    axis: int = _dimension(dim, what)
    if axis >= len(frame.global_size):
        raise ValueError(
            f"{what}({axis}) is out of range: this launch has {len(frame.global_size)} "
            f"work-size dimension(s); declare the domain with @kernel(domain=...) or pass a "
            f"(global, local) bracket")
    return (frame.global_size[axis],
            frame.local_size[axis] if axis < len(frame.local_size) else 1)


def _flat_position(array: "np.ndarray[Any, Any]", index: Union[int, Tuple[int, ...]]) -> int:
    """The flat offset an atomic's index names.

    A tuple (`atomic_add(a, (i, j), v)`) is row-major flattening over the array's real
    shape, matching what the translator emits for the same call; a scalar is already flat.
    """
    if isinstance(index, tuple):
        shape: Tuple[int, ...] = tuple(int(s) for s in getattr(array, "shape", ()))
        if len(index) > len(shape):
            raise SyntaxError(
                f"this array has {len(shape)} dimension(s), so it cannot be indexed with "
                f"{len(index)}") from None
        offset: int = 0
        for axis, position in enumerate(index):
            offset = offset * int(shape[axis]) + int(position)
        return offset
    return int(index)


def atomic_in_place(array: "np.ndarray[Any, Any]",
                    index: Union[int, Tuple[int, ...]],
                    apply: Callable[[object], object]) -> object:
    """Read-modify-write one element of ``array`` and return the previous value.

    ``index`` is a *flat* offset, because that is what the device code means: the emitted
    call is ``atomicAdd(&arr[i], v)`` on a raw pointer, with no notion of the array's
    declared rank. Indexing a multi-dimensional array directly would address axis 0
    instead, so the buffer is flattened first -- and, being a view of a contiguous array,
    the write still lands in the caller's data.

    A NEGATIVE offset is dropped, which is what every device does: the emitted device code
    indexes the raw buffer, so a negative offset there lands in whatever the allocator put
    before the buffer and the store is simply lost. Letting numpy answer instead wrote
    through its wrap-around into the bytes BEFORE the caller's view -- `atomic_add(bins,
    -2, 1)` on an 8-element view of a 24-element buffer modified `big[14]`, data the caller
    never handed to the kernel (K-20). The interpreter must not corrupt memory the device
    would leave alone; a zero is returned so a caller reading the previous value gets a
    number rather than an exception the device never raises.
    """
    store: object = array
    if getattr(array, "ndim", 1) > 1:
        store = array.reshape(-1)
    position: int = _flat_position(array, index)
    if position < 0:
        return 0
    previous: object = store[position]
    store[position] = apply(previous)
    return previous
