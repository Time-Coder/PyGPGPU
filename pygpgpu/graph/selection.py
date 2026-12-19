# The OpenCL device resolution and the executor-cache signatures a @graph
# decorator reaches for.
#
# The graph's device selection spells OpenCL's two numberings: the flat
# cross-platform device list `list_devices` uses (a probe walks it for the
# first platform that carries the command-buffer extension) and a bracket
# selector's device index/name. Both live here so the decorator keeps no
# OpenCL-shaped knowledge of its own. The two signature functions are the
# executor cache's keys -- what a graph freezes (arrays by dtype and shape;
# scalars by type, or by VALUE where the backend bakes them) -- so they sit
# beside the selection they serve.
from __future__ import annotations

from typing import List, Optional, Set, Tuple, cast

import numpy as np

from .scene_binding import is_scene as _is_scene
from ..rt.scene import Scene


def _signature_of_instance(instance: object) -> str:
    """The receiver-member shapes a receiver-flow executor is cached against.

    The executor binds graph-owned buffers sized by the first call's member
    arrays and a struct typed by the first call's members, so a
    differently-sized member array is a different instantiation -- the same
    rule a differently-sized parameter follows. Scalars enter by type (the
    struct's field widths are the members' own), so an instance whose
    same-named member carries a different width instantiates another
    executor rather than silently misbinding.
    """
    names: Set[str] = set(vars(instance))
    names.update(name for name in vars(type(instance))
                 if not name.startswith("_"))
    parts: List[str] = []
    for name in sorted(names):
        try:
            value: object = getattr(instance, name)
        except AttributeError:
            continue
        if isinstance(value, np.ndarray):
            parts.append(f"{name}={value.dtype.str}{value.shape}")
        elif isinstance(value, (bool, int, float)):
            parts.append(f"{name}={type(value).__name__}")
    return ("|receiver:" + "|".join(parts)) if parts else ""


def _scene_part(value: Scene, backend: str) -> str:
    """The cache-key part one ``rt.Scene`` graph parameter contributes."""
    from .scene_binding import scene_signature

    return scene_signature(value, backend)


def _signature_of(values: Tuple[object, ...], backend: str = "") -> str:
    """The per-call signature a graph executor is cached against: dtypes and shapes.

    Two calls with the same signature share one instantiated graph (values are
    updated per call); a changed dtype or a changed shape instantiates another.
    Scalars enter by their python type, arrays by dtype and shape -- the exact
    parts a graph bakes in (the scalar SLOTS are fixed-width carriers, the
    buffers are fixed-size device allocations). An ``rt.Scene`` enters by what a
    graph freezes about it (``scene_binding.scene_signature``): its buffer sizes
    and its primitive layout, never the content a per-call refresh carries.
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
        elif _is_scene(value):
            parts.append(_scene_part(cast(Scene, value), backend))
        else:
            parts.append(type(value).__name__)
    return "|".join(parts)


def _signature_of_frozen(values: Tuple[object, ...], backend: str = "") -> str:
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
        elif _is_scene(value):
            parts.append(_scene_part(cast(Scene, value), backend))
        else:
            parts.append(type(value).__name__)
    return "|".join(parts)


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


def _graph_device_index(backend: str, device: Optional[str]) -> Optional[int]:
    """The device INDEX one default-device entry's device half resolves to.

    The kernel walk (`devices._graph_target`) answers the selector's own
    spelling (``"0"``, a name substring, or None); the graph's executor
    cache and context resolution speak indexes -- the backend's own device
    numbering for cuda/hip, the flat cross-platform numbering for opencl.
    None stays None (the backend's first device).
    """
    if device is None or not device.strip():
        return None
    if backend == "opencl":
        return _opencl_device_index_for(device)
    from ..kernel.decorator.devices import _resolve_device
    device_obj: object = _resolve_device(backend, device)[0]
    if backend == "cuda":
        from ..cuda.oop.devices import Devices
        devices: "List[object]" = list(Devices)
    else:
        from ..hip.oop.devices import Devices as HipDevices
        devices = list(HipDevices)
    for index, candidate in enumerate(devices):
        if candidate is device_obj:
            return index
    raise ValueError(f"{backend} device '{device}' not found")
