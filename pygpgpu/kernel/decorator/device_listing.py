# Listing the devices this machine has: the `list_devices()` selector strings.
#
# `list_devices()` spells each device as `backend:<short name>` (`cuda:rtx4070laptop`,
# `opencl:cpu`, `fpga:xc7a200t`), which the selector parser accepts back. The listing
# sits beside the probe/selection module `devices.py` rather than in it: the probe
# order, the selector parsing and the resolution are one subject, naming the devices
# in the list is another.
from __future__ import annotations

from typing import List

from .device_select import short_device_name
from .devices import DEFAULT_BACKEND_ORDER, _backend_devices


def _selector_for(backend:str, devices:List[object], device:object, position:int)->str:
    """One `list_devices()` entry: `backend:<short name>`, with `:<ordinal>` when it repeats.

    The short name is `short_device_name` of the driver's device name (`rtx4070laptop`,
    `radeon610m`, `xc7a200t`), which the selector parser accepts directly. Two devices of
    one backend can share a short name (two identical GPUs); then the entries carry the
    ordinal the selector parser already understands (`name:0`, `name:1`).
    """
    short:str = short_device_name(str(getattr(device, "name", "") or "")) or str(position)
    same:bool = sum(1 for other in devices
                    if short_device_name(str(getattr(other, "name", "") or "")) == short) > 1
    if same:
        ordinal:int = sum(1 for other in devices[:position]
                          if short_device_name(str(getattr(other, "name", "") or "")) == short)
        return f"{backend}:{short}:{ordinal}"
    return f"{backend}:{short}"


def list_devices()->List[str]:
    """List all available "backend:device" selector strings, ordered by DEFAULT_BACKEND_ORDER.

    Returns a list like ["cuda:rtx4070laptop", "opencl:cpu", ...]: each entry names the
    device by its compact short name (`short_device_name` of the driver's name), and a
    short name two devices of one backend share carries `:<ordinal>`. Backends whose
    runtime is missing are skipped. Results can be passed directly to `get_device()` or
    kernel brackets.

    The FPGA backend is opt-in (not in DEFAULT_BACKEND_ORDER), so its devices are appended
    after the GPU backends when the Vitis toolchain is installed on this machine.
    """
    selectors:List[str] = []
    for backend in DEFAULT_BACKEND_ORDER:
        try:
            devices:List[object] = _backend_devices(backend)
        except Exception:
            continue
        for i, device in enumerate(devices):
            selectors.append(_selector_for(backend, devices, device, i))
    try:
        fpga_devices:List[object] = _backend_devices("fpga")
    except Exception:
        fpga_devices = []
    for i, device in enumerate(fpga_devices):
        selectors.append(_selector_for("fpga", fpga_devices, device, i))
    return selectors


def fpga_device_names()->List[str]:
    """The FPGA device names the backend can address, in list order.

    These are the names `fpga:<name>` accepts in addition to a numeric index.
    """
    try:
        return [str(device.name) for device in _backend_devices("fpga")]
    except Exception:
        return []


# The name this function had before; kept so existing call sites keep working.
available_devices = list_devices


__all__ = ["_selector_for", "list_devices", "fpga_device_names", "available_devices"]
