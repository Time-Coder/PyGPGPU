"""Does OptiX actually work on this machine, end to end, without drawing anything?

The probe answers "the runtime is installed". This script answers the question one level
further: **can a device context be created, and does the device report an RT core?** That
is the point where the RT-capable hardware is exercised, and it fails for reasons nothing
else catches -- a driver too old for the ABI, a GPU OptiX does not support, a CUDA context
that is not current on the calling thread.

It does no rendering: create the device context, read the device property, destroy the
context. The property read is `OPTIX_DEVICE_PROPERTY_RTCORE_VERSION` (0x2005), whose answer
is 0 for a device without an RT core -- so this is the direct evidence for "the RT core is
present", separate from whether a kernel has been launched on it yet.

Run::

    python examples/22_rt_optix_context.py
"""
from __future__ import annotations

import ctypes
import sys

# Indices into `OptixFunctionTable` for ABI 118, in declaration order.
_DEVICE_CONTEXT_CREATE = 2
_DEVICE_CONTEXT_DESTROY = 3
_DEVICE_CONTEXT_GET_PROPERTY = 4
# `OPTIX_DEVICE_PROPERTY_RTCORE_VERSION` is 0x2005; the value is an unsigned int, zero for
# a device without an RT core.
_RTCORE_VERSION = 0x2005


def _function_at(table: ctypes.Array, index: int) -> int:
    """The raw function-pointer VALUE at a field, as an int ``CFUNCTYPE`` accepts."""
    pointers = ctypes.cast(ctypes.byref(table), ctypes.POINTER(ctypes.c_void_p))
    return int(pointers[index] or 0)


def main() -> int:
    from pygpgpu.rt import optix_probe

    report = optix_probe.probe()
    if not report["usable"]:
        print(f"OptiX runtime unusable: "
              f"{report.get('result_name', report['table_result'])}")
        return 1
    print(f"OptiX runtime:      {report['runtime']}")
    print(f"OptiX SDK headers:  {report['sdk_includes']}")
    print(f"ABI {report['abi_version']} function table: {report['result_name']}")

    from pygpgpu.cuda.oop.devices import Devices

    device = Devices[0]
    context = device.default_context
    # OptiX takes the CUDA context that is current on this thread, exactly as the driver
    # API does.
    context.make_current()

    result, table = optix_probe.query_function_table()
    if result != 0:
        print(f"function table: {optix_probe.result_name(result)}")
        return 1
    create_proc = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p))(_function_at(table, _DEVICE_CONTEXT_CREATE))
    destroy_proc = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(
        _function_at(table, _DEVICE_CONTEXT_DESTROY))
    get_property = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_size_t)(_function_at(table, _DEVICE_CONTEXT_GET_PROPERTY))

    handle = ctypes.c_void_p(0)
    status = create_proc(ctypes.c_void_p(context.id.value), None, ctypes.byref(handle))
    print(f"optixDeviceContextCreate on {device.name}: "
          f"{optix_probe.result_name(status)}")
    if status != 0:
        return 1
    try:
        version = ctypes.c_uint(0)
        status = get_property(handle, _RTCORE_VERSION, ctypes.byref(version),
                              ctypes.sizeof(version))
        if status == 0:
            print(f"RT core version:    {version.value}"
                  + ("  (no RT core)" if version.value == 0 else "  (hardware present)"))
        else:
            print(f"RT core property:   {optix_probe.result_name(status)}")
    finally:
        destroy_proc(handle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
