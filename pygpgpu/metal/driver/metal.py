"""The Metal backend's ctypes driver layer, shaped like the OpenCL and CUDA drivers.

The runtime (Metal.framework / libobjc) is initialized on a background thread
started at import: `import pygpgpu.metal` does not block on the framework load.
Every driver call goes through `Func.__call__`, which waits for that
initialization to finish before touching the driver -- the wait is the whole
synchronization story, and nothing else needs to know. Both `_start_init` and
`_wait_ready` are private: the backend package starts the thread when it is
imported, and a caller never asks for the initialization or waits for it
explicitly.

A machine without Metal (any non-Apple machine, and Mac virtual machines) fails
the CDLL load in `init()`; the failure is recorded in `MetaMetal.last_init_error`
instead of raised, exactly like the CUDA/HIP/OpenCL drivers record theirs. That
is what lets `import pygpgpu.metal` succeed everywhere and the backend probe
answer "unavailable" without an exception escaping the import.

Metal's device API is Objective-C, so device/queue/buffer/library calls do not
go through a flat signature table: the oop layer sends them as messages through
the `objc` bridge (objc_msgSend). The C entry points Metal does export
(`MTLCreateSystemDefaultDevice`, `MTLCopyAllDevices`) are the ones that follow
the `Func` pattern here.
"""
from __future__ import annotations

import os

from typing import Callable, Dict, Optional
from ctypes import CDLL, c_size_t, c_void_p

from .objc import ObjC
from ...utils.print_info import initial_print_info
from ...driver_binding import make_init_hooks

# The same background-initialization contract as every other driver (see the
# module docstring): one event, one thread, one lock.
# The hooks' machinery is shared with the other backends' drivers -- see
# driver_binding.py; the hooks are bound at the bottom of this module, after
# the module-level `init` is defined.

# Metal.framework lives at a fixed path on macOS.
METAL_FRAMEWORK:str = "/System/Library/Frameworks/Metal.framework/Metal"


class MetaMetal(type):
    """The driver entry points and the recorded init error, per the driver contract."""

    # The verbose switch every other backend's driver carries (CL.print_info,
    # NVRTC.print_info, MetaHIP.print_info): compile/load/copy/launch messages
    # print only when it is set. It starts from the process-wide default in
    # utils/print_info.py, so `config.print_info = False` silences Metal the
    # same way it silences the other backends.
    print_info:bool = initial_print_info()

    __dll = None
    # The exception init() hit when the machine has no runtime (the CDLL OSError
    # for Metal.framework on a non-Apple machine). Diagnostic only: every real
    # call re-raises whatever the driver itself raises, so nothing here can make
    # a broken runtime look usable.
    last_init_error:Optional[BaseException] = None

    @staticmethod
    def dll():
        if MetaMetal.last_init_error is not None:
            # init() recorded a failure (no framework, or the paravirtual-runner
            # quarantine): re-raise it as the driver's own load failure instead of
            # handing a None handle into bind_entry_point, which would surface as a
            # bare AttributeError one frame deeper. The other drivers' contracts --
            # "the failure surfaces at the call with the driver's own error" -- are
            # the shape this keeps. The RECORDED object is re-raised as-is -- the
            # CDLL's OSError keeps its `errno`/`filename`, and a recorded non-OSError
            # (the quarantine's RuntimeError) keeps its own type: wrapping either into
            # `OSError(str(...))` dropped the attributes and turned every caller's
            # `except OSError` (the probe's, devices.py's) into a miss.
            raise MetaMetal.last_init_error from None
        if MetaMetal.__dll is None:
            MetaMetal.__dll = CDLL(METAL_FRAMEWORK)
        return MetaMetal.__dll

    def __getattr__(self, name:str)->Callable:
        """Resolve an unknown name into a lazily bound C entry point.

        Deliberately table-OPEN, unlike the other drivers (`DriverMetaBase._signature_table`):
        Metal's C symbols are discovered at runtime, and an unknown name still binds as
        a `c_void_p` call -- `device_ids()` leans on `MTLCopyAllDevices` resolving on one
        runtime and the DLL refusing it on an older one. A misspelled symbol therefore
        fails at the CALL (the CDLL's AttributeError names the missing export) rather
        than at the attribute read, which is the honest order for a framework whose
        surface this layer does not freeze.
        """
        if name not in MTL.func_signatures:
            MTL.func_signatures[name] = {"args": {}, "restype": c_void_p}
        return MTL.Func(name)


class MTL(metaclass=MetaMetal):
    """The Metal C entry points, named after the symbols of Metal.framework.

    Device/queue/buffer/library handles are plain c_void_p at this layer; the
    oop layer wraps them and speaks the Objective-C API through `objc`.
    """

    print_call:bool = False
    check_error:bool = True

    # The C entry points, with their real signatures. `MTLCopyAllDevices` exists
    # on macOS only; a probe on another platform fails earlier, at the CDLL.
    func_signatures:Dict[str, Dict[str, object]] = {
        # id<MTLDevice> MTLCreateSystemDefaultDevice(void)
        "MTLCreateSystemDefaultDevice": {"args": {}, "restype": c_void_p},
        # NSArray<id<MTLDevice>> *MTLCopyAllDevices(void)  (macOS only)
        "MTLCopyAllDevices": {"args": {}, "restype": c_void_p},
    }

    class Func:
        """One C entry point of Metal.framework, resolved and cached like CL.Func."""

        def __init__(self, name:str):
            self.name = name

        def __call__(self, *args, **kwargs):
            # The one synchronization point with the background initialization: a
            # call made before it finished simply waits for it, then runs (or
            # fails with the driver's own error, if the runtime is missing).
            _wait_ready()

            func_info = MTL.func_signatures[self.name]
            if "dll_func" not in func_info:
                func = getattr(MetaMetal.dll(), self.name)
                func.argtypes = list(func_info["args"].values())
                func.restype = func_info["restype"]
                func_info["dll_func"] = func
            else:
                func = func_info["dll_func"]

            current_n_args:int = len(args)
            target_n_args:int = len(func_info["args"])
            if current_n_args < target_n_args:
                args = list(args)
                args_names = list(func_info["args"].keys())
                for i in range(current_n_args, target_n_args):
                    args.append(kwargs[args_names[i]])

            return func(*args)

    @staticmethod
    def device_ids()->list:
        """Every Metal device, by handle, in the order MTLCopyAllDevices reports them.

        `MTLCopyAllDevices` is the macOS-only factory that lists every GPU, and it
        is an Objective-C factory returning an `NSArray`: the array's contents are
        reached with the two messages every NSArray answers (`count`,
        `objectAtIndex:`) through the `objc` bridge, not by walking a raw pointer
        (the array is an object, not a C array). When the entry point is absent
        (an older runtime) the system-default device is the only one.
        """
        try:
            array = MTL.MTLCopyAllDevices()
        except AttributeError:
            array = 0
        if array:
            count = ObjC.send_int(array, "count")
            return [
                ObjC.send_ptr(array, "objectAtIndex:", (c_size_t,), index)
                for index in range(count)
            ]
        default = MTL.MTLCreateSystemDefaultDevice()
        return [default] if default else []


def init()->None:
    """Load the frameworks and preheat the runtime, ON THE BACKGROUND THREAD.

    This is the only initializer. It catches its own failure (a machine without
    Metal) and records it, so the import and the backend probe stay
    exception-free -- a broken runtime fails exactly where it is used.

    The preheat goes through the raw framework, never through the oop layer:
    init runs ON the background thread, and the oop layer's calls wait for init,
    so calling back into it here would wait for itself -- a deadlock.
    """
    try:
        if os.environ.get("PYGPGPU_RUNNER_PARAVIRTUAL", "") == "1":
            # The paravirtual-runner quarantine: record and leave, BEFORE the
            # framework is touched. Enumerating this runner's devices creates the
            # handles whose later release segfaults the interpreter (see AGENTS.md,
            # "The macOS suite cell quarantines metal"); import-time collection of
            # the metal test modules reaches here regardless of what the probe
            # decided, so the guard lives at the one place every entry crosses.
            MetaMetal.last_init_error = RuntimeError(
                "metal is quarantined on this host by PYGPGPU_RUNNER_PARAVIRTUAL")
            return
        ObjC.load()
        if ObjC.lib is None:
            # A host whose libobjc is not Apple's (GNUstep on Linux) has no Metal: the
            # bridge records why, and this records it where the device probe reads it.
            # The message names the requirement itself, so a selector that surfaces it
            # (through `Devices`) reads the same as the missing-framework case.
            MetaMetal.last_init_error = RuntimeError(
                "the Metal backend is unavailable on this machine: it needs macOS with "
                f"a real Apple GPU ({ObjC.unavailable_reason})")
            return
        MetaMetal.dll()  # raises OSError where Metal.framework is absent
        # Register the selectors the backend's oop layer uses, once. SEL values
        # are interned strings, so an early registration costs nothing at call
        # time and keeps every later send to a dict lookup.
        for name in (
            "alloc", "init", "name", "retain", "release",
            "newCommandQueue",
            "newBufferWithLength:options:",
            "newBufferWithBytesNoCopy:length:options:deallocator:",
            "newLibraryWithSource:options:completionHandler:",
            "newFunctionWithName:",
            "newComputePipelineStateWithFunction:error:",
            "setComputePipelineState:", "setBuffer:offset:atIndex:",
            "dispatchThreadgroups:threadsPerThreadgroup:",
            "commit", "waitUntilCompleted",
            # A structure's pointer member carries the buffer's GPU address in
            # its 8-byte slot (MSL reads `device T*` as an address), so the
            # launch reads it off the MTLBuffer the member's array uploaded to.
            "gpuAddress", "contents",
            # Textures and samplers: an Image argument is a texture (created
            # from a descriptor, uploaded with replaceRegion, read back with
            # getBytes) and a sampled image binds a sampler state per launch.
            "texture1DDescriptorWithPixelFormat:height:sampleCount:mipmapped:",
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            "texture3DDescriptorWithPixelFormat:width:height:depth:mipmapped:",
            "setTextureType:", "setStorageMode:", "setUsage:",
            "newTextureWithDescriptor:",
            "replaceRegion:mipmapLevel:withBytes:bytesPerRow:bytesPerImage:",
            "getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:",
            "newSamplerStateWithDescriptor:",
            "setMagFilter:", "setMinFilter:", "setSAddressMode:",
            "setTAddressMode:", "setRAddressMode:", "setNormalizedCoordinates:",
            "setTexture:atIndex:", "setSamplerState:atIndex:",
            "pushDebugGroup:", "popDebugGroup",
            "maxThreadsPerThreadgroup", "threadExecutionWidth",
            "maxThreadgroupMemoryLength", "maxBufferLength",
            "currentAllocatedSize", "registryID", "isHeadless",
            "hasUnifiedMemory", "recommendedMaxWorkingSetSize",
        ):
            ObjC.sel(name)
    except BaseException as error:  # noqa: BLE001  (the contract: record, never raise)
        MetaMetal.last_init_error = error


_start_init, _wait_ready = make_init_hooks(init, "pygpgpu-metal-init")
