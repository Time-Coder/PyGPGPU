from __future__ import annotations
import os
import platform

from ctypes import c_int, c_void_p, c_uint, pointer, CDLL
from typing import Optional
from ...utils import initial_print_info
from ...driver_binding import (
    DriverMetaBase,
    bind_entry_point,
    call_trace,
    make_init_hooks,
    pre_bind_entry_points,
    resolve_call_arguments,
)

from .clinfo import CLInfo
from .cltypes import ErrorCode

# Same background-initialization contract as the CUDA driver (see pygpgpu/cuda/driver/cuda.py):
# the runtime is initialized off the import path, and `Func.__call__` waits for it. Both
# functions are private -- the backend package starts the thread when it is imported, and a
# caller never asks for the initialization or waits for it explicitly.
# The hooks' machinery is shared with the other backends' drivers -- see
# driver_binding.py.


class MetaCL(DriverMetaBase):

    _dll_cache = None
    _func_map = {}
    _signature_table = CLInfo.func_signatures
    # The exception init() hit when the machine has no runtime (usually the CDLL OSError
    # for OpenCL.dll). Diagnostic only: every real call re-raises what the driver itself
    # raises, so nothing here can make a broken runtime look usable.
    last_init_error:Optional[BaseException] = None

    @staticmethod
    def opencl_lib_path():
        system = platform.system()
        
        if system == "Windows":
            return "OpenCL.dll"
        
        elif system == "Darwin":
            return "/System/Library/Frameworks/OpenCL.framework/OpenCL"
        
        elif system == "Linux":
            # Debian/Ubuntu install the loader under a machine-specific multiarch
            # directory (aarch64-linux-gnu on ARM boards), so check the machine's own
            # directories before falling back to the dynamic loader's search cache.
            triplets = {
                "x86_64": ("x86_64-linux-gnu",),
                "aarch64": ("aarch64-linux-gnu",),
                "arm64": ("aarch64-linux-gnu",),
                "armv7l": ("arm-linux-gnueabihf", "arm-linux-gnueabi"),
                "i686": ("i386-linux-gnu",),
                "riscv64": ("riscv64-linux-gnu",),
                "ppc64le": ("powerpc64le-linux-gnu",),
            }.get(platform.machine(), ())
            dirs = ["/usr/lib64", "/usr/lib", "/opt/ocl/lib"]
            dirs += ["/usr/lib/" + triplet for triplet in triplets]
            dirs += ["/lib/" + triplet for triplet in triplets]
            possible_paths = []
            for directory in dirs:
                # The unversioned name comes from the ocl-icd-dev package; the
                # versioned one is what the runtime package always installs.
                possible_paths.append(directory + "/libOpenCL.so")
                possible_paths.append(directory + "/libOpenCL.so.1")
            for path in possible_paths:
                if os.path.exists(path):
                    return path

            # Let the loader cache name the soname when no checked file exists.
            from ctypes.util import find_library
            found = find_library("OpenCL")
            if found:
                return found
            return "libOpenCL.so.1"
    
    @staticmethod
    def dll():
        if MetaCL._dll_cache is None:
            MetaCL._dll_cache = CDLL(MetaCL.opencl_lib_path())

        return MetaCL._dll_cache


class CL(metaclass=MetaCL):

    print_call:bool = False
    print_info:bool = initial_print_info()
    check_error:bool = True

    class Func:

        def __init__(self, name:str):
            self.name = name
            # The bound ctypes entry point, resolved once (see cuda.py's Func for why).
            self._func = None
            self._func_info = None

        def __call__(self, *args, **kwargs):
            # The one synchronization point with the background initialization (see cuda.py).
            _wait_ready()

            if CL.print_call:
                print(call_trace(self.name, args, kwargs), end="", flush=True)

            func = self._func
            if func is None:
                func_info = CLInfo.func_signatures[self.name]
                func = bind_entry_point(MetaCL.dll(), self.name, func_info)
                self._func = func
                self._func_info = func_info
            else:
                func_info = self._func_info
            args, args_names = resolve_call_arguments(args, kwargs, func_info)

            return_value = func(*args)
            error_code = ErrorCode.CL_SUCCESS
            restype = func_info["restype"]
            if restype == c_int:
                # Only a failing status needs the enum; a successful call answers 0.
                if return_value != 0:
                    try:
                        return_value = ErrorCode(return_value)
                        error_code = return_value
                    except Exception:
                        pass
            elif restype == c_void_p:
                return_value = c_void_p(return_value)
            
            if CL.print_call:
                print(f"->{return_value}", flush=True)

            if CL.check_error:
                if "errcode_ret" in func_info["args"]:
                    if args_names is None:
                        args_names = list(func_info["args"].keys())

                    idx = args_names.index("errcode_ret")
                    error_code = ErrorCode(args[idx].contents.value)

                if error_code != ErrorCode.CL_SUCCESS:
                    if error_code in func_info["errors"]:
                        raise RuntimeError(f"{error_code}: {func_info['errors'][error_code]}")
                    else:
                        raise RuntimeError(f"{error_code}: unknown error.")

            return return_value

    @staticmethod
    def init():
        """Pre-bind the driver's entry points, once, at import time.

        A runtime the machine does not have must not fail the import: the entries are
        bound lazily anyway (`Func.__call__` loads them on first use), so a missing DLL
        here only means "nothing to pre-bind". The error is recorded for the diagnostic
        and every real call then re-raises what the driver itself raises -- nothing can
        make a broken runtime look usable.
        """
        error = pre_bind_entry_points(MetaCL.dll, CLInfo.func_signatures)
        if error is not None:
            MetaCL.last_init_error = error
            return

        # preheat -- through the raw dll, NOT through Func.__call__: init itself runs
        # on the background thread, and Func waits for init, so going through Func
        # here would wait for itself.
        try:
            n_platforms = c_uint()
            ptr_n_platforms = pointer(n_platforms)
            MetaCL.dll().clGetPlatformIDs(0, None, ptr_n_platforms)
        except BaseException as error:
            MetaCL.last_init_error = error

_start_init, _wait_ready = make_init_hooks(CL.init, "pygpgpu-opencl-init")
