from __future__ import annotations
import platform
import shutil
import glob
import os

from ctypes import c_int, c_void_p, pointer, CDLL
from typing import List, Optional
from ...utils import initial_print_info
from ...driver_binding import (
    DriverMetaBase,
    bind_entry_point,
    call_trace,
    make_init_hooks,
    pre_bind_entry_points,
    resolve_call_arguments,
)

from .nvrtcinfo import NVRTCInfo
from .nvrtctypes import nvrtcResult

# Same background-initialization contract as the CUDA driver (see cuda.py): the compiler
# is initialized off the import path, and `Func.__call__` waits for it. Both functions are
# private -- the backend package starts the thread when it is imported, and a caller never
# asks for the initialization or waits for it explicitly. The hooks' machinery is shared
# with the other backends' drivers -- see driver_binding.py.


class MetaNVRTC(DriverMetaBase):

    _dll_cache = None
    _func_map = {}
    _signature_table = NVRTCInfo.func_signatures
    # The exception init() hit when the machine has no CUDA toolkit (usually the
    # FileNotFoundError for nvcc.exe / the nvrtc dll). Diagnostic only: every real call
    # re-raises what the loader itself raises, so nothing here can make a broken setup
    # look usable.
    last_init_error:Optional[BaseException] = None

    @staticmethod
    def nvrtc_lib_path():
        system = platform.system()
        if system == "Windows":
            nvcc_path:str = shutil.which("nvcc.exe")
            if not nvcc_path:
                raise FileNotFoundError("nvcc.exe")
            
            nvcc_folder:str = os.path.dirname(nvcc_path).replace("\\", "/")
            nvrtc_candidates:List[str] = glob.glob(nvcc_folder + "/nvrtc64_*.dll")
            if not nvrtc_candidates:
                raise FileNotFoundError("nvrtc64_*.dll")
            
            lib_name = max(nvrtc_candidates)
        elif system == "Linux":
            # The toolkit's runtime package ships a versioned SONAME
            # (libnvrtc.so.12, libnvrtc.so.13 ...); the unversioned name needs the
            # dev package, so the versioned ones are probed first. /usr/local/cuda
            # is scanned explicitly because its lib folder is not always on the
            # loader's default search path, and the pip nvidia-cuda-nvrtc-cu12
            # package keeps its copies under site-packages/nvidia/cuda_nvrtc/lib,
            # which no loader looks at either -- the full path is what finds them.
            import glob as _glob

            from ...utils import nvidia_package_libraries

            candidates:List[str] = sorted(_glob.glob("/usr/local/cuda/lib64/libnvrtc.so*"), reverse=True)
            candidates.extend(sorted(_glob.glob("/usr/local/cuda/lib/libnvrtc.so*"), reverse=True))
            # A pip install is the common Linux arrangement, so its exact path is
            # preferred over a bare name the loader may not resolve.
            candidates = nvidia_package_libraries(["libnvrtc"]) + candidates
            candidates.extend(["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11"])
            lib_name = candidates[-1]
            for candidate in candidates:
                if "/" in candidate:
                    if os.path.isfile(candidate):
                        lib_name = candidate
                        break
                else:
                    lib_name = candidate
                    break
        elif system == "Darwin":  # macOS
            lib_name = "libnvrtc.dylib"
        else:
            raise RuntimeError(f"unsupported operating system: {system}")
        
        return lib_name
    
    @staticmethod
    def dll():
        if MetaNVRTC._dll_cache is None:
            MetaNVRTC._dll_cache = CDLL(MetaNVRTC.nvrtc_lib_path())

        return MetaNVRTC._dll_cache


class NVRTC(metaclass=MetaNVRTC):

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

            if NVRTC.print_call:
                print(call_trace(self.name, args, kwargs), end="", flush=True)

            func = self._func
            if func is None:
                func_info = NVRTCInfo.func_signatures[self.name]
                func = bind_entry_point(MetaNVRTC.dll(), self.name, func_info)
                self._func = func
                self._func_info = func_info
            else:
                func_info = self._func_info
            args, args_names = resolve_call_arguments(args, kwargs, func_info)

            return_value = func(*args)
            error_code = nvrtcResult.NVRTC_SUCCESS
            restype = func_info["restype"]
            if restype == c_int:
                if return_value != 0:
                    try:
                        return_value = nvrtcResult(return_value)
                        error_code = return_value
                    except Exception:
                        pass
            elif restype == c_void_p:
                return_value = c_void_p(return_value)
            
            if NVRTC.print_call:
                print(f"->{return_value}", flush=True)

            if NVRTC.check_error:
                if "errcode_ret" in func_info["args"]:
                    if args_names is None:
                        args_names = list(func_info["args"].keys())

                    idx = args_names.index("errcode_ret")
                    error_code = nvrtcResult(args[idx].contents.value)

                if error_code != nvrtcResult.NVRTC_SUCCESS:
                    raise RuntimeError(f"{error_code}")

            return return_value

    @staticmethod
    def init():
        """Pre-bind the compiler's entry points, once, at import time.

        A toolkit the machine does not have must not fail the import: the entries are
        bound lazily anyway (`Func.__call__` loads them on first use), so a missing DLL
        here only means "nothing to pre-bind". The error is recorded for the diagnostic
        (last_init_error) and every real call then re-raises what the loader itself
        raises -- nothing can make a broken setup look usable, and nothing is printed:
        the device probe walks this backend on machines that never compile CUDA, and
        a missing toolkit is not a warning.
        """
        error = pre_bind_entry_points(MetaNVRTC.dll, NVRTCInfo.func_signatures)
        if error is not None:
            MetaNVRTC.last_init_error = error

        # preheat -- through the raw dll, NOT through Func.__call__: init itself runs on
        # the background thread, and Func waits for init, so going through Func here
        # would wait for itself.
        try:
            major = c_int(0)
            minor = c_int(0)
            ptr_major = pointer(major)
            ptr_minor = pointer(minor)
            MetaNVRTC.dll().nvrtcVersion(ptr_major, ptr_minor)
        except BaseException as error:
            MetaNVRTC.last_init_error = error

_start_init, _wait_ready = make_init_hooks(NVRTC.init, "pygpgpu-nvrtc-init")
