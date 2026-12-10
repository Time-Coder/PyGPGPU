from __future__ import annotations
import os
import platform

from ctypes import c_int, c_void_p, CDLL
from ...utils import initial_print_info
from ...driver_binding import (
    DriverMetaBase,
    bind_entry_point,
    call_trace,
    make_init_hooks,
    pre_bind_entry_points,
    resolve_call_arguments,
)

from .cuinfo import CUInfo
from .cutypes import CUresult

# The driver is initialized on a background thread started at import, so `import
# pygpgpu.cuda` does not block on DLL load + cuInit (which is a GIL-releasing C call and
# overlaps with whatever the importing thread does next). Every driver call goes through
# `Func.__call__`, which waits for that initialization to finish before touching the
# driver -- the wait is the whole synchronization story, and nothing else needs to know.
#
# Both functions are private: the backend package starts the thread when it is imported,
# and a caller never asks for the initialization or waits for it explicitly. The hooks'
# machinery (the event, the lock, the thread) is shared with the other backends'
# drivers -- see driver_binding.py.


class MetaCUDA(DriverMetaBase):

    _dll_cache = None
    _func_map = {}
    _signature_table = CUInfo.func_signatures

    @staticmethod
    def cuda_lib_path():
        system = platform.system()
        if system == "Windows":
            lib_name = "nvcuda.dll"
        elif system == "Linux":
            # The unversioned SONAME usually only exists in the driver's dev package;
            # the versioned one is the file the loader actually keeps, so try both.
            lib_name = "libcuda.so"
            if not os.path.isfile(lib_name):
                lib_name = "libcuda.so.1"
        elif system == "Darwin":  # macOS
            lib_name = "libcuda.dylib"
        else:
            raise RuntimeError(f"unsupported operating system: {system}")

        return lib_name

    @staticmethod
    def dll():
        if MetaCUDA._dll_cache is None:
            MetaCUDA._dll_cache = CDLL(MetaCUDA.cuda_lib_path())

        return MetaCUDA._dll_cache


class CUDA(metaclass=MetaCUDA):

    print_call:bool = False
    print_info:bool = initial_print_info()
    check_error:bool = True

    class Func:

        def __init__(self, name:str):
            self.name = name
            # The bound ctypes function, resolved on the first call and kept for the
            # lifetime of this wrapper. `bind_entry_point` consults the signature table
            # on every call otherwise, which is a dictionary lookup plus a `getattr` on
            # the DLL for a value that never changes once the runtime has loaded (the
            # DLL handle is cached by the metaclass and pre-binding fills the table at
            # init). A launch makes several driver calls, so this is on the hot path.
            self._func = None
            self._func_info = None

        def __call__(self, *args, **kwargs):
            # The one synchronization point with the background initialization: a call
            # made before it finished simply waits for it, then runs (or fails with the
            # driver's own error, if the runtime is missing).
            _wait_ready()

            if CUDA.print_call:
                print(call_trace(self.name, args, kwargs), end="", flush=True)

            func = self._func
            if func is None:
                func_info = CUInfo.func_signatures[self.name]
                func = bind_entry_point(MetaCUDA.dll(), self.name, func_info)
                self._func = func
                self._func_info = func_info
            else:
                func_info = self._func_info
            args, args_names = resolve_call_arguments(args, kwargs, func_info)

            return_value = func(*args)
            error_code = CUresult.CUDA_SUCCESS
            restype = func_info["restype"]
            if restype == c_int:
                # Only a non-zero answer can be an error, and constructing the enum is the
                # expensive half; a successful call (the common case) answers 0.
                if return_value != 0:
                    try:
                        return_value = CUresult(return_value)
                        error_code = return_value
                    except Exception:
                        pass
            elif restype == c_void_p:
                return_value = c_void_p(return_value)

            if CUDA.print_call:
                print(f"->{return_value}", flush=True)

            if CUDA.check_error and self.name not in CUInfo.no_need_check_error_funcs:
                if "errcode_ret" in func_info["args"]:
                    if args_names is None:
                        args_names = list(func_info["args"].keys())

                    idx = args_names.index("errcode_ret")
                    error_code = CUresult(args[idx].contents.value)

                if error_code != CUresult.CUDA_SUCCESS:
                    if error_code in CUInfo.error_codes:
                        raise RuntimeError(f"{error_code}: {CUInfo.error_codes[error_code]}")
                    else:
                        raise RuntimeError(f"{error_code}: unknown error.")

            return return_value

    @staticmethod
    def init():
        # A runtime the machine does not have must not fail the import: the entries are
        # bound lazily anyway (Func.__call__ loads them on first use), so a missing DLL
        # here only means "nothing to pre-bind". The error is recorded for the diagnostic
        # (last_init_error, which the device probe and _no_runtime_message read) and the
        # next real driver call fails with the same OSError it always raised -- nothing
        # is printed, because the probe walks every backend on machines that never ask
        # for this one, and a missing runtime is not a warning.
        error = pre_bind_entry_points(MetaCUDA.dll, CUInfo.func_signatures)
        if error is not None:
            MetaCUDA.last_init_error = error

        # preheat -- through the raw dll, NOT through Func.__call__: init itself runs on
        # the background thread, and Func waits for init, so going through Func here
        # would wait for itself.
        try:
            MetaCUDA.dll().cuInit(0)
        except BaseException as error:
            MetaCUDA.last_init_error = error


_start_init, _wait_ready = make_init_hooks(CUDA.init, "pygpgpu-cuda-init")
