from __future__ import annotations

import threading
from ctypes import pointer
from typing import List, Dict, Tuple, Optional
from typing_extensions import override

from ..driver import (
    CL, CLInfo, IntEnum,
    cl_platform_id,
    cl_device_type,
    cl_uint,
    cl_device_id,
    cl_platform_info
)

from .clobject import CLObject
from .device import Device
from .context import Context
from .program import Program
from .build_options import BuildOptions


class Platform(CLObject):

    def __init__(self, id:cl_platform_id):
        CLObject.__init__(self, id)
        self.__n_devices:int = 0
        # Whether the device count was asked for. A count of 0 is a real answer -- an
        # ICD whose only backend is unusable -- so the count alone cannot double as the
        # "not asked yet" marker (see n_devices).
        self.__queried:bool = False
        self.__devices:Tuple[Device, ...] = ()
        self.__default_context:Optional[Context] = None
        # The device list is fetched lazily, and two threads reaching it at once both ran
        # `clGetDeviceIDs` for the same platform. That is not a slow path that merely
        # repeated work: the driver answers the second concurrent enumeration with
        # `CL_DEVICE_NOT_FOUND`, so a thread launching a kernel while another thread was
        # compiling one failed with "no OpenCL devices that matched device_type were found"
        # on a machine that plainly had a device. The fetch is one critical section instead,
        # so the second thread waits and then sees the finished tuple.
        self.__device_lock = threading.RLock()
        # Extension entry points resolved through
        # clGetExtensionFunctionAddressForPlatform, keyed by function name.
        # `False` is the "not resolved yet" marker; a resolved-but-absent
        # extension stores None (see extension_function_for).
        self.__extension_functions:Dict[str, object] = {}
    
    @property
    def extensions(self)->List[str]:
        return self.__getattr__("extensions").split(" ")
    
    @property
    def n_devices(self)->int:
        with self.__device_lock:
            # A platform that enumerates no device is a normal state, not a failure: an
            # ICD can be installed with its only backend unusable (Mesa's rusticl without
            # a render node, an NVIDIA ICD under WSL whose libnvidia-opencl stub exports
            # no entry points). `clGetDeviceIDs` answers such a platform with
            # `CL_DEVICE_NOT_FOUND`, and letting that raise marked the whole OpenCL
            # backend unavailable -- the probe walks every platform and one empty one
            # was enough to hide a working device on the next. An empty answer is 0, and
            # it is cached as an answer: a count of 0 is a fact, so asking again on every
            # read would put a driver call under each device walk.
            if not self.__queried:
                n_devices = cl_uint()
                try:
                    CL.clGetDeviceIDs(self._id, cl_device_type.CL_DEVICE_TYPE_ALL, 0, None, pointer(n_devices))
                    self.__n_devices = n_devices.value
                except RuntimeError:
                    self.__n_devices = 0
                self.__queried = True

        return self.__n_devices

    def __fetch_devices(self):
        with self.__device_lock:
            if self.__devices:
                return

            n_devices = self.n_devices
            devices = []
            if n_devices:
                device_ids = (cl_device_id * n_devices)()
                CL.clGetDeviceIDs(self.id, cl_device_type.CL_DEVICE_TYPE_ALL, n_devices, device_ids, None)
                for device_id in device_ids:
                    device = Device(cl_device_id(device_id), self)
                    devices.append(device)

            self.__devices = tuple(devices)

    @property
    def devices(self)->Tuple[Device]:
        self.__fetch_devices()
        return self.__devices
    
    @property
    def default_context(self)->Context:
        with self.__device_lock:
            if self.__default_context is None:
                self.__default_context = Context(*self.devices)

        return self.__default_context
    
    def create_context(self, *devices)->Context:
        if not devices:
            devices = self.devices

        for device in devices:
            if device.platform != self:
                raise ValueError(f"{device} is not in {self}")

        return Context(*devices)
    
    def compile(self,
        file_name:str,
        includes:Optional[List[str]] = None,
        defines:Optional[Dict[str, object]] = None,
        single_precision_constant:bool=False,
        denorms_are_zero:bool=False,
        fp32_correctly_rounded_divide_sqrt:bool=False,
        opt_disable:bool=False,
        strict_aliasing:bool=False,
        uniform_work_group_size:bool=False,
        no_subgroup_ifp:bool=False,
        mad_enable:bool=False,
        no_signed_zeros:bool=False,
        unsafe_math_optimizations:bool=False,
        finite_math_only:bool=False,
        fast_relaxed_math:bool=False,
        w:bool=False,
        Werror:bool=False,
        cl_std:Optional[float]=None,
        kernel_arg_info:bool=False,
        g:bool=False,
        create_library:bool=False,
        enable_link_options:bool=False,
        x_spir:bool=False,
        spir_std:Optional[float]=None,
        type_checked:bool=False,
        options:Optional[BuildOptions]=None
    )->Program:
        return self.default_context.compile(
            file_name, includes, defines,
            single_precision_constant,
            denorms_are_zero,
            fp32_correctly_rounded_divide_sqrt,
            opt_disable,
            strict_aliasing,
            uniform_work_group_size,
            no_subgroup_ifp,
            mad_enable,
            no_signed_zeros,
            unsafe_math_optimizations,
            finite_math_only,
            fast_relaxed_math,
            w,
            Werror,
            cl_std,
            kernel_arg_info,
            g,
            create_library,
            enable_link_options,
            x_spir,
            spir_std,
            type_checked,
            options
        )
    
    @override
    @staticmethod
    def _prefix()->str:
        return "CL_PLATFORM"

    @override
    @staticmethod
    def _get_info_func()->object:
        return CL.clGetPlatformInfo

    @override
    @staticmethod
    def _info_types_map()->Dict[IntEnum, type]|None:
        return CLInfo.platform_info_types

    @override
    @staticmethod
    def _info_enum()->type|None:
        return cl_platform_info
    
    @override
    @staticmethod
    def _release_func()->object:
        return None

    def extension_function_for(self, name:str)->Optional[object]:
        """The platform's callable for one extension entry point, or None.

        `cl_khr_command_buffer`'s functions are NOT in the ICD loader's export
        table: an extension's entry points are fetched per platform through
        `clGetExtensionFunctionAddressForPlatform`, and a platform that does
        not implement the extension answers NULL. The returned address is
        bound with the signature table's ctypes types once and cached on the
        platform (a resolution is a driver call; the answer is stable for the
        platform's lifetime).
        """
        cached:Optional[object] = self.__extension_functions.get(name, False)
        if cached is not False:
            return cached  # False = not yet resolved; None = resolved, absent

        from ctypes import CFUNCTYPE, cast
        from ..driver.clinfo import CLInfo
        signature:Optional[Dict[str, object]] = CLInfo.func_signatures.get(name)
        if signature is None:
            raise KeyError(f"no signature table entry for the extension function '{name}'")

        address = CL.clGetExtensionFunctionAddressForPlatform(self.id, name.encode("utf-8"))
        function:Optional[object] = None
        if address:
            # The signature table's argtypes/restype make the bound pointer a
            # checked callable, the same contract bind_entry_point gives a
            # core entry point.
            proto = CFUNCTYPE(signature["restype"],
                              *list(signature["args"].values()))
            function = cast(address, proto)
        self.__extension_functions[name] = function
        return function
