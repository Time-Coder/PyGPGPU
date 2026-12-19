from __future__ import annotations
from ctypes import c_char_p, pointer
import threading
from typing import Dict, List, Optional, Set
from typing_extensions import override

from .cuobject import CUObject
from .build_options import BuildOptions
from ..driver import (
    CUDA,
    CUmodule
)
from .program_info import KernelInfo
from .nvrtc_program import NVRTCProgram
from .kernel import Kernel
from .context import Context


class Program(CUObject):

    def __init__(self, file_name:str="", includes:Optional[List[str]]=None, defines:Optional[Dict[str, object]]=None, options:Optional[BuildOptions]=None, type_checked:bool=False, nvrtc_program:Optional[NVRTCProgram]=None, prepend_code:str=""):
        self._kernels:Dict[str, Kernel] = {}
        # The kernel dict is filled lazily (see _fetch_kernels), and every thread that
        # reaches this program shares it.
        self._kernel_lock:threading.RLock = threading.RLock()
        self._type_checked:bool = type_checked
        if nvrtc_program is None:
            self._nvrtc_program:NVRTCProgram = NVRTCProgram(file_name, includes, defines, options)
        else:
            self._nvrtc_program:NVRTCProgram = nvrtc_program
        if prepend_code:
            # Text compiled ahead of the parsed source (a handwritten source's traversal
            # helper): the binary cache key folds it in, so the augmented unit never
            # loads a binary the plain source built.
            self._nvrtc_program._prepend_code = prepend_code

        program_id = CUmodule()
        ptr_program_id = pointer(program_id)
        CUDA.cuModuleLoadData(ptr_program_id, self._nvrtc_program.cubin(Context.current().device))
        CUObject.__init__(self, program_id)

    @property
    def file_name(self)->str:
        return self._nvrtc_program.file_name
    
    @property
    def base_name(self)->str:
        return self._nvrtc_program.base_name
    
    @property
    def includes(self)->List[str]:
        return self._nvrtc_program.includes
    
    @property
    def defines(self)->Dict[str, object]:
        return self._nvrtc_program.defines
    
    @property
    def options(self)->BuildOptions:
        return self._nvrtc_program.options
    
    @property
    def options_ptr(self)->c_char_p:
        return self._nvrtc_program.options_ptr
    
    @property
    def clean_code(self)->str:
        return self._nvrtc_program.clean_code

    @property
    def line_map(self)->Dict[int, str]:
        return self._nvrtc_program.line_map
    
    @property
    def related_files(self)->Set[str]:
        return self._nvrtc_program.related_files
    
    @property
    def kernel_infos(self)->Dict[str, KernelInfo]:
        return self._nvrtc_program.kernel_infos
    
    @property
    def kernel_names(self)->List[str]:
        return list(self.kernel_infos.keys())
    
    @property
    def n_kernels(self)->int:
        return len(self.kernel_infos)
    
    @property
    def kernels(self)->Dict[str, Kernel]:
        self._fetch_kernels()
        return self._kernels
    
    @property
    def structs(self)->Dict[str, type]:
        return self._nvrtc_program.structs
    
    def _fetch_kernels(self):
        # One critical section: two threads that load the same program used to resolve
        # every entry point twice and overwrite each other's handles, so a kernel a caller
        # had already resolved by name could be replaced mid-launch.
        with self._kernel_lock:
            if self._kernels:
                return

            for kernel_name, kernel_info in self.kernel_infos.items():
                kernel = Kernel(self, kernel_name)
                kernel.args = kernel_info.args
                kernel.type_checked = self._type_checked
                self._kernels[kernel_name] = kernel

    def __getattr__(self, name:str):
        if name in self.kernel_infos:
            return self.kernels[name]
        elif name in self.structs:
            return self.structs[name]
        else:
            return CUObject.__getattr__(self, name)
        
    def __getitem__(self, name:str)->Kernel:
        if name in self.kernel_infos:
            return self.kernels[name]
        elif name in self.structs:
            return self.structs[name]
        else:
            raise KeyError(
                f"the program declares no kernel or structure named {name!r} "
                f"(kernels: {', '.join(self.kernel_infos) or 'none'})")

    @override
    @staticmethod
    def _prefix()->str:
        return ""

    @override    
    @staticmethod
    def _get_info_func():
        return None


    @override    
    @staticmethod
    def _info_enum()->type|None:
        return None

    @override    
    @staticmethod
    def _release_func():
        return CUDA.cuModuleUnload
