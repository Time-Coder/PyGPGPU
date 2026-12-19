from __future__ import annotations
from ctypes import c_char_p, pointer, c_size_t, c_char
import warnings
from typing import Dict, List, Optional, Set
from typing_extensions import override

from .cuobject import CUObject
from .build_options import BuildOptions
from ..driver import (
    NVRTC,
    nvrtcResult,
    nvrtcProgram
)
from .program_parser import ProgramParser
from .program_info import KernelInfo
from .device import Device
from ...exceptions import CompileError, CompileWarning
from ...utils import save_bin, load_bin, modify_time


class NVRTCProgram(CUObject):

    def __init__(self, file_name:str="", includes:Optional[List[str]]=None, defines:Optional[Dict[str, object]]=None, options:Optional[BuildOptions]=None, program_parser:Optional[ProgramParser]=None):
        self._ptx:Dict[Device, bytes] = {}
        self._cubin:Dict[Device, bytes] = {}

        if program_parser is None:
            self._program_parser:ProgramParser = ProgramParser()
            self._program_parser.parse(file_name, includes, defines, options)
        else:
            self._program_parser:ProgramParser = program_parser

        CUObject.__init__(self, nvrtcProgram(0))

    #: Added text -- a generated traversal helper a handwritten source calls -- compiled
    #: before the parsed code. The binary cache key folds it in (see `md5`), so a source
    #: and its augmentation never share a cached binary, and an empty augmentation
    #: leaves the key exactly as it was.
    _prepend_code:str = ""

    def _source_text(self)->str:
        """The code the compiler reads: ``_prepend_code`` (when any) and the parsed text."""
        if not self._prepend_code:
            return self._program_parser.clean_code
        return self._prepend_code + self._program_parser.clean_code

    @property
    def md5(self)->str:
        """The parser's content key, with the prepended code folded in when there is any."""
        base:str = self._program_parser.md5
        if not self._prepend_code:
            return base
        from ...utils import md5sums
        return md5sums(base + self._prepend_code)

    def _create_with_source(self)->nvrtcProgram:
        program_id = nvrtcProgram(0)
        ptr_program_id = pointer(program_id)
        # NVRTC compiles as C++; extern "C" stops kernel names being mangled; #line 1 keeps error line numbers mapped.
        source_text:str = 'extern "C" {\n#line 1\n' + self._source_text() + "\n}"
        source = c_char_p(source_text.encode("utf-8") + b"\0")
        name = c_char_p(b"<kernel>")
        NVRTC.nvrtcCreateProgram(ptr_program_id, source, name, 0, None, None)
        CUObject.__init__(self, program_id)
        return program_id

    def _build(self, device:Device, save:bool):
        try:
            if NVRTC.print_info:
                print(f"building {self._program_parser.base_name} ... ", end="", flush=True)

            n_options:int = self._program_parser.n_options
            arch_option:str = f"--gpu-architecture=sm_{device.compute_capability_major}{device.compute_capability_minor}".encode("utf-8")
            options_array:(c_char_p) = (c_char_p * (n_options + 1))(*([arch_option] + [self._program_parser.options_ptr[i] for i in range(n_options)]))
            error_code = NVRTC.nvrtcCompileProgram(self.id, n_options + 1, options_array)
            success = (error_code == nvrtcResult.NVRTC_SUCCESS)

            if NVRTC.print_info:
                print("done.", flush=True)
        except RuntimeError:
            success = False

        if success:
            ptx_size = c_size_t(0)
            ptr_ptx_size = pointer(ptx_size)
            NVRTC.nvrtcGetPTXSize(self.id, ptr_ptx_size)

            ptx = (c_char * ptx_size.value)()
            NVRTC.nvrtcGetPTX(self.id, ptx)
            self._ptx[device] = ptx.raw

            cubin_size = c_size_t(0)
            ptr_cubin_size = pointer(cubin_size)
            NVRTC.nvrtcGetCUBINSize(self.id, ptr_cubin_size)

            cubin = (c_char * cubin_size.value)()
            NVRTC.nvrtcGetCUBIN(self.id, cubin)
            self._cubin[device] = cubin.raw

            if save:
                self._save_ptx(device)
                self._save_cubin(device)

        if NVRTC.print_info and not success:
            print("error.", flush=True)

        if NVRTC.check_error:
            log_size = c_size_t(0)
            ptr_log_size = pointer(log_size)
            NVRTC.nvrtcGetProgramLogSize(self.id, ptr_log_size)

            if log_size.value > 0:
                log = (c_char * log_size.value)()
                NVRTC.nvrtcGetProgramLog(self.id, log)

                error_message = self._program_parser.format_error(log.value)
                # A successful build can still log nothing but whitespace, which used to be
                # reported as an empty CompileWarning. Only a log with content is worth one.
                if success:
                    if error_message.strip():
                        warnings.warn(error_message, CompileWarning)
                else:
                    raise CompileError(error_message)
    
    def _cubin_file_name(self, device:Device)->str:
        return f"{self._program_parser.cache_folder}/{device.unique_key}/{self._program_parser.base_name}_{self.md5}.cubin"
    
    def _ptx_file_name(self, device:Device)->str:
        return f"{self._program_parser.cache_folder}/{device.unique_key}/{self._program_parser.base_name}_{self.md5}.ptx"

    def _save_cubin(self, device:Device)->None:
        save_bin(self._cubin[device], self._cubin_file_name(device))
    
    def _save_ptx(self, device:Device)->None:
        save_bin(self._ptx[device], self._ptx_file_name(device))

    def _binary_inputs_newest(self)->float:
        """The newest stamp among the files this unit's binary was built from, read now.

        The unit is this generated source *plus* the related files it `#include`s (a
        helper module's generated file, expanded by the preprocessor at build time). The
        write step may have restarted one of those after this parse -- a helper edit
        restarts the foreign file without touching this one -- so the stamps are read from
        disk at the load decision, not from the parse-time snapshot: a binary older than
        any input was built from text that no longer exists, and reusing it would answer
        the old helper's numbers (see tests/test_kernel_cache_helpers.py).
        """
        newest:float = self._program_parser.newest_mtime or 0.0
        for related_file in getattr(self._program_parser, "related_files", ()) or ():
            related_mtime:float = modify_time(related_file)
            if related_mtime > newest:
                newest = related_mtime
        return newest

    def _load_cubin(self, device:Device)->bool:
        if not self._program_parser.newest_mtime:
            return False

        cubin_file_name = self._cubin_file_name(device)
        # The file name already carries the generated source's md5, so an existing binary is
        # the right one. Only a parse that had to fall back to a timestamp comparison also
        # compares the binary's stamp -- that comparison is what a moved (or packaged) cache
        # inverts, and it would rebuild a binary that is already correct on every start.
        if not self._program_parser.validated_by_content \
                and self._program_parser.newest_mtime > modify_time(cubin_file_name):
            return False
        # A content-validated parse names the binary by this file's bytes, but the unit
        # the binary was built from also included the parse's related files. A binary
        # older than the newest input is stale whatever its name says: rebuild.
        inputs_newest:float = self._binary_inputs_newest()
        if inputs_newest and modify_time(cubin_file_name) < inputs_newest:
            return False

        self._cubin[device] = load_bin(cubin_file_name)

        return True

    def _load_ptx(self, device:Device)->bool:
        if not self._program_parser.newest_mtime:
            return False

        ptx_file_name = self._ptx_file_name(device)
        if not self._program_parser.validated_by_content \
                and self._program_parser.newest_mtime > modify_time(ptx_file_name):
            return False
        # The same related-input rule the cubin check applies.
        inputs_newest:float = self._binary_inputs_newest()
        if inputs_newest and modify_time(ptx_file_name) < inputs_newest:
            return False

        self._ptx[device] = load_bin(ptx_file_name)

        return True
    
    def ptx(self, device:Device)->bytes:
        """The compiled PTX for one device, from the cache or a fresh compile.

        A cached cubin does not answer this: a cubin holds no PTX, so the source path
        below runs even when the binary itself is cached. The old form tested
        `_load_cubin` here instead, which satisfied the "anything cached?" check while
        answering nothing -- and then raised a raw KeyError off a healthy, cubin-only
        cache.
        """
        if device not in self._ptx:
            if not self._load_ptx(device) and not self.id:
                self._create_with_source()
                self._build(device, True)
        if device not in self._ptx:
            raise RuntimeError(
                "no PTX is cached for this device and no compilation is in progress: "
                "the program was built without keeping the PTX")
        return self._ptx[device]

    def cubin(self, device:Device)->bytes:
        if device not in self._cubin:
            if not self._load_cubin(device):
                # A cached PTX without its cubin is still loadable: cuModuleLoadData
                # JIT-compiles PTX, so the missing binary is not worth a recompile.
                if not self._load_ptx(device) and not self.id:
                    self._create_with_source()
                    self._build(device, True)
            if not self._cubin.get(device) and device in self._ptx:
                self._cubin[device] = self._ptx[device]
        if device not in self._cubin:
            raise RuntimeError(
                "no cubin is cached for this device and no compilation is in progress")
        return self._cubin[device]
    
    @property
    def file_name(self)->str:
        return self._program_parser.file_name
    
    @property
    def base_name(self)->str:
        return self._program_parser.base_name
    
    @property
    def includes(self)->List[str]:
        return self._program_parser.includes
    
    @property
    def defines(self)->Dict[str, object]:
        return self._program_parser.defines
    
    @property
    def options(self)->BuildOptions:
        return self._program_parser.options
    
    @property
    def options_ptr(self)->c_char_p:
        return self._program_parser.options_ptr
    
    @property
    def clean_code(self)->str:
        return self._source_text()

    @property
    def line_map(self)->Dict[int, str]:
        return self._program_parser.line_map
    
    @property
    def related_files(self)->Set[str]:
        return self._program_parser.related_files
    
    @property
    def kernel_infos(self)->Dict[str, KernelInfo]:
        return self._program_parser.kernel_infos
    
    @property
    def kernel_names(self)->List[str]:
        return list(self.kernel_infos.keys())
    
    @property
    def n_kernels(self)->int:
        return len(self.kernel_infos)
    
    @property
    def structs(self)->Dict[str, type]:
        return self._program_parser._struct_types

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
        return NVRTC.nvrtcDestroyProgram
