from __future__ import annotations
from ctypes import c_char_p, pointer, c_size_t, c_char, POINTER, c_ubyte, string_at
import contextlib
import threading
import warnings
from typing import Dict, List, Optional, TYPE_CHECKING, Union, Set
from typing_extensions import override

from .clobject import CLObject
from .device import Device
from .build_options import BuildOptions
from ..driver import (
    CL,
    IntEnum,
    CLInfo,
    cl_program_info,
    cl_int,
    cl_uint,
    cl_program_build_info,
    ErrorCode,
    cl_program
)
from .program_parser import ProgramParser
from .program_info import KernelInfo
from .kernel import Kernel
from ...exceptions import CompileError, CompileWarning
from ...utils import save_bin, load_bin, modify_time

if TYPE_CHECKING:
    from .context import Context


class Program(CLObject):

    def __init__(self, context:Context, file_name:str="", includes:Optional[List[str]]=None, defines:Optional[Dict[str, object]]=None, options:Optional[BuildOptions]=None, type_checked:bool=False, program_parser:Optional[ProgramParser]=None, prepend_code:str=""):
        self._context:Context = context
        self._binaries:Dict[Device, bytes] = {}
        self._kernels:Dict[str, Kernel] = {}
        # The kernel dict is filled lazily (see _fetch_kernels), and it is shared by every
        # thread that reaches this program.
        self._kernel_lock:threading.RLock = threading.RLock()
        self._type_checked:bool = type_checked
        # Text compiled ahead of the parsed source (a handwritten source's traversal
        # helper): folded into the binary cache key and read in place of the parsed
        # text by the compiler. Empty for every generated source.
        self._prepend_code:str = prepend_code

        if program_parser is None:
            self._program_parser:ProgramParser = ProgramParser()
            newest_mtime = self._program_parser.parse(file_name, includes, defines, options)
        else:
            self._program_parser = program_parser
            newest_mtime = program_parser.newest_mtime

        old_check_error = CL.check_error
        # The binary cache is one artifact per (module, device), read by every process that
        # loads this program and written by whichever one has to compile. The read, the
        # compile and the save are one step under the cache's own lock file, so a reader
        # never sees a half-written artifact and two processes do not compile the same
        # module twice and race on the save (see utils.save_bin for the atomic write).
        with self._binary_cache_lock():
            if not self._load_bin(newest_mtime):
                self._create_with_source()
            else:
                try:
                    CL.check_error = True
                    self._create_with_binary()
                except:
                    CL.check_error = old_check_error
                    self._binaries.clear()
                    self._create_with_source()
                finally:
                    CL.check_error = old_check_error

    @contextlib.contextmanager
    def _binary_cache_lock(self):
        """Hold the cross-process lock for this program's binary cache files."""
        from ...kernel import source_paths

        path:str = (self._bin_file_name(self.devices[0]) if self.devices
                    else f"{self._program_parser.cache_folder}/{self._program_parser.base_name}")
        with source_paths.write_lock(path):
            yield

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

    def _create_with_source(self)->cl_program:
        source_text:str = self._source_text()
        source_len:int = c_size_t(len(source_text))
        error_code = cl_int(0)
        source = (c_char_p * 1)(source_text.encode("utf-8"))
        program_id = CL.clCreateProgramWithSource(self.context.id, cl_uint(1), source, pointer(source_len), pointer(error_code))
        CLObject.__init__(self, program_id)
        self._build(True)
        return program_id
    
    def _create_with_binary(self)->cl_program:
        binary_sizes = (c_size_t * self.n_devices)()
        binaries = (POINTER(c_ubyte) * self.n_devices)()
        for i, device in enumerate(self.devices):
            binary = self._binaries[device]
            binary_sizes[i] = len(binary)
            binaries[i] = (c_ubyte * binary_sizes[i]).from_buffer_copy(binary)

        binary_status = (cl_int * self.n_devices)()
        error_code = cl_int(0)

        # The `as error` name is deleted when its block ends, so the failure is kept in
        # a variable that survives it. clCreateProgramWithBinary reports its own
        # failures through error_code, which the status check below turns into an
        # exception; this bracket is for what arrives as an exception instead (a
        # ctypes-level fault), which a bare `pass` here used to surface as a NameError
        # at the `CLObject.__init__` below -- the real cause lost.
        program_failure:Optional[BaseException] = None
        try:
            program_id = CL.clCreateProgramWithBinary(self.context.id, cl_uint(self.n_devices), self.device_ids, binary_sizes, binaries, binary_status, pointer(error_code))
        except BaseException as error:
            program_failure = error

        if program_failure is not None:
            raise program_failure

        if CL.check_error:
            error_messages = []
            for i in range(self.n_devices):
                device = self.devices[i]
                status = binary_status[i]
                if status == ErrorCode.CL_INVALID_VALUE:
                    error_messages.append(f"binary for {device} error: {ErrorCode.CL_INVALID_VALUE}: lengths[{i}] is zero or if binaries[{i}] is a NULL value")
                elif status == ErrorCode.CL_INVALID_BINARY:
                    error_messages.append(f"binary for {device} error: {ErrorCode.CL_INVALID_BINARY}: program binary is not a valid binary for this device")

            if error_messages:
                details:str = "\n".join(error_messages)
                raise RuntimeError(f"{error_code}:\n{details}")

            if error_code.value != ErrorCode.CL_SUCCESS:
                raise RuntimeError(f"clCreateProgramWithBinary failed: {error_code}")
            
        if CL.print_info:
            print(f"load {self._program_parser.base_name}'s binary from cache.")

        CLObject.__init__(self, program_id)
        self._build(False)
        return program_id

    def _build(self, save:bool):
        build_error:str = ""
        try:
            if CL.print_info:
                print(f"building {self._program_parser.base_name} ... ", end="", flush=True)

            error_code = CL.clBuildProgram(self.id, self.n_devices, self.device_ids, self._program_parser.options_ptr, None, None)
            success = (error_code == ErrorCode.CL_SUCCESS)

            if CL.print_info:
                print("done.", flush=True)
        except RuntimeError as e:
            # Keep the raised exception's message: the name is deleted when this block ends.
            build_error:str = str(e)
            success = False

        if save and success:
            self._save_bin()

        if CL.print_info and not success:
            print("error.", flush=True)

        if CL.check_error:
            error_messages = []
            for device, message in self.build_log.items():
                message = message.strip("\n")
                if not message:
                    continue

                error_message = f"{device} reports:\n{self._program_parser.format_error(message)}"
                error_messages.append(error_message)

            final_message:str = "\n" + "\n\n".join(error_messages)
            if not success:
                if error_messages:
                    raise CompileError(final_message)
                else:
                    raise CompileError(build_error or f"OpenCL build failed: {error_code}")
            else:
                if error_messages:
                    warnings.warn(final_message, CompileWarning)
    
    def _bin_file_name(self, device:Device)->str:
        return f"{self._program_parser.cache_folder}/{device.unique_key}/{self._program_parser.base_name}_{self.md5}.bin"

    def _save_bin(self)->None:
        for device in self.devices:
            save_bin(self.binaries[device], self._bin_file_name(device))
            
    def _load_bin(self, newest_mtime:Union[float, bool])->bool:
        if not newest_mtime:
            return False
        
        for device in self.devices:
            bin_file_name = self._bin_file_name(device)            
            if newest_mtime > modify_time(bin_file_name):
                return False
            
        for device in self.devices:
            bin_file_name = self._bin_file_name(device)            
            self._binaries[device] = load_bin(bin_file_name)

        return True

    @property
    def binary_sizes(self)->Dict[Device, int]:
        binary_sizes = CLObject.__getattr__(self, "binary_sizes")
        result:Dict[Device, int] = {}
        for i in range(self.n_devices):
            result[self.devices[i]] = binary_sizes[i]

        return result

    @property
    def binaries(self)->Dict[Device, bytes]:
        if self._binaries:
            return self._binaries
        
        binary_sizes = self.binary_sizes
        binaries = (POINTER(c_ubyte) * self.n_devices)()
        for i in range(self.n_devices):
            binaries[i] = (c_ubyte * binary_sizes[self.devices[i]])()

        result_size = c_size_t()
        CL.clGetProgramInfo(self.id, cl_program_info.CL_PROGRAM_BINARIES, 0, None, pointer(result_size))
        CL.clGetProgramInfo(self.id, cl_program_info.CL_PROGRAM_BINARIES, result_size, binaries, None)

        for i in range(self.n_devices):
            # One buffer per device: `clGetProgramInfo` fills `binaries[i]` with the program
            # built for `devices[i]`, so the bytes of a device are at its own index. Reading
            # `binaries[0]` for every device copied device 0's program into every entry --
            # a multi-device context then cached the wrong binary under the other devices'
            # keys, and the next load handed the driver bytes for a device it was not built
            # for.
            binary = string_at(binaries[i], binary_sizes[self.devices[i]])
            self._binaries[self.devices[i]] = binary

        return self._binaries
    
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
    def kernels(self)->Dict[str, Kernel]:
        self._fetch_kernels()
        return self._kernels
    
    @property
    def structs(self)->Dict[str, type]:
        return self._program_parser._struct_types
    
    def _fetch_kernels(self):
        # Several threads may load the same program: one compiles a kernel while another
        # launches one that is already in the file. `clCreateKernelsInProgram` fills every
        # entry of the dict from that one call, so a second unsynchronized fetch created a
        # second set of handles and overwrote the first -- and a kernel the caller had
        # already resolved by name was replaced mid-launch. One critical section, so the
        # second thread waits and then reads the finished dict.
        with self._kernel_lock:
            if self._kernels:
                return

            # Each kernel is created by *name*, not by enumerating whatever the program
            # happens to hold. The binary in the cache was produced from an earlier version
            # of this file -- a sibling kernel of the same module may have been added since
            # -- so the program's own kernel list can disagree with the parsed one, and
            # `clCreateKernelsInProgram` then reports CL_INVALID_VALUE ("num_kernels is less
            # than the number of kernels in program"). A name the program really exports is
            # created; one it does not is simply absent from the dict, which is what the
            # caller's KeyError already reports.
            for kernel_name in self.kernel_infos:
                # `clCreateKernel` answers the handle itself and reports through the
                # `errcode_ret` out-parameter, so that pointer is always passed: the driver
                # reads it back to decide whether the call failed (see cl.Func.__call__).
                error_code = cl_int(0)
                try:
                    kernel_id = CL.clCreateKernel(self.id, kernel_name.encode("utf-8"),
                                                  pointer(error_code))
                except RuntimeError:
                    # The cached binary predates this kernel (a sibling was added after it
                    # was built). Leaving it out is correct: the launch that needs it reports
                    # the missing entry point, and a rebuild replaces the stale binary.
                    continue
                kernel = Kernel(self, kernel_id)
                kernel.args = self.kernel_infos[kernel_name].args
                kernel.type_checked = self._type_checked
                self._kernels[kernel_name] = kernel

    def __getattr__(self, name:str):
        if name in ["build_status", "build_options", "build_log", "binary_type", "global_variable_total_size"]:
            return self._get_build_attr(name)
        elif name in self.kernel_infos:
            return self.kernels[name]
        elif name in self.structs:
            return self.structs[name]
        else:
            return CLObject.__getattr__(self, name)
        
    def __getitem__(self, name:str)->Kernel:
        if name in self.kernel_infos:
            return self.kernels[name]
        elif name in self.structs:
            return self.structs[name]
        else:
            raise KeyError(
                f"the program declares no kernel or structure named {name!r} "
                f"(kernels: {', '.join(self.kernel_infos) or 'none'})")

    def _get_build_attr(self, name:str)->object:
        if name in self._info:
            return self._info[name]
        
        key = None
        if name == "build_status":
            key = cl_program_build_info.CL_PROGRAM_BUILD_STATUS
        elif name == "build_options":
            key = cl_program_build_info.CL_PROGRAM_BUILD_OPTIONS
        elif name == "build_log":
            key = cl_program_build_info.CL_PROGRAM_BUILD_LOG
        elif name == "binary_type":
            key = cl_program_build_info.CL_PROGRAM_BINARY_TYPE
        elif name == "global_variable_total_size":
            key = cl_program_build_info.CL_PROGRAM_BUILD_GLOBAL_VARIABLE_TOTAL_SIZE

        if key is None:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

        self._info[name] = self._fetch_build_info(key)

        return self._info[name]
    
    def _fetch_build_info(self, key:cl_program_build_info)->Dict[Device, object]:
        result:Dict[Device, object] = {}
        for device in self.devices:
            result_size = c_size_t()
            CL.clGetProgramBuildInfo(self.id, device.id, key, 0, None, pointer(result_size))

            result_bytes = (c_char * result_size.value)()
            CL.clGetProgramBuildInfo(self.id, device.id, key, result_size, result_bytes, None)

            cls = CLInfo.program_build_info_types[key]
            result[device] = self._parse_result(result_bytes, cls)

        return result

    @property
    def context(self)->Context:
        return self._context
    
    @property
    def devices(self)->List[Device]:
        return self._context.devices
    
    @property
    def device_ids(self):
        return self._context.device_ids
    
    @property
    def n_devices(self)->int:
        return self._context.n_devices

    @override    
    @staticmethod
    def _prefix()->str:
        return "CL_PROGRAM"

    @override    
    @staticmethod
    def _get_info_func()->object:
        return CL.clGetProgramInfo

    @override    
    @staticmethod
    def _info_types_map()->Dict[IntEnum, type]|None:
        return CLInfo.program_info_types

    @override    
    @staticmethod
    def _info_enum()->type|None:
        return cl_program_info

    @override    
    @staticmethod
    def _release_func():
        return CL.clReleaseProgram
