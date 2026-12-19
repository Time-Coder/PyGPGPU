"""HIP source compiler: hipRTC is broken on the tested ROCm 7.2 Windows machine (errors with an empty log), so we spawn ROCm's own clang instead.

Compiling needs C++ standard library headers (hip's clang wrapper force-includes cstdlib etc.),
so on Windows we auto-discover the MSVC / Windows SDK include paths (any drive letter),
overridable with the PYGPGPU_HIP_INCLUDES environment variable (os.pathsep-separated).
On Linux ROCm's clang finds the system headers (libstdc++, glibc) on its own; the
PYGPGPU_HIP_INCLUDES override still applies when extra include directories are needed.
"""
from __future__ import annotations

import glob
import os
import platform
import subprocess
from typing import Dict, List, Optional

from ...utils import initial_print_info, modify_time
from .program_parser import ProgramParser


class HipCompiler:

    print_info:bool = initial_print_info()
    check_error:bool = True

    _include_dirs:Optional[List[str]] = None

    def __init__(self, file_name:str="", includes:Optional[List[str]]=None,
                 defines:Optional[Dict[str, object]]=None, options:object=None,
                 program_parser:Optional[ProgramParser]=None):
        self._objects:Dict[str, bytes] = {}   # (md5, arch) -> code object bytes
        # Text compiled ahead of the parsed source (a handwritten source's traversal
        # helper). The compile cache key folds it in, so the same source file compiled
        # with and without the helper never share an object; empty by default.
        self._prepend_code:str = ""

        if program_parser is None:
            self._program_parser:ProgramParser = ProgramParser()
            self._program_parser.parse(file_name, includes, defines, options)
        else:
            self._program_parser:ProgramParser = program_parser

    # ---------- include path discovery ----------

    @classmethod
    def include_dirs(cls)->List[str]:
        if cls._include_dirs is not None:
            return cls._include_dirs

        env = os.environ.get("PYGPGPU_HIP_INCLUDES", "")
        if env:
            cls._include_dirs = [p for p in env.split(os.pathsep) if p]
            return cls._include_dirs

        # On Linux ROCm's clang locates libstdc++/glibc through its own GCC
        # toolchain detection; no MSVC/Windows SDK discovery is needed.
        if platform.system() != "Windows":
            cls._include_dirs = []
            return cls._include_dirs

        drives = [f"{d}:" for d in "CDEFG" if os.path.isdir(f"{d}:/")]
        dirs:List[str] = []
        msvc_dirs:Dict[str, str] = {}
        patterns = ["%s/Microsoft/Visual Studio/*/*/VC/Tools/MSVC/*/include",
                    "%s/Microsoft Visual Studio/*/*/VC/Tools/MSVC/*/include",
                    "%s/Program Files/Microsoft Visual Studio/*/*/VC/Tools/MSVC/*/include",
                    "%s/Program Files (x86)/Microsoft Visual Studio/*/*/VC/Tools/MSVC/*/include"]
        for drive in drives:
            for pattern in patterns:
                for found in glob.glob(pattern % drive):
                    msvc_dirs[drive] = found   # keep the last match per drive (highest glob lexicographic version)
        dirs.extend(msvc_dirs.values())

        sdk_dirs:Dict[str, List[str]] = {}
        for drive in drives:
            for sdkver in glob.glob(f"{drive}/Windows Kits/10/Include/*"):
                sdk_dirs.setdefault(drive, [])
                for sub in ("ucrt", "um", "shared"):
                    path = os.path.join(sdkver, sub)
                    if os.path.isdir(path):
                        sdk_dirs[drive].append(path)
        # Prefer the SDK on the same drive as MSVC
        for drive in msvc_dirs:
            if drive in sdk_dirs:
                dirs.extend(sdk_dirs.pop(drive))
        for remain in sdk_dirs.values():
            dirs.extend(remain)

        cls._include_dirs = dirs
        return dirs

    @staticmethod
    def clang_path()->str:
        from ..driver.hip import MetaHIP
        if platform.system() != "Windows":
            # Linux: ROCm ships the compiler as "clang" (a wrapper that adds the HIP
            # headers and defaults), under "<rocm root>/bin", or on PATH as "hipcc"/"clang".
            for root in MetaHIP.rocm_roots():
                candidate = os.path.join(root, "bin", "clang")
                if os.path.isfile(candidate):
                    return candidate
                candidate = os.path.join(root, "bin", "hipcc")
                if os.path.isfile(candidate):
                    return candidate
            import shutil
            found = shutil.which("hipcc") or shutil.which("clang")
            return found if found else "hipcc"

        for root in MetaHIP.rocm_roots():
            candidate = os.path.join(root, "bin", "clang.exe")
            if os.path.isfile(candidate):
                return candidate
        return "clang.exe"

    @property
    def md5(self)->str:
        """The parser's content key, with the prepended code folded in when there is any."""
        base:str = self._program_parser.md5
        if not self._prepend_code:
            return base
        import hashlib

        return hashlib.md5((base + self._prepend_code).encode("utf-8")).hexdigest()[:16]

    # ---------- compilation ----------

    def code_object(self, device:object)->bytes:
        """Compile for the device architecture (gfx1036 etc.) and return code object bytes hipModuleLoadData can load directly."""
        arch:str = device.arch
        parser:ProgramParser = self._program_parser
        key:str = f"{self.md5}|{arch}"
        cached = self._objects.get(key)
        if cached is not None:
            return cached

        cache_dir:str = os.path.join(parser.cache_folder, device.unique_key)
        os.makedirs(cache_dir, exist_ok=True)
        clean_path:str = os.path.join(cache_dir, f"{parser.base_name}_{self.md5}_clean.hip")
        obj_path:str = os.path.join(cache_dir, f"{parser.base_name}_{self.md5}_{arch}.o")

        # `<cmath>` is here for the math functions the device code calls. HIP's own
        # device header declares only a part of them (the fast intrinsics, the error
        # function, the Bessel functions); the rest -- `fminf`, `fmaxf`, `fmaf`,
        # `copysignf`, `remainderf`, `nextafterf`, `ldexpf`, `powf` -- are the C++
        # standard library's, and a device source that calls one needs this header.
        uses_hiprt:bool = "hiprt" in self._source_text()
        prefix:str = "#include <hip/hip_runtime.h>\n#include <cmath>\n"
        if uses_hiprt:
            # HIP RT's traversal templates come from this header; the linker needs the two
            # callback names its bitcode references even when triangle traversal uses the
            # built-in intersection. `intersectFunc` is the module-wide hook custom
            # geometry routes through: the function table's data set addresses a scene
            # descriptor whose first word is the kernel's compiled dispatch function.
            prefix += ("#include <hiprt/hiprt_device.h>\n"
                       "__device__ bool filterFunc(unsigned int, unsigned int, "
                       "const hiprtFuncTableHeader&, const hiprtRay&, void*, "
                       "const hiprtHit&) { return false; }\n"
                       "__device__ bool intersectFunc(unsigned int geomType, "
                       "unsigned int rayType, const hiprtFuncTableHeader& tableHeader, "
                       "const hiprtRay& ray, void* payload, hiprtHit& hit) {\n"
                       "    if (!tableHeader.funcDataSets) return false;\n"
                       "    const unsigned int index = "
                       "tableHeader.numGeomTypes * rayType + geomType;\n"
                       "    const void* data = "
                       "tableHeader.funcDataSets[index].intersectFuncData;\n"
                       "    if (!data) return false;\n"
                       "    typedef bool (*Fn)(const void*, const hiprtRay&, void*, "
                       "hiprtHit&);\n"
                       "    const Fn fn = *reinterpret_cast<const Fn*>(data);\n"
                       "    if (!fn) return false;\n"
                       "    return fn(data, ray, payload, hit);\n"
                       "}\n")
        clean_code:str = (prefix + 'extern "C" {\n#line 1\n' + self._source_text() + "\n}")
        existing:Optional[str] = None
        if os.path.isfile(clean_path):
            with open(clean_path, "r", encoding="utf-8") as file:
                existing = file.read()
        if existing != clean_code:
            with open(clean_path, "w", encoding="utf-8", newline="\n") as file:
                file.write(clean_code)

        newest_mtime = parser.newest_mtime
        # The unit clang compiles is the clean source *plus* the related files it
        # `#include`s (a helper module's generated file, read from disk at compile time).
        # The write step may have restarted one of those after this parse -- a helper edit
        # restarts the foreign file without touching this one -- so the stamps that decide
        # freshness are read from disk *now*, not from the parse-time snapshot: an object
        # older than any file it was built from answers the old helper's numbers (see
        # tests/test_kernel_cache_helpers.py).
        inputs_newest:float = 0.0
        for related_file in getattr(parser, "related_files", ()) or ():
            related_mtime:float = modify_time(related_file)
            if related_mtime > inputs_newest:
                inputs_newest = related_mtime
        if inputs_newest < newest_mtime:
            inputs_newest = newest_mtime
        if (not os.path.isfile(obj_path)
                or (inputs_newest and modify_time(obj_path) < inputs_newest)):
            # The object's freshness rule: it must be at least as new as every input it
            # was built from -- the clean source and each related file. A missing or
            # outgrown object is rebuilt; nothing else is.
            # Use clang when hipRTC fails on this path: the extern "C" wrapper is already in the parser-generated clean_code
            # --cuda-device-only: emits an unbundled raw AMDGCN code object,
            # which hipModuleLoadData can load directly (-x hip defaults to a host COFF with an embedded fatbin, which reports image invalid)
            cmd:List[str] = [
                self.clang_path(),
                "--cuda-device-only",
                "-x", "hip",
                "-c", clean_path, "-o", obj_path,
                f"--offload-arch={arch}",
                "-O2", "-w",
            ]
            if uses_hiprt:
                from ...rt import hiprt  # noqa: PLC0415 (hip backend -> rt lazily)

                bitcode, reason = hiprt.link_bitcode(arch)
                if bitcode is None:
                    raise RuntimeError(
                        f"HIP RT bitcode is unavailable for {arch}: {reason}")
                cmd.extend(["-Xclang", "-mlink-bitcode-file", "-Xclang", bitcode])
            rocm_include = os.path.join(os.path.dirname(os.path.dirname(self.clang_path())), "include")
            if os.path.isdir(rocm_include):
                cmd.extend(["-isystem", rocm_include])
            for inc in self.include_dirs():
                cmd.extend(["-isystem", inc])

            if self.print_info:
                print(f"compiling {parser.base_name} for {arch} ... ", end="", flush=True)

            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            except subprocess.TimeoutExpired as expired:
                # A hung compiler must fail the launch, not hang the caller (and a test
                # suite with it): clang gets five minutes, and the timeout's own output
                # carries whatever clang printed before it stalled.
                message = ((expired.stderr or b"") + (expired.stdout or b""))
                if isinstance(message, bytes):
                    message = message.decode("utf-8", errors="replace")
                text:str = message[-2000:]
                raise RuntimeError(
                    f"HIP compilation timed out after 300s for {arch} "
                    f"(clang: {self.clang_path()}):" + chr(10) + text) from None
            if result.returncode != 0:
                if self.print_info:
                    print("error.", flush=True)
                message = (result.stderr or result.stdout or "").strip()
                raise RuntimeError(
                    f"HIP compilation failed for {arch}:\n{message[-2000:]}\n"
                    f"(include dirs: {self.include_dirs()}; "
                    f"set PYGPGPU_HIP_INCLUDES to override)")
            if self.print_info:
                print("done.", flush=True)

        with open(obj_path, "rb") as file:
            data:bytes = file.read()
        self._objects[key] = data
        return data

    # ---------- attributes the cuda Program expects (forwarded to the parser) ----------

    @property
    def file_name(self)->str:
        return self._program_parser.file_name

    @property
    def base_name(self)->str:
        return self._program_parser.base_name

    @property
    def parser(self)->ProgramParser:
        return self._program_parser

    @property
    def includes(self):
        return self._program_parser.includes

    @property
    def defines(self):
        return self._program_parser.defines

    @property
    def options(self):
        return self._program_parser.options

    @property
    def options_ptr(self):
        return self._program_parser.options_ptr

    @property
    def n_options(self)->int:
        return self._program_parser.n_options

    def _source_text(self)->str:
        """The code the compiler reads: ``_prepend_code`` (when any) and the parsed text."""
        if not self._prepend_code:
            return self._program_parser.clean_code
        return self._prepend_code + self._program_parser.clean_code

    @property
    def clean_code(self)->str:
        return self._source_text()

    @property
    def line_map(self):
        return self._program_parser.line_map

    @property
    def related_files(self):
        return self._program_parser.related_files

    @property
    def kernel_infos(self):
        return self._program_parser.kernel_infos

    @property
    def structs(self):
        return self._program_parser._struct_types

    @property
    def newest_mtime(self):
        return self._program_parser.newest_mtime
