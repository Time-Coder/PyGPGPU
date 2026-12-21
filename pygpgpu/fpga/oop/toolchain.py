"""Invoking the Vitis HLS compiler for a generated source file.

The backend's translation target is HLS C++ (a plain C++ function carrying interface
directives). The generated source is shared by every HLS toolchain and spells the
dialect-specific parts as macros that the toolchain's dialect header defines (see
``../toolchains.py``); compiling it for Vitis is ``v++ --compile --mode hls`` driven by a
config file, which takes the platform (`--platform <xpfm>`) and the top function name
(``[hls] syn.top=``). The compiler runs as a subprocess: the Vitis toolchain is a
console tool, and synthesis is a seconds-to-minutes job that must not run on the Python
thread that is also holding the driver lock.

The `.xo` the compile produces is cached in the toolchain's own artifact folder below the
generated-source root -- ``__fpgacache__/pykernels/__fpgacache__/<toolchain>/`` -- keyed
by the source's content digest, the platform and the dialect header, the same way every
other backend caches its build.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Union

from ...exceptions import CompileError
from ..toolchains import DEFAULT_TOOLCHAIN, Toolchain, require_supported

if TYPE_CHECKING:
    from .devices import Device


# The `v++ --version` answer per compiler path, queried once per process: the cache key
# folds it in, and a synthesis runs `_digest` several times.
_VPP_VERSIONS: Dict[str, str] = {}

# The two spellings of a top-level kernel function: the macro form the shared generated
# source writes, and the literal `extern "C" void` spelling an older cached source or a
# handwritten test fixture may carry.
_TOP_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ('HLS_KERNEL_TOP(', ")"),
    ('extern "C" void ', "("),
)


def _is_return_or_exception(param_name: str) -> bool:
    """Whether a pointer parameter is a library-owned return/exception slot.

    Those slots are written by the device and read back on the host, and the claim/stop
    words are also read on the device, so they always stay fully bidirectional.
    """
    return param_name.startswith(("_ret", "_exception_"))


class HlsCompileError(CompileError):
    """The Vitis toolchain refused the generated HLS source (its message is included).

    A `CompileError` like every other backend's build failure, so a caller who catches
    `CompileError` catches a wrong kernel body on the fpga backend the same way it catches
    one on OpenCL or CUDA.
    """


def _top_name_after(marker: str, closer: str, tail: str) -> str:
    """The name following one top-function spelling, or '' when the line does not carry it."""
    if closer == ")":
        # `HLS_KERNEL_TOP(<name>)(...)`: the name sits inside the macro's parentheses.
        end: int = tail.find(")")
        return tail[:end].strip() if end >= 0 else ""
    return tail.split("(", 1)[0].strip()


class HlsCompiler:
    """Compiles one generated HLS C++ source for one platform and caches the artifact."""

    def __init__(self, source_path: str, device: "Device",
                 toolchain: Union[Toolchain, str, None] = None) -> None:
        self._source_path: str = source_path
        self._device: "Device" = device
        chosen: Union[Toolchain, str] = (toolchain if toolchain is not None
                                         else getattr(device, "current_toolchain",
                                                      DEFAULT_TOOLCHAIN))
        self._toolchain: Toolchain = require_supported(
            chosen, f"compiling {source_path} for '{getattr(device, 'name', device)}'")

    @property
    def source_path(self) -> str:
        return self._source_path

    @property
    def device(self) -> "Device":
        return self._device

    @property
    def toolchain(self) -> Toolchain:
        return self._toolchain

    def _top_names(self) -> List[str]:
        """Every top-level kernel function name the source declares, in file order."""
        names: List[str] = []
        with open(self._source_path, "r", encoding="utf-8") as handle:
            for line in handle:
                for marker, closer in _TOP_PATTERNS:
                    start: int = line.find(marker)
                    if start < 0:
                        continue
                    name: str = _top_name_after(marker, closer, line[start + len(marker):])
                    if name:
                        names.append(name)
                    break
        return names

    def top_name(self) -> str:
        """The top function's name: the first kernel function the source declares."""
        names: List[str] = self._top_names()
        return names[0] if names else ""

    def exported_names(self) -> List[str]:
        """Every top-level kernel function the source defines."""
        return self._top_names()

    def argument_layout(self, name: str,
                        written_names: Optional[Set[str]] = None) -> Dict[str, object]:
        """The parameter list of one exported function, as the shared `args` table shape.

        Read from the generated signature (`HLS_KERNEL_TOP(<name>)(<params>)`), which this
        package wrote: the launch path reads `_args` for the flag forcing and the return
        slots, and a `VarInfo`-shaped record with a `kernel_flags` field per parameter is
        what the decorator's post-compile walk writes into.

        `written_names` is the translator's `atomic_targets` set (the arrays a store
        writes). A pointer parameter not in that set is read-only, so its flags are
        `Readed` only and the transport skips copying it back; the written arrays and
        the return/exception slots stay fully bidirectional.
        """
        from ...constants import KernelFlags
        from ...opencl.driver import (
            cl_kernel_arg_access_qualifier,
            cl_kernel_arg_address_qualifier,
            cl_kernel_arg_type_qualifier,
        )
        from ...opencl.oop.program_info import VarInfo
        params: List[Tuple[str, str]] = self._parse_signature(name)
        layout: Dict[str, object] = {}
        written: Set[str] = set(written_names or ())
        for param_name, declaration in params:
            is_pointer: bool = "*" in declaration
            type_str: str = declaration.replace(" ", "") if declaration else ("int*" if is_pointer else "int")
            address: object = (cl_kernel_arg_address_qualifier.CL_KERNEL_ARG_ADDRESS_GLOBAL
                               if is_pointer
                               else cl_kernel_arg_address_qualifier.CL_KERNEL_ARG_ADDRESS_PRIVATE)
            flags: KernelFlags = KernelFlags.Readed | KernelFlags.Writed
            if is_pointer and param_name not in written and not _is_return_or_exception(param_name):
                flags = KernelFlags.Readed
            info = VarInfo(param_name, type_str, (), address,
                           cl_kernel_arg_access_qualifier.CL_KERNEL_ARG_ACCESS_READ_WRITE,
                           cl_kernel_arg_type_qualifier(0), flags)
            layout[param_name] = info
        return layout

    def _signature_start(self, text: str, name: str) -> int:
        """Where the opening `(` of `name`'s parameter list sits, or -1."""
        escaped: str = re.escape(name)
        patterns: Tuple[str, ...] = (
            rf"HLS_KERNEL_TOP\s*\(\s*{escaped}\s*\)\s*\(",
            rf'extern\s+"C"\s+void\s+{escaped}\s*\(',
        )
        for pattern in patterns:
            match = re.search(pattern, text)
            if match is not None:
                return match.end() - 1
        return -1

    def _parse_signature(self, name: str) -> List[Tuple[str, str]]:
        """The `(parameter_name, declared_type)` pairs of an exported function's signature.

        `declared_type` is the C spelling without the name (`float*`, `int`, `float`,
        `unsigned int`); the fpga launch transport needs the real width of a scalar
        parameter, not just "is a pointer".
        """
        with open(self._source_path, "r", encoding="utf-8") as handle:
            text: str = handle.read()
        open_index: int = self._signature_start(text, name)
        if open_index < 0:
            return []
        depth: int = 0
        end: int = -1
        for index in range(open_index, len(text)):
            character: str = text[index]
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
                if depth == 0:
                    end = index
                    break
        if end < 0:
            return []
        parameter_text: str = text[open_index + 1:end].strip()
        if not parameter_text:
            return []
        result: List[Tuple[str, str]] = []
        for declaration in parameter_text.split(","):
            declaration = declaration.strip()
            if not declaration:
                continue
            tokens: List[str] = declaration.replace("*", " ").split()
            if not tokens:
                continue
            param_name: str = tokens[-1]
            type_text: str = declaration.rsplit(param_name, 1)[0].strip()
            result.append((param_name, type_text))
        return result

    def declares(self, name: str) -> bool:
        return name in self.exported_names()

    def _vpp_version(self) -> str:
        """The `v++` tool's version string (queried once per compiler path, cached)."""
        vpp: str = os.path.join(self._device.vitis_root, "bin",
                                "v++.bat" if os.name == "nt" else "v++")
        cached: Optional[str] = _VPP_VERSIONS.get(vpp)
        if cached is not None:
            return cached
        version: str = ""
        try:
            completed = subprocess.run(
                [vpp, "--version"], capture_output=True, text=True, timeout=30,
                env=self._environment())
            if completed.returncode == 0:
                version = (completed.stdout or completed.stderr or "").strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            version = ""
        _VPP_VERSIONS[vpp] = version
        return version

    def _digest(self, top: Optional[str] = None) -> str:
        with open(self._source_path, "rb") as handle:
            body: bytes = handle.read()
        # The FULL platform path is hashed, not just its basename: two platforms with
        # the same file name in different directories are different devices.
        path: Optional[str] = self._device.platform_path
        target: str = (os.path.abspath(path) if path
                       else f"part:{self._device.part or self._device.name}")
        # The dialect header is part of the compiled text (the source includes it), so a
        # change to the header invalidates the cached artifact the same way a change to
        # the source does. The `v++` version joins the key because a toolchain upgrade
        # can change the synthesized `.xo` for the same source.
        from ..toolchains import dialect_header_source

        try:
            header: bytes = dialect_header_source(self._toolchain).encode("utf-8")
        except OSError:
            header = b""
        tool_version: str = self._vpp_version()
        # The TOP FUNCTION is the synthesis unit, not the file: one generated source
        # holds every specialization of its module, and `syn.top` picks the one this
        # invocation synthesizes. Its name is therefore part of the artifact's identity.
        chosen_top: str = top or self.top_name()
        return hashlib.md5(body + target.encode("utf-8") + header
                           + tool_version.encode("utf-8")
                           + chosen_top.encode("utf-8")).hexdigest()[:16]

    def _artifact_directory(self) -> str:
        """The toolchain's artifact folder: ``<pykernels>/__fpgacache__/<toolchain>/``.

        The generated sources live under the cache's ``__fpgacache__/pykernels/`` root
        (possibly in a module subdirectory); the compile artifacts belong to that root's
        own ``__fpgacache__/<toolchain>/`` subfolder, not beside each source. A source
        outside a cache tree (a test fixture) gets the folder beside itself.
        """
        source_directory: str = os.path.dirname(os.path.abspath(self._source_path))
        normalized: str = source_directory.replace("\\", "/")
        marker: str = "/__fpgacache__/pykernels"
        position: int = normalized.find(marker)
        if position >= 0:
            root: str = normalized[:position + len("/__fpgacache__/pykernels")]
            base: str = os.path.normpath(root)
        else:
            base = source_directory
        return os.path.join(base, "__fpgacache__", self._toolchain.value)

    def artifact_path(self, top: Optional[str] = None) -> str:
        """Where the `.xo` lives: in the toolchain's artifact folder, one per top function."""
        directory: str = self._artifact_directory()
        stem: str = os.path.splitext(os.path.basename(self._source_path))[0]
        chosen_top: str = top or self.top_name()
        label: str = f"{stem}.{chosen_top}" if chosen_top else stem
        return os.path.join(directory, f"{label}.{self._digest(chosen_top)}.xo")

    def config_text(self, top: Optional[str] = None) -> str:
        """The v++ HLS config file: the platform (or part), the source, the top function."""
        target: str = (f"platform={self._device.platform_path}"
                       if self._device.platform_path
                       else f"part={self._device.part or self._device.name}")
        chosen_top: str = top or self.top_name()
        lines: List[str] = [
            target,
            "[hls]",
            f"syn.file={self._source_path}",
            f"syn.top={chosen_top}",
        ]
        return "\n".join(lines) + "\n"

    def compile(self, top: Optional[str] = None) -> str:
        """Run the Vitis HLS compile (unless the artifact is cached) and return its path.

        `top` names the exported function the artifact is for (default: the first top in
        the source). After a fresh synthesis the `.xo`'s ports are checked against the
        generated signature (see `abi_check.check_artifact`).
        """
        chosen_top: str = top or self.top_name()
        artifact: str = self.artifact_path(chosen_top)
        if os.path.isfile(artifact):
            return artifact
        work_dir: str = tempfile.mkdtemp(prefix="pygpgpu-fpga-")
        try:
            config_path: str = os.path.join(work_dir, "kernel.cfg")
            with open(config_path, "w", encoding="utf-8") as handle:
                handle.write(self.config_text(chosen_top))
            command: List[str] = self._vpp_command(work_dir)
            env: Dict[str, str] = self._environment()
            from ...utils import initial_print_info
            verbose: bool = initial_print_info()
            if verbose:
                print(f"synthesizing {os.path.basename(self._source_path)} with Vitis HLS ... ",
                      end="", flush=True)
            completed = subprocess.run(
                command, cwd=work_dir, env=env, capture_output=True, text=True,
                timeout=3600)
            if verbose:
                print("done." if completed.returncode == 0 else "FAILED", flush=True)
            if completed.returncode != 0:
                # The refusal is reported whether or not progress logging is on: a failed
                # synthesis must always surface as the package's CompileError with the
                # toolchain's own message, never as a later "no artifact" surprise.
                output: str = (completed.stdout + "\n" + completed.stderr).strip()
                raise HlsCompileError(
                    f"Vitis HLS refused {self._source_path} for "
                    f"'{self._device.name}':\n{output[-4000:]}")
            produced: Optional[str] = self._find_artifact(work_dir, chosen_top)
            if produced is None:
                raise HlsCompileError(
                    f"Vitis HLS reported success for {self._source_path} but produced no "
                    f".xo or .zip under {work_dir}")
            params: List[Tuple[str, str]] = self._parse_signature(chosen_top)
            pointer_count: int = sum(1 for _name, decl in params if "*" in decl)
            scalar_count: int = len(params) - pointer_count
            from .abi_check import check_artifact

            check_artifact(produced, chosen_top, scalar_count, pointer_count)
            os.makedirs(os.path.dirname(artifact), exist_ok=True)
            # `shutil.move`, not `os.replace`: the work directory is under the system temp
            # (one drive) while the artifact lives in the cache tree (possibly another);
            # `os.replace` refuses a cross-drive move on Windows.
            shutil.move(produced, artifact)
            return artifact
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _find_artifact(self, work_dir: str, top: str = "") -> Optional[str]:
        """The artifact Vitis HLS wrote somewhere under the work directory.

        `v++ --compile --mode hls` writes the synthesized IP as a `.zip` (`<top>.zip`);
        a driver that writes the kernel object directly leaves a `.xo`. Either counts as
        the compiled design. The work directory also holds the synthesis project's own
        `impl/ip/<vendor>_com_hls_<top>_<ver>.zip`, so a file named after the top function
        wins over the first archive found.
        """
        found: List[str] = []
        for root, _dirs, names in os.walk(work_dir):
            for name in names:
                if name.endswith(".xo") or name.endswith(".zip"):
                    found.append(os.path.join(root, name))
        if not found:
            return None
        if top:
            for path in found:
                if os.path.basename(path) in (f"{top}.xo", f"{top}.zip"):
                    return path
        return found[0]

    def _vpp_command(self, work_dir: str) -> List[str]:
        vpp: str = os.path.join(self._device.vitis_root, "bin",
                                "v++.bat" if os.name == "nt" else "v++")
        config_path: str = os.path.join(work_dir, "kernel.cfg")
        return [vpp, "-c", "--mode", "hls", "--config", config_path,
                "--work_dir", os.path.join(work_dir, "hls")]

    def _environment(self) -> Dict[str, str]:
        env: Dict[str, str] = dict(os.environ)
        root: str = self._device.vitis_root
        env["XILINX_VITIS"] = root
        if "XILINX_HLS" not in env:
            env["XILINX_HLS"] = root
        bin_dir: str = os.path.join(root, "bin")
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        return env


__all__ = ["HlsCompileError", "HlsCompiler"]
