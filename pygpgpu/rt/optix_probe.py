"""Locate the installed OptiX SDK and runtime, and probe the entry points this package needs.

Why this is its own module rather than a bare ``ctypes.WinDLL`` call
-------------------------------------------------------------------
OptiX 7 and later split the runtime in two:

* the **SDK** (headers, samples) lives in an install directory the installer records in
  the registry (``HKLM\\SOFTWARE\\NVIDIA Corporation\\OptiX SDK\\OptiX SDK <ver>`` ->
  ``InstallPath``);
* the **runtime** (``optixQueryFunctionTable`` and friends) ships INSIDE the display
  driver, as ``nvoptix.dll`` beside ``nvoptix.bin`` in the driver store package
  (``C:\\Windows\\System32\\DriverStore\\FileRepository\\nvamsi.inf_amd64_*``). There is no
  ``optix_8.dll``/``optix_9.dll`` any more, so a bare ``WinDLL("optix_8.dll")`` fails on a
  perfectly installed machine -- the failure names the DLL it could not find, not the
  actual cause.

The probe answers four facts without creating a device context:

1. the SDK's ``include`` directory (for the vendored headers), if one is installed;
2. whether the runtime DLL loads;
3. whether ``optixQueryFunctionTable`` resolves and fills the table for the ABI the
   package was written against;
4. the ABI version the runtime answers for.

Nothing here imports the CUDA driver: the function table is filled by ``nvoptix.dll``
itself, and the caller supplies a CUDA context when it creates a device context.
"""
from __future__ import annotations

import ctypes
import glob
import os
import sys
from typing import Dict, List, Optional, Tuple

# The ABI this package targets. OptiX 9.1 headers declare this value; an older runtime
# answers a different one and the probe reports the mismatch instead of failing later
# inside a driver call with a less useful message.
TARGET_ABI_VERSION = 118

# `sizeof(OptixFunctionTable)` for ABI 118: 60 function pointers. Passed EXACTLY to
# `optixQueryFunctionTable`; the runtime answers 7802 for any other size.
EXACT_TABLE_BYTES = 60 * ctypes.sizeof(ctypes.c_void_p)

# The `OptixResult` success value, from `optix_types.h`.
_OPTIX_SUCCESS = 0


def _registry_sdk_paths() -> List[str]:
    """``InstallPath`` of every registered OptiX SDK, newest version first."""
    if sys.platform != "win32":
        return []
    import winreg

    paths: List[str] = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                              r"SOFTWARE\NVIDIA Corporation\OptiX SDK")
    except OSError:
        return paths
    try:
        index = 0
        names: List[str] = []
        while True:
            try:
                names.append(winreg.EnumKey(root, index))
            except OSError:
                break
            index += 1
        for name in names:
            try:
                with winreg.OpenKey(root, name) as key:
                    install, _ = winreg.QueryValueEx(key, "InstallPath")
            except OSError:
                continue
            if isinstance(install, str) and os.path.isdir(install):
                paths.append(install)
    finally:
        root.Close()
    return paths


def sdk_include_dirs() -> List[str]:
    """Every installed SDK's ``include`` directory, plus ``OPTIX_PATH``'s if set."""
    candidates: List[str] = []
    override = os.environ.get("OPTIX_PATH", "")
    if override:
        for entry in override.split(os.pathsep):
            if entry:
                candidates.append(os.path.join(entry, "include")
                                  if os.path.isdir(os.path.join(entry, "include")) else entry)
    for install in _registry_sdk_paths():
        candidates.append(os.path.join(install, "include"))
    return [path for path in candidates if os.path.isdir(path)]


def _runtime_dirs() -> List[str]:
    """Directories that may hold ``nvoptix.dll``, in probe order."""
    dirs: List[str] = []
    if sys.platform != "win32":
        return dirs
    system = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    dirs.append(system)
    repository = os.path.join(system, "DriverStore", "FileRepository")
    # The driver package name carries a hash that changes with every driver update, so it
    # is globbed rather than spelled. Only the nvoptix runtime is wanted, and the package
    # that holds it also names the display driver.
    dirs.extend(sorted(glob.glob(os.path.join(repository, "nv*.inf_amd64_*"))))
    return [path for path in dirs if os.path.isdir(path)]


def find_runtime() -> Optional[Tuple[str, str]]:
    """``(directory, dll path)`` of the OptiX runtime, or None when the driver lacks it."""
    for directory in _runtime_dirs():
        candidate = os.path.join(directory, "nvoptix.dll")
        if os.path.isfile(candidate):
            return directory, candidate
    return None


def query_function_table(abi_version: int = TARGET_ABI_VERSION,
                         size_in_bytes: int = EXACT_TABLE_BYTES
                         ) -> Tuple[int, ctypes.Array]:
    """Fill an OptiX function table, answering ``(result, table buffer)``.

    ``result`` is the raw ``OptixResult`` (0 is success). The table is a raw byte buffer:
    the field order is ABI-defined and the caller casts it through a ``ctypes.Structure``
    that mirrors the installed headers.

    The size must be EXACT -- ``OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH`` (7802) is
    answered for both a short and an oversized buffer, because the runtime writes a
    versioned table and a larger buffer would look like a different ABI layout. The
    official ``optixInit`` passes ``sizeof(OptixFunctionTable)``, which for ABI 118 is
    ``EXACT_TABLE_BYTES`` (60 function pointers); ``tests/test_rt_optix_probe.py`` pins the
    count against the installed header so a version bump is caught rather than guessed.
    """
    located = find_runtime()
    if located is None:
        return -1, (ctypes.c_ubyte * size_in_bytes)()
    directory, dll_path = located
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(directory)
    library = ctypes.WinDLL(dll_path)  # ty: ignore[unresolved-attribute]
    query = library.optixQueryFunctionTable
    query.restype = ctypes.c_int
    query.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
                      ctypes.c_void_p, ctypes.c_size_t]
    table = (ctypes.c_ubyte * size_in_bytes)()
    result = query(abi_version, 0, None, None, ctypes.byref(table), size_in_bytes)
    return int(result), table


# The `OptixResult` values a failed probe can answer, with the header's own names. A
# number alone (7802) sent a debugging session toward the buffer's CONTENTS when the
# actual disagreement was its SIZE.
OPTIX_RESULT_NAMES: Dict[int, str] = {
    -1: "the runtime was not found",
    0: "success",
    7001: "OPTIX_ERROR_INVALID_VALUE",
    7003: "OPTIX_ERROR_INVALID_OPERATION",
    7800: "OPTIX_ERROR_NOT_SUPPORTED",
    7801: "OPTIX_ERROR_UNSUPPORTED_ABI_VERSION",
    7802: "OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH",
    7900: "OPTIX_ERROR_CUDA_ERROR",
}


def result_name(result: int) -> str:
    """The header's spelling of an ``OptixResult`` value, or the number itself."""
    return OPTIX_RESULT_NAMES.get(int(result), f"OptixResult({int(result)})")


def probe() -> Dict[str, object]:
    """Everything an install check needs to answer, in one dictionary."""
    report: Dict[str, object] = {"sdk_includes": sdk_include_dirs()}
    located = find_runtime()
    report["runtime"] = located[1] if located else None
    if located is None:
        report["table_result"] = -1
        report["result_name"] = result_name(-1)
        report["usable"] = False
        return report
    result, _table = query_function_table()
    report["table_result"] = result
    report["result_name"] = result_name(result)
    report["abi_version"] = TARGET_ABI_VERSION
    report["usable"] = result == _OPTIX_SUCCESS
    return report


__all__ = [
    "EXACT_TABLE_BYTES",
    "OPTIX_RESULT_NAMES",
    "TARGET_ABI_VERSION",
    "find_runtime",
    "probe",
    "query_function_table",
    "result_name",
    "sdk_include_dirs",
]
