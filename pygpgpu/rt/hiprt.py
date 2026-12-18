"""Host binding and capability probe for AMD's HIP RT library.

HIP RT exposes ray traversal to ordinary HIP kernels, but its host API is a C++
library (``hiprt.h``) separate from the HIP runtime. This module binds the handful
of calls a scene build needs through ctypes, with layouts checked field for field
against the installed headers (see ``tests/test_rt_kernel_hiprt.py``).

Everything here loads lazily: importing the module never touches the HIP runtime or
the HIP RT DLL, so a machine without HIP keeps importing the package. The device
source is linked against the matching raw bitcode the ROCm install ships (the
``hiprt*.bc`` offload bundle, unbundled for the device architecture).
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from ctypes import (
    POINTER, Structure, Union, byref, c_size_t, c_uint8, c_uint32, c_void_p,
)
from typing import Dict, List, Optional, Tuple

#: The HIP RT API version this binding targets (``HIPRT_API_VERSION`` in hiprt.h).
API_VERSION = 3001

#: HIP RT error codes from ``hiprt_types.h``.
_ERROR_NAMES: Dict[int, str] = {
    0: "hiprtSuccess",
    1: "hiprtErrorNotImplemented",
    2: "hiprtErrorInternal",
    3: "hiprtErrorOutOfHostMemory",
    4: "hiprtErrorOutOfDeviceMemory",
    5: "hiprtErrorInvalidApiVersion",
    6: "hiprtErrorInvalidParameter",
}

#: Bit masks / constants used when describing a triangle mesh.
INVALID_VALUE = 0xFFFFFFFF
TRIANGLE_MESH = 0
AABB_LIST = 1
INSTANCE_GEOMETRY = 0
BUILD = 1
UPDATE = 2


class _ContextCreationInput(Structure):
    _fields_ = [("ctxt", c_void_p), ("device", ctypes.c_int),
                ("deviceType", ctypes.c_int)]


class _BuildOptions(Structure):
    _fields_ = [("buildFlags", c_uint32), ("batchBuildMaxPrimCount", c_uint32)]


class _TriangleMeshPrimitive(Structure):
    _fields_ = [
        ("vertices", c_void_p), ("vertexCount", c_uint32),
        ("vertexStride", c_uint32), ("triangleIndices", c_void_p),
        ("triangleCount", c_uint32), ("triangleStride", c_uint32),
        ("trianglePairIndices", c_void_p), ("trianglePairCount", c_uint32),
    ]


class _AABBListPrimitive(Structure):
    _fields_ = [("aabbs", c_void_p), ("aabbCount", c_uint32),
                ("aabbStride", c_uint32)]


class _PrimitiveUnion(Union):
    _fields_ = [("triangleMesh", _TriangleMeshPrimitive),
                ("aabbList", _AABBListPrimitive)]


class _BvhNodeList(Structure):
    _fields_ = [("internalNodes", c_void_p), ("leafNodes", c_void_p),
                ("nodeCount", c_uint32)]


class _GeometryBuildInput(Structure):
    # alignas(64) in hiprt_types.h; explicit trailing pad makes ctypes' natural
    # alignment produce the header's 128-byte record.
    _fields_ = [("type", c_uint32), ("geomType", c_uint32),
                ("primitive", _PrimitiveUnion), ("nodeList", _BvhNodeList),
                ("_pad", c_uint8 * 48)]


class _InstanceUnion(Union):
    _fields_ = [("geometry", c_void_p), ("scene", c_void_p)]


class _HiprtInstance(Structure):
    _fields_ = [("type", c_uint32), ("_pad", c_uint32),
                ("data", _InstanceUnion)]


class _SceneBuildInput(Structure):
    # alignas(16) in hiprt_types.h; fields end at 68 and C pads the struct to 80.
    _fields_ = [
        ("instances", c_void_p), ("instanceTransformHeaders", c_void_p),
        ("instanceFrames", c_void_p), ("instanceMasks", c_void_p),
        ("nodeList", _BvhNodeList), ("instanceCount", c_uint32),
        ("frameCount", c_uint32), ("frameType", c_uint32),
        ("_pad", c_uint8 * 12),
    ]


class _FrameSRT(Structure):
    _fields_ = [
        ("rotation", ctypes.c_float * 4), ("scale", ctypes.c_float * 3),
        ("shear", ctypes.c_float * 3), ("translation", ctypes.c_float * 3),
        ("time", ctypes.c_float), ("_pad", c_uint8 * 8),
    ]


class _FuncDataSet(Structure):
    _fields_ = [("intersectFuncData", c_void_p), ("filterFuncData", c_void_p)]


_LAYOUT_SIZES = {
    "context": (ctypes.sizeof(_ContextCreationInput), 16),
    "options": (ctypes.sizeof(_BuildOptions), 8),
    "geometry": (ctypes.sizeof(_GeometryBuildInput), 128),
    "instance": (ctypes.sizeof(_HiprtInstance), 16),
    "scene": (ctypes.sizeof(_SceneBuildInput), 80),
    "frame": (ctypes.sizeof(_FrameSRT), 64),
    "func_data_set": (ctypes.sizeof(_FuncDataSet), 16),
}


# Library / bitcode discovery is cached per process; loading the HIP runtime happens
# lazily so importing pygpgpu never needs a GPU.
_LOCK = threading.RLock()
_LIBRARY: Optional[ctypes.CDLL] = None
_LIBRARY_PATH: str = ""
_LIBRARY_ERROR: str = ""
_LIBRARY_TRIED: bool = False
_AVAILABLE: Dict[str, Tuple[bool, str]] = {}
_BITCODE: Dict[str, Tuple[Optional[str], str]] = {}


def _rocm_roots() -> List[str]:
    """ROCm install roots without forcing the HIP driver to initialize yet."""
    env = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
    roots: List[str] = [env] if env else []
    roots.extend(sorted(glob.glob("/opt/rocm*")))
    if platform.system() == "Windows":
        for drive in ("C:", "D:", "E:"):
            roots.extend(glob.glob(f"{drive}/AMD/ROCm*"))
            roots.extend(glob.glob(f"{drive}/Program Files/AMD/ROCm"))
            roots.extend(glob.glob(f"{drive}/Program Files (x86)/AMD/ROCm"))
    roots.append("/usr")
    expanded: List[str] = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        versions = sorted(glob.glob(os.path.join(root, "*")))
        if versions and any(
                os.path.isfile(os.path.join(v, "bin", "clang"))
                or os.path.isfile(os.path.join(v, "bin", "clang.exe"))
                for v in versions):
            expanded.extend(versions)
        else:
            expanded.append(root)
    return expanded


def _library_candidates() -> List[str]:
    env = os.environ.get("PYGPGPU_HIPRT_LIBRARY")
    candidates: List[str] = [env] if env else []
    for root in _rocm_roots():
        for pattern in (
                "bin/hiprt*.dll", "bin/libhiprt*.so*", "lib/hiprt*.so*",
                "lib/libhiprt*.so*", "lib64/libhiprt*.so*"):
            candidates.extend(sorted(glob.glob(os.path.join(root, pattern)),
                                     reverse=True))
    found: List[str] = []
    seen: set = set()
    for path in candidates:
        base = os.path.basename(path).lower()
        if "hiprtc" in base or path.endswith((".lib", ".pdb")):
            continue
        if not os.path.isfile(path):
            continue
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            continue
        seen.add(key)
        found.append(path)
    return found


def _bitcode_candidates() -> List[str]:
    env = os.environ.get("PYGPGPU_HIPRT_BITCODE")
    candidates: List[str] = [env] if env else []
    for root in _rocm_roots():
        for pattern in ("bin/hiprt*.bc", "bin/libhiprt*.bc", "lib/hiprt*.bc",
                        "lib/libhiprt*.bc", "share/hiprt/*.bc"):
            candidates.extend(sorted(glob.glob(os.path.join(root, pattern)),
                                     reverse=True))
    found: List[str] = []
    seen: set = set()
    for path in candidates:
        base = os.path.basename(path).lower()
        if "hiprtc" in base or not os.path.isfile(path):
            continue
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            continue
        seen.add(key)
        found.append(path)
    return found


def include_dir() -> Optional[str]:
    """The ROCm ``include`` folder that carries ``hiprt/hiprt_device.h``."""
    for root in _rocm_roots():
        include = os.path.join(root, "include")
        if os.path.isfile(os.path.join(include, "hiprt", "hiprt_device.h")):
            return include
    return None


def _bind_library(library: ctypes.CDLL) -> ctypes.CDLL:
    library.hiprtCreateContext.restype = ctypes.c_int
    library.hiprtCreateContext.argtypes = [
        c_uint32, POINTER(_ContextCreationInput), POINTER(c_void_p)]
    library.hiprtDestroyContext.restype = ctypes.c_int
    library.hiprtDestroyContext.argtypes = [c_void_p]
    library.hiprtCreateGeometry.restype = ctypes.c_int
    library.hiprtCreateGeometry.argtypes = [
        c_void_p, POINTER(_GeometryBuildInput), _BuildOptions, POINTER(c_void_p)]
    library.hiprtBuildGeometry.restype = ctypes.c_int
    library.hiprtBuildGeometry.argtypes = [
        c_void_p, c_uint32, POINTER(_GeometryBuildInput), _BuildOptions,
        c_void_p, c_void_p, c_void_p]
    library.hiprtGetGeometryBuildTemporaryBufferSize.restype = ctypes.c_int
    library.hiprtGetGeometryBuildTemporaryBufferSize.argtypes = [
        c_void_p, POINTER(_GeometryBuildInput), _BuildOptions, POINTER(c_size_t)]
    library.hiprtDestroyGeometry.restype = ctypes.c_int
    library.hiprtDestroyGeometry.argtypes = [c_void_p, c_void_p]
    library.hiprtCreateScene.restype = ctypes.c_int
    library.hiprtCreateScene.argtypes = [
        c_void_p, POINTER(_SceneBuildInput), _BuildOptions, POINTER(c_void_p)]
    library.hiprtBuildScene.restype = ctypes.c_int
    library.hiprtBuildScene.argtypes = [
        c_void_p, c_uint32, POINTER(_SceneBuildInput), _BuildOptions,
        c_void_p, c_void_p, c_void_p]
    library.hiprtGetSceneBuildTemporaryBufferSize.restype = ctypes.c_int
    library.hiprtGetSceneBuildTemporaryBufferSize.argtypes = [
        c_void_p, POINTER(_SceneBuildInput), _BuildOptions, POINTER(c_size_t)]
    library.hiprtDestroyScene.restype = ctypes.c_int
    library.hiprtDestroyScene.argtypes = [c_void_p, c_void_p]
    library.hiprtCreateFuncTable.restype = ctypes.c_int
    library.hiprtCreateFuncTable.argtypes = [
        c_void_p, c_uint32, c_uint32, POINTER(c_void_p)]
    library.hiprtSetFuncTable.restype = ctypes.c_int
    library.hiprtSetFuncTable.argtypes = [
        c_void_p, c_void_p, c_uint32, c_uint32, _FuncDataSet]
    library.hiprtDestroyFuncTable.restype = ctypes.c_int
    library.hiprtDestroyFuncTable.argtypes = [c_void_p, c_void_p]
    return library


def library() -> Tuple[Optional[ctypes.CDLL], str]:
    """Load (once) and bind the HIP RT shared library, or return the reason it is absent."""
    global _LIBRARY, _LIBRARY_PATH, _LIBRARY_ERROR, _LIBRARY_TRIED
    with _LOCK:
        if _LIBRARY_TRIED:
            return _LIBRARY, _LIBRARY_ERROR
        _LIBRARY_TRIED = True
        try:
            from ..hip.driver.hip import MetaHIP
            MetaHIP.dll()
        except BaseException as error:  # noqa: BLE001 - the reason is reported below
            _LIBRARY_ERROR = f"the HIP runtime could not load: {error}"
            return None, _LIBRARY_ERROR
        candidates = _library_candidates()
        if not candidates:
            _LIBRARY_ERROR = ("no HIP RT library (hiprt*.dll / libhiprt*.so) was found "
                              "under the ROCm install")
            return None, _LIBRARY_ERROR
        last_error = ""
        for candidate in candidates:
            folder = os.path.dirname(os.path.abspath(candidate))
            try:
                _ensure_dll_folder(folder)
                loaded = ctypes.CDLL(candidate)
            except OSError as error:
                last_error = f"{candidate}: {error}"
                continue
            _LIBRARY = _bind_library(loaded)
            _LIBRARY_PATH = candidate
            _LIBRARY_ERROR = ""
            return _LIBRARY, ""
        _LIBRARY_ERROR = f"could not load the HIP RT library ({last_error})"
        return None, _LIBRARY_ERROR


def _ensure_dll_folder(folder: str) -> None:
    """Make a ROCm folder discoverable for imports on every Python version."""
    if not folder:
        return
    add_dir = getattr(os, "add_dll_directory", None)
    if add_dir is not None:
        # Keep the handle alive for the process; closing it would remove the folder.
        _DLL_HANDLES.append(add_dir(folder))
        return
    path = os.environ.get("PATH", "")
    if folder not in path.split(os.pathsep):
        os.environ["PATH"] = folder + os.pathsep + path


_DLL_HANDLES: List[object] = []


def error_text(code: int) -> str:
    return _ERROR_NAMES.get(int(code), f"hiprtError({code})")


def check(code: int, what: str) -> None:
    if int(code) != 0:
        raise RuntimeError(f"HIP RT {what} failed: {error_text(code)} ({int(code)})")


def bundler_path() -> Optional[str]:
    """ROCm's ``clang-offload-bundler`` beside the compiler, or None."""
    try:
        from ..hip.oop.hip_compiler import HipCompiler
        clang = HipCompiler.clang_path()
    except Exception:  # noqa: BLE001 - no compiler means no bitcode path
        return None
    folder = os.path.dirname(os.path.abspath(clang))
    for name in ("clang-offload-bundler.exe", "clang-offload-bundler"):
        candidate = os.path.join(folder, name)
        if os.path.isfile(candidate):
            return candidate
    return shutil.which("clang-offload-bundler")


def _bundle_targets(bundle: str) -> List[str]:
    bundler = bundler_path()
    if bundler is None:
        return []
    result = subprocess.run([bundler, "--list", "--type=o", f"--input={bundle}"],
                            capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        return []
    return [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]


def link_bitcode(arch: str) -> Tuple[Optional[str], str]:
    """Extract the raw HIP RT bitcode for ``arch`` and return its path."""
    if not arch:
        return None, "the HIP device reports no architecture name"
    key = str(arch)
    with _LOCK:
        cached = _BITCODE.get(key)
        if cached is not None:
            return cached
        candidates = _bitcode_candidates()
        if not candidates:
            reason = "no HIP RT device bitcode (hiprt*.bc) was found under the ROCm install"
            _BITCODE[key] = (None, reason)
            return None, reason
        bundler = bundler_path()
        if bundler is None:
            reason = "clang-offload-bundler was not found beside the ROCm compiler"
            _BITCODE[key] = (None, reason)
            return None, reason
        target = ""
        bundle = ""
        for candidate in candidates:
            for entry in _bundle_targets(candidate):
                if entry.endswith(f"--{key}") and "amdgcn" in entry:
                    bundle, target = candidate, entry
                    break
            if target:
                break
        if not target:
            reason = (f"the HIP RT bitcode has no target for architecture '{key}' "
                      f"(found {', '.join(_bundle_targets(candidates[0])) or 'none'})")
            _BITCODE[key] = (None, reason)
            return None, reason
        try:
            stat = os.stat(bundle)
            identity = f"{bundle}|{stat.st_mtime_ns}|{stat.st_size}|{target}".encode("utf-8")
            digest = hashlib.sha1(identity).hexdigest()[:16]
            folder = os.environ.get("PYGPGPU_HIPRT_CACHE") or os.path.join(
                tempfile.gettempdir(), "pygpgpu_hiprt_bitcode")
            os.makedirs(folder, exist_ok=True)
            output = os.path.join(folder, f"hiprt_{digest}.bc")
            if not (os.path.isfile(output) and os.path.getsize(output) > 0):
                temporary = f"{output}.{os.getpid()}.{threading.get_ident()}.tmp"
                result = subprocess.run(
                    [bundler, "--unbundle", "--type=o", f"--targets={target}",
                     f"--input={bundle}", f"--output={temporary}"],
                    capture_output=True, text=True, timeout=300)
                if result.returncode != 0 or not os.path.isfile(temporary):
                    reason = ("could not extract HIP RT bitcode for "
                              f"{key}: {(result.stderr or result.stdout).strip()}")
                    _BITCODE[key] = (None, reason)
                    return None, reason
                os.replace(temporary, output)
            _BITCODE[key] = (output, "")
            return output, ""
        except BaseException as error:  # noqa: BLE001 - reported as a capability reason
            reason = f"could not extract HIP RT bitcode for {key}: {error}"
            _BITCODE[key] = (None, reason)
            return None, reason


def available(arch: Optional[str] = None) -> Tuple[bool, str]:
    """Whether HIP RT can be used on this machine (and optionally for ``arch``)."""
    key = str(arch or "")
    with _LOCK:
        cached = _AVAILABLE.get(key)
        if cached is not None:
            return cached
        loaded, reason = library()
        if loaded is None:
            _AVAILABLE[key] = (False, reason)
            return False, reason
        if include_dir() is None:
            reason = ("the ROCm install has no include/hiprt/hiprt_device.h header")
            _AVAILABLE[key] = (False, reason)
            return False, reason
        if arch:
            bitcode, reason = link_bitcode(arch)
            if bitcode is None:
                _AVAILABLE[key] = (False, reason)
                return False, reason
        _AVAILABLE[key] = (True, "")
        return True, ""


def reset_cache() -> None:
    """Forget capability/library caching (tests simulate missing runtimes)."""
    global _LIBRARY, _LIBRARY_PATH, _LIBRARY_ERROR, _LIBRARY_TRIED
    with _LOCK:
        _AVAILABLE.clear()
        _BITCODE.clear()
        _LIBRARY = None
        _LIBRARY_PATH = ""
        _LIBRARY_ERROR = ""
        _LIBRARY_TRIED = False


def create_context(device_obj: object) -> int:
    """Create one HIP RT context for ``device_obj`` with the device current."""
    loaded, reason = library()
    if loaded is None:
        raise RuntimeError(f"HIP RT is unavailable: {reason}")
    context = getattr(device_obj, "default_context", None)
    if context is not None:
        context.make_current()  # type: ignore[attr-defined]
    ctxt_value = 0
    try:
        from ..hip.driver import HIP
        current = c_void_p(0)
        HIP.hipCtxGetCurrent(byref(current))
        ctxt_value = int(current.value or 0)
    except BaseException:  # noqa: BLE001 - null context is valid for the implicit runtime
        ctxt_value = 0
    device_id = int(getattr(device_obj, "id", 0))
    creation = _ContextCreationInput(c_void_p(ctxt_value), device_id, 0)
    out = c_void_p(0)
    check(loaded.hiprtCreateContext(API_VERSION, byref(creation), byref(out)),
          "hiprtCreateContext")
    if not out.value:
        raise RuntimeError("HIP RT hiprtCreateContext returned a null context")
    return int(out.value)


def destroy_context(context: int) -> None:
    """Destroy one HIP RT context (a no-op for a null handle)."""
    if not context:
        return
    loaded, reason = library()
    if loaded is None:
        raise RuntimeError(f"HIP RT is unavailable: {reason}")
    check(loaded.hiprtDestroyContext(c_void_p(context)), "hiprtDestroyContext")


__all__ = [
    "AABB_LIST", "API_VERSION", "BUILD", "INVALID_VALUE", "INSTANCE_GEOMETRY",
    "TRIANGLE_MESH", "UPDATE", "available", "check", "create_context",
    "destroy_context", "error_text", "include_dir", "library", "link_bitcode",
    "reset_cache",
]
