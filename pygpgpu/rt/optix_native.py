"""Building and loading the native half of the OptiX backend.

``optix_native.cpp`` holds every OptiX host structure the backend touches -- the build
input, the pipeline options, the SBT -- transcribed in C++ where the compiler checks them
against the real headers. Python reaches them through six exported functions, so no layout
is mirrored in ctypes and no field can drift.

That split is not a preference. A ctypes transcription of the same structures was written
first and reached a state where every ``sizeof`` matched the header and OptiX still answered
``INVALID_VALUE`` from ``optixAccelComputeMemoryUsage``; the C++ half worked on its first
run. The lesson is recorded in ``docs/rt-progress.md``.

The library is built once per checkout into ``__optixcache__`` beside the sources, and a
change to the ``.cpp``, to the SDK path, or to the toolchain rebuilds it. The build needs
``nvcc`` (CUDA toolkit) and the OptiX SDK headers; both are looked up the way the rest of
the package looks up its toolchain.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
from typing import Optional

from ..kernel.source_paths.locks import _ensure_directory, write_lock

#: The cache folder, named like the other generated-artifact folders.
CACHE_FOLDER = "__optixcache__"

#: The library's file name per platform.
_LIBRARY_NAMES = {
    "win32": "pygpgpu_optix.dll",
    "darwin": "libpygpgpu_optix.dylib",
}
_DEFAULT_LIBRARY_NAME = "libpygpgpu_optix.so"


def library_name() -> str:
    return _LIBRARY_NAMES.get(sys.platform, _DEFAULT_LIBRARY_NAME)


def native_source_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "optix_native.cpp")


def _toolkit_bin() -> Optional[str]:
    """The CUDA toolkit's ``bin`` folder, where ``nvcc`` lives."""
    root = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if root:
        candidate = os.path.join(root, "bin")
        if os.path.isdir(candidate):
            return candidate
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        for name in ("nvcc.exe", "nvcc"):
            if os.path.isfile(os.path.join(entry, name)):
                return entry
    return None


def _include_dirs() -> "list[str]":
    """``-I`` folders: the OptiX SDK headers and the CUDA toolkit's."""
    from .optix_probe import sdk_include_dirs

    includes = list(sdk_include_dirs())
    toolkit = _toolkit_bin()
    if toolkit is not None:
        cuda_include = os.path.join(os.path.dirname(toolkit), "include")
        if os.path.isdir(cuda_include):
            includes.append(cuda_include)
    return includes


def is_buildable() -> "tuple[bool, str]":
    """Whether the native half can be built here, and why not when it cannot."""
    from .optix_probe import sdk_include_dirs

    if not sdk_include_dirs():
        return False, ("no OptiX SDK headers: set OPTIX_PATH to the SDK root, or install "
                       "the SDK")
    if _toolkit_bin() is None:
        return False, "no CUDA toolkit (nvcc was not found on PATH or under CUDA_PATH)"
    return True, ""


def _digest(include_dirs: "list[str]") -> str:
    """What the built library depends on: the source, the headers' location, the compiler."""
    with open(native_source_path(), "rb") as handle:
        source = handle.read()
    material = hashlib.md5(source)
    for directory in include_dirs:
        material.update(directory.encode("utf-8"))
    return material.hexdigest()[:16]


def build_library(force: bool = False) -> str:
    """Build (or reuse) the native library and return its path.

    Both the compile and the "is it current" test are serialized: two threads compiling the
    same source into one file would truncate each other's output, the same fact the kernel
    caches carry (``source_paths.write_lock``).
    """
    buildable, reason = is_buildable()
    if not buildable:
        raise RuntimeError(f"the OptiX backend cannot be built: {reason}")
    includes = _include_dirs()
    directory = os.path.join(os.path.dirname(native_source_path()), CACHE_FOLDER)
    _ensure_directory(directory)
    output = os.path.join(directory, library_name())
    stamp = output + ".digest"
    digest = _digest(includes)
    with write_lock(output):
        current = False
        if not force and os.path.isfile(output) and os.path.isfile(stamp):
            try:
                with open(stamp, "r", encoding="utf-8") as handle:
                    current = handle.read().strip() == digest
            except OSError:
                current = False
        if current:
            return output
        command = ["nvcc", "-shared", "-O2"]
        for include in includes:
            command.extend(["-I", include])
        command.extend(["-o", output, native_source_path(), "-lcuda"])
        if sys.platform == "win32":
            # OptiX's own loader queries the registry for the runtime, so the shared library
            # has to resolve that import.
            command.append("-ladvapi32")
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(
                "the OptiX backend's native library did not build:\n"
                f"{completed.stdout}\n{completed.stderr}")
        with open(stamp, "w", encoding="utf-8") as handle:
            handle.write(digest)
    return output


def load_library() -> ctypes.CDLL:
    """The native library, built on first use and loaded with its signatures bound."""
    return _bind(ctypes.CDLL(build_library()))


def _bind(library: ctypes.CDLL) -> ctypes.CDLL:
    """Declare the exported functions' types.

    Every pointer is ``c_void_p`` and every size ``c_uint64``: the handles are opaque, and a
    narrower integer silently truncates a pointer on a 64-bit build.
    """
    library.pygpgpu_optix_create.restype = ctypes.c_void_p
    library.pygpgpu_optix_create.argtypes = [
        ctypes.c_uint64,          # CUcontext
        ctypes.c_char_p,          # the compiled .optixir
        ctypes.c_uint64,          # its size
        ctypes.POINTER(ctypes.c_float),   # world-space vertices
        ctypes.c_uint64,          # vertex count
        ctypes.c_uint32,          # launch parameter size
    ]
    library.pygpgpu_optix_create_scenes.restype = ctypes.c_void_p
    library.pygpgpu_optix_create_scenes.argtypes = [
        ctypes.c_uint64,          # CUcontext
        ctypes.c_char_p,          # the compiled .optixir
        ctypes.c_uint64,          # its size
        ctypes.c_uint32,          # launch parameter size
        ctypes.c_uint32,          # scene count
        ctypes.POINTER(ctypes.c_float),   # concatenated world-space vertices
        ctypes.POINTER(ctypes.c_uint64),  # triangle count per scene
        ctypes.POINTER(ctypes.c_char_p),  # callable program entry names
        ctypes.c_uint32,          # callable count
        ctypes.c_void_p,          # custom primitive AABB bounds (6 floats per prim)
        ctypes.c_void_p,          # custom primitive count per scene
        ctypes.c_void_p,          # custom primitive class id per primitive
        ctypes.c_void_p,          # custom primitive class count per scene
        ctypes.c_uint32,          # sum of custom primitive class counts
    ]
    library.pygpgpu_optix_create_scenes_adopt.restype = ctypes.c_void_p
    library.pygpgpu_optix_create_scenes_adopt.argtypes = (
        library.pygpgpu_optix_create_scenes.argtypes
        + [ctypes.POINTER(ctypes.c_uint64)])   # adopted vertex buffer per scene (0 = upload)
    library.pygpgpu_optix_custom_traversable_at.restype = ctypes.c_uint64
    library.pygpgpu_optix_custom_traversable_at.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32]
    library.pygpgpu_optix_launch.restype = ctypes.c_int
    library.pygpgpu_optix_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    library.pygpgpu_optix_traversable.restype = ctypes.c_uint64
    library.pygpgpu_optix_traversable.argtypes = [ctypes.c_void_p]
    library.pygpgpu_optix_traversable_at.restype = ctypes.c_uint64
    library.pygpgpu_optix_traversable_at.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    library.pygpgpu_optix_triangle_count.restype = ctypes.c_uint64
    library.pygpgpu_optix_triangle_count.argtypes = [ctypes.c_void_p]
    library.pygpgpu_optix_triangle_count_at.restype = ctypes.c_uint64
    library.pygpgpu_optix_triangle_count_at.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    library.pygpgpu_optix_vertices.restype = ctypes.c_uint64
    library.pygpgpu_optix_vertices.argtypes = [ctypes.c_void_p]
    library.pygpgpu_optix_vertices_at.restype = ctypes.c_uint64
    library.pygpgpu_optix_vertices_at.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    library.pygpgpu_optix_scene_count.restype = ctypes.c_uint32
    library.pygpgpu_optix_scene_count.argtypes = [ctypes.c_void_p]
    library.pygpgpu_optix_destroy.restype = None
    library.pygpgpu_optix_destroy.argtypes = [ctypes.c_void_p]
    library.pygpgpu_optix_error.restype = ctypes.c_char_p
    library.pygpgpu_optix_error.argtypes = []
    return library


__all__ = ["CACHE_FOLDER", "build_library", "is_buildable", "library_name", "load_library"]
