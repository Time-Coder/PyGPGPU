"""PyGPGPU: decorate a Python function and it runs on the GPU (OpenCL / CUDA / HIP).

The top level aggregates the commonly used public API so you do not have to
remember subpackage names::

    from pygpgpu import kernel, gpu, float4             # @kernel / device builtins / vector types
    from pygpgpu import list_devices, get_device
    from pygpgpu import kernel_import                    # import hook for handwritten .cl/.cu/.hip files

    import pygpgpu
    pygpgpu.config.type_map = {float: np.float64}        # process-wide settings

Subpackage paths (pygpgpu.kernel / pygpgpu.vec_types / pygpgpu.opencl / ...)
still work. Note that top-level `pygpgpu.kernel` refers to the @kernel
decorator (same name as the subpackage; the top level exports the decorator),
so to use things from the submodules write `from pygpgpu.kernel import ...`.
"""
from typing import List, Optional, Sequence

# `__version__` is the one place the release number is written. pyproject.toml
# reads it from here with `attr`, so the published metadata and this attribute
# cannot disagree -- setuptools parses the literal with an AST reader rather than
# importing the package, which matters because importing `pygpgpu` pulls in pygf
# (and its numpy patches) plus the whole public API surface.
#
# It is a literal rather than an `importlib.metadata` lookup because PyGPGPU still
# supports Python 3.7, where `importlib.metadata` does not exist, and because a
# source tree that was never installed would otherwise have no version at all.
__version__ = "0.4.0"

# pygf owns the whole numpy surface for its types: importing it patches numpy.array
# (patch_nparray), the array constructors, and installs the VectorArray view whose
# elements are vectors rather than records. PyGPGPU takes no part in that -- it only
# registers the vector types it adds (8/16-wide, char/uchar/short families), so their
# arrays get the same element access. See pygf/vector_array.py.
try:
    import pygf  # noqa: F401  (applies the numpy.array patch on import)
except ImportError as failure:
    # pygf publishes no __version__, so an incompatible install surfaces as a missing
    # attribute somewhere in the vector classes; name the requirement at the one import
    # every failure goes through, instead of an AttributeError far from the cause.
    raise ImportError(
        "pygpgpu needs pygf>=0.6.0 (the vector base classes and the numpy surface "
        f"its types share) -- importing it failed: {failure}") from failure

# ---------- Top-level export: the process-wide settings object ----------
# One instance, published as `pygpgpu.config`, and the only way a process-wide setting is
# changed. Every value is read lazily by the code that owns it, so importing this pulls in
# no GPU runtime and no translator.
from .settings import Config, config  # noqa: E402

# ---------- Top-level exports: public API of kernel ----------
# kernel subpackage's __all__ copied as-is (top-level kernel is the @kernel decorator)

from .kernel import (
    DEFAULT_BACKEND_ORDER,
    PyKernel,
    available_devices,
    list_devices,
    get_device,
    inline,
    kernel,
)
# The future a non-blocking launch answers -- one class for both consumption
# styles: `future.result()` blocks, `await future` bridges onto the loop.
# See pygpgpu/futures.py for the contract.
from .futures import Future
# The dual-sided device builtins are plain functions, so they are exported here directly:
# `from pygpgpu import get_global_id, atomic_add`. Inside a @kernel body the translator
# recognizes each one by the object it resolves to and emits the device call.
from .kernel.builtins import *  # noqa: F403
from .kernel.builtins import __all__ as _builtin_names

# The @graph decorator: a body of kernel launches, walked once into a fixed DAG
# and audited against its arrays; the python backend runs the same body serially.
from .graph import graph

# The device-side library function registry: a way to name a device function that already
# exists (a compiler intrinsic, or a `__device__` function in a header) and call it from a
# kernel body under a name of your own.
from .kernel.device_library import device_function

# ---------- Top-level exports: public API of vec_types ----------

from .vec_types import (
    char2, char4,
    uchar2, uchar4,
    short2, short4,
    ushort2, ushort4,
    int2, int3, int4,
    uint2, uint3, uint4,
    float2, float3, float4,
    double2, double3, double4,
    genVec, genVec2, genVec3, genVec4,
    # the semantic aliases pygf gives the shared vectors (half variants stay
    # pygf-only: the device backends do not carry fp16 vectors)
    color3d, color3f, color4d, color4f,
    normal3d, normal3f, point3d, point3f,
    texCoord2d, texCoord2f, texCoord3d, texCoord3f,
    vector3d, vector3f,
    vec2, vec3, vec4,
)
# The 8/16-wide vectors are NOT top-level exports: they are OpenCL storage
# types, not kernel types -- no CUDA or HIP C declares them, and a type one
# backend has would make one body mean different things per device. They live
# beside the only backend that declares them, and a kernel refuses the width
# everywhere (see kernel.translator.vectors.KERNEL_VECTOR_WIDTHS). A host user
# of the numeric swizzles imports from pygpgpu.opencl.driver.vec_types.
from .vec_types import funcs          # dual-purpose function library: runs on the host, translates to device builtins inside @kernel

# ---------- Top-level export: the backend-neutral image type ----------
# Kernels index an Image like an array (src[y, x]); the subscript is translated into
# each backend's sampling call, and the python backend runs the host implementation
# in image.py, so one kernel yields the same numbers everywhere.
from .image import Image, ImageAddress, ImageFilter

# The ray-tracing host layer: a scene of triangles a kernel traverses with `trace`.
# Host-only by construction (a Scene builds its device structure lazily at the first
# launch), so re-exporting the subpackage costs importing it nothing but numpy.
from . import rt  # noqa: E402


# ---------- Top-level export: the import hook for handwritten kernel files ----------

# The one hook: same-named `.cl`/`.cu`/`.hip` files become one module, and a single-backend
# file is a module with one backend. It is runtime-free by construction -- the file system
# until a kernel is actually called, and only that kernel's backend then -- so it imports
# directly rather than through a lazy proxy.
from .kernel_import import kernel_import  # noqa: E402  (needs the imports above)


# ---------- Top-level export: the host-side CUDA libraries ----------
#
# The CUDA math libraries (cuBLAS, cuSOLVER, cuFFT, cuSPARSE, the CUDA runtime) are
# bound with ctypes under pygpgpu/cuda/libraries. They are HOST-side: a gemm is an
# array-level operation the host performs, not something a @kernel body can call.
#
# They are reached through a lazy module proxy, because importing one of them pulls
# in the CUDA driver and therefore starts its background initialization -- which
# `import pygpgpu` must not do. The proxy imports the real module on the first
# attribute read, so the cost is paid by the caller who actually uses a library.
import importlib  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

# The names the proxy publishes: the pythonic wrappers and the two entry points
# that name the libraries themselves.
# The proxies' vocabularies are None here, which means "derive on first read" --
# each library package's own `__all__` is the one list (the kernel_import/tables
# pattern), and importing the library package must stay free of driver work, so the
# derivation waits for the first attribute read.
_CUDA_LIBRARY_EXPORTS:Optional[Sequence[str]] = None
_HIP_LIBRARY_EXPORTS:Optional[Sequence[str]] = None


def _make_library_proxy(proxy_name:str, package:str,
                        exports:Optional[Sequence[str]],
                        doc:str)->types.ModuleType:
    """A module object that imports a backend's libraries on first attribute read.

    The proxy is a real module (so it has a name, a docstring and a repr), but its
    attributes are resolved through ``__getattr__``, which imports the real package
    the first time one is read. After that the real module is in ``sys.modules`` and
    every later read is an ordinary attribute lookup.

    The proxy is registered in ``sys.modules`` under its own name, which is what
    makes BOTH natural spellings work::

        from pygpgpu import cuda_libraries          # the attribute
        from pygpgpu.cuda_libraries import gemm     # the import

    The second one looks the name up in ``sys.modules`` first, so a proxy that was
    not registered there would answer "No module named ...". Registering it changes
    nothing about the laziness: the real package is still imported only when an
    attribute is read.
    """
    proxy = types.ModuleType(proxy_name)
    proxy.__doc__ = doc
    # The slot writes below are the PEP 562 module-proxy shape: `types.ModuleType`
    # instances are plain objects at type-check time (its stub models neither `__all__`
    # nor a per-module `__getattr__`), so each write goes through `setattr` -- never
    # widened away in a table that would silence the whole module for every other
    # diagnostic kind.

    def _exports()->Sequence[str]:
        """The proxy's vocabulary: the library package's own `__all__`.

        ``None`` means "derive on first read" (the two library proxies): importing
        the library package must stay free of driver initialization, so the name
        list resolves when the first attribute is read instead of at import. The
        derivation is the kernel_import/tables pattern -- the vocabulary lives where
        it is implemented, and the two lists cannot drift.
        """
        if exports is not None:
            return exports
        module = importlib.import_module(package, __name__)
        names:Sequence[str] = tuple(getattr(module, "__all__"))
        setattr(proxy, "__all__", list(names))
        return names

    def _resolve(name:str)->object:
        if name not in _exports():
            raise AttributeError(f"module {proxy_name!r} has no attribute {name!r}")

        module = importlib.import_module(package, __name__)
        value:object = getattr(module, name)
        setattr(proxy, name, value)
        return value

    setattr(proxy, "__getattr__", _resolve)   # PEP 562; the stub cannot model it
    sys.modules[proxy.__name__] = proxy
    return proxy


cuda_libraries = _make_library_proxy(
    "pygpgpu.cuda_libraries", ".cuda.libraries", _CUDA_LIBRARY_EXPORTS,
    "The host-side CUDA math libraries, bound with ctypes.\n\n"
    "These are HOST-side operations: a gemm moves whole arrays to the device and\n"
    "runs one library call, so it is not expressible inside a @kernel body.\n"
    "The CUDA driver is loaded on first use, never at import time.")

hip_libraries = _make_library_proxy(
    "pygpgpu.hip_libraries", ".hip.libraries", _HIP_LIBRARY_EXPORTS,
    "The host-side HIP math libraries (hipBLAS, hipBLASLt), bound with ctypes.\n\n"
    "These are HOST-side operations: a gemm moves whole arrays to the device and\n"
    "runs one library call, so it is not expressible inside a @kernel body.\n"
    "The HIP runtime is loaded on first use, never at import time.")


#: The lazy top-level exports: names a process only pays for when it touches them.
#: `Tape` pulls the AD transform; the two exceptions live beside the machinery that
#: raises them, and a user catching a kernel compile failure or a host-library failure
#: imports both by the same `pygpgpu.X` spelling.
_LAZY_EXPORTS = {
    "Tape": ("pygpgpu.ad.tape", "Tape"),
    "CompileError": ("pygpgpu.exceptions", "CompileError"),
    "LibraryError": ("pygpgpu.libraries._base", "LibraryError"),
}

__all__ = [
    # kernel
    "kernel", "PyKernel", "DEFAULT_BACKEND_ORDER",
    "list_devices", "get_device", "available_devices",
    # the future a non-blocking launch answers (see pygpgpu/futures.py)
    "Future",
    # the `with inline, kernel(...)` block head; `kernel` is that same callable
    "inline",
    # the @graph decorator (a fixed DAG of kernel launches; see pygpgpu/graph)
    "graph",
    # the process-wide settings (print_info, type_map, default_device, kernel_import)
    "config", "Config",
    # device builtins (dual-sided functions; see pygpgpu/kernel/builtins.py)
    *_builtin_names,
    # the device-side library function registry
    "device_function",
    # images
    "Image", "ImageFilter", "ImageAddress",
    # vec_types (the 8/16-wide vectors are OpenCL's, beside that backend --
    # see the import block above)
    "funcs",
    "char2", "char4",
    "uchar2", "uchar4",
    "short2", "short4",
    "ushort2", "ushort4",
    "int2", "int3", "int4",
    "uint2", "uint3", "uint4",
    "float2", "float3", "float4",
    "double2", "double3", "double4",
    "genVec", "genVec2", "genVec3", "genVec4",
    "color3d", "color3f", "color4d", "color4f",
    "normal3d", "normal3f", "point3d", "point3f",
    "texCoord2d", "texCoord2f", "texCoord3d", "texCoord3f",
    "vector3d", "vector3f",
    "vec2", "vec3", "vec4",
    # the import hook for handwritten kernel files (same-named .cl/.cu/.hip sources)
    "kernel_import",
    # the host-side CUDA libraries (cuBLAS, cuSOLVER, cuFFT, cuSPARSE, the runtime);
    # the proxy imports them on first use, so `import pygpgpu` still loads no runtime
    "cuda_libraries",
    # the host-side HIP libraries (hipBLAS, hipBLASLt), reached the same way
    "hip_libraries",
    # the automatic-differentiation tape (resolved lazily; see __getattr__ below)
    "Tape",
    # the two exceptions a caller catches (resolved lazily; see _LAZY_EXPORTS above)
    "CompileError",
    "LibraryError",
]


def __dir__()->List[str]:
    return sorted(set(globals()) | set(__all__))




def __getattr__(name: str):
    """The lazy exports: names a process only pays for when it differentiates.

    `Tape` lives in `pygpgpu.ad`, whose import pulls the AST transform -- so it is
    resolved on first attribute access instead of at import time, keeping a plain
    `import pygpgpu` on the fast path the benchmarks measure.
    """
    lazy = _LAZY_EXPORTS.get(name)
    if lazy is not None:
        from importlib import import_module
        return getattr(import_module(lazy[0]), lazy[1])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
