"""The binding machinery, from the shared package.

The CUDA math libraries and the HIP ones are bound the same way -- lazily loaded DLL, a
signature table, a status code turned into a ``LibraryError`` -- so the machinery lives in
``pygpgpu/libraries`` and each backend's package brings its own tables. This module is a
re-export, kept so the libraries of this package import ``._base`` as before.
"""
from __future__ import annotations

from ...libraries._base import (
    CUDA_ERROR_INVALID_CONTEXT,
    Library,
    LibraryError,
    MetaLibrary,
    add_dll_folder,
    resolve_dll,
)

# The DLLs the libraries of this package bind are installed by the NVIDIA CUDA
# Toolkit, NOT by the display driver: a machine whose driver works (kernels compile
# through the driver's NVRTC) but that has no toolkit fails at the first library call
# with the loader's FileNotFoundError. The hint names the package, which is the fact
# the loader's message cannot carry.
CUDA_TOOLKIT_HINT:str = (
    "this DLL ships with the NVIDIA CUDA Toolkit, not with the display driver: install "
    "the toolkit (https://developer.nvidia.com/cuda-downloads) and point CUDA_PATH at "
    "it, or add its bin folder to PATH")

__all__ = [
    "CUDA_ERROR_INVALID_CONTEXT",
    "CUDA_TOOLKIT_HINT",
    "Library",
    "LibraryError",
    "MetaLibrary",
    "add_dll_folder",
    "resolve_dll",
]
