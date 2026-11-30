# The CUDA oop layer's MemObject binding: the shared implementation
# (`pygpgpu.cudahip.mem_object_impl`) built with this backend's symbols.
from __future__ import annotations

from ..driver import CUDA, CUdeviceptr
from .cuobject import CUObject
from ...cudahip.mem_object_impl import build_mem_object

MemObject = build_mem_object(CUObject, "cuMemFree_v2", CUDA, CUdeviceptr)
