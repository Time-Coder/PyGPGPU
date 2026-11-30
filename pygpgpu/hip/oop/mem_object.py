# The HIP oop layer's MemObject binding: the shared implementation
# (`pygpgpu.cudahip.mem_object_impl`) built with this backend's symbols.
from __future__ import annotations

from ..driver import HIP, CUdeviceptr
from .hipobject import HIPObject
from ...cudahip.mem_object_impl import build_mem_object

MemObject = build_mem_object(HIPObject, "hipFree", HIP, CUdeviceptr)
