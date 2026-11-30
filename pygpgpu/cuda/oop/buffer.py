# The CUDA oop layer's buffer binding: the shared implementation
# (`pygpgpu.cudahip.buffer_impl`) built with this backend's symbols.
#
# CUDA was the implementation's original spelling, so the names below are the
# ones its signature table documents. HIP's binding is the same shape with its
# own names -- that pair of files is where the two backends' real difference
# lives.
from __future__ import annotations

from ..driver import CUDA, CUdeviceptr
from .mem_object import MemObject
from ...cudahip.buffer_impl import build_buffer

Buffer = build_buffer(CUDA, "cuMemAlloc_v2", "cuMemcpyHtoDAsync_v2",
                      "cuMemcpyDtoHAsync_v2", CUdeviceptr, MemObject)
