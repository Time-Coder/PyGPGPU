# The HIP oop layer's buffer binding: the shared implementation
# (`pygpgpu.cudahip.buffer_impl`) built with this backend's symbols.
#
# HIP's ABI is CUDA's, so the implementation is CUDA's -- only the runtime's
# entry-point names differ (`hipinfo.py` documents them beside each signature).
# A fix to the shared body now reaches both backends without a second edit,
# which is exactly what the doubled `set_data` gating fix used to cost.
from __future__ import annotations

from ..driver import HIP, CUdeviceptr
from .mem_object import MemObject
from ...cudahip.buffer_impl import build_buffer

Buffer = build_buffer(HIP, "hipMalloc", "hipMemcpyHtoDAsync",
                      "hipMemcpyDtoHAsync", CUdeviceptr, MemObject)
