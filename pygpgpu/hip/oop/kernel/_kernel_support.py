# The HIP kernel modules' shared helpers: the CUDA/HIP shared implementation
# (`pygpgpu.cudahip.kernel_support_impl`) built with this backend's pool-thread name.
# HIP has no texture/surface paths, so no handle hook is needed here.
from __future__ import annotations

from ....cudahip.kernel_support_impl import build_kernel_support

_Support = build_kernel_support("pygpgpu-hip")

complex_of_dtype = _Support.complex_of_dtype
_async_executor = None            # the pool is created on first use (see _async_workers)
_async_executor_lock = None       # owned by the factory's closure
_async_workers = _Support._async_workers
_set_future_error = _Support._set_future_error
_deliver = _Support._deliver
_structure_bytes = _Support._structure_bytes
