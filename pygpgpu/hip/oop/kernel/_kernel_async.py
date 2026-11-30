# The HIP kernel's async mixin: the CUDA/HIP shared implementation
# (`pygpgpu.cudahip.kernel_async_impl`) built with this backend's driver object,
# launch entry point, log name, and the support module's future helpers.
from __future__ import annotations

from ...driver import HIP
from ._kernel_support import _async_workers, _deliver, _set_future_error
from ....cudahip.kernel_async_impl import build_kernel_async

_KernelAsyncMixin = build_kernel_async(HIP, "hipModuleLaunchKernel", "HIP",
                                       _async_workers, _deliver, _set_future_error)
