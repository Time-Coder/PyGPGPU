# The HIP graph layer's buffer shape: the graph-lifetime allocation the
# executor's nodes point at. The executor (`graph_exec.py`) and the receiver
# mixin both name it, so it lives apart the way CUDA's `graph_base.py` does --
# HIP's ABI is CUDA's, and the entry-point spelling is what differs.
from __future__ import annotations

import numpy as np

from ..driver import HIP, CUdeviceptr as HIPDeviceptr
from .buffer import Buffer
from .context import Context


class GraphBuffer:
    """A device buffer owned by a graph for its whole lifetime.

    Not a pool buffer: the context's buffers are handed out per launch and
    released on completion, and a graph's baked pointers must survive between
    calls. The backing `Buffer` is created directly and never returned to a
    pool; its `_host_ptr` is re-bound per call (`set_data` for the upload,
    `bind_data` for a read-only argument), which is what points the
    device-to-host copy of the read-back round at the right array.
    """

    def __init__(self, context: Context, nbytes: int) -> None:
        self.buffer: Buffer = context.create_buffer(nbytes)
        self.nbytes: int = nbytes

    def initialize(self, data: np.ndarray) -> None:
        """Write one host array into the buffer, once, synchronously (G-17).

        A creation's buffer is a long-lived allocation no launch ever uploads: the
        oracle reads `np.zeros` (and `np.full`'s fill) every call, so the buffer's ONE
        write at instantiation has to say the same thing, or the device reads whatever
        pages the allocation landed on. The synchronous copy is safe here -- the
        instantiation runs before any launch of this graph, with the context current.
        HIP's ABI is CUDA's, so the spelling is `hipMemcpyHtoD` over CUDA's
        `cuMemcpyHtoD_v2` -- the same three arguments, no kind, no stream.
        """
        host_ptr, contiguous = self.buffer._host_pointer_of(data)
        HIP.hipMemcpyHtoD(HIPDeviceptr(self.buffer.id.value), host_ptr, self.nbytes)
