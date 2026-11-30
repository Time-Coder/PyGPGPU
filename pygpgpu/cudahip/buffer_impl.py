# The CUDA/HIP shared oop layer: one implementation of everything the two backends
# genuinely agree on, built per backend by `build_buffer` with the backend's symbols.
#
# HIP's ABI is CUDA's, and the two backends' oop layers were two hand-kept copies of the
# same code -- a `set_data` gating fix had to be applied twice (see the comment in
# `set_data` below), and it is exactly that drift this layer removes. The mechanism is
# deliberately plain: `build_buffer` takes the backend's driver object, the runtime's
# three real entry-point names (strings its `Func.__getattr__` resolves -- `cuMemAlloc_v2`
# on CUDA, `hipMalloc` on HIP), its device-pointer type and its object base, and closes
# over them in the class body. The diff between the two old hand copies becomes the
# handful of arguments at the binding.
#
# What stays per backend: the driver module (its discovery, its error tables, its
# entry-point names), the object base's callback registry, and any body the two
# genuinely disagree on. The binding modules (`cuda/oop/buffer.py`,
# `hip/oop/buffer.py`) are where a reader answers "which runtime and which names".
from __future__ import annotations

from ctypes import c_void_p, pointer
import ctypes
from typing import Optional, Tuple, Union
from typing_extensions import override

import numpy as np


def build_buffer(DRIVER:object, ALLOC:str, COPY_IN:str, COPY_OUT:str,
                 DevicePtr:type, Base:type)->type:
    """One backend's Buffer, over its own driver object and entry-point names."""

    alloc = getattr(DRIVER, ALLOC)
    copy_in = getattr(DRIVER, COPY_IN)
    copy_out = getattr(DRIVER, COPY_OUT)

    class Buffer(Base):
        # `Base` is the factory's parameter: ty reports the dynamic base as an
        # unsupported-base warning, which is the pattern's known cost -- the
        # real base is a per-backend module's class, checked there.

        def __init__(self, size:int):
            buffer_id = DevicePtr(0)
            ptr_buffer_id = pointer(buffer_id)
            alloc(ptr_buffer_id, size)
            Base.__init__(self, buffer_id, None, None, size)

        @override
        def write(self, stream, origin:Union[int, Tuple[int,...]]=0, region:Optional[Union[int, Tuple[int,...]]]=None, host_ptr:Optional[c_void_p]=None):
            if region is None:
                region = self._size

            if host_ptr is None:
                host_ptr = self._host_ptr

            copy_in(DevicePtr(self.id.value + self._byte_offset(origin)), host_ptr, region, stream.id)
            return stream.record_event()

        @override
        def read(self, stream, origin:Union[int, Tuple[int,...]]=0, region:Optional[Union[int, Tuple[int,...]]]=None, host_ptr:Optional[c_void_p]=None):
            if region is None:
                region = self._size

            if host_ptr is None:
                host_ptr = self._host_ptr

            copy_out(host_ptr, DevicePtr(self.id.value + self._byte_offset(origin)), region, stream.id)
            return stream.record_event()

        def _host_pointer_of(self, data:Union[bytes, bytearray, np.ndarray])->Tuple[ctypes.c_void_p, np.ndarray]:
            """The host pointer and the (contiguous) data a copy would read from."""
            if isinstance(data, bytes):
                size: int = len(data)
                host_ptr = (ctypes.c_ubyte * size).from_buffer_copy(data)
            elif isinstance(data, bytearray):
                size = len(data)
                host_ptr = (ctypes.c_ubyte * size).from_buffer(data)
            else:
                if not data.flags['C_CONTIGUOUS']:
                    data = np.ascontiguousarray(data)
                host_ptr = data.ctypes.data_as(c_void_p)
                size = data.nbytes
            if size != self._size:
                raise ValueError("data size is not equal to buffer size")
            return host_ptr, data

        def bind_data(self, data:Union[bytes, bytearray, np.ndarray])->None:
            """Remember the caller's data **without** copying it to the device.

            Some arguments are never read by the kernel, so their initial contents do not have
            to travel -- but the read-back still needs a host destination, and `read` takes it
            from `_host_ptr`, which only the copy path used to set. Binding the pointer while
            skipping the transfer is what keeps a skipped upload from turning into an invalid
            device-to-host copy at read-back time.
            """
            self._host_ptr, self._data = self._host_pointer_of(data)

        @override
        def set_data(self, stream, data:Union[bytes, bytearray, np.ndarray])->Optional[object]:
            host_ptr, data = self._host_pointer_of(data)
            self._host_ptr = host_ptr
            self._data = data

            # The caller hands over data the host owns (a fresh argument upload, or a gnp array
            # whose dirty_on_host flag the caller already checked), so it is always copied in:
            # gating on Readed here dropped a host-side write to a write-only argument, and the
            # device then saw whatever the buffer pool had left in it.
            return self.write(stream, 0, self._size, host_ptr)

    return Buffer
