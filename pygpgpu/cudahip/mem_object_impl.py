# The CUDA/HIP shared oop layer: one implementation of the pooled device-memory object,
# built per backend by `build_mem_object` with the backend's symbols.
#
# The two backends' mem_object.py files were 94% identical text -- the same claim-serial
# protocol (see `use`/`unuse`), the same 1-D-origin rule, the same dirty-time tracking --
# differing only in the object base, the release entry point's name, and the backend
# name in two comments. This factory carries the whole body once; the backend bindings
# (`cuda/oop/mem_object.py`, `hip/oop/mem_object.py`) pass their own base and entry
# point, and any fix lands here reaches both. What stays per backend: the object base's
# callback registry (see cuobject/hipobject) and the runtime's own function names.
from __future__ import annotations

import threading
import time

from enum import IntEnum
from typing import Dict, Union, Tuple, Optional
from ctypes import c_void_p
from abc import abstractmethod
from typing_extensions import override

import numpy as np

from ..constants import HostPointer, KernelFlags

class StreamOf:
    """The shape of a backend's stream this object's abstract signatures need.

    The real Stream/Event classes are per-backend modules (their `record_event`
    returns the backend's own Event type), so the shared implementation annotates
    the minimal protocol instead of naming either one.
    """

    id: object

    def record_event(self) -> object:
        ...


def build_mem_object(Base:type, RELEASE_NAME:str, DRIVER:object, DevicePtr:type)->type:
    """One backend's MemObject, over its own object base and release entry point."""

    release_func = getattr(DRIVER, RELEASE_NAME)

    class MemObject(Base):

        def __init__(self, mem_id, data:Union[bytes, bytearray, np.ndarray, None], host_ptr:HostPointer, size:int):
            self._data:Union[bytes, bytearray, np.ndarray, None] = data
            self._host_ptr:HostPointer = host_ptr
            self._size:int = size
            self._using:bool = False
            # The claim's serial and the lock that guards it: a release arrives from a driver
            # callback thread while the caller's next launch may already hold a new claim (see
            # `use`/`unuse`). Four fields, same contract as the OpenCL pool's.
            self._claim_serial:int = 0
            self._claim_lock:threading.Lock = threading.Lock()
            self._dirty_on_device:bool = False
            self._dirty_on_host:bool = False
            self._device_dirty_time:float = 0.0
            self._kernel_flags:KernelFlags = (KernelFlags.Readed | KernelFlags.Writed)
            Base.__init__(self, mem_id)

        @abstractmethod
        def write(self, stream:StreamOf, origin:Union[int, Tuple[int,...]]=0, region:Optional[Union[int, Tuple[int,...]]]=None, host_ptr:Optional[c_void_p]=None)->object:
            pass

        @abstractmethod
        def read(self, stream:StreamOf, origin:Union[int, Tuple[int,...]]=0, region:Optional[Union[int, Tuple[int,...]]]=None, host_ptr:Optional[c_void_p]=None)->object:
            pass

        @abstractmethod
        def set_data(self, stream:StreamOf, data:Union[bytes, bytearray, np.ndarray])->object:
            pass
    
        @property
        def data(self)->Union[bytes, bytearray, np.ndarray, None]:
            return self._data
    
        @property
        def host_ptr(self)->HostPointer:
            return self._host_ptr
    
        @property
        def size(self)->int:
            return self._size

        @staticmethod
        def _byte_offset(origin:Union[int, Tuple[int, ...]])->int:
            """Return the byte offset for a flat element offset.

            CUDA/HIP buffers are 1-D allocations, so `origin` must be a flat element index.
            A per-dimension tuple (used by image reads/writes on the OpenCL side) has no
            meaningful flat byte address here; reject it instead of silently mis-addressing.
            """
            if isinstance(origin, tuple):
                raise TypeError(
                    f"origin must be a flat element offset for this backend, got a tuple {origin}")
            return int(origin)

        @property
        def using(self)->bool:
            return self._using
    
        @property
        def flags(self)->int:
            # gnp._to_device tests the opencl CL_MEM_READ_ONLY bit to decide the device dirty flag;
            # CUDA device memory is always readable and writable, so returning 0 means "not read-only"
            return 0

        @property
        def dirty_on_device(self)->bool:
            return self._dirty_on_device
    
        @dirty_on_device.setter
        def dirty_on_device(self, dirty:bool)->None:
            self._dirty_on_device = dirty
            self._device_dirty_time = (time.time() if dirty else 0.0)
    
        @property
        def dirty_on_host(self)->bool:
            return self._dirty_on_host
    
        @property
        def device_dirty_time(self)->float:
            return self._device_dirty_time
    
        @dirty_on_host.setter
        def dirty_on_host(self, dirty:bool)->None:
            self._dirty_on_host = dirty

        @property
        def kernel_flags(self)->KernelFlags:
            return self._kernel_flags

        @kernel_flags.setter
        def kernel_flags(self, flags:KernelFlags)->None:
            self._kernel_flags = flags
    
        def use(self)->int:
            """Claim the buffer and return the claim's serial for its release.

            The serial is what makes a *late* release harmless. A pooled buffer is handed back
            from a driver callback (the read-back completion), and a rapid caller can have the
            same buffer handed out again before that callback fires. A release carrying the old
            serial then belongs to a claim that has already ended, and returning it would free
            the new holder's claim -- handing the buffer out twice. The OpenCL pool already
            carried this; CUDA's `unuse()` raised instead, from a driver thread.
            """
            with self._claim_lock:
                if self._using:
                    raise RuntimeError("mem obj is still in using")

                self._using = True
                self._claim_serial += 1
                return self._claim_serial

        def unuse(self, claim_serial:Optional[int]=None)->None:
            """Return the claim made by `use`, identified by its serial.

            A stale serial (or none, from the synchronous path) is handled the way the OpenCL
            pool handles it: a mismatch is a no-op, because the claim it names has already been
            returned and the current holder must keep the buffer.
            """
            with self._claim_lock:
                if not self._using:
                    return
                if claim_serial is not None and claim_serial != self._claim_serial:
                    return

                self._using = False

        @property
        def claim_serial(self)->int:
            """The serial of the claim currently held, for a release that validates it."""
            with self._claim_lock:
                return self._claim_serial
    
        def __len__(self)->int:
            return self._size

        @override
        @staticmethod
        def _prefix()->str:
            return ""

        @override
        @staticmethod
        def _get_info_func()->object:
            return None

        @override
        @staticmethod
        def _info_types_map()->Dict[IntEnum, type]|None:
            return None

        @override
        @staticmethod
        def _info_enum()->type|None:
            return None

        @override
        @staticmethod
        def _release_func()->object:
            return release_func
    return MemObject
