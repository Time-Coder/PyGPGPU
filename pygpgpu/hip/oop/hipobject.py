from __future__ import annotations

from ctypes import c_int, c_void_p, pointer
from typing import Dict, Optional, Union, TYPE_CHECKING
from abc import ABC, abstractmethod
import itertools
import queue
import threading
import weakref

from ..driver import HIPInfo

if TYPE_CHECKING:
    from .context import Context
    from .device import Device


class _DriverReclaimer:
    """One daemon thread that performs every collected object's driver destroy.

    A weakref finalizer runs on WHATEVER thread drops the last reference, and
    one of those threads is the driver's own callback thread (the callbacks
    this package registers on a stream run python there, and an allocation on
    that thread can trigger a garbage collection). Calling the driver from
    that thread while the main thread is inside another driver call WEDGES the
    runtime: the callback thread holds the GIL through the finalizer's python
    frames and then waits for the runtime's internal lock, while the main
    thread holds that lock and needs the GIL to return -- a cycle with no
    escape. Measured on ROCm 7.2: `hipEventDestroy` on the callback thread
    against `hipMemcpyHtoDAsync` on the main thread spins forever.

    The finalizer therefore only ENQUEUES `(ordinal, release_func, obj_id)`
    and this thread performs the call. A ctypes call releases the GIL for the
    duration of the native call, so the reclaimer never holds the GIL across a
    driver call and the cycle cannot form. Each call first selects the owning
    device -- `hipSetDevice` is per-thread state, so this never disturbs the
    launching threads' selection (and must not go through `Context.make_current`,
    whose class-level current-context cache is shared across threads).
    """

    _queue: "queue.SimpleQueue" = queue.SimpleQueue()
    _started: bool = False
    _lock: threading.Lock = threading.Lock()

    @classmethod
    def submit(cls, ordinal: Optional[int], release_func: object,
               obj_id: Union[c_void_p, int]) -> None:
        cls._queue.put((ordinal, release_func, obj_id))
        cls._ensure_thread()

    @classmethod
    def _ensure_thread(cls) -> None:
        if cls._started:
            return
        with cls._lock:
            if cls._started:
                return
            thread = threading.Thread(target=cls._loop,
                                      name="pygpgpu-hip-reclaim", daemon=True)
            thread.start()
            cls._started = True

    @classmethod
    def _loop(cls) -> None:
        from ..driver import HIP
        current_ordinal: Optional[int] = None
        while True:
            ordinal, release_func, obj_id = cls._queue.get()
            try:
                if ordinal is not None and ordinal != current_ordinal:
                    HIP.hipSetDevice(ordinal)
                    current_ordinal = ordinal
                release_func(obj_id)
            except BaseException:
                # A destroy of a handle the runtime no longer knows (or of one
                # a failed device switch left out of scope) is not fatal: the
                # object died either way, and the error's only reader was the
                # finalizer. Re-select the device next time, since the runtime
                # state after a failure is not worth assuming.
                current_ordinal = None


class HIPObject(ABC):

    _instances = weakref.WeakValueDictionary()

    # Registry that lets a native callback find the object it was registered for
    # without the object referencing itself. Storing a ctypes.py_object(self) in
    # the driver's user_data works, but py_object holds a strong reference, so the
    # object formed a cycle with itself and was only reclaimed by the cyclic
    # collector. A registry key plus this weak registry keeps the identity stable
    # for the driver while leaving the reference weak.
    #
    # The key is a NEVER-REUSED counter, not `id(self)`: `id()` is an address, and
    # CPython hands the same address to a new object once the old one is collected,
    # so a callback still queued for a dead stream resolved to whatever object had
    # been created at that address since and ran ITS callbacks (the OpenCL twin of
    # this was measured answering another launch's bytes, K-18). The number also
    # travels BY VALUE, because a pointer into the object would be freed with it.
    _callback_targets:weakref.WeakValueDictionary = weakref.WeakValueDictionary()
    _callback_counter = itertools.count(1)

    def _callback_data(self) -> c_void_p:
        """The void* to hand a driver callback; resolves back via _from_callback."""
        ident:int = next(HIPObject._callback_counter)
        HIPObject._callback_targets[ident] = self
        return c_void_p(ident)

    @classmethod
    def _from_callback(cls, user_data:c_void_p):
        """Resolve the object a callback was registered for, or None if it is gone."""
        try:
            ident = user_data.value if isinstance(user_data, c_void_p) else int(user_data)
        except Exception:
            return None
        if ident is None:
            return None
        return cls._callback_targets.get(ident)

    def __init__(self, id:Union[int, c_void_p]):
        self._id:Union[int, c_void_p] = id
        self._info:Dict[str, object] = {}
        # The device this handle belongs to, for the reclaimer's per-device
        # selection: `hipSetDevice` is per-thread state, and a destroy must
        # run against the handle's own device. `None` means "the caller had
        # no device selected" (a context-less creation), which the reclaimer
        # answers with its current selection.
        self._device_ordinal:Optional[int] = None
        try:
            from .context import Context
            current: Optional[Context] = Context.current()
            if current is not None:
                self._device_ordinal = current.device.id
        except BaseException:
            pass
        self._finalizer = weakref.finalize(self, self._release_with_device,
                                           self._device_ordinal, self._id)
        HIPObject._instances[self.__hash__()] = self

        self._context = None
        if self.__class__.__name__ not in ["Context", "Device", "HipCompiler"]:
            from .context import Context
            self._context = Context.current()

    @property
    def id(self)->Union[int, c_void_p]:
        return self._id
    
    @property
    def context(self)->Context:
        if self.__class__.__name__ == "Context":
            return self
        else:
            return self._context
    
    @property
    def device(self)->Device:
        if self.__class__.__name__ == "Device":
            return self
        else:
            try:
                return self._context.device
            except:
                return None
    
    @staticmethod
    def instance(id:Union[int, c_void_p])->HIPObject:
        if isinstance(id, c_void_p):
            id = id.value

        if id not in HIPObject._instances:
            return None
        
        return HIPObject._instances[id]

    def __hash__(self)->int:
        # A NULL handle is a real state -- a creation the driver refused -- and its
        # `c_void_p.value` is `None`. Returning that made python refuse the object with
        # "`__hash__` method should return an integer", which is a message about hashing
        # for what is really a failed handle. A NULL address hashes as 0.
        if isinstance(self._id, c_void_p):
            return self._id.value or 0
        elif hasattr(self._id, "value"):
            return self._id.value or 0
        else:
            return self._id

    def __getattr__(self, name:str)->object:
        if name in self._info:
            return self._info[name]

        key = None
        info_enum = self._info_enum()
        if hasattr(info_enum, f"{self._prefix()}_{name.upper()}"):
            key = getattr(info_enum, f"{self._prefix()}_{name.upper()}")

        if key is None:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

        value = self._fetch_info(key)
        if key not in HIPInfo.no_cached_info:
            self._info[name] = value

        return value
    
    def __eq__(self, other:HIPObject)->bool:
        return (self.__class__ == other.__class__ and self.id == other.id)
    
    def _fetch_info(self, key)->int:
        get_info_func = self._get_info_func()

        result = c_int(0)
        ptr_result = pointer(result)
        get_info_func(ptr_result, key, self.id)

        return result.value

    def __repr__(self)->str:
        try:
            result = f"{self.__class__.__name__}('{self.name}')"
        except:
            _id = self.id
            if isinstance(_id, int):
                result = f"{self.__class__.__name__}({_id})"
            else:
                _id = _id.value
                result = f"{self.__class__.__name__}(0x{_id:x})"

        return result

    @staticmethod
    @abstractmethod
    def _prefix()->str:
        pass

    @staticmethod
    @abstractmethod
    def _get_info_func()->object:
        pass

    @staticmethod
    @abstractmethod
    def _info_enum()->type|None:
        pass

    @staticmethod
    @abstractmethod
    def _release_func()->object:
        pass

    @classmethod
    def _release(cls, obj_id:Union[c_void_p, int]) -> None:
        """Enqueue the destroy for the reclaimer thread -- never call the driver here.

        This runs as a weakref finalizer, which may be on the driver's own
        callback thread; a direct driver call there wedges the runtime against
        the main thread's in-flight call (see `_DriverReclaimer`). The device
        is unknown on this spelling (finalizers registered before the ordinal
        capture existed), so the reclaimer keeps its current selection.
        """
        release_func = cls._release_func()
        if not obj_id or release_func is None:
            return
        _DriverReclaimer.submit(None, release_func, obj_id)

    @classmethod
    def _release_with_device(cls, ordinal:Optional[int],
                             obj_id:Union[c_void_p, int]) -> None:
        """`_release` with the creating thread's device ordinal attached."""
        release_func = cls._release_func()
        if not obj_id or release_func is None:
            return
        _DriverReclaimer.submit(ordinal, release_func, obj_id)
        