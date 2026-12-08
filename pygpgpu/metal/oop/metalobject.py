"""A base class for objects that wrap one Objective-C handle.

Metal has no release-style destroy beyond dropping the last reference, so this
type mirrors the shape of the other backends' `CUObject`/`CLObject` without
their info-query machinery: an object owns one raw handle (`id`) and releases it
when collected -- through the reclaimer thread, never inline (see
`_ObjCReclaimer`).

**`id` answers a handle wrapper, not a bare `int`.** The numpy layer keys the
per-device copies of an array on `cmd_queue.context.id.value`
(`pygpgpu/numpy/ndarray.py`), which is the ctypes shape OpenCL and CUDA answer
with; a plain `int` there raises `AttributeError: 'int' object has no attribute
'value'`. The wrapper below gives Metal the same protocol while staying a real
integer for the driver, so `obj.id == 0` and `obj.id.value == 0` both work and a
handle can still be passed straight to `objc_msgSend`.
"""
from __future__ import annotations

import queue
import threading
from typing import Optional

from ..driver.objc import ObjC


class _ObjCReclaimer:
    """One daemon thread that performs every collected object's objc_release.

    A finalizer runs on WHATEVER thread drops the last reference, and under the
    suite's threaded tests that is a concurrent worker or a garbage collection
    sweeping several threads' objects at once. Calling `objc_release` from such
    a thread while other threads are inside `objc_msgSend` SEGFAULTS the
    interpreter on the macOS 15 runner (Apple Paravirtual device, the first
    machine this surface ever ran on): CI run 20's crash dump has the main
    thread inside `Garbage-collecting -> metalobject.__del__ -> objc.release`
    while four poller threads sat in `completion._run` and three bridge workers
    held frames. The release and the sends race inside the Objective-C runtime,
    which `objc_release` does not make safe for us by itself here.

    The finalizer therefore only ENQUEUES the handle and this thread performs
    the release, serialized one at a time -- the same shape HIP's
    `_DriverReclaimer` carries (the wedged-destroy precedent there), and for
    the same reason: a destroy of a driver object must not run on whatever
    thread happened to drop a reference.
    """

    _queue: "queue.SimpleQueue" = queue.SimpleQueue()
    _started: bool = False
    _lock: threading.Lock = threading.Lock()

    @classmethod
    def submit(cls, obj_id: int) -> None:
        cls._queue.put(obj_id)
        cls._ensure_thread()

    @classmethod
    def _ensure_thread(cls) -> None:
        if cls._started:
            return
        with cls._lock:
            if cls._started:
                return
            thread = threading.Thread(target=cls._loop,
                                      name="pygpgpu-metal-reclaim", daemon=True)
            thread.start()
            cls._started = True

    @classmethod
    def _loop(cls) -> None:
        while True:
            obj_id = cls._queue.get()
            try:
                ObjC.release(obj_id)
            except BaseException:
                # A release of a handle the runtime no longer knows is not
                # fatal: the object died either way, and the error's only
                # reader was the finalizer.
                pass


class Handle(int):
    """An Objective-C handle that reads like the ctypes value objects.

    It is an `int` subclass, so it can be handed to a ctypes `c_void_p` argument
    and compared against zero without unwrapping; `.value` exists because the
    shared numpy layer reads it.
    """

    @property
    def value(self)->int:
        return int(self)

    @classmethod
    def of(cls, handle:object)->"Handle":
        """Wrap a handle that may already be a `Handle`, an int or a ctypes value."""
        if isinstance(handle, Handle):
            return handle
        # `getattr` with a runtime name is `Any` by typeshed's own signature; the value
        # is narrowed immediately by taking it as `object`.
        inner:object = getattr(handle, "value", handle)
        return cls(int(inner))


class MTLObject:
    """One Objective-C object, retained on construction and released on collection."""

    def __init__(self, object_id:int)->None:
        # `alloc` hands back a +1 reference, while handles arriving from the
        # framework (a device from MTLCopyAllDevices, a buffer from a queue) are
        # +0 autoreleased. Retaining unconditionally makes the python wrapper own
        # its handle, so collecting the wrapper is what frees it; the extra
        # reference the framework already held is released by its own pool.
        self._object_id:int = int(ObjC.retain(int(object_id))) if object_id else 0

    @property
    def id(self)->Handle:
        return Handle.of(self._object_id)

    def __del__(self)->None:
        object_id:Optional[int] = getattr(self, "_object_id", None)
        if object_id:
            try:
                # The reclaimer thread performs the release -- never inline
                # (see `_ObjCReclaimer`). The enqueue is plain python and safe
                # from any thread.
                _ObjCReclaimer.submit(object_id)
            except Exception:  # noqa: BLE001  (a finalizer must not raise)
                pass
            self._object_id = 0

    def __repr__(self)->str:
        return f"{self.__class__.__name__}({self._object_id:#x})"
