"""The stand-ins the Metal queue-pool tests share.

None of these needs a Metal device: the pool is bookkeeping (which queue a
launch takes, and what a full pool does) and the poller is a loop that advances
whatever it is watching. The stubs stand in for exactly what the device would be
doing -- one queue per launch that may overlap, and a command buffer that
finishes some number of polls later.

They live here rather than in one test module because two of the modules below
use them, and a stub that drifted between two copies would be two different
classes for the tests that compare them.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import List, Optional

from pygpgpu.metal.driver.objc import ObjC
from pygpgpu.metal.oop.completion import CompletionWatcher
from pygpgpu.metal.oop.queue_pool import STREAM_POOL_SIZE, _QueuePoolMixin


class _Queue:
    """One stand-in `MTLCommandQueue`: just the pool flag and an identity."""

    def __init__(self, index:int)->None:
        self.index:int = index
        self.busy:bool = False


class _Pool(_QueuePoolMixin):
    """The mixin with its four attributes, and a queue factory that counts."""

    def __init__(self)->None:
        self._sync_queues:OrderedDict[int, _Queue] = OrderedDict()
        self._async_queues:List[_Queue] = []
        self._async_slots:threading.Semaphore = threading.Semaphore(STREAM_POOL_SIZE)
        self._queue_lock:threading.RLock = threading.RLock()
        self.created:int = 0

    def create_command_queue(self)->_Queue:
        self.created += 1
        return _Queue(self.created)


class _Steps:
    """A launch that finishes after a fixed number of poller steps."""

    def __init__(self, steps:int)->None:
        self.steps:int = steps
        self.polls:int = 0

    def poll(self)->bool:
        self.polls += 1
        return self.polls >= self.steps


class _Exploding:
    """A launch whose step raises; the poller must survive it."""

    def __init__(self)->None:
        self.polls:int = 0

    def poll(self)->bool:
        self.polls += 1
        raise RuntimeError("the status read failed")


class _RecordingObjC:
    """The four framework calls a completion makes, without a Metal runtime."""

    released:List[int] = []

    @staticmethod
    def send_int(obj:int, sel_name:str) -> int:
        # 4 is `MTLCommandBufferStatusCompleted`; the launch reads as finished.
        return 4

    @staticmethod
    def send_ptr(obj:int, sel_name:str) -> int:
        return 0

    @staticmethod
    def describe(obj:int) -> str:
        return ""

    @staticmethod
    def release(obj:int) -> None:
        _RecordingObjC.released.append(int(obj))


class _EnqueueContext:
    """A context with the watcher and the pool release a launch reaches for."""

    def __init__(self) -> None:
        self.completion:CompletionWatcher = CompletionWatcher()
        self.released:int = 0

    def release_async_queue(self, queue:object) -> None:
        self.released += 1


class _EnqueueQueue:
    """A queue that answers a command buffer and remembers its context."""

    def __init__(self, context:_EnqueueContext) -> None:
        self.context:_EnqueueContext = context
        self.busy:bool = True


class _FakeMsg:
    """`objc_msgSend` as a callable object.

    `ObjC.send` sets `restype`/`argtypes` on it before every call, which is exactly
    the shared mutable state the bridge's lock protects -- and exactly what a python
    callable object can hold, where a bound method cannot.
    """

    def __init__(self) -> None:
        self.restype:object = None
        self.argtypes:List[object] = []

    def __call__(self, obj:int, sel:int, *args:object) -> int:
        return 0


class _FakeObjC:
    """The two libobjc symbols `ObjC.send` and `ObjC.sel` reach for."""

    def __init__(self) -> None:
        self.objc_msgSend:_FakeMsg = _FakeMsg()

    @staticmethod
    def sel_registerName(name:bytes) -> int:
        return 7


class _BlockingWait:
    """A stand-in for `-waitUntilCompleted`: it blocks until told to finish.

    On a device this runs for the kernel's whole duration, which is why it is the
    one message that must not hold the bridge's lock. `lock_free` records whether
    `_send_lock` was available while this ran -- it is, and reading that flag is
    how a test states the invariant instead of timing a call. The two events are
    how a test sees that it is inside the call, and then lets it out.
    """

    def __init__(self) -> None:
        self.entered:threading.Event = threading.Event()
        self.release:threading.Event = threading.Event()
        self.lock_free:bool = False

    def __call__(self, command_buffer:int, sel:int) -> None:
        # A non-reentrant lock held by the caller of this callable is exactly what
        # the flag detects: if the bridge held it across the wait, this fails.
        probed:bool = ObjC._send_lock.acquire(blocking=False)
        self.lock_free = probed
        if probed:
            ObjC._send_lock.release()
        self.entered.set()
        self.release.wait(5)


class _Launcher:
    """`BoundKernel`'s encode half, with the two steps a launch is built from.

    `MetalKernel` is not involved on purpose: what is under test is the *order* the
    launch wiring keeps its steps in, and that is the mixin's business.
    """

    def __init__(self, commit_error:Optional[BaseException] = None,
                 on_commit:Optional[object] = None) -> None:
        self.commit_error:Optional[BaseException] = commit_error
        self.on_commit = on_commit

    def _prepare(self, queue:object, args:object, kwargs:object):
        return 1, [], []

    def _commit(self, command_buffer:int, bound:object) -> None:
        if self.on_commit is not None:
            self.on_commit()
        if self.commit_error is not None:
            raise self.commit_error
