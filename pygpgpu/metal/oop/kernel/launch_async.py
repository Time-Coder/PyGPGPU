"""The non-blocking launch: how a commit completes, and what defers it.

`launch()` commits and returns at once. Which queue it runs on decides whether it
overlaps anything: two command buffers on one queue run in order, so an
asynchronous launch takes a queue from the context's asynchronous pool. When every
pooled queue is already in flight the launch is handed to a worker and the caller
still gets its future immediately -- the backpressure the CUDA/HIP/OpenCL pools
apply, and the reason a pool needs one at all.

Completion is watched, not awaited. Metal reports a command buffer's completion
through its `status` and this driver surface uses no Objective-C blocks, so the
context's shared poller (`../completion.py`) reads that status; `_PendingLaunch`
holds everything the poller needs for one launch, and it is also what does the
work once the buffer has finished: copy the written arguments home, release their
claims, hand the queue back to the pool and settle the future.

Four things are load-bearing.

* **The registration happens before the commit, not after.** `Context.sync` waits
  for the watched launches, so a launch that is committed but not yet registered
  is one a concurrent `sync` cannot see -- it would answer "nothing in flight"
  while a command buffer is already running, and the caller would read the bytes
  from before. Registering first closes that window; `committed` is what tells the
  poller the buffer is safe to read a status from.
* **The entries travel with the launch.** They are this launch's answer, never
  state on the kernel, because two launches of one kernel (two threads, or a
  caller still reading a future while the next `launch()` starts) must not
  overwrite each other's list.
* **The queue is returned before the future settles.** A continuation runs in the
  settling thread, and the next pass wants a queue right away; returning it after
  the callback would make a chain wait for the pool's own slot to come back.
* **Every exit path settles the future and returns the queue.** A launch that
  failed still consumed both, and an unsettled future is a hang, not an error.
"""
from __future__ import annotations

import concurrent.futures
import threading
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from ...driver.objc import ObjC
from ....futures import Future
from .copyback import _MTCOMMAND_BUFFER_STATUS_COMPLETED, _finish_buffer
from .scalars import BoundEntry

if TYPE_CHECKING:
    from ..buffer import Buffer
    from ..context import CommandQueue
    from . import MetalKernel

# One entry per pointer argument: the buffer, the caller's array, the read-back
# flag, and the claim serial the release must carry.
_Entry = Tuple["Buffer", object, object, int]
_Entries = List[_Entry]


# The workers a launch waits on when the queue pool is full. The work is one
# queue acquisition plus an enqueue, so a few workers serve every caller, and the
# pool is process-wide rather than per context for the same reason.
_deferred_workers = None  # type: Optional[concurrent.futures.ThreadPoolExecutor]
_deferred_lock:threading.Lock = threading.Lock()


def _deferred_pool()->concurrent.futures.ThreadPoolExecutor:
    """Lazily create the pool a deferred launch waits on (init is not thread-safe)."""
    global _deferred_workers
    with _deferred_lock:
        if _deferred_workers is None:
            _deferred_workers = concurrent.futures.ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="pygpgpu-metal-wait")
        return _deferred_workers


class _PendingLaunch:
    """One launch the poller watches: its command buffer and what it owes.

    It is created as soon as the command buffer exists and registered at once, so a
    `sync` after that point waits for it -- but the buffer must not be read for a
    status, nor released, until the launch thread has committed it. `committed` is
    that hand-off: the poller treats an uncommitted launch as "not finished yet",
    and `fail` is what a launch that never reached the commit leaves behind.
    """

    def __init__(self, future:Future, queue:"CommandQueue",
                 command_buffer:int, entries:_Entries)->None:
        self._future:Future = future
        self._queue:"CommandQueue" = queue
        self._command_buffer:int = command_buffer
        self._entries:_Entries = entries
        self.committed:bool = False

    def poll(self)->bool:
        """Read the status once; settle on completion and answer whether it is done."""
        if not self.committed:
            # The launch thread is still encoding. Nothing to read yet, and nothing
            # to report: `fail`/`committed` is how this entry stops being watched.
            return False
        error:Optional[BaseException] = None
        try:
            if ObjC.send_int(self._command_buffer, "status") \
                    < _MTCOMMAND_BUFFER_STATUS_COMPLETED:
                return False
            error_obj:int = ObjC.send_ptr(self._command_buffer, "error")
            if error_obj:
                error = RuntimeError(
                    f"the metal launch failed: {ObjC.describe(error_obj)}")
            else:
                for buffer, host_value, need, claim in self._entries:
                    _finish_buffer(buffer, host_value, need, claim_serial=claim)
        except BaseException as caught:
            # A failed status read or a failed read-back: the launch is over either
            # way, and its claims still have to come back.
            error = caught
        if error is not None:
            for buffer, _host_value, _need, claim in self._entries:
                buffer.unuse(claim)
        self._settle(error)
        return True

    def fail(self, error:BaseException)->None:
        """Finish a launch that never reached its commit, and answer the caller.

        Nothing will ever complete this command buffer, so the release and the claim
        returns happen here rather than in `poll`; the caller's future still settles,
        because a launch that could not be encoded is an error and not a hang.
        """
        for buffer, _host_value, _need, claim in self._entries:
            buffer.unuse(claim)
        self._settle(error)

    def _settle(self, error:Optional[BaseException])->None:
        """Release the buffer, return the queue, then settle the future."""
        try:
            ObjC.release(int(self._command_buffer))
        finally:
            # Before the future: a callback that runs on settling commonly wants
            # the next launch, and it should find the pool's slot already back.
            self._queue.context.release_async_queue(self._queue)
            if error is None:
                self._future.set_result(None)
            else:
                self._future.set_exception(error)


class _BoundKernelAsyncMixin:
    """The non-blocking half of `BoundKernel`; the encode half is in `launch.py`.

    The two halves are one class at runtime (`BoundKernel` inherits this mixin and
    supplies the encode steps); naming them here is what lets each module type-check
    without importing the other at run time.
    """

    _kernel: "MetalKernel"

    if TYPE_CHECKING:
        def _prepare(self, queue: "CommandQueue", args: Tuple[object, ...],
                     kwargs: Dict[str, object]
                     ) -> Tuple[int, List[BoundEntry], _Entries]: ...

        def _commit(self, command_buffer: int, bound: List[BoundEntry]) -> None: ...

    def launch(self, *args:object, **kwargs:object)->Future:
        """Launch without waiting; the future settles once the copy-backs have run."""
        return self._launch_async(args, kwargs)

    def _launch_async(self, args:Tuple[object, ...],
                      kwargs:Dict[str, object])->Future:
        """Take a queue, or defer the launch when every pooled one is in flight.

        A launch never raises: the caller always gets a future, and a failure met
        before the enqueue -- no device, no context, no queue to be had -- travels
        through it exactly as a device failure does.
        """
        future:Future = Future()
        try:
            context = self._kernel.program.context
            queue:Optional["CommandQueue"] = context.get_async_queue(blocking=False)
        except BaseException as error:
            future.set_exception(error)
            return future
        if queue is None:
            # The caller must not block: the enqueue happens on a worker, and the
            # future it already has settles when that launch finishes.
            _deferred_pool().submit(self._launch_when_free, future, args, kwargs)
        else:
            self._submit(future, queue, args, kwargs)
        return future

    def _launch_when_free(self, future:Future, args:Tuple[object, ...],
                          kwargs:Dict[str, object])->None:
        """The deferred half: wait for a queue on a worker, then launch."""
        context = self._kernel.program.context
        try:
            queue:"CommandQueue" = context.get_async_queue(blocking=True)
        except BaseException as error:
            future.set_exception(error)
            return
        self._submit(future, queue, args, kwargs)

    def _submit(self, future:Future, queue:"CommandQueue",
                args:Tuple[object, ...], kwargs:Dict[str, object])->None:
        """Bind, register, commit: the order `Context.sync` depends on.

        The queue and the future are this method's from here on, and every path
        answers both. Registration comes before the commit so a concurrent `sync`
        cannot miss a launch that is already running (see the module docstring).
        """
        try:
            command_buffer, bound, entries = self._prepare(queue, args, kwargs)
        except BaseException as error:
            queue.context.release_async_queue(queue)
            future.set_exception(error)
            return

        pending = _PendingLaunch(future, queue, command_buffer, entries)
        queue.context.completion.watch(pending)
        try:
            self._commit(command_buffer, bound)
        except BaseException as error:
            # No completion will ever run for a buffer that was never committed, so
            # the poller stops watching it and the launch answers its caller here.
            queue.context.completion.forget(pending)
            pending.fail(error)
            return
        pending.committed = True
