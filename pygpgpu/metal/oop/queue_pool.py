"""The command-queue pool: which queue a launch runs on.

Metal's `MTLCommandQueue` is a serial stream of command buffers, so two command
buffers committed to one queue run one after the other, and a second queue is the
only way to make two launches overlap on the device. The other backends bound
that resource with a pool (`STREAM_POOL_SIZE`), and this is Metal's: a per-thread
least-recently-used cache for blocking calls, a separate pool for `launch()`, and
one budget of live queues shared between them.

Three facts about this backend shape the code below.

* **A queue is cheap, and the bound is the point.** It holds no device memory -- a
  command buffer is a per-launch object the framework recycles -- so the pool is
  not there to save an allocation. It is what decides how many launches may
  overlap, and what `launch()` must do when that many are already in flight.
* **There is no legacy default queue and no reason to single out the main
  thread.** CUDA's blocking calls run on the NULL stream because the driver
  provides one; Metal provides nothing of the sort, so a blocking call takes a
  pooled queue on whatever thread it runs on -- the shape OpenCL's context has.
* **A queue is reusable, not thread-bound.** `MTLCommandQueue` is thread-safe and
  keeps no per-thread state, so an idle queue can be handed to another thread.
  The cache is keyed by thread only because that is the cheapest way to find the
  queue a thread used last.

The two pools matter for different reasons, and the difference is what a caller
sees. A blocking call waits for its own command buffer, so giving each thread its
own queue is what lets two threads' blocking launches overlap -- without it they
would serialize. A queue of its own is only half of that, though: the wait must
also not hold a lock, which is why the blocking launch waits through
`ObjC.wait_until_completed` rather than through the bridge's locked `send` (that
message runs for the kernel's whole duration; the class docstring there says why).
A non-blocking launch must not wait for anything, so it draws
from the asynchronous pool and returns when the pool has no slot left: the launch
itself is deferred to a worker (`kernel/launch_async.py`) rather than the caller
stalling here. That deferral is the second half of the bound, which is why the
two belong to one decision.
"""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .context import CommandQueue


# Upper bound on the command queues a Context keeps alive, mirroring the
# CUDA/HIP/OpenCL pools. It is also the number of launches that may overlap.
STREAM_POOL_SIZE:int = 16


class _QueuePoolMixin:
    """The synchronous cache and the asynchronous pool, mixed into `Context`.

    `Context` supplies the four attributes and `create_command_queue`; this mixin
    supplies the policy, so the context module stays about the device and the
    buffer pool rather than about queue bookkeeping.
    """

    def _take_idle_sync(self) -> Optional["CommandQueue"]:
        """Pop the least-recently-used idle queue from the cache (caller holds the lock)."""
        for ident, queue in self._sync_queues.items():
            if not queue.busy:
                del self._sync_queues[ident]
                return queue
        return None

    def _take_idle_async(self) -> Optional["CommandQueue"]:
        """Pop an idle queue from the asynchronous pool (caller holds the lock)."""
        for index, queue in enumerate(self._async_queues):
            if not queue.busy:
                del self._async_queues[index]
                return queue
        return None

    def get_sync_queue(self) -> "CommandQueue":
        """The queue a blocking call should use.

        Queues are cached per thread in a least-recently-used table capped at
        `STREAM_POOL_SIZE`, and the three strategies the CUDA/OpenCL pools use
        apply here as well: a new thread takes over the least-recently-used idle
        queue instead of creating one, a full cache re-keys its victim onto the
        current thread instead of destroying it, and the asynchronous pool is
        drained before anything is created -- so the two pools share one budget.

        The queue is marked busy for the duration of the call; the caller returns
        it with `release_sync_queue`. Two threads that launch blocking kernels at
        the same time therefore hold two different queues, which is what makes
        their launches overlap instead of queueing behind each other.
        """
        ident:int = threading.get_ident()
        with self._queue_lock:
            cached:Optional["CommandQueue"] = self._sync_queues.get(ident)
            if cached is not None and not cached.busy:
                self._sync_queues.move_to_end(ident)
                cached.busy = True
                return cached

            queue:Optional["CommandQueue"] = self._take_idle_sync()
            if queue is None:
                queue = self._take_idle_async()
                if queue is not None:
                    # The slot came back to the async pool's budget, and this queue
                    # leaves that pool, so the reservation is handed back here.
                    self._async_slots.release()
            if queue is not None:
                queue.busy = True
                self._sync_queues[ident] = queue
                return queue

            queue = self.create_command_queue()
            queue.busy = True
            self._sync_queues[ident] = queue
            if len(self._sync_queues) > STREAM_POOL_SIZE:
                self._shrink_sync_cache(ident)
            return queue

    def _shrink_sync_cache(self, keep_ident:int) -> None:
        """Bring the synchronous cache back to `STREAM_POOL_SIZE` (caller holds the lock).

        The least-recently-used entry is re-keyed onto ``keep_ident`` rather than
        destroyed, so the cache stays full but nothing is allocated or released.
        Only when every other entry is busy -- real concurrency above the pool
        size -- is the newest entry left out of the cache, and then its finalizer
        reclaims the queue once the launch that holds it has finished.
        """
        while len(self._sync_queues) > STREAM_POOL_SIZE:
            for victim_ident, victim in self._sync_queues.items():
                if victim_ident == keep_ident or victim.busy:
                    continue
                del self._sync_queues[victim_ident]
                del self._sync_queues[keep_ident]
                self._sync_queues[keep_ident] = victim
                return
            del self._sync_queues[keep_ident]
            return

    def release_sync_queue(self, queue:"CommandQueue") -> None:
        """Return a queue taken by `get_sync_queue` to the cache."""
        with self._queue_lock:
            queue.busy = False

    def get_async_queue(self, blocking:bool=True) -> Optional["CommandQueue"]:
        """Take a queue from the asynchronous pool, or answer None.

        ``blocking`` selects what a caller does when all `STREAM_POOL_SIZE` queues
        are in flight: a caller willing to wait blocks here, while a
        non-blocking launch asks with ``blocking=False`` and defers the launch to
        a worker instead of stalling the caller. Answering None is the whole
        backpressure contract -- it never means "no queues exist".
        """
        if blocking:
            self._async_slots.acquire()
        elif not self._async_slots.acquire(blocking=False):
            return None

        with self._queue_lock:
            queue:Optional["CommandQueue"] = self._take_idle_async()
            if queue is None:
                queue = self._take_idle_sync()
            if queue is None:
                queue = self.create_command_queue()
            queue.busy = True
            self._async_queues.append(queue)
            return queue

    def release_async_queue(self, queue:"CommandQueue") -> None:
        """Return a queue taken by `get_async_queue` and free its slot.

        Called exactly once per acquisition -- by the completion that finished the
        launch, or by the enqueue that failed before one could be registered. A
        second release would hand out a slot the pool does not have, so the
        ownership is spelled out at both call sites rather than guessed at here.
        """
        with self._queue_lock:
            queue.busy = False
        self._async_slots.release()
