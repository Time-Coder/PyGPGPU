"""Completion of the launches that are in flight, on one shared poller thread.

Metal reports a command buffer's completion through its `status`, and this driver
surface does not use Objective-C blocks (see `driver/objc.py`), so a committed
buffer has to be polled. A thread per launch was correct but unbounded -- every
`launch()` created one and it spun until its buffer finished -- so the poller is
shared instead: one daemon thread per context walks the launches that are still in
flight, and it costs nothing while there are none.

That thread is also what gives `sync()` something to mean. Metal has no
queue-level wait, and the old answer -- "each launch waits for its own command
buffer, so a completed launch is a completed queue" -- only held while there was
one queue. With a pool there can be several launches in flight, so a launch is
tracked from `commit` until the poller has run its copy-backs, and waiting for
the set to empty is the context-wide wait the framework does not offer.

The watched set is only half of "in flight", though. A blocking launch waits for
its own command buffer, so it is never in that set -- but it can be running on
another thread while this one calls `sync()`, and its read-back has not landed
yet. CUDA's `cuCtxSynchronize` and OpenCL's `clFinish`-every-queue both cover
that case, so this one does too: a blocking call counts itself in with
`enter_blocking` / `exit_blocking`, and `wait_idle` waits for both sets. Without
it, `sync()` answers "nothing in flight" while a kernel on another thread is
still writing the array the caller is about to read.
"""
from __future__ import annotations

import threading
import time
from typing import List, Optional

from typing_extensions import Protocol

from .kernel.copyback import _POLL_INTERVAL


# How long the poller waits for more work before it gives the thread back. A burst
# of launches keeps it alive across the gaps between them; a context that goes
# quiet -- or a temporary one from `device.create_context()` -- does not leave a
# thread behind for the life of the process.
_IDLE_EXIT:float = 2.0


class Completable(Protocol):
    """One launch the poller can advance by one step.

    `poll` reads its command buffer's status once, runs the completion work when
    the buffer has finished, and answers True when there is nothing left to
    watch. Every failure settles whatever the launch owes the caller before
    answering, so a poller step can never leave a future hanging.
    """

    def poll(self) -> bool:
        """Advance one step; answer True when this launch is finished."""
        ...


class CompletionWatcher:
    """The launches a context has in flight, and the thread that advances them.

    Keeping the watched object generic is what keeps this module free of every
    other Metal detail: what a finished launch has to do -- the copy-backs, the
    claim releases, the queue's return and the future -- belongs to
    `kernel/launch_async.py`.
    """

    def __init__(self) -> None:
        self._lock:threading.Condition = threading.Condition()
        self._pending:List[Completable] = []
        self._blocking:int = 0
        self._thread:Optional[threading.Thread] = None
        self._running:bool = False

    def enter_blocking(self) -> None:
        """Count a blocking launch as in flight for the duration of its own wait.

        A blocking launch is not watched -- it waits for its own command buffer --
        but it is still doing something the caller of `sync()` may be waiting for,
        and the read-back happens after that wait. Counting it here is what makes
        `sync()` answer the same question `cuCtxSynchronize` and `clFinish` do,
        rather than the narrower "no non-blocking launch is outstanding".
        """
        with self._lock:
            self._blocking += 1

    def exit_blocking(self) -> None:
        """Drop a blocking launch's count, and wake anyone waiting on it."""
        with self._lock:
            self._blocking -= 1
            if not self._blocking:
                self._lock.notify_all()

    def watch(self, launch:Completable) -> None:
        """Start watching one committed launch, starting the poller if needed."""
        with self._lock:
            self._pending.append(launch)
            if not self._running:
                self._running = True
                self._thread = threading.Thread(
                    target=self._run, name="pygpgpu-metal", daemon=True)
                self._thread.start()
            else:
                self._lock.notify()

    def forget(self, launch:Completable) -> None:
        """Stop watching a launch that will never finish on its own.

        A launch that failed before its commit has no completion to wait for, so it
        is removed here rather than polled: reading a status from a buffer that was
        never committed is a question with no answer, and a `sync` waiting on the set
        would wait for a completion that cannot happen.
        """
        with self._lock:
            try:
                self._pending.remove(launch)
            except ValueError:
                return
            if not self._pending:
                self._lock.notify_all()

    def wait_idle(self) -> None:
        """Block until every launch this context has in flight has finished.

        Both kinds count: the non-blocking launches the poller watches, and the
        blocking ones another thread is waiting on (`enter_blocking`). Called from
        the poller thread itself this answers at once: the caller is a completion
        callback, and the poller cannot advance the launches it is waiting for
        while it is running that callback. Every other caller -- the shared
        `_sync_device` between two passes, a host read, `wait_target` -- gets a
        real wait.
        """
        if threading.current_thread() is self._thread:
            return
        with self._lock:
            while self._pending or self._blocking:
                self._lock.wait()

    @property
    def pending(self) -> int:
        """How many launches are in flight, for diagnostics and tests."""
        with self._lock:
            return len(self._pending) + self._blocking

    @property
    def running(self) -> bool:
        """Whether the poller thread is alive, for diagnostics and tests."""
        with self._lock:
            return self._running

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    # Idle. A burst of launches usually has more coming, so the
                    # thread stays for a moment rather than being created again
                    # between two calls; after that it exits.
                    if not self._lock.wait(_IDLE_EXIT):
                        self._running = False
                        self._thread = None
                        return
                    continue
                batch:List[Completable] = list(self._pending)

            finished:List[Completable] = [launch for launch in batch
                                          if self._poll(launch)]
            if finished:
                with self._lock:
                    for launch in finished:
                        try:
                            self._pending.remove(launch)
                        except ValueError:
                            # Already gone (a completed launch removed by an
                            # earlier pass of this loop); nothing to do.
                            continue
                    if not self._pending:
                        self._lock.notify_all()
            if len(finished) < len(batch):
                # Something in this batch is still running. Without the sleep the
                # loop would re-read every status as fast as the CPU allows.
                time.sleep(_POLL_INTERVAL)

    @staticmethod
    def _poll(launch:Completable) -> bool:
        """One launch's step, isolated so a failure cannot stop the poller.

        `poll` settles everything it owes before it raises, so an exception here
        means the launch is done as far as the caller is concerned. Letting it
        escape would kill the only thread that can settle the others.
        """
        try:
            return launch.poll()
        except BaseException:
            return True
