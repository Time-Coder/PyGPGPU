"""Events, for the oop layer's launch plumbing.

Metal reports a command buffer's completion through its status, not through a
separate event object, and the one thing that returns an `Event` here -- a
buffer's `write` / `read` -- is a `memmove` into or out of host-visible memory
(`MTLStorageModeShared`), so it has finished by the time it returns. Nothing
this class describes is ever deferred: an Event is a record of work that is
already done, and it offers the surface the other backends' events do so the
shared code paths work unchanged.

The launch path does not use it at all. A non-blocking launch is completed by the
context's poller (`completion.py`), which reads the command buffer's status,
because this driver surface has no Objective-C blocks; a blocking one waits with
`waitUntilCompleted`. `add_callback` therefore runs its callback immediately, and
the list it also appends to is there for the shape, not for a later drain.
"""
from __future__ import annotations

from typing import Callable, List, Optional


class Event:
    """An already-completed event: waiting is a no-op and callbacks run at once."""

    def __init__(self, error:Optional[BaseException]=None)->None:
        self._error:Optional[BaseException] = error
        self._callbacks:List[Callable[["Event", Optional[BaseException]], None]] = []

    @property
    def finished(self)->bool:
        return True

    @property
    def status(self)->Optional[BaseException]:
        return self._error

    def wait(self)->None:
        """Block until the work this event describes has finished (already true)."""

    def add_callback(
            self, callback:Callable[["Event", Optional[BaseException]], None])->None:
        """Run `callback` now: this event is already complete.

        The copies that produce an `Event` here are host `memmove`s, so by the time
        the object exists there is nothing left to wait for. Calling the callback
        rather than storing it is what makes the surface behave like the CUDA/HIP
        streams' `add_callback`.
        """
        callback(self, self._error)

    def on_completed_callbacks_add(
            self, callback:Callable[["Event", Optional[BaseException]], None])->None:
        """Register a completion callback and run it, exactly as `add_callback` does.

        This used to append to a list nothing ever drained: the callback was accepted
        and silently never called, which reads as "registered" to a caller. There is
        no deferred state to wait on (`add_callback` says why), so the two spellings
        mean the same thing here and both run the callback immediately.
        """
        self._callbacks.append(callback)
        callback(self, self._error)

    @property
    def on_completed_callbacks(
            self)->List[Callable[["Event", Optional[BaseException]], None]]:
        return self._callbacks
