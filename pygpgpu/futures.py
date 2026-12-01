# The future every non-blocking launch answers.
#
# A launch used to answer two future kinds: the thread style returned a
# `concurrent.futures.Future` and the asyncio style an `asyncio.Future`, and
# every settle site (a driver completion callback, the poller, the phase chain,
# the python backend's pool) then carried two spellings of the same delivery --
# one setting the value directly, one scheduling it onto a loop through
# `call_soon_threadsafe`. One class now serves both consumption styles, so the
# consumption style is the caller's choice rather than the method's, and a
# settle site is written once.
#
# `asyncio` is imported inside `__await__`: this module sits on the import path
# of every backend, and asyncio is only ever touched by a caller who awaits.
from __future__ import annotations

import concurrent.futures
from typing import Iterator, Optional


class Future(concurrent.futures.Future):
    """The future a non-blocking launch answers: blocking and awaiting in one object.

    Every non-blocking launch -- `k.launch(...)` on a ``@kernel`` function, the
    same method on a low-level oop ``Kernel``, an adjoint form's deferred
    launch -- answers this one class, on every backend. How the caller consumes
    it is the caller's choice:

    - **Blocking**: `result(timeout=...)` / `exception(timeout=...)` /
      `concurrent.futures.wait([future])` -- the stdlib semantics, inherited.
      The wait is a condition variable on the future itself, so `result()`
      never depends on an event loop and can never deadlock against one.
    - **Awaiting**: ``await future`` inside a running event loop. The first
      await bridges onto that loop (see `__await__`), and the bridge is
      delivered through `call_soon_threadsafe`, which is what keeps a bare
      ``await`` responsive even though the future settles on a driver thread.
      Awaiting the same future from several coroutines is fine: each bridge is
      its own.
    - **Callbacks**: `add_done_callback` keeps the stdlib semantics -- a
      callback runs inline, on the thread that settles the future (a driver
      completion callback, the Metal poller, a phase worker, or the python
      backend's pool). Code that needs the loop's thread should await instead.
      This is also where the launch's host tail (the python statements after a
      magic loop) runs: on the settling thread, never scheduled onto a loop.
    - **Cancellation**: `cancel()` marks the future cancelled, so waiters stop
      waiting and ``await`` raises ``CancelledError``. The launch itself cannot
      be unscheduled and still runs to completion; its copy-backs and host tail
      still happen.

    A future the decorator hands out resolves only after every read-back has
    landed and the host tail has run, so arrays the kernel wrote are safe to
    read once `result()` answers.
    """

    def __enter__(self) -> "Future":
        """The join spelling: ``with future:`` blocks until the launch settles.

        The same shape a lock uses, and the same semantics -- the block runs
        only once the work is done. This is what lets a `@graph` body spell a
        dependence the same way on every backend: the graph builder reads the
        ``with`` as an edge declaration, and the python backend (where the
        tokens are real futures) blocks here.
        """
        self.result()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False

    def wait(self, timeout: Optional[float] = None) -> None:
        """Block until the launch settles, answering nothing.

        The statement spelling of a join: ``future.wait()`` is what a `@graph`
        body writes to declare that everything after it depends on this launch
        (the python backend blocks here; the graph builder reads it as a
        persistent edge). Like `result()`, a timeout that expires raises
        ``TimeoutError``.
        """
        self.result(timeout)

    def __await__(self) -> Iterator[object]:
        """The awaiting half: bridge onto the awaiting loop through an asyncio future.

        The bridge is a plain ``asyncio.Future`` on the awaiting loop: the
        launch settles THIS future on a driver (or worker) thread, and the
        relay copies the outcome onto the loop via `call_soon_threadsafe` --
        setting the bridge's result directly would not wake a loop blocked in
        ``select()``, so a plain ``await`` would hang even though the work
        finished. The bridge's generator yields an asyncio future the ``Task``
        machinery consumes; typeshed spells that slot `Any`, and it is spelled
        ``object`` here. ``bridge.__await__()`` is spelled out rather than
        ``yield from bridge`` because the awaiting protocol goes through
        `__await__` explicitly.
        """
        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            raise RuntimeError(
                "awaiting a launch future needs a running event loop; "
                "call result() to block instead") from None
        bridge: asyncio.Future = loop.create_future()

        def relay(done: "concurrent.futures.Future") -> None:
            # The stdlib callback semantics: this runs inline, on the thread
            # that settles the future -- which is why the value is read HERE,
            # before handing the outcome to the loop. The parameter is the
            # stdlib base type, which is what `add_done_callback` hands its
            # callback (a callback may only demand a supertype).
            try:
                error: Optional[BaseException] = done.exception()
            except BaseException as caught:  # cancelled
                error = caught
            value: object = None
            if error is None:
                value = done.result()

            def apply() -> None:
                # On the loop thread, where a task's cancellation also runs:
                # the guard is what keeps a lost race with `bridge.cancel()`
                # from raising InvalidStateError inside the settling thread.
                if bridge.done():
                    return
                if error is not None:
                    bridge.set_exception(error)
                else:
                    bridge.set_result(value)

            try:
                loop.call_soon_threadsafe(apply)
            except RuntimeError:
                pass  # the loop was closed before the launch finished

        self.add_done_callback(relay)
        return (yield from bridge.__await__())
