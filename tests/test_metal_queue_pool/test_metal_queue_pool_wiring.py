"""The launch wiring: the order a launch binds, registers, commits and settles in.

The subject is the call sequence `BoundKernel` keeps, which is what the pieces
above it depend on. Two orderings are load-bearing and neither is visible from a
single test of the pool or the poller: the queue comes from a pool and goes back
on every exit path, and the launch is watched *before* it is committed, because
`Context.sync` waits for the watched set.
"""
from __future__ import annotations

from typing import List, Optional

import pytest

from _helpers.test_metal_queue_pool_helpers import (_EnqueueContext, _EnqueueQueue,
                                                   _Launcher, _Queue,
                                                   _RecordingObjC, _Steps)
from pygpgpu.futures import Future
from pygpgpu.metal.oop.completion import CompletionWatcher


def _source(module:object) -> str:
    return open(getattr(module, "__file__"), encoding="utf-8").read()


def test_the_launch_takes_its_queue_from_the_context_and_registers_completion() -> None:
    """The launch no longer owns a queue, and no longer polls its own buffer.

    `new_command_buffer()` moved off `context.command_queue` and onto the queue the
    launch took, and the finished buffer is handed to the context's watcher instead
    of to a thread this launch starts.
    """
    import pygpgpu.metal.oop.kernel.launch as launch
    import pygpgpu.metal.oop.kernel.launch_async as launch_async

    launch_source = _source(launch)
    async_source = _source(launch_async)

    assert "context.command_queue" not in launch_source
    assert "context.command_queue" not in async_source
    # A queue, taken per launch, from each pool.
    assert "get_sync_queue()" in launch_source
    assert "release_sync_queue(queue)" in launch_source
    assert "get_async_queue(blocking=False)" in async_source
    assert "get_async_queue(blocking=True)" in async_source
    assert "release_async_queue(queue)" in async_source
    # One shared poller, not a thread per launch.
    assert "threading.Thread" not in launch_source
    assert "threading.Thread" not in async_source
    assert "completion.watch" in async_source


def test_a_full_pool_defers_the_launch_instead_of_blocking_the_caller() -> None:
    """`launch()` answers a future either way; a full pool just moves the enqueue.

    The caller's thread asks once without blocking, and the worker asks again with
    blocking set -- so the deferral costs the caller a submission, never a wait.
    """

    class _Context:
        def __init__(self) -> None:
            self.calls:List[bool] = []
            self.released:int = 0

        def get_async_queue(self, blocking:Optional[bool] = True) -> Optional[_Queue]:
            self.calls.append(bool(blocking))
            return None if not blocking else _QueueAt(self)

        def release_async_queue(self, queue:object) -> None:
            self.released += 1

    class _QueueAt(_Queue):
        def __init__(self, context:_Context) -> None:
            _Queue.__init__(self, 1)
            self.context:_Context = context

        def new_command_buffer(self) -> int:
            raise OSError("no Metal device on this machine")

    class _Program:
        def __init__(self, context:_Context) -> None:
            self.context:_Context = context

    from pygpgpu.metal.oop.kernel import MetalKernel

    context = _Context()
    kernel = MetalKernel(_Program(context), "k")
    future = kernel.launch()
    assert isinstance(future, Future)
    with pytest.raises(OSError):
        future.result(timeout=5)
    assert context.calls == [False, True]
    # The queue a failed enqueue took is returned, or the pool would shrink by one
    # slot for every failure.
    assert context.released == 1


def test_a_launch_is_watched_before_it_is_committed(monkeypatch) -> None:
    """`Context.sync` must not miss a launch that is already running.

    The commit is the moment the command buffer starts, so a launch committed but
    not yet registered is invisible to `sync`: it would answer "nothing in flight"
    while the device reads the caller's buffers, and the caller would go on to read
    bytes from before the launch. The watched count read from inside `_commit` is
    the ordering itself, not a claim about the source's shape.
    """
    import pygpgpu.metal.oop.kernel.launch_async as launch_async

    monkeypatch.setattr(launch_async, "ObjC", _RecordingObjC)
    _RecordingObjC.released = []
    context = _EnqueueContext()
    seen:List[int] = []
    launcher = _Launcher(on_commit=lambda: seen.append(context.completion.pending))

    future = Future()
    launch_async._BoundKernelAsyncMixin._submit(
        launcher, future, _EnqueueQueue(context), (), {})

    assert seen == [1]
    # The launch ran its completion, so the caller's future is answered and the
    # queue went back to the pool.
    assert future.result(timeout=5) is None
    assert context.released == 1
    assert context.completion.pending == 0
    assert _RecordingObjC.released == [1]


def test_an_uncommitted_launch_is_not_read_for_a_status(monkeypatch) -> None:
    """A buffer that was never committed has no status worth reading.

    The poller runs from another thread and can look at a registration at any time,
    including while the launching thread is still encoding, so it must not send a
    message to the command buffer before the hand-off.
    """
    import pygpgpu.metal.oop.kernel.launch_async as launch_async

    class _Boom:
        def __getattr__(self, name:str) -> object:
            raise AssertionError(f"polled the command buffer before the commit: {name}")

    monkeypatch.setattr(launch_async, "ObjC", _Boom())
    pending = launch_async._PendingLaunch(Future(), object(), 1, [])
    assert pending.poll() is False


def test_a_commit_that_fails_settles_the_future_and_returns_the_queue(monkeypatch) -> None:
    """A launch that could not be committed is an error, not a hang.

    No completion will ever run for the buffer, so the worker stops watching it and
    the launch answers both of the things it owns: the future and the queue. Left
    registered, it would make every later `sync` wait for a completion that cannot
    happen.
    """
    import pygpgpu.metal.oop.kernel.launch_async as launch_async

    monkeypatch.setattr(launch_async, "ObjC", _RecordingObjC)
    _RecordingObjC.released = []
    context = _EnqueueContext()
    failure = RuntimeError("the encoder refused the dispatch")
    launcher = _Launcher(commit_error=failure)

    future = Future()
    launch_async._BoundKernelAsyncMixin._submit(
        launcher, future, _EnqueueQueue(context), (), {})

    assert context.completion.pending == 0
    assert context.released == 1
    with pytest.raises(RuntimeError) as caught:
        future.result(timeout=5)
    assert caught.value is failure
    assert _RecordingObjC.released == [1]


def test_forget_stops_waiting_for_a_launch_that_never_completes() -> None:
    """`sync` must not wait for a launch nothing will ever finish."""
    watcher = CompletionWatcher()
    stuck = _Steps(10 ** 9)
    watcher.watch(stuck)
    assert watcher.pending == 1
    watcher.forget(stuck)
    watcher.wait_idle()
    assert watcher.pending == 0


def test_a_failed_blocking_launch_still_lowers_the_barrier() -> None:
    """The blocking count is released in a `finally`, or `sync` hangs forever.

    Read from the source rather than run, because the failure the counter has to
    survive is the one a launch meets before the device is involved at all: a
    refused argument, or a `new_command_buffer()` that raises on a machine with no
    Metal runtime. A count left raised there would make every later `sync` on this
    context wait for a launch that is already over.
    """
    import pygpgpu.metal.oop.kernel.launch as metal_launch

    source = _source(metal_launch)
    entered = source.index("completion.enter_blocking()")
    tail = source[entered:]
    # A `finally` between the two, and the release inside it.
    assert tail.index("finally:") < tail.index("completion.exit_blocking()")
    # ... and after the command buffer is released, as the ownership order requires.
    assert tail.index("ObjC.release(int(command_buffer))") \
        < tail.index("completion.exit_blocking()")
