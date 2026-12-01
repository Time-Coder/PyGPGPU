"""The context-wide wait: what `sync()` is worth on this backend.

The subject is `sync`, which Metal cannot express as a framework call. Both kinds
of launch have to count -- the non-blocking ones the poller watches, and the
blocking ones another thread is sitting on -- or the wait answers a narrower
question than `cuCtxSynchronize` and `clFinish` do.
"""
from __future__ import annotations

import threading

from _helpers.test_metal_queue_pool_helpers import _Steps
from pygpgpu.metal.oop.completion import CompletionWatcher


def test_a_blocking_launch_on_another_thread_is_part_of_the_wait() -> None:
    """`sync()` must not answer "idle" while a kernel still runs elsewhere.

    CUDA waits with `cuCtxSynchronize` and OpenCL finishes every queue, so both
    cover a blocking launch another thread is sitting on. Metal has no queue-level
    wait, so a blocking launch counts itself in (`enter_blocking`) and `sync` waits
    for that count as well as for the poller's set. A blocking launch is never in
    that set -- it waits for its own command buffer -- so without the counter
    `sync` would report nothing in flight while another thread's kernel was still
    writing the array the caller is about to read.
    """
    watcher = CompletionWatcher()
    watcher.enter_blocking()
    done = threading.Event()

    def sync() -> None:
        watcher.wait_idle()
        done.set()

    waiter = threading.Thread(target=sync)
    waiter.start()
    # The other thread is still inside its launch, so the wait cannot be over.
    assert not done.wait(0.2)
    watcher.exit_blocking()
    assert done.wait(5)
    waiter.join(5)
    assert not waiter.is_alive()


def test_the_in_flight_count_covers_both_kinds_of_launch() -> None:
    """One number for "what is in flight", so a diagnostic cannot report half."""
    watcher = CompletionWatcher()
    watcher.enter_blocking()
    watcher.watch(_Steps(1))
    assert watcher.pending == 2
    watcher.exit_blocking()
    watcher.wait_idle()
    assert watcher.pending == 0
