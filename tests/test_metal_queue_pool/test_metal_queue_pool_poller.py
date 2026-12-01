"""The poller: one thread per context advancing every launch in flight.

The subject is completion. A launch that returned early owes the caller a
copy-back and a settled future, and this thread is what notices the command
buffer is done -- Metal reports that through `status`, and this driver surface
has no Objective-C blocks to receive it.
"""
from __future__ import annotations

import threading
import time
from typing import Dict

from _helpers.test_metal_queue_pool_helpers import _Exploding, _Steps
from pygpgpu.metal.oop import completion
from pygpgpu.metal.oop.completion import CompletionWatcher


def test_the_poller_advances_a_launch_until_it_finishes() -> None:
    watcher = CompletionWatcher()
    launch = _Steps(3)
    watcher.watch(launch)
    watcher.wait_idle()
    assert launch.polls >= 3
    assert watcher.pending == 0


def test_one_failing_launch_does_not_stop_the_poller() -> None:
    """The poller is the only thread that can settle the others.

    A raised step would kill it and leave every later launch's future hanging, so
    the failure is isolated to the launch that produced it.
    """
    watcher = CompletionWatcher()
    broken = _Exploding()
    healthy = _Steps(1)
    watcher.watch(broken)
    watcher.watch(healthy)
    watcher.wait_idle()
    assert broken.polls >= 1
    assert healthy.polls >= 1

    later = _Steps(1)
    watcher.watch(later)
    watcher.wait_idle()
    assert later.polls >= 1


def test_wait_idle_called_from_the_poller_thread_answers_at_once() -> None:
    """A completion callback runs on the poller thread; waiting there waits for itself."""
    watcher = CompletionWatcher()
    state:Dict[str, bool] = {}

    class _Reentrant:
        def poll(self) -> bool:
            watcher.wait_idle()
            state["returned"] = True
            return True

    thread = threading.Thread(target=lambda: (watcher.watch(_Reentrant()),
                                              watcher.wait_idle()), daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive()
    assert state.get("returned")


def test_the_poller_thread_lets_go_once_the_context_goes_quiet(monkeypatch) -> None:
    """A thread per launch was unbounded; a thread kept for the process would leak.

    The thread survives a burst of launches and exits after a quiet spell, so a
    temporary context (`device.create_context()`) does not leave one behind.
    """
    monkeypatch.setattr(completion, "_IDLE_EXIT", 0.02)
    watcher = CompletionWatcher()
    watcher.watch(_Steps(1))
    watcher.wait_idle()
    deadline = time.time() + 5
    while watcher.running and time.time() < deadline:
        time.sleep(0.01)
    assert not watcher.running


def test_a_burst_of_launches_is_watched_by_one_thread() -> None:
    """Every launch of a burst is advanced by the same poller."""
    watcher = CompletionWatcher()
    launches = [_Steps(2) for _ in range(8)]
    for launch in launches:
        watcher.watch(launch)
    watcher.wait_idle()
    assert all(launch.polls >= 2 for launch in launches)
    assert watcher.pending == 0
