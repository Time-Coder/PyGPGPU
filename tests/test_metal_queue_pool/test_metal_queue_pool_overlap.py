"""What actually makes two launches overlap, once each of them has a queue.

The subject is the last piece of the overlap claim. A queue per launch is necessary
and not sufficient: the blocking call's wait runs for the kernel's whole duration,
and the Objective-C bridge serializes every message send it makes. A wait that took
that lock would hold every other thread's launches behind the GPU, so the pool would
be handed out and then blocked -- one kernel at a time, with the pool looking idle.

`ObjC.wait_until_completed` is the unlocked binding that avoids it, and the two
tests here pin it from both ends: the behaviour (a send on another thread proceeds
while the wait is inside its call) and the wiring (the blocking launch uses the
unlocked spelling).
"""
from __future__ import annotations

import ctypes
import threading
import time

from _helpers.test_metal_queue_pool_helpers import _BlockingWait, _FakeObjC
from pygpgpu.metal.driver.objc import ObjC


def test_the_blocking_wait_runs_outside_the_send_lock(monkeypatch) -> None:
    """The invariant, stated directly: the lock is free while the wait is inside.

    `ObjC.send` holds `_send_lock` across the call, because ctypes keeps one mutable
    signature on the shared `objc_msgSend`. That is right for a message that answers
    in microseconds and wrong for `-waitUntilCompleted`, which blocks until the kernel
    finishes: held there, the lock would serialize another thread's `commit`, another
    blocking call's bindings and the completion poller's `status` read -- every launch
    in the process behind one kernel.

    A non-reentrant lock is what makes this checkable without a stopwatch: if the wait
    were sent through `send`, the callable below could not take the lock.
    """
    monkeypatch.setattr(ObjC, "lib", _FakeObjC())
    bridge = _BlockingWait()
    bridge.release.set()          # this test asserts the lock, not the duration
    monkeypatch.setattr(ObjC, "_wait_callable", bridge)

    ObjC.wait_until_completed(3)
    assert bridge.entered.is_set()
    assert bridge.lock_free


def test_a_send_on_another_thread_does_not_queue_behind_the_wait(monkeypatch) -> None:
    """The consequence: a kernel on one thread does not stall the whole process.

    The wait is still inside its call when the second send runs, which is the state
    that matters -- two blocking launches, or a launch and the poller.
    """
    monkeypatch.setattr(ObjC, "lib", _FakeObjC())
    bridge = _BlockingWait()
    monkeypatch.setattr(ObjC, "_wait_callable", bridge)

    waiter = threading.Thread(target=ObjC.wait_until_completed, args=(3,),
                              daemon=True)
    waiter.start()
    assert bridge.entered.wait(5)

    started = time.perf_counter()
    ObjC.send(4, "status", (), ctypes.c_void_p)
    elapsed = time.perf_counter() - started

    bridge.release.set()
    waiter.join(5)
    assert not waiter.is_alive()
    # The serialized case takes the wait's own timeout; this one is immediate.
    assert elapsed < 2.0


def test_the_blocking_launch_waits_through_the_unlocked_binding() -> None:
    """The wiring: one spelling in `launch.py`, and the callable built once.

    Read from the source because the alternative -- `ObjC.send(command_buffer,
    "waitUntilCompleted")` -- compiles and runs, and its only symptom is that launches
    stop overlapping.
    """
    import pygpgpu.metal.driver.objc as objc
    import pygpgpu.metal.oop.kernel.launch as launch

    launch_source = open(launch.__file__, encoding="utf-8").read()
    assert "ObjC.wait_until_completed(command_buffer)" in launch_source
    assert '"waitUntilCompleted"' not in launch_source

    objc_source = open(objc.__file__, encoding="utf-8").read()
    # A callable with one fixed signature, so it needs no lock...
    assert "CFUNCTYPE(None, c_void_p, c_void_p)" in objc_source
    # ... built in `load()`, before the bridge is published, so a waiting thread
    # never has to construct it.
    assert objc_source.index("_wait_callable = CFUNCTYPE") \
        < objc_source.index("ObjC.lib = lib")
