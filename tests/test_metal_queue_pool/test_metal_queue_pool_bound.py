"""The pool: one budget of live queues, shared by the blocking and the async path.

The subject is resource bounds. `MTLCommandQueue` is a serial stream, so a queue
is the unit of concurrency, and this is where the number of them -- and what a
caller does when there are none left -- is decided.
"""
from __future__ import annotations

import threading
from typing import List

from _helpers.test_metal_queue_pool_helpers import _Pool, _Queue
from pygpgpu.metal.oop.queue_pool import STREAM_POOL_SIZE


def test_the_pool_is_bounded_like_the_other_backends() -> None:
    """One constant decides the bound, and it matches CUDA/HIP/OpenCL's 16.

    The number is not decoration: it is how many launches may overlap, and the
    semaphore that enforces it is built from it.
    """
    assert STREAM_POOL_SIZE == 16


def test_a_thread_reuses_the_queue_it_used_last() -> None:
    """A blocking call takes one queue and gives it back; the next call finds it.

    Without the cache every call would create a queue, which is the per-call
    create/release cycle the other backends' pools exist to avoid.
    """
    pool = _Pool()
    queue = pool.get_sync_queue()
    assert queue.busy
    pool.release_sync_queue(queue)
    assert not queue.busy
    assert pool.get_sync_queue() is queue
    assert pool.created == 1


def test_two_threads_holding_a_launch_do_not_share_a_queue() -> None:
    """This is what makes blocking launches from two threads overlap.

    A busy queue is never handed out twice, so the second caller gets another one;
    one queue would have serialized the two launches behind each other.
    """
    pool = _Pool()
    taken:List[_Queue] = []
    both_held = threading.Barrier(2)

    def hold() -> None:
        queue = pool.get_sync_queue()
        taken.append(queue)
        both_held.wait(5)
        pool.release_sync_queue(queue)

    threads = [threading.Thread(target=hold) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()
    assert len(taken) == 2
    assert taken[0] is not taken[1]


def test_the_async_pool_hands_out_at_most_the_bound() -> None:
    """A full pool answers None to a non-blocking caller -- that is the backpressure.

    It must never mean "no queues exist": the caller defers the launch and asks
    again with ``blocking=True``.
    """
    pool = _Pool()
    queues = [pool.get_async_queue(blocking=False) for _ in range(STREAM_POOL_SIZE)]
    assert all(queue is not None for queue in queues)
    assert pool.created == STREAM_POOL_SIZE
    assert pool.get_async_queue(blocking=False) is None

    pool.release_async_queue(queues[0])
    assert pool.get_async_queue(blocking=False) is queues[0]


def test_the_async_pool_reuses_an_idle_blocking_queue() -> None:
    """The two pools share one budget, so one never grows while the other is idle."""
    pool = _Pool()
    queue = pool.get_sync_queue()
    pool.release_sync_queue(queue)

    reused = pool.get_async_queue(blocking=False)
    assert reused is queue
    assert pool.created == 1


def test_a_blocking_call_drains_the_async_pool_before_creating_a_queue() -> None:
    """A queue taken from the async pool gives its slot back to the semaphore.

    The blocking path prefers an idle async queue, and that queue leaves the async
    pool -- so its slot has to come back, or the budget would shrink by one every
    time a thread's first call reused a queue `launch()` had used.
    """
    pool = _Pool()
    held = [pool.get_async_queue(blocking=False) for _ in range(STREAM_POOL_SIZE)]
    assert all(queue is not None for queue in held)
    pool.release_async_queue(held[0])

    assert pool.get_sync_queue() is held[0]
    # Fifteen launches still hold a slot each, so two are free: the one the release
    # handed back and the one the blocking call returned. Without that second
    # release the count would be one, and the last assertion would see no slot.
    assert pool.get_async_queue(blocking=False) is not None
    assert pool.get_async_queue(blocking=False) is not None
    assert pool.get_async_queue(blocking=False) is None


def test_a_released_queue_is_never_handed_out_while_a_launch_holds_it() -> None:
    """A stale release must not free the claim of the launch that holds the queue.

    The completion runs from the poller thread while the caller's next launch may
    already have taken the queue; without the flag the two would interleave.
    """
    pool = _Pool()
    first = pool.get_async_queue(blocking=False)
    assert first is not None
    pool.release_async_queue(first)

    second = pool.get_async_queue(blocking=False)
    assert second is first
    assert second.busy
    # The stale release ran before this claim; the flag is the new holder's.
    assert pool._async_slots._value == STREAM_POOL_SIZE - 1
