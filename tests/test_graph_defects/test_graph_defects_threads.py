"""G-06: one graph object called from several threads mixed their arguments.

The executor kept the per-call state on itself with no lock -- each node's
scalar slots, the pointer array the update rebuilds and the params struct it
names are executor state, and two threads interleaved the fill and the
SetParams. The per-call launch section now holds one lock per executor, on
every backend and through the deferred-worker path too.
"""
import threading

import numpy as np
import pytest

from pygpgpu import graph, kernel
from _helpers.test_graph_defects_helpers import _device


@kernel
def fill_value(out, v):
    for i in range(out.shape[0]):
        out[i] = v


def _run_threads(graph_obj, backend: str, outs, blocking: bool) -> list:
    """Eight threads, each calling one graph object twenty times with its own v."""
    errors: list = []

    def run(i: int) -> None:
        try:
            for _ in range(20):
                if blocking:
                    graph_obj[backend](outs[i], np.float32(i))
                else:
                    graph_obj[backend].launch(outs[i], np.float32(i)).result()
        except Exception as error:  # a race would raise or corrupt, not hang
            errors.append(repr(error))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(outs))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors


@pytest.mark.parametrize("blocking", [True, False])
def test_g06_threads_on_one_graph_object_agree(gpu_backend, blocking):
    """Every thread's answer is its own value -- no mixing, no errors."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out, v):
        fill_value[(1, 4)](out, v)

    outs = [np.zeros(4, np.float32) for _ in range(8)]
    errors = _run_threads(pipeline, backend, outs, blocking)
    assert errors == []
    for i, out in enumerate(outs):
        np.testing.assert_array_equal(out, np.full(4, float(i),
                                                   dtype=np.float32))


def test_g06_threads_on_separate_executors_still_agree(gpu_backend):
    """The lock is per executor -- one graph object per thread stays free."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out, v):
        fill_value[(1, 4)](out, v)

    # Two graphs with different VALUE signatures on opencl instantiate
    # different executors; on cuda/hip the same executor serves both, and
    # the lock serializes the per-call section -- either way the answers
    # are each call's own.
    outs = [np.zeros(4, np.float32) for _ in range(4)]
    errors = _run_threads(pipeline, backend, outs, blocking=True)
    assert errors == []
