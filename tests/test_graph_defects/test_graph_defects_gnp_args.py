"""G-05: a gnp array argument stayed all zeros.

A gnp array owns its device copy: the graph upload now goes through the
array's OWN binding (the plain launch path's `_to_device` spelling) and the
node's parameter pointer is re-pointed at that buffer, so the kernel reads
and writes the bytes the array's family tracks -- and the read-back marks
THAT binding written, which is what makes the epoch bump land and the host
read answer the kernel's numbers. The host read goes through
`_ensure_host_bytes()` first (numpy skips the subclass hooks on `view`, so
the view alone would read unsynced bytes).
"""
import numpy as np

from pygpgpu import graph, kernel
from pygpgpu import numpy as gnp
from _helpers.test_graph_defects_helpers import _device


@kernel
def fill2(out):
    for i in range(out.shape[0]):
        out[i] = 2.0


def _host_of(a: object) -> np.ndarray:
    a._ensure_host_bytes()
    return a.view(np.ndarray)


def test_g05_a_gnp_argument_answers_the_kernel(gpu_backend):
    """The graph launch reads and writes the array's own device copy."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out):
        fill2[(1, 4)](out)

    a = gnp.zeros(4, dtype=np.float32)
    pipeline[backend](a)
    np.testing.assert_array_equal(_host_of(a),
                                  np.full(4, 2.0, dtype=np.float32))


def test_g05_a_gnp_argument_flows_between_calls(gpu_backend):
    """A second call reads what the call uploaded (the array's own binding)."""
    backend: str = _device(gpu_backend)

    @kernel
    def add_one(out):
        for i in range(out.shape[0]):
            out[i] += 1.0

    @graph
    def pipeline(out):
        add_one[(1, 4)](out)

    a = gnp.full(4, 10.0, dtype=np.float32)
    pipeline[backend](a)
    np.testing.assert_array_equal(_host_of(a),
                                  np.full(4, 11.0, dtype=np.float32))
    # A second call of the same signature: the array's own binding uploads
    # THIS call's bytes (a2 starts at 50), so the kernel reads them.
    a2 = gnp.full(4, 50.0, dtype=np.float32)
    pipeline[backend](a2)
    np.testing.assert_array_equal(_host_of(a2),
                                  np.full(4, 51.0, dtype=np.float32))


def test_g05_a_plain_gnp_call_agrees(gpu_backend):
    """The plain launch path's gnp answer -- the graph now matches it."""
    backend: str = _device(gpu_backend)

    a = gnp.zeros(4, dtype=np.float32)
    fill2[backend](a)
    np.testing.assert_array_equal(_host_of(a),
                                  np.full(4, 2.0, dtype=np.float32))
