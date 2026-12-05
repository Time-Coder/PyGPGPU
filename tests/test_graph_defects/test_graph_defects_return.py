"""G-11: `launch().result()` answered None on a device and the value on python.

The non-blocking spelling now DELIVERS the return shape on the future: the
executor future settles when the launch and its copies have landed, and a
relay hands the plan's return shape over -- the same answer the blocking
spelling rebuilds and the python oracle executes.
"""
import numpy as np

from pygpgpu import graph, kernel
from _helpers.test_graph_defects_helpers import _device


@kernel
def fill(out):
    for i in range(out.shape[0]):
        out[i] = 1.0


@kernel
def copy(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]


def test_g11_a_launch_result_delivers_the_returned_array(gpu_backend):
    """`return out` delivers the caller's own array through the future."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(x, out):
        fill[(1, 4)](out)
        copy[(1, 4)](out, out)
        return out

    x = np.zeros(4, np.float32)
    out = np.zeros(4, np.float32)
    answer = pipeline[backend].launch(x, out).result()
    assert answer is out
    np.testing.assert_array_equal(out, np.full(4, 1.0, dtype=np.float32))


def test_g11_the_blocking_call_answers_the_same(gpu_backend):
    """The blocking spelling and the future agree."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(x, out):
        fill[(1, 4)](out)
        copy[(1, 4)](out, out)
        return out

    out = np.zeros(4, np.float32)
    blocking_answer = pipeline[backend](np.zeros(4, np.float32), out)
    assert blocking_answer is out


def test_g11_a_tuple_return_delivers_the_tuple(gpu_backend):
    """`return a, b` delivers the tuple spelling through the future."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(x, a, b):
        fill[(1, 4)](a)
        copy[(1, 4)](a, b)
        return a, b

    a = np.zeros(4, np.float32)
    b = np.zeros(4, np.float32)
    first, second = pipeline[backend].launch(np.zeros(4, np.float32), a, b).result()
    assert first is a and second is b


def test_g11_a_bare_return_delivers_none(gpu_backend):
    """No `return` statement: the future answers None, on every backend."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out):
        fill[(1, 4)](out)

    out = np.zeros(4, np.float32)
    assert pipeline[backend].launch(out).result() is None
