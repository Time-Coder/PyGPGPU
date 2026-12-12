"""G-14: classmethod graphs refused every spelling.

The vet demanded the PyKernel itself for a receiver call, and a classmethod
kernel reads through python's own `classmethod` descriptor -- a bound
`MethodType` wrapping the kernel -- so `cls.k[(1, 4)](out)` refused with "'cls.k'
is not a @kernel method" in either decoration order. Both bound forms unwrap
through `__func__`, and the classmethod graph now runs its kernel node.

The BRACKET on a classmethod-OUTERMOST graph (`H.run["cuda"]`) is python's
own binding rule (the `classmethod` descriptor returns a `MethodType`,
which is not subscriptable) -- the supported spellings are the direct call
and `H.run.__func__["cuda"](...)`, which the tests pin too.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel
from _helpers.test_graph_defects_helpers import _device


class _ClassGraphs:
    """The two decoration orders a classmethod graph takes."""

    @classmethod
    @kernel
    def k(cls, out):
        for i in range(out.shape[0]):
            out[i] = 2.0

    @graph
    @classmethod
    def run(cls, out):
        cls.k[(1, 4)](out)  # ty: ignore[missing-argument]

    @kernel
    @classmethod
    def k_outer(cls, out):
        for i in range(out.shape[0]):
            out[i] = 3.0

    @classmethod
    @graph
    def run_outer(cls, out):
        cls.k_outer[(1, 4)](out)  # ty: ignore[missing-argument]


def test_g14_a_classmethod_graph_runs_its_kernel_node(gpu_backend):
    """The inner spelling: the node resolves and the launch writes."""
    backend: str = _device(gpu_backend)

    out = np.zeros(4, np.float32)
    _ClassGraphs.run[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, dtype=np.float32))


def test_g14_the_outermost_order_runs_too(gpu_backend):
    """`@classmethod @graph` over `@kernel @classmethod`: the node runs."""
    backend: str = _device(gpu_backend)

    out = np.zeros(4, np.float32)
    _ClassGraphs.run_outer.__func__[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 3.0, dtype=np.float32))


def test_g14_the_bound_graph_answers_func_and_self():
    """The bound form carries `__func__`/`__self__` like a `MethodType`, everywhere.

    CPython 3.12 leaves `classmethod`-wrapped descriptor access answering the
    package's `_BoundGraphMethod`, where 3.13+ answers a real `method`; only the
    bound form's own `__func__` makes `H.run_outer.__func__[...]` read the same on
    both. The graph is the function, the class the receiver.
    """
    bound = _ClassGraphs.__dict__["run_outer"].__get__(None, _ClassGraphs)
    assert bound.__self__ is _ClassGraphs
    assert bound.__func__ is _ClassGraphs.run_outer.__func__
    assert hasattr(bound.__func__, "_name")


def test_g14_the_plain_call_spelling_answers(gpu_backend):
    """The direct call (python's own binding) is the no-bracket spelling."""
    backend: str = _device(gpu_backend)
    if backend == "python":
        pytest.skip("the bracket spelling below needs a device")

    out = np.zeros(4, np.float32)
    _ClassGraphs.run_outer(out)
    np.testing.assert_array_equal(out, np.full(4, 3.0, dtype=np.float32))


def test_g14_the_classmethod_kernel_also_launches_alone(gpu_backend):
    """`H.k(out)` outside a graph works (the class binding carries cls)."""
    backend: str = _device(gpu_backend)

    out = np.zeros(4, np.float32)
    _ClassGraphs.k(out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, dtype=np.float32))
