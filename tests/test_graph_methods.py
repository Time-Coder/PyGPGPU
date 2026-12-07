"""The receiver spellings a method graph takes: instance, class, static.

A method GRAPH is binding syntax only -- a graph node is a module-level
kernel launched with graph parameters, so the receiver never enters the
plan and the graph's parameters are the body's minus the first name. The
decorator unwraps `@classmethod`/`@staticmethod` in either decoration order
and detects a plain `def f(self, ...)` body; `GraphKernel.__get__` binds
the instance (or the class) into a `_BoundGraphMethod`, and both routes
drop the receiver before the binding.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel
from conftest import requires_backend


@kernel
def fill_value(out, v):
    for i in range(out.shape[0]):
        out[i] = v


class _MethodGraphs:
    """The receiver spellings a method graph may carry (the binding shapes)."""

    @graph
    def instance(self, out, v):
        fill_value[(1, 4)](out, v)

    @graph
    @classmethod
    def by_cls_inner(cls, out, v):
        fill_value[(1, 4)](out, v)

    @classmethod
    @graph
    def by_cls_outer(cls, out, v):
        fill_value[(1, 4)](out, v)

    @graph
    @staticmethod
    def by_static(out, v):
        fill_value[(1, 4)](out, v)


def test_a_method_graph_binds_its_receiver(gpu_backend):
    """`obj.graph(...)` binds: the receiver stays out of the plan and the call.

    A method GRAPH is binding syntax only -- a graph node is a module-level
    kernel launched with graph parameters, so the receiver never enters the
    plan and the graph's parameters are the body's parameters minus the
    receiver. Regression: `GraphKernel` had no `__get__`, so `h.pipeline(out,
    v)` passed the instance as the first graph parameter and the launch
    failed with a missing-argument error.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    holder: _MethodGraphs = _MethodGraphs()
    out = np.zeros(4, dtype=np.float32)
    holder.instance(out, np.float32(1.5))
    np.testing.assert_array_equal(out, np.full(4, 1.5, dtype=np.float32))
    # The bound form carries the receiver the way a MethodType does.
    assert holder.instance.__self__ is holder

    # The launch spelling on the bound form answers the same future.
    out2 = np.zeros(4, dtype=np.float32)
    holder.instance.launch(out2, np.float32(2.5)).result(timeout=30)
    np.testing.assert_array_equal(out2, np.full(4, 2.5, dtype=np.float32))

    # A backend bracket on the bound form selects the backend.
    out3 = np.zeros(4, dtype=np.float32)
    holder.instance[gpu_backend](out3, np.float32(3.5))
    np.testing.assert_array_equal(out3, np.full(4, 3.5, dtype=np.float32))


def test_a_classmethod_graph_binds_the_class(gpu_backend):
    """A classmethod graph binds the class, in either decoration order."""
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    out = np.zeros(4, dtype=np.float32)
    _MethodGraphs.by_cls_inner(out, np.float32(4.5))
    np.testing.assert_array_equal(out, np.full(4, 4.5, dtype=np.float32))

    out2 = np.zeros(4, dtype=np.float32)
    _MethodGraphs.by_cls_outer(out2, np.float32(5.5))
    np.testing.assert_array_equal(out2, np.full(4, 5.5, dtype=np.float32))


def test_a_staticmethod_graph_takes_no_receiver(gpu_backend):
    """A staticmethod graph is a plain graph reached through the class."""
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    out = np.zeros(4, dtype=np.float32)
    _MethodGraphs.by_static(out, np.float32(6.5))
    np.testing.assert_array_equal(out, np.full(4, 6.5, dtype=np.float32))


def test_the_class_form_of_a_method_graph_keeps_the_receiver_explicit():
    """`Klass.method(obj, ...)` reaches the graph with the receiver prepended.

    The receiver IS the first argument of that spelling (python's own rule),
    so the graph strips it before binding -- and the body runs with the
    graph's own parameters, which is what the numbers here prove.
    """
    requires_backend('cuda', 'hip', 'opencl')
    holder: _MethodGraphs = _MethodGraphs()
    out = np.zeros(4, dtype=np.float32)
    _MethodGraphs.instance(holder, out, np.float32(7.5))
    np.testing.assert_array_equal(out, np.full(4, 7.5, dtype=np.float32))
