"""A @graph body's own array creations and its runtime conditionals.

A creation is a plan fact, frozen the way a work-size bracket is: the shape
is a build-time literal (or arithmetic over them) and the dtype a numpy
spelling. The executor allocates ONE graph-lifetime buffer for it; the
oracle a fresh numpy array per call. The nodes read and write it like an
array argument, the audit treats it exactly like a graph parameter's data
flow, and the caller never sees it. A runtime `if` over a scalar graph
parameter is a conditional NODE (cuda only): both branches reach the plan
and the device decides per call.

The method-graph receiver tests live in `test_graph_receiver.py`.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel


def _plan_of(graph_obj, values) -> object:
    """The plan one call's values build (the same helper `_plan` spells)."""
    return graph_obj._plan_for(values)


def test_a_body_creation_flows_between_nodes(gpu_backend):
    """`tmp = np.zeros(4, dtype=np.float32)` is the plan's own buffer.

    The shape is a build-time literal, so the size is a fact of the plan --
    frozen the way a work-size bracket is. The executor allocates ONE
    graph-lifetime buffer for it; the oracle a fresh numpy array per call.
    The nodes read and write it like an array argument, and the caller never
    sees it.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def scale_local(a, out):
        for i in range(out.shape[0]):
            out[i] = a[i] * 2.0

    @kernel
    def fill_local(out, v):
        for i in range(out.shape[0]):
            out[i] = v

    @graph
    def pipeline(x, out):
        tmp = np.zeros(4, dtype=np.float32)
        fill_local[(1, 4)](tmp, 1.0)
        scale_local[(1, 4)](tmp, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    pipeline[gpu_backend](x, out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, dtype=np.float32))

    # The oracle answers the same numbers.
    oracle = np.zeros(4, dtype=np.float32)
    pipeline["python"](x, oracle)
    np.testing.assert_array_equal(oracle, out)



def test_a_runtime_branch_runs_the_taken_body_on_cuda(gpu_backend):
    """`if flag:` decides on the DEVICE, per call, with no host round trip.

    The condition value travels to the generated setter kernel
    (`cudaGraphSetConditional`) as the call's own parameter, and the
    conditional node reads it when the graph runs -- both calls here share
    ONE executor and ONE instantiated graph; only the parameter changes.
    The other backends refuse the plan by name, and the python oracle
    (the body exec'd as written) answers the same numbers.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def fill_local(out, v):
        for i in range(out.shape[0]):
            out[i] = v

    @graph
    def pipeline(flag, out):
        if flag:
            fill_local[(1, 4)](out, 1.0)
        else:
            fill_local[(1, 4)](out, 2.0)

    if gpu_backend in ("hip", "opencl"):
        with pytest.raises(NotImplementedError, match="conditional graph nodes"):
            pipeline[gpu_backend](np.int32(1), np.zeros(4, dtype=np.float32))
        return

    out = np.zeros(4, dtype=np.float32)
    pipeline["cuda"](np.int32(1), out)
    np.testing.assert_array_equal(out, np.full(4, 1.0, dtype=np.float32))

    out2 = np.zeros(4, dtype=np.float32)
    pipeline["cuda"](np.int32(0), out2)
    np.testing.assert_array_equal(out2, np.full(4, 2.0, dtype=np.float32))

    # One executor serves both calls (the signature is unchanged: the
    # condition is a scalar parameter).
    assert len(pipeline._executors) == 1

    # The oracle agrees on both branches.
    oracle = np.zeros(4, dtype=np.float32)
    pipeline["python"](np.int32(1), oracle)
    np.testing.assert_array_equal(oracle, out)
    oracle2 = np.zeros(4, dtype=np.float32)
    pipeline["python"](np.int32(0), oracle2)
    np.testing.assert_array_equal(oracle2, out2)


def test_the_spine_after_a_conditional_is_ordered(gpu_backend):
    """A bare call after the `if` inherits the edge: the branch boundary orders.

    The conditional joins the spine persistently -- the same reach a bare
    call's self-wait gives -- so the launches after it read whichever
    branch's writes, on the device exactly as the oracle's total order does.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def fill_local(out, v):
        for i in range(out.shape[0]):
            out[i] = v

    @kernel
    def scale_local(a, out):
        for i in range(out.shape[0]):
            out[i] = a[i] * 10.0

    @graph
    def pipeline(flag, out):
        if flag:
            fill_local[(1, 4)](out, 3.0)
        scale_local[(1, 4)](out, out)

    if gpu_backend in ("hip", "opencl"):
        with pytest.raises(NotImplementedError, match="conditional graph nodes"):
            pipeline[gpu_backend](np.int32(1), np.zeros(4, dtype=np.float32))
        return

    out = np.zeros(4, dtype=np.float32)
    pipeline["cuda"](np.int32(1), out)
    np.testing.assert_array_equal(out, np.full(4, 30.0, dtype=np.float32))

    out2 = np.zeros(4, dtype=np.float32)
    pipeline["cuda"](np.int32(0), out2)
    np.testing.assert_array_equal(out2, np.zeros(4, dtype=np.float32))

    oracle = np.zeros(4, dtype=np.float32)
    pipeline["python"](np.int32(1), oracle)
    np.testing.assert_array_equal(oracle, out)
    oracle2 = np.zeros(4, dtype=np.float32)
    pipeline["python"](np.int32(0), oracle2)
    np.testing.assert_array_equal(oracle2, out2)


def test_a_created_buffer_between_free_limbs_is_audited(gpu_backend):
    """A creation is a data flow: two limbs writing it with no order are refused.

    The audit treats a body creation exactly like a graph parameter's array
    -- every node that WRITES it must reach every other node that touches
    it -- because it IS a flow between nodes, only one the caller never
    sees.
    """
    @kernel
    def scale_local(a, out):
        for i in range(out.shape[0]):
            out[i] = a[i] * 2.0

    @kernel
    def fill_local(out, v):
        for i in range(out.shape[0]):
            out[i] = v

    @graph
    def unordered(out):
        tmp = np.zeros(4, dtype=np.float32)
        fa = fill_local[(1, 4)].launch(tmp, 1.0)
        fb = fill_local[(1, 4)].launch(tmp, 2.0)
        with fa, fb:
            scale_local[(1, 4)](tmp, out)

    with pytest.raises(SyntaxError, match="declares no dependence"):
        unordered["python"](np.zeros(4, dtype=np.float32))


def test_a_creation_refusals():
    """The boundary: dupes, runtime shapes, computed dtypes, shadows."""
    @kernel
    def fill_v(out, v):
        for i in range(out.shape[0]):
            out[i] = v

    @graph
    def twice(out):
        tmp = np.zeros(4, dtype=np.float32)
        tmp = np.zeros(8, dtype=np.float32)
        fill_v[(1, 4)](tmp, 1.0)

    with pytest.raises(SyntaxError, match="created twice"):
        _plan_of(twice, (np.zeros(4, np.float32),))

    @graph
    def runtime_shape(out, n):
        tmp = np.zeros(n, dtype=np.float32)
        fill_v[(1, 4)](tmp, 1.0)

    with pytest.raises(SyntaxError, match="build-time ints"):
        _plan_of(runtime_shape, (np.zeros(4, np.float32), np.float32(4)))

    @graph
    def runtime_dtype(out):
        tmp = np.zeros(4, dtype=out.dtype)
        fill_v[(1, 4)](tmp, 1.0)

    with pytest.raises(SyntaxError, match="numpy spelling"):
        _plan_of(runtime_dtype, (np.zeros(4, np.float32),))

    @graph
    def shadow_param(tmp):
        tmp = np.zeros(4, dtype=np.float32)
        fill_v[(1, 4)](tmp, 1.0)

    with pytest.raises(SyntaxError, match="must not shadow the graph parameter"):
        _plan_of(shadow_param, (np.zeros(4, np.float32),))
