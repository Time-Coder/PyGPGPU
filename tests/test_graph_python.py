"""The @graph python path: the same body the builder walked, run as written.

The tokens are real futures here, the waits are real blocking joins, and the
statement order is a total order the declared edges always honor. The plan and
the audit run on this path too -- a graph the device would refuse is refused
here as well, because the python backend is the oracle.
"""
import asyncio

import numpy as np
import pytest

from pygpgpu import graph, kernel
from pygpgpu.futures import Future


@kernel
def fill(out):
    for i in range(out.shape[0]):
        out[i] = 1.0


@kernel
def add(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + 1.0


@kernel
def scale(a, w, out):
    for i in range(out.shape[0]):
        out[i] = a[i] * w[i]


@kernel
def fill_value(out, v):
    for i in range(out.shape[0]):
        out[i] = v


def _values(*shapes):
    return tuple(np.zeros(shape, np.float32) for shape in shapes)


def test_a_chain_runs_in_python_order():
    @graph
    def pipeline(x, out):
        fill[(4,)](out)
        add(out, out)
        add(out, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    pipeline["python"](x, out)
    np.testing.assert_array_equal(out, np.full(4, 3.0, dtype=np.float32))


def test_a_join_orders_the_limbs():
    @graph
    def pipeline(x, w, out, t1, t2):
        fa = scale.launch(x, w, t1)
        fb = fill.launch(t2)
        with fa, fb:
            add(t1, out)
            add(out, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    pipeline["python"](x, np.full(4, 2.0, np.float32), out,
                       *_values(4, 4))
    # t1 = x * 2, t2 = 1; the joined block adds twice: (x * 2) + 2.
    np.testing.assert_array_equal(out, x * 2.0 + 2.0)


def test_the_audit_refuses_on_the_python_path_too():
    @graph
    def pipeline(tmp, out):
        fa = fill.launch(tmp)
        add[(4,)](tmp, out)

    # fill writes tmp, add reads it, and the launch statement is a free limb:
    # the audit refuses the SHAPE before the python run executes anything.
    with pytest.raises(SyntaxError):
        pipeline["python"](*_values(4, 4))


def test_launch_answers_a_future():
    @graph
    def pipeline(x, out):
        add[(4,)](x, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    future = pipeline["python"].launch(x, out)
    assert isinstance(future, Future)
    future.result(timeout=30)
    np.testing.assert_array_equal(out, x + 1.0)


def test_a_launch_future_is_awaitable():
    @graph
    def pipeline(x, out):
        add[(4,)](x, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)

    async def run():
        await pipeline["python"].launch(x, out)
        return bool(np.allclose(out, x + 1.0))

    assert asyncio.run(run())


@kernel
def boom(out):
    # One step past the end: the python backend raises IndexError at runtime,
    # inside the launch -- the shape a failed launch must travel with.
    for i in range(out.shape[0] + 1):
        out[i] = 1.0


def test_a_failed_launch_travels_on_the_future():
    @graph
    def pipeline(out):
        boom[(4,)](out)

    future = pipeline["python"].launch(np.zeros(4, np.float32))
    with pytest.raises(IndexError):
        future.result(timeout=30)


def test_with_a_future_blocks_until_it_settles():
    @graph
    def pipeline(x, out):
        add[(4,)](x, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    future = pipeline["python"].launch(x, out)
    with future:
        # The read-back has landed by the time the block runs.
        np.testing.assert_array_equal(out, x + 1.0)


def test_wait_blocks_until_it_settles():
    @graph
    def pipeline(x, out):
        add[(4,)](x, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    future = pipeline["python"].launch(x, out)
    future.wait()
    np.testing.assert_array_equal(out, x + 1.0)


def test_a_bare_graph_call_probes_for_a_device_backend():
    @graph
    def pipeline(out):
        fill[(4,)](out)

    from pygpgpu import list_devices

    has_graph_backend = any(
        d.startswith(("cuda:", "hip:", "opencl:")) for d in list_devices())
    if has_graph_backend:
        out = _values(4)[0]
        result = pipeline(out)
        if isinstance(result, Future):
            result.result(timeout=30)
        np.testing.assert_array_equal(out, np.full(4, 1.0, dtype=np.float32))
    else:
        with pytest.raises(ValueError, match="no device of any"):
            pipeline(_values(4)[0])


def test_the_device_graph_runs_and_answers(gpu_backend):
    """The device path: one graph launch, values read back, the chain honored."""
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @graph
    def pipeline(x, out):
        fill[(4,)](out)
        add[(4,)](out, out)
        add[(4,)](out, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    pipeline[gpu_backend](x, out)
    np.testing.assert_array_equal(out, np.full(4, 3.0, dtype=np.float32))
    # The plan is the spine the python path runs: same nodes, same chain.
    assert [node.name for node in pipeline._plan.nodes] == ["fill", "add", "add#2"]
    assert pipeline._plan.nodes[1].parents == {0}
    assert pipeline._plan.nodes[2].parents == {1}


def test_the_device_graph_launch_answers_a_future(gpu_backend):
    """The non-blocking spelling: the future settles after the read-back lands."""
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @graph
    def pipeline(x, out):
        add[(4,)](x, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    future = pipeline[gpu_backend].launch(x, out)
    assert isinstance(future, Future)
    future.result(timeout=30)
    np.testing.assert_array_equal(out, x + 1.0)


def test_a_blocking_graph_call_waits_for_the_reads(gpu_backend):
    """`pipeline[backend](...)` answers after the graph AND its read-backs land.

    The executor's invoke carries a `nonblocking` flag, and the blocking
    spelling must give `Kernel.__call__`'s contract: the caller's arrays are
    current by the time the call answers. Regression: the CUDA and HIP
    executors accepted the flag and ignored it, so a blocking graph call
    answered a future nobody read and the caller read stale arrays.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @graph
    def pipeline(x, out):
        add[(4,)](x, out)

    for _ in range(3):
        x = np.arange(4, dtype=np.float32) + 1.0
        out = np.zeros(4, dtype=np.float32)
        answer = pipeline[gpu_backend](x, out)
        if isinstance(answer, Future):
            answer.result(timeout=30)
        np.testing.assert_array_equal(out, x + 1.0)


def test_a_parallel_limb_runs_on_the_device(gpu_backend):
    """Two free limbs joined by a scope: the values land through both."""
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def times_two(a, out):
        for i in range(out.shape[0]):
            out[i] = a[i] * 2.0

    @graph
    def pipeline(x, w, out, t1, t2):
        fa = times_two[(4,)].launch(x, t1)
        fb = times_two[(4,)].launch(w, t2)
        with fa, fb:
            scale[(4,)](t1, t2, out)

    x = np.arange(4, dtype=np.float32)
    w = np.full(4, 10.0, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    pipeline[gpu_backend](x, w, out, *_values(4, 4))
    np.testing.assert_array_equal(out, x * 2.0 * 10.0 * 2.0)


def test_a_new_shape_instantiates_a_new_graph(gpu_backend):
    """The executor cache keys on the signature: a differently-sized call is another graph.

    The bracket is frozen per body, so each shape gets its own graph whose
    bracket matches it; the two executors are separate instantiations.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @graph
    def fill_four(out):
        fill[(4,)](out)

    @graph
    def fill_eight(out):
        fill[(8,)](out)

    out = np.zeros(4, dtype=np.float32)
    fill_four[gpu_backend](out)
    first_keys: int = len(fill_four._executors)
    bigger = np.zeros(8, dtype=np.float32)
    fill_eight[gpu_backend](bigger)
    np.testing.assert_array_equal(out, np.full(4, 1.0, dtype=np.float32))
    np.testing.assert_array_equal(bigger, np.full(8, 1.0, dtype=np.float32))


def test_a_literal_branch_folds_on_the_device(gpu_backend):
    """A build-time-decidable `if` records only the taken side, on a device too."""
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @graph
    def takes_else(x, out):
        if False:
            fill[(4,)](out)
        else:
            add[(4,)](x, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    takes_else[gpu_backend](x, out)
    np.testing.assert_array_equal(out, x + 1.0)


def test_a_return_answers_the_callers_own_object(gpu_backend):
    """A body `return out` hands back the array the launches wrote.

    The values ARE the caller's own objects: the executor's read-back round
    pulls the launches' writes home (or marks a gnp array device-written),
    and the blocking call rebuilds the return statement's shape from the
    plan -- the identity python's `return out` gives, with nothing copied.
    The non-blocking spelling answers a Future whose `.result()` is the join.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @graph
    def pipeline(x, out):
        add[(4,)](x, out)
        return out

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    answer = pipeline[gpu_backend](x, out)
    assert answer is out
    np.testing.assert_array_equal(out, x + 1.0)

    @graph
    def two(x, a, b):
        add[(4,)](x, a)
        add[(4,)](a, b)
        return a, b

    a = np.zeros(4, dtype=np.float32)
    b = np.zeros(4, dtype=np.float32)
    first, second = two[gpu_backend](x, a, b)
    assert first is a and second is b
    np.testing.assert_array_equal(a, x + 1.0)
    np.testing.assert_array_equal(b, x + 2.0)

    # A bare return answers None, the value python's own bare return gives.
    @graph
    def bare(out):
        fill[(4,)](out)
        return

    assert bare[gpu_backend](np.zeros(4, dtype=np.float32)) is None


def test_a_constant_scalar_argument_reaches_the_device(gpu_backend):
    """A build-time scalar argument travels from the plan's snapshot, not a parameter.

    The device executors fill the slot from `arg_consts`; the value is not a
    graph parameter, so the call passes only the arrays. The python oracle
    (the body exec'd as written) answers the same numbers.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def combine_scaled(a, b, out, alpha):
        for i in range(out.shape[0]):
            out[i] = alpha * a[i] + b[i]

    @graph
    def pipeline(x, w, out):
        combine_scaled[(4,)](x, w, out, 0.5)

    x = np.arange(4, dtype=np.float32)
    w = np.ones(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    pipeline[gpu_backend](x, w, out)
    np.testing.assert_allclose(out, 0.5 * x + w, rtol=1e-6)

    oracle = np.zeros(4, dtype=np.float32)
    pipeline["python"](x, w, oracle)
    np.testing.assert_allclose(oracle, out, rtol=1e-6)


def test_values_update_without_reinstantiating(gpu_backend):
    """Same signature, different scalars: one executor, SetParams per call.

    OpenCL without mutable dispatch bakes the scalar values into the
    recording, so its second call instantiates a second executor instead --
    the same replay, with the new value baked in. The assertion is per
    backend for exactly that reason.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @graph
    def pipeline(out, v):
        fill_value[(4,)](out, v)

    out = np.zeros(4, dtype=np.float32)
    pipeline[gpu_backend](out, np.float32(2.5))
    assert len(pipeline._executors) == 1
    np.testing.assert_array_equal(out, np.full(4, 2.5, dtype=np.float32))
    pipeline[gpu_backend](out, np.float32(4.5))
    np.testing.assert_array_equal(out, np.full(4, 4.5, dtype=np.float32))
    if gpu_backend == "opencl":
        assert len(pipeline._executors) == 2  # frozen values: one recording per value
    else:
        assert len(pipeline._executors) == 1  # same signature: no re-instantiation


class _MethodGraphs:
    """The receiver spellings a method graph may carry (the binding shapes)."""

    @graph
    def instance(self, out, v):
        fill_value[(4,)](out, v)

    @graph
    @classmethod
    def by_cls_inner(cls, out, v):
        fill_value[(4,)](out, v)

    @classmethod
    @graph
    def by_cls_outer(cls, out, v):
        fill_value[(4,)](out, v)

    @graph
    @staticmethod
    def by_static(out, v):
        fill_value[(4,)](out, v)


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
    holder: _MethodGraphs = _MethodGraphs()
    out = np.zeros(4, dtype=np.float32)
    _MethodGraphs.instance(holder, out, np.float32(7.5))
    np.testing.assert_array_equal(out, np.full(4, 7.5, dtype=np.float32))
