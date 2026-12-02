"""A @graph body's own array creations: `tmp = np.zeros(4, dtype=np.float32)`.

A creation is a plan fact, frozen the way a work-size bracket is: the shape
is a build-time literal (or arithmetic over them) and the dtype a numpy
spelling. The executor allocates ONE graph-lifetime buffer for it; the
oracle a fresh numpy array per call. The nodes read and write it like an
array argument, the audit treats it exactly like a graph parameter's data
flow, and the caller never sees it.
"""
import numpy as np
import pytest

from typing import cast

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
        fill_local[(4,)](tmp, 1.0)
        scale_local[(4,)](tmp, out)

    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    pipeline[gpu_backend](x, out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, dtype=np.float32))

    # The oracle answers the same numbers.
    oracle = np.zeros(4, dtype=np.float32)
    pipeline["python"](x, oracle)
    np.testing.assert_array_equal(oracle, out)


def test_a_receiver_flows_to_method_kernel_nodes(gpu_backend):
    """`self.<kernel>` nodes read the call's instance, per call.

    The receiver joins the data flow: the executor packs the instance's
    scalar members into the struct the compiled kernel declares as its
    first device argument and refreshes the member-array buffers per call,
    from the instance the graph was called on. Two instances share ONE
    executor (the member shapes match) and answer different numbers.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    class Pipeline:
        def __init__(self, factor: float, bias: float) -> None:
            self.factor = factor
            self.bias = bias

        @kernel
        def scale(self, x, out):
            for i in range(out.shape[0]):
                out[i] = self.factor * x[i]

        @kernel
        def add_bias(self, x, out):
            for i in range(out.shape[0]):
                out[i] = x[i] + self.bias

        @graph
        def run(self, x, mid, out):
            self.scale[(4,)](x, mid)
            self.add_bias[(4,)](mid, out)

    h: Pipeline = Pipeline(2.0, 10.0)
    x = np.arange(4, dtype=np.float32)
    mid = np.zeros(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    h.run[gpu_backend](x, mid, out)
    np.testing.assert_array_equal(out, x * 2.0 + 10.0)

    # A second instance answers its own members through the same graph.
    h2: Pipeline = Pipeline(5.0, 100.0)
    mid2 = np.zeros(4, dtype=np.float32)
    out2 = np.zeros(4, dtype=np.float32)
    h2.run[gpu_backend](x, mid2, out2)
    np.testing.assert_array_equal(out2, x * 5.0 + 100.0)

    # The oracle agrees with the device for the first instance too.
    oracle = np.zeros(4, dtype=np.float32)
    h.run["python"](x, np.zeros(4, dtype=np.float32), oracle)
    np.testing.assert_array_equal(oracle, x * 2.0 + 10.0)


def test_a_receiver_member_array_flows(gpu_backend):
    """An ndarray member travels as its own `_self_<attr>` parameter.

    The compiled kernel declares one device parameter per ndarray member
    the body reads; the executor binds a graph-owned buffer for it and
    refreshes the contents per call from the instance.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    class WithTable:
        def __init__(self) -> None:
            self.table = np.arange(4, dtype=np.float32)

        @kernel
        def gather(self, out):
            for i in range(out.shape[0]):
                out[i] = self.table[i] * 2.0

        @graph
        def run(self, out):
            self.gather[(4,)](out)

    h: WithTable = WithTable()
    out = np.zeros(4, dtype=np.float32)
    h.run[gpu_backend](out)
    np.testing.assert_array_equal(out, np.arange(4, dtype=np.float32) * 2.0)


def test_a_member_write_is_refused():
    """A node kernel that WRITES a receiver member refuses at build.

    The receiver's members are read-only configuration through a graph:
    each node's struct is packed per call from the instance, so a member
    one node writes would be invisible to the packed copies of the others.
    The graph-parameter spelling is what carries a product across nodes.
    """
    class Holder:
        def __init__(self) -> None:
            self.count = 0

        @kernel
        def counter(self, out):
            for i in range(out.shape[0]):
                self.count += 1
                out[i] = self.count

        @graph
        def run(self, out):
            self.counter[(4,)](out)

    with pytest.raises(SyntaxError, match="writes the receiver member"):
        Holder.run._plan_for((np.zeros(4, np.float32),), Holder())


def test_a_member_array_write_is_refused():
    class Holder:
        def __init__(self) -> None:
            self.table = np.zeros(4, dtype=np.float32)

        @kernel
        def scatter(self, out):
            for i in range(out.shape[0]):
                self.table[i] = out[i]

        @graph
        def run(self, out):
            self.scatter[(4,)](out)

    holder: Holder = Holder()
    with pytest.raises(SyntaxError, match="writes the receiver member"):
        Holder.run._plan_for((np.zeros(4, np.float32),), holder)


def test_a_bare_method_kernel_name_still_refuses():
    """The receiver spelling is the only route to a method kernel."""
    @kernel
    def member(self, out):
        for i in range(out.shape[0]):
            out[i] = 1.0

    # Deliberately untyped: the alias loses the PyKernel signature the graph
    # body must NOT spell (a method kernel's receiver has no value here, and
    # the build refuses the bare name) -- which is the shape this test pins.
    method_kernel = cast(object, member)

    @graph
    def pipeline(out):
        method_kernel[(4,)](out)

    with pytest.raises(SyntaxError, match="method kernel"):
        pipeline._plan_for((np.zeros(4, np.float32),))


def test_a_receiver_member_argument_flows(gpu_backend):
    """`self.<member>` feeds a kernel argument, read per call.

    A member argument is a scalar carrier: the NAME is a fact of the plan,
    the VALUE is read fresh from the call's instance per launch -- the
    oracle reads the same attribute, and a mutated member changes the next
    call's answer on every backend. The kernel here is module-level (the
    member argument needs no method kernel), and a method kernel node
    composes both mechanisms: its struct pack AND a member argument.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def fill_v(out, v):
        for i in range(out.shape[0]):
            out[i] = v

    class Holder:
        def __init__(self, factor: float, weight: float) -> None:
            self.factor = factor
            self.weight = weight

        @kernel
        def scale(self, x, out):
            for i in range(out.shape[0]):
                out[i] = self.factor * x[i] + self.weight

        @graph
        def run(self, out):
            # A module-level kernel with a member argument, then a method
            # kernel whose node carries the struct (`self.factor`,
            # `self.weight` in its body) -- the two member mechanisms in
            # one plan.
            fill_v[(4,)](out, self.factor)
            self.scale[(4,)](out, out)

    h: Holder = Holder(2.0, 10.0)
    out = np.zeros(4, dtype=np.float32)
    h.run[gpu_backend](out)
    np.testing.assert_array_equal(out, np.full(4, 2.0 * 2.0 + 10.0, np.float32))

    # The keyword spelling binds the same way.
    h2: Holder = Holder(5.0, 100.0)
    out2 = np.zeros(4, dtype=np.float32)
    h2.run[gpu_backend](out2)
    np.testing.assert_array_equal(out2, np.full(4, 5.0 * 5.0 + 100.0, np.float32))

    # A mutated member changes the NEXT call's answer (the value is read
    # per launch, never baked).
    h.factor = 3.0
    h.run[gpu_backend](out)
    np.testing.assert_array_equal(out, np.full(4, 3.0 * 3.0 + 10.0, np.float32))

    # The oracle agrees.
    oracle = np.zeros(4, dtype=np.float32)
    h.run["python"](oracle)
    np.testing.assert_array_equal(oracle, np.full(4, 3.0 * 3.0 + 10.0, np.float32))


def test_an_array_member_argument_refuses(gpu_backend):
    """An ndarray member cannot feed a kernel argument: pass it as a parameter.

    A member argument fills a fixed-width scalar slot per call; an array is
    a data flow whose ordering the graph's edges must declare. The refusal
    runs at the plan's first build -- the oracle included, or it would run
    a spelling the device refuses.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def fill_v(out, v):
        for i in range(out.shape[0]):
            out[i] = v[0]

    class Holder:
        def __init__(self) -> None:
            self.table = np.ones(4, dtype=np.float32)

        @graph
        def run(self, out):
            fill_v[(4,)](out, self.table)

    with pytest.raises(ValueError, match="pass the array as a graph parameter"):
        Holder.run._plan_for((np.zeros(4, np.float32),), Holder())


def test_a_foreign_attribute_argument_refuses():
    """An attribute that is not the receiver's is not a member fact.

    The member spelling is the receiver PARAMETER's (`self.<attr>`); any
    other object's attribute is an expression the build cannot evaluate --
    the plan carries no per-call fact for it.
    """
    @kernel
    def fill_v(out, v):
        for i in range(out.shape[0]):
            out[i] = v

    other: object = object()

    @graph
    def pipeline(out):
        fill_v[(4,)](out, other.factor)

    with pytest.raises(SyntaxError, match="cannot evaluate"):
        pipeline._plan_for((np.zeros(4, np.float32),))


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
            fill_local[(4,)](out, 1.0)
        else:
            fill_local[(4,)](out, 2.0)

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
            fill_local[(4,)](out, 3.0)
        scale_local[(4,)](out, out)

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
        fa = fill_local[(4,)].launch(tmp, 1.0)
        fb = fill_local[(4,)].launch(tmp, 2.0)
        with fa, fb:
            scale_local[(4,)](tmp, out)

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
        fill_v[(4,)](tmp, 1.0)

    with pytest.raises(SyntaxError, match="created twice"):
        _plan_of(twice, (np.zeros(4, np.float32),))

    @graph
    def runtime_shape(out, n):
        tmp = np.zeros(n, dtype=np.float32)
        fill_v[(4,)](tmp, 1.0)

    with pytest.raises(SyntaxError, match="build-time ints"):
        _plan_of(runtime_shape, (np.zeros(4, np.float32), np.float32(4)))

    @graph
    def runtime_dtype(out):
        tmp = np.zeros(4, dtype=out.dtype)
        fill_v[(4,)](tmp, 1.0)

    with pytest.raises(SyntaxError, match="numpy spelling"):
        _plan_of(runtime_dtype, (np.zeros(4, np.float32),))

    @graph
    def shadow_param(tmp):
        tmp = np.zeros(4, dtype=np.float32)
        fill_v[(4,)](tmp, 1.0)

    with pytest.raises(SyntaxError, match="must not shadow the graph parameter"):
        _plan_of(shadow_param, (np.zeros(4, np.float32),))
