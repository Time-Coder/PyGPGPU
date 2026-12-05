"""A method graph's receiver joins the data flow: `self.<kernel>` and members.

Two spellings carry the call's instance into the plan. A method-kernel
NODE (`self.scale[(1, 4)](x, out)`) packs the scalar members into the struct
the compiled kernel declares as its first device argument and trails the
caller's params with one `_self_<attr>` parameter per ndarray member the
body reads -- both bound to graph-lifetime buffers refreshed from the
instance per call. A member ARGUMENT (`fill[(1, 4)](out, self.factor)`) is
the other direction: the binder records the member NAME, the executors
fill the scalar slot from the instance per launch, and an ndarray member
binds its own buffer, refreshed the same way. Members are READ-ONLY
through a graph either way -- a write would be invisible to the other
nodes and overwritten by the next call's refresh, so both writes refuse
at build.
"""
import numpy as np
import pytest

from typing import cast

from pygpgpu import graph, kernel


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
            self.scale[(1, 4)](x, mid)
            self.add_bias[(1, 4)](mid, out)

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
            self.gather[(1, 4)](out)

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
            self.counter[(1, 4)](out)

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
            self.scatter[(1, 4)](out)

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
        method_kernel[(1, 4)](out)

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
            fill_v[(1, 4)](out, self.factor)
            self.scale[(1, 4)](out, out)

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


def test_an_array_member_argument_flows(gpu_backend):
    """`self.table` feeds a pointer parameter, refreshed per call.

    An ndarray member argument binds the graph's own buffer, whose contents
    refresh from the call's instance before the launch (per launch, on the
    same stream) -- the kernel reads the member's CURRENT bytes, a mutated
    member changes the next call's answer, and two instances through one
    graph answer their own bytes.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def gather(out, v):
        for i in range(out.shape[0]):
            out[i] = v[i] * 2.0

    class Holder:
        def __init__(self, table: np.ndarray) -> None:
            self.table = table

        @graph
        def run(self, out):
            gather[(1, 4)](out, self.table)

    h: Holder = Holder(np.arange(4, dtype=np.float32))
    out = np.zeros(4, dtype=np.float32)
    h.run[gpu_backend](out)
    np.testing.assert_array_equal(out, np.arange(4, dtype=np.float32) * 2.0)

    # A second instance answers its own member's bytes through the same
    # graph (same shapes: one executor, refreshed per call).
    h2: Holder = Holder(np.arange(4, dtype=np.float32) * 10.0)
    out2 = np.zeros(4, dtype=np.float32)
    h2.run[gpu_backend](out2)
    np.testing.assert_array_equal(out2, np.arange(4, dtype=np.float32) * 20.0)

    # A mutated member changes the NEXT call's answer: the refresh reads
    # the instance per launch, never a baked copy.
    h.table = np.full(4, 7.0, dtype=np.float32)
    h.run[gpu_backend](out)
    np.testing.assert_array_equal(out, np.full(4, 14.0, np.float32))

    # The oracle agrees.
    oracle = np.zeros(4, dtype=np.float32)
    h.run["python"](oracle)
    np.testing.assert_array_equal(oracle, np.full(4, 14.0, np.float32))


def test_an_array_member_argument_write_through_refuses():
    """A kernel WRITING through a member argument refuses at build.

    The member argument's buffer is the graph's own: a write through it
    would never reach the caller's array, and the next call's refresh would
    overwrite it -- the same silence the method-kernel member-write refusal
    exists for. The routes that work are the graph parameter (the caller's
    own object, written in place) and a method kernel's `_self_<attr>` body
    reads.
    """

    @kernel
    def scatter(out, v):
        for i in range(out.shape[0]):
            v[i] = out[i]

    class Holder:
        def __init__(self) -> None:
            self.table = np.zeros(4, dtype=np.float32)

        @graph
        def run(self, out):
            scatter[(1, 4)](out, self.table)

    with pytest.raises(ValueError, match="writes through receiver member"):
        Holder.run._plan_for((np.arange(4, dtype=np.float32),), Holder())


def test_an_array_member_argument_extents_flow(gpu_backend):
    """A magic-loop kernel's shape extents derive from the member's array.

    The compiled signature carries `_v_shape0`-style extents; the launch
    fills them from the call's instance (the same derivation the plain
    path bakes from the caller's array). The bracket is the graph's own
    frozen geometry, so the member length matches it here -- the two
    instances differ in the member's VALUES, and each call reads its own.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("a graph launches on cuda, hip or opencl")

    @kernel
    def scale_by(out, v):
        for i in range(out.shape[0]):
            out[i] = v[i] * 3.0

    class Holder:
        def __init__(self, table: np.ndarray) -> None:
            self.table = table

        @graph
        def run(self, out):
            # The graph parameter is the OUTPUT only; the input arrives
            # through the member -- both instances carry 8 elements, the
            # bracket's frozen geometry.
            scale_by[(1, 8)](out, self.table)

    first: Holder = Holder(np.arange(8, dtype=np.float32))
    out = np.zeros(8, dtype=np.float32)
    first.run[gpu_backend](out)
    np.testing.assert_array_equal(out, np.arange(8, dtype=np.float32) * 3.0)

    second: Holder = Holder(np.arange(8, dtype=np.float32)[::-1].copy())
    out2 = np.zeros(8, dtype=np.float32)
    second.run[gpu_backend](out2)
    np.testing.assert_array_equal(out2, np.arange(8, dtype=np.float32)[::-1] * 3.0)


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
        fill_v[(1, 4)](out, other.factor)

    with pytest.raises(SyntaxError, match="cannot evaluate"):
        pipeline._plan_for((np.zeros(4, np.float32),))


def test_a_receiver_nodes_oracle_runs_serially(gpu_backend, monkeypatch):
    """`h.run["python"]` on a method graph runs the interpreter, never the device.

    The body spells `self.<kernel>` -- an attribute read on the receiver
    parameter -- and the real instance answers with the bound device form, so
    the oracle's launch went through the instance, probed for a device and
    ran on it: the same run the oracle is the serial reference FOR, and on a
    machine without a graph device a refusal (G-20). The oracle's receiver is
    now a proxy whose kernel attributes are the kernels' `["python"]`
    brackets, so the recorded `_invoke` backends name python only.
    """
    if gpu_backend not in ("cuda", "hip", "opencl"):
        pytest.skip("the oracle is checked against the device it must differ from")

    class Scaler:
        def __init__(self) -> None:
            self.factor = 2.0

        @kernel
        def scale(self, x, out):
            for i in range(out.shape[0]):
                out[i] = self.factor * x[i]

        @graph
        def run(self, x, out):
            self.scale[(1, 4)](x, out)

    from pygpgpu.kernel.decorator import PyKernel

    seen: list = []
    original = PyKernel._invoke

    def recording(self, instance, args, backend_sel, device_sel, *rest, **kwargs):
        seen.append(backend_sel)
        return original(self, instance, args, backend_sel, device_sel, *rest, **kwargs)

    monkeypatch.setattr(PyKernel, "_invoke", recording)

    h: Scaler = Scaler()
    x = np.arange(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    h.run["python"](x, out)
    assert seen == ["python"], (
        f"the oracle invoked a non-python backend: {seen}")
    np.testing.assert_array_equal(out, x * 2.0)

    # The device path answers the same numbers (its node kernels launch
    # through the executor's own handles, not through `_invoke`, so `seen`
    # says nothing about this call).
    device_out = np.zeros(4, dtype=np.float32)
    h.run[gpu_backend](x, device_out)
    np.testing.assert_array_equal(device_out, x * 2.0)
