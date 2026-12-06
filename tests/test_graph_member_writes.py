"""A graph node may write a receiver member (section 8.1).

Members were READ-ONLY through a graph: a method kernel that wrote `self.x`,
`self.x += v` or `self.arr[i]` was refused at build, a kernel that wrote
through a member ARGUMENT was refused at the plan's first build, and the
executors never copied a member home. The decided contract relaxes it to the
plain `@kernel` call's: a member write reaches the caller's instance, and a
member a node writes joins the audit as a data flow -- every other node
touching it must be ordered against the writer by a declared edge, exactly
as an array graph parameter is.

Two facts the value semantics carry, both refused or flowing by the same
mechanisms:
- An ARRAY member travels in ONE graph-owned buffer per member NAME, so a
  member flow crosses kernels device-side and an ordered pair answers the
  python oracle's numbers exactly.
- A SCALAR member lives inside each kernel's own packed struct, so one
  kernel's write cannot reach another kernel's node: a scalar member a node
  writes refuses touchers of other kernels at build (the same divergence,
  refused rather than silently answered differently from the oracle).
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel

GRAPH_BACKENDS = ("cuda", "hip", "opencl")


def _skip_if_no_graph(backend):
    if backend not in GRAPH_BACKENDS:
        pytest.skip("a graph launches on cuda, hip or opencl")


# ---------------------------------------------------------------------------
# the write-back round: a written member reaches the caller's instance
# ---------------------------------------------------------------------------


class _Counter:
    def __init__(self) -> None:
        self.count = 0.0

    @kernel
    def bump(self, out):
        for i in range(out.shape[0]):
            self.count += 1.0
            out[i] = self.count

    @graph
    def run(self, out):
        self.bump[(1, 4)](out)


def test_a_scalar_member_write_reaches_the_instance(gpu_backend):
    """`self.count += v` through a graph node lands on the caller's instance.

    The plain `@kernel` call answers the same way (the write-back pairing);
    the graph's executors copy the receiver struct home after the launch and
    its read-back, and the next call's refresh packs the written value --
    the count accumulates across calls exactly as python's does. The count
    is the launch-wide accumulation: every work item's atomic add lands in
    the one packed struct, and the write-back brings the final value home.
    """
    _skip_if_no_graph(gpu_backend)
    h: _Counter = _Counter()
    out = np.zeros(4, dtype=np.float32)
    h.run[gpu_backend](out)
    assert h.count == 4.0
    h.run[gpu_backend](out)
    assert h.count == 8.0

    # The oracle agrees, from a fresh instance, with the same two calls.
    o: _Counter = _Counter()
    oracle_out = np.zeros(4, dtype=np.float32)
    o.run["python"](oracle_out)
    o.run["python"](oracle_out)
    assert o.count == h.count


class _Scatterer:
    def __init__(self) -> None:
        self.table = np.zeros(4, dtype=np.float32)

    @kernel
    def add(self, out):
        for i in range(out.shape[0]):
            self.table[i] = self.table[i] + 1.0

    @graph
    def run(self, out):
        self.add[(1, 4)](out)


def test_an_array_member_write_reaches_the_instance(gpu_backend):
    """`self.table[i] = ...` through a graph node writes the caller's array.

    The member buffer's bytes read straight back into the caller's ndarray
    after the launch; the refresh uploads the written bytes on the next
    call, so repeated calls accumulate like python's.
    """
    _skip_if_no_graph(gpu_backend)
    h: _Scatterer = _Scatterer()
    out = np.zeros(4, dtype=np.float32)
    h.run[gpu_backend](out)
    np.testing.assert_array_equal(h.table, np.ones(4, dtype=np.float32))
    h.run[gpu_backend](out)
    np.testing.assert_array_equal(h.table, np.full(4, 2.0, dtype=np.float32))

    # The oracle agrees.
    o: _Scatterer = _Scatterer()
    oracle_out = np.zeros(4, dtype=np.float32)
    o.run["python"](oracle_out)
    o.run["python"](oracle_out)
    np.testing.assert_array_equal(o.table, h.table)


@kernel
def _scatter_into(out, v):
    for i in range(out.shape[0]):
        v[i] = out[i] * 2.0


class _ArgHolder:
    def __init__(self) -> None:
        self.table = np.zeros(4, dtype=np.float32)

    @graph
    def run(self, out):
        _scatter_into[(1, 4)](out, self.table)


def test_a_member_argument_write_reaches_the_instance(gpu_backend):
    """A kernel writing through a member ARGUMENT reaches the caller's array.

    The member argument's graph-owned buffer is the one the write-back
    round reads home, so a write through it lands on the instance exactly
    as the plain `@kernel` call's does (the argument itself is the caller's
    array there; through a graph it is the buffer, copied home).
    """
    _skip_if_no_graph(gpu_backend)
    h: _ArgHolder = _ArgHolder()
    out = np.full(4, 3.0, dtype=np.float32)
    h.run[gpu_backend](out)
    np.testing.assert_array_equal(h.table, np.full(4, 6.0, dtype=np.float32))

    # The oracle agrees.
    o: _ArgHolder = _ArgHolder()
    oracle_out = np.full(4, 3.0, dtype=np.float32)
    o.run["python"](oracle_out)
    np.testing.assert_array_equal(o.table, h.table)


def test_a_nonblocking_graph_write_back_lands_by_the_result(gpu_backend):
    """`launch()` copies the members home when the future settles.

    The host half of the write-back runs in the completion callback, so by
    the time `.result()` returns the instance carries the written member --
    the same contract the read-back rounds give the caller's arrays.
    """
    _skip_if_no_graph(gpu_backend)
    h: _Counter = _Counter()
    out = np.zeros(4, dtype=np.float32)
    future = h.run[gpu_backend].launch(out)
    future.result()
    assert h.count == 4.0


# ---------------------------------------------------------------------------
# the member data flow in the audit
# ---------------------------------------------------------------------------


def test_two_unordered_writers_of_one_member_are_refused():
    """Two nodes writing one member refuse with no declared order between them.

    The member joins the audit as a data flow: the same refusal an array
    graph parameter carries, naming both nodes and the token spelling that
    fixes it. Each node writes its own array parameter, so the refusal the
    body triggers names the MEMBER, not the shared arrays.
    """

    class Two:
        def __init__(self) -> None:
            self.count = 0.0

        @kernel
        def bump(self, out):
            for i in range(out.shape[0]):
                self.count += 1.0

        @graph
        def run(self, out, other):
            fa = self.bump[(1, 4)].launch(out)
            fb = self.bump[(1, 4)].launch(other)

    with pytest.raises(SyntaxError, match="writes 'count'"):
        Two.run._plan_for((np.zeros(4, np.float32),
                           np.zeros(4, np.float32)), Two())


def test_ordered_same_kernel_nodes_answer_the_oracle(gpu_backend):
    """Two ordered nodes of one kernel share the packed struct: the oracle's numbers.

    The struct buffer is per KERNEL, so the second node reads the first's
    write through the same bytes -- ordered, the pair chains exactly as the
    python oracle's serial run does. The launch-wide accumulation is the
    count; every work item's atomic add lands in the one struct.
    """
    _skip_if_no_graph(gpu_backend)

    class Two:
        def __init__(self) -> None:
            self.count = 0.0

        @kernel
        def bump(self, out):
            for i in range(out.shape[0]):
                self.count += 1.0

        @graph
        def run(self, out):
            fa = self.bump[(1, 4)].launch(out)
            fa.wait()
            fb = self.bump[(1, 4)].launch(out)
            fb.wait()

    h: Two = Two()
    out = np.zeros(4, dtype=np.float32)
    h.run[gpu_backend](out)
    assert h.count == 8.0

    # The oracle agrees.
    o: Two = Two()
    oracle_out = np.zeros(4, dtype=np.float32)
    o.run["python"](oracle_out)
    assert o.count == h.count


def test_a_scalar_member_flow_across_kernels_is_refused():
    """A scalar member one kernel writes and another reads refuses at build.

    A scalar member travels inside each kernel's own packed struct: the
    reader would see the instance's pre-call value, not the write, while
    the oracle sees the write -- the divergence is refused, with the
    spellings that carry the product named.
    """

    class Cross:
        def __init__(self) -> None:
            self.count = 0.0

        @kernel
        def bump(self, out):
            for i in range(out.shape[0]):
                self.count += 1.0
                out[i] = self.count

        @kernel
        def read(self, out):
            for i in range(out.shape[0]):
                out[i] = self.count

        @graph
        def run(self, out):
            self.bump[(1, 4)](out)
            self.read[(1, 4)](out)

    with pytest.raises(SyntaxError, match="scalar receiver member 'count'"):
        Cross.run._plan_for((np.zeros(4, np.float32),), Cross())


def test_an_array_member_flow_across_kernels_flows(gpu_backend):
    """An array member one kernel writes and another reads: the oracle's numbers.

    One graph-owned buffer per member NAME, shared by both kernels: the
    reader sees the writer's bytes device-side, and the audit's ordering
    makes the pair deterministic.
    """
    _skip_if_no_graph(gpu_backend)

    class Arr:
        def __init__(self) -> None:
            self.table = np.zeros(4, dtype=np.float32)

        @kernel
        def writer(self, out):
            for i in range(out.shape[0]):
                self.table[i] = out[i] + 1.0

        @kernel
        def reader(self, out):
            for i in range(out.shape[0]):
                out[i] = self.table[i] * 10.0

        @graph
        def run(self, out):
            self.writer[(1, 4)](out)
            self.reader[(1, 4)](out)

    h: Arr = Arr()
    seed = np.full(4, 5.0, dtype=np.float32)
    h.run[gpu_backend](seed)
    np.testing.assert_array_equal(h.table, np.full(4, 6.0, dtype=np.float32))
    np.testing.assert_array_equal(seed, np.full(4, 60.0, dtype=np.float32))

    # The oracle agrees.
    o: Arr = Arr()
    oracle_out = np.full(4, 5.0, dtype=np.float32)
    o.run["python"](oracle_out)
    np.testing.assert_array_equal(o.table, h.table)
    np.testing.assert_array_equal(oracle_out, seed)


# ---------------------------------------------------------------------------
# the refusals the change does NOT relax
# ---------------------------------------------------------------------------


def test_the_body_member_store_still_refuses():
    """The graph body itself cannot assign a receiver member.

    The body's own statements are host work the plan cannot carry (they run
    once, not once per node); the node kernels' member writes are the
    spelling 8.1 opens.
    """

    class Body:
        def __init__(self) -> None:
            self.factor = 2.0

        @kernel
        def fill(self, out, v):
            for i in range(out.shape[0]):
                out[i] = v

        @graph
        def run(self, out):
            self.factor = 3.0
            self.fill[(1, 4)](out, self.factor)

    with pytest.raises(SyntaxError, match="cannot assign a receiver member"):
        Body.run._plan_for((np.zeros(4, np.float32),), Body())


def test_the_noncontiguous_member_array_refuses_the_write_back(gpu_backend):
    """A non-contiguous array member whose kernel writes it refuses at the launch.

    The write-back reads straight into the caller's memory -- a strided view
    has no single device-addressable window, the same refusal the graph's
    output arrays carry.
    """
    _skip_if_no_graph(gpu_backend)

    class Strided:
        def __init__(self) -> None:
            self.table = np.zeros(8, dtype=np.float32)[::2]

        @kernel
        def add(self, out):
            for i in range(out.shape[0]):
                self.table[i] = self.table[i] + 1.0

        @graph
        def run(self, out):
            self.add[(1, 4)](out)

    h: Strided = Strided()
    out = np.zeros(4, dtype=np.float32)
    with pytest.raises(ValueError, match="contiguous"):
        h.run[gpu_backend](out)
