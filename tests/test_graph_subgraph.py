# Section 8.4's decided contract, pinned end to end: a graph may call another
# graph, and the callee is a SUBGRAPH -- a reusable DAG fragment, inlined at
# plan build.
#
# The shape an expansion takes (all asserted on the plan):
#   - the callee's nodes are spliced into the parent's plan, node names
#     prefixed with the call site's own deduplicated name (`inner.fill`),
#   - argument sources remap onto the parent's scope (a parent parameter
#     keeps its index across the boundary),
#   - internal edges are preserved; the block joins the parent's spine (a
#     bare call) or becomes one limb (`fa = sub.launch(...)`, whose wait
#     connects EVERY node of the block),
#   - the audit sees the subgraph's writes as the parent's own: two call
#     sites of one subgraph writing one output array refuse with the same
#     message a parent-level pair refuses with.
#
# The refusals that keep the boundary honest: a work-size bracket on a graph
# callee, a method graph as callee, a value-returning subgraph, a runtime
# conditional inside the subgraph, and recursion/cycles (self, and A -> B ->
# A). The oracle runs the subgraph through its own serial form, so a body
# selector on a subgraph call cannot re-decide the backend the oracle runs
# on -- the device answers the oracle's numbers on every backend.
from __future__ import annotations


import numpy as np
import pytest

from pygpgpu import graph, kernel
from pygpgpu.graph.callees import GraphBodySelectorWarning
from _helpers.test_graph_defects_helpers import _device


@kernel
def fill(out):
    for i in range(out.shape[0]):
        out[i] = 1.0


@kernel
def add(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + 1.0


@kernel
def scale(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] * 2.0


# ---------------------------------------------------------------------------
# 1. The splice: nodes, names, argument sources, internal edges
# ---------------------------------------------------------------------------


@graph
def inner(x, out):
    fill(x)
    add(x, out)


@graph
def outer(x, out):
    inner(x, out)


def test_a_subgraph_call_splices_its_nodes_into_the_parent_plan():
    """`inner(x, out)` records the callee's own nodes, prefixed and remapped."""
    @graph
    def outer(x, out):
        inner(x, out)

    plan = outer._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))
    assert [node.name for node in plan.nodes] == ["inner.fill", "inner.add"]
    # The argument sources remap onto the parent's scope: both of the
    # callee's parameters were the parent's `x`/`out` by position.
    assert plan.nodes[0].arg_params == {"out": 0}
    assert plan.nodes[1].arg_params == {"a": 0, "out": 1}
    # The internal edge survived the splice: the callee's own fill -> add
    # ordering is the splice's `inner.add` parent.
    assert plan.nodes[1].parents == {0}


def test_a_subgraph_calls_two_call_sites_prefix_and_dedupe():
    """A second call site of the same subgraph carries `#2` and its own edges."""
    @graph
    def outer(x, out):
        inner(x, out)
        inner(x, out)  # the spine orders the two blocks

    plan = outer._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))
    assert [node.name for node in plan.nodes] == ["inner.fill", "inner.add",
                                                  "inner#2.fill", "inner#2.add"]
    assert plan.nodes[2].parents == {1}
    assert plan.nodes[3].parents == {2}


def test_a_subgraph_with_a_creation_adopts_the_buffer():
    """`tmp = np.zeros(...)` inside the callee becomes the plan's own buffer."""
    @graph
    def created_sub(x, out):
        tmp = np.zeros(4, dtype=np.float32)
        fill(tmp)
        add(tmp, out)

    @graph
    def outer(x, out):
        created_sub(x, out)

    plan = outer._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))
    assert [created.name for created in plan.created] == ["created_sub.tmp"]
    assert plan.nodes[0].arg_created == {"out": "created_sub.tmp"}
    assert plan.nodes[1].arg_created == {"a": "created_sub.tmp"}


def test_a_subgraph_with_a_constant_argument_snapshots_and_re_reads():
    """A call-site constant travels into the spliced nodes' consts table."""
    SCALE: float = 3.0

    @kernel
    def scale_by(out, factor):
        for i in range(out.shape[0]):
            out[i] = factor

    @graph
    def const_sub(out, weight):
        scale_by(out, weight)

    @graph
    def outer(out):
        const_sub(out, SCALE)

    plan = outer._plan_for((np.zeros(4, np.float32),))
    # The constant is the parent's own fact: the spliced node reads the
    # value from the parent's call-site snapshot, and its per-call re-read
    # folds the parent's own expression (the folder travels with the node).
    assert plan.nodes[0].arg_consts == {"factor": 3.0}
    assert "factor" in plan.nodes[0].const_exprs


# ---------------------------------------------------------------------------
# 2. The answers: the device computes the oracle's numbers, on every backend
# ---------------------------------------------------------------------------


def test_a_subgraph_call_answers_the_oracle_on_the_device(gpu_backend):
    """The spliced plan launches and reads back exactly what python computes."""
    backend: str = _device(gpu_backend)
    x: np.ndarray = np.zeros(4, np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    outer[backend](x, out)
    # fill(x) then add(x, out): x became 1.0, out became 2.0.
    assert np.array_equal(x, np.ones(4, np.float32))
    assert np.array_equal(out, np.full(4, 2.0, np.float32))


def test_the_oracle_stays_the_reference():
    """`outer["python"](...)` runs the callee serially through its own form."""
    x: np.ndarray = np.zeros(4, np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    outer["python"](x, out)
    assert np.array_equal(x, np.ones(4, np.float32))
    assert np.array_equal(out, np.full(4, 2.0, np.float32))


def test_a_subgraph_with_a_creation_answers_the_oracle_on_the_device(gpu_backend):
    """A callee creation's buffer is allocated and filled exactly once."""
    @graph
    def created_sub(x, out):
        tmp = np.zeros(4, dtype=np.float32)
        fill(tmp)
        add(tmp, out)

    @graph
    def outer_created(x, out):
        created_sub(x, out)

    backend: str = _device(gpu_backend)
    out: np.ndarray = np.zeros(4, np.float32)
    x: np.ndarray = np.zeros(4, np.float32)
    outer_created[backend](x, out)
    assert np.array_equal(out, np.full(4, 2.0, np.float32))
    assert np.array_equal(x, np.zeros(4, np.float32))  # untouched by the callee


def test_two_call_sites_of_one_subgraph_answer_the_oracle(gpu_backend):
    """Two splices of one callee, ordered by the spine, compute twice."""
    @graph
    def outer(x, out):
        inner(x, out)
        inner(x, out)

    backend: str = _device(gpu_backend)
    x: np.ndarray = np.zeros(4, np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    outer[backend](x, out)
    # fill + add twice, plus the second block's add reading x after the
    # first block left it at 1.0: out is 2.0 after both (add overwrites).
    assert np.array_equal(out, np.full(4, 2.0, np.float32))
    assert np.array_equal(x, np.ones(4, np.float32))


def test_a_constant_argument_answers_the_oracle(gpu_backend):
    """A call-site constant reaches the device exactly as python folds it."""
    @kernel
    def scale_by(out, factor):
        for i in range(out.shape[0]):
            out[i] = factor

    @graph
    def const_sub(out, weight):
        scale_by(out, weight)

    @graph
    def outer_const(out):
        const_sub(out, 3.0)

    backend: str = _device(gpu_backend)
    out: np.ndarray = np.zeros(4, np.float32)
    outer_const[backend](out)
    assert np.array_equal(out, np.full(4, 3.0, np.float32))


# ---------------------------------------------------------------------------
# 3. Tokens: a subgraph limb is a BLOCK, and a wait connects every node
# ---------------------------------------------------------------------------


def test_a_token_covers_the_whole_block():
    """`fa.wait()` after `fa = sub.launch(...)` edges EVERY spliced node."""
    @graph
    def outer_limb(x, out):
        fa = inner.launch(x, out)
        fa.wait()
        scale(out, out)

    plan = outer_limb._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))
    assert [node.name for node in plan.nodes] == ["inner.fill", "inner.add",
                                                  "scale"]
    # The wait is a persistent join over the whole block: the node after it
    # depends on the block (both spliced nodes, through the block's own
    # internal edge). `plan.reduce()` has trimmed the direct 0 -> 2 edge the
    # internal 0 -> 1 -> 2 path already implies -- the reachability is the
    # same either way, which is what the reduction guarantees.
    assert plan.nodes[2].parents == {1}
    # The block's own reachability: node 0 reaches both its block mate and
    # the node the wait ordered behind it.
    assert plan.descendants(0) == {1, 2}


def test_a_with_scope_covers_the_whole_block():
    """`with fa:` scopes the join to the block's nodes."""
    @graph
    def outer_scope(x, out):
        fa = inner.launch(x, out)
        with fa:
            scale(out, out)

    plan = outer_scope._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))
    # The scoped join, after `reduce()` trimmed the direct 0 -> 2 edge the
    # internal path implies (the reachability is the same either way).
    assert plan.nodes[2].parents == {1}


def test_a_bare_subgraph_call_joins_the_spine():
    """A bare call's exits join the persistent set: the body order is honored."""
    @graph
    def outer_spine(x, out):
        inner(x, out)
        scale(out, out)

    plan = outer_spine._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))
    # The spine order, after `reduce()` trimmed the implied direct edge.
    assert plan.nodes[2].parents == {1}


# ---------------------------------------------------------------------------
# 4. The audit sees through the boundary
# ---------------------------------------------------------------------------


def test_two_subgraph_writes_of_one_array_refuse():
    """Two free-limb call sites writing one output array refuse (no declared order)."""
    @graph
    def writer(x, out):
        fill(out)

    @graph
    def outer_race(x, out):
        fa = writer.launch(x, out)
        fb = writer.launch(x, out)  # both limbs write `out`, no `fa.wait()`

    with pytest.raises(SyntaxError,
                       match="declares no dependence ordering them"):
        outer_race._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))


def test_a_subgraph_write_read_by_the_parent_refuses_without_order():
    """A free-limb subgraph writing an array the parent's own node reads refuses."""
    @graph
    def writer(x, out):
        fill(out)

    @graph
    def outer_race(x, out):
        fa = writer.launch(x, out)
        scale(out, out)  # reads what the limb writes, no `fa.wait()`

    with pytest.raises(SyntaxError, match="no dependence ordering them"):
        outer_race._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))


# ---------------------------------------------------------------------------
# 5. The refusals that keep the boundary honest
# ---------------------------------------------------------------------------


def test_a_work_size_bracket_on_a_subgraph_refuses():
    """A graph has no work size of its own: the brackets belong to its body."""
    @graph
    def outer_ws(x, out):
        inner[(1, 4)](x, out)

    with pytest.raises(SyntaxError, match="no work size of its own"):
        outer_ws._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))


def test_a_selector_on_a_subgraph_warns_and_is_ignored():
    """`inner["cuda"](x, out)`: the device is the top-level call's decision."""
    @graph
    def outer_sel(x, out):
        inner["cuda"](x, out)

    x: np.ndarray = np.zeros(4, np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    with pytest.warns(GraphBodySelectorWarning, match="'cuda'"):
        outer_sel._plan_for((x, out))
    assert [node.name for node in outer_sel._plan.nodes] == ["inner.fill",
                                                             "inner.add"]


def test_a_method_graph_callee_refuses():
    """The receiver flow does not cross a subgraph boundary."""
    class Holder:
        @kernel
        def k(self, out):
            for i in range(out.shape[0]):
                out[i] = 5.0

        @graph
        def meth(self, out):
            self.k(out)

    holder_meth: object = Holder.meth

    @graph
    def outer_meth(out):
        holder_meth(out)

    with pytest.raises(SyntaxError, match="receiver flow does not cross"):
        outer_meth._plan_for((np.zeros(4, np.float32),))


def test_a_value_returning_subgraph_refuses():
    """A subgraph's return has nowhere to go: the refusal says so."""
    @graph
    def returner(x, out):
        fill(out)
        return out

    @graph
    def outer_ret(x, out):
        returner(x, out)

    with pytest.raises(SyntaxError, match="returns a value"):
        outer_ret._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))


def test_a_conditional_inside_the_subgraph_refuses():
    """A runtime conditional cannot be inlined yet: one expansion level."""
    @graph
    def cond_sub(flag, out):
        if flag:
            fill(out)
        else:
            add(out, out)

    @graph
    def outer_cond(flag, out):
        cond_sub(flag, out)

    with pytest.raises(SyntaxError, match="conditional cannot be inlined"):
        outer_cond._plan_for((True, np.zeros(4, np.float32)))


def test_a_conditional_in_the_parent_still_builds():
    """The refusal is about the SUBPLAN, not the parent's own branches."""
    @graph
    def parent_cond(flag, out):
        if flag:
            fill(out)
        else:
            add(out, out)

    plan = parent_cond._plan_for((True, np.zeros(4, np.float32)))
    assert len(plan.nodes) == 1  # the conditional node


def test_a_self_recursive_subgraph_refuses():
    """A graph calling itself would recurse at build."""
    @graph
    def outer_rec(x, out):
        outer_rec(x, out)

    with pytest.raises(SyntaxError, match="recurse at build"):
        outer_rec._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))


def test_a_mutual_recursion_refuses():
    """A -> B -> A closes the cycle wherever the build reaches it."""
    @graph
    def ping(x, out):
        pong(x, out)

    @graph
    def pong(x, out):
        ping(x, out)

    with pytest.raises(SyntaxError, match="recurse at build"):
        ping._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))


# ---------------------------------------------------------------------------
# 6. The oracle's own defences
# ---------------------------------------------------------------------------


def test_the_oracle_absorbs_a_selector_on_a_subgraph():
    """`inner["cuda"](x, out)` in an oracle body: warned, ignored, still serial."""
    @graph
    def outer_oracle(x, out):
        inner["cuda"](x, out)

    x: np.ndarray = np.zeros(4, np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    with pytest.warns(GraphBodySelectorWarning, match="oracle"):
        outer_oracle["python"](x, out)
    assert np.array_equal(x, np.ones(4, np.float32))
    assert np.array_equal(out, np.full(4, 2.0, np.float32))


def test_the_oracle_refuses_a_work_size_on_a_subgraph():
    """The oracle must agree with the build's refusal, not run past it."""
    @graph
    def outer_oracle_ws(x, out):
        inner[(1, 4)](x, out)

    with pytest.raises(SyntaxError, match="no work size of its own"):
        outer_oracle_ws["python"](np.zeros(4, np.float32),
                                  np.zeros(4, np.float32))


def test_a_subgraph_limb_token_is_a_real_future_on_the_oracle():
    """`fa = sub.launch(...)` then `fa.wait()`: the waits are real joins."""
    @graph
    def outer_oracle_limb(x, out):
        fa = inner.launch(x, out)
        fa.wait()
        scale(out, out)

    x: np.ndarray = np.zeros(4, np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    outer_oracle_limb["python"](x, out)
    assert np.array_equal(out, np.full(4, 4.0, np.float32))
