"""The @graph core: the walk refuses or records, statement by statement.

The plan is static per graph -- which kernel each node launches, which graph
parameter feeds each argument, and which edges the body declared -- so every
shape below is asserted without a device, through the plan the builder walks
out of the source. The build-time folding shapes (literal `if`, scalar call
arguments) live in `test_graph_folding.py`.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel
from pygpgpu.graph.plan import GraphPlan
from pygpgpu.graph.callees import GraphBodySelectorWarning
from _helpers.test_graph_core_helpers import _plan


@kernel
def fill(out):
    for i in range(out.shape[0]):
        out[i] = 1.0


@kernel
def copy(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]


@kernel
def combine(a, b, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + b[i]


# ---------------------------------------------------------------------------
# the plan shapes the three spellings build
# ---------------------------------------------------------------------------


def test_bare_calls_chain():
    @graph
    def pipeline(x, out):
        fill[(1, 4)](out)
        copy[(1, 4)](x, out)

    plan = _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))
    assert [node.name for node in plan.nodes] == ["fill", "copy"]
    assert plan.nodes[0].parents == set()
    assert plan.nodes[1].parents == {0}
    assert plan.nodes[0].work_sizes == (1, 4)


def test_launch_limbs_are_free_until_declared():
    @graph
    def pipeline(out, tmp):
        fa = fill[(1, 4)].launch(out)
        fb = fill[(1, 4)].launch(tmp)
        with fa, fb:
            pass

    plan = _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))
    assert plan.nodes[0].parents == set()
    assert plan.nodes[1].parents == set()


def test_diamond_with_scoped_joins():
    @graph
    def pipeline(x, out, t1, t2):
        fa = copy[(1, 4)].launch(x, t1)
        with fa:
            fb = copy[(1, 4)].launch(t1, t2)
        with fa:
            fc = copy[(1, 4)].launch(t1, out)
        with fb, fc:
            fd = combine[(1, 4)].launch(t2, out, out)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(4)))
    assert [node.name for node in plan.nodes] == ["copy", "copy#2", "copy#3",
                                                  "combine"]
    assert plan.nodes[0].parents == set()
    assert plan.nodes[1].parents == {0}
    assert plan.nodes[2].parents == {0}
    assert plan.nodes[3].parents == {1, 2}


def test_statement_waits_are_persistent():
    @graph
    def pipeline(x, out, tmp):
        fa = copy[(1, 4)].launch(x, tmp)
        fa.wait()
        copy[(1, 4)](tmp, out)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))
    assert plan.nodes[1].parents == {0}


def test_result_statement_declares_the_same_edge():
    @graph
    def pipeline(x, out, tmp):
        fa = copy[(1, 4)].launch(x, tmp)
        fa.result()
        copy[(1, 4)](tmp, out)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))
    assert plan.nodes[1].parents == {0}


def test_literal_for_unrolls():
    @graph
    def pipeline(out):
        for _ in range(3):
            fill[(1, 4)](out)

    plan = _plan(pipeline, np.zeros(4, np.float32))
    assert [node.name for node in plan.nodes] == ["fill", "fill#2", "fill#3"]
    assert plan.nodes[1].parents == {0}
    assert plan.nodes[2].parents == {1}


def test_arguments_map_to_graph_parameters():
    @graph
    def pipeline(a, b, out):
        combine[(1, 4)](a, b, out)

    plan = _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32),
                 np.zeros(4, np.float32))
    assert plan.nodes[0].arg_params == {"a": 0, "b": 1, "out": 2}
    assert plan.nodes[0].token is None


def test_tokens_carry_their_names():
    @graph
    def pipeline(x, out, tmp):
        first = copy[(1, 4)].launch(x, tmp)
        first.wait()
        copy[(1, 4)](tmp, out)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))
    assert plan.nodes[0].token == "first"
    assert plan.nodes[1].token is None


# ---------------------------------------------------------------------------
# the refusal vocabulary
# ---------------------------------------------------------------------------


def test_a_runtime_loop_is_refused():
    @graph
    def pipeline(out, n):
        while n > 0:
            n = n - 1
        fill[(1, 4)](out)

    with pytest.raises(SyntaxError, match="runtime condition"):
        _plan(pipeline, np.zeros(4, np.float32), np.int32(3))


def test_a_return_names_its_parameters():
    """A body `return` records the graph parameters it hands back.

    The values ARE the caller's own objects -- an array graph parameter is
    written in place by the launches -- so the plan carries the NAMES, the
    walk stops at the statement (statements after it are unreachable
    python), and a tuple return keeps the tuple spelling.
    """
    @graph
    def pipeline(x, out):
        copy[(1, 4)](x, out)
        return out

    plan: GraphPlan = _plan(pipeline, np.zeros(4, np.float32),
                            np.zeros(4, np.float32))
    assert plan.returned_params == ["out"]
    assert plan.return_is_tuple is False
    assert [node.name for node in plan.nodes] == ["copy"]

    @graph
    def two(x, a, b):
        copy[(1, 4)](x, a)
        copy[(1, 4)](a, b)
        return a, b

    plan: GraphPlan = _plan(two, np.zeros(4, np.float32),
                            np.zeros(4, np.float32), np.zeros(4, np.float32))
    assert plan.returned_params == ["a", "b"]
    assert plan.return_is_tuple is True


def test_a_return_stops_the_walk():
    """Statements after a body `return` are unreachable python: no plan node.

    The device plan must not launch work the python oracle would never run,
    so the walk stops at the return -- the nodes after it do not exist.
    """
    @graph
    def pipeline(x, out):
        copy[(1, 4)](x, out)
        return out
        fill[(1, 4)](out)

    plan: GraphPlan = _plan(pipeline, np.zeros(4, np.float32),
                            np.zeros(4, np.float32))
    assert [node.name for node in plan.nodes] == ["copy"]

    @graph
    def bare(x, out):
        copy[(1, 4)](x, out)
        return

    plan: GraphPlan = _plan(bare, np.zeros(4, np.float32),
                            np.zeros(4, np.float32))
    assert plan.returned_params == []

    @graph
    def bare_none(x, out):
        copy[(1, 4)](x, out)
        return None

    plan: GraphPlan = _plan(bare_none, np.zeros(4, np.float32),
                            np.zeros(4, np.float32))
    assert plan.returned_params == []


def test_a_computed_return_is_refused():
    """A return of a computed expression has no plan fact to travel in."""

    @graph
    def pipeline(x):
        copy[(1, 4)](x, x)
        return x + 1

    with pytest.raises(SyntaxError, match="names the graph parameters"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_return_of_an_unknown_name_is_refused():

    @graph
    def pipeline(x, out):
        copy[(1, 4)](x, out)
        return mystery  # ty: ignore[unresolved-reference]

    with pytest.raises(SyntaxError, match="is not a parameter of this graph"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))


def test_only_a_launch_may_be_assigned():
    @graph
    def pipeline(x, out):
        token = copy(x, out)
        token.wait()

    with pytest.raises(SyntaxError, match="only `name = kernel.launch"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))


def test_arguments_must_be_graph_parameters():
    @graph
    def pipeline(out):
        combine[(1, 4)](out, out + out, out)

    with pytest.raises(SyntaxError, match="named directly"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_unknown_names_are_refused():
    @graph
    def pipeline(out):
        combine[(1, 4)](mystery, out, out)  # ty: ignore[unresolved-reference]

    with pytest.raises(SyntaxError, match="is not a parameter of this graph"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_backend_bracket_inside_the_body_warns_and_ignores():
    """A body selector is not a refusal: it is ignored with a warning (8.3).

    The device is the top-level call's decision (`pipeline['cuda'](...)`);
    the node the body recorded is the same one a bracket-less call records.
    """
    @graph
    def pipeline(x, out):
        copy["cuda"](x, out)

    with pytest.warns(GraphBodySelectorWarning, match="'cuda'"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))


def test_an_unknown_method_is_refused():
    @graph
    def pipeline(x, out):
        copy.foo(x, out)

    with pytest.raises(SyntaxError, match="is not a launch"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))


def test_a_with_binding_is_refused():
    @graph
    def pipeline(x, out, tmp):
        fa = copy[(1, 4)].launch(x, tmp)
        with fa as t:
            copy[(1, 4)](tmp, out)

    with pytest.raises(SyntaxError, match="binds nothing"):
        _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))


def test_entering_a_kernel_name_is_refused():
    @graph
    def pipeline(x, out):
        with copy:  # ty: ignore[invalid-context-manager]
            fill[(1, 4)](out)

    with pytest.raises(SyntaxError, match="is not a launch token"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))


def test_waiting_an_unbound_token_is_refused():
    @graph
    def pipeline(x, out):
        copy[(1, 4)](x, out)
        fa.wait()  # ty: ignore[unresolved-reference]

    with pytest.raises(SyntaxError, match="is not a launch token"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))


def test_waiting_with_arguments_is_refused():
    @graph
    def pipeline(x, out, tmp):
        fa = copy[(1, 4)].launch(x, tmp)
        fa.wait(1.0)
        copy[(1, 4)](tmp, out)

    with pytest.raises(SyntaxError, match="take no arguments"):
        _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))


def test_an_unknown_kernel_is_refused():
    @graph
    def pipeline(out):
        not_a_kernel(out)  # ty: ignore[unresolved-reference]

    with pytest.raises(SyntaxError, match="is not defined"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_non_kernel_call_is_refused():
    def helper(a, out):
        out[:] = a[:]

    @graph
    def pipeline(x, out):
        helper(x, out)

    with pytest.raises(SyntaxError, match="is not a @kernel function"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))


def test_a_value_returning_kernel_is_refused():
    @kernel
    def answering(x):
        return x[0]

    @graph
    def pipeline(x, out):
        answering(x)
        fill[(1, 4)](out)

    with pytest.raises(SyntaxError, match="claim-word read-back"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))


def test_a_multipass_kernel_is_refused():
    @kernel
    def twice(out):
        for i in range(out.shape[0]):
            out[i] = 1.0
        for i in range(out.shape[0]):
            out[i] = out[i] + 1.0

    @graph
    def pipeline(out):
        twice(out)

    with pytest.raises(SyntaxError, match="dispatch loops"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_nested_launch_kernel_is_refused():
    @kernel
    def child(x, out):
        for i in range(out.shape[0]):
            out[i] = x[i]

    @kernel
    def parent(x, out, tmp):
        child[(1, 4)](x, tmp)
        for i in range(out.shape[0]):
            out[i] = tmp[i]

    @graph
    def pipeline(x, out, tmp):
        parent(x, out, tmp)

    with pytest.raises(SyntaxError, match="dynamic parallelism"):
        _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))


def test_a_method_kernel_is_refused():
    class Holder:
        @kernel
        def member(self, out):
            for i in range(out.shape[0]):
                out[i] = 1.0

    method_kernel = Holder.member

    @graph
    def pipeline(out):
        method_kernel(out)

    with pytest.raises(SyntaxError, match="method kernel"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_an_empty_body_is_refused():
    @graph
    def pipeline(out):
        pass

    with pytest.raises(SyntaxError, match="launches no kernel"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_token_may_not_shadow_a_parameter():
    @graph
    def pipeline(x, out, tmp):
        x = copy.launch(x, tmp)

    with pytest.raises(SyntaxError, match="must not shadow"):
        _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))


def test_a_loop_name_may_not_shadow_a_parameter():
    @graph
    def pipeline(out):
        for out in range(2):
            fill[(1, 4)](out)

    with pytest.raises(SyntaxError, match="shadows the graph parameter"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_graph_takes_no_work_size_bracket():
    @graph
    def pipeline(out):
        fill[(1, 4)](out)

    with pytest.raises(ValueError, match="no work size of its own"):
        pipeline[(4, 256)]


def test_metal_selector_is_refused():
    @graph
    def pipeline(out):
        fill[(1, 4)](out)

    with pytest.raises(ValueError, match="no graph API"):
        pipeline["metal"]


def test_an_array_default_is_refused():
    DEFAULT = np.zeros(4, np.float32)

    @kernel
    def defaulted(out, buf=DEFAULT):
        for i in range(out.shape[0]):
            buf[i] = out[i]

    @graph
    def pipeline(out):
        defaulted[(1, 4)](out)

    with pytest.raises(SyntaxError, match="array default"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_double_binding_is_refused():
    @graph
    def pipeline(a, out):
        combine[(1, 4)](a, out, a=a, out=out)  # ty: ignore[parameter-already-assigned]

    with pytest.raises(SyntaxError, match="binds 'a' twice"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))
