"""The build-time folding a @graph body walks with: literal `if` and scalar args.

A plan is STATIC -- every fact it carries is one the build decided. The two
spelling families here are the branches (`if` over a literal or a module
constant folds; the untaken side never reaches the plan) and the call-site
arguments (a build-time scalar snapshots into the plan; an outer ARRAY and a
runtime expression are refused with the reason). Every shape below is
asserted without a device, through the plan the builder walks out of the
source.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel
from pygpgpu.graph.plan import GraphPlan

from _helpers.test_graph_core_helpers import _plan


@kernel
def fill(out):
    for i in range(out.shape[0]):
        out[i] = 1.0


@kernel
def copy(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]


# Module constants a body names: one condition flag, one scalar value, one
# array (the refusal probe's argument).
_CONSTANT_TRUE = True
_CONSTANT_SCALE = 3.5
_CONSTANT_ARRAY = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)


def test_a_branch_is_refused():
    @graph
    def pipeline(x, out, flag):
        if flag:
            fill[(4,)](out)
        copy[(4,)](x, out)

    with pytest.raises(SyntaxError, match="build-time-decidable"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32),
              np.float32(1.0))


def test_a_literal_branch_folds_at_build():
    """A decidable `if` records only the taken side -- the mirror of `for`.

    A literal folds; a module constant folds too, read once at build through
    the same lookup the kernel names go through. The untaken side never
    reaches the plan, so the plan stays static with no runtime cost.
    """
    @graph
    def takes_if(x, out):
        if True:
            fill[(4,)](out)
        else:
            copy[(4,)](x, out)

    plan: GraphPlan = _plan(takes_if, np.zeros(4, np.float32),
                            np.zeros(4, np.float32))
    assert [node.name for node in plan.nodes] == ["fill"]

    @graph
    def takes_else(x, out):
        if False:
            fill[(4,)](out)
        else:
            copy[(4,)](x, out)

    plan: GraphPlan = _plan(takes_else, np.zeros(4, np.float32),
                            np.zeros(4, np.float32))
    assert [node.name for node in plan.nodes] == ["copy"]

    @graph
    def not_form(x, out):
        if not False:
            fill[(4,)](out)

    plan: GraphPlan = _plan(not_form, np.zeros(4, np.float32),
                            np.zeros(4, np.float32))
    assert [node.name for node in plan.nodes] == ["fill"]

    @graph
    def compare_form(x, out):
        if 2 > 1:
            fill[(4,)](out)

    plan: GraphPlan = _plan(compare_form, np.zeros(4, np.float32),
                            np.zeros(4, np.float32))
    assert [node.name for node in plan.nodes] == ["fill"]

    @graph
    def constant_form(x, out):
        if _CONSTANT_TRUE:
            fill[(4,)](out)

    plan: GraphPlan = _plan(constant_form, np.zeros(4, np.float32),
                            np.zeros(4, np.float32))
    assert [node.name for node in plan.nodes] == ["fill"]


def test_a_literal_scalar_argument_snapshots_into_the_plan():
    """A build-time scalar argument is the plan's own fact, not a parameter.

    `fill[(4,)](out, 2.0)` freezes 2.0 with the plan the way the bracket
    freezes (4,): the executors fill the slot from the snapshot, and the
    value is neither a graph parameter nor a per-call value.
    """
    @kernel
    def with_value(out, v):
        for i in range(out.shape[0]):
            out[i] = v

    @graph
    def pipeline(out):
        with_value[(4,)](out, 2.0)

    plan: GraphPlan = _plan(pipeline, np.zeros(4, np.float32))
    assert plan.nodes[0].arg_consts == {"v": 2.0}
    assert plan.nodes[0].arg_params == {"out": 0}


def test_an_outer_scalar_argument_snapshots_into_the_plan():
    """A module constant the body names directly is a build-time scalar too."""

    @kernel
    def with_value(out, v):
        for i in range(out.shape[0]):
            out[i] = v

    @graph
    def pipeline(out):
        with_value[(4,)](out, _CONSTANT_SCALE)

    plan: GraphPlan = _plan(pipeline, np.zeros(4, np.float32))
    assert plan.nodes[0].arg_consts == {"v": 3.5}


def test_an_outer_array_argument_is_refused():
    """An outer ARRAY is a hidden data flow: pass it as a graph parameter."""

    @kernel
    def copy(a, out):
        for i in range(out.shape[0]):
            out[i] = a[i]

    @graph
    def pipeline(out):
        copy[(4,)](_CONSTANT_ARRAY, out)

    with pytest.raises(SyntaxError, match="outer-scope array"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_runtime_scalar_expression_argument_is_refused():
    """An expression over a parameter has no build-time answer."""

    @kernel
    def with_value(out, v):
        for i in range(out.shape[0]):
            out[i] = v

    @graph
    def pipeline(out, x):
        with_value[(4,)](out, x * 2)

    with pytest.raises(SyntaxError, match="cannot evaluate"):
        _plan(pipeline, np.zeros(4, np.float32), np.float32(1.0))
