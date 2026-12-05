"""The dataflow audit: a graph whose declared edges miss an order its arrays
require is refused at build, naming both nodes and the array; extra edges are
always allowed. Every case here runs on the plan alone -- no device involved.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel


@kernel
def writer(out):
    for i in range(out.shape[0]):
        out[i] = 1.0


@kernel
def reader(inp, out):
    for i in range(out.shape[0]):
        out[i] = inp[i]


@kernel
def fill_value(out, v):
    for i in range(out.shape[0]):
        out[i] = v


@kernel
def helper_user(buf, out):
    """Hands its array to a device helper: the escape rule marks it written."""
    for i in range(out.shape[0]):
        out[i] = _scale(buf[i])


def _scale(v):
    return v * 2.0


def _plan(graph_obj, *values):
    return graph_obj._plan_for(tuple(values))


def test_a_missing_edge_is_refused_with_the_fix():
    @graph
    def pipeline(tmp, out):
        fa = writer[(1, 4)].launch(tmp)
        reader[(1, 4)](tmp, out)

    with pytest.raises(SyntaxError) as caught:
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))
    message: str = str(caught.value)
    assert "'writer' writes 'tmp'" in message
    assert "'reader'" in message
    assert "fa.wait()" in message


def test_a_writer_pair_without_order_is_refused():
    @graph
    def pipeline(out, tmp):
        writer[(1, 4)].launch(out)
        writer[(1, 4)].launch(out)

    with pytest.raises(SyntaxError) as caught:
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))
    assert "'writer' writes 'out'" in str(caught.value)


def test_an_earlier_reader_of_a_later_writer_asks_for_a_reorder():
    @graph
    def pipeline(tmp, out):
        reader[(1, 4)].launch(tmp, out)
        writer[(1, 4)].launch(tmp)

    with pytest.raises(SyntaxError) as caught:
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))
    assert "launch 'writer' first" in str(caught.value)


def test_two_readers_run_in_parallel():
    @graph
    def pipeline(x, out, t1):
        reader[(1, 4)].launch(x, out)
        reader[(1, 4)].launch(x, t1)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))
    assert plan.nodes[0].parents == set()
    assert plan.nodes[1].parents == set()


def test_a_scoped_join_passes_the_audit():
    @graph
    def pipeline(x, out, tmp):
        fa = writer[(1, 4)].launch(tmp)
        with fa:
            reader[(1, 4)](tmp, out)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))
    assert plan.nodes[1].parents == {0}


def test_a_scoped_edge_does_not_leak_past_the_block():
    @graph
    def pipeline(x, out, tmp, other):
        fa = writer[(1, 4)].launch(tmp)
        with fa:
            reader[(1, 4)](tmp, out)
        writer[(1, 4)].launch(other)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(4)))
    # The spine inside the scope self-waits PERSISTENTLY, so the launch after
    # the block inherits it (the spine never breaks); the scoped edge itself
    # does not leak -- the second writer touches `other`, which the first
    # never touches, and inherits no edge from node 0.
    assert plan.nodes[1].parents == {0}
    assert plan.nodes[2].parents == {1}


def test_redundant_edges_are_reduced():
    @graph
    def pipeline(x, out, t1, t2):
        fa = copy[(1, 4)].launch(x, t1)
        with fa:
            fb = reader[(1, 4)].launch(t1, t2)
        with fa:
            fc = reader[(1, 4)].launch(t1, out)
        with fa, fb, fc:
            fd = reader[(1, 4)].launch(t2, out)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(4)))
    # fa's direct edge to fd is implied by fa -> fb -> fd: reduced away.
    assert plan.nodes[3].parents == {1, 2}


@kernel
def copy(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]


def test_scalar_arguments_are_not_audited():
    @graph
    def pipeline(out, tmp, v):
        fill_value[(1, 4)].launch(out, v)
        fill_value[(1, 4)].launch(tmp, v)

    # The two nodes share only the SCALAR `v`: scalars cannot alias, so the
    # audit says nothing and both limbs stay free.
    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))
    assert plan.nodes[0].parents == set()
    assert plan.nodes[1].parents == set()


def test_the_escape_rule_marks_a_helper_argument_written():
    @graph
    def pipeline(buf, out, tmp):
        helper_user[(1, 4)].launch(buf, tmp)
        helper_user[(1, 4)].launch(buf, out)

    # helper_user hands `buf` to a call, so BOTH nodes count as writers of it;
    # without a declared order the audit refuses even though the helper only
    # reads -- conservatism, documented in the audit's module docstring.
    with pytest.raises(SyntaxError) as caught:
        _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))
    assert "declares no dependence" in str(caught.value)
