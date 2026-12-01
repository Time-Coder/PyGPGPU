"""The @graph core: the walk refuses or records, statement by statement.

The plan is static per graph -- which kernel each node launches, which graph
parameter feeds each argument, and which edges the body declared -- so every
shape below is asserted without a device, through the plan the builder walks
out of the source.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel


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


def _plan(graph_obj, *values):
    """The plan a graph builds for one call's values (built on the first call)."""
    return graph_obj._plan_for(tuple(values))


# ---------------------------------------------------------------------------
# the plan shapes the three spellings build
# ---------------------------------------------------------------------------


def test_bare_calls_chain():
    @graph
    def pipeline(x, out):
        fill[(4,)](out)
        copy[(4,)](x, out)

    plan = _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))
    assert [node.name for node in plan.nodes] == ["fill", "copy"]
    assert plan.nodes[0].parents == set()
    assert plan.nodes[1].parents == {0}
    assert plan.nodes[0].work_sizes == (4,)


def test_launch_limbs_are_free_until_declared():
    @graph
    def pipeline(out, tmp):
        fa = fill.launch(out)
        fb = fill.launch(tmp)
        with fa, fb:
            pass

    plan = _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))
    assert plan.nodes[0].parents == set()
    assert plan.nodes[1].parents == set()


def test_diamond_with_scoped_joins():
    @graph
    def pipeline(x, out, t1, t2):
        fa = copy.launch(x, t1)
        with fa:
            fb = copy.launch(t1, t2)
        with fa:
            fc = copy.launch(t1, out)
        with fb, fc:
            fd = combine.launch(t2, out, out)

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
        fa = copy.launch(x, tmp)
        fa.wait()
        copy[(4,)](tmp, out)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))
    assert plan.nodes[1].parents == {0}


def test_result_statement_declares_the_same_edge():
    @graph
    def pipeline(x, out, tmp):
        fa = copy.launch(x, tmp)
        fa.result()
        copy[(4,)](tmp, out)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))
    assert plan.nodes[1].parents == {0}


def test_literal_for_unrolls():
    @graph
    def pipeline(out):
        for _ in range(3):
            fill[(4,)](out)

    plan = _plan(pipeline, np.zeros(4, np.float32))
    assert [node.name for node in plan.nodes] == ["fill", "fill#2", "fill#3"]
    assert plan.nodes[1].parents == {0}
    assert plan.nodes[2].parents == {1}


def test_arguments_map_to_graph_parameters():
    @graph
    def pipeline(a, b, out):
        combine(a, b, out)

    plan = _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32),
                 np.zeros(4, np.float32))
    assert plan.nodes[0].arg_params == {"a": 0, "b": 1, "out": 2}
    assert plan.nodes[0].token is None


def test_tokens_carry_their_names():
    @graph
    def pipeline(x, out, tmp):
        first = copy.launch(x, tmp)
        first.wait()
        copy[(4,)](tmp, out)

    plan = _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))
    assert plan.nodes[0].token == "first"
    assert plan.nodes[1].token is None


# ---------------------------------------------------------------------------
# the refusal vocabulary
# ---------------------------------------------------------------------------


def test_a_branch_is_refused():
    @graph
    def pipeline(x, out, flag):
        if flag:
            fill[(4,)](out)
        copy[(4,)](x, out)

    with pytest.raises(SyntaxError, match="cannot branch"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32),
              np.float32(1.0))


def test_a_runtime_loop_is_refused():
    @graph
    def pipeline(out, n):
        while n > 0:
            n = n - 1
        fill[(4,)](out)

    with pytest.raises(SyntaxError, match="runtime condition"):
        _plan(pipeline, np.zeros(4, np.float32), np.int32(3))


def test_a_return_is_refused():
    @graph
    def pipeline(x, out):
        copy[(4,)](x, out)
        return out

    with pytest.raises(SyntaxError, match="returns nothing"):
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
        combine(out, out + out, out)

    with pytest.raises(SyntaxError, match="named directly"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_unknown_names_are_refused():
    @graph
    def pipeline(out):
        combine(mystery, out, out)  # ty: ignore[unresolved-reference]

    with pytest.raises(SyntaxError, match="is not a parameter of this graph"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_backend_bracket_inside_the_body_is_refused():
    @graph
    def pipeline(x, out):
        copy["cuda"](x, out)

    with pytest.raises(SyntaxError, match="cannot select a backend"):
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
        fa = copy.launch(x, tmp)
        with fa as t:
            copy[(4,)](tmp, out)

    with pytest.raises(SyntaxError, match="binds nothing"):
        _plan(pipeline, *(np.zeros(4, np.float32) for _ in range(3)))


def test_entering_a_kernel_name_is_refused():
    @graph
    def pipeline(x, out):
        with copy:  # ty: ignore[invalid-context-manager]
            fill[(4,)](out)

    with pytest.raises(SyntaxError, match="is not a launch token"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))


def test_waiting_an_unbound_token_is_refused():
    @graph
    def pipeline(x, out):
        copy[(4,)](x, out)
        fa.wait()  # ty: ignore[unresolved-reference]

    with pytest.raises(SyntaxError, match="is not a launch token"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))


def test_waiting_with_arguments_is_refused():
    @graph
    def pipeline(x, out, tmp):
        fa = copy.launch(x, tmp)
        fa.wait(1.0)
        copy[(4,)](tmp, out)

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
        fill[(4,)](out)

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
        child[(4,)](x, tmp)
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
            fill[(4,)](out)

    with pytest.raises(SyntaxError, match="shadows the graph parameter"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_graph_takes_no_work_size_bracket():
    @graph
    def pipeline(out):
        fill[(4,)](out)

    with pytest.raises(ValueError, match="no work size of its own"):
        pipeline[(4, 256)]


def test_metal_selector_is_refused():
    @graph
    def pipeline(out):
        fill[(4,)](out)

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
        defaulted[(4,)](out)

    with pytest.raises(SyntaxError, match="array default"):
        _plan(pipeline, np.zeros(4, np.float32))


def test_a_double_binding_is_refused():
    @graph
    def pipeline(a, out):
        combine(a, out, a=a, out=out)

    with pytest.raises(SyntaxError, match="binds 'a' twice"):
        _plan(pipeline, np.zeros(4, np.float32), np.zeros(4, np.float32))
