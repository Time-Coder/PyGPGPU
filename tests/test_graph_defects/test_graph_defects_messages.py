"""G-13, G-15 and G-16: the creation's dtype slot, the refusal line and the
refusal causes.

`np.zeros`'s own reading of its positional arguments is the plan's reading:
the first positional is the shape, a second positional is the dtype slot
(`np.zeros(4, np.float32)` builds; `np.zeros(2, 2)` refuses -- the plan used
to answer with a (2, 2) buffer while numpy itself raised TypeError, the G-13
split). Refusals report the statement's FILE line (the parsed copy's lines
are relative to the function -- the G-15 small numbers). And each refusal
names its own cause, not a neighboring one (G-16).
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel
from _helpers.test_graph_defects_helpers import _build_raises, _device
from conftest import requires_backend


@kernel
def copy(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]


@kernel
def fill(out):
    for i in range(out.shape[0]):
        out[i] = 1.0


# ---------------------------------------------------------------------------
# G-13: the creation's positional dtype
# ---------------------------------------------------------------------------


def test_g13_a_second_positional_int_is_refused_as_the_dtype_it_is():
    """`np.zeros(2, 2)` refuses at build -- numpy reads the second as a dtype."""
    @graph
    def pipeline(out):
        tmp = np.zeros(2, 2)
        copy[(1, 2)](tmp, out)

    _build_raises(pipeline, np.zeros(2, np.float32),
                  match="dtype must be a numpy spelling")


def test_g13_a_positional_dtype_builds_and_runs(gpu_backend):
    """`np.zeros(4, np.float32)` is the spelling numpy itself accepts."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out):
        tmp = np.zeros(4, np.float32)
        fill[(1, 4)](tmp)
        copy[(1, 4)](tmp, out)

    out = np.zeros(4, np.float32)
    pipeline[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 1.0, dtype=np.float32))


def test_g13_a_double_dtype_spelling_is_refused():
    """A positional dtype and `dtype=` together refuse (one slot, two spells)."""
    @graph
    def pipeline(out):
        tmp = np.zeros(4, np.float32, dtype=np.float32)
        copy[(1, 4)](tmp, out)

    _build_raises(pipeline, np.zeros(4, np.float32),
                  match="spelled twice")


# ---------------------------------------------------------------------------
# G-15: the refusal line is the statement's own file line
# ---------------------------------------------------------------------------


def test_g15_the_refusal_names_the_statement_s_file_line():
    """A statement forty lines into the body reports its own file line."""
    module_line: int = None
    for index, text in enumerate(
            _this_file_lines(), 1):
        if text.strip() == "late = 1  # the offending statement":
            module_line = index
    assert module_line is not None, "the anchor statement moved"

    @graph
    def pipeline(out):
        fill[(1, 4)](out)
        # --- filler comments: the offending statement is far from the def ---
        # filler
        # filler
        # filler
        # filler
        # filler
        # filler
        # filler
        # filler
        late = 1  # the offending statement

    with pytest.raises(SyntaxError) as caught:
        pipeline._plan_for((np.zeros(4, np.float32),))
    assert caught.value.lineno == module_line


def _this_file_lines():
    import io
    import os
    return io.open(os.path.abspath(__file__), encoding="utf-8").readlines()


# ---------------------------------------------------------------------------
# G-19: the second bracket on a selected graph names its own cause
# ---------------------------------------------------------------------------


def test_g19_a_second_bracket_names_its_own_cause():
    """`pipeline['cuda'][(4,)]` reads as a second bracket on a selected graph.

    The kernel spelling `pipeline['cuda'][(1, 4)](...)` is what a reader coming
    from `@kernel` writes, and the old answer was `TypeError: '_GraphCall'
    object is not subscriptable`, which names no cause. A graph has no work
    size of its own -- the node brackets inside the body freeze the geometry --
    so the message says that and points at the spelling that does. A string
    still re-selects, which is what the bracket shape asks for there.
    """
    @graph
    def pipeline(out):
        fill[(1, 4)](out)

    with pytest.raises(ValueError) as caught:
        pipeline["cuda"][(4,)]
    message = str(caught.value)
    assert "no work size of its own" in message, message
    assert "already selected" in message, message
    assert type(caught.value).__name__ == "ValueError"

    # A second string bracket re-selects a DEVICE of the same backend: the
    # same shape the first bracket's `cuda:0` suffix spells.
    reselected = pipeline["cuda"]["cuda:0"]
    assert reselected._backend == "cuda"
    assert reselected._device == 0


# ---------------------------------------------------------------------------
# G-16: each refusal names its own cause
# ---------------------------------------------------------------------------


def test_g16_a_docstring_is_inert():
    """A docstring binds nothing and runs no work: it builds."""
    @graph
    def pipeline(out):
        """The body's own documentation."""
        fill[(1, 4)](out)

    plan = pipeline._plan_for((np.zeros(4, np.float32),))
    assert [node.name for node in plan.nodes] == ["fill"]


def test_g16_print_names_the_builtin():
    """`print` is host output, refused with the builtin named."""
    @graph
    def pipeline(out):
        print("hi")
        fill[(1, 4)](out)

    _build_raises(pipeline, np.zeros(4, np.float32), match="python builtin")


def test_g16_a_host_assignment_names_the_host_work():
    """`x = 1` is host work the plan cannot carry."""
    @graph
    def pipeline(out):
        x = 1
        fill[(1, 4)](out)

    _build_raises(pipeline, np.zeros(4, np.float32),
                  match="host work the plan cannot carry")


def test_g16_a_receiver_member_store_names_the_member():
    """`self.x = 1` refuses with the member store named (a method graph)."""
    requires_backend('cuda')
    @kernel
    def fills_local(out):
        for i in range(out.shape[0]):
            out[i] = 1.0

    class Holder:
        def __init__(self):
            self.factor = 2.0

        @graph
        def run(self, out):
            self.factor = 7.0
            fills_local[(1, 4)](out)

    with pytest.raises(SyntaxError, match="receiver member"):
        Holder().run(np.zeros(4, np.float32))


def test_g16_a_star_args_parameter_refuses_at_decoration():
    """`*outs` on the graph's own signature has no position to map."""
    with pytest.raises(ValueError, match=r"takes no \*outs"):
        @graph
        def pipeline(*outs):
            fill[(1, 4)](outs[0])


def test_g16_a_kwargs_parameter_refuses_at_decoration():
    """`**kw` on the graph's own signature has no position to map."""
    with pytest.raises(ValueError, match=r"takes no \*\*kw"):
        @graph
        def pipeline(**kw):
            fill[(1, 4)](kw["out"])


def test_g16_a_module_attribute_callee_names_the_scope():
    """A `module.kernel` spelling refuses with the scope named."""
    from pygpgpu import numpy as gnp_mod

    @graph
    def pipeline(out):
        gnp_mod.zeros((4,))

    _build_raises(pipeline, np.zeros(4, np.float32),
                  match="is not a @kernel function")
