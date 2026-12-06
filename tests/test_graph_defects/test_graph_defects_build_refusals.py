"""G-07, G-08, G-03 and G-12: the build refuses the shapes a node cannot
launch, before any launch happens.

The vet inspects the KERNEL body (its regions and its outer scope) at build;
the object-argument check runs on the device path, where the call's values
are first in hand. Every refusal names its reason, and the caller's data is
untouched when one fires.
"""
import numpy as np
import pytest

from pygpgpu import graph, kernel
from pygpgpu import get_global_id
from _helpers.test_graph_defects_helpers import _build_raises, _device


G07_COUNTER = 0


def test_g07_side_effect_free_refusal(gpu_backend):
    """A refused node kernel leaves the caller's data untouched.

    The warm-up's real launch wrote the caller's array and the kernel's
    module global before the error surfaced; a compile-only warm-up (and a
    build-time refusal) runs nothing.
    """
    backend: str = _device(gpu_backend)

    @kernel
    def writes_global(out):
        global G07_COUNTER
        for i in range(out.shape[0]):
            out[i] = 1.0
            G07_COUNTER += 1

    @graph
    def pipeline(out):
        writes_global[(1, 4)](out)

    out = np.zeros(4, np.float32)
    # The refusal carries no side effect: whatever error the call raises,
    # the array is still zeros and the counter still zero.
    with pytest.raises(Exception):
        pipeline[backend](out)
    np.testing.assert_array_equal(out, np.zeros(4, np.float32))
    assert G07_COUNTER == 0


# ---------------------------------------------------------------------------
# G-08: unsupported node kernels refused at build, before any launch
# ---------------------------------------------------------------------------


def test_g08_global_write_is_refused_at_build():
    """`global COUNTER` in a node kernel refuses at build (the G-07 error too)."""

    @kernel
    def bumps_counter(out):
        global G07_COUNTER
        for i in range(out.shape[0]):
            out[i] = 1.0
            G07_COUNTER += 1

    @graph
    def pipeline(out):
        bumps_counter[(1, 4)](out)

    _build_raises(pipeline, np.zeros(4, np.float32),
                  match="carries code above its dispatch loop")
    assert G07_COUNTER == 0


G_SCALE = 2.0


@kernel
def fills_scaled(out):
    for i in range(out.shape[0]):
        out[i] = G_SCALE


def test_g08_reading_a_module_global_is_refused_at_build():
    """A module constant read inside the loop is a hidden outer parameter."""

    @graph
    def pipeline(out):
        fills_scaled[(1, 4)](out)

    _build_raises(pipeline, np.zeros(4, np.float32),
                  match="reads the module global 'G_SCALE'")


def test_g08_closure_cell_is_refused_at_build():
    """A free variable the body reads is an outer value, refused at build."""
    held = 2.0

    @kernel
    def fills_held(out):
        for i in range(out.shape[0]):
            out[i] = held

    @graph
    def pipeline(out):
        fills_held[(1, 4)](out)

    _build_raises(pipeline, np.zeros(4, np.float32), match="enclosing scope")


def test_g08_code_above_the_loop_is_refused_at_build():
    """A host-region statement above the loop hides a parameter the plan misses."""

    @kernel
    def fills_local(out):
        factor = 2.0
        for i in range(out.shape[0]):
            out[i] = factor

    @graph
    def pipeline(out):
        fills_local[(1, 4)](out)

    _build_raises(pipeline, np.zeros(4, np.float32),
                  match="carries code above its dispatch loop")


def test_g08_a_creation_above_the_loop_is_refused_at_build():
    """`tmp = np.zeros(...)` above the loop is host work a node cannot carry."""

    @kernel
    def fills_created(out):
        tmp = np.zeros(4, dtype=np.float32)
        for i in range(out.shape[0]):
            out[i] = tmp[i]

    @graph
    def pipeline(out):
        fills_created[(1, 4)](out)

    _build_raises(pipeline, np.zeros(4, np.float32),
                  match="carries code above its dispatch loop")


def test_g08_an_object_argument_is_refused_at_build():
    """A python object parameter is a struct pointer the plan cannot bind."""

    @kernel
    def reads_box(out, box):
        for i in range(out.shape[0]):
            out[i] = box.n

    class Box:
        def __init__(self):
            self.n = 7.0

    @graph
    def pipeline(out, box):
        reads_box[(1, 4)](out, box)

    _build_raises(pipeline, np.zeros(4, np.float32), Box(),
                  match="python object cannot be a node argument")


@kernel
def fill(out):
    for i in range(out.shape[0]):
        out[i] = 1.0


@kernel
def copy(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]


def test_g08_a_creation_feeding_a_node_still_builds():
    """A plan-owned creation travels as the plan's own buffer -- no refusal."""

    @graph
    def pipeline(out):
        tmp = np.zeros(4, dtype=np.float32)
        fill[(1, 4)](tmp)
        copy[(1, 4)](tmp, out)

    plan = pipeline._plan_for((np.zeros(4, np.float32), np.zeros(4, np.float32)))
    assert [node.name for node in plan.nodes] == ["fill", "copy"]


def test_g08_a_gid_style_body_still_builds(gpu_backend):
    """A `domain=` body has no magic loop and so no host region."""
    backend: str = _device(gpu_backend)

    @kernel(domain="out")
    def fills_gid(out):
        i = get_global_id(0)
        out[i] = 1.0

    @graph
    def pipeline(out):
        fills_gid[(1, 4)](out)

    out = np.zeros(4, np.float32)
    pipeline[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 1.0, dtype=np.float32))


# ---------------------------------------------------------------------------
# G-03: a tail after the node kernel's loop was dropped on the device
# ---------------------------------------------------------------------------


@kernel
def fills_then_tails(out):
    for i in range(out.shape[0]):
        out[i] = 1.0
    out[0] = 99.0


def test_g03_a_tail_is_refused_at_build():
    """Code after the loop refuses at build; the device never drops it silently."""

    @graph
    def pipeline(out):
        fills_then_tails[(1, 4)](out)

    _build_raises(pipeline, np.zeros(4, np.float32),
                  match="carries code after its dispatch loop")


def test_g03_a_plain_call_still_runs_the_tail(gpu_backend):
    """The tail refusal is a GRAPH shape: the plain call runs it as before."""
    backend: str = _device(gpu_backend)

    out = np.zeros(4, np.float32)
    fills_then_tails[backend](out)
    np.testing.assert_array_equal(out, np.array([99.0, 1.0, 1.0, 1.0],
                                                dtype=np.float32))


# ---------------------------------------------------------------------------
# G-12: a node without a work-size bracket failed on the device only. The
# section 8.3 contract relaxed it -- a bracket-less call is now a legal node
# whose geometry the warm-up derives from its own magic loop's domain; the
# refusal that remains is a gid-style body's, whose domain the bracket alone
# states (pinned in tests/test_graph_optional_brackets.py).
# ---------------------------------------------------------------------------


def test_g12_a_bare_call_derives_its_geometry(gpu_backend):
    """`k(a)` inside a graph body now builds: the loop's domain is the geometry.

    The geometry was frozen per node, and a recording with no bracket left
    the executor's dispatch unanswered (G-12) -- the decided contract derives
    it the way a plain launch does, from the magic loop's own domain, and
    freezes THAT (the executor cache keys on the argument signature, so a
    differently-shaped call instantiates another executor).
    """

    @graph
    def pipeline(out):
        fill(out)

    backend: str = _device(gpu_backend)
    out: np.ndarray = np.zeros(4, np.float32)
    pipeline[backend](out)
    assert pipeline._plan.nodes[0].work_sizes is not None
    total: int = pipeline._plan.nodes[0].work_sizes[0] * \
        pipeline._plan.nodes[0].work_sizes[1]
    assert total >= 4
    assert np.all(out == 1.0)


def test_g12_a_bracketless_launch_derives_its_geometry(gpu_backend):
    """The `.launch` spelling carries the same rule."""

    @graph
    def pipeline(out):
        fill.launch(out)

    backend: str = _device(gpu_backend)
    out: np.ndarray = np.zeros(4, np.float32)
    pipeline[backend](out)
    assert pipeline._plan.nodes[0].work_sizes is not None
    assert np.all(out == 1.0)


def test_g12_a_bracketed_launch_still_builds():
    """The supported free-limb spelling is untouched."""
    @graph
    def pipeline(out):
        fa = fill[(1, 4)].launch(out)
        with fa:
            pass

    plan = pipeline._plan_for((np.zeros(4, np.float32),))
    # The node records the bracket the body spelled -- CUDA's (blocks, threads) pair:
    # one block of four threads is the launch this body freezes (the coverage check
    # multiplies the pair out to the work-item total it compares against the domain).
    assert plan.nodes[0].work_sizes == (1, 4)
