# Section 8.3's decided contract, pinned end to end:
#
# 1. A body bracket that names a DEVICE SELECTOR (`k["cuda"](...)`) is
#    ignored with a warning -- the device is the top-level call's decision
#    (`pipeline['cuda'](...)`) -- on the build side AND on the oracle, whose
#    serial run a selector must not re-decide.
# 2. A body bracket that states a work size stays legal; a call that spells
#    NO work-size bracket is a legal node whose geometry the warm-up derives
#    from its own magic loop's domain. The derived launch answers the same
#    numbers the oracle computes and the stated-bracket spelling computes.
# 3. The refusals keep their causes: two work-size brackets on one call, a
#    non-literal bracket, a bare count (`k[n]` / `k[(n,)]`), and the graph
#    object's own second bracket (G-19, unchanged).
from __future__ import annotations

import warnings

import numpy as np
import pytest

from pygpgpu import get_global_id, graph, kernel
from _helpers.test_graph_defects_helpers import _device

from pygpgpu.graph.callees import GraphBodySelectorWarning


@kernel
def fill_value(out):
    for i in range(out.shape[0]):
        out[i] = 3.0


@kernel
def scale_value(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] * 2.0


@kernel
def gid_fill(out):
    i = get_global_id(0)
    if i < out.shape[0]:
        out[i] = 5.0


# ---------------------------------------------------------------------------
# 1. Body selectors: ignored with a warning, on the build and the oracle
# ---------------------------------------------------------------------------


def test_a_body_selector_is_ignored_with_a_warning():
    """The build records the node the bracket-less spelling records."""
    @graph
    def pipeline(x, out):
        scale_value["cuda"][(1, 4)](x, out)

    x: np.ndarray = np.arange(4, dtype=np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    with pytest.warns(GraphBodySelectorWarning, match="'cuda'"):
        pipeline._plan_for((x, out))
    assert pipeline._plan.nodes[0].work_sizes == (1, 4)


def test_a_body_selector_changes_nothing_about_the_device_run(gpu_backend):
    """The device the TOP-LEVEL call selects is the one that runs."""
    backend: str = _device(gpu_backend)
    x: np.ndarray = np.arange(4, dtype=np.float32)
    out: np.ndarray = np.zeros(4, np.float32)

    @graph
    def pipeline(a, o):
        scale_value["cuda"][(1, 4)](a, o)

    with pytest.warns(GraphBodySelectorWarning):
        pipeline[backend](x, out)
    assert np.array_equal(out, x * 2.0)


def test_a_selector_alone_is_a_bracketless_node_on_the_device(gpu_backend):
    """`k["cuda"](x, out)`: the selector is dropped and the geometry derives.

    The warning fires on the build; the node the plan carries is the
    bracket-less one, whose launch the warm-up derives from the loop's
    domain.
    """
    backend: str = _device(gpu_backend)
    x: np.ndarray = np.arange(10, dtype=np.float32)
    out: np.ndarray = np.zeros(10, np.float32)

    @graph
    def pipeline(a, o):
        scale_value["cuda"](a, o)

    with pytest.warns(GraphBodySelectorWarning):
        pipeline[backend](x, out)
    assert np.array_equal(out, x * 2.0)


def test_the_oracle_stays_serial_when_the_body_selects():
    """`pipeline["python"](...)` with a body selector runs the interpreter.

    A `_KernelCall`'s `__getitem__` lets a later string bracket OVERRIDE the
    backend, so without the oracle's own proxy the selector would turn the
    serial run into a device launch -- the oracle must stay the serial,
    device-free reference (consequence 1 of the decided contract).
    """
    @graph
    def pipeline(x, out):
        scale_value["cuda"][(1, 4)](x, out)

    x: np.ndarray = np.arange(4, dtype=np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    # The build warns; the oracle's own proxy warns again when the body
    # reads the bracket. The answer is the python one, whatever each warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GraphBodySelectorWarning)
        pipeline["python"](x, out)
    assert np.array_equal(out, x * 2.0)


def test_the_oracle_warns_on_the_body_selector_too():
    """The oracle's proxy spells the same rule the build does."""
    @graph
    def pipeline(x, out):
        scale_value["cuda"][(1, 4)](x, out)

    x: np.ndarray = np.arange(4, dtype=np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    with pytest.warns(GraphBodySelectorWarning, match="oracle"):
        pipeline["python"](x, out)


# ---------------------------------------------------------------------------
# 2. Bracket-less nodes: the geometry derives from the loop's domain
# ---------------------------------------------------------------------------


def test_a_bracketless_node_derives_its_geometry_and_answers_the_oracle(gpu_backend):
    """The derived launch computes the same answer the stated bracket does."""
    backend: str = _device(gpu_backend)
    x: np.ndarray = np.arange(10, dtype=np.float32)
    out: np.ndarray = np.zeros(10, np.float32)
    _run(backend, scale_value, x, out, None)
    stated: np.ndarray = np.zeros(10, np.float32)
    _run(backend, scale_value, x, stated, (1, 10))
    assert np.array_equal(out, stated)
    assert np.array_equal(out, x * 2.0)


def test_a_bracketless_node_over_a_counted_domain_derives(gpu_backend):
    """`for i in range(n)` over a parameter: the call's own n is the domain."""
    backend: str = _device(gpu_backend)

    @kernel
    def fill_n(out, n):
        for i in range(n):
            out[i] = 7.0

    @graph
    def pipeline(out, n):
        fill_n(out, n)

    out: np.ndarray = np.zeros(9, np.float32)
    pipeline[backend](out, 9)
    assert pipeline._plan.nodes[0].work_sizes is not None
    supplied: int = pipeline._plan.nodes[0].work_sizes[0] * \
        pipeline._plan.nodes[0].work_sizes[1]
    assert supplied >= 9
    assert np.all(out == 7.0)


def test_a_bracketless_node_over_a_two_axis_domain_derives(gpu_backend):
    """A 2-D loop's domain product is the geometry the derivation freezes."""
    backend: str = _device(gpu_backend)

    @kernel
    def add2d(a, out):
        for i, j in np.ndindex(a.shape[0], a.shape[1]):
            out[i, j] = a[i, j] + 1.0

    @graph
    def pipeline(a, out):
        add2d[(1, 6)](a, out)

    a: np.ndarray = np.arange(6, dtype=np.float32).reshape(2, 3)
    out: np.ndarray = np.zeros((2, 3), np.float32)
    pipeline[backend](a, out)
    assert np.array_equal(out, a + 1.0)

    out2: np.ndarray = np.zeros((2, 3), np.float32)
    @graph
    def pipeline_auto(a, out):
        add2d(a, out)

    pipeline_auto[backend](a, out2)
    assert pipeline_auto._plan.nodes[0].work_sizes is not None
    assert np.array_equal(out2, a + 1.0)


def test_a_gid_style_body_without_a_bracket_refuses_with_the_spelling(gpu_backend):
    """A gid-style body states its domain with the bracket alone: no loop to read."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out):
        gid_fill(out)

    out: np.ndarray = np.zeros(4, np.float32)
    with pytest.raises(ValueError,
                       match="cannot be derived"):
        pipeline[backend](out)


def test_a_derived_geometry_is_frozen_per_instantiation(gpu_backend):
    """A differently-shaped call instantiates another executor (the cache key).

    The plan is a fact of the graph, but a derived bracket is a fact of the
    FIRST call's shapes: the executor cache keys on the argument signature,
    so the second shape's warm-up re-derives the geometry from ITS values.
    """
    backend: str = _device(gpu_backend)
    out_a: np.ndarray = np.zeros(4, np.float32)
    out_b: np.ndarray = np.zeros(16, np.float32)

    @graph
    def pipeline(out):
        fill_value(out)

    pipeline[backend](out_a)
    first: object = pipeline._plan.nodes[0].work_sizes
    pipeline[backend](out_b)
    second: object = pipeline._plan.nodes[0].work_sizes
    assert first is not None and second is not None
    assert second[0] * second[1] > first[0] * first[1]
    assert np.all(out_a == 3.0)
    assert np.all(out_b == 3.0)


# ---------------------------------------------------------------------------
# 3. The refusals keep their causes
# ---------------------------------------------------------------------------


def test_a_selector_and_a_work_size_build_one_node():
    """`k["cuda"][(1, 4)](...)`: the selector warns, the size stays the bracket.

    A selector is not a bracket slot of its own -- it is ignored, so the
    work-size entry beside it is the ONE work size the call carries, the
    same classification the device-side launch applies.
    """
    @graph
    def pipeline(x, out):
        scale_value["cuda"][(1, 4)](x, out)

    x: np.ndarray = np.arange(4, dtype=np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    with pytest.warns(GraphBodySelectorWarning, match="'cuda'"):
        pipeline._plan_for((x, out))
    assert pipeline._plan.nodes[0].work_sizes == (1, 4)


def test_a_reversed_selector_and_work_size_build_too():
    """`k[(1, 4)]["cuda"](...)`: the same classification, either order."""
    @graph
    def pipeline(x, out):
        scale_value[(1, 4)]["cuda"](x, out)

    x: np.ndarray = np.arange(4, dtype=np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    with pytest.warns(GraphBodySelectorWarning, match="'cuda'"):
        pipeline._plan_for((x, out))
    assert pipeline._plan.nodes[0].work_sizes == (1, 4)


def test_two_work_size_brackets_refuse():
    """A kernel call carries one work-size bracket."""
    @graph
    def pipeline(x, out):
        scale_value[(1, 4)][(2, 4)](x, out)

    x: np.ndarray = np.arange(4, dtype=np.float32)
    out: np.ndarray = np.zeros(4, np.float32)
    with pytest.raises(SyntaxError, match="one work-size bracket"):
        pipeline._plan_for((x, out))


def test_a_bare_count_still_refuses_naming_the_replacements():
    """`k[n]` / `k[(n,)]` do not say which launch the caller means."""
    @graph
    def pipeline(out):
        fill_value[4](out)

    with pytest.raises(SyntaxError, match="automatic size"):
        pipeline._plan_for((np.zeros(4, np.float32),))

    @graph
    def pipeline2(out):
        fill_value[(4,)](out)

    with pytest.raises(SyntaxError, match="automatic size"):
        pipeline2._plan_for((np.zeros(4, np.float32),))


def test_a_non_literal_bracket_still_refuses():
    """A graph plan is static: the bracket has to be a literal."""
    @graph
    def pipeline(out):
        fill_value[(1, out.shape[0])](out)

    with pytest.raises(SyntaxError, match="literal"):
        pipeline._plan_for((np.zeros(4, np.float32),))


def test_the_graph_objects_second_bracket_still_refuses_g19():
    """The G-19 refusals are the graph object's own, untouched by 8.3."""
    @graph
    def pipeline(out):
        fill_value[(1, 4)](out)

    # A work-size bracket on the GRAPH OBJECT (not a body bracket): the
    # graph has no work size of its own.
    with pytest.raises(ValueError, match="no work size of its own"):
        pipeline[(1, 4)]
    with pytest.raises(ValueError, match="no work size of its own"):
        pipeline["cuda"][(4,)]


def _run(backend: str, kern: object, x: np.ndarray, out: np.ndarray,
         bracket: object) -> None:
    """One device run of a graph over `kern`, bracket stated or not.

    The two graph bodies are spelled OUT (a graph plan is static, so the
    body's bracket has to be a literal -- a variable spelling is the
    non-literal bracket's own refusal, a shape this file pins separately).
    """
    if bracket is None:
        @graph
        def pipeline(a, o):
            scale_value(a, o)
    else:
        @graph
        def pipeline(a, o):
            scale_value[(1, 10)](a, o)
    pipeline[backend](x, out)
