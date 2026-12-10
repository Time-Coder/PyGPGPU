"""A graph call selects its backend the way a kernel call does (section 8.2).

A bare graph call used to walk `list_devices()` for cuda/hip/opencl only,
reading neither `config.default_device` nor a per-graph list. The decided
contract: the graph walks the SAME selection path a kernel call does
(`devices._graph_target` -- `config.default_device`, then the per-graph
`default_device=` list, then the built-in probe order), with one graph-side
fact applied: the interpreter is answered only when a list NAMES it (the
no-silent-fallback policy unchanged -- the oracle is serial, so it is never
a silent default). Metal carries a graph executor since the per-node
command-buffer form landed, so a metal entry is a usable answer now -- the
refusals a metal launch can meet (a runtime `if`, a method kernel) are the
executor's own, raised at the call like any backend's.
"""
import numpy as np
import pytest

from pygpgpu import config, graph, kernel
from pygpgpu.graph import decorator as gd
from conftest import requires_backend

GRAPH_BACKENDS = ("cuda", "hip", "opencl", "metal")


@kernel
def fill(out, v):
    for i in range(out.shape[0]):
        out[i] = v


@pytest.fixture()
def invoke_trace(monkeypatch):
    """Record the (backend, device) every graph invoke takes, then restore."""
    seen: list = []
    original = gd.GraphKernel._invoke

    def recording(self, args, kwargs, nonblocking, backend, device,
                  instance=None):
        seen.append((backend, device))
        return original(self, args, kwargs, nonblocking, backend, device,
                        instance)

    monkeypatch.setattr(gd.GraphKernel, "_invoke", recording)
    return seen


@pytest.fixture(autouse=True)
def restore_config():
    """The process default-device setting is global: restore it per test."""
    yield
    config.default_device = None


def test_config_default_device_decides_a_bare_graph_call(invoke_trace):
    """`config.default_device = ["python"]` runs the oracle for a bare call.

    The kernel call's own contract, carried over: the process list is what
    an unspecified graph call walks first.
    """
    @graph
    def pipeline(out):
        fill[(1, 4)](out, 2.0)

    config.default_device = ["python"]
    out = np.zeros(4, dtype=np.float32)
    pipeline(out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, np.float32))
    assert invoke_trace == [("python", None)]


def test_the_config_list_falls_through_in_order(invoke_trace):
    requires_backend('cuda')
    """`["cuda", "python"]` tries cuda and runs the oracle only if cuda is gone.

    The same explicit fallback chain a kernel call walks -- each entry used
    when the entries before it are unusable.
    """
    @graph
    def pipeline(out):
        fill[(1, 4)](out, 3.0)

    config.default_device = ["cuda", "python"]
    out = np.zeros(4, dtype=np.float32)
    pipeline(out)
    np.testing.assert_array_equal(out, np.full(4, 3.0, np.float32))
    # cuda is usable on this machine, so the walk stops there.
    assert invoke_trace[0][0] == "cuda"


def test_launch_walks_the_same_path(invoke_trace):
    """`pipeline.launch(...)` reads the process list the way `__call__` does."""
    @graph
    def pipeline(out):
        fill[(1, 4)](out, 4.0)

    config.default_device = ["python"]
    out = np.zeros(4, dtype=np.float32)
    pipeline.launch(out).result()
    np.testing.assert_array_equal(out, np.full(4, 4.0, np.float32))
    assert invoke_trace == [("python", None)]


def test_a_per_graph_list_overrides_the_process_setting(invoke_trace):
    requires_backend('cuda')
    """`@graph(default_device=...)` walks its own list, like `@kernel` does.

    A graph that named one never consults `config.default_device`; a
    bracket on the call still overrides both.
    """
    @graph(default_device=["cuda", "python"])
    def per_graph(out):
        fill[(1, 4)](out, 5.0)

    config.default_device = ["python"]
    out = np.zeros(4, dtype=np.float32)
    per_graph(out)
    np.testing.assert_array_equal(out, np.full(4, 5.0, np.float32))
    assert invoke_trace[0][0] == "cuda"

    # The bracket still overrides.
    invoke_trace.clear()
    per_graph["python"](out)
    assert invoke_trace == [("python", None)]


def test_the_device_alias_spelling(invoke_trace):
    """`device=` is `default_device=` under a shorter name, as on `@kernel`."""
    @graph(device="python")
    def alias(out):
        fill[(1, 4)](out, 6.0)

    out = np.zeros(4, dtype=np.float32)
    alias(out)
    np.testing.assert_array_equal(out, np.full(4, 6.0, np.float32))
    assert invoke_trace == [("python", None)]


def test_both_device_spellings_refuse():
    """`default_device=` and `device=` name one option; both refuse, as on kernels."""
    with pytest.raises(TypeError, match="one device setting"):
        @graph(default_device="cuda", device="python")
        def both(out):
            fill[(1, 4)](out, 1.0)


def test_a_selector_that_resolves_to_nothing_refuses_at_the_call():
    """A selector no device satisfies refuses at the call, naming the list.

    The same refusal a kernel call with an unusable list carries; the
    decoration still succeeds (the walk runs per call, so a device attached
    later is found).
    """
    @graph(default_device="nope:0")
    def wrong(out):
        fill[(1, 4)](out, 1.0)

    out = np.zeros(4, dtype=np.float32)
    with pytest.raises(RuntimeError, match="nope:0"):
        wrong(out)


def test_a_bound_graph_launch_walks_the_same_path(invoke_trace):
    """A bound method graph's `launch()` walks the process list too."""
    class Holder:
        @graph
        def run(self, out):
            fill[(1, 4)](out, 8.0)

    config.default_device = ["python"]
    h: Holder = Holder()
    out = np.zeros(4, dtype=np.float32)
    h.run.launch(out).result()
    np.testing.assert_array_equal(out, np.full(4, 8.0, np.float32))
    assert invoke_trace == [("python", None)]
