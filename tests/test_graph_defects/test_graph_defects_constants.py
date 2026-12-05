"""G-10: module constants are RE-READ every call, like @kernel's outer scope.

A build-time scalar argument used to freeze the folded value into the plan:
`fill[(1, 4)](out, SCALE)` answered the value `SCALE` carried at the FIRST call
forever, while the python oracle -- running the body as written -- answered the
changed one. The argument's own expression now travels with the plan, and every
call re-folds it against the defining module's CURRENT globals through the same
folder the build used. A bare literal stays frozen: python would answer the
same literal every call too, because a literal cannot change.
"""
import numpy as np

from pygpgpu import graph, kernel
from _helpers.test_graph_defects_helpers import _device


@kernel
def fill(out, v):
    for i in range(out.shape[0]):
        out[i] = v


# The module constant the graph bodies below read. The tests rebind it with a
# `global` statement -- exactly the module-level rebinding whose loss was the
# defect.
SCALE = 2.0
WIDTH = 4


def test_g10_a_module_constant_is_reread(gpu_backend):
    """`SCALE` changed between calls answers the changed value on the device."""
    global SCALE
    backend: str = _device(gpu_backend)

    @graph
    def g(out):
        fill[(1, 4)](out, SCALE)

    out = np.zeros(4, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, dtype=np.float32))

    SCALE = 5.0
    out = np.zeros(4, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 5.0, dtype=np.float32))
    SCALE = 2.0


def test_g10_arithmetic_over_a_constant_is_reread(gpu_backend):
    """`W / 2` re-folds against the current `W`, not the build-time quotient."""
    global WIDTH
    backend: str = _device(gpu_backend)

    @graph
    def g(out):
        fill[(1, 4)](out, WIDTH / 2)

    out = np.zeros(4, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, dtype=np.float32))

    WIDTH = 10
    out = np.zeros(4, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 5.0, dtype=np.float32))
    WIDTH = 4


def test_g10_a_literal_stays_frozen(gpu_backend):
    """`fill[(1, 4)](out, 2.0)` cannot change -- the snapshot is the answer."""
    backend: str = _device(gpu_backend)

    @graph
    def g(out):
        fill[(1, 4)](out, 2.0)

    out = np.zeros(4, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, dtype=np.float32))
    out = np.zeros(4, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, dtype=np.float32))


def test_g10_the_python_backend_answers_the_same():
    """The oracle already re-read; pin it beside the device answers."""
    global SCALE
    out = np.zeros(4, np.float32)

    @graph
    def g(out):
        fill[(1, 4)](out, SCALE)

    g["python"](out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, dtype=np.float32))
    SCALE = 5.0
    out = np.zeros(4, np.float32)
    g["python"](out)
    np.testing.assert_array_equal(out, np.full(4, 5.0, dtype=np.float32))
    SCALE = 2.0


def test_g10_the_branch_folding_still_freezes_the_topology(gpu_backend):
    """`if DEBUG:` still folds at build -- only the call-site scalar re-reads."""
    global SCALE
    backend: str = _device(gpu_backend)
    DEBUG = True

    @graph
    def g(out):
        if DEBUG:
            fill[(1, 4)](out, SCALE)
        else:
            fill[(1, 4)](out, 0.5)

    out = np.zeros(4, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 2.0, dtype=np.float32))
    SCALE = 5.0
    out = np.zeros(4, np.float32)
    g[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 5.0, dtype=np.float32))
    SCALE = 2.0
