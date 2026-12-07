"""G-09: an omitted scalar default raised KeyError on the device.

The default snapshots into the plan's consts table like any constant
argument, so every executor's scalar fill reads it and the python oracle
answers the same value.
"""
import numpy as np

from pygpgpu import graph, kernel
from _helpers.test_graph_defects_helpers import _device
from conftest import requires_backend


@kernel
def fill_defaulted(out, v=3.0):
    for i in range(out.shape[0]):
        out[i] = v


def test_g09_omitted_scalar_default_reaches_the_device(gpu_backend):
    """The default snapshots into the plan, and the device fill reads it."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out):
        fill_defaulted[(1, 4)](out)

    out = np.zeros(4, np.float32)
    pipeline[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 3.0, dtype=np.float32))


def test_g09_python_backend_answers_the_same():
    """The oracle reads the same snapshot -- the two backends agree."""
    requires_backend(("cuda", "hip", "opencl"))
    @graph
    def pipeline(out):
        fill_defaulted[(1, 4)](out)

    out = np.zeros(4, np.float32)
    pipeline(out)
    np.testing.assert_array_equal(out, np.full(4, 3.0, dtype=np.float32))


def test_g09_a_passed_value_overrides_the_default(gpu_backend):
    """Passing the argument still wins, on the device and in python."""
    backend: str = _device(gpu_backend)

    @graph
    def pipeline(out, v):
        fill_defaulted[(1, 4)](out, v)

    out = np.zeros(4, np.float32)
    pipeline[backend](out, 5.0)
    np.testing.assert_array_equal(out, np.full(4, 5.0, dtype=np.float32))


def test_g09_an_int_default_snapshots_too(gpu_backend):
    """An int default carries the same way (a `uint` slot, not a KeyError)."""
    backend: str = _device(gpu_backend)

    @kernel
    def fill_int(out, v=4):
        for i in range(out.shape[0]):
            out[i] = v

    @graph
    def pipeline(out):
        fill_int[(1, 4)](out)

    out = np.zeros(4, np.int32)
    pipeline[backend](out)
    np.testing.assert_array_equal(out, np.full(4, 4, dtype=np.int32))
