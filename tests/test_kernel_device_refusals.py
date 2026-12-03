"""K-14: the spellings python accepts and the device refuses, pinned.

The device spells each refusal where the translator can carry it, and the
`python` backend keeps running the body as written -- the oracle is python's,
not the device's. Every refusal here names what it refuses; the python-backend
halves of the same kernels answer python's own values, which is exactly the
divergence the refusals exist to keep off the devices.
"""
import numpy as np
import pytest

from pygpgpu import kernel


def test_a_negative_shape_index_is_refused(gpu_backend):
    """`x.shape[-1]` has no device spelling: the constant form is the one supported."""

    @kernel
    def k(x, out):
        for i in range(x.shape[0]):
            out[i] = float(x.shape[-1])

    with pytest.raises(SyntaxError, match="shape"):
        k[gpu_backend](np.zeros((2, 3), np.float32), np.zeros(2, np.float32))


def test_size_and_ndim_are_refused(gpu_backend):
    """`.size` and `.ndim` are host-side facts a device pointer does not carry."""

    @kernel
    def k(x, out):
        for i in range(x.shape[0]):
            out[i] = float(x.size)

    with pytest.raises(SyntaxError, match="\\.size"):
        k[gpu_backend](np.zeros((2, 3), np.float32), np.zeros(2, np.float32))

    @kernel
    def k2(x, out):
        for i in range(x.shape[0]):
            out[i] = float(x.ndim)

    with pytest.raises(SyntaxError, match="\\.ndim"):
        k2[gpu_backend](np.zeros((2, 3), np.float32), np.zeros(2, np.float32))


def test_a_chained_subscript_on_a_2d_array_is_refused(gpu_backend):
    """`a[i][j]` reads a row first, which a work item cannot name."""

    @kernel
    def k(a, out):
        for i in range(a.shape[0]):
            out[i] = a[i][0]

    with pytest.raises(SyntaxError, match="can be indexed"):
        k[gpu_backend](np.ones((2, 3), np.float32), np.zeros(2, np.float32))


def test_zip_is_refused(gpu_backend):
    """Two arrays walk with one index: `for i in range(...)` is the spelling."""

    @kernel
    def k(a, b, out):
        for u, v in zip(a, b):
            out[0] = u + v

    with pytest.raises(SyntaxError, match="range"):
        k[gpu_backend](np.ones(2, np.float32), np.ones(2, np.float32),
                       np.zeros(2, np.float32))


def test_a_dict_argument_is_refused(gpu_backend):
    """A dict has no device representation; the refusal says what it looked for."""

    @kernel
    def k(d, out):
        for i in range(out.shape[0]):
            out[i] = 1.0

    with pytest.raises(SyntaxError, match="dict"):
        k[gpu_backend]({"a": 1}, np.zeros(2, np.float32))


def test_a_2d_argument_for_a_one_axis_body_is_refused(gpu_backend):
    """`a[i]` on a 2-D array selects a sub-array, which a work item cannot hold."""

    @kernel
    def k(a, out):
        for i in range(out.shape[0]):
            out[i] = a[i]

    with pytest.raises(ValueError, match="too few indices"):
        k[gpu_backend](np.ones((2, 3), np.float32), np.zeros(2, np.float32))


def test_the_python_backend_still_runs_the_bodies():
    """The interpreter backend keeps running every body exactly as written."""

    @kernel
    def k_shape(x, out):
        for i in range(x.shape[0]):
            out[i] = float(x.shape[-1])

    out = np.zeros(2, np.float32)
    k_shape["python"](np.zeros((2, 3), np.float32), out)
    assert out.tolist() == [3.0, 3.0]

    @kernel
    def k_size(x, out):
        for i in range(x.shape[0]):
            out[i] = float(x.size)

    out = np.zeros(2, np.float32)
    k_size["python"](np.zeros((2, 3), np.float32), out)
    assert out.tolist() == [6.0, 6.0]

    @kernel
    def k_chained(a, out):
        for i in range(a.shape[0]):
            out[i] = a[i][0]

    out = np.zeros(2, np.float32)
    k_chained["python"](np.ones((2, 3), np.float32), out)
    assert out.tolist() == [1.0, 1.0]
