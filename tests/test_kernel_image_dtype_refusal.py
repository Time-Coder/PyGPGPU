"""An image dtype OpenCL cannot carry is refused by name (K-38).

Both limits are real -- this package's OpenCL image binding carries float images only -- but
neither was a message. An int32 image was handed to the device compiler and came back as a
`CompileError` quoting the generated source, and a float64 image raised a bare
`KeyError: 'double'` from the `read_image*`/`write_image*` suffix table. CUDA already refused
a non-float image by name, which is the shape opencl now has too.

These tests take `opencl` specifically: cuda's own image path has a separate defect (K-37, an
Image beside a plain array) that is not what this pins, and hip refuses images outright.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import Image, kernel


@kernel
def invert(src, dst):
    for i, j in np.ndindex(src.shape[0], src.shape[1]):
        dst[i, j] = 1.0 - src[i, j]


def _images(dtype):
    src = Image(np.arange(16, dtype=dtype).reshape(4, 4))
    dst = Image(np.zeros((4, 4), dtype=dtype))
    return src, dst


@pytest.fixture
def opencl_backend(gpu_backend):
    """OpenCL only -- the backend K-38 is about."""
    if gpu_backend != "opencl":
        pytest.skip("K-38 is the opencl image path")
    return gpu_backend


@pytest.mark.parametrize("dtype,name", [(np.int32, "int"), (np.float64, "double")],
                         ids=["int32", "float64"])
def test_an_unsupported_image_dtype_is_refused_by_name(opencl_backend, dtype, name):
    """Neither a CompileError nor a bare KeyError: a refusal naming the dtype."""
    src, dst = _images(dtype)
    with pytest.raises(SyntaxError) as caught:
        invert[opencl_backend](src, dst)
    message = str(caught.value)
    assert name in message, f"the refusal must name the dtype, got: {message}"
    assert "not supported" in message


def test_no_bare_keyerror_for_a_double_image(opencl_backend):
    """The defect's other shape: `KeyError: 'double'` from a format lookup."""
    src, dst = _images(np.float64)
    try:
        invert[opencl_backend](src, dst)
    except KeyError as error:  # pragma: no cover - the regression this pins
        pytest.fail(f"a bare KeyError escaped: {error}")
    except SyntaxError:
        pass


def test_no_compile_error_for_an_int_image(opencl_backend):
    """The defect's first shape: the source reached the device compiler."""
    src, dst = _images(np.int32)
    try:
        invert[opencl_backend](src, dst)
    except BaseException as error:  # noqa: BLE001
        assert "CompileError" not in type(error).__name__, (
            f"the source reached the device compiler: {error}")
