"""An `Image` argument is a texture handle, not an object to flatten into a structure.

Split out as its own subject because the bug was a *classification* one: `looks_like_object`
claims anything the translator does not already recognize, and an `Image` is neither an
array nor a ctypes record nor a device handle, so it was claimed, scanned for members the
body reads (`src[y, x]` is a subscript, not a member access), found to read none, and
refused. The interpreter ran the same kernel correctly, because it needs no device type --
so the feature worked on exactly the backend that does not need it and was refused on both
that do.
"""
from __future__ import annotations

import numpy as np
import pytest


def test_an_image_argument_is_not_an_object_argument() -> None:
    """The predicate that decides the two paths answers "not an object" for an `Image`."""
    from pygpgpu.image import Image
    from pygpgpu.kernel.objects.scan_paths import looks_like_object

    assert not looks_like_object(Image(np.zeros((2, 2), np.float32)))
    # The neighbouring answers must not have moved: an array is not an object either, and
    # a plain class instance still is (that is the path a real object argument takes).
    assert not looks_like_object(np.zeros(2, np.float32))

    class Plain:
        pass

    assert looks_like_object(Plain())


def test_a_kernel_sampling_an_image_compiles_on_every_device_backend(gpu_backend) -> None:
    """The whole point: a kernel that takes a texture compiles and answers.

    Before the fix every device backend raised `SyntaxError: '<name>' is a Image, but the
    kernel body reads none of its attributes` -- the object-argument refusal -- so this
    pins the behaviour end to end rather than only the predicate.
    """
    from pygpgpu import Image, kernel

    if gpu_backend == "hip":
        pytest.skip("HIP refuses every image kernel by name (see the image refusal)")

    @kernel
    def shift_right(src: Image, dst: Image):
        for y, x in np.ndindex(dst.shape):
            dst[y, x] = src[y, x]

    source = np.arange(4 * 5, dtype=np.float32).reshape(4, 5)
    dst = Image(shape=(4, 5), dtype=np.float32)
    shift_right[gpu_backend](Image(source), dst)
    np.testing.assert_allclose(dst.to_numpy(), source)


# ---------------------------------------------------------------------------
# An image beside plain arguments (K-37)
# ---------------------------------------------------------------------------


def test_an_image_beside_plain_arguments_answers_like_numpy(gpu_backend) -> None:
    """Every spelling the defect table listed, in one process, fresh images each call.

    The four spellings ran in one process on cuda: two images answered, and every
    spelling that put an image beside a plain array or a scalar died with a bare
    `CUDA_ERROR_INVALID_VALUE` -- whichever image happened to be bound after a
    launch. The bind now retries the array/surface/texture trio on fresh arrays,
    which is what the driver's own refusal pattern asks for (it drops the refusals
    once it accepts one, and a refused array stays refused), so all four answer.
    """
    from pygpgpu import Image, kernel

    if gpu_backend == "hip":
        pytest.skip("HIP refuses every image kernel by name (see the image refusal)")

    @kernel
    def invert(src, dst):
        for i, j in np.ndindex(src.shape[0], src.shape[1]):
            dst[i, j] = 1.0 - src[i, j]

    @kernel
    def read_only_image(src, out):
        for i, j in np.ndindex(src.shape[0], src.shape[1]):
            out[i, j] = src[i, j]

    @kernel
    def brighten(src, k, out):
        for i, j in np.ndindex(src.shape[0], src.shape[1]):
            out[i, j] = src[i, j] * k

    @kernel
    def add_images(src, k, dst):
        for i, j in np.ndindex(src.shape[0], src.shape[1]):
            dst[i, j] = src[i, j] + k

    data = np.arange(16, dtype=np.float32).reshape(4, 4) / 16.0

    dst = Image(shape=(4, 4), dtype=np.float32)
    invert[gpu_backend](Image(data), dst)
    np.testing.assert_allclose(dst.to_numpy(), 1.0 - data, rtol=1e-6, atol=1e-6)

    out = np.zeros((4, 4), dtype=np.float32)
    read_only_image[gpu_backend](Image(data), out)
    np.testing.assert_allclose(out, data, rtol=1e-6, atol=1e-6)

    out = np.zeros((4, 4), dtype=np.float32)
    brighten[gpu_backend](Image(data), np.float32(2.0), out)
    np.testing.assert_allclose(out, data * 2.0, rtol=1e-5, atol=1e-6)

    dst = Image(shape=(4, 4), dtype=np.float32)
    add_images[gpu_backend](Image(data), np.float32(1.0), dst)
    np.testing.assert_allclose(dst.to_numpy(), data + 1.0, rtol=1e-6, atol=1e-6)


def test_a_fresh_image_per_launch_keeps_answering(gpu_backend) -> None:
    """The poison shape: a temporary image launched, destroyed, then a new one.

    A launch whose Image was a temporary destroyed its device objects at collection,
    and every image bound afterwards failed to create them. The retries are what
    make a fresh image per launch ordinary usage again.
    """
    from pygpgpu import Image, kernel

    if gpu_backend == "hip":
        pytest.skip("HIP refuses every image kernel by name (see the image refusal)")

    @kernel
    def scale(src, out):
        for i, j in np.ndindex(src.shape[0], src.shape[1]):
            out[i, j] = src[i, j] * 3.0

    for value in (0.25, 0.5, 0.75):
        out = np.zeros((4, 4), dtype=np.float32)
        scale[gpu_backend](Image(np.full((4, 4), value, np.float32)), out)
        np.testing.assert_allclose(out, value * 3.0, rtol=1e-6, atol=1e-6)
