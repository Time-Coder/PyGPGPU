"""The types tests, split out of `test_metal_codegen.py`.

The subject is types.
"""
from __future__ import annotations

from _helpers.test_metal_codegen_helpers import (
    read_image,
    structured_add,
    vecadd,
    vector_scale,
    write_image,
)

import numpy as np
import pytest
from pygpgpu.kernel.decorator import infer_ctype
from pygpgpu.kernel.translator import FunctionTranslator


def test_an_image_parameter_is_msl_texture_on_metal() -> None:
    """A Metal image kernel is a texture2d + a sampler argument, not image2d_t.

    Metal *does* have texture objects, and the generated source now spells them:
    a read declares `texture2d<float, access::sample>` (the access that allows
    `sample()` with a filter) and emits the sampling call with the image's
    sampler argument; a write declares `access::write` and emits `write()` with
    a uint2 texel index. The sampler is a kernel parameter per sampled image --
    the same per-launch sampler OpenCL's `sampler_t` argument is.
    """
    from pygpgpu.image import Image, ImageAddress, ImageFilter

    image = Image(np.zeros((8, 8), np.float32), address=ImageAddress.CLAMP,
                  filter=ImageFilter.POINT)
    types = [infer_ctype(image), infer_ctype(np.zeros(8, np.float32))]

    translator = FunctionTranslator(read_image, types, "metal", lambda name: None,
                                    {}, is_kernel=True, launch_backend="metal")
    translator.translate()
    source = "\n".join(piece for _, piece in translator.render_kernels("k"))
    assert "texture2d<float, access::sample>" in source
    assert ".sample(__sampler_for_src" in source
    assert "image2d_t" not in source
    # The sampler is a kernel parameter, declared like OpenCL's own.
    assert "sampler __sampler_for_src" in source
    # A single-channel image reads the value out of the 4-component answer.
    assert ").x" in source

    write_translator = FunctionTranslator(write_image, types, "metal",
                                          lambda name: None, {},
                                          is_kernel=True, launch_backend="metal")
    write_translator.translate()
    write_source = "\n".join(piece for _, piece in write_translator.render_kernels("k"))
    assert "texture2d<float, access::write>" in write_source
    assert ".write(float4(" in write_source
    assert "uint2(" in write_source
    # A written image needs no sampler argument.
    assert "sampler" not in write_source

    # A 4-channel image reads the whole float4 -- no `.x` projection.
    rgba = Image(np.zeros((8, 8, 4), np.float32), address=ImageAddress.CLAMP,
                 filter=ImageFilter.POINT, channels=4)
    rgba_types = [infer_ctype(rgba), infer_ctype(np.zeros(8, np.float32))]
    rgba_translator = FunctionTranslator(read_image, rgba_types, "metal",
                                         lambda name: None, {},
                                         is_kernel=True, launch_backend="metal")
    rgba_translator.translate()
    rgba_source = "\n".join(piece for _, piece in rgba_translator.render_kernels("k"))
    assert ").x" not in rgba_source

    # The backends that already implemented the image path are unaffected.
    for backend in ("opencl", "cuda"):
        translator = FunctionTranslator(read_image, types, backend, lambda name: None,
                                        {}, is_kernel=True, launch_backend=backend)
        translator.translate()
        source = "\n".join(s for _, s in translator.render_kernels("k"))
        assert "image2d_t" in source or "cudaTextureObject_t" in source


def test_a_double_image_is_refused_on_metal() -> None:
    """Metal has no pixel format for a 64-bit channel value.

    The refusal names the supported set, at translation -- where the channel
    scalar is known -- rather than at texture creation.
    """
    from pygpgpu.image import Image, ImageAddress, ImageFilter

    image = Image(np.zeros((8, 8), np.float64), address=ImageAddress.CLAMP,
                  filter=ImageFilter.POINT)
    types = [infer_ctype(image), infer_ctype(np.zeros(8, np.float64))]
    translator = FunctionTranslator(read_image, types, "metal", lambda name: None,
                                    {}, is_kernel=True, launch_backend="metal")
    with pytest.raises(SyntaxError) as refused:
        translator.translate()
        translator.render_kernels("k")
    message = str(refused.value)
    assert "no Metal texture type" in message
    assert "float/half/int/uint" in message
    assert "cuda, opencl or python" in message


def test_a_structure_argument_is_a_device_const_pointer() -> None:
    """A structured array travels as `device const T*`, with the typedef ahead.

    MSL needs the record type before the pointer that names it, and it needs the
    macro prelude before the kernel body. The write order is therefore prelude ->
    typedef block -> kernel, which is what the decorator produces; a `__global`
    qualifier or a missing `typedef` would both fail the Metal compiler.
    """
    record = np.zeros(4, dtype=[("pos", np.float32), ("vel", np.float32)])
    types = [infer_ctype(record), infer_ctype(np.zeros(4, np.float32))]
    translator = FunctionTranslator(structured_add, types, "metal",
                                    lambda name: None, {}, is_kernel=True)
    translator.translate()
    source = "\n".join(piece for _, piece in translator.render_kernels("k"))
    assert "device const _st_" in source
    assert "__global" not in source

    # The record's own fields are the backend's scalar spellings.
    typedefs = translator.render_structure_typedefs()
    assert "float pos;" in typedefs
    assert "float vel;" in typedefs


def test_vector_parameters_and_arithmetic_are_msl() -> None:
    """A vector parameter is `device float4*`, and vector maths stays native.

    MSL has the same vector types OpenCL does, and the scalar type names it uses
    (`uchar`, `ushort`, `uint`, `ulong`, `half`) are exactly the translator's
    internal spellings -- which is why `_device_type` passes them through for
    Metal instead of applying the CUDA renaming. A vector times a scalar is one
    instruction there, so the body keeps `v * 2.0f` rather than expanding per
    component the way CUDA must.
    """
    from pygpgpu import float4

    vectors = np.zeros(4, dtype=float4)
    types = [infer_ctype(vectors) for _ in range(2)]
    translator = FunctionTranslator(vector_scale, types, "metal",
                                    lambda name: None, {}, is_kernel=True)
    translator.translate()
    source = "\n".join(piece for _, piece in translator.render_kernels("k"))
    assert "device float4* src" in source
    assert "device float4* out" in source
    # The multiply is not expanded into make_float4(...) components.
    assert "make_float4" not in source


def test_metal_scalar_type_spellings_are_msl_ones() -> None:
    """The scalar/vector names pass through: MSL spells them as OpenCL does."""
    translator = FunctionTranslator(
        vecadd, [infer_ctype(np.zeros(8, np.float32)) for _ in range(3)],
        "metal", lambda name: None, {}, is_kernel=True)
    expected = {
        "uchar": "uchar", "ushort": "ushort", "uint": "uint",
        "ulong": "ulong", "long": "long", "half": "half", "float": "float",
        "uchar4": "uchar4", "ushort4": "ushort4", "uint4": "uint4",
        "long4": "long4",
    }
    for internal, msl in expected.items():
        assert translator._device_type(internal) == msl, internal
