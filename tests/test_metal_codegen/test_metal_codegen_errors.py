"""The errors tests, split out of `test_metal_codegen.py`.

The subject is errors.
"""
from __future__ import annotations

from _helpers.test_metal_codegen_helpers import (
    _compile_with_stub,
    body_with_unknown_call,
)

import numpy as np
import pytest
from pygpgpu.kernel.decorator import infer_ctype
from pygpgpu.kernel.translator import FunctionTranslator


def test_a_translation_error_names_the_file_and_line() -> None:
    """A refused body reports where the offending name is, not a generated excerpt.

    The translator parses a copy of the function's source, so a position it reports
    has to be mapped back to the file the user wrote. The check below triggers the
    commonest refusal -- an unknown function in the body -- and asserts the message
    carries both the name and the real line of the file.
    """
    import inspect

    line_of_call = None
    source_lines, first_line = inspect.getsourcelines(body_with_unknown_call)
    for offset, text in enumerate(source_lines):
        if "unknown_device_function" in text:
            line_of_call = first_line + offset
            break
    assert line_of_call is not None

    with pytest.raises(SyntaxError) as refused:
        _compile_with_stub(body_with_unknown_call)
    message = str(refused.value)

    assert "unknown_device_function" in message
    # The reported position is the caller's file and the line the name sits on.
    assert f"line {line_of_call}" in message, message
    assert "test_metal_codegen" in message


@pytest.mark.parametrize("case,expectation", [
    ("image_double", ("cuda, opencl or python", "no Metal texture type")),
], ids=["double image"])
def test_a_refusal_names_a_usable_alternative(case, expectation) -> None:
    """Every refusal says why, and which backends do work.

    A message that only said "not supported" would leave a caller with nowhere to go.
    Each of these carries both halves: the reason the generated code would be wrong,
    and the backends that implement it. The pair is checked together because either
    half alone makes the message unhelpful.
    """
    def double_image_body(img, out):
        for i in range(out.shape[0]):
            out[i] = img[i, 0]

    from pygpgpu.image import Image, ImageAddress, ImageFilter
    image_type = infer_ctype(Image(np.zeros((8, 8), np.float64),
                                   address=ImageAddress.CLAMP,
                                   filter=ImageFilter.POINT))

    array = np.zeros(8, np.float32)
    translator = FunctionTranslator(
        {"image_double": double_image_body}[case],
        [image_type, infer_ctype(array)],
        "metal", lambda name: None, {}, is_kernel=True)
    with pytest.raises(SyntaxError) as refused:
        translator.translate()
        # The channel-scalar refusal lives in the parameter declaration, so the
        # render is what carries it.
        translator.render_kernels("k")
    message = str(refused.value)
    reason, backup = expectation
    assert reason in message, message[:120]
    assert backup in message, message[:120]
