"""A vector cannot be a condition: refuse it, and name the reduction (K-24).

A vector comparison is component-wise, so `a == b` answers an `int3`; a vector has no
`__bool__` of its own, and python falls back to `__len__`, which for a vector is its
component count and never zero. So on the oracle `if a == b:` and `if a != b:` are BOTH
always true -- the condition cannot discriminate. Every device backend instead emitted the
C comparison on a structure type and failed in the COMPILER, with the generated source named
and no translation-time message.

This is what Taichi and Warp do too: neither lets a vector be a condition, and both require
an explicit reduction -- Taichi's `Vector` carries `.all()` / `.any()` for exactly that
reason. Reading a component (`c = a < b; c.x`) already worked on every backend and still does.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel


@kernel
def vector_in_if(out):
    for i in range(1):
        a = float3(1, 2, 3)
        b = float3(1, 2, 3)
        if a == b:
            out[0] = 1.0


@kernel
def vector_in_ternary(out):
    for i in range(1):
        a = float3(1, 2, 3)
        b = float3(1, 2, 3)
        out[0] = 1.0 if a == b else 0.0


@kernel
def vector_in_while(out):
    for i in range(1):
        a = float3(1, 2, 3)
        b = float3(1, 2, 3)
        n = 0
        while a == b:
            n += 1
            if n > 2:
                break
        out[0] = float(n)


@kernel
def component_read(out):
    for i in range(1):
        a = float3(1, 2, 3)
        b = float3(1, 2, 3)
        c = a == b
        if c.x:
            out[0] = 1.0


@kernel
def component_wise_test(out):
    for i in range(1):
        a = float3(1, 2, 3)
        b = float3(1, 2, 3)
        if a.x == b.x and a.y == b.y and a.z == b.z:
            out[0] = 1.0


@pytest.mark.parametrize("kernel_object", [vector_in_if, vector_in_ternary, vector_in_while],
                         ids=["if", "ternary", "while"])
def test_a_vector_condition_is_refused_at_translation(gpu_backend, kernel_object):
    """The refusal must come from the translator, not from a device compiler."""
    with pytest.raises(SyntaxError) as caught:
        kernel_object[gpu_backend](np.zeros(1, dtype=np.float32))
    message = str(caught.value)
    assert "cannot be used as a condition" in message, message
    assert "component" in message, (
        "the message must name the reduction a body can write today")


def test_reading_a_component_still_works(gpu_backend):
    """`c = a == b; if c.x:` was already correct on every backend and stays legal."""
    out = np.zeros(1, dtype=np.float32)
    component_read[gpu_backend](out)
    assert out[0] == 1.0


def test_a_component_wise_test_still_works(gpu_backend):
    """The explicit reduction spelling works and answers python's value."""
    out = np.zeros(1, dtype=np.float32)
    component_wise_test[gpu_backend](out)
    assert out[0] == 1.0


def test_the_oracle_agrees_that_the_condition_never_discriminates():
    """Why the refusal exists: python's own answer for both spellings is True.

    `int3` has `__len__` but no `__bool__`, so its truth is `len != 0`, which is always
    true -- `a == b` and `a != b` take the same branch.
    """
    a = float3(1, 2, 3)
    b = float3(1, 2, 3)
    assert bool(a == b) is True
    assert bool(a != b) is True
    assert not hasattr(type(a == b), "__bool__")
