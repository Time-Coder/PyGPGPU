"""K-10 and K-11: the internal TypeError and the helper's unknown default.

K-10: `def k(out, *, v)` and `def k(*arrays)` raised `TypeError: 'arguments'
object is not iterable` on devices, because the translator's own refusal
passed the ast node as `SyntaxError`'s second positional argument -- python
expects a 4-tuple there and tried to iterate the node. The refusal now
carries the kinds that refuse and a proper position. The refusal fires at
the kernel's FIRST CALL (the translation), not at decoration.

K-11: a helper's defaulted parameter the call site omits left the defaulted
name unbound ("unknown name 's'"); the call site now binds the default's own
type and carries its C literal. A helper's keyword-only parameter refuses
with the same kinds message (it hits the same refusal inside the helper's
own translation).
"""
import numpy as np
import pytest

from pygpgpu import kernel


def test_k10_keyword_only_is_refused_with_kinds(gpu_backend):
    """`def k(out, *, v)` refuses at the first call, with the kind named."""
    @kernel
    def k(out, *, v):
        for i in range(out.shape[0]):
            out[i] = v

    with pytest.raises(SyntaxError, match="keyword-only"):
        k[gpu_backend](np.zeros(4, np.float32), v=2.0)


def test_k10_varargs_is_refused_with_kinds(gpu_backend):
    """`def k(*arrays)` refuses with `*args` named."""
    @kernel
    def k(*arrays):
        for i in range(arrays[0].shape[0]):
            arrays[0][i] = 1.0

    with pytest.raises(SyntaxError, match=r"\*args"):
        k[gpu_backend](np.zeros(4, np.float32))


def test_k10_the_refusal_raises_a_real_SyntaxError(gpu_backend):
    """The error is a SyntaxError, not the internal TypeError it used to be."""
    @kernel
    def k(out, *, v):
        for i in range(out.shape[0]):
            out[i] = v

    with pytest.raises(SyntaxError):
        k[gpu_backend](np.zeros(4, np.float32), v=2.0)


def test_k11_a_helper_default_binds_and_runs(gpu_backend):
    """`helper_default(a[i])` reads `s=3.0` from the helper's own default."""
    def helper_default(x, s=3.0):
        return x + s

    @kernel
    def k(a, out):
        for i in range(out.shape[0]):
            out[i] = helper_default(a[i])

    out = np.zeros(4, np.float32)
    k[gpu_backend](np.full(4, 1.0, np.float32), out)
    np.testing.assert_array_equal(out, np.full(4, 4.0, dtype=np.float32))


def test_k11_a_spelled_argument_overrides_the_default(gpu_backend):
    """A call site that spells the argument is a different monomorphized body."""
    def helper_scaled(x, s=3.0):
        return x + s

    @kernel
    def k(a, out):
        for i in range(out.shape[0]):
            out[i] = helper_scaled(a[i], 10.0)

    out = np.zeros(4, np.float32)
    k[gpu_backend](np.full(4, 1.0, np.float32), out)
    np.testing.assert_array_equal(out, np.full(4, 11.0, dtype=np.float32))


def test_k11_an_int_default_binds_too(gpu_backend):
    """An int default renders as its own C literal."""
    def helper_offset(x, base=4):
        return x + base

    @kernel
    def k(a, out):
        for i in range(out.shape[0]):
            out[i] = helper_offset(a[i])

    out = np.zeros(4, np.int32)
    k[gpu_backend](np.full(4, 1, np.int32), out)
    np.testing.assert_array_equal(out, np.full(4, 5, dtype=np.int32))


def test_k11_an_omitted_argument_without_default_is_refused(gpu_backend):
    """A helper whose omitted parameter carries no default refuses by name."""
    def helper_strict(x, s):
        return x + s

    @kernel
    def k(a, out):
        for i in range(out.shape[0]):
            out[i] = helper_strict(a[i])  # ty: ignore[missing-argument]

    with pytest.raises(SyntaxError, match="omits 's'"):
        k[gpu_backend](np.full(4, 1.0, np.float32), np.zeros(4, np.float32))


def test_k11_a_helper_kwonly_refuses_with_kinds(gpu_backend):
    """The helper's own keyword-only parameter hits the same refusal."""
    def helper_kwonly(x, *, s):
        return x + s

    @kernel
    def k(a, out):
        for i in range(out.shape[0]):
            out[i] = helper_kwonly(a[i], s=2.0)

    with pytest.raises(SyntaxError, match="keyword-only"):
        k[gpu_backend](np.full(4, 1.0, np.float32), np.zeros(4, np.float32))
