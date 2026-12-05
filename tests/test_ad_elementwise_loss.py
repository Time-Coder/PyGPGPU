"""`k.grad(loss="out")` on an ELEMENT-WISE loss: the seed lands per index (K-31).

The element-wise loss is the most ordinary spelling of a loss -- one value per sample --
and the form accepts it, but the seed used to land in SLOT 0 of the named buffer, so an
element-wise loss's contributions never reached it and the gradient came back all zero on
EVERY backend, the python oracle included. The call returns normally, so a training loop
reads "a gradient of zero" as a converged model.

What this pins:

- `out[i] = f(x[i])` with `loss="out"` answers `df/dx[i]` for every element, and the
  oracle agrees with the device -- the zero was the oracle's too, so the fix is verified
  by the two sides agreeing, not by a device agreeing with the oracle.
- The two spellings that already worked must not change: `loss="return"` on a carried
  scalar, and `loss="out"` on a one-slot accumulator written with `+=`. A one-element
  loss buffer keeps reading as the scalar it is.
- `Tape().backward(out)` takes the same path and seeds `ones` into the loss's cotangent
  buffer; the per-index landing is what makes that seed reach the gradient.
- A value the CALLER left in the loss buffer is ignored: `loss="out"` means
  `d(sum(out))/dx`. Per-element weights have their own spelling (`vjp` /
  `pullback(weight)`), which is what Taichi and Warp both do -- Warp overwrites the loss
  adjoint with 1.0 and takes weights through a separate `grads=` mapping, and Taichi's
  tape requires a 0-D loss and makes the caller set the weights explicitly for
  `kernel.grad()`. A stale buffer silently becoming the weights would be a new wrong
  answer, not a feature.
"""
from __future__ import annotations

import numpy as np
import pytest

import pygpgpu.numpy as gnp
from pygpgpu import Tape, kernel

X = np.array([0.5, 1.0, -1.5, 2.0], dtype=np.float32)
# d/dx of x * x
WANT = np.array([1.0, 2.0, -3.0, 4.0], dtype=np.float32)


@kernel
def elementwise_sumsq(x, out):
    for i in range(out.shape[0]):
        out[i] = x[i] * x[i]
    return out


@kernel
def accumulator_sumsq(x, out):
    for i in range(x.shape[0]):
        out[0] += x[i] * x[i]
    return out


@kernel
def carried_sumsq(x):
    total = 0.0
    for i in range(x.shape[0]):
        total += x[i] * x[i]
    return total


def _host(value: object) -> np.ndarray:
    """The plain numpy view of a gnp array, its device bytes pulled home.

    `np.asarray` on a device-resident gnp array does NOT sync (numpy skips the subclass's
    `__array__`), so reading a gradient without this answers stale host bytes.
    """
    if isinstance(value, gnp.ndarray):
        value._ensure_host_bytes()
        return value.view(np.ndarray)
    return np.asarray(value)


def test_an_element_wise_loss_answers_a_per_index_gradient(backend):
    """The defect itself: every element's contribution must reach the gradient."""
    grads = elementwise_sumsq.grad(loss="out", wrt=["x"])[backend](
        X, np.zeros(4, dtype=np.float32))
    np.testing.assert_allclose(_host(grads[0]), WANT, rtol=1e-5)


def test_the_element_wise_gradient_is_not_all_zero(backend):
    """The shape that hid the bug: the call answered normally, with zeros."""
    grads = elementwise_sumsq.grad(loss="out", wrt=["x"])[backend](
        X, np.zeros(4, dtype=np.float32))
    assert np.any(np.abs(_host(grads[0])) > 0.0), (
        "an all-zero gradient is the K-31 answer, not a converged one")


def test_a_one_slot_accumulator_still_answers_the_scalar(backend):
    """A working spelling that must not change: `out[0] += ...` under `loss="out"`."""
    grads = accumulator_sumsq.grad(loss="out", wrt=["x"])[backend](
        X, np.zeros(1, dtype=np.float32))
    np.testing.assert_allclose(_host(grads[0]), WANT, rtol=1e-5)


def test_a_carried_scalar_still_answers_the_scalar(backend):
    """The other working spelling: `loss="return"` on a carried scalar."""
    grads = carried_sumsq.grad(loss="return", wrt=["x"])[backend](X)
    np.testing.assert_allclose(_host(grads[0]), WANT, rtol=1e-5)


@pytest.mark.parametrize("prefill", [0.0, 1.0, 7.0, -3.5])
def test_a_value_the_caller_left_in_the_loss_buffer_is_ignored(backend, prefill):
    """`loss="out"` means `d(sum(out))/dx`: the form seeds ones itself.

    A caller-supplied value must not become a per-element weight; weights have their own
    spelling (`vjp` / `pullback(weight)`), which is what Taichi and Warp both do.
    """
    out = np.full(4, prefill, dtype=np.float32)
    grads = elementwise_sumsq.grad(loss="out", wrt=["x"])[backend](X, out)
    np.testing.assert_allclose(_host(grads[0]), WANT, rtol=1e-5)


def test_the_tape_takes_the_same_per_index_path(gpu_backend):
    """`Tape().backward(out)` seeds ones into the loss's cotangent buffer."""
    x = gnp.array(X)
    x.requires_grad = True
    out = gnp.zeros(4, np.float32)
    with Tape() as tape:
        elementwise_sumsq[gpu_backend](x, out)
    tape.backward(out)
    np.testing.assert_allclose(_host(x.grad), WANT, rtol=1e-5)


def test_the_element_wise_gradient_matches_the_accumulator_spelling(backend):
    """The two spellings compute the same derivative, so they must agree."""
    elementwise = elementwise_sumsq.grad(loss="out", wrt=["x"])[backend](
        X, np.zeros(4, dtype=np.float32))
    accumulated = accumulator_sumsq.grad(loss="out", wrt=["x"])[backend](
        X, np.zeros(1, dtype=np.float32))
    np.testing.assert_allclose(_host(elementwise[0]), _host(accumulated[0]), rtol=1e-5)


def test_a_one_element_loss_buffer_reads_as_the_scalar_it_is(backend):
    """A 1-element element-wise store is the scalar spelling; it must keep working."""
    grads = elementwise_sumsq.grad(loss="out", wrt=["x"])[backend](
        X[:1], np.zeros(1, dtype=np.float32))
    np.testing.assert_allclose(_host(grads[0]), WANT[:1], rtol=1e-5)
