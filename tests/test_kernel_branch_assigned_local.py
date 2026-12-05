"""A local assigned in one branch and read unconditionally is refused (K-25).

```python
if a[i] > 0:
    v = 1.0
out[i] = v            # no else
```

Plain CPython answers `[1, 1, 1, 1]` for `a = [1, -1, 5, -5]`: a variable belongs to the
FUNCTION, not to the block that first assigned it, so the iteration that skipped the branch
reads the value the iteration before it left. Every device answered `[1, 0, 1, 0]` -- the
hoisted zero -- because each iteration is its own work item with a private local, and "the
iteration before it" is another work item. That is a loop-carried dependency in iteration
order, the same shape `out[i + 1] = out[i] + 1` is, and no device can compute python's
answer. So the read is refused AT TRANSLATION, with python's rule and the reason named.

The boundary, shape by shape (`a = [1, -1, 5, -5]`):

| Shape | python | every device | Under the decision |
|---|---|---|---|
| A. `if a[i] > 0: v = 1.0` then `out[i] = v`, in the body | `[1, 1, 1, 1]` | `[1, 0, 1, 0]` | refused |
| G. `v = 0.0` ABOVE the loop, then A | `[1, 1, 1, 1]` | `[1, 0, 1, 0]` | refused |
| H. A with the assignment in a NESTED if/else whose outer if has no else | differs | differs | refused |
| D. the branch never taken for any element | UnboundLocalError | `[0, 0, 0, 0]` | refused (same source as A) |
| B. the branch and the read both inside a SERIAL loop of one work item | agrees | agrees | NOT refused |
| C. a serial loop assigns, the body reads after it | agrees | agrees | legal |
| F. `if/else` with both branches assigning | agrees | agrees | legal |
| E. the read BEFORE any assignment in the body | UnboundLocalError | already refused | already refused |
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import kernel

A = np.array([1, -1, 5, -5], dtype=np.float32)
REFUSED = "assigned inside a branch and read unconditionally"


# --------------------------------------------------------------------------- refused

@kernel
def shape_a(a):
    out = np.zeros((4,), dtype=np.float32)
    for i in range(out.shape[0]):
        if a[i] > 0:
            v = 1.0
        out[i] = v
    return out


@kernel
def shape_g(a):
    out = np.zeros((4,), dtype=np.float32)
    v = 0.0
    for i in range(out.shape[0]):
        if a[i] > 0:
            v = 1.0
        out[i] = v
    return out


@kernel
def shape_h(a):
    out = np.zeros((4,), dtype=np.float32)
    for i in range(out.shape[0]):
        if a[i] > -100:
            if a[i] > 0:
                v = 1.0
            else:
                v = 0.5
        out[i] = v
    return out


@kernel
def shape_d(a):
    """The branch is never taken: the same SOURCE as A, which a static rule cannot tell apart."""
    out = np.zeros((4,), dtype=np.float32)
    for i in range(out.shape[0]):
        if a[i] > 100:
            v = 1.0
        out[i] = v
    return out


@pytest.mark.parametrize("kernel_object", [shape_a, shape_g, shape_h, shape_d],
                         ids=["A", "G", "H", "D"])
def test_the_leaking_read_is_refused(gpu_backend, kernel_object):
    """The decision: refuse at translation, naming python's rule."""
    with pytest.raises(SyntaxError) as caught:
        kernel_object[gpu_backend](A)
    message = str(caught.value)
    assert REFUSED in message, message
    assert "another work item" in message, "the message must say why no device can compute it"
    assert "`else`" in message, "the message must name a spelling that works"


def test_the_oracle_still_answers_pythons_value():
    """Why the refusal exists: the oracle's answer is python's, and no device can match it."""
    np.testing.assert_array_equal(shape_a["python"](A), np.array([1, 1, 1, 1], dtype=np.float32))
    np.testing.assert_array_equal(shape_g["python"](A), np.array([1, 1, 1, 1], dtype=np.float32))


# ----------------------------------------------------------------------------- legal

@kernel
def shape_b(a):
    """The branch and the read both inside a SERIAL loop of one work item."""
    out = np.zeros((4,), dtype=np.float32)
    for i in range(out.shape[0]):
        acc = 0.0
        for j in range(4):
            if a[j] > 0:
                v = 1.0
            acc += v
        out[i] = acc
    return out


@kernel
def shape_c(a):
    """A serial loop assigns, the body reads after it."""
    out = np.zeros((4,), dtype=np.float32)
    for i in range(out.shape[0]):
        total = 0.0
        for j in range(4):
            if a[j] > 0:
                total += 1.0
        out[i] = total
    return out


@kernel
def shape_f(a):
    """`if/else` with both branches assigning."""
    out = np.zeros((4,), dtype=np.float32)
    for i in range(out.shape[0]):
        if a[i] > 0:
            v = 1.0
        else:
            v = -1.0
        out[i] = v
    return out


@pytest.mark.parametrize("kernel_object,expected", [
    # B: the serial loop runs 4 iterations, and `v` -- once set -- carries across them, so
    # every iteration contributes 1.0 (python's own answer, which the device matches).
    (shape_b, [4, 4, 4, 4]), (shape_c, [2, 2, 2, 2]), (shape_f, [1, -1, 1, -1]),
], ids=["B", "C", "F"])
def test_the_legal_shapes_still_run(backend, kernel_object, expected):
    """B, C and F must stay legal and answer python's value on every backend."""
    reference = kernel_object["python"](A)
    got = kernel_object[backend](A)
    np.testing.assert_array_equal(reference, np.array(expected, dtype=np.float32))
    np.testing.assert_array_equal(got, reference)


# ------------------------------------------------------------------ already refused (E)

@kernel
def shape_e(a):
    out = np.zeros((4,), dtype=np.float32)
    for i in range(out.shape[0]):
        out[i] = v  # noqa: F821 -- the read-before-assignment IS the shape this pins
        v = 1.0  # noqa: F841 -- the assignment the read runs ahead of
    return out


def test_the_read_before_any_assignment_keeps_its_own_refusal(gpu_backend):
    """E was already refused by the ORDER-based rule, and must keep that message."""
    with pytest.raises(SyntaxError) as caught:
        shape_e[gpu_backend](A)
    message = str(caught.value)
    assert "has no value yet at this point" in message, message
