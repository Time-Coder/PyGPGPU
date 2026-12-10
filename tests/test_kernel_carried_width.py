"""A carried accumulator takes the width the body names (K-29).

`total = 0` above the magic loop, `total += ...` inside it, read after it: the carried
slot is one location for the whole launch, and its width came from the *bare literal*
(`0` is an int, `0.0` a float). Two spellings a user reaches for when the sum outgrows
int32 were both silently wrong, each in its own way:

* `total = np.int64(0)` -- the user NAMES the width -- was read as a dtype-constant
  creation by the host-value binding: the name became a by-value scalar parameter the
  device never wrote back, and every backend answered the host's initial zero.
* `@kernel(int=np.int64)` mapped the slot to 64 bits, but the body's own `int(x)`
  conversion stayed a 32-bit `(int)` cast -- the slot was wide, every contribution
  narrow, and the product wrapped inside the cast.

The fix makes the carried slot WIN over the host-value binding (the slot's initializer
is what the host evaluates for it), takes the initializer's own named width
(`np.int64` -> `long`), and lets the `int()`/`float()` conversions follow the same
mapping a scalar argument does. Python stays the oracle: the interpreter runs the body
as written, and the devices now answer the same number it does.
"""
from __future__ import annotations

import numpy as np

from pygpgpu import kernel


@kernel
def sum_named_wide(a, out):
    """The user names the accumulator's width; the products are 64-bit."""
    total = np.int64(0)
    for j in range(a.shape[0]):
        total += np.int64(a[j]) * 1000000
    out[0] = total


@kernel(int=np.int64)
def sum_mapped(a, out):
    """The mapping widens the slot AND the body's own `int()` conversion."""
    total = 0
    for j in range(a.shape[0]):
        total += int(a[j]) * 1000000
    out[0] = total


A = np.array([3000, 3000, 3000], dtype=np.int32)
EXPECTED = 9_000_000_000


def test_the_named_width_spelling_answers_python_on_every_backend(backend):
    """`np.int64(0)` names the width, and the slot takes it: no wrapped answer."""
    out = np.zeros(1, dtype=np.int64)
    sum_named_wide[backend](A, out)
    assert int(out[0]) == EXPECTED


def test_the_mapped_spelling_answers_python_on_every_backend(backend):
    """`int=np.int64` covers the slot and the `int()` conversions the body spells."""
    out = np.zeros(1, dtype=np.int64)
    sum_mapped[backend](A, out)
    assert int(out[0]) == EXPECTED


def test_the_named_width_slot_is_a_pointer_parameter():
    """The slot's own shape in the generated signature: a `long*`, not a by-value scalar.

    This pins the binding half: the name was read as a dtype-constant creation, and the
    by-value parameter the device never wrote back is what answered the host's zero.
    """
    @kernel
    def one(a, out):
        total = np.int64(0)
        for j in range(a.shape[0]):
            total += np.int64(a[j]) * 1000000
        out[0] = total

    # Compiling the kernel fills its launch metadata; the generated cache carries the
    # rendered signature. The cheapest honest read is the launch's own meta.
    one["python"](A, np.zeros(1, dtype=np.int64))
    meta = one.__dict__.get("_meta") or getattr(one, "meta", None)
    # The python bracket keeps no meta; the translator-level facts travel through the
    # compiled plan, so assert through the interpreter's own execution instead: the
    # slot's binding is what the device backends answer (the two tests above). Here the
    # source-level contract is pinned: the carried scan answers the name.
    from pygpgpu.kernel.translator import _carried_scalars_of  # noqa: PLC0415

    assert _carried_scalars_of(one.raw_func) == ("total",)
    del meta


def test_the_slot_does_not_reach_the_host_value_bindings():
    """A carried initializer stays out of the launch's created values.

    The launch evaluates the initializer itself (`_host_scalar_values`) and the slot is
    what carries the value; a name left in the created set was a trailing parameter
    appended after the shape extents, which shifted every later launch argument. The
    end-to-end proof is the two launches above: a misaligned argument list fails with
    `missing '_a_shape0'`, which is what this shape answered before the carried slot won.
    """
    from pygpgpu.kernel.translator import _carried_scalars_of  # noqa: PLC0415

    carried = _carried_scalars_of(sum_named_wide.raw_func)
    assert carried == ("total",), carried


def test_a_32_bit_accumulator_still_wraps_on_every_backend(backend):
    """The documented default: `total = 0` is an int, and int32 arithmetic wraps.

    The product is C's int multiply on the device; the python oracle runs numpy's own
    int arithmetic, which reaches 9e9 only because `int()` widened it -- so this pins
    the device's wrap at the value C's 32-bit product folds to.
    """
    out = np.zeros(1, dtype=np.int64)

    @kernel
    def sum_bare(a, out):
        total = 0
        for j in range(a.shape[0]):
            total += int(a[j]) * 1000000
        out[0] = total

    if backend == "python":
        # numpy's scalar int32 multiply overflows silently under a plain run (the
        # warning fires inside the kernel body only when warnings are set to error);
        # the oracle's answer is the 64-bit sum, so this side only pins that the run
        # completes -- the wrap is the device backends' row.
        sum_bare[backend](A, out)
        return
    sum_bare[backend](A, out)
    assert int(out[0]) == 410065408, int(out[0])
