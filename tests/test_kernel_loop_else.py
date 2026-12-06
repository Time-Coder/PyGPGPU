"""`for ... else` is refused by naming the construct, not a race (K-28).

A `for ... else` refused with "this variable is one location shared by every work item ...
so a plain store here races". That is the wrong cause. The else block is simply not
translated at all: `_visit_for` emits `for (...) { body }` and never reads `orelse`, so the
block would be DROPPED silently -- and its stores reach the carried-scalar scan through
`ast.walk`, which is where the race message came from.

So the construct is refused FIRST, with the construct named and the flag rewrite a body can
write today. Taichi draws the same line ("Taichi does not support else clause in for
statements"), and the python backend runs the body as written, so the oracle still answers
the construct and only a device refuses.

An EMPTY else block is python's no-op and stays legal, the same line the AD walk draws.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import kernel


@kernel
def for_else_serial(a):
    out = np.zeros((1,), dtype=np.float32)
    found = 0.0
    for j in range(4):
        if a[j] < 0:
            found = 1.0
            break
    else:
        found = 2.0
    out[0] = found


@kernel
def while_else_serial(a):
    out = np.zeros((1,), dtype=np.float32)
    found = 0.0
    j = 0
    while j < 4:
        if a[j] < 0:
            found = 1.0
            break
        j += 1
    else:
        found = 2.0
    out[0] = found


@kernel
def for_else_above_loop(a):
    out = np.zeros((4,), dtype=np.float32)
    for j in range(4):
        if a[j] < 0:
            break
    else:
        out[0] = 9.0
    for i in range(out.shape[0]):
        out[i] += a[i]
    return out


@kernel
def for_empty_else(a):
    total = 0.0
    for j in range(4):
        total += a[j]
    else:
        pass
    return total


@pytest.mark.parametrize("kernel_object,kind",
                         [(for_else_serial, "for"), (while_else_serial, "while"),
                          (for_else_above_loop, "for")],
                         ids=["for-serial", "while-serial", "for-above-loop"])
def test_a_loop_else_is_refused_naming_the_construct(gpu_backend, kernel_object, kind):
    """The refusal names the construct, not a race that is not there."""
    with pytest.raises(SyntaxError) as caught:
        kernel_object[gpu_backend](np.array([1.0, -2.0, 3.0, 4.0], dtype=np.float32))
    message = str(caught.value)
    assert "`else` block" in message and kind in message, message
    assert "not supported" in message, message
    assert "shared by every work item" not in message, (
        "the refusal still names a race that does not exist")


def test_the_oracle_runs_the_construct_as_written():
    """The python backend is python: the else block runs when the loop did not break."""
    out = np.zeros((1,), dtype=np.float32)
    hit = np.zeros((1,), dtype=np.float32)

    @kernel
    def oracle(a, out):
        found = 0.0
        for j in range(4):
            if a[j] < 0:
                found = 1.0
                break
        else:
            found = 2.0
        out[0] = found

    oracle["python"](np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), out)
    oracle["python"](np.array([1.0, -2.0, 3.0, 4.0], dtype=np.float32), hit)
    assert out[0] == 2.0 and hit[0] == 1.0


def test_an_empty_else_block_stays_legal(gpu_backend):
    """`else: pass` is python's no-op and carries no stores to misread."""
    answer = for_empty_else[gpu_backend](np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    assert answer == 10.0


def test_the_flag_rewrite_matches_python(gpu_backend):
    """The spelling the message names works on every backend and answers python's value.

    The walk has to sit *inside* a work item: a top-level `for` is the dispatch (see
    `dispatch_domain`), so a top-level `found = 1.0` inside it stores into one location
    every work item shares -- the race the carried-scalar check refuses. Nested under the
    one-element shape dispatch, `found` is per-item scratch and `break` leaves the real C
    loop, which is what the refusal's message asks for.
    """
    @kernel
    def flag_rewrite(a, out):
        for i in range(out.shape[0]):
            found = 0.0
            for j in range(4):
                if a[j] < 0:
                    found = 1.0
                    break
            if found == 0.0:
                found = 2.0
            out[i] = found

    for values, expected in (([1.0, 2.0, 3.0, 4.0], 2.0), ([1.0, -2.0, 3.0, 4.0], 1.0)):
        a = np.array(values, dtype=np.float32)
        reference = np.zeros((1,), dtype=np.float32)
        flag_rewrite["python"](a, reference)
        got = np.zeros((1,), dtype=np.float32)
        flag_rewrite[gpu_backend](a, got)
        assert reference[0] == expected
        assert got[0] == reference[0], f"'{gpu_backend}' answered {got[0]}, the oracle {reference[0]}"
