# The AD walk's object-keyed builtin dispatch.
#
# The walk used to dispatch on the callee's SPELLING (`spell == "atomic_add"`,
# `spell.startswith("get_")`), which refused an aliased `atomic_add` used for the legal
# loss accumulation and let any user helper named `get_*` bypass the value-call check --
# the same defect the translator's `_builtin_call_name` was built to prevent, and the
# rule AGENTS.md states: recognize a builtin by the object the callee resolves to.
# Both pins here are the behavioral halves: the alias works, and the user's own
# `get_*`-named helper is refused as a helper rather than waved through as the builtin.
#
# The store path is pinned too: `loss[0] = <call>(...)` checks its call like any other
# statement -- before this, the loss= form's reverse_store returned before any rule saw
# the call, so a helper read through a store was silently accepted.
import numpy as np
import pytest

import pygpgpu.numpy as gnp
from pygpgpu import atomic_add, kernel


@pytest.fixture
def tracked():
    x = gnp.ones(8, np.float32)
    x.requires_grad = True
    return x


def test_an_aliased_atomic_add_accumulates_the_loss(tracked, gpu_backend):
    acc = atomic_add
    loss = gnp.zeros(1, np.float32)

    @kernel
    def accumulate(x, loss):
        for i in range(x.shape[0]):
            acc(loss, 0, x[i] * 2.0)

    result = accumulate.grad(loss="loss")(tracked, loss)
    assert np.allclose(result[0], [2.0] * 8), result


def test_a_user_get_named_helper_is_theirs_not_the_builtin(tracked):
    loss = gnp.zeros(1, np.float32)

    def get_scale(x):
        return x * 2.0

    @kernel
    def body(x, loss):
        for i in range(x.shape[0]):
            loss[0] = get_scale(x[i])

    # A user helper is refused (no AD rule; the message names grad_for), not silently
    # bypassed as if it were the get_global_id builtin -- which is what the old
    # name-based dispatch did with any `get_*` spelling.
    with pytest.raises(SyntaxError, match="no AD rule"):
        body.grad(loss="loss")(tracked, loss)
