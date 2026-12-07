"""An unknown selector names its real cause (K-26).

A misspelled backend used to be read as a device NAME, so the refusal said "no cuda device
matches 'cuuda'" -- on a machine that never asked for cuda, and with nothing saying that no
backend is spelled that way either. The refusal itself is right (nothing matches); the cause
was not named.

A bare device name IS a documented spelling (`k["opencl:gfx1036"]`, `k["gfx1036"]`), so the
fallback that reads the whole string as a device identifier cannot go away. What the message
now adds is the fact that the string is not a backend name either, and which backend this
launch was resolving against.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import kernel
from conftest import requires_backend


@kernel
def selector_probe(x, out):
    for i in range(out.shape[0]):
        out[i] = x[i]


def test_a_misspelled_backend_names_both_facts():
    """The message must say the string is not a backend AND that it was read as a device."""
    requires_backend(("cuda", "hip", "opencl"))
    with pytest.raises(ValueError) as caught:
        selector_probe["cuuda"](np.arange(4, dtype=np.float32),
                                np.zeros(4, dtype=np.float32))
    message = str(caught.value)
    assert "is not a backend name either" in message, message
    assert "read as a device name" in message, message


def test_a_misspelled_backend_still_refuses():
    """The refusal itself must not change: nothing matches, so the call raises."""
    requires_backend(("cuda", "hip", "opencl"))
    with pytest.raises(ValueError):
        selector_probe["nosuchbackend"](np.arange(4, dtype=np.float32),
                                        np.zeros(4, dtype=np.float32))


def test_a_real_backend_selector_still_works(backend):
    """A correct selector is untouched by the message change."""
    if backend == "python":
        pytest.skip("the interpreter has no device selector")
    out = np.zeros(4, dtype=np.float32)
    selector_probe[backend](np.arange(4, dtype=np.float32), out)
    np.testing.assert_array_equal(out, np.arange(4, dtype=np.float32))
