"""K-06: a write to an input above the loop reaches the device.

The statements above the first magic loop are host code, and python runs them on
the caller's own objects before the launch. The discovery run used to work on
copies for the whole region -- right for the statements *between* two loops (those
run again for real between the passes) and for the tail (it runs again after the
launch) -- but the header has no second run, so a store it carried never reached
the caller's array and the upload carried the bytes the store was meant to change.
The header now runs for real: its stores land before the upload, exactly once.
"""
import numpy as np

from pygpgpu import kernel


def test_a_store_above_the_loop_reaches_the_device(gpu_backend):
    """`x[0] = 10.0` above the loop: the device computes with the stored bytes."""

    @kernel
    def k(x, out):
        x[0] = 10.0
        for i in range(out.shape[0]):
            out[i] = x[i]

    x = np.ones(4, np.float32)
    out = np.zeros(4, np.float32)
    k[gpu_backend](x, out)
    assert out.tolist() == [10.0, 1.0, 1.0, 1.0]


def test_the_store_lands_on_the_callers_array_like_python(gpu_backend):
    """python mutates the caller's array; the device path does the same."""

    @kernel
    def k(x, out):
        x[0] = 10.0
        for i in range(out.shape[0]):
            out[i] = x[i]

    x = np.ones(4, np.float32)
    out = np.zeros(4, np.float32)
    k[gpu_backend](x, out)
    assert x.tolist() == [10.0, 1.0, 1.0, 1.0]


def test_a_read_modify_write_above_the_loop_applies_once(gpu_backend):
    """`x[0] = x[0] + 1.0`: the header runs once, so the increment is one step."""

    @kernel
    def k(x, out):
        x[0] = x[0] + 1.0
        for i in range(out.shape[0]):
            out[i] = x[i]

    x = np.ones(4, np.float32)
    out = np.zeros(4, np.float32)
    k[gpu_backend](x, out)
    assert out.tolist() == [2.0, 1.0, 1.0, 1.0]
    assert x.tolist() == [2.0, 1.0, 1.0, 1.0]


def test_the_python_backend_still_runs_the_body():
    """The interpreter backend was always python's own answer."""

    @kernel
    def k(x, out):
        x[0] = 10.0
        for i in range(out.shape[0]):
            out[i] = x[i]

    x = np.ones(4, np.float32)
    out = np.zeros(4, np.float32)
    k["python"](x, out)
    assert out.tolist() == [10.0, 1.0, 1.0, 1.0]
    assert x.tolist() == [10.0, 1.0, 1.0, 1.0]


def test_a_value_bound_above_the_loop_still_travels(gpu_backend):
    """A header binding reads the stored bytes, the way python's would."""

    @kernel
    def k(x, out):
        x[0] = 10.0
        first = x[0]
        for i in range(out.shape[0]):
            out[i] = first + x[i]

    x = np.ones(4, np.float32)
    out = np.zeros(4, np.float32)
    k[gpu_backend](x, out)
    # python: first = 10.0, so out[i] = 10.0 + x[i] with x[0] already 10.0.
    assert out.tolist() == [20.0, 11.0, 11.0, 11.0]


def test_a_two_pass_body_still_applies_gap_stores_between_passes(gpu_backend):
    """The between-passes stores keep their real run: applied once, in python's order."""

    @kernel
    def k(x, out):
        x[0] = 10.0
        for i in range(out.shape[0]):
            out[i] = x[i]
        x[1] = 20.0
        for i in range(out.shape[0]):
            out[i] = out[i] + x[i]

    x = np.ones(4, np.float32)
    out = np.zeros(4, np.float32)
    k[gpu_backend](x, out)
    # python: header x[0]=10; pass 1 out = [10,1,1,1]; gap x[1]=20; pass 2 out += x.
    assert out.tolist() == [20.0, 21.0, 2.0, 2.0]
