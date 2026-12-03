"""K-17: a method helper's call feeds every declared parameter, in order.

`_bind_omitted_defaults` compared `len(args)` against the callee's FULL
declared signature -- receiver included -- while a method call's `args` list
excludes the receiver (it travels through `self_param`), so the last SUPPLIED
argument was refused as omitted: `self.sample(i, j)` died with "the call of
'sample' omits 'j'". The accounting now adds the declared-but-separately-fed
leading parameters (the receiver, a descriptor accessor's skipped self), and
the receiver-code insertion no longer fires for calls that name no receiver
at all (a plain helper, a descriptor accessor), which had made every such
call from a method kernel one argument too long. A None default (`owner=None`
of a descriptor `__get__`) has no device value and stays unbound, exactly as
before the omitted-default machinery existed.
"""
import ctypes

import numpy as np
import pytest

from pygpgpu import kernel


def test_a_method_helpers_arguments_arrive_in_order(gpu_backend):
    """`self.sample(i, j)` feeds both parameters; nothing is refused."""

    class Grid:
        def sample(self, i: int, j: int) -> float:
            return float(i * 10 + j)

        @kernel
        def draw(self, out: np.ndarray):
            for i, j in np.ndindex(2, 2):
                out[i, j] = self.sample(i, j)

    out = np.zeros((2, 2), np.float32)
    Grid().draw[gpu_backend](out)
    np.testing.assert_array_equal(out, np.array([[0.0, 1.0], [10.0, 11.0]],
                                                dtype=np.float32))


def test_a_classmethod_helpers_arguments_arrive_in_order(gpu_backend):
    """`self.triple(v)` on a classmethod helper: the cls is not an argument."""

    class _WithClassmethodHelper:
        unit = 5.0

        @classmethod
        def triple(cls, v: float) -> float:
            return v * cls.unit

        @kernel
        def run(self, out: np.ndarray):
            for i in range(out.shape[0]):
                out[i] = self.triple(float(i))

    out = np.zeros(3, np.float32)
    _WithClassmethodHelper().run[gpu_backend](out)
    assert out.tolist() == [0.0, 5.0, 10.0]


def test_a_cross_class_classmethod_feeds_its_arguments(gpu_backend):
    """`BUtils.cm(v)` from a kernel body: the foreign cls carries no slot."""

    class BUtils:
        factor = 6.0

        @classmethod
        def cm(cls, v: float) -> float:
            return v * cls.factor

    @kernel
    def k(x, out):
        for i in range(x.shape[0]):
            out[i] = BUtils.cm(x[i])

    out = np.zeros(2, np.float32)
    k[gpu_backend](np.array([1.0, 2.0], np.float32), out)
    assert out.tolist() == [6.0, 12.0]


def test_an_omitted_default_still_binds_at_the_call_site(gpu_backend):
    """The K-11 spelling keeps working beside the K-17 accounting."""

    def helper_default(x, s=3.0):
        return x + s

    @kernel
    def k(x, out):
        for i in range(x.shape[0]):
            out[i] = helper_default(x[i])

    out = np.zeros(2, np.float32)
    k[gpu_backend](np.array([1.0, 2.0], np.float32), out)
    assert out.tolist() == [4.0, 5.0]


def test_a_descriptor_read_and_write_run_the_accessors(gpu_backend):
    """`__get__`/`__set__` feed instance (and value) in the protocol's order."""

    class Doubled:
        def __get__(self, instance, owner=None):
            return instance.a * 10.0

        def __set__(self, instance, value):
            instance.a = value + 1.0

    class Box(ctypes.Structure):
        _fields_ = [("a", ctypes.c_float)]

        doubled = Doubled()

    @kernel
    def k(box, out: np.ndarray):
        for i in range(out.shape[0]):
            box.doubled = 5.0
            out[i] = box.doubled

    box = Box(1.0)
    out = np.zeros(1, np.float32)
    k[gpu_backend](box, out)
    assert float(out[0]) == pytest.approx(60.0)
    assert float(box.a) == pytest.approx(6.0)


def test_a_super_call_feeds_the_base_signature(gpu_backend):
    """`super().sample(i, j)` reaches the base implementation with both args."""

    class Base:
        def sample(self, i: int, j: int) -> float:
            return float(i * 10 + j)

    class Derived(Base):
        def sample(self, i: int, j: int) -> float:
            return super().sample(i, j) + 0.5

        @kernel
        def draw(self, out: np.ndarray):
            for i, j in np.ndindex(2, 2):
                out[i, j] = self.sample(i, j)

    out = np.zeros((2, 2), np.float32)
    Derived().draw[gpu_backend](out)
    np.testing.assert_array_equal(out, np.array([[0.5, 1.5], [10.5, 11.5]],
                                                dtype=np.float32))


def dbl_helper(r, v):
    """A plain module-level helper the receiver is handed to (see the test below)."""
    return r.doubled(v)


def test_a_plain_helper_receiving_the_receiver_runs(gpu_backend):
    """`dbl_helper(self, x[i])`: the receiver is an ordinary first argument.

    The helper is module-level because python itself resolves a method's free
    names through the module globals -- a method cannot see an enclosing
    function's locals, so a local helper here would be a NameError in plain
    python too. The scan follows the helper through the same lookup.
    """

    class Holder:
        gain = 2.0

        def doubled(self, v: float) -> float:
            return v * self.gain

        @kernel
        def run(self, x: np.ndarray, out: np.ndarray):
            for i in range(x.shape[0]):
                out[i] = dbl_helper(self, x[i])

    out = np.zeros(2, np.float32)
    Holder().run[gpu_backend](np.ones(2, np.float32), out)
    assert out.tolist() == [2.0, 2.0]


def test_the_python_backend_still_runs_the_bodies():
    """The interpreter backend keeps running every shape as written."""

    class Grid:
        def sample(self, i: int, j: int) -> float:
            return float(i * 10 + j)

        @kernel
        def draw(self, out: np.ndarray):
            for i, j in np.ndindex(2, 2):
                out[i, j] = self.sample(i, j)

    out = np.zeros((2, 2), np.float32)
    Grid().draw["python"](out)
    np.testing.assert_array_equal(out, np.array([[0.0, 1.0], [10.0, 11.0]],
                                                dtype=np.float32))
