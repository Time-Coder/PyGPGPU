"""A kernel body that launches another kernel (CUDA's dynamic parallelism).

This is the one feature that needs a *device-code link*: the child kernel is resolved
through the device runtime, which NVRTC does not link in, so a source that nests a launch
is built by nvcc instead. Everything else keeps using NVRTC, and the tests below therefore
mark CUDA specifically rather than going through `gpu_backend`.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from pygpgpu import get_global_id, kernel
from conftest import requires_backend


@kernel
def child(out: np.ndarray):
    """Doubles its index into ``out``; launched from inside another kernel."""
    out[get_global_id(0)] = get_global_id(0) * 2


@kernel
def parent(out: np.ndarray):
    """A work item launches ``child`` over the same span."""
    child[(out.shape[0], 1)](out)


@kernel
def parent_with_group(out: np.ndarray):
    """The bracket's second entry is the local work size."""
    child[(out.shape[0] // 4, 4)](out)


@kernel
def two_children(first: np.ndarray, second: np.ndarray):
    """Two launches of one kernel: the definition is shared, not duplicated."""
    child[(first.shape[0], 1)](first)
    child[(second.shape[0], 1)](second)


def test_a_kernel_can_launch_a_kernel():
    """The child's writes come back, so the device-side launch really ran."""
    requires_backend('cuda')
    out = np.zeros(8, dtype=np.int32)
    parent["cuda"](out)
    np.testing.assert_array_equal(out, np.arange(8, dtype=np.int32) * 2)


@kernel
def magic_child(a: np.ndarray, out: np.ndarray):
    """A *magic-loop* child: its extent is a derived parameter, not the body's own bound."""
    for i in range(out.shape[0]):
        out[i] = a[i] * 2.0


@kernel
def magic_parent(a: np.ndarray, out: np.ndarray):
    """A magic-loop child launched from device code must forward its extent."""
    magic_child[(out.shape[0], 1)](a, out)


def test_a_magic_loop_child_gets_its_extent_forwarded():
    """The child's signature ends with `int _out_shape0`, and the launch has to supply it.

    A gid-style child states its work size in the bracket and derives nothing, which is why
    this case was not covered: the extent parameters are the magic loop's, and a device-side
    launch that omits them is a C compile error ("too few arguments in function call") far
    from the line that caused it.
    """
    requires_backend('cuda')
    a = np.arange(8, dtype=np.float32)
    out = np.zeros(8, dtype=np.float32)
    magic_parent["cuda"](a, out)
    np.testing.assert_allclose(out, a * 2.0)


def test_a_magic_loop_child_forwards_the_extent_of_a_renamed_argument():
    """The argument names need not match: the child's extent follows the parent's array."""
    requires_backend('cuda')
    a = np.arange(6, dtype=np.float32)
    out = np.zeros(6, dtype=np.float32)

    @kernel
    def renamed_child(source, target):
        for i in range(target.shape[0]):
            target[i] = source[i] + 1.0

    @kernel
    def renamed_parent(left, right):
        renamed_child[(right.shape[0], 1)](left, right)

    renamed_parent["cuda"](a, out)
    np.testing.assert_allclose(out, a + 1.0)


def test_a_nested_launch_takes_a_work_size_and_a_group():
    """`child[(n // local, local)]` splits the same span, exactly as a host launch would."""
    requires_backend('cuda')
    out = np.zeros(8, dtype=np.int32)
    parent_with_group["cuda"](out)
    np.testing.assert_array_equal(out, np.arange(8, dtype=np.int32) * 2)


def test_two_launches_of_one_kernel_share_its_definition():
    """Both arrays are filled, and the child is emitted once rather than per call site."""
    requires_backend('cuda')
    first = np.zeros(4, dtype=np.int32)
    second = np.zeros(4, dtype=np.int32)
    two_children["cuda"](first, second)
    np.testing.assert_array_equal(first, np.arange(4, dtype=np.int32) * 2)
    np.testing.assert_array_equal(second, np.arange(4, dtype=np.int32) * 2)


def test_the_interpreter_runs_a_nested_launch_too():
    """A serial run has no device to launch onto, so the call is just a call."""
    requires_backend('cuda', 'hip', 'opencl')
    out = np.zeros(8, dtype=np.int32)
    parent["python"](out)
    np.testing.assert_array_equal(out, np.arange(8, dtype=np.int32) * 2)


@pytest.mark.parametrize("backend", ["opencl", "hip"])
def test_a_backend_without_nested_launch_says_so(backend):
    """OpenCL has no nested-launch statement, and HIP does not offer it here."""
    requires_backend('cuda', 'hip', 'opencl')
    with pytest.raises(SyntaxError) as caught:
        parent[backend](np.zeros(8, dtype=np.int32))
    message: str = str(caught.value)
    assert "dynamic parallelism" in message


def test_a_kernel_called_without_a_work_size_is_refused():
    """A child with no in-body domain has nothing for a device launch to derive a size from.

    That is the gid-style child (`out[get_global_id(0)]`): its domain is named outside the
    body -- by `@kernel(domain=...)`, which a device-side launch cannot consult -- so a bare
    call stays the "called a kernel as a helper" mistake. A *magic-loop* child does derive a
    size, and a bare call of it is a launch (see the tests below).
    """
    requires_backend('cuda')

    @kernel
    def calls_a_kernel_as_a_helper(out: np.ndarray):
        child(out)

    with pytest.raises(SyntaxError) as caught:
        calls_a_kernel_as_a_helper["cuda"](np.zeros(4, dtype=np.int32))
    message: str = str(caught.value)
    assert "launch" in message
    assert "work size" in message


@kernel
def sized_child(a: np.ndarray, out: np.ndarray):
    """A child that declares its own domain with a magic loop."""
    for i in range(out.shape[0]):
        out[i] = a[i] * 3.0


def test_a_bare_child_launch_derives_its_work_size():
    """A bracket-less device launch is sized from the child's own magic loop.

    The same body called from the host needs no bracket either, because its loop states the
    extent. Requiring one in device code only made the two spellings of one kernel disagree.
    """
    requires_backend('cuda')
    a = np.arange(8, dtype=np.float32)
    out = np.zeros(8, dtype=np.float32)

    @kernel
    def bare_parent(a: np.ndarray, out: np.ndarray):
        sized_child(a, out)

    bare_parent["cuda"](a, out)
    np.testing.assert_allclose(out, a * 3.0)


def test_a_bare_child_launch_and_a_bracketed_one_agree():
    """The two spellings are one launch: the derived size equals the written one."""
    requires_backend('cuda')
    a = np.arange(6, dtype=np.float32)
    derived = np.zeros(6, dtype=np.float32)
    written = np.zeros(6, dtype=np.float32)

    @kernel
    def bare_parent(a: np.ndarray, out: np.ndarray):
        sized_child(a, out)

    @kernel
    def bracketed_parent(a: np.ndarray, out: np.ndarray):
        sized_child[(out.shape[0], 1)](a, out)

    bare_parent["cuda"](a, derived)
    bracketed_parent["cuda"](a, written)
    np.testing.assert_allclose(derived, written)
    np.testing.assert_allclose(derived, a * 3.0)


def test_a_device_selector_in_a_child_launch_is_ignored_with_a_warning():
    """The device is already running, so a selector there cannot choose anything.

    It is *ignored*, not refused: `child["cuda"][(n,)](...)` is the spelling a reader may
    carry over from a host launch site, and the child runs wherever the parent is running
    anyway. The warning names the selector so the dead argument is not silent.
    """
    requires_backend('cuda')
    from pygpgpu.kernel.translator.nested_launch import NestedLaunchWarning

    @kernel
    def parent_with_selector(out: np.ndarray):
        child["cuda"][(out.shape[0], 1)](out)

    out = np.zeros(8, dtype=np.int32)
    with pytest.warns(NestedLaunchWarning, match="no effect on the child"):
        parent_with_selector["cuda"](out)
    np.testing.assert_array_equal(out, np.arange(8, dtype=np.int32) * 2)


def test_a_plain_child_launch_warns_nothing():
    """The supported spelling stays silent: the warning is only about a dead selector."""
    requires_backend('cuda')
    from pygpgpu.kernel.translator.nested_launch import NestedLaunchWarning

    out = np.zeros(8, dtype=np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", NestedLaunchWarning)
        parent["cuda"](out)
    np.testing.assert_array_equal(out, np.arange(8, dtype=np.int32) * 2)


def test_a_selector_without_a_work_size_is_refused():
    """Ignoring the selector leaves no geometry at all, so that case still has to be named."""
    requires_backend('cuda')

    @kernel
    def selector_only(out: np.ndarray):
        child["cuda"](out)

    with pytest.raises(SyntaxError) as caught:
        selector_only["cuda"](np.zeros(4, dtype=np.int32))
    assert "work size" in str(caught.value)


def test_a_nested_launch_ignores_a_backend_selector_with_a_warning():
    """The device is already running, so a selector there is ignored rather than honoured.

    It used to be refused. Ignoring it (and warning) is the friendlier reading: the child
    runs wherever the parent runs, so the dead argument costs nothing, and a reader who
    carried the spelling over from a host launch site gets a warning that names it.
    """
    requires_backend('cuda', 'opencl')
    from pygpgpu.kernel.translator.nested_launch import NestedLaunchWarning

    @kernel
    def picks_a_backend(out: np.ndarray):
        child["opencl"][(out.shape[0], 1)](out)

    out = np.zeros(8, dtype=np.int32)
    with pytest.warns(NestedLaunchWarning, match="cannot|no effect"):
        picks_a_backend["cuda"](out)
    np.testing.assert_array_equal(out, np.arange(8, dtype=np.int32) * 2)

