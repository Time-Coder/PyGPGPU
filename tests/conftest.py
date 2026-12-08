"""Shared fixtures for the @kernel feature tests.

The device backends are optional: every test that needs one is parameterized over the
backends this machine actually has, and the `python` backend always takes part so the
suite still exercises the launch semantics on a machine without a GPU.

Metal is quarantined at the SUITE level when the host is a CI macOS runner: the
backend's async machinery (the ObjC bridge, the completion poller, the release
reclaimer) segfaults the interpreter under that runner's paravirtual GPU in four
distinct C-level crash sites (see AGENTS.md, "The macOS suite cell quarantines
metal"), while the metal-smoke job proves the same backend works end to end on
the same runner. The quarantine keys on the paravirtual device NAME, so a real
Apple machine (a dev Mac) still runs everything.
"""
from __future__ import annotations

import os

import pytest


DEVICE_BACKENDS: "tuple[str, ...]" = ("cuda", "hip", "metal", "opencl")


def _probe() -> "list[str]":
    """Backends with at least one device, in the documented probe order."""
    from pygpgpu.kernel.decorator import _probe_backend

    return [backend for backend in DEVICE_BACKENDS if _probe_backend(backend)]


def _metal_quarantined() -> bool:
    """Whether this host is the CI runner whose paravirtual GPU cannot host metal.

    The macOS 15 runner sets `PYGPGPU_RUNNER_PARAVIRTUAL=1` in its suite step --
    an explicit declaration, not a probe: probing metal to LEARN the device name
    is what creates the handles whose release later crashes (see AGENTS.md, "The
    macOS suite cell quarantines metal"). A local repro on a real Mac sets the
    variable by hand; every other machine, a dev Mac included, probes and runs
    metal normally.
    """
    return os.environ.get("PYGPGPU_RUNNER_PARAVIRTUAL", "") == "1"


AVAILABLE_BACKENDS = [b for b in _probe()
                      if not (b == "metal" and _metal_quarantined())]


@pytest.fixture(params=["python"] + AVAILABLE_BACKENDS)
def backend(request):
    """A backend the suite can run on: always `python`, plus the real devices present."""
    return request.param


@pytest.fixture
def gpu_backend(backend):
    """A device backend (skips when the machine has none)."""
    if backend == "python":
        pytest.skip("needs a device backend")
    return backend


@pytest.fixture
def runner(backend):
    """`runner(kernel, *args)` launches on the current backend, bracket included."""

    def launch(kernel_object, *args):
        if backend == "python":
            return kernel_object["python"](*args)
        return kernel_object[backend](*args)

    return launch


def requires_backend(*names: str) -> None:
    """Skip unless at least one of the named backends has a device here.

    The suite's default guard is the `gpu_backend` fixture, which parameterizes and
    skips; some tests instead pin ONE backend through a hardcoded bracket
    (`k["cuda"](...)`, the refusal messages, the printf stream) and cannot take the
    fixture without losing the pin. Those call this at their top: a machine without
    the runtime cannot reach the point the test is about -- the launch fails at the
    driver load, before the translator runs, and the expected refusal or output never
    appears. A single tuple argument is accepted beside plain names, so both
    `requires_backend("cuda")` and `requires_backend(("cuda", "hip"))` spell it. The
    skip names the reason, so an all-skipped CI run reads as such.
    """
    from pygpgpu.kernel.decorator import _probe_backend

    flat: "list[str]" = []
    for name in names:
        if isinstance(name, (tuple, list)):
            flat.extend(name)
        else:
            flat.append(name)
    # A backend the fixture layer already quarantined cannot carry the test: with
    # metal out of AVAILABLE_BACKENDS (the paravirtual runner's flag), naming it
    # here would still PROBE it -- importing the backend and creating the handles
    # whose release later crashes -- for a test that must skip anyway. Filtering
    # keeps "skip when none of the named backends has a device" while never
    # touching the quarantined backend's runtime.
    flat = [name for name in flat if name in AVAILABLE_BACKENDS or name == "python"]
    if not any(_probe_backend(name) for name in flat):
        pytest.skip("needs one of the device backends: " + ", ".join(flat))


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Name the device backends this run actually exercised.

    A green summary on a machine that probed no device backend is exactly the
    silent-skip shape the suite must not pass off as coverage: every
    device-parameterized test skipped, and nothing in the report says so. The line is
    unconditionally printed, so a glance at any run says what ran; turning it into a
    failure is opt-in (`PYGPGPU_REQUIRE_DEVICE=1`, the hardware runners' tripwire --
    see tests/test_device_presence.py).
    """
    if AVAILABLE_BACKENDS:
        terminalreporter.write_line(
            "device backends exercised: " + ", ".join(AVAILABLE_BACKENDS))
    else:
        terminalreporter.write_line(
            "device backends exercised: none -- every device-parameterized test in "
            "this run skipped (the interpreter backend still ran; the hardware "
            "runners set PYGPGPU_REQUIRE_DEVICE=1 to fail on this)")
