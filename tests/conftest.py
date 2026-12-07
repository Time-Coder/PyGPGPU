"""Shared fixtures for the @kernel feature tests.

The device backends are optional: every test that needs one is parameterized over the
backends this machine actually has, and the `python` backend always takes part so the
suite still exercises the launch semantics on a machine without a GPU.
"""
from __future__ import annotations

import pytest


DEVICE_BACKENDS: "tuple[str, ...]" = ("cuda", "hip", "metal", "opencl")


def _probe() -> "list[str]":
    """Backends with at least one device, in the documented probe order."""
    from pygpgpu.kernel.decorator import _probe_backend

    return [backend for backend in DEVICE_BACKENDS if _probe_backend(backend)]


AVAILABLE_BACKENDS = _probe()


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
