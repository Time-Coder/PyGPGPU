# The device-presence floor: a run that silently skipped every device test is a signal.
#
# On the development machine the suite runs CUDA/HIP/OpenCL for real. On a machine with
# no GPU runtime every device-parameterized test skips -- correctly, per test -- and the
# summary stays green while roughly a hundred files' device paths went unexercised.
# Two mechanisms keep that visible instead of silent:
#
# - `conftest.pytest_terminal_summary` always prints which backends were probed, so
#   any run's report says what actually ran;
# - this one test fails the run when `PYGPGPU_REQUIRE_DEVICE=1` and no device backend
#   was probed. That variable is what a hardware runner (Tier 1) sets, so a GPU that
#   disappears -- a driver update, a drained node -- fails loudly instead of returning
#   a green, all-skipped report. Everywhere else the test skips, which is why Tier-0
#   CI needs no environment plumbing at all.
from __future__ import annotations

import os

import pytest

from conftest import AVAILABLE_BACKENDS


def test_a_device_backend_is_present_when_the_runner_requires_one():
    """Fail a run that demanded a device and probed none; skip everywhere else."""
    if AVAILABLE_BACKENDS:
        return
    if os.environ.get("PYGPGPU_REQUIRE_DEVICE") != "1":
        pytest.skip("no device backend, and this run does not require one")
    pytest.fail(
        "PYGPGPU_REQUIRE_DEVICE=1 but no device backend was probed: the runner's GPU "
        "is gone (a driver update, a drained node) -- the suite would be green with "
        "every device test skipped")
