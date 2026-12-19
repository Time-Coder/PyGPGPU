"""The fpga backend's context: the per-device handle the shared launch code asks for.

The other backends' contexts own pools of queues/streams (CUDA streams, OpenCL command
queues, Metal queue pool). An HLS kernel has one serial loop inside its circuit and the
XRT runtime is driven per launch, so a context here only remembers the device and answers
the few operations the shared launch path calls: `sync()` is a no-op (a launch blocks
until the circuit finishes its work loop) and `make_current()` is a no-op too.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .devices import Device


class Context:
    """The per-device state the shared launch code expects on a context."""

    def __init__(self, device:"Device")->None:
        self._device:"Device" = device

    @property
    def device(self)->"Device":
        return self._device

    def make_current(self)->None:
        """No-op: there is no per-thread device binding for the fpga runtime."""

    def sync(self)->None:
        """No-op: a launch blocks until the circuit finished its work loop."""


__all__ = ["Context"]
