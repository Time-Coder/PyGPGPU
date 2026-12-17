"""The kernel-side ray-tracing builtins: ``trace`` (nearest hit) and ``trace_any`` (shadow).

Both are dual-sided. Inside a ``@kernel`` body the translator recognizes a call by the
function object it resolves to (``builtin_registry``) and emits that backend's traversal;
on the ``python`` backend the body below runs, which is the brute-force oracle in
``pygpgpu.rt.oracle`` -- the same numbers the devices are checked against.

The argument shapes are the contract::

    h  = trace(scene, origin, direction)                     # -> Hit
    h  = trace(scene, origin, direction, 1e-3, 1e30)         # explicit t window
    oc = trace_any(scene, origin, direction, 1e-3, dist)     # -> bool

``scene`` is an ``rt.Scene`` kernel argument; ``origin``/``direction`` are float3 values.
Outside a kernel there is no launch, so ``scene`` is the ordinary host object and the ray
is traversed serially -- the interpreter's answer, not a device one.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ...rt.hit import Hit
    from ...rt.scene import Scene

T_MIN = 1e-3
T_MAX = float("inf")


def trace(scene: "Scene", origin: object, direction: Optional[object] = None,
          tmin: Optional[float] = None, tmax: Optional[float] = None) -> "Hit":
    """The nearest hit of the ray against ``scene``, inside ``[tmin, tmax]``.

    Returns an :class:`rt.Hit`; ``if hit:`` is the miss test. The device backends
    traverse an accelerated structure, the ``python`` backend walks the scene's
    triangles, and both answer the same record (``docs/rt-plan.md``, section 4).
    ``trace(scene, ray)`` accepts an :class:`rt.Ray` instead of origin/direction.
    """
    from ...rt import oracle
    return oracle.trace(scene, origin, direction, tmin, tmax)


def trace_any(scene: "Scene", origin: object, direction: Optional[object] = None,
              tmin: Optional[float] = None, tmax: Optional[float] = None) -> bool:
    """Whether any triangle blocks the ray inside ``[tmin, tmax]`` (a shadow ray)."""
    from ...rt import oracle
    return oracle.trace_any(scene, origin, direction, tmin, tmax)


__all__ = ["trace", "trace_any", "T_MIN", "T_MAX"]
