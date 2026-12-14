"""Ray tracing: a scene a ``@kernel`` body traverses with ``trace`` / ``trace_any``.

The kernel-visible surface is two functions and the values they carry::

    from pygpgpu import trace, trace_any
    from pygpgpu import rt

    @kernel
    def shade(out, scene, ro, rd):
        for i in range(out.shape[0]):
            h = trace(scene, ro[i], rd[i])
            if h:
                out[i] = h.t
            else:
                out[i] = -1.0

    geom = rt.Triangles(vertices, indices)          # adopted or copied, see Triangles
    scene = rt.Scene([rt.Instance(geom, transform=M, id=0)])
    shade(out, scene, ro, rd)

The host side is ``rt.Triangles`` / ``rt.Instance`` / ``rt.Scene``; there is no build or
update step -- a launch reconciles the scene and rebuilds or refits what changed. The
device side is ``trace`` (nearest hit, answering an :class:`rt.Hit`) and ``trace_any``
(any occluding hit, answering a bool). See ``docs/rt-plan.md`` for the contract.
"""
from __future__ import annotations

from .hit import MISS, Hit, Ray, hit_dtype, miss
from .instance import IDENTITY, Instance
from .reconcile import Action, SceneState
from .scene import Scene
from .trace_api import trace_linear
from .triangles import INDEX_DTYPE, VERTEX_DTYPE, Triangles
from . import optix_trace, samples

__all__ = [
    "MISS", "Action", "Hit", "IDENTITY", "INDEX_DTYPE", "Instance", "Ray", "Scene",
    "SceneState", "Triangles", "VERTEX_DTYPE", "hit_dtype", "miss", "optix_trace",
    "samples", "trace_linear",
]
