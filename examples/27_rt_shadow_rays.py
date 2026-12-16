"""Where ``rt.trace_optix`` lives: the render loop, not a kernel body.

``trace_optix`` launches a raygen program of its own, so it is called from ordinary Python --
a batch in, a batch of ``Hit`` records out. A frame is therefore staged, and each stage is a
batch:

    camera rays  --(trace_optix)--> hits
    hit points   --(trace_optix, tmax = light distance)--> shadow rays
    shading      --(numpy over the flat arrays, or a @kernel)--> pixels

That is the same shape a path tracer has (one batch per bounce), and it is why the RT-core
spelling is a host call: every batch's size is known before the launch, and the code that
turns a hit into the next ray is the caller's own.

Two things about the record make the shading stage possible without a second traversal: the
normal is the surface's own (face-forwarded against the ray that hit it), and ``uv`` is the
hit's barycentrics. Both are what ``trace``'s device helper fills, so a shading pass reads the
same fields whichever tracer produced them.

The script renders a 64x36 frame twice -- once on the RT cores, once with the interpreter's
``trace_linear`` -- and prints both, so the RT path is checked against a reference that shares
no code with it.

Run it::

    python examples/27_rt_shadow_rays.py
"""
from __future__ import annotations

from math import cos, radians, sin
from typing import Tuple

import numpy as np

from pygpgpu import rt

WIDTH, HEIGHT = 64, 36
_RAMP = " .:-=+*#%@"
#: The direction *toward* the light: mostly overhead, a little forward and to the right, so the
#: cube's top and its two camera-facing sides catch different amounts of it and its shadow lands
#: on the floor just below and behind it.
_LIGHT = np.array([0.30, 0.90, 0.34], np.float32)


def _rotate(pitch: float, yaw: float) -> np.ndarray:
    """A rotation matrix: ``yaw`` about y, then ``pitch`` about x."""
    p, y = radians(pitch), radians(yaw)
    about_y = np.array([
        [cos(y), 0.0, sin(y)],
        [0.0, 1.0, 0.0],
        [-sin(y), 0.0, cos(y)],
    ], np.float32)
    about_x = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cos(p), -sin(p)],
        [0.0, sin(p), cos(p)],
    ], np.float32)
    return about_y @ about_x


def _transform(rotation: np.ndarray, offset: "Tuple[float, float, float]") -> np.ndarray:
    """The 4x4 instance matrix for ``rotation`` plus a translation."""
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.array(offset, np.float32)
    return matrix


def _scene() -> rt.Scene:
    """A tilted cube floating over a floor: the shape that shows a cast shadow.

    ``rt.samples.quad()`` is a ``z = 0`` plane, so the floor is that quad turned a quarter turn
    about x -- which puts it in the ``y = 0`` plane with its normal pointing up -- and then
    lowered. Left unrotated it would be a backdrop wall behind the cube, and a shadow ray from it
    would travel through the cube instead of across a surface.
    """
    body_vertices, body_indices = rt.samples.cube()
    body = rt.Triangles(np.ascontiguousarray(body_vertices * np.float32(1.1)),
                        body_indices)

    quad_vertices, quad_indices = rt.samples.quad()
    floor = rt.Triangles(np.ascontiguousarray(quad_vertices * np.float32(2.5)), quad_indices)
    # (x, y, z) -> (x, z, -y): the plane's normal +z becomes +y, and its extents move to x/z.
    turn_floor = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], np.float32)
    return rt.Scene([rt.Instance(body, transform=_transform(_rotate(-15.0, -30.0),
                                                           (0.0, 0.20, 0.0)), id=0),
                     rt.Instance(floor, transform=_transform(turn_floor, (0.0, -1.0, 0.0)),
                                 id=1)])


_PIXEL = 0.0611


def _camera() -> "Tuple[np.ndarray, np.ndarray]":
    """One orthographic ray per pixel, looking slightly down from ``z = 3.6``.

    Pixels are ``_PIXEL`` world units, so the frame is square. Rows above ``y = 0.83`` reach the
    floor past its far edge, which is where the sky shows through. The rows start high because
    the view is oblique: a point close to the camera projects well above one at the same height
    further away, so the cube's near top corner is the highest thing in the frame.
    """
    half_width = (WIDTH - 1) * _PIXEL * 0.5
    columns = np.linspace(-half_width, half_width, WIDTH, dtype=np.float32)
    rows = np.linspace(2.0, 2.0 - (HEIGHT - 1) * _PIXEL, HEIGHT, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(columns, rows)
    origins = np.stack([grid_x.ravel(), grid_y.ravel(),
                        np.full(grid_x.size, 3.6, np.float32)], axis=1)
    direction = np.array([0.0, -0.30, -1.0], np.float32)
    direction /= np.linalg.norm(direction)
    directions = np.tile(direction, (origins.shape[0], 1))
    return origins, directions


def _raytrace(trace_batch) -> np.ndarray:
    """The frame's luminance, with ``trace_batch`` doing both ray passes."""
    scene = _scene()
    light = _LIGHT / np.linalg.norm(_LIGHT)

    origins, directions = _camera()
    primary = trace_batch(scene, origins, directions)

    hit = primary["hit"] > 0.5
    normals = primary["normal"]
    lambert = np.clip((normals * light[None, :]).sum(axis=1), 0.0, 1.0)
    # A different albedo per instance: the cube and the floor would otherwise shade alike
    # wherever their normals happen to match.
    albedo = np.where(primary["inst_id"] == 0, 0.85, 0.60).astype(np.float32)

    # A shadow ray starts just off the surface and stops at the light: `tmax` is what makes a
    # blocker beyond the light count as no occlusion at all.
    inside = np.flatnonzero(hit)
    shadow_origins = primary["position"][inside] + normals[inside] * 5e-3
    shadow_directions = np.tile(light, (inside.size, 1))
    shadow = trace_batch(scene, shadow_origins, shadow_directions, tmax=12.0)

    lit = np.zeros(hit.size, np.float32)
    lit[inside] = 1.0 - (shadow["hit"] > 0.5).astype(np.float32)
    shade = albedo * (0.10 + 0.90 * lambert * lit)

    # The rows that miss both surfaces look past the floor's far edge. The backdrop is kept dark
    # on purpose: the cube's third visible face is dimmer than the other two, and at a sky
    # brightness near it the face would vanish into the background in this ASCII rendering.
    sky = 0.02 + 0.11 * (np.arange(HEIGHT, dtype=np.float32) / max(HEIGHT - 1, 1))[::-1]
    luminance = np.where(hit, shade, np.repeat(sky, WIDTH))
    return luminance.reshape(HEIGHT, WIDTH)


def _frame(luminance: np.ndarray) -> str:
    levels = np.clip((luminance * (len(_RAMP) - 1)).round().astype(np.int32),
                     0, len(_RAMP) - 1)
    return "\n".join("".join(_RAMP[level] for level in row) for row in levels)


def main() -> None:
    reference = _raytrace(rt.trace_linear)
    print(_frame(reference))

    usable, reason = rt.optix_trace.available()
    print(f"\n{WIDTH}x{HEIGHT} = {WIDTH * HEIGHT} camera rays, then one shadow batch")
    if not usable:
        print(f"rt.trace_optix is unavailable here ({reason}); the reference frame is above.")
        return

    on_rt_cores = _raytrace(rt.optix_trace.trace_optix)
    print()
    print(_frame(on_rt_cores))
    print(f"largest per-pixel difference from the reference: "
          f"{float(np.abs(on_rt_cores - reference).max()):.6f}")


if __name__ == "__main__":
    main()
