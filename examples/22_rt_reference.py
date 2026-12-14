"""A tiny CPU ray tracer over ``rt.Scene`` -- the reference image the device will match.

This is not the device path and does not claim to be: it walks the scene with the same
oracle the ``python`` backend uses, so a render here proves the *scene model* (geometry,
transforms, ids, the hit contract) produces a sensible image. The device backends are
expected to reproduce it within a floating-point tolerance, which is what makes "the
kernel ran" distinguishable from "the acceleration structure is right".

Run it as a script to write ``rt_reference.png`` next to it::

    python examples/22_rt_reference.py
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from pygpgpu import rt
from pygpgpu.rt import oracle


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """A world-to-camera rotation whose columns are right, up and backward."""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, forward)
    return np.stack([right, true_up, forward], axis=0)


def primary_rays(width: int, height: int, eye: np.ndarray, rotation: np.ndarray,
                 fov_deg: float = 45.0) -> "Tuple[np.ndarray, np.ndarray]":
    """One ray per pixel, from a pinhole at ``eye`` looking down the rotation's forward."""
    aspect = width / float(height)
    half = np.tan(np.radians(fov_deg) * 0.5)
    xs = (np.arange(width) + 0.5) / width * 2.0 - 1.0
    ys = 1.0 - (np.arange(height) + 0.5) / height * 2.0
    grid_x, grid_y = np.meshgrid(xs * aspect * half, ys * half)
    camera = np.stack([grid_x.ravel(), grid_y.ravel(), np.ones(grid_x.size)], axis=1)
    directions = camera @ rotation
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    origins = np.repeat(eye[None, :], directions.shape[0], axis=0)
    return origins, directions


def shade_whitted(scene: rt.Scene, origins: np.ndarray, directions: np.ndarray,
                  light: np.ndarray) -> np.ndarray:
    """One lambertian bounce plus a hard shadow, per ray. Returns ``(N, 3)`` colours."""
    colours = np.full((origins.shape[0], 3), 0.05, dtype=np.float32)
    for index in range(origins.shape[0]):
        hit = oracle.trace(scene, origins[index], directions[index])
        if not hit:
            continue
        albedo = 0.75 if int(hit.inst_id) % 2 == 0 else 0.35
        to_light = light - hit.position
        distance = float(np.linalg.norm(to_light))
        direction = to_light / distance
        facing = max(float(np.dot(hit.normal, direction)), 0.0)
        if oracle.trace_any(scene, hit.position + hit.normal * 1e-3, direction,
                            1e-3, distance - 2e-3):
            facing = 0.0
        colours[index] = albedo * (0.1 + 0.9 * facing)
    return colours


def render_reference(width: int = 160, height: int = 120) -> np.ndarray:
    """The reference image: a cube and a rotated cube on a floor, one light."""
    cube_vertices, cube_indices = rt.samples.cube()
    floor_vertices, floor_indices = rt.samples.quad()
    cube = rt.Triangles(cube_vertices, cube_indices)
    floor = rt.Triangles(floor_vertices, floor_indices)
    # A small cube sitting on the floor at x = -0.7, and a mirrored one at x = +0.7.
    lift = np.eye(4, dtype=np.float32)
    lift[:3, 3] = (-0.7, 0.0, 0.5)
    floor_lift = np.eye(4, dtype=np.float32)
    floor_lift[:3, 3] = (0.0, 0.0, -0.5)
    floor_lift[:3, :3] = np.diag([1.5, 1.5, 1.0])
    mirror = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
    mirror[:3, 3] = (0.7, 0.0, 0.5)
    scene = rt.Scene([
        rt.Instance(cube, transform=lift, id=0),
        rt.Instance(cube, transform=mirror, id=1),
        rt.Instance(floor, transform=floor_lift, id=2),
    ])
    eye = np.array([0.0, -4.2, 2.2], dtype=np.float32)
    rotation = look_at(eye, np.array([0.0, 0.0, 0.2], dtype=np.float32),
                       np.array([0.0, 0.0, 1.0], dtype=np.float32))
    origins, directions = primary_rays(width, height, eye, rotation, fov_deg=32.0)
    colours = shade_whitted(scene, origins, directions,
                            np.array([-2.0, -3.0, 4.0], dtype=np.float32))
    return colours.reshape(height, width, 3)


def main() -> None:
    image = render_reference()
    path = "rt_reference.png"
    import imageio.v2 as imageio
    imageio.imwrite(path, (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8))
    print(f"wrote {path} ({image.shape[1]}x{image.shape[0]})")


if __name__ == "__main__":
    main()
