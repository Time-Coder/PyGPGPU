"""A shadowed ASCII render from one ``@kernel`` body.

The whole frame -- camera ray, nearest hit, shadow ray and Lambert shading -- runs inside
the per-pixel work item of ``render``. No ray batches are staged in Python: ``out_image``
is the only output, and ``np.ndindex(out_image.shape[0], out_image.shape[1])`` is the
work-item dispatch. With CUDA the body is compiled as an OptiX raygen program on the RT
cores; the same body on the ``python`` backend is the interpreter's serial oracle, so the
script prints both frames and their largest per-pixel difference.

Run it::

    python examples/27_rt_shadow_rays.py
"""
from __future__ import annotations

from math import cos, radians, sin
from typing import Tuple

import numpy as np

from pygpgpu import float3, kernel, list_devices, rt

WIDTH, HEIGHT = 64, 36
_RAMP = " .:-=+*#%@"
#: The direction *toward* the light: mostly overhead, a little forward and to the right, so the
#: cube's top and its two camera-facing sides catch different amounts of it and its shadow lands
#: on the floor just below and behind it.
_LIGHT = np.array([0.30, 0.90, 0.34], np.float32)
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)
#: Camera direction, normalized, and the orthographic camera's world scale.
_CAMERA_DIR = np.array([0.0, -0.30, -1.0], np.float32)
_CAMERA_DIR = _CAMERA_DIR / np.linalg.norm(_CAMERA_DIR)
_CAMERA_Z = 3.6
_TOP_Y = 2.0
_PIXEL = 0.0611


@kernel
def render(out_image, scene, lx, ly, lz, dx, dy, dz, cam_z, top_y, half_width, pixel):
    for y, x in np.ndindex(out_image.shape[0], out_image.shape[1]):
        ox = -half_width + x * pixel
        oy = top_y - y * pixel
        origin = float3(ox, oy, cam_z)
        direction = float3(dx, dy, dz)
        h = scene.trace(origin, direction)
        if h:
            shadow_origin = float3(
                h.position[0] + h.normal[0] * 5e-3,
                h.position[1] + h.normal[1] * 5e-3,
                h.position[2] + h.normal[2] * 5e-3)
            blocked = scene.trace_any(shadow_origin, float3(lx, ly, lz), 1e-3, 12.0)
            lambert = h.normal[0] * lx + h.normal[1] * ly + h.normal[2] * lz
            if lambert < 0.0:
                lambert = 0.0
            albedo = 0.85 if h.inst_id == 0 else 0.60
            lit = 0.0 if blocked else 1.0
            out_image[y, x] = albedo * (0.10 + 0.90 * lambert * lit)
        else:
            # The rows that miss both surfaces look past the floor's far edge; the backdrop
            # stays dark so the cube's third visible face remains readable in ASCII.
            out_image[y, x] = 0.05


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
    """A tilted cube floating over a floor: the shape that shows a cast shadow."""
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


def _render_frame(backend: str) -> np.ndarray:
    """Render the frame with the one kernel body on ``backend``."""
    out_image = np.zeros((HEIGHT, WIDTH), np.float32)
    half_width = (WIDTH - 1) * _PIXEL * 0.5
    render[backend](out_image, _scene(), float(_LIGHT[0]), float(_LIGHT[1]),
                    float(_LIGHT[2]), float(_CAMERA_DIR[0]), float(_CAMERA_DIR[1]),
                    float(_CAMERA_DIR[2]), _CAMERA_Z, _TOP_Y, half_width, _PIXEL)
    return out_image


def _frame(luminance: np.ndarray) -> str:
    levels = np.clip((luminance * (len(_RAMP) - 1)).round().astype(np.int32),
                     0, len(_RAMP) - 1)
    return "\n".join("".join(_RAMP[level] for level in row) for row in levels)


def main() -> None:
    reference = _render_frame("python")
    print(_frame(reference))

    if not any(selector.startswith("cuda:") for selector in list_devices()):
        print("\nno cuda device; the interpreter frame is above.")
        return
    on_rt_cores = _render_frame("cuda")
    print()
    print(_frame(on_rt_cores))
    print(f"largest per-pixel difference from the interpreter: "
          f"{float(np.abs(on_rt_cores - reference).max()):.6f}")


if __name__ == "__main__":
    main()
