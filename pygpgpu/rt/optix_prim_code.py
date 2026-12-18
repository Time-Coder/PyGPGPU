"""OptiX intersection / closest-hit program source for custom ``rt.Prim`` classes.

For every concrete primitive class of a scene whose manifest lists custom primitives,
this module writes two OptiX programs:

* ``__intersection__prim_<scene>_<class>`` -- transforms the world ray into the
  primitive's local space with the packed inverse matrix, calls the compiled Python
  ``intersect`` (or ``any_hit`` when the ray carries OptiX's terminate-on-first-hit
  flag, i.e. ``trace_any``), converts the local hit's normal back to world space,
  and reports it with ``optixReportIntersection``.  The five attribute registers carry
  the world normal (three words) and the surface coordinate ``uv`` (two words).
* ``__closesthit__prim_<scene>_<class>`` -- writes the eight payload slots the
  generated raygen unpacks into an ``rt.Hit``: distance, the user primitive id,
  world normal, hit flag, ``uv`` and the ninth payload's instance-id override.

The programs index the per-scene primitive arrays through the launch ``Params``
block by the primitive index within the scene's custom acceleration structure.
"""
from __future__ import annotations

from typing import Dict, List, Sequence


class OptixPrimCallback:
    """The name, return type and shape arguments of one compiled callback."""

    __slots__ = ("name", "return_type", "shape_args")

    def __init__(self, name: str, return_type: str,
                 shape_args: Sequence[str]) -> None:
        self.name = name
        self.return_type = return_type
        self.shape_args = tuple(str(arg) for arg in shape_args)


def intersection_entry(scene_index: int, class_index: int) -> str:
    return f"__intersection__prim_{scene_index}_{class_index}"


def closesthit_entry(scene_index: int, class_index: int) -> str:
    return f"__closesthit__prim_{scene_index}_{class_index}"


def _inv_local_ray(lines: List[str], ray_name: str, inv_expr: str) -> None:
    lines.extend([
        "    const float3 world_o = optixGetWorldRayOrigin();",
        "    const float3 world_d = optixGetWorldRayDirection();",
        f"    const float* inv = {inv_expr};",
        f"    {ray_name} ray;",
        "    ray.origin = make_float3("
        "inv[0] * world_o.x + inv[1] * world_o.y + inv[2] * world_o.z + inv[3], "
        "inv[4] * world_o.x + inv[5] * world_o.y + inv[6] * world_o.z + inv[7], "
        "inv[8] * world_o.x + inv[9] * world_o.y + inv[10] * world_o.z + inv[11]);",
        "    float ldx = inv[0] * world_d.x + inv[1] * world_d.y + inv[2] * world_d.z;",
        "    float ldy = inv[4] * world_d.x + inv[5] * world_d.y + inv[6] * world_d.z;",
        "    float ldz = inv[8] * world_d.x + inv[9] * world_d.y + inv[10] * world_d.z;",
        "    float lscale = sqrtf(ldx * ldx + ldy * ldy + ldz * ldz);",
        "    if (lscale > 0.0f) { ldx /= lscale; ldy /= lscale; ldz /= lscale; }",
        "    else { lscale = 1.0f; }",
        "    ray.direction = make_float3(ldx, ldy, ldz);",
        "    ray.tmin = optixGetRayTmin() * lscale;",
        "    ray.tmax = optixGetRayTmax() * lscale;",
    ])


def _callback_arguments(scene: str, class_index: int, attrs: Sequence[object],
                        shape_args: Sequence[str]) -> str:
    args: List[str] = []
    for attr in attrs:
        name = getattr(attr, "name")
        stride = int(getattr(attr, "stride"))
        args.append(
            f"(params._rt_prim_arr_{scene}_{class_index}_{name} + (p * {stride}))")
    args.extend(shape_args)
    return (", " + ", ".join(args)) if args else ""


def _class_program(scene: str, scene_index: int, spec: object,
                   struct_names: Dict[int, str],
                   callbacks: Dict[object, OptixPrimCallback],
                   ray_name: str, prim_hit_name: str) -> str:
    index = int(getattr(spec, "index"))
    attrs = getattr(spec, "array_attrs")
    intersect = callbacks[(index, "intersect")]
    any_hit = callbacks[(index, "any_hit")]
    struct_name = struct_names[index]
    extra = _callback_arguments(scene, index, attrs, intersect.shape_args)
    any_extra = _callback_arguments(scene, index, attrs, any_hit.shape_args)
    is_lines: List[str] = [
        f'extern "C" __global__ void {intersection_entry(scene_index, index)}()',
        "{",
        "    const unsigned int p = optixGetPrimitiveIndex();",
    ]
    _inv_local_ray(is_lines, ray_name, f"params._rt_prim_inv_{scene} + (p * 16)")
    is_lines.extend([
        f"    const {struct_name}* self = "
        f"(const {struct_name}*)(params._rt_prim_data_{scene}_{index} + p);",
        "    const unsigned int ray_flags = optixGetRayFlags();",
        "    if ((ray_flags & OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT) != 0u)",
        "    {",
        f"        if ({any_hit.name}(self, &ray{any_extra}))",
        "            optixReportIntersection(optixGetRayTmin(), 0u, "
        "0u, 0u, 0u, 0u, 0u);",
        "        return;",
        "    }",
        f"    const {prim_hit_name} h = {intersect.name}(self, &ray{extra});",
        "    if (h._hit == 0u)",
        "        return;",
        "    const float t = h.t / lscale;",
        "    if (t < optixGetRayTmin() || t > optixGetRayTmax())",
        "        return;",
        "    float nx = inv[0] * h.normal.x + inv[4] * h.normal.y + inv[8] * h.normal.z;",
        "    float ny = inv[1] * h.normal.x + inv[5] * h.normal.y + inv[9] * h.normal.z;",
        "    float nz = inv[2] * h.normal.x + inv[6] * h.normal.y + inv[10] * h.normal.z;",
        "    const float nlen = sqrtf(nx * nx + ny * ny + nz * nz);",
        "    if (nlen > 0.0f) { nx /= nlen; ny /= nlen; nz /= nlen; }",
        "    if (nx * world_d.x + ny * world_d.y + nz * world_d.z > 0.0f)",
        "    { nx = -nx; ny = -ny; nz = -nz; }",
        "    optixReportIntersection(t, 0u, __float_as_uint(nx), "
        "__float_as_uint(ny), __float_as_uint(nz), "
        "__float_as_uint(h.uv.x), __float_as_uint(h.uv.y));",
        "}",
    ])
    ch_lines: List[str] = [
        f'extern "C" __global__ void {closesthit_entry(scene_index, index)}()',
        "{",
        "    const unsigned int p = optixGetPrimitiveIndex();",
        "    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));",
        f"    optixSetPayload_1(params._rt_prim_pid_{scene}[p]);",
        "    optixSetPayload_2(optixGetAttribute_0());",
        "    optixSetPayload_3(optixGetAttribute_1());",
        "    optixSetPayload_4(optixGetAttribute_2());",
        "    optixSetPayload_5(1u);",
        "    optixSetPayload_6(optixGetAttribute_3());",
        "    optixSetPayload_7(optixGetAttribute_4());",
        f"    optixSetPayload_8(params._rt_prim_inst_{scene}[p]);",
        "}",
    ]
    return "\n".join(is_lines + ch_lines)


def build_prim_programs(scene: str, scene_index: int,
                        classes: Sequence[object],
                        struct_names: Dict[int, str],
                        callbacks: Dict[object, OptixPrimCallback],
                        ray_name: str, prim_hit_name: str) -> str:
    """The complete IS/CH program source for one scene's custom primitive classes."""
    programs = [_class_program(scene, scene_index, spec, struct_names, callbacks,
                               ray_name, prim_hit_name)
                for spec in classes]
    return "\n\n".join(programs) if programs else ""


__all__ = ["OptixPrimCallback", "build_prim_programs", "closesthit_entry",
           "intersection_entry"]
