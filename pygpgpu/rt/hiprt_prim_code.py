"""HIP RT native custom-primitive dispatch and traversal code generation.

For a scene carrying ``rt.Prim`` geometry this module writes three pieces into the
generated HIP module:

* ``struct _rt_prim_desc_<scene>_<digest>`` -- the layout of the device descriptor whose
  first word is the dispatch-function pointer the kernel writes before traversal and
  whose remaining words are the device addresses of the packed primitive arrays and
  per-class attribute rows (matching ``prim_pack.descriptor_field_names`` on the host
  side).
* ``__device__ bool _rt_prim_dispatch_<scene>(...)`` -- the callback invoked by the
  module-wide ``intersectFunc`` hook: transforms the scene-space ray into the
  primitive's local space, calls the compiled ``intersect`` (or ``any_hit`` when the
  traversal payload says any-hit mode), converts the local normal back to world space
  and writes the hit record HIP RT consumes.
* ``__device__ __forceinline__ int _rt_prim_hiprt_trace_<scene>(...)`` -- the per-scene
  traversal helper: stores the dispatch pointer in the descriptor, runs a HIP RT scene
  traversal carrying the function table, and fills the uniform hit record.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Dict, List, Tuple

from typing_extensions import Protocol

from .prim_manifest import PrimClassSpec, ScenePrimManifest


class _Callback(Protocol):
    """The compiled device callback name and constant shape arguments."""

    name: str
    shape_args: List[str]


def helper_name(scene: str, manifest: ScenePrimManifest) -> str:
    digest = hashlib.md5((manifest.digest or "0").encode("utf-8")).hexdigest()[:10]
    return f"_rt_prim_hiprt_trace_{scene}_{digest}"


def dispatch_name(scene: str, manifest: ScenePrimManifest) -> str:
    digest = hashlib.md5((manifest.digest or "0").encode("utf-8")).hexdigest()[:10]
    return f"_rt_prim_dispatch_{scene}_{digest}"


def desc_name(scene: str, manifest: ScenePrimManifest) -> str:
    digest = hashlib.md5((manifest.digest or "0").encode("utf-8")).hexdigest()[:10]
    return f"_rt_prim_desc_{scene}_{digest}"


def _descriptor_struct(scene: str, manifest: ScenePrimManifest,
                       struct_names: Dict[int, str],
                       type_text: Callable[[str], str]) -> List[str]:
    name = desc_name(scene, manifest)
    lines: List[str] = [
        f"#ifndef __{name}__",
        f"#define __{name}__",
        f"struct {name} {{",
        "    unsigned long long _dispatch;",
        "    const unsigned int* class_ids;",
        "    const unsigned int* inst;",
        "    const unsigned int* pid;",
        "    const float* inv;",
    ]
    for spec in manifest.classes:
        struct_name = struct_names[spec.index]
        lines.append(f"    const {struct_name}* data_{spec.index};")
        for attr in spec.array_attrs:
            elem = type_text(attr.elem_type)
            lines.append(f"    const {elem}* arr_{spec.index}_{attr.name};")
    lines.extend(["};", f"typedef struct {name} {name};", "#endif"])
    return lines


def _callback_call(scene: str, spec: PrimClassSpec, info: _Callback,
                   struct_names: Dict[int, str], cast_self: str) -> str:
    args: List[str] = [cast_self, "(&_rt_local_ray)"]
    for attr in spec.array_attrs:
        args.append(
            f"(desc->arr_{spec.index}_{attr.name} + (p * {attr.stride}))")
    args.extend(str(arg) for arg in info.shape_args)
    return f"{info.name}({', '.join(args)})"


def _dispatch_body(scene: str, manifest: ScenePrimManifest,
                   struct_names: Dict[int, str],
                   callbacks: Dict[Tuple[int, str], _Callback],
                   ray_name: str, prim_hit_name: str) -> List[str]:
    lines: List[str] = [
        f"__device__ bool {dispatch_name(scene, manifest)}("
        "const void* _rt_desc_raw, const hiprtRay& _rt_ray, void* _rt_payload, "
        "hiprtHit& _rt_hit)",
        "{",
        f"    const {desc_name(scene, manifest)}* desc = "
        f"(const {desc_name(scene, manifest)}*)_rt_desc_raw;",
        "    const unsigned int p = _rt_hit.primID;",
        "    const float* inv = desc->inv + (p * 16);",
        "    const float ox = _rt_ray.origin.x; const float oy = _rt_ray.origin.y; "
        "const float oz = _rt_ray.origin.z;",
        "    const float dx = _rt_ray.direction.x; const float dy = _rt_ray.direction.y; "
        "const float dz = _rt_ray.direction.z;",
        "    float lox = inv[0] * ox + inv[1] * oy + inv[2] * oz + inv[3];",
        "    float loy = inv[4] * ox + inv[5] * oy + inv[6] * oz + inv[7];",
        "    float loz = inv[8] * ox + inv[9] * oy + inv[10] * oz + inv[11];",
        "    float ldx = inv[0] * dx + inv[1] * dy + inv[2] * dz;",
        "    float ldy = inv[4] * dx + inv[5] * dy + inv[6] * dz;",
        "    float ldz = inv[8] * dx + inv[9] * dy + inv[10] * dz;",
        "    float lscale = sqrtf(ldx * ldx + ldy * ldy + ldz * ldz);",
        "    if (lscale > 0.0f) { ldx /= lscale; ldy /= lscale; ldz /= lscale; }",
        "    else { lscale = 1.0f; }",
        f"    {ray_name} _rt_local_ray;",
        "    _rt_local_ray.origin = make_float3(lox, loy, loz);",
        "    _rt_local_ray.direction = make_float3(ldx, ldy, ldz);",
        "    _rt_local_ray.tmin = _rt_ray.minT * lscale;",
        "    _rt_local_ray.tmax = _rt_ray.maxT * lscale;",
        "    const unsigned int cls = desc->class_ids[p];",
        "    const int any_mode = _rt_payload ? (*(const int*)_rt_payload) : 0;",
        "    if (any_mode)",
        "    {",
    ]
    for position, spec in enumerate(manifest.classes):
        info = callbacks[(spec.index, "any_hit")]
        struct_name = struct_names[spec.index]
        cast_self = f"(const {struct_name}*)(desc->data_{spec.index} + p)"
        keyword = "if" if position == 0 else "else if"
        lines.extend([
            f"        {keyword} (cls == {spec.index}u)",
            "        {",
            f"            if ({_callback_call(scene, spec, info, struct_names, cast_self)})",
            "            { _rt_hit.t = _rt_ray.minT; return true; }",
            "            return false;",
            "        }",
        ])
    lines.extend([
        "        return false;",
        "    }",
        f"    {prim_hit_name} h = ({prim_hit_name}{{0}});",
    ])
    for position, spec in enumerate(manifest.classes):
        info = callbacks[(spec.index, "intersect")]
        struct_name = struct_names[spec.index]
        cast_self = f"(const {struct_name}*)(desc->data_{spec.index} + p)"
        keyword = "if" if position == 0 else "else if"
        lines.extend([
            f"    {keyword} (cls == {spec.index}u)",
            f"        h = {_callback_call(scene, spec, info, struct_names, cast_self)};",
        ])
    lines.extend([
        "    else",
        "        return false;",
        "    if (h._hit == 0u)",
        "        return false;",
        "    const float t = h.t / lscale;",
        "    if (t < _rt_ray.minT || t > _rt_ray.maxT)",
        "        return false;",
        "    float nx = inv[0] * h.normal.x + inv[4] * h.normal.y + inv[8] * h.normal.z;",
        "    float ny = inv[1] * h.normal.x + inv[5] * h.normal.y + inv[9] * h.normal.z;",
        "    float nz = inv[2] * h.normal.x + inv[6] * h.normal.y + inv[10] * h.normal.z;",
        "    const float nlen = sqrtf(nx * nx + ny * ny + nz * nz);",
        "    if (nlen > 0.0f) { nx /= nlen; ny /= nlen; nz /= nlen; }",
        "    if (nx * dx + ny * dy + nz * dz > 0.0f) { nx = -nx; ny = -ny; nz = -nz; }",
        "    _rt_hit.t = t;",
        "    _rt_hit.uv = make_float2(h.uv.x, h.uv.y);",
        "    _rt_hit.normal = make_float3(nx, ny, nz);",
        "    return true;",
        "}",
    ])
    return lines


def _helper_body(scene: str, manifest: ScenePrimManifest, helper: str) -> List[str]:
    lines: List[str] = [
        f"__device__ __forceinline__ int {helper}("
        "hiprtScene scene, const unsigned int* instances, int triangle_count, "
        "unsigned long long functable, unsigned long long desc_ptr, "
        "float ox, float oy, float oz, float dx, float dy, float dz, "
        "float tmin, float tmax, int any_hit, "
        "float* out_t, float* out_position, float* out_normal, "
        "float* out_uv, unsigned int* out_prim, unsigned int* out_inst)",
        "{",
        "    if (!scene)",
        "        return 0;",
        f"    {desc_name(scene, manifest)}* desc = "
        f"({desc_name(scene, manifest)}*)desc_ptr;",
        f"    desc->_dispatch = (unsigned long long)(void*)&"
        f"{dispatch_name(scene, manifest)};",
        "    int mode = any_hit ? 1 : 0;",
        "    hiprtRay ray;",
        "    ray.origin = make_float3(ox, oy, oz);",
        "    ray.direction = make_float3(dx, dy, dz);",
        "    ray.minT = tmin;",
        "    ray.maxT = tmax;",
        "    hiprtFuncTable table = (hiprtFuncTable)functable;",
        "    hiprtHit hit;",
        "    if (any_hit)",
        "    {",
        "        hiprtSceneTraversalAnyHit traversal(scene, ray, hiprtFullRayMask,"
        " hiprtTraversalHintDefault, &mode, table);",
        "        hit = traversal.getNextHit();",
        "    }",
        "    else",
        "    {",
        "        hiprtSceneTraversalClosest traversal(scene, ray, hiprtFullRayMask,"
        " hiprtTraversalHintDefault, &mode, table);",
        "        hit = traversal.getNextHit();",
        "    }",
        "    if (!hit.hasHit())",
        "        return 0;",
        "    const float t = hit.t;",
        "    float nx = hit.normal.x; float ny = hit.normal.y; float nz = hit.normal.z;",
        "    const float squared = nx * nx + ny * ny + nz * nz;",
        "    if (squared > 0.0f)",
        "    {",
        "        const float length = sqrtf(squared);",
        "        nx /= length; ny /= length; nz /= length;",
        "    }",
        "    if (nx * dx + ny * dy + nz * dz > 0.0f)",
        "    {",
        "        nx = -nx; ny = -ny; nz = -nz;",
        "    }",
        "    *out_t = t;",
        "    out_position[0] = ox + dx * t;",
        "    out_position[1] = oy + dy * t;",
        "    out_position[2] = oz + dz * t;",
        "    out_normal[0] = nx; out_normal[1] = ny; out_normal[2] = nz;",
        "    out_uv[0] = hit.uv.x; out_uv[1] = hit.uv.y;",
        "    const unsigned int custom_instance = (triangle_count > 0) ? 1u : 0u;",
        "    if (hit.instanceID == custom_instance)",
        "    {",
        "        *out_prim = desc->pid[hit.primID];",
        "        *out_inst = desc->inst[hit.primID];",
        "    }",
        "    else",
        "    {",
        "        *out_prim = hit.primID;",
        "        *out_inst = instances ? instances[hit.primID] : 0xFFFFFFFFu;",
        "    }",
        "    return 1;",
        "}",
    ]
    return lines


def build_hiprt_prim_pieces(scene: str, manifest: ScenePrimManifest,
                            callbacks: Dict[Tuple[int, str], _Callback],
                            struct_names: Dict[int, str],
                            ray_name: str, prim_hit_name: str,
                            type_text: Callable[[str], str] = str) -> List[str]:
    """The descriptor, dispatch and helper as separate definition pieces.

    They travel as separate ``rt_prim_definitions`` entries so the generated file's
    prototype block sees each function's single-line head and declares it ahead of
    helpers that call it.
    """
    return [
        "\n".join(_descriptor_struct(scene, manifest, struct_names, type_text)),
        "\n".join(_dispatch_body(scene, manifest, struct_names, callbacks,
                                 ray_name, prim_hit_name)),
        "\n".join(_helper_body(scene, manifest, helper_name(scene, manifest))),
    ]


def build_hiprt_prim_source(scene: str, manifest: ScenePrimManifest,
                            callbacks: Dict[Tuple[int, str], _Callback],
                            struct_names: Dict[int, str],
                            ray_name: str, prim_hit_name: str,
                            type_text: Callable[[str], str] = str) -> str:
    """The complete descriptor/dispatch/helper source for one scene."""
    return "\n".join(build_hiprt_prim_pieces(scene, manifest, callbacks, struct_names,
                                             ray_name, prim_hit_name, type_text))


__all__ = ["build_hiprt_prim_pieces", "build_hiprt_prim_source", "desc_name",
           "dispatch_name", "helper_name"]
