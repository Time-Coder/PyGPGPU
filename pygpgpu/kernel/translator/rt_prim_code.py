"""Generated device helper code for custom primitive traversal.

The per-scene helper loops the packed primitive array, transforms the world ray into each
primitive's local space, dispatches to the concrete class's compiled ``intersect`` /
``any_hit`` callback, and fills the uniform ``Hit`` record in world space.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Dict, List, Sequence, Tuple

from ...rt.prim_pack import ScenePrimManifest


class PrimCallbackInfo:
    """One compiled primitive callback function (intersect or any_hit)."""

    __slots__ = ("name", "method", "return_type", "self_param", "shape_args")

    def __init__(self, name: str, method: str, return_type: str,
                 self_param: str, shape_args: Sequence[str]) -> None:
        self.name = name
        self.method = method
        self.return_type = return_type
        self.self_param = self_param
        self.shape_args = list(shape_args)


def helper_name(scene: str, manifest: ScenePrimManifest) -> str:
    digest = hashlib.md5((manifest.digest or "0").encode("utf-8")).hexdigest()[:10]
    return f"_rt_prim_trace_{scene}_{digest}"


def _pointer_decl(backend: str, element: str, name: str) -> str:
    if backend == "metal":
        return f"const device {element}* {name}"
    return f"const {element}* {name}"


def _helper_qualifier(backend: str) -> str:
    if backend == "metal":
        return "static inline"
    return "__device__ __forceinline__"


def _vec3(backend: str, x: str, y: str, z: str) -> str:
    if backend == "metal":
        return f"float3({x}, {y}, {z})"
    return f"make_float3({x}, {y}, {z})"


def _hit_update_code(record: str, ox: str, oy: str, oz: str, dx: str, dy: str,
                     dz: str, pid_name: str, inst_name: str,
                     t_expr: str = "h.t") -> str:
    return (
        f"rec->hit = 1.0f; rec->t = ({t_expr}); "
        f"rec->position[0] = ({ox}) + ({dx}) * ({t_expr}); "
        f"rec->position[1] = ({oy}) + ({dy}) * ({t_expr}); "
        f"rec->position[2] = ({oz}) + ({dz}) * ({t_expr}); "
        f"float lnx = h.normal.x; float lny = h.normal.y; float lnz = h.normal.z; "
        f"float wnx = inv[0] * lnx + inv[4] * lny + inv[8] * lnz; "
        f"float wny = inv[1] * lnx + inv[5] * lny + inv[9] * lnz; "
        f"float wnz = inv[2] * lnx + inv[6] * lny + inv[10] * lnz; "
        f"float nlen = sqrtf(wnx * wnx + wny * wny + wnz * wnz); "
        f"if (nlen > 0.0f) {{ wnx /= nlen; wny /= nlen; wnz /= nlen; }} "
        f"if (wnx * ({dx}) + wny * ({dy}) + wnz * ({dz}) > 0.0f) "
        f"{{ wnx = -wnx; wny = -wny; wnz = -wnz; }} "
        f"rec->normal[0] = wnx; rec->normal[1] = wny; rec->normal[2] = wnz; "
        f"rec->uv[0] = h.uv.x; rec->uv[1] = h.uv.y; "
        f"rec->prim_id = {pid_name}[p]; rec->inst_id = {inst_name}[p];"
    )


def _callback_args(scene: str, spec: object, info: PrimCallbackInfo,
                   struct_name: str, data_name: str, array_names: Dict[str, str],
                   backend: str) -> str:
    cast_space = "const device " if backend == "metal" else "const "
    args: List[str] = [
        f"(({cast_space}{struct_name}*)({data_name} + p))",
        "(&_rt_local_ray)",
    ]
    for attr in spec.array_attrs:  # type: ignore[attr-defined]
        arg_name = array_names[attr.name]
        args.append(f"({arg_name} + (p * {attr.stride}))")
    args.extend(info.shape_args)
    return ", ".join(args)


def build_helper_source(manifest: ScenePrimManifest, helper: str,
                        callbacks: Dict[Tuple[int, str], PrimCallbackInfo],
                        backend: str, type_text: Callable[[str], str],
                        struct_names: Dict[int, str], hit_type: str,
                        ray_type: str, prim_hit_type: str) -> str:
    """The complete device helper that traverses this scene's custom primitives."""
    scene = manifest.scene
    prefix = "_rt_prim_"
    count_name = f"{prefix}count_{scene}"
    class_name = f"{prefix}class_{scene}"
    inst_name = f"{prefix}inst_{scene}"
    pid_name = f"{prefix}pid_{scene}"
    inv_name = f"{prefix}inv_{scene}"
    bounds_name = f"{prefix}bounds_{scene}"
    uint_type = type_text("uint")
    float_type = type_text("float")
    params: List[str] = []
    if backend == "metal":
        params.append(f"thread {hit_type}* rec")
    else:
        params.append(f"{hit_type}* rec")
    params.extend([
        "int any_hit",
        f"{float_type} ox", f"{float_type} oy", f"{float_type} oz",
        f"{float_type} dx", f"{float_type} dy", f"{float_type} dz",
        f"{float_type} tmin", f"{float_type} tmax",
        f"int {count_name}",
        _pointer_decl(backend, uint_type, class_name),
        _pointer_decl(backend, uint_type, inst_name),
        _pointer_decl(backend, uint_type, pid_name),
        _pointer_decl(backend, float_type, inv_name),
        _pointer_decl(backend, float_type, bounds_name),
    ])
    for spec in manifest.classes:
        data_name = f"{prefix}data_{scene}_{spec.index}"
        params.append(_pointer_decl(backend, struct_names[spec.index], data_name))
        for attr in spec.array_attrs:
            arr_name = f"{prefix}arr_{scene}_{spec.index}_{attr.name}"
            params.append(_pointer_decl(backend, type_text(attr.elem_type), arr_name))

    lines: List[str] = [
        f"{_helper_qualifier(backend)} void {helper}({', '.join(params)})",
        "{",
        f"    {float_type} best_t = any_hit ? tmax : "
        f"((rec->hit != 0.0f) ? rec->t : tmax);",
        f"    for (int p = 0; p < {count_name}; ++p)",
        "    {",
        "        if (any_hit && rec->hit != 0.0f)",
        "        {",
        "            return;",
        "        }",
        f"        const {float_type}* inv = {inv_name} + (p * 16);",
        f"        {float_type} lox = inv[0] * ox + inv[1] * oy + inv[2] * oz + inv[3];",
        f"        {float_type} loy = inv[4] * ox + inv[5] * oy + inv[6] * oz + inv[7];",
        f"        {float_type} loz = inv[8] * ox + inv[9] * oy + inv[10] * oz + inv[11];",
        f"        {float_type} ldx = inv[0] * dx + inv[1] * dy + inv[2] * dz;",
        f"        {float_type} ldy = inv[4] * dx + inv[5] * dy + inv[6] * dz;",
        f"        {float_type} ldz = inv[8] * dx + inv[9] * dy + inv[10] * dz;",
        f"        {float_type} lscale = sqrtf(ldx * ldx + ldy * ldy + ldz * ldz);",
        "        if (lscale > 0.0f) { ldx /= lscale; ldy /= lscale; ldz /= lscale; }",
        "        else { lscale = 1.0f; }",
        f"        {ray_type} _rt_local_ray;",
        f"        _rt_local_ray.origin = {_vec3(backend, 'lox', 'loy', 'loz')};",
        f"        _rt_local_ray.direction = {_vec3(backend, 'ldx', 'ldy', 'ldz')};",
        "        _rt_local_ray.tmin = tmin * lscale;",
        "        _rt_local_ray.tmax = tmax * lscale;",
    ]
    # any_hit dispatch
    lines.extend(["        if (any_hit)", "        {"])
    for spec in manifest.classes:
        info = callbacks[(spec.index, "any_hit")]
        struct_name = struct_names[spec.index]
        data_name = f"{prefix}data_{scene}_{spec.index}"
        array_names = {
            attr.name: f"{prefix}arr_{scene}_{spec.index}_{attr.name}"
            for attr in spec.array_attrs}
        args = _callback_args(scene, spec, info, struct_name, data_name, array_names,
                              backend)
        keyword = "if" if spec.index == 0 else "else if"
        lines.extend([
            f"            {keyword} ({class_name}[p] == {spec.index}u)",
            "            {",
            f"                if ({info.name}({args}))",
            "                {",
            "                    rec->hit = 1.0f;",
            "                    rec->t = tmin;",
            f"                    rec->prim_id = {pid_name}[p];",
            f"                    rec->inst_id = {inst_name}[p];",
            "                    return;",
            "                }",
            "            }",
        ])
    lines.extend(["        }", "        else", "        {"])
    # nearest-hit dispatch
    for spec in manifest.classes:
        info = callbacks[(spec.index, "intersect")]
        struct_name = struct_names[spec.index]
        data_name = f"{prefix}data_{scene}_{spec.index}"
        array_names = {
            attr.name: f"{prefix}arr_{scene}_{spec.index}_{attr.name}"
            for attr in spec.array_attrs}
        args = _callback_args(scene, spec, info, struct_name, data_name, array_names,
                              backend)
        keyword = "if" if spec.index == 0 else "else if"
        update = _hit_update_code("rec", "ox", "oy", "oz", "dx", "dy", "dz",
                                  pid_name, inst_name, t_expr="ht")
        lines.extend([
            f"            {keyword} ({class_name}[p] == {spec.index}u)",
            "            {",
            f"                {prim_hit_type} h = {info.name}({args});",
            f"                {float_type} ht = h.t / lscale;",
            "                if (h._hit != 0u && ht >= tmin && ht <= tmax && ht < best_t)",
            "                {",
            f"                    best_t = ht; {update}",
            "                }",
            "            }",
        ])
    lines.extend([
        "        }",
        "    }",
        "}",
    ])
    return "\n".join(line for line in lines if line.strip())


__all__ = ["PrimCallbackInfo", "build_helper_source", "helper_name"]
