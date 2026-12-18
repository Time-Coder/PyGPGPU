"""Source-level and schema checks for OptiX native custom primitives."""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import kernel, rt, trace, trace_any
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import optix_codegen, optix_kernel_params, optix_tracer


class _Sphere(rt.Prim):
    def __init__(self, center=(0.0, 0.0, 0.0), radius=1.0) -> None:
        self.center = np.asarray(center, dtype=np.float32)
        self.radius = float(radius)

    def bounds(self):
        return self.center - self.radius, self.center + self.radius

    def intersect(self, ray):
        ox = ray.origin[0] - self.center[0]
        oy = ray.origin[1] - self.center[1]
        oz = ray.origin[2] - self.center[2]
        b = ox * ray.direction[0] + oy * ray.direction[1] + oz * ray.direction[2]
        c = ox * ox + oy * oy + oz * oz - self.radius * self.radius
        disc = b * b - c
        if disc < 0.0:
            return None
        t = -b - np.sqrt(disc)
        if t < ray.tmin or t > ray.tmax:
            return None
        return rt.PrimHit(t=t, normal=(ox / self.radius, oy / self.radius,
                                       oz / self.radius), uv=(0.25, 0.75))

    def any_hit(self, ray):
        return self.intersect(ray) is not None


@kernel
def _shoot(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i, 0] = h.t if h else -1.0
        out[i, 1] = 1.0 if trace_any(scene, origins[i], directions[i]) else 0.0


def test_optix_trace_helper_sources_are_split_between_triangles_and_primitives():
    triangle_only = optix_codegen.trace_helper_source()
    assert optix_codegen.TRACE_HELPER in triangle_only
    assert optix_codegen.SCENE_TRACE_HELPER not in triangle_only
    assert "OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT" in triangle_only
    assert "inst_override" in triangle_only
    both = optix_codegen.scene_trace_helper_source()
    assert optix_codegen.TRACE_HELPER in both
    assert optix_codegen.SCENE_TRACE_HELPER in both
    assert "prim_handle" in both and "prim_sbt_offset" in both


def test_optix_trace_calls_carry_the_any_hit_flag_and_scene_merge():
    single = optix_codegen.trace_call(
        "h", "inst", ("ox", "oy", "oz"), ("dx", "dy", "dz"), "0.0f", "1.0f",
        "rec", sbt_offset="0", any_hit=True)
    assert optix_codegen.TRACE_HELPER in single
    assert ", 0, 1, " in single
    scene = optix_codegen.scene_trace_call(
        "tri", "count", "prim", "3", "inst",
        ("ox", "oy", "oz"), ("dx", "dy", "dz"), "0.0f", "1.0f", "rec",
        any_hit=False)
    assert optix_codegen.SCENE_TRACE_HELPER in scene
    assert "(tri, count, prim, 3, inst," in scene


def test_optix_params_schema_adds_custom_handles_only_for_primitive_scenes():
    declarations = ["float* out", "int count"]
    plain = optix_kernel_params.schema_for(declarations, 1)
    assert [field.name for field in plain.fields] == ["out", "count"]
    structure = plain.structure
    assert not hasattr(structure, optix_codegen.scene_custom_handle_field(0))
    prim = optix_kernel_params.schema_for(declarations, 2, 2)
    members = [name for name, *_ in prim.structure._fields_
               if not name.startswith("_pgpgpu_pad_")]
    assert members[:5] == [
        optix_codegen.scene_handle_field(0), optix_codegen.scene_triangles_field(0),
        optix_codegen.scene_handle_field(1), optix_codegen.scene_triangles_field(1),
        optix_codegen.scene_custom_handle_field(0),
    ]
    assert members[5] == optix_codegen.scene_custom_handle_field(1)
    assert [field.name for field in prim.fields] == ["out", "count"]


def test_traced_program_source_emits_primitive_fields_helpers_and_programs():
    program = optix_codegen.traced_program_source(
        [], [], ["float* out"], "    params.out[0] = 0.0f;",
        scene_count=2, prim_scenes=[1, 2],
        prim_programs=['extern "C" __global__ void __intersection__prim_0_0() {}'])
    assert optix_codegen.scene_custom_handle_field(0) in program
    assert optix_codegen.scene_custom_handle_field(1) in program
    assert optix_codegen.SCENE_TRACE_HELPER in program
    assert "__intersection__prim_0_0" in program
    assert program.index("__miss__main") < program.index("__intersection__prim_0_0")
    plain = optix_codegen.traced_program_source(
        [], [], ["float* out"], "    params.out[0] = 0.0f;", scene_count=1)
    assert optix_codegen.CUSTOM_HANDLE_FIELD not in plain
    assert optix_codegen.SCENE_TRACE_HELPER not in plain


def _cuda_optix_ready() -> "tuple[bool, str]":
    usable, reason = optix_tracer.available()
    if not usable:
        return False, reason
    if not _probe_backend("cuda"):
        return False, "no cuda device"
    return True, ""


_READY, _REASON = _cuda_optix_ready()


@pytest.mark.skipif(not _READY, reason=_REASON or "OptiX is not usable")
def test_generated_optix_source_uses_native_custom_programs():
    from pygpgpu import float3

    scene = rt.Scene([rt.Instance(_Sphere(), id=9)])
    origins = np.zeros((1,), dtype=float3)
    origins[0] = float3(0.0, 0.0, 3.0)
    directions = np.zeros((1,), dtype=float3)
    directions[0] = float3(0.0, 0.0, -1.0)
    out = np.zeros((1, 2), np.float32)
    _shoot["cuda"](out, scene, origins, directions)
    assert out[0].tolist() == pytest.approx([2.0, 1.0])
    meta = next(iter(_shoot._cache.values()))[8]
    assert meta["optix_enabled"] is True
    assert meta["optix_prim_scene_classes"] == [1]
    source = meta["optix_source"]
    assert "__intersection__prim_0_0" in source
    assert "__closesthit__prim_0_0" in source
    assert "optixGetWorldRayOrigin" in source
    assert "optixReportIntersection" in source
    assert optix_codegen.CUSTOM_HANDLE_FIELD in source
    assert "any_hit ? OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT : OPTIX_RAY_FLAG_NONE" in source
