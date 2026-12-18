"""OptiX device traversal helpers and trace-call builders.

The templates here are the two device-side traversal helpers emitted into every
OptiX raygen program -- the single-handle triangle helper and the scene helper that
merges a triangle GAS trace with a custom-primitive GAS trace -- plus the Python
builders that spell a `trace` / `trace_any` call as a comma expression filling
the local hit record.
"""
from __future__ import annotations

from typing import List, Tuple

#: The traversal helper emitted into the generated OptiX program.
TRACE_HELPER = "__pygpgpu_optix_trace"

#: The stand-in for an infinite miss distance, matching the translator's literal spelling.
MISS_DISTANCE = "(1.0f / 0.0f)"

_TRACE_HELPER_TEMPLATE = """\
__device__ __forceinline__ int @HELPER@(
    OptixTraversableHandle handle, const unsigned int* instances,
    float ox, float oy, float oz, float dx, float dy, float dz,
    float tmin, float tmax, unsigned int sbt_offset, int any_hit, float* out_t,
    float* out_position, float* out_normal,
    float* out_uv, unsigned int* out_prim, unsigned int* out_inst)
{
    unsigned int distance = __float_as_uint(1e30f);
    unsigned int primitive = 0xFFFFFFFFu;
    unsigned int normal_x = 0u;
    unsigned int normal_y = 0u;
    unsigned int normal_z = 0u;
    unsigned int hit_flag = 0u;
    unsigned int bary_u = 0u;
    unsigned int bary_v = 0u;
    unsigned int inst_override = 0xFFFFFFFFu;
    const float3 origin = make_float3(ox, oy, oz);
    const float3 direction = make_float3(dx, dy, dz);
    optixTrace(handle, origin, direction, tmin, tmax, 0.0f,
               OptixVisibilityMask(0xFF),
               any_hit ? OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT : OPTIX_RAY_FLAG_NONE,
               sbt_offset, 1, 0,
               distance, primitive, normal_x, normal_y, normal_z,
               hit_flag, bary_u, bary_v, inst_override);
    if (!hit_flag)
    {
        return 0;
    }
    const float t = __uint_as_float(distance);
    *out_t = t;
    out_position[0] = ox + dx * t;
    out_position[1] = oy + dy * t;
    out_position[2] = oz + dz * t;
    out_normal[0] = __uint_as_float(normal_x);
    out_normal[1] = __uint_as_float(normal_y);
    out_normal[2] = __uint_as_float(normal_z);
    out_uv[0] = __uint_as_float(bary_u);
    out_uv[1] = __uint_as_float(bary_v);
    *out_prim = primitive;
    *out_inst = (inst_override != 0xFFFFFFFFu)
        ? inst_override
        : ((instances != nullptr) ? instances[primitive] : 0xFFFFFFFFu);
    return 1;
}

__device__ __forceinline__ int @SCENE_HELPER@(
    OptixTraversableHandle tri_handle, int tri_count,
    OptixTraversableHandle prim_handle, unsigned int prim_sbt_offset,
    const unsigned int* instances,
    float ox, float oy, float oz, float dx, float dy, float dz,
    float tmin, float tmax, int any_hit, float* out_t,
    float* out_position, float* out_normal,
    float* out_uv, unsigned int* out_prim, unsigned int* out_inst)
{
    int found = 0;
    float best_t = 1e30f;
    if (tri_count > 0 && tri_handle)
    {
        const int hit = @HELPER@(tri_handle, instances, ox, oy, oz, dx, dy, dz,
                                 tmin, tmax, 0u, any_hit, out_t, out_position,
                                 out_normal, out_uv, out_prim, out_inst);
        if (hit)
        {
            if (any_hit)
            {
                return 1;
            }
            found = 1;
            best_t = *out_t;
        }
    }
    if (prim_handle)
    {
        float pt = 0.0f;
        float ppos[3];
        float pnor[3];
        float puv[2];
        unsigned int pprim = 0u;
        unsigned int pinst = 0u;
        const int hit = @HELPER@(prim_handle, nullptr, ox, oy, oz, dx, dy, dz,
                                 tmin, tmax, prim_sbt_offset, any_hit, &pt, ppos,
                                 pnor, puv, &pprim, &pinst);
        if (hit && (!found || pt < best_t))
        {
            found = 1;
            *out_t = pt;
            out_position[0] = ox + dx * pt;
            out_position[1] = oy + dy * pt;
            out_position[2] = oz + dz * pt;
            out_normal[0] = pnor[0];
            out_normal[1] = pnor[1];
            out_normal[2] = pnor[2];
            out_uv[0] = puv[0];
            out_uv[1] = puv[1];
            *out_prim = pprim;
            *out_inst = pinst;
        }
    }
    return found;
}"""

#: The triangle-plus-custom-primitive traversal helper for a scene that carries
#: ``rt.Prim`` geometry. Emitted only when a program has a primitive scene.
SCENE_TRACE_HELPER = "__pygpgpu_optix_trace_scene"

_SCENE_HELPER_SEPARATOR = "\n\n__device__ __forceinline__ int @SCENE_HELPER@("

def trace_helper_source(sbt_offset: str = "0") -> str:
    """The single-handle traversal helper for ``trace``/``trace_any``."""
    head = _TRACE_HELPER_TEMPLATE.split(_SCENE_HELPER_SEPARATOR, 1)[0]
    return head.replace("@HELPER@", TRACE_HELPER)


def scene_trace_helper_source() -> str:
    """Both traversal helpers: the single-handle one and the scene merge one."""
    return (_TRACE_HELPER_TEMPLATE.replace("@HELPER@", TRACE_HELPER)
            .replace("@SCENE_HELPER@", SCENE_TRACE_HELPER))

def _record_prefix(record: str) -> List[str]:
    return [
        f"{record}.hit = 0.0f",
        f"{record}.t = {MISS_DISTANCE}",
        f"{record}.prim_id = 0xFFFFFFFFu",
        f"{record}.inst_id = 0xFFFFFFFFu",
    ]


def trace_call(handle: str, instances: str,
               origin: Tuple[str, str, str], direction: Tuple[str, str, str],
               tmin: str, tmax: str, record: str, sbt_offset: str = "0",
               any_hit: bool = False) -> str:
    """The comma expression that fills ``record`` from one ``optixTrace`` call.

    The same shape the linear CUDA traversal emits: start as a miss, let the helper fill the
    record on a hit and set ``hit`` through a ternary whose branches are both ``void``, then
    answer the record.
    """
    ox, oy, oz = origin
    dx, dy, dz = direction
    flag = "1" if any_hit else "0"
    parts = _record_prefix(record) + [
        (f"{TRACE_HELPER}({handle}, {instances}, "
         f"{ox}, {oy}, {oz}, {dx}, {dy}, {dz}, {tmin}, {tmax}, {sbt_offset}, {flag}, "
         f"&{record}.t, {record}.position, {record}.normal, {record}.uv, "
         f"&{record}.prim_id, &{record}.inst_id) "
         f"? (void)({record}.hit = 1.0f) : (void)0"),
        record,
    ]
    return "(" + ", ".join(parts) + ")"


def scene_trace_call(tri_handle: str, tri_count: str, prim_handle: str,
                     prim_sbt_offset: str, instances: str,
                     origin: Tuple[str, str, str], direction: Tuple[str, str, str],
                     tmin: str, tmax: str, record: str,
                     any_hit: bool = False) -> str:
    """The comma expression that fills ``record`` from triangles and custom primitives."""
    ox, oy, oz = origin
    dx, dy, dz = direction
    flag = "1" if any_hit else "0"
    parts = _record_prefix(record) + [
        (f"{SCENE_TRACE_HELPER}({tri_handle}, {tri_count}, {prim_handle}, "
         f"{prim_sbt_offset}, {instances}, "
         f"{ox}, {oy}, {oz}, {dx}, {dy}, {dz}, {tmin}, {tmax}, {flag}, "
         f"&{record}.t, {record}.position, {record}.normal, {record}.uv, "
         f"&{record}.prim_id, &{record}.inst_id) "
         f"? (void)({record}.hit = 1.0f) : (void)0"),
        record,
    ]
    return "(" + ", ".join(parts) + ")"


__all__ = [
    "MISS_DISTANCE",
    "SCENE_TRACE_HELPER",
    "TRACE_HELPER",
    "scene_trace_call",
    "scene_trace_helper_source",
    "trace_call",
    "trace_helper_source",
]
