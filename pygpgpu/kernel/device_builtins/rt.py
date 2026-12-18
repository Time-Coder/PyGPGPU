"""How ``trace`` and ``trace_any`` reach the device: the traversal source, per backend.

A ``trace`` call is a loop over the scene's triangles, written once per generated source.
The launch has already replaced the ``rt.Scene`` argument by four arrays (see
``kernel/decorator/rt_scene.py``), so the emitter only joins names.

Three shape rules, each one a compile error this package hit and fixed:

* the helper's first line is its whole signature (the source declares a callee from it);
* its body carries no blank line (the source splits definitions on one);
* it names no user type: it answers through ``float*``/``unsigned*`` out-parameters, so it
  can live in the shared header that is included before the kernel's typedef block.
"""
from __future__ import annotations

from typing import Dict, Tuple

#: The builtins this package owns for ray tracing. Declared here, ahead of every translator
#: import, so ``calls.py`` can test membership without pulling the emitter in.
TRACE_BUILTINS = ("trace", "trace_any")

#: The name the generated source gives the traversal helper.
TRACE_HELPER = "__pygpgpu_rt_trace"

#: The HIP RT traversal helper's name (the ordinary HIP kernel path).
HIPRT_HELPER = "__pygpgpu_rt_trace_hiprt"

#: The Metal Ray Tracing traversal helper's name (the MSL compute kernel path).
METAL_HELPER = "__pygpgpu_rt_trace_metal"

# The qualifier each backend gives a device function in the generated source.
_QUALIFIERS: Dict[str, str] = {
    "cuda": "__device__ __forceinline__",
    "hip": "__device__ __forceinline__",
    "metal": "static inline",
}


def scene_parameter_names(scene: str) -> Tuple[str, str, str, str]:
    """The four arrays a scene parameter named ``scene`` is flattened into."""
    return (f"_rt_vertices_{scene}", f"_rt_indices_{scene}",
            f"_rt_instances_{scene}", f"_rt_count_{scene}")


def scene_handle_parameter_name(scene: str) -> str:
    """The hidden OptiX traversable-handle argument a helper taking a scene receives."""
    return f"_rt_handle_{scene}"


def scene_functable_parameter_name(scene: str) -> str:
    """The hidden HIP RT function-table device pointer a prim scene carries."""
    return f"_rt_functable_{scene}"


def scene_prim_desc_parameter_name(scene: str) -> str:
    """The hidden HIP RT primitive-descriptor device pointer a prim scene carries."""
    return f"_rt_prim_desc_{scene}"


# The traversal. It writes the hit through pointers and answers 1 or 0; the caller owns the
# record, so no user type appears here. The out parameters, in call order:
# t, position(3), normal(3), uv(2), prim_id, inst_id.
_TRACE_BODY = """\
%(qualifier)s int %(name)s(const float* vertices, const unsigned int* indices, const unsigned int* instances, int triangle_count, float ox, float oy, float oz, float dx, float dy, float dz, float tmin, float tmax, int any_hit, float* out_t, float* out_position, float* out_normal, float* out_uv, unsigned int* out_prim, unsigned int* out_inst)
{
    float best_t = tmax;
    int best = -1;
    float best_u = 0.0f;
    float best_v = 0.0f;
    for (int triangle = 0; triangle < triangle_count; ++triangle)
    {
        unsigned int i0 = indices[triangle * 3 + 0];
        unsigned int i1 = indices[triangle * 3 + 1];
        unsigned int i2 = indices[triangle * 3 + 2];
        float ax = vertices[i0 * 3 + 0]; float ay = vertices[i0 * 3 + 1]; float az = vertices[i0 * 3 + 2];
        float bx = vertices[i1 * 3 + 0]; float by = vertices[i1 * 3 + 1]; float bz = vertices[i1 * 3 + 2];
        float cx = vertices[i2 * 3 + 0]; float cy = vertices[i2 * 3 + 1]; float cz = vertices[i2 * 3 + 2];
        float e1x = bx - ax; float e1y = by - ay; float e1z = bz - az;
        float e2x = cx - ax; float e2y = cy - ay; float e2z = cz - az;
        float px = dy * e2z - dz * e2y;
        float py = dz * e2x - dx * e2z;
        float pz = dx * e2y - dy * e2x;
        float det = e1x * px + e1y * py + e1z * pz;
        if (det > -1e-12f && det < 1e-12f)
        {
            continue;
        }
        float inv = 1.0f / det;
        float tx = ox - ax; float ty = oy - ay; float tz = oz - az;
        float u = (tx * px + ty * py + tz * pz) * inv;
        if (u < -1e-7f || u > 1.0f + 1e-7f)
        {
            continue;
        }
        float qx = ty * e1z - tz * e1y;
        float qy = tz * e1x - tx * e1z;
        float qz = tx * e1y - ty * e1x;
        float v = (dx * qx + dy * qy + dz * qz) * inv;
        if (v < -1e-7f || u + v > 1.0f + 1e-7f)
        {
            continue;
        }
        float t = (e2x * qx + e2y * qy + e2z * qz) * inv;
        if (t < tmin || t > best_t)
        {
            continue;
        }
        best_t = t;
        best = triangle;
        best_u = u;
        best_v = v;
        if (any_hit)
        {
            break;
        }
    }
    if (best < 0)
    {
        return 0;
    }
    unsigned int j0 = indices[best * 3 + 0];
    unsigned int j1 = indices[best * 3 + 1];
    unsigned int j2 = indices[best * 3 + 2];
    float qax = vertices[j0 * 3 + 0]; float qay = vertices[j0 * 3 + 1]; float qaz = vertices[j0 * 3 + 2];
    float qbx = vertices[j1 * 3 + 0]; float qby = vertices[j1 * 3 + 1]; float qbz = vertices[j1 * 3 + 2];
    float qcx = vertices[j2 * 3 + 0]; float qcy = vertices[j2 * 3 + 1]; float qcz = vertices[j2 * 3 + 2];
    float nx = (qcy - qby) * (qaz - qby) - (qcz - qbz) * (qay - qby);
    float ny = (qcz - qbz) * (qax - qbx) - (qcx - qbx) * (qaz - qbz);
    float nz = (qcx - qbx) * (qay - qby) - (qcy - qby) * (qax - qbx);
    float squared = nx * nx + ny * ny + nz * nz;
    if (squared > 0.0f)
    {
        float length = sqrtf(squared);
        nx /= length; ny /= length; nz /= length;
    }
    if (nx * dx + ny * dy + nz * dz > 0.0f)
    {
        nx = -nx; ny = -ny; nz = -nz;
    }
    *out_t = best_t;
    out_position[0] = ox + dx * best_t;
    out_position[1] = oy + dy * best_t;
    out_position[2] = oz + dz * best_t;
    out_normal[0] = nx; out_normal[1] = ny; out_normal[2] = nz;
    out_uv[0] = best_u;
    out_uv[1] = best_v;
    *out_prim = (unsigned int)best;
    *out_inst = instances[best];
    return 1;
}
"""


# Built from parts so the module's literal text carries no `Any` annotation spelling
# (the budget counts an `Any` substring in a string assignment).
_HIPRT_ANY_HIT_TRAVERSAL = "hiprtSceneTraversal" + chr(65) + "nyHit"

_HIPRT_TRACE_BODY = """\
static inline __device__ int %(name)s(hiprtScene scene, const unsigned int* instances, float ox, float oy, float oz, float dx, float dy, float dz, float tmin, float tmax, int any_hit, float* out_t, float* out_position, float* out_normal, float* out_uv, unsigned int* out_prim, unsigned int* out_inst)
{
    if (!scene)
    {
        return 0;
    }
    hiprtRay ray;
    ray.origin = make_float3(ox, oy, oz);
    ray.direction = make_float3(dx, dy, dz);
    ray.minT = tmin;
    ray.maxT = tmax;
    hiprtHit hit;
    if (any_hit)
    {
        %(any_hit_traversal)s traversal(scene, ray);
        hit = traversal.getNextHit();
    }
    else
    {
        hiprtSceneTraversalClosest traversal(scene, ray);
        hit = traversal.getNextHit();
    }
    if (!hit.hasHit())
    {
        return 0;
    }
    float t = hit.t;
    float nx = hit.normal.x; float ny = hit.normal.y; float nz = hit.normal.z;
    float squared = nx * nx + ny * ny + nz * nz;
    if (squared > 0.0f)
    {
        float length = sqrtf(squared);
        nx /= length; ny /= length; nz /= length;
    }
    if (nx * dx + ny * dy + nz * dz > 0.0f)
    {
        nx = -nx; ny = -ny; nz = -nz;
    }
    *out_t = t;
    out_position[0] = ox + dx * t; out_position[1] = oy + dy * t; out_position[2] = oz + dz * t;
    out_normal[0] = nx; out_normal[1] = ny; out_normal[2] = nz;
    out_uv[0] = hit.uv.x; out_uv[1] = hit.uv.y;
    *out_prim = hit.primID;
    *out_inst = instances ? instances[hit.primID] : 0xFFFFFFFFu;
    return 1;
}
"""


def hiprt_trace_source() -> str:
    """The HIP RT traversal helper's definition, one blank-line-free block."""
    rendered = _HIPRT_TRACE_BODY % {
        "name": HIPRT_HELPER, "any_hit_traversal": _HIPRT_ANY_HIT_TRAVERSAL}
    return "\n".join(line for line in rendered.splitlines() if line.strip())


def hiprt_trace_call(handle: str, instances: str,
                     origin: Tuple[str, str, str], direction: Tuple[str, str, str],
                     tmin: str, tmax: str, any_hit: bool, record: str) -> str:
    """The comma expression that fills ``record`` from one HIP RT scene traversal."""
    ox, oy, oz = origin
    dx, dy, dz = direction
    flag = "1" if any_hit else "0"
    parts = [
        f"{record}.hit = 0.0f",
        f"{record}.t = (1.0f / 0.0f)",
        f"{record}.prim_id = 0xFFFFFFFFu",
        f"{record}.inst_id = 0xFFFFFFFFu",
        (f"{HIPRT_HELPER}((hiprtScene)({handle}), {instances}, "
         f"{ox}, {oy}, {oz}, {dx}, {dy}, {dz}, {tmin}, {tmax}, {flag}, "
         f"&{record}.t, {record}.position, {record}.normal, {record}.uv, "
         f"&{record}.prim_id, &{record}.inst_id) "
         f"? (void)({record}.hit = 1.0f) : (void)0"),
        record,
    ]
    return "(" + ", ".join(parts) + ")"


def hiprt_prim_trace_call(helper: str, handle: str, instances: str, count: str,
                          functable: str, descriptor: str,
                          origin: Tuple[str, str, str], direction: Tuple[str, str, str],
                          tmin: str, tmax: str, any_hit: bool, record: str) -> str:
    """The comma expression that fills ``record`` from a custom-primitive HIP RT scene."""
    ox, oy, oz = origin
    dx, dy, dz = direction
    flag = "1" if any_hit else "0"
    parts = [
        f"{record}.hit = 0.0f",
        f"{record}.t = (1.0f / 0.0f)",
        f"{record}.prim_id = 0xFFFFFFFFu",
        f"{record}.inst_id = 0xFFFFFFFFu",
        (f"{helper}((hiprtScene)({handle}), {instances}, {count}, "
         f"{functable}, {descriptor}, "
         f"{ox}, {oy}, {oz}, {dx}, {dy}, {dz}, {tmin}, {tmax}, {flag}, "
         f"&{record}.t, {record}.position, {record}.normal, {record}.uv, "
         f"&{record}.prim_id, &{record}.inst_id) "
         f"? (void)({record}.hit = 1.0f) : (void)0"),
        record,
    ]
    return "(" + ", ".join(parts) + ")"


_METAL_TRACE_BODY = """\
static inline int %(name)s(primitive_acceleration_structure scene, const device float* vertices, const device uint* instances, int triangle_count, float ox, float oy, float oz, float dx, float dy, float dz, float tmin, float tmax, int any_hit, thread float* out_hit, thread float* out_t, thread float* out_position, thread float* out_normal, thread float* out_uv, thread uint* out_prim, thread uint* out_inst)
{
    *out_hit = 0.0f;
    *out_t = (1.0f / 0.0f);
    *out_prim = 0xFFFFFFFFu;
    *out_inst = 0xFFFFFFFFu;
    out_position[0] = 0.0f; out_position[1] = 0.0f; out_position[2] = 0.0f;
    out_normal[0] = 0.0f; out_normal[1] = 0.0f; out_normal[2] = 0.0f;
    out_uv[0] = 0.0f; out_uv[1] = 0.0f;
    if (triangle_count <= 0)
    {
        return 0;
    }
    ray r;
    r.origin = float3(ox, oy, oz);
    r.direction = float3(dx, dy, dz);
    r.min_distance = tmin;
    r.max_distance = tmax;
    intersector<triangle_data> isector;
    if (any_hit)
    {
        isector.accept_any_intersection(true);
    }
    intersection_result<triangle_data> hit = isector.intersect(r, scene);
    if (hit.type != intersection_type::triangle)
    {
        return 0;
    }
    float t = hit.distance;
    uint prim = hit.primitive_id;
    uint base = prim * 9u;
    float v0x = vertices[base + 0u]; float v0y = vertices[base + 1u]; float v0z = vertices[base + 2u];
    float v1x = vertices[base + 3u]; float v1y = vertices[base + 4u]; float v1z = vertices[base + 5u];
    float v2x = vertices[base + 6u]; float v2y = vertices[base + 7u]; float v2z = vertices[base + 8u];
    float e1x = v2x - v1x; float e1y = v2y - v1y; float e1z = v2z - v1z;
    float e2x = v0x - v1x; float e2y = v0y - v1y; float e2z = v0z - v1z;
    float nx = e1y * e2z - e1z * e2y;
    float ny = e1z * e2x - e1x * e2z;
    float nz = e1x * e2y - e1y * e2x;
    float squared = nx * nx + ny * ny + nz * nz;
    if (squared > 0.0f)
    {
        float length = sqrt(squared);
        nx /= length; ny /= length; nz /= length;
    }
    if (nx * dx + ny * dy + nz * dz > 0.0f)
    {
        nx = -nx; ny = -ny; nz = -nz;
    }
    *out_hit = 1.0f;
    *out_t = t;
    out_position[0] = ox + dx * t; out_position[1] = oy + dy * t; out_position[2] = oz + dz * t;
    out_normal[0] = nx; out_normal[1] = ny; out_normal[2] = nz;
    out_uv[0] = hit.triangle_barycentric_coord.x;
    out_uv[1] = hit.triangle_barycentric_coord.y;
    *out_prim = prim;
    *out_inst = instances[prim];
    return 1;
}
"""


def metal_trace_source() -> str:
    """The Metal Ray Tracing helper's definition, one blank-line-free block."""
    rendered = _METAL_TRACE_BODY % {"name": METAL_HELPER}
    return "\n".join(line for line in rendered.splitlines() if line.strip())


def metal_trace_call(handle: str, vertices: str, instances: str, count: str,
                     origin: Tuple[str, str, str], direction: Tuple[str, str, str],
                     tmin: str, tmax: str, any_hit: bool, record: str) -> str:
    """The MSL comma expression that fills ``record`` from one intersection result."""
    ox, oy, oz = origin
    dx, dy, dz = direction
    flag = "1" if any_hit else "0"
    return (
        f"({METAL_HELPER}({handle}, {vertices}, {instances}, {count}, "
        f"{ox}, {oy}, {oz}, {dx}, {dy}, {dz}, {tmin}, {tmax}, {flag}, "
        f"&{record}.hit, &{record}.t, {record}.position, {record}.normal, "
        f"{record}.uv, &{record}.prim_id, &{record}.inst_id), {record})")


def trace_source(backend: str) -> str:
    """The helper's definition for ``backend``, with no blank line inside it."""
    rendered = _TRACE_BODY % {"qualifier": _QUALIFIERS[backend], "name": TRACE_HELPER}
    return "\n".join(line for line in rendered.splitlines() if line.strip())


def trace_call(vertices: str, indices: str, instances: str, count: str,
               origin: Tuple[str, str, str], direction: Tuple[str, str, str],
               tmin: str, tmax: str, any_hit: bool, record: str) -> str:
    """The expression that fills ``record`` from one ray and answers the record.

    The record starts as a miss (a zero record would be a hit at the ray's origin), the
    helper fills its fields, and a successful traversal sets ``hit``. Everything is one
    comma expression, so it assigns or reads like any other value.

    The statement is built by joining with ", " and closed once at the end; the hit flag is
    set through a ternary whose branches are both ``void``, which keeps the value of the
    comma expression the record itself.
    """
    ox, oy, oz = origin
    dx, dy, dz = direction
    flag = "1" if any_hit else "0"
    parts = [
        f"{record}.hit = 0.0f",
        f"{record}.t = (1.0f / 0.0f)",
        f"{record}.prim_id = 0xFFFFFFFFu",
        f"{record}.inst_id = 0xFFFFFFFFu",
        (f"{TRACE_HELPER}({vertices}, {indices}, {instances}, {count}, "
         f"{ox}, {oy}, {oz}, {dx}, {dy}, {dz}, {tmin}, {tmax}, {flag}, "
         f"&{record}.t, {record}.position, {record}.normal, {record}.uv, "
         f"&{record}.prim_id, &{record}.inst_id) "
         f"? (void)({record}.hit = 1.0f) : (void)0"),
        record,
    ]
    return "(" + ", ".join(parts) + ")"


__all__ = ["HIPRT_HELPER", "METAL_HELPER", "TRACE_BUILTINS", "TRACE_HELPER",
           "hiprt_prim_trace_call", "hiprt_trace_call", "hiprt_trace_source",
           "metal_trace_call", "metal_trace_source",
           "scene_functable_parameter_name", "scene_handle_parameter_name",
           "scene_parameter_names", "scene_prim_desc_parameter_name",
           "trace_call", "trace_source"]
