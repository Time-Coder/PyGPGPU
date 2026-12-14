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
        f"{record}.t = 3.402823466e+38f",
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


__all__ = ["TRACE_BUILTINS", "TRACE_HELPER", "scene_parameter_names", "trace_call",
           "trace_source"]
