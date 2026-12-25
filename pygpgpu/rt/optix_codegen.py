"""The OptiX device program a traced kernel becomes.

A ``@kernel`` body cannot be an ordinary ``__global__`` function under OptiX:
``optixTrace`` is only legal inside the ray generation / hit program kinds, so the body
becomes a **raygen** program and the launch is an ``optixLaunch``. This module writes that
program's source and compiles it to OptiX IR (``.optixir``), the only device format
``optixModuleCreate`` accepts.

What the generated program carries
----------------------------------
* ``__constant__ <launch params>`` -- OptiX fills it from the pointer ``optixLaunch``
  receives, and the variable's name has to match ``pipelineLaunchParamsVariableName``. A
  raygen that reads its parameters any other way sees zeros; this was the single most
  expensive fact to find.
* ``__raygen__main`` -- the kernel body, with the work item taken from
  ``optixGetLaunchIndex`` and ``trace`` lowered to ``optixTrace``.
* ``__closesthit__main`` -- **must** write the payload. An empty one leaves the hit distance
  at whatever the raygen passed in, which makes a hit look exactly like a miss.
* ``__miss__main`` -- clears the payload's hit flag so a miss is distinguishable from a hit.

The record, the traversal and the payload
-----------------------------------------
The payload is ``unsigned int`` only (OptiX refuses any other type), so the record's fields
travel as nine payload slots, written by the closest-hit program from
``optixGetRayTmax`` / ``optixGetPrimitiveIndex`` / ``optixGetTriangleBarycentrics`` and
unpacked by the raygen into the local record the kernel body uses.  The ninth slot carries
a custom-primitive hit's instance id (0xFFFFFFFF for triangle and miss programs, which
leave the raygen's initial value untouched).
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from typing import List, Optional, Sequence

from .optix_trace import (
    MISS_DISTANCE,
    SCENE_TRACE_HELPER,
    TRACE_HELPER,
    scene_trace_call,
    scene_trace_helper_source,
    trace_call,
    trace_helper_source,
)


#: Default CUDA architecture for ``nvcc --optix-ir`` when the caller names none.
DEFAULT_ARCH = "sm_89"

#: The entry point names the pipeline refers to.
RAYGEN_ENTRY = "__raygen__main"
CLOSESTHIT_ENTRY = "__closesthit__main"
MISS_ENTRY = "__miss__main"

#: The launch-parameter variable's name; the pipeline is configured with the same string.
LAUNCH_PARAMS_NAME = "params"

#: The two fields every traced kernel's Params structure carries ahead of its own arguments:
#: the traversable handle the raygen traces through, and the world-space vertex list the
#: closest-hit program reads for the normal.
HANDLE_FIELD = "_pygpgpu_handle"
TRIANGLES_FIELD = "_pygpgpu_triangles"

#: The per-scene custom-primitive GAS handles (only present when some scene carries
#: ``rt.Prim`` geometry; emitted after every scene's handle/triangles pair).
CUSTOM_HANDLE_FIELD = "_pygpgpu_custom_handle"

#: The local the raygen binds the handle to before the body, so a user variable named
#: ``params`` cannot shadow the launch-parameter block inside a trace call.
HANDLE_LOCAL = "_pygpgpu_optix_handle"

#: The local the raygen binds the custom-primitive GAS handle to.
CUSTOM_HANDLE_LOCAL = "_pygpgpu_optix_custom_handle"


def scene_handle_field(index: int) -> str:
    """The Params member holding the traversable handle for scene ``index``."""
    return HANDLE_FIELD if index == 0 else f"{HANDLE_FIELD}_{index}"


def scene_triangles_field(index: int) -> str:
    """The Params member holding the world vertex pointer for scene ``index``."""
    return TRIANGLES_FIELD if index == 0 else f"{TRIANGLES_FIELD}_{index}"


def scene_handle_local(index: int) -> str:
    """The raygen local carrying scene ``index``'s traversable handle."""
    return HANDLE_LOCAL if index == 0 else f"{HANDLE_LOCAL}_{index}"


def scene_custom_handle_field(index: int) -> str:
    """The Params member holding scene ``index``'s custom-primitive GAS handle."""
    return (CUSTOM_HANDLE_FIELD if index == 0
            else f"{CUSTOM_HANDLE_FIELD}_{index}")


def scene_custom_handle_local(index: int) -> str:
    """The raygen local carrying scene ``index``'s custom-primitive GAS handle."""
    return (CUSTOM_HANDLE_LOCAL if index == 0
            else f"{CUSTOM_HANDLE_LOCAL}_{index}")


def scene_custom_handle_parameter_name(scene: str) -> str:
    """The hidden device-parameter name for a helper's custom GAS handle."""
    return f"_rt_custom_handle_{scene}"


def closesthit_entry(index: int) -> str:
    """The closest-hit program entry name for scene ``index``."""
    return CLOSESTHIT_ENTRY if index == 0 else f"__closesthit__scene{index}"



def launch_params_struct(member_lines: List[str]) -> str:
    """The ``Params`` structure a launch carries, one member declaration per line."""
    body = "\n".join(f"    {line}" for line in member_lines)
    return f"struct Params\n{{\n{body}\n}};"


def parameter_name(declaration: str) -> str:
    """The identifier a rendered C parameter declaration ends in."""
    match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", declaration.strip())
    if match is None:
        raise ValueError(f"a parameter declaration has no name: {declaration!r}")
    return match.group(1)


_CLOSESTHIT_TEMPLATE = """\
extern "C" __global__ void @ENTRY@()
{
    // The world-space corners, from the vertex list the acceleration structure was built on.
    // The index buffer is the identity, so primitive i owns vertices 3i, 3i+1, 3i+2.
    const unsigned int base = optixGetPrimitiveIndex() * 9;
    const float ax = params.@TRIANGLES@[base + 0];
    const float ay = params.@TRIANGLES@[base + 1];
    const float az = params.@TRIANGLES@[base + 2];
    const float bx = params.@TRIANGLES@[base + 3];
    const float by = params.@TRIANGLES@[base + 4];
    const float bz = params.@TRIANGLES@[base + 5];
    const float cx = params.@TRIANGLES@[base + 6];
    const float cy = params.@TRIANGLES@[base + 7];
    const float cz = params.@TRIANGLES@[base + 8];

    // The reference's own formula: edge(1,2) x edge(1,3), normalized, then face-forwarded.
    // The ordering is load-bearing -- Moller-Trumbore's edge1 x edge2 answers the opposite.
    const float ux = cx - bx, uy = cy - by, uz = cz - bz;
    const float vx = ax - bx, vy = ay - by, vz = az - bz;
    float nx = uy * vz - uz * vy;
    float ny = uz * vx - ux * vz;
    float nz = ux * vy - uy * vx;
    const float length = sqrtf(nx * nx + ny * ny + nz * nz);
    if (length > 0.0f)
    {
        nx /= length;
        ny /= length;
        nz /= length;
    }
    const float3 ray = optixGetWorldRayDirection();
    if (nx * ray.x + ny * ray.y + nz * ray.z > 0.0f)
    {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }

    const float2 bary = optixGetTriangleBarycentrics();
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(optixGetPrimitiveIndex());
    optixSetPayload_2(__float_as_uint(nx));
    optixSetPayload_3(__float_as_uint(ny));
    optixSetPayload_4(__float_as_uint(nz));
    // `optixGetInstanceId` reports an instance accel structure's id, which a single-GAS scene
    // (this backend's shape) does not have -- it answers 0xFFFFFFFF. The triangle's own
    // instance is recovered from the primitive index instead.
    optixSetPayload_5(1u);
    optixSetPayload_6(__float_as_uint(bary.x));
    optixSetPayload_7(__float_as_uint(bary.y));
}"""


_MISS_SOURCE = """\
extern "C" __global__ void @ENTRY@()
{
    optixSetPayload_5(0u);
}""".replace("@ENTRY@", MISS_ENTRY)


def _closesthit_body_source(entry: str, triangles_field: str) -> str:
    return (_CLOSESTHIT_TEMPLATE.replace("@ENTRY@", entry)
            .replace("@TRIANGLES@", triangles_field))


def closest_hit_source(index: int = 0) -> str:
    """The closest-hit program that writes the payload's hit fields."""
    return _closesthit_body_source(closesthit_entry(index),
                                   scene_triangles_field(index))


def miss_source() -> str:
    """The miss program that clears the payload's hit flag."""
    return _MISS_SOURCE


def program_source(params_struct: str, kernel_body: str) -> str:
    """The whole OptiX device program for one reference/test kernel.

    ``kernel_body`` is the translated body of the work item, with ``trace`` already lowered
    to ``optixTrace`` and the record fields read from the unpacked payload. The closest-hit
    program here writes only the distance (the early pipeline probe); the full record's
    program is :func:`traced_program_source`.
    """
    return f"""\
#include <optix.h>

{params_struct}

// OptiX fills this from the pointer `optixLaunch` receives; its name is part of the
// pipeline's configuration, and nothing else can read the launch parameters.
__constant__ Params {LAUNCH_PARAMS_NAME};

extern "C" __global__ void {RAYGEN_ENTRY}()
{kernel_body}

// The closest-hit program writes the payload. Leaving it empty makes a hit indistinguishable
// from a miss: the raygen's initial value is what comes back either way.
extern "C" __global__ void {CLOSESTHIT_ENTRY}()
{{
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
}}
"""


def traced_program_source(header_lines: Sequence[str], helper_pieces: Sequence[str],
                          declarations: Sequence[str], kernel_body: str,
                          scene_count: int = 1,
                          prim_scenes: Sequence[int] = (),
                          prim_programs: Sequence[str] = ()) -> str:
    """The complete OptiX program for one ``@kernel`` body that calls ``trace``.

    ``header_lines`` carries the generated module's includes, typedefs and prototypes;
    ``helper_pieces`` carries this compilation's own device-helper definitions; the two
    prepended fields of ``Params`` are the traversable handle and the world-space vertex
    pointer the closest-hit program reads. Extra scenes get one handle/vertex pair each,
    and their SBT hitgroup entries select their own closest-hit program.

    ``prim_scenes`` carries the per-scene count of concrete custom-primitive classes (0 for
    a triangles-only scene); when any scene has classes the Params block gains a
    custom-GAS handle field per scene and the triangle+primitive scene trace helper is
    emitted.  ``prim_programs`` are the generated ``__intersection__`` /
    ``__closesthit__`` programs appended after the triangle hit and miss programs.
    """
    count = max(int(scene_count), 1)
    classes = [int(value) for value in prim_scenes] if prim_scenes else []
    any_prims = any(value > 0 for value in classes)
    fields: List[str] = []
    for index in range(count):
        fields.append(f"OptixTraversableHandle {scene_handle_field(index)};")
        fields.append(f"const float* {scene_triangles_field(index)};")
    if any_prims:
        for index in range(count):
            fields.append(
                f"OptixTraversableHandle {scene_custom_handle_field(index)};")
    for declaration in declarations:
        fields.append(declaration.rstrip().rstrip(";") + ";")
    parts: List[str] = [
        "#include <optix.h>",
        "#ifndef COMPLEX_UNUSED\n#define COMPLEX_UNUSED\n#endif",
        "#ifndef RANDOM_UNUSED\n#define RANDOM_UNUSED\n#endif",
        scene_trace_helper_source() if any_prims else trace_helper_source(),
    ]
    parts.extend(part for part in header_lines if part)
    parts.extend(part for part in helper_pieces if part)
    parts.append(launch_params_struct(fields))
    parts.append(f"__constant__ Params {LAUNCH_PARAMS_NAME};")
    parts.append(f'extern "C" __global__ void {RAYGEN_ENTRY}()\n{{\n{kernel_body}\n}}')
    for index in range(count):
        parts.append(closest_hit_source(index))
    parts.append(miss_source())
    parts.extend(part for part in prim_programs if part)
    return "\n\n".join(parts) + "\n"


def compile_to_optix_ir(source: str, output_path: str,
                        include_dir: Optional[str] = None,
                        arch: str = DEFAULT_ARCH,
                        include_dirs: Optional[Sequence[str]] = None) -> str:
    """Compile the program to ``.optixir`` and return the output path.

    ``nvcc --optix-ir`` is the only supported route: the OptiX device entry points are not
    linkable any other way, and the IR is what ``optixModuleCreate`` reads. ``--use_fast_math``
    is deliberately not passed -- the oracle runs IEEE arithmetic, and a fast-math rebuild
    would answer different numbers than the tests compare against.

    ``include_dirs`` are the generated cache directories a kernel program's own relative
    includes (the shared helper header, foreign module files) resolve against.
    """
    include = include_dir or _sdk_include_dir()
    if include is None:
        raise RuntimeError(
            "the OptiX SDK headers were not found: set OPTIX_PATH to the SDK's root (the "
            "folder that holds `include`) or install the SDK, whose location the registry "
            "records")
    with tempfile.TemporaryDirectory(prefix="pygpgpu_optix_") as scratch:
        source_path = os.path.join(scratch, "program.cu")
        with open(source_path, "w", encoding="utf-8") as handle:
            handle.write(source)
        command = [
            "nvcc", "--optix-ir", "-rdc=true", f"-arch={arch}", "-I", include,
            "-o", os.path.abspath(output_path), source_path,
        ]
        for directory in include_dirs or ():
            if directory:
                command.extend(["-I", directory])
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(
                f"nvcc --optix-ir failed for the generated program:\n"
                f"{completed.stdout}\n{completed.stderr}")
    return output_path


def _sdk_include_dir() -> Optional[str]:
    """The first installed SDK's ``include`` folder, from ``optix_probe``."""
    from .optix_probe import sdk_include_dirs

    directories = sdk_include_dirs()
    return directories[0] if directories else None


__all__ = [
    "CLOSESTHIT_ENTRY",
    "CUSTOM_HANDLE_FIELD",
    "CUSTOM_HANDLE_LOCAL",
    "DEFAULT_ARCH",
    "HANDLE_FIELD",
    "HANDLE_LOCAL",
    "LAUNCH_PARAMS_NAME",
    "MISS_DISTANCE",
    "MISS_ENTRY",
    "RAYGEN_ENTRY",
    "SCENE_TRACE_HELPER",
    "TRACE_HELPER",
    "TRIANGLES_FIELD",
    "closest_hit_source",
    "closesthit_entry",
    "compile_to_optix_ir",
    "launch_params_struct",
    "miss_source",
    "parameter_name",
    "program_source",
    "scene_custom_handle_field",
    "scene_custom_handle_local",
    "scene_custom_handle_parameter_name",
    "scene_handle_field",
    "scene_handle_local",
    "scene_trace_call",
    "scene_trace_helper_source",
    "scene_triangles_field",
    "trace_call",
    "trace_helper_source",
    "traced_program_source",
]
