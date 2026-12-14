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

The record, the traversal and the payload
-----------------------------------------
The payload is ``unsigned int`` only (OptiX refuses any other type), so the record's fields
travel as one ``uint4`` pair, written by the closest-hit program from
``optixGetRayTmax`` / ``optixGetWorldRayIntersectionDistance`` style calls and unpacked by
the raygen into the local record the kernel body uses.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import List, Optional


#: The entry point names the pipeline refers to.
RAYGEN_ENTRY = "__raygen__main"
CLOSESTHIT_ENTRY = "__closesthit__main"

#: The launch-parameter variable's name; the pipeline is configured with the same string.
LAUNCH_PARAMS_NAME = "params"


def launch_params_struct(member_lines: List[str]) -> str:
    """The ``Params`` structure a launch carries, one member declaration per line."""
    body = "\n".join(f"    {line}" for line in member_lines)
    return f"struct Params\n{{\n{body}\n}};"


def program_source(params_struct: str, kernel_body: str) -> str:
    """The whole OptiX device program for one kernel.

    ``kernel_body`` is the translated body of the work item, with ``trace`` already lowered
    to ``optixTrace`` and the record fields read from the unpacked payload.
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


def compile_to_optix_ir(source: str, output_path: str,
                        include_dir: Optional[str] = None,
                        arch: str = "sm_89") -> str:
    """Compile the program to ``.optixir`` and return the output path.

    ``nvcc --optix-ir`` is the only supported route: the OptiX device entry points are not
    linkable any other way, and the IR is what ``optixModuleCreate`` reads. ``--use_fast_math``
    is deliberately not passed -- the oracle runs IEEE arithmetic, and a fast-math rebuild
    would answer different numbers than the tests compare against.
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
    "LAUNCH_PARAMS_NAME",
    "RAYGEN_ENTRY",
    "compile_to_optix_ir",
    "launch_params_struct",
    "program_source",
]
