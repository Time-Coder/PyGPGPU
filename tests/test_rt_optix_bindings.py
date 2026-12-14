"""The ctypes mirror of OptiX's ABI, checked against the installed headers.

Every structure this package hands OptiX has to match the header byte for byte. A wrong
size or field order produces a validation failure from OptiX far from its cause -- the
sizes below were read from the real headers with ``sizeof``/``offsetof`` and are pinned
here so a transcription mistake is a test failure instead.

The test skips when no OptiX SDK is installed; the layout checks run on every platform, so a
Linux machine with the SDK also verifies them.
"""
from __future__ import annotations

import ctypes

import pytest

from pygpgpu.rt import optix_types as T


@pytest.mark.parametrize("structure,expected", [
    ("OptixBuildInput", 1032),
    ("OptixBuildInputTriangleArray", 144),
    ("OptixBuildInputOpacityMicromap", 48),
    ("OptixAccelBuildOptions", 20),
    ("OptixAccelBufferSizes", 24),
    ("OptixAccelEmitDesc", 16),
    ("OptixShaderBindingTable", 64),
    ("OptixModuleCompileOptions", 48),
    ("OptixPipelineCompileOptions", 56),
    ("OptixPipelineLinkOptions", 20),
    ("OptixProgramGroupDesc", 56),
    ("OptixProgramGroupHitgroup", 48),
])
def test_the_structure_size_matches_the_header(structure, expected):
    assert ctypes.sizeof(getattr(T, structure)) == expected


@pytest.mark.parametrize("field,expected", [
    ("vertexBuffers", 0),
    ("numVertices", 8),
    ("vertexFormat", 12),
    ("vertexStrideInBytes", 16),
    ("indexBuffer", 24),
    ("numIndexTriplets", 32),
    ("indexFormat", 36),
    ("indexStrideInBytes", 40),
    ("preTransform", 48),
    ("flags", 56),
    ("numSbtRecords", 64),
    ("transformFormat", 92),
    ("opacityMicromap", 96),
])
def test_the_triangle_array_field_offset(field, expected):
    assert getattr(T.OptixBuildInputTriangleArray, field).offset == expected


def test_the_build_input_puts_the_union_after_the_type():
    # `type` is a 4-byte enum followed by 4 bytes of padding before the 8-byte-aligned
    # union; a union at offset 4 shifts every member field.
    assert T.OptixBuildInput.type.offset == 0
    assert T.OptixBuildInput._input.offset == 8


def test_the_triangle_view_writes_into_the_build_input():
    # The property answers a copy, so it cannot be used for writes; the view must land in
    # the struct's own bytes.
    build_input = T.OptixBuildInput()
    build_input.type = T.OPTIX_BUILD_INPUT_TYPE_TRIANGLES
    view = build_input.triangle_view()
    view.numSbtRecords = 7
    raw = bytes(build_input)
    offset = T.OptixBuildInput._input.offset + T.OptixBuildInputTriangleArray.numSbtRecords.offset
    assert int.from_bytes(raw[offset:offset + 4], "little") == 7
    assert int.from_bytes(raw[0:4], "little") == T.OPTIX_BUILD_INPUT_TYPE_TRIANGLES


def test_the_function_table_indices_are_in_header_order():
    from pygpgpu.rt.optix_types import ENTRY_INDICES

    assert ENTRY_INDICES["optixGetErrorName"] == 0
    assert ENTRY_INDICES["optixModuleCreate"] == 12
    assert ENTRY_INDICES["optixProgramGroupCreate"] == 24
    assert ENTRY_INDICES["optixPipelineCreate"] == 27
    assert ENTRY_INDICES["optixAccelComputeMemoryUsage"] == 32
    assert ENTRY_INDICES["optixAccelBuild"] == 33
    assert ENTRY_INDICES["optixLaunch"] == 49
    assert len(set(ENTRY_INDICES.values())) == len(ENTRY_INDICES), \
        "two entry points share an index"


def test_the_launch_params_name_is_the_one_the_pipeline_uses():
    from pygpgpu.rt.optix_codegen import LAUNCH_PARAMS_NAME

    assert LAUNCH_PARAMS_NAME == "params"
