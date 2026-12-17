"""Source-level and host-side coverage for the Metal Ray Tracing backend.

The device execution tests live in ``test_rt_cross_backend.py`` and skip where
Metal Ray Tracing is unavailable (including this Windows development host).
These tests pin the generated MSL helper shape, the argument parser's recognition
of ``primitive_acceleration_structure`` and the capability/flattening behavior.
"""
from __future__ import annotations

import platform

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace
from pygpgpu.kernel.decorator.rt_scene import flatten_scene_arguments
from pygpgpu.kernel.device_builtins import rt as rt_codegen
from pygpgpu.kernel.metal_codegen import prelude
from pygpgpu.kernel.translator import FunctionTranslator
from pygpgpu.metal.oop.program_parser import ProgramParser
from pygpgpu.rt import metal_scene


@kernel
def generated_metal_trace(out, scene):
    h = trace(scene, float3(0.25, 0.25, 1.0), float3(0.0, 0.0, -1.0))
    out[0] = h.t if h else -1.0


def test_translated_metal_trace_source_parses_with_acceleration_structure(tmp_path):
    names = ["out", "_rt_vertices_scene", "_rt_indices_scene",
             "_rt_instances_scene", "_rt_count_scene", "_rt_handle_scene"]
    types = [("*", "float"), ("*", "float"), ("*", "uint"), ("*", "uint"),
             "int", "ulong"]
    translator = FunctionTranslator(
        generated_metal_trace.raw_func, types, "metal",
        lambda name: generated_metal_trace.raw_func.__globals__.get(name),
        {}, is_kernel=True, launch_backend="metal", argument_names=names)
    translator.translate()
    rendered = translator.render_kernels("generated_metal_trace_test")
    assert len(rendered) == 1
    name, source = rendered[0]
    assert "primitive_acceleration_structure _rt_handle_scene" in source
    assert rt_codegen.METAL_HELPER in source
    assert any(rt_codegen.METAL_HELPER in helper
               for helper in translator.device_helpers)
    source_path = tmp_path / "generated_trace.metal"
    source_path.write_text(prelude() + "\n" + source, encoding="utf-8")
    parser = ProgramParser()
    parser.parse(str(source_path))
    arg = parser.kernel_infos[name].args["_rt_handle_scene"]
    assert arg.is_acceleration_structure
    assert arg.type_str == "primitive_acceleration_structure"


def test_metal_trace_source_shape_and_intersector():
    source = rt_codegen.metal_trace_source()
    assert "\n\n" not in source
    first = source.splitlines()[0]
    assert first.startswith("static inline int ")
    assert rt_codegen.METAL_HELPER in first
    assert "primitive_acceleration_structure scene" in first
    assert "intersector<triangle_data>" in source
    assert "intersection_type::triangle" in source
    assert "triangle_barycentric_coord" in source
    assert "thread float* out_t" in source
    call = rt_codegen.metal_trace_call(
        "_rt_handle_scene", "_rt_vertices_scene", "_rt_instances_scene",
        "_rt_count_scene", ("ox", "oy", "oz"), ("dx", "dy", "dz"),
        "tmin", "tmax", False, "rec")
    assert rt_codegen.METAL_HELPER in call
    assert "rec.position" in call
    assert "&rec.hit" in call
    assert "&rec.prim_id" in call
    assert call.endswith(", rec)")


def test_metal_acceleration_structure_argument_parses_and_checks(tmp_path):
    from pygpgpu.metal.oop.program_parser import ProgramParser

    source = tmp_path / "rt_args.metal"
    source.write_text(
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void trace_it(device float* out [[buffer(0)]],\n"
        "                     primitive_acceleration_structure scene [[buffer(1)]],\n"
        "                     uint3 tid [[thread_position_in_grid]]) {\n"
        "    out[tid.x] = 1.0f;\n"
        "}\n",
        encoding="utf-8")
    parser = ProgramParser()
    parser.parse(str(source))
    info = parser.kernel_infos["trace_it"]
    arg = info.args["scene"]
    assert arg.type_str == "primitive_acceleration_structure"
    assert arg.is_acceleration_structure
    arg.check_type(12345)
    with pytest.raises(TypeError, match="acceleration-structure handle"):
        arg.check_type("not-a-handle")


def test_metal_named_refusal_reason_off_macos():
    if platform.system() != "Darwin":
        usable, reason = metal_scene.available()
        assert not usable
        assert "requires macOS" in reason
    else:
        usable, reason = metal_scene.available()
        assert usable or reason


def test_metal_scene_flattens_to_five_arguments_when_unavailable():
    if metal_scene.available()[0]:
        pytest.skip("Metal Ray Tracing is usable here; exercised by cross-backend tests")

    def scene_kernel(out, scene):
        pass

    vertices, indices = rt.samples.unit_triangle()
    scene = rt.Scene([rt.Instance(rt.Triangles(vertices, indices))])
    values, names = flatten_scene_arguments(
        scene_kernel, "", [np.zeros(1, np.float32), scene], "metal", None)
    assert len(values) == 6
    assert names == ["out", "_rt_vertices_scene", "_rt_indices_scene",
                     "_rt_instances_scene", "_rt_count_scene", "_rt_handle_scene"]
    assert int(values[-1]) == 0
