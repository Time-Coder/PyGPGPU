"""Source-level coverage for custom primitives on the Metal Ray Tracing backend."""
from __future__ import annotations

import numpy as np

from pygpgpu import float3, kernel, rt, trace
from pygpgpu.kernel import structs
from pygpgpu.kernel.decorator import infer_ctype
from pygpgpu.kernel.decorator.rt_scene import flatten_scene_arguments
from pygpgpu.kernel.metal_codegen import prelude
from pygpgpu.kernel.translator import FunctionTranslator
from pygpgpu.rt import metal_scene


class MetalSphere(rt.Prim):
    def __init__(self):
        self.center = np.zeros(3, dtype=np.float32)
        self.radius = 1.0
        self.dirty = True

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
        return rt.PrimHit(t=-b, normal=(0.0, 0.0, 1.0), uv=(0.25, 0.75))

    def any_hit(self, ray):
        return True


@kernel
def metal_shoot(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = h.t if h else -1.0


def test_generated_metal_custom_primitive_source_is_valid_msl(tmp_path):
    scene = rt.Scene([rt.Instance(MetalSphere(), id=2)])
    out = np.zeros(2, np.float32)
    origins = np.zeros(2, dtype=float3)
    directions = np.zeros(2, dtype=float3)
    origins[0] = float3(0.0, 0.0, 3.0)
    directions[0] = float3(0.0, 0.0, -1.0)
    manifests: dict = {}
    values, names = flatten_scene_arguments(
        metal_shoot.raw_func, "", [out, scene, origins, directions], "metal", None,
        manifest_sink=manifests, type_map={})
    types = [infer_ctype(value) for value in values]
    translator = FunctionTranslator(
        metal_shoot.raw_func, types, "metal",
        lambda name: metal_shoot.raw_func.__globals__.get(name),
        {}, is_kernel=True, launch_backend="metal", argument_names=names,
        rt_prim_manifests=manifests)
    translator.translate()
    rendered = translator.render_kernels("metal_shoot_test")
    assert len(rendered) == 1
    name, source = rendered[0]
    assert "primitive_acceleration_structure _rt_handle_scene" in source
    assert "MetalSphere" in translator.rt_prim_definitions[-1] or \
        any("MetalSphere" in piece for piece in translator.rt_prim_definitions)
    assert any("_rt_prim_trace_scene" in piece
               for piece in translator.rt_prim_definitions)
    entries: list = list(translator.structure_dtypes())
    for dtype in translator.rt_prim_structs:
        if not any((entry[0] if isinstance(entry, tuple) else entry) == dtype
                   for entry in entries):
            entries.append((dtype, None))
    typedefs = structs.render_structures(entries, "metal")
    helper_text = "\n".join(list(translator.device_helpers)
                            + list(translator.rt_prim_definitions))
    full = "\n".join([prelude(), typedefs, helper_text, source])
    from _helpers.test_metal_codegen_helpers import _syntax_diagnostics
    from metal_address_space import check_address_spaces

    assert not check_address_spaces(full)
    ok, diagnostics = _syntax_diagnostics(full)
    assert ok, diagnostics


def test_metal_capability_probe_reports_the_reason_off_macos():
    usable, reason = metal_scene.available()
    if not usable:
        assert reason
