"""Emitting ``trace`` / ``trace_any`` from the four arrays a scene flattened into.

The launch already replaced the ``rt.Scene`` argument by four arrays in its own position
(``kernel/decorator/rt_scene.py``), so the translator sees plain array parameters. A
``trace`` call therefore needs three things, and nothing about a Scene type:

1. the helper, declared once per generated source;
2. a local record the translator hoists (its type is the registered structure);
3. the call, joining the four array names with the ray's components.

The scene's python name is recovered from the call's first argument: only a bare parameter
name can be traced, and the four arrays were named after it.
"""
from __future__ import annotations

import ast
from typing import List, Optional, Tuple

from .. import structs
from ..device_builtins import rt as rt_codegen
from ..device_builtins.rt import TRACE_BUILTINS
from .notation import Translated
from .predicates import is_vec
from ..device_builtins.rt import scene_handle_parameter_name, scene_parameter_names


def _hit_struct() -> str:
    """The hit record's registered C name -- the one spelling of its type."""
    from ...rt.hit import hit_dtype  # noqa: PLC0415 (import cycle)

    return structs.register(hit_dtype())


class _RtTraceMixin:
    """The emitter for the two ray-tracing builtins, composed into ``FunctionTranslator``.

    The default traversal is the linear loop ``device_builtins/rt`` writes: correct on
    every CUDA device, and the reference the interpreter compares against. When the body
    is compiled a second time as an OptiX raygen program (``optix=True``), the call lowers
    to ``optixTrace`` instead; see ``pygpgpu/rt/optix_codegen.py``.
    """

    def _scene_parameter_name(self, name: str) -> Optional[str]:
        """The scene parameter ``name`` names, when the four flattened arrays are present."""
        if not name.isidentifier():
            return None
        vertices, indices, instances, count = scene_parameter_names(name)
        declared = {parameter for parameter, _type in self.params}
        if all(parameter in declared for parameter in (vertices, indices, instances, count)):
            return name
        return None

    def _visit_scene_method_trace(self, node: ast.Call) -> Optional[Translated]:
        """``scene.trace(...)`` / ``scene.trace_any(...)`` as sugar for the builtins.

        The Scene parameter is flattened to four device arrays before translation, so the
        receiver is recognized by the four array names it produced rather than by a device
        Scene value. Both positional and the builtin's keyword arguments are accepted, and
        ``scene.trace(ray)`` accepts a single :class:`rt.Ray` value.
        """
        func = node.func
        if not isinstance(func, ast.Attribute):
            return None
        name = func.attr
        if name not in TRACE_BUILTINS:
            return None
        scene = self._scene_expression_name(func.value)
        if scene is None:
            return None
        names = ("origin", "direction", "tmin", "tmax")
        if len(node.args) > len(names):
            self._error(
                f"scene.{name}(origin, direction[, tmin[, tmax]]) or scene.{name}(ray) "
                f"takes at most 4 arguments, got {len(node.args)}", node)
        supplied: List[Optional[ast.expr]] = [None, None, None, None]
        for position, argument in enumerate(node.args):
            supplied[position] = argument
        for keyword in node.keywords:
            if keyword.arg is None:
                self._error(f"scene.{name}() does not accept **kwargs", node)
            if keyword.arg not in names:
                self._error(
                    f"scene.{name}() got an unexpected keyword argument '{keyword.arg}'",
                    node)
            position = names.index(keyword.arg)
            if supplied[position] is not None:
                self._error(
                    f"scene.{name}() got multiple values for argument '{keyword.arg}'",
                    node)
            supplied[position] = keyword.value
        origin_node = supplied[0]
        direction_node = supplied[1]
        if origin_node is None:
            self._error(f"scene.{name}() requires a ray, or origin and direction", node)
        origin_value = self._visit_expression(origin_node)
        if self._ray_access(origin_value[1]) is not None:
            translated: List[Translated] = [(scene, "scene"), origin_value]
            if direction_node is not None:
                translated.append(self._visit_expression(direction_node))
            if supplied[2] is not None:
                translated.append(self._visit_expression(supplied[2]))
            if supplied[3] is not None:
                translated.append(self._visit_expression(supplied[3]))
            return self._emit_trace_builtin(name, translated, node)
        if direction_node is None:
            self._error(
                f"scene.{name}() requires origin and direction, or a single Ray", node)
        translated = [
            (scene, "scene"),
            origin_value,
            self._visit_expression(direction_node),
        ]
        tmin_node = supplied[2]
        tmax_node = supplied[3]
        if tmin_node is not None:
            translated.append(self._visit_expression(tmin_node))
        elif tmax_node is not None:
            # Keep tmax in its positional slot while using the builtin's own tmin default.
            translated.append(("1e-3f", "float"))
        if tmax_node is not None:
            translated.append(self._visit_expression(tmax_node))
        return self._emit_trace_builtin(name, translated, node)

    def _ray_access(self, t: object) -> Optional[str]:
        """The member-access prefix for a ``Ray`` record value or pointer, or None."""
        from ...rt.hit import ray_dtype  # noqa: PLC0415 (import cycle)
        from .predicates import is_ptr  # noqa: PLC0415 (sibling helper)

        if isinstance(t, tuple) and is_ptr(t):
            dtype = structs.dtype_for(t[1]) if isinstance(t[1], str) else None
            return "->" if dtype == ray_dtype() else None
        if isinstance(t, str):
            dtype = structs.dtype_for(t)
            return "." if dtype == ray_dtype() else None
        return None

    def _emit_trace_builtin(self, name: str, args: List[Translated],
                            node: ast.Call) -> Translated:
        """``trace(scene, ray)`` or ``trace(scene, origin, direction[, tmin[, tmax]])``."""
        self.uses_trace = True
        if self.launch_backend not in ("cuda", "hip", "metal"):
            self._error(
                f"gpu.{name}() has no {self.launch_backend} implementation: ray tracing is "
                f"available on the CUDA backend (OptiX or linear), the HIP backend (HIP RT), "
                f"the Metal backend (Metal Ray Tracing), and on the python backend as a "
                f"serial oracle; the traversal is emitted per backend and only those "
                f"implementations exist so far", node)
        if not args:
            self._error(
                f"gpu.{name}() needs a scene and a ray: trace(scene, ray) or "
                f"trace(scene, origin, direction)", node)
        scene = _scene_name(args[0][0] if isinstance(args[0], tuple) else str(args[0]))
        if scene is None:
            self._error(
                f"gpu.{name}()'s first argument must be an rt.Scene kernel parameter named "
                f"directly", node)
        if len(args) >= 2:
            access: Optional[str] = self._ray_access(args[1][1])
            if access is not None:
                if len(args) != 2:
                    self._error(
                        f"gpu.{name}(scene, ray) takes exactly 2 arguments: a Ray carries "
                        f"its own origin, direction, tmin and tmax. Use the origin/direction "
                        f"shorthand when you want an explicit window", node)
                ray_code: str = args[1][0]
                ray_prefix: str = f"({ray_code}){access}"
                origin = (f"{ray_prefix}origin.x", f"{ray_prefix}origin.y",
                          f"{ray_prefix}origin.z")
                direction = (f"{ray_prefix}direction.x", f"{ray_prefix}direction.y",
                             f"{ray_prefix}direction.z")
                tmin_code = f"{ray_prefix}tmin"
                tmax_code = f"{ray_prefix}tmax"
            else:
                if not 3 <= len(args) <= 5:
                    self._error(
                        f"gpu.{name}(scene, origin, direction[, tmin[, tmax]]) takes 3 to 5 "
                        f"arguments, or a single Ray as gpu.{name}(scene, ray); got "
                        f"{len(args)}", node)
                origin = self._ray_components(args[1], "origin", name, node)
                direction = self._ray_components(args[2], "direction", name, node)
                tmin_code = args[3][0] if len(args) > 3 else "1e-3f"
                tmax_code = args[4][0] if len(args) > 4 else "3.402823466e+38f"
        else:
            self._error(
                f"gpu.{name}() needs a ray: pass trace(scene, ray) or "
                f"trace(scene, origin, direction)", node)
        record_type = _hit_struct()
        self._declare_hit_record()
        local = f"_rt_hit_{self._next_temp()}"
        self._hoist_declaration(local, record_type, zero=None)
        manifest = self.rt_prim_manifests.get(scene)
        native_hip = (self.launch_backend == "hip" and not self._optix_syntax
                      and manifest is not None
                      and bool(getattr(manifest, "classes", None)))
        if self._optix_syntax:
            call = self._emit_optix_trace(name, scene, origin, direction, tmin_code,
                                          tmax_code, local, node)
        elif self.launch_backend == "hip":
            call = self._emit_hiprt_trace(name, scene, origin, direction, tmin_code,
                                          tmax_code, local, node)
        elif self.launch_backend == "metal":
            call = self._emit_metal_trace(name, scene, origin, direction, tmin_code,
                                          tmax_code, local, node)
        else:
            call = self._emit_linear_trace(name, scene, origin, direction, tmin_code,
                                           tmax_code, local, node)
        if self._optix_syntax or native_hip:
            prim_call = None
        else:
            prim_call = self._emit_rt_prim_call(
                scene, local, origin, direction, tmin_code, tmax_code,
                name == "trace_any", node)
        if prim_call is not None:
            call = f"({call}, {prim_call}, {local})"
        if name == "trace_any":
            return f"(({call}).hit != 0.0f)", "bool"
        return call, record_type

    def _emit_optix_trace(self, name: str, scene: str, origin, direction, tmin_code: str,
                          tmax_code: str, record: str, node: ast.Call) -> str:
        """The same call lowered to ``optixTrace`` inside the generated raygen program."""
        from ...rt import optix_codegen  # noqa: PLC0415 (rt imports kernel lazily)

        vertices, indices, instances, count = scene_parameter_names(scene)
        for parameter in (vertices, indices, instances, count):
            if parameter not in {declared for declared, _t in self.params}:
                self._error(
                    f"gpu.{name}() traces '{scene}', but this launch did not bind the "
                    f"scene's arrays to the kernel", node)
        scene_index = (self._optix_scene_names.index(scene)
                       if scene in self._optix_scene_names else 0)
        handle_code:str = self._optix_scene_handle_params.get(scene) or \
            optix_codegen.scene_handle_local(scene_index)
        any_hit = name == "trace_any"
        manifest = self.rt_prim_manifests.get(scene)
        if manifest is None:
            return optix_codegen.trace_call(
                handle_code, instances,
                origin, direction, f"({tmin_code})", f"({tmax_code})", record=record,
                sbt_offset=str(scene_index), any_hit=any_hit)
        self._rt_prim_ensure_optix_programs(scene, manifest)
        custom_handle = (self._optix_scene_custom_handles.get(scene)
                         or optix_codegen.scene_custom_handle_local(scene_index))
        prim_sbt_offset = self._optix_prim_sbt_offset(scene)
        return optix_codegen.scene_trace_call(
            handle_code, count, custom_handle, str(prim_sbt_offset), instances,
            origin, direction, f"({tmin_code})", f"({tmax_code})", record=record,
            any_hit=any_hit)

    def _optix_prim_sbt_offset(self, scene: str) -> int:
        """The absolute SBT hitgroup index base of ``scene``'s custom primitives."""
        base = len(self._optix_scene_names) or 1
        for name in self._optix_scene_names:
            if name == scene:
                return base
            manifest = self.rt_prim_manifests.get(name)
            if manifest is not None:
                base += len(manifest.classes)
        return base

    def _emit_hiprt_trace(self, name: str, scene: str,
                          origin, direction, tmin_code: str, tmax_code: str,
                          record: str, node: ast.Call) -> str:
        """The same call lowered to HIP RT inside an ordinary HIP kernel."""
        vertices, indices, instances, count = scene_parameter_names(scene)
        handle_name: str = (self._optix_scene_handle_params.get(scene)
                            or scene_handle_parameter_name(scene))
        declared = {parameter for parameter, _t in self.params}
        manifest = self.rt_prim_manifests.get(scene)
        if manifest is not None and getattr(manifest, "classes", None):
            functable = rt_codegen.scene_functable_parameter_name(scene)
            descriptor = rt_codegen.scene_prim_desc_parameter_name(scene)
            for parameter in (vertices, indices, instances, count, handle_name,
                              functable, descriptor):
                if parameter not in declared:
                    self._error(
                        f"gpu.{name}() traces '{scene}', but this launch did not bind "
                        f"the scene's arrays, handle and custom primitive traversal "
                        f"state to the kernel", node)
            helper = self._rt_prim_ensure_hiprt_helper(scene, manifest)
            return rt_codegen.hiprt_prim_trace_call(
                helper, handle_name, instances, f"({count})", functable, descriptor,
                origin, direction, f"({tmin_code})", f"({tmax_code})",
                any_hit=(name == "trace_any"), record=record)
        for parameter in (vertices, indices, instances, count, handle_name):
            if parameter not in declared:
                self._error(
                    f"gpu.{name}() traces '{scene}', but this launch did not bind the "
                    f"scene's arrays and handle to the kernel", node)
        self._emit_hiprt_trace_helper()
        return rt_codegen.hiprt_trace_call(
            handle_name, instances, origin, direction, f"({tmin_code})", f"({tmax_code})",
            any_hit=(name == "trace_any"), record=record)

    def _emit_hiprt_trace_helper(self) -> None:
        """Declare the HIP RT traversal helper once per translation unit."""
        source = rt_codegen.hiprt_trace_source()
        if source not in self.device_helpers:
            self.device_helpers.append(source)

    def _emit_metal_trace(self, name: str, scene: str,
                          origin, direction, tmin_code: str, tmax_code: str,
                          record: str, node: ast.Call) -> str:
        """The same call lowered to Metal Ray Tracing inside an MSL compute kernel."""
        vertices, indices, instances, count = scene_parameter_names(scene)
        handle_name: str = (self._optix_scene_handle_params.get(scene)
                            or scene_handle_parameter_name(scene))
        declared = {parameter for parameter, _t in self.params}
        for parameter in (vertices, indices, instances, count, handle_name):
            if parameter not in declared:
                self._error(
                    f"gpu.{name}() traces '{scene}', but this launch did not bind the "
                    f"scene's arrays and handle to the kernel", node)
        self._emit_metal_trace_helper()
        return rt_codegen.metal_trace_call(
            handle_name, vertices, instances, count, origin, direction,
            f"({tmin_code})", f"({tmax_code})", any_hit=(name == "trace_any"),
            record=record)

    def _emit_metal_trace_helper(self) -> None:
        """Declare the Metal Ray Tracing helper once per translation unit."""
        source = rt_codegen.metal_trace_source()
        if source not in self.device_helpers:
            self.device_helpers.append(source)

    def _emit_linear_trace(self, name: str, scene: str, origin, direction, tmin_code: str,
                           tmax_code: str, record: str, node: ast.Call) -> str:
        """The traversal as a loop over the scene's triangles."""
        vertices, indices, instances, count = scene_parameter_names(scene)
        for parameter in (vertices, indices, instances, count):
            if parameter not in {declared for declared, _t in self.params}:
                self._error(
                    f"gpu.{name}() traces '{scene}', but this launch did not bind the "
                    f"scene's arrays to the kernel", node)

        self._emit_trace_helper()
        return rt_codegen.trace_call(vertices, indices, instances, f"({count})",
                                     origin, direction, f"({tmin_code})", f"({tmax_code})",
                                     any_hit=(name == "trace_any"), record=record)

    def _declare_hit_record(self) -> None:
        """Make the record's typedef part of the kernel's structure block.

        The record is a local of the caller, not a parameter, so ``structure_dtypes``
        cannot find it among ``params``; ``private_structs`` is where a structure the body
        builds joins that block, spelled by the package's own renderer.
        """
        from ...rt.hit import hit_dtype  # noqa: PLC0415 (import cycle)

        dtype = hit_dtype()
        if dtype not in self.private_structs:
            self.private_structs.append(dtype)

    def _emit_trace_helper(self) -> None:
        """Declare the traversal helper once per translation unit."""
        source = rt_codegen.trace_source(self.backend)
        if source not in self.device_helpers:
            self.device_helpers.append(source)

    def _scene_argument(self, value: ast.expr, node: ast.Call) -> Translated:
        """The scene name a ``trace`` call names, as its own pseudo-value.

        Nothing on the device holds a Scene: the launch already replaced it by four arrays.
        The name is what those four parameters were built from, so it is answered as a string
        the emitter reads -- not as a typed device value.
        """
        name = self._scene_expression_name(value)
        if name is None:
            self._error(
                "gpu.trace()'s scene must be a kernel parameter named directly", node)
        return name, "scene"

    def _scene_expression_name(self, value: ast.expr) -> Optional[str]:
        """Resolve a bare scene parameter or a nested ``rt.Scene`` object member."""
        if isinstance(value, ast.Name):
            return self._scene_parameter_name(value.id)
        if not isinstance(value, ast.Attribute):
            return None
        parts: List[str] = []
        cursor: ast.expr = value
        while isinstance(cursor, ast.Attribute):
            parts.append(cursor.attr)
            cursor = cursor.value
        if not isinstance(cursor, ast.Name):
            return None
        path = cursor.id + "." + ".".join(reversed(parts))
        alias = self.object_scene_members.get(path)
        if alias is not None and self._scene_parameter_name(alias) is not None:
            return alias
        return None

    def _ray_components(self, value: Translated, role: str, name: str,
                        node: ast.Call) -> Tuple[str, str, str]:
        """The three component codes of a ray's origin or direction.

        A ray is spelled per component, which is what the device loop wants: no vector type
        crosses the call. The value may be a vector already (`o[i]` on a float3 array
        answers the element's type) or a pointer to one (the subscript path answers the
        container's element type); both spell the same three fields.
        """
        from .predicates import is_ptr  # noqa: PLC0415 (sibling helper)

        code, t = value
        if is_ptr(t):
            element = t[1]
            if element not in ("float3", "double3"):
                self._error(
                    f"gpu.{name}()'s {role} must be a float3 value, got an array of "
                    f"{element}", node)
            return (f"({code}).x", f"({code}).y", f"({code}).z")
        if not is_vec(t) or t not in ("float3", "double3"):
            self._error(
                f"gpu.{name}()'s {role} must be a float3 value (pygf.float3, or an element "
                f"of a float3 array), got {t if isinstance(t, str) else type(t).__name__}",
                node)
        return (f"({code}).x", f"({code}).y", f"({code}).z")


def _scene_name(value: object) -> "str | None":
    """The kernel parameter name a traced scene stands for, or None when it is not one."""
    return value if isinstance(value, str) and value.isidentifier() else None


__all__ = ["TRACE_BUILTINS", "_RtTraceMixin", "named_arguments", "scene_parameter_names"]


def named_arguments(tree_args: List[object], names: List[str]) -> List[object]:
    """The parameter nodes, renamed to ``names`` and padded when a scene became four.

    ``tree_args`` is the body's own argument nodes (one per declared parameter); ``names``
    is the launch's normalized name list, which is LONGER when a scene argument became four
    arrays. The nodes carry only a name, so a fresh ``ast.arg`` is the same value -- and a
    synthetic node stands for each of the three arrays a scene adds.
    """
    import ast as _ast

    renamed: List[object] = []
    for position, name in enumerate(names):
        node = tree_args[position] if position < len(tree_args) else _ast.arg(arg=name)
        try:
            node.arg = name
        except AttributeError:
            node = _ast.arg(arg=name)
        renamed.append(node)
    return renamed
