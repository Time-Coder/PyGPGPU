"""Translator support for custom ``rt.Prim`` callbacks and scene traversal helpers."""
from __future__ import annotations

import types
from typing import Dict, List, Optional, Tuple

from .notation import PTR
from .walk import short_hash


class _RtPrimsMixin:

    def _rt_prim_note_struct(self, dtype: object) -> None:
        from .. import structs

        dtype_obj = dtype if hasattr(dtype, "fields") else None
        if dtype_obj is None:
            return
        if dtype_obj not in self.private_structs:
            self.private_structs.append(dtype_obj)
        if dtype_obj not in self.rt_prim_structs:
            self.rt_prim_structs.append(dtype_obj)
        # Ensure the name is registered so structure_dtypes/renderers see it.
        structs.register(dtype_obj)

    def _rt_prim_type_names(self) -> Tuple[str, str, str]:
        from .. import structs
        from ...rt.hit import Ray, ray_dtype
        from ...rt.prim import PrimHit, prim_hit_dtype

        pair = []
        for cls, dtype in ((Ray, ray_dtype()), (PrimHit, prim_hit_dtype())):
            structs.register_name_hint(dtype, cls)
            name = structs.register(dtype)
            self._rt_prim_note_struct(dtype)
            pair.append(name)
        hit_name = self._rt_hit_struct_name()
        return hit_name, pair[0], pair[1]

    def _rt_hit_struct_name(self) -> str:
        from .. import structs
        from ...rt.hit import Hit, hit_dtype

        dtype = hit_dtype()
        structs.register_name_hint(dtype, Hit)
        name = structs.register(dtype)
        self._rt_prim_note_struct(dtype)
        return name

    def _rt_prim_hit_type_name(self) -> str:
        from .. import structs
        from ...rt.prim import PrimHit, prim_hit_dtype

        dtype = prim_hit_dtype()
        structs.register_name_hint(dtype, PrimHit)
        name = structs.register(dtype)
        self._rt_prim_note_struct(dtype)
        return name

    def _rt_prim_zero_literal(self, type_name: str) -> str:
        if self._opencl_syntax:
            return f"(({type_name}){{0}})"
        return f"({type_name}{{0}})"

    def _rt_prim_shape_args(self, spec: object, callee: object) -> List[str]:
        shape_args: List[str] = []
        for array_name, dim in getattr(callee, "shapes_used", ()) or ():
            attr_name = array_name[6:] if str(array_name).startswith("_self_") \
                else str(array_name)
            attr = spec.array_attr(attr_name)  # type: ignore[attr-defined]
            if attr is None:
                raise SyntaxError(
                    f"custom primitive callback reads shape of unsupported array "
                    f"'{array_name}'")
            shape = tuple(attr.shape)
            if dim >= 0 and dim < len(shape):
                shape_args.append(str(int(shape[dim])))
                continue
            raise SyntaxError(
                f"custom primitive callback shape query '{array_name}.shape[{dim}]' "
                f"is not a constant dimension of a packed primitive attribute")
        return shape_args

    def _rt_prim_callback_info(self, spec: object, method: str,
                               manifest: object,
                               intersect_info: Optional[object] = None) -> object:
        from .rt_prim_code import PrimCallbackInfo

        from .. import structs

        struct_name = structs.register(spec.struct_dtype, manifest.count)  # type: ignore[attr-defined]
        key = (getattr(spec, "key"), method, self.backend, self._optix_syntax,
               struct_name)
        cached = self._rt_prim_cache.get(key)
        if cached is not None:
            return cached
        from . import FunctionTranslator
        from .receivers import _helper_globals

        func = spec.intersect if method == "intersect" else spec.any_hit  # type: ignore[attr-defined]
        self_param = (spec.intersect_self_param if method == "intersect"  # type: ignore[attr-defined]
                      else spec.any_hit_self_param)  # type: ignore[attr-defined]
        if not isinstance(func, types.FunctionType):
            raise SyntaxError(
                f"custom primitive callback {method} must be a plain Python function")
        structs.register_name_hint(spec.struct_dtype, spec.cls)  # type: ignore[attr-defined]
        _hit_name, ray_name, _prim_hit_name = self._rt_prim_type_names()
        self_attr_types: Dict[str, object] = {}
        for attr in spec.array_attrs:  # type: ignore[attr-defined]
            self_attr_types[attr.name] = (PTR, attr.elem_type)
        self_struct_type = (PTR, struct_name)
        self_struct_members = {name: name for name in spec.scalar_attrs}  # type: ignore[attr-defined]
        code = getattr(func, "__code__", None)
        ray_param = code.co_varnames[1] if code is not None and code.co_argcount >= 2 \
            else "ray"
        param_types: List[object] = (
            [(PTR, ray_name), self_struct_type] + list(self_attr_types.values()))
        callee: FunctionTranslator = FunctionTranslator(
            func, param_types, self.backend,
            _helper_globals(func, self.resolve_global), self.device_cache,
            is_kernel=False, self_param=self_param, self_attr_types=self_attr_types,
            self_owner=spec.cls, launch_backend=self.launch_backend,  # type: ignore[attr-defined]
            self_struct_members=self_struct_members,
            self_struct_type=self_struct_type, receiver_as_argument=False,
            type_map=self.type_map, private_pointer_params={ray_param},
            rt_prim_manifests=self.rt_prim_manifests,
            rt_prim_definitions=self.rt_prim_definitions,
            rt_prim_cache=self._rt_prim_cache,
            rt_prim_structs=self.rt_prim_structs,
            prim_hit_return=(method == "intersect"),
            prim_intersect_func=spec.intersect,  # type: ignore[attr-defined]
            optix=self._optix_syntax, optix_scene_names=self._optix_scene_names,
            optix_callable_entries=self._optix_callable_entries,
            optix_callable_slots=self._optix_callable_slots,
            rt_prim_intersect_callback=(
                (intersect_info.name, intersect_info.return_type,
                 list(intersect_info.shape_args))
                if intersect_info is not None else None))
        callee.translate()
        if callee.outer_vars:
            names = ", ".join(sorted(callee.outer_vars))
            raise SyntaxError(
                f"custom primitive callback {spec.cls.__name__}.{method} reads "  # type: ignore[attr-defined]
                f"outer-scope value(s) ({names}), which custom primitive callbacks do "
                f"not carry to the device; store the value on the primitive instance "
                f"instead")
        if callee.uses_random or getattr(callee, "has_print", False) \
                or getattr(callee, "has_raises", False):
            raise SyntaxError(
                f"custom primitive callback {spec.cls.__name__}.{method} uses a device "  # type: ignore[attr-defined]
                f"feature not supported inside a primitive callback")
        self.uses_complex = self.uses_complex or bool(getattr(callee, "uses_complex", False))
        self.complex_needs.update(getattr(callee, "complex_needs", ()) or ())
        self.quaternion_needs.update(getattr(callee, "quaternion_needs", ()) or ())
        self.quaternion_helpers.update(getattr(callee, "quaternion_helpers", {}) or {})
        for helper_source in getattr(callee, "device_helpers", ()) or ():
            if helper_source not in self.device_helpers:
                self.device_helpers.append(helper_source)
        for dtype in getattr(callee, "private_structs", ()) or ():
            self._rt_prim_note_struct(dtype)
        shape_args = self._rt_prim_shape_args(spec, callee)
        base_name = self._device_func_name(func, list(param_types))
        c_name = f"{base_name}_{short_hash(method + '|' + spec.source_digest)}"  # type: ignore[attr-defined]
        rendered = callee.render_device(c_name, list(getattr(callee, "shapes_used", []) or []))
        if "\n\n" in rendered:
            rendered = "\n".join(line for line in rendered.splitlines() if line.strip())
        if rendered not in self.rt_prim_definitions:
            self.rt_prim_definitions.append(rendered)
        info = PrimCallbackInfo(c_name, method, callee.return_type or "void",
                                self_param, shape_args)
        self._rt_prim_cache[key] = info
        return info

    def _rt_prim_ensure_optix_programs(self, scene: str, manifest: object) -> None:
        """Compile the scene's primitive callbacks and register their IS/CH programs."""
        from ...rt import optix_prim_code
        from .. import structs

        scene_index = (self._optix_scene_names.index(scene)
                       if scene in self._optix_scene_names
                       else len(self.optix_prim_scene_classes))
        self.optix_prim_scene_classes[scene] = len(manifest.classes)  # type: ignore[attr-defined]
        key = ("optix_programs", scene, manifest.digest, scene_index)  # type: ignore[attr-defined]
        source = self._rt_prim_cache.get(key)
        if source is None:
            struct_names: Dict[int, str] = {}
            callbacks: Dict[object, object] = {}
            for spec in manifest.classes:  # type: ignore[attr-defined]
                structs.register_name_hint(spec.struct_dtype, spec.cls)
                struct_names[spec.index] = structs.register(
                    spec.struct_dtype, manifest.count)  # type: ignore[attr-defined]
                intersect_info = self._rt_prim_callback_info(spec, "intersect", manifest)
                any_info = self._rt_prim_callback_info(
                    spec, "any_hit", manifest, intersect_info)
                callbacks[(spec.index, "intersect")] = optix_prim_code.OptixPrimCallback(
                    intersect_info.name, intersect_info.return_type,
                    intersect_info.shape_args)
                callbacks[(spec.index, "any_hit")] = optix_prim_code.OptixPrimCallback(
                    any_info.name, any_info.return_type, any_info.shape_args)
            _hit_name, ray_name, prim_hit_name = self._rt_prim_type_names()
            source = optix_prim_code.build_prim_programs(
                scene, scene_index, manifest.classes, struct_names, callbacks,  # type: ignore[attr-defined]
                ray_name, prim_hit_name)
            self._rt_prim_cache[key] = source
        if source and source not in self.optix_prim_programs:
            self.optix_prim_programs.append(source)

    def _rt_prim_ensure_hiprt_helper(self, scene: str, manifest: object) -> str:
        """Compile the scene's primitive callbacks and register the HIP RT dispatch."""
        from ...rt import hiprt_prim_code
        from .rt_prim_code import PrimCallbackInfo
        from .. import structs

        key = ("hiprt_programs", scene, manifest.digest, self.launch_backend)  # type: ignore[attr-defined]
        cached = self._rt_prim_cache.get(key)
        if cached is not None:
            helper, pieces = cached
            for piece in pieces:
                if piece not in self.rt_prim_definitions:
                    self.rt_prim_definitions.append(piece)
            return str(helper)
        struct_names: Dict[int, str] = {}
        callbacks: Dict[Tuple[int, str], PrimCallbackInfo] = {}
        for spec in manifest.classes:  # type: ignore[attr-defined]
            structs.register_name_hint(spec.struct_dtype, spec.cls)
            struct_names[spec.index] = structs.register(
                spec.struct_dtype, manifest.count)  # type: ignore[attr-defined]
            intersect_info = self._rt_prim_callback_info(spec, "intersect", manifest)
            callbacks[(spec.index, "intersect")] = intersect_info
            callbacks[(spec.index, "any_hit")] = self._rt_prim_callback_info(
                spec, "any_hit", manifest, intersect_info)
        _hit_name, ray_name, prim_hit_name = self._rt_prim_type_names()
        helper = hiprt_prim_code.helper_name(scene, manifest)
        pieces = hiprt_prim_code.build_hiprt_prim_pieces(
            scene, manifest, callbacks, struct_names, ray_name, prim_hit_name,
            self._device_type)
        for piece in pieces:
            if piece not in self.rt_prim_definitions:
                self.rt_prim_definitions.append(piece)
        self._rt_prim_cache[key] = (helper, pieces)
        return helper

    def _rt_prim_ensure_helper(self, scene: str, manifest: object) -> str:
        from .rt_prim_code import build_helper_source, helper_name
        from .. import structs

        key = ("helper", scene, manifest.digest, self.backend, self._optix_syntax)  # type: ignore[attr-defined]
        cached = self._rt_prim_cache.get(key)
        if cached is not None:
            helper, source = cached
            if source not in self.rt_prim_definitions:
                self.rt_prim_definitions.append(source)
            return str(helper)
        callbacks: Dict[Tuple[int, str], object] = {}
        struct_names: Dict[int, str] = {}
        for spec in manifest.classes:  # type: ignore[attr-defined]
            structs.register_name_hint(spec.struct_dtype, spec.cls)
            struct_names[spec.index] = structs.register(spec.struct_dtype, manifest.count)
            intersect_info = self._rt_prim_callback_info(spec, "intersect", manifest)
            callbacks[(spec.index, "intersect")] = intersect_info
            callbacks[(spec.index, "any_hit")] = self._rt_prim_callback_info(
                spec, "any_hit", manifest, intersect_info)
        hit_name, ray_name, prim_hit_name = self._rt_prim_type_names()
        helper = helper_name(scene, manifest)
        source = build_helper_source(
            manifest, helper, callbacks, self.backend, self._device_type,
            struct_names, hit_name, ray_name, prim_hit_name)
        self.rt_prim_definitions.append(source)
        self._rt_prim_cache[key] = (helper, source)
        return helper

    def _emit_rt_prim_call(self, scene: str, record: str,
                           origin: Tuple[str, str, str],
                           direction: Tuple[str, str, str],
                           tmin_code: str, tmax_code: str, any_hit: bool,
                           node: object) -> Optional[str]:
        manifest = self.rt_prim_manifests.get(scene)
        if manifest is None:
            return None
        from ...rt import prim_pack

        helper = self._rt_prim_ensure_helper(scene, manifest)
        ox, oy, oz = origin
        dx, dy, dz = direction
        names = prim_pack.prim_parameter_names(scene, manifest)
        arguments: List[str] = [
            f"&{record}", "1" if any_hit else "0",
            ox, oy, oz, dx, dy, dz, f"({tmin_code})", f"({tmax_code})",
        ]
        for name in names:
            if name not in dict(self.params):
                self._error(
                    f"gpu.trace() traces '{scene}', but this launch did not bind its "
                    f"custom primitive parameter '{name}' to the kernel", node)
            arguments.append(name)
        return f"{helper}({', '.join(arguments)})"


__all__ = ["_RtPrimsMixin"]
