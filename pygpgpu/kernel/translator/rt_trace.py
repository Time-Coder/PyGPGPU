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
from typing import List, Tuple

from .. import structs
from ..device_builtins import rt as rt_codegen
from ..device_builtins.rt import TRACE_BUILTINS
from .notation import Translated
from .predicates import is_vec
from ..device_builtins.rt import scene_parameter_names


def _hit_struct() -> str:
    """The hit record's registered C name -- the one spelling of its type."""
    from ...rt.hit import hit_dtype  # noqa: PLC0415 (import cycle)

    return structs.register(hit_dtype())


class _RtTraceMixin:
    """The emitter for the two ray-tracing builtins, composed into ``FunctionTranslator``.

    The traversal is the linear loop ``device_builtins/rt`` writes: correct on every CUDA
    device, and the reference the interpreter compares against. The RT-core path is
    ``rt.trace_optix``, a host API rather than a kernel builtin -- see ``rt/optix_trace.py``
    for why (an OptiX raygen program cannot be an ordinary kernel, so the two do not share a
    launch).
    """

    def _emit_trace_builtin(self, name: str, args: List[Translated],
                            node: ast.Call) -> Translated:
        """``trace(scene, origin, direction[, tmin[, tmax]])`` or its ``trace_any`` twin."""
        if self.launch_backend != "cuda":
            self._error(
                f"gpu.{name}() has no {self.launch_backend} implementation: ray tracing is "
                f"available on the CUDA backend, and on the python backend as a serial "
                f"oracle. The traversal is emitted per backend and only the CUDA one exists "
                f"so far", node)
        if not 3 <= len(args) <= 5:
            self._error(
                f"gpu.{name}(scene, origin, direction[, tmin[, tmax]]) takes 3 to 5 "
                f"arguments, got {len(args)}", node)
        scene = _scene_name(args[0][0] if isinstance(args[0], tuple) else str(args[0]))
        if scene is None:
            self._error(
                f"gpu.{name}()'s first argument must be an rt.Scene kernel parameter named "
                f"directly", node)
        origin = self._ray_components(args[1], "origin", name, node)
        direction = self._ray_components(args[2], "direction", name, node)
        tmin_code: str = args[3][0] if len(args) > 3 else "1e-3f"
        tmax_code: str = args[4][0] if len(args) > 4 else "3.402823466e+38f"

        record_type = _hit_struct()
        self._declare_hit_record()
        return self._emit_linear_trace(name, scene, origin, direction, tmin_code, tmax_code,
                                       record_type, node)

    def _emit_linear_trace(self, name: str, scene: str, origin, direction, tmin_code: str,
                           tmax_code: str, record_type: str, node: ast.Call) -> Translated:
        """The traversal as a loop over the scene's triangles."""
        vertices, indices, instances, count = scene_parameter_names(scene)
        for parameter in (vertices, indices, instances, count):
            if parameter not in {declared for declared, _t in self.params}:
                self._error(
                    f"gpu.{name}() traces '{scene}', but this launch did not bind the "
                    f"scene's arrays to the kernel", node)

        self._emit_trace_helper()
        local = f"_rt_hit_{len(self.device_helpers)}"
        self._hoist_declaration(local, record_type, zero=None)
        call = rt_codegen.trace_call(vertices, indices, instances, f"({count})",
                                     origin, direction, f"({tmin_code})", f"({tmax_code})",
                                     any_hit=(name == "trace_any"), record=local)
        if name == "trace_any":
            return f"(({call}).hit != 0.0f)", "bool"
        return call, record_type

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
        if not isinstance(value, ast.Name):
            self._error(
                "gpu.trace()'s scene must be a kernel parameter named directly", node)
        return value.id, "scene"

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
