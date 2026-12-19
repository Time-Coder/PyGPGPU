"""Parameter-scope binding for ``FunctionTranslator``.

The constructor's second half binds the Python parameters, receiver fields and
flattened scene arguments into the translator's scope. Moving it out of
``init.py`` keeps each module one subject and under the 500-line ceiling.
"""
from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Dict, List, Optional

from .init_receiver import bind_receiver_parameters
from .notation import DeviceType, PTR
from .predicates import is_scene
from .rt_trace import named_arguments as _named_arguments

if TYPE_CHECKING:
    from .init import _InitMixin


def bind_parameter_scope(self: "_InitMixin", args: List[ast.arg],
                         param_types: List[object],
                         argument_names: Optional[List[str]]) -> None:
    """Bind parameters, receiver fields and expanded scenes into ``self``."""
    # The receiver's own binding (a `_self_` field set, a structure pointer, a
    # value handed on through a helper, or a cross-class classmethod's
    # constant-bound cls) lives in bind_receiver_parameters -- the four shapes
    # were the longest stretch of this constructor (see init_receiver.py).
    scope: Dict[str, DeviceType] = {}
    args, param_types, receiver_type, self_param = \
        bind_receiver_parameters(self, args, param_types)
    self.self_param = self_param
    # A scene argument was replaced by four arrays on the launch side, and its four
    # names travel separately. The parameter list is paired by POSITION, so the names
    # have to be expanded the same way or every later parameter takes the wrong type
    # (`o` answering `uint` because the scene's index buffer took its position).
    if argument_names:
        args = _named_arguments(list(self.tree.args.args), list(argument_names))
    if self.self_struct_members:
        # The receiver struct is the type the caller's own list carries after
        # the positional arguments (see PyKernel._invoke_inner); a body that
        # never assigns a member leaves the pointer read-only.
        struct_type: object = (param_types[len(args)] if len(param_types) > len(args)
                               else self.self_struct_type)
        if self.self_struct_type is None:
            self.self_struct_type = struct_type
        self.params.append((self.self_param, struct_type))
        # The receiver name joins the scope as the struct pointer it is: a member
        # store (`self.scale = v`) reaches the emission through an ordinary
        # expression visit of the receiver name first, so an expression-level
        # `_lookup(self_param)` has to answer -- without it, the store path was
        # unreachable ("unknown name 'self'") and every member write failed.
        scope[self.self_param] = struct_type
    if receiver_type is not None:
        # The receiver is not a `_self_` field set: it is one structure pointer,
        # spelled by the function's own first parameter name.
        scope[self.self_param] = receiver_type
        self.params.append((self.self_param, receiver_type))
    def bind_scene(base_name: str, t: object) -> None:
        from ..device_builtins.rt import (
            scene_handle_parameter_name,
            scene_parameter_names,
        )
        vertices_name, indices_name, instances_name, count_name = \
            scene_parameter_names(base_name)
        handle_name: str = scene_handle_parameter_name(base_name)
        self.params.extend([
            (vertices_name, (PTR, "float")),
            (indices_name, (PTR, "uint")),
            (instances_name, (PTR, "uint")),
            (count_name, "int"),
            (handle_name, "ulong"),
        ])
        source_scene = (t[1] if isinstance(t, tuple) and len(t) > 1
                        and isinstance(t[1], str) else base_name)
        manifest = self.rt_prim_manifests.get(source_scene)
        if self._optix_syntax and manifest is not None \
                and getattr(manifest, "classes", None):
            from ...rt import optix_codegen  # noqa: PLC0415
            custom_name = optix_codegen.scene_custom_handle_parameter_name(base_name)
            self.params.append((custom_name, "ulong"))
            self._optix_scene_custom_handles[base_name] = custom_name
        if manifest is not None:
            from ...rt import prim_pack  # noqa: PLC0415 (rt imports kernel lazily)
            alias = prim_pack.manifest_with_scene(manifest, base_name)
            self.rt_prim_manifests[base_name] = alias
            for prim_name, prim_type in prim_pack.prim_parameter_types(alias, base_name):
                self.params.append((prim_name, prim_type))
            if self.launch_backend == "hip" and getattr(alias, "classes", None):
                from ..device_builtins.rt import (  # noqa: PLC0415
                    scene_functable_parameter_name, scene_prim_desc_parameter_name)
                self.params.append(
                    (scene_functable_parameter_name(base_name), "ulong"))
                self.params.append(
                    (scene_prim_desc_parameter_name(base_name), "ulong"))
        scope[base_name] = ("scene", base_name)
        self._scene_parameter_aliases.add(base_name)
        self._optix_scene_handle_params[base_name] = handle_name

    for arg, t in zip(args, param_types):
        # Annotations are accepted but ignored: the device type comes from the
        # actual argument at call time (see infer_ctype), because one kernel is
        # specialized per argument-type signature.
        if is_scene(t):
            bind_scene(arg.arg, t)
            continue
        scope[arg.arg] = t
        self.params.append((arg.arg, t))
    for t in param_types[len(args):]:
        if is_scene(t):
            alias_name = t[1] if isinstance(t, tuple) and len(t) > 1 else ""
            if isinstance(alias_name, str) and alias_name:
                bind_scene(alias_name, t)
    # A flattened kernel Scene parameter was renamed to its four array parameters,
    # so the body's own scene name still resolves as a scene reference (for helper
    # call arguments and Scene.trace sugar).
    for parameter_name, _parameter_type in self.params:
        if parameter_name.startswith("_rt_vertices_"):
            from ..device_builtins.rt import scene_handle_parameter_name  # noqa: PLC0415

            scene_name: str = parameter_name[len("_rt_vertices_"):]
            scope.setdefault(scene_name, ("scene", scene_name))
            self._scene_parameter_aliases.add(scene_name)
            handle_name = scene_handle_parameter_name(scene_name)
            if any(parameter == handle_name for parameter, _ in self.params):
                self._optix_scene_handle_params[scene_name] = handle_name
    for attr, t in self.self_attr_types.items():
        if attr in self.self_struct_members:
            continue                  # carried inside the receiver struct
        pname: str = f"_self_{attr}"
        scope[pname] = t
        self.params.append((pname, t))
    # An object ARGUMENT's ndarray members: the member left the synthesized
    # structure and travels as its own parameter named `_<param>_<member>`,
    # appended after the positional arguments -- the same position the launch
    # packs them at (see _prepare_launch). `param_types` is the positional
    # types only, so each member's own type is the appended tail's entry.
    if self.object_array_members:
        tail: List[object] = param_types[len(args):]
        position: int = 0
        for param_name, members in self.object_array_members.items():
            for member, _device_note in members:
                pname = f"_{param_name}_{member}"
                array_t: object = (tail[position] if position < len(tail)
                                   else ("*", "float"))
                position += 1
                scope[pname] = array_t
                self.params.append((pname, array_t))
    self.scopes.append(scope)


__all__ = ["bind_parameter_scope"]
