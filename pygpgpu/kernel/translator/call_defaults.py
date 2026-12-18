# The omitted-defaulted-parameter binding of a device call site, and the
# call-site argument assembly it is part of.
#
# A helper's defaulted parameter the call site omits binds the default's own
# type: the callee's translator pairs its tree's parameters with the call's
# type list by position, so a shortened list left the defaulted name unbound
# ("unknown name 's'", the K-11 shape). The monomorphization makes the
# defaulted value part of the signature -- a call site that spells the
# argument is a different monomorphized body under the same name rule as
# everything else -- and the call site carries the defaults' own C literals,
# appended after the supplied arguments in the same order.
from __future__ import annotations

import ast
import inspect
import re
from typing import Callable, Dict, List, Optional, Set, Tuple

from ..structs import dtype_for as structs_dtype_for
from .notation import PTR, Translated
from .predicates import infer_ctype, is_ptr, is_scene
from .vectors import is_vec


def _assemble_call_arguments(caller, name:str, raw_func:Callable,
                             args:List[Translated], node:ast.Call,
                             self_param:str, receiver_as_argument:bool,
                             class_constants:Optional[Dict[str, object]],
                             leading_skips:int
                             ) -> "Tuple[List[str], List[object], Dict[str, object], int, Set[str]]":
    """Assemble one call site's argument codes and the callee's parameter types.

    Returns `(call_codes, param_types, self_types, receiver_offset, private_pointer_names)`:
    the C argument codes in the callee's own parameter order, the types the callee's
    translator pairs its tree's parameters with, the forwarded `_self_` attributes, the
    receiver offset the shape codes need, and the callee parameter NAMES whose pointer is a
    `__private` local of this caller (a structure value passed by address).

    A helper that is a method of the kernel's own class keeps the same
    receiver: its self.xxx references become extra `_self_xxx` parameters
    appended after the caller's, and the call site passes them through in that
    order. A *value* method (`ray.at(t)`) is different: the receiver is already
    the call's first argument, so it binds as the callee's own first positional
    parameter (`def at(self, t)` is `(Ray* self, float t)`) and declares no
    `_self_` slot. The caller's discovered attributes forward in EVERY shape
    (the K-17 family's second half): a receiver handed to a plain helper
    (`dbl_helper(self, x[i])`) chains its member reads through the helper into
    the methods it calls on that receiver, and a class attribute (`self.gain`)
    is not a struct member at all -- without the forwarding, the helper's own
    translation refused the read with "discovered attributes: none". Extra
    forwarded attributes only add unused parameters, and the monomorphization
    key keeps the signatures apart.

    A structure argument always travels as a pointer, so a local value is
    passed by its address: the callee reads the members through `->` and a
    store lands in the caller's own value, which is what a method's receiver
    needs.
    """
    caller_types:Dict[str, object] = caller.self_attr_types
    self_types:Dict[str, object] = dict(caller_types)
    # The argument slots that carry a structure VALUE by address (a local of the caller's,
    # `__private` on OpenCL) rather than a kernel argument's `__global` pointer.
    private_value_slots:Set[int] = set()
    # How many of the callee's own parameters the call does not spell: a method's
    # receiver is inserted ahead of the arguments unless the call passes it as one.
    receiver_offset:int = 1 if (self_param and not receiver_as_argument) else 0
    for index, (code, value_t) in enumerate(args):
        if (isinstance(value_t, str) and structs_dtype_for(value_t) is not None
                and not is_vec(value_t)):
            # A compound literal has no address: `&((T{...}))` is not valid C, so a
            # value built straight into the call (`self.hit(ray, Interval(0, inf))`)
            # is stored in a local first. The temporary is emitted before this
            # statement, which is the same shape a named construction already takes.
            # OpenCL C spells the literal with designated initialisers --
            # `((T){...})`, one more wrapping pair than CUDA's `(T{...})` --
            # so one regex accepts both shapes; without it an OpenCL call
            # reaches `&((T){...})` and the compiler refuses it ("taking the
            # address of a temporary").
            literal_head:re.Pattern[str] = re.compile(
                rf"^\(\(?{re.escape(value_t)}\)?{{")
            if literal_head.match(code):
                temporary:str = f"_arg{caller._next_temp()}"
                caller._emit(f"{value_t} {temporary} = {code};")
                code = temporary
            args[index] = (f"&({code})", (PTR, value_t))
            # A structure VALUE the call passes by address is a local of the caller's: on
            # OpenCL it lives in `__private`, so the callee's parameter must not claim
            # `__global` for it. Recorded by the callee's own parameter NAME below, once the
            # positional order is known (see `_private_pointer_names`).
            private_value_slots.add(index)
        elif is_ptr(value_t) and re.fullmatch(r"[A-Za-z_]\w*", code) is not None \
                and code not in dict(caller.params) \
                and code not in caller.outer_vars \
                and code not in caller.host_values \
                and code not in caller.host_scalars \
                and code not in caller.self_attr_types:
            # A plain ARRAY pointer that is a *local* of the caller (`src = self.grid`,
            # then `helper(src)`): the identifier names a private local (`float* src =
            # _self_grid;`), while a kernel parameter of the same pointer type is the
            # kernel's `__global` buffer. Declaring the callee's parameter `__global`
            # made this call refuse with "changes address space of pointer" (K-22's
            # other half) -- the space follows the VALUE, not the type.
            private_value_slots.add(index)
    call_codes:List[str] = []
    expanded_codes:int = 0
    for argument_code, argument_type in args:
        if is_scene(argument_type):
            from ..device_builtins.rt import (
                scene_parameter_names,
            )
            scene_name:str = (argument_type[1]
                              if isinstance(argument_type, tuple)
                              and len(argument_type) > 1
                              and isinstance(argument_type[1], str) else "")
            if not scene_name:
                raise SyntaxError("a scene argument needs its kernel parameter name")
            names = scene_parameter_names(scene_name)
            call_codes.extend(names)
            handle_code:Optional[str] = caller._optix_scene_handle_params.get(scene_name)
            if handle_code is None:
                if caller._optix_syntax:
                    from ...rt import optix_codegen  # noqa: PLC0415
                    scene_index = (caller._optix_scene_names.index(scene_name)
                                   if scene_name in caller._optix_scene_names else 0)
                    handle_code = optix_codegen.scene_handle_local(scene_index)
                else:
                    handle_code = "((unsigned long long)0)"
            call_codes.append(handle_code)
            expanded_codes += len(names)
            prim_manifest = caller.rt_prim_manifests.get(scene_name)
            if (caller._optix_syntax and prim_manifest is not None
                    and getattr(prim_manifest, "classes", None)):
                from ...rt import optix_codegen  # noqa: PLC0415
                custom_code = caller._optix_scene_custom_handles.get(scene_name)
                if custom_code is None:
                    scene_index = (caller._optix_scene_names.index(scene_name)
                                   if scene_name in caller._optix_scene_names else 0)
                    custom_code = optix_codegen.scene_custom_handle_local(scene_index)
                call_codes.append(custom_code)
                expanded_codes += 1
            if prim_manifest is not None:
                from ...rt import prim_pack  # noqa: PLC0415 (rt imports kernel lazily)

                prim_names = prim_pack.prim_parameter_names(scene_name, prim_manifest)
                call_codes.extend(prim_names)
                expanded_codes += len(prim_names)
                if (caller.launch_backend == "hip"
                        and getattr(prim_manifest, "classes", None)):
                    from ..device_builtins.rt import (  # noqa: PLC0415
                        scene_functable_parameter_name, scene_prim_desc_parameter_name)

                    call_codes.append(scene_functable_parameter_name(scene_name))
                    call_codes.append(scene_prim_desc_parameter_name(scene_name))
                    expanded_codes += 2
        else:
            call_codes.append(argument_code)
    # The receiver is a method's first parameter, exactly as in the signature the
    # callee builds (see FunctionTranslator.__init__), so it is passed first. The
    # array attributes come after the caller's arguments, as their own parameters.
    # A cross-class classmethod call carries no receiver at all: the callee's
    # `cls.<attr>` reads are compile-time constants (see class_constants), so the
    # callee's signature has no cls parameter to fill. A call that names no
    # receiver at all (a plain helper, a descriptor accessor) has no slot to
    # fill either -- the callee's signature starts at its own parameters, and
    # inserting the caller's receiver code here made every such call one
    # argument too long (the K-17 family's second half).
    if self_param and caller.self_struct_members and not receiver_as_argument:
        call_codes.insert(0, caller.self_param)
    call_codes.extend(f"_self_{attr}" for attr in self_types)
    # The caller's own arguments come first, then the receiver struct, then the array
    # attributes -- the same order the callee binds them in, and the same order the
    # call codes below follow.
    param_types:List[object] = ([t for _, t in args]
                             + ([caller.self_struct_type]
                                if self_param and caller.self_struct_members
                                and not receiver_as_argument and not class_constants
                                else [])
                             + list(self_types.values()))

    # A parameter the call site omits but the helper declares with a default
    # binds the default's own type (the K-11 fix, see the helper below). The
    # count of DECLARED parameters the call feeds is `len(args)` plus the
    # declared-but-separately-fed ones (K-17): a method helper's receiver
    # travels through `self_param` -- one declared parameter `args` does not
    # carry -- and a descriptor accessor's own receiver is skipped outright
    # (`leading_skips`). The defaults' codes insert after those, which for
    # the receiver shape is one slot past the positional codes; the callee's
    # `param_types` pairing has no receiver slot there, so its own insertion
    # stays at `len(args)`.
    declared_head:int = leading_skips + receiver_offset
    supplied:int = len(args) + declared_head
    _bind_omitted_defaults(name, raw_func, args, call_codes, param_types, node,
                           caller.type_map, supplied_count=supplied,
                           code_head=supplied + expanded_codes)
    # Map the by-address VALUE slots onto the callee's own parameter names, which is what
    # its signature declares (see `FunctionTranslator.private_pointer_params`). The callee's
    # declared parameters line up with the slots after the leading skips and the receiver.
    try:
        declared_parameters:List[str] = [
            parameter.name for parameter in inspect.signature(raw_func).parameters.values()
            if parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)]
    except (TypeError, ValueError):
        declared_parameters = []
    private_pointer_names:Set[str] = set()
    for slot in private_value_slots:
        position:int = leading_skips + receiver_offset + slot
        if 0 <= position < len(declared_parameters):
            private_pointer_names.add(declared_parameters[position])
    # A value method's receiver (`ray.hit_sphere(...)` on a local `ray`) is its `self`
    # parameter, and a receiver that is a local of the caller is `__private` exactly as a
    # by-address value is: the callee binds that parameter from `self_param`, not from
    # `param_types`, so it has to be named here too.
    if (receiver_as_argument and args
            and isinstance(args[0][1], tuple) and is_ptr(args[0][1])
            and structs_dtype_for(args[0][1][1]) is not None
            and not (self_param and caller.self_struct_members)):
        first_name:str = declared_parameters[0] if declared_parameters else "self"
        private_pointer_names.add(first_name)
    return call_codes, param_types, self_types, receiver_offset, private_pointer_names


def _bind_omitted_defaults(name:str, raw_func:Callable, args:List[Translated],
                           call_codes:List[str], param_types:List[object],
                           node:ast.Call, type_map:Optional[Dict[str, str]],
                           supplied_count:Optional[int] = None,
                           code_head:Optional[int] = None) -> List[object]:
    """Extend param_types with the omitted defaulted parameters' own types.

    The callee's translator pairs its tree's parameters with `param_types` by
    position, so a shortened list left the defaulted name unbound ("unknown
    name 's'", the K-11 shape). The monomorphization makes the defaulted value
    part of the signature -- a call site that spells the argument is a
    different monomorphized body under the same name rule as everything else.
    The defaults' own C literals are appended to `call_codes` in the same
    order (a python float renders with the device's float suffix).

    `supplied_count` is the number of DECLARED parameters the call site feeds:
    `len(args)` for a plain helper, plus one per declared-but-separately-fed
    leading parameter for the other shapes (a method helper's receiver travels
    through `self_param`, not in `args`; a descriptor accessor's own receiver
    is skipped outright). The K-17 bug was the plain `len(args)` here: a
    method call's `args` excludes the receiver, so the last SUPPLIED argument
    was refused as omitted. `code_head` is where the defaults' C literals
    insert into `call_codes` -- after the receiver's code when one travels,
    one slot past the positional codes. `param_types` has no receiver slot on
    that shape (the callee reads its receiver's type from the position the
    omitted types would otherwise displace), so its own insertion stays at
    `len(args)`, which the tree-argument pairing and the receiver's position
    read both expect.

    Returns the C literals in case the caller needs them separately; the
    parameters are refused when the helper declares no default to bind.
    """
    signature_parameters:object = inspect.signature(raw_func).parameters
    all_params:List[inspect.Parameter] = list(signature_parameters.values())
    omitted_types:List[object] = []
    omitted_codes:List[str] = []
    supplied:int = len(args) if supplied_count is None else supplied_count
    for position in range(supplied, len(all_params)):
        parameter:inspect.Parameter = all_params[position]
        if parameter.default is inspect.Parameter.empty:
            raise SyntaxError(
                f"the call of '{name}' omits '{parameter.name}' and the helper "
                f"declares no default")
        if parameter.default is None:
            # A None default has no device value (`owner=None` of a descriptor
            # `__get__`): the parameter stays unbound, exactly as it was before
            # this machinery existed. A body that reads one is refused at the
            # call site by the descriptor's own parameter guard, so the name is
            # never reached unbound.
            continue
        default_t:object = infer_ctype(parameter.default, type_map)
        omitted_types.append(default_t)
        value:object = parameter.default
        if default_t == "float":
            omitted_codes.append(f"{float(value)!r}f")
        elif default_t == "double":
            omitted_codes.append(f"{float(value)!r}")
        elif default_t == "bool":
            omitted_codes.append("1" if value else "0")
        else:
            omitted_codes.append(repr(value))
    types_head:int = len(args)
    param_types[types_head:types_head] = omitted_types
    code_head_position:int = len(args) if code_head is None else code_head
    call_codes[code_head_position:code_head_position] = omitted_codes
    return omitted_types
