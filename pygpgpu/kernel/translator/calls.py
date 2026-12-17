from __future__ import annotations
import ast
import inspect
import math
from typing import (Dict, List, Optional)
import numpy as np
from .nested_launch import _NestedLaunchMixin
from ..device_builtins import (
    ATOMIC_BUILTINS,
)
from .notation import (
    BLOCK_LOCAL_BUILTINS,
    DeviceType,
    PER_GROUP_BUILTINS,
    Translated,
)
from .foreign_cls import class_constant_values as _class_constant_values
from .magic_tables import (
    BUILTIN_METHODS,
    CALL_METHOD,
    CONVERSION_METHODS,
    MagicOwner,
)
from .receivers import (
    _receiver_param_of,
    _self_member_call_kind,
    _super_target,
    self_attr_kind,
)
from .vectors import (
    kernel_vector_refusal,
)
from .predicates import (
    is_ptr,
)
from .walk import (
    _NUMPY_DEVICE_TYPES,
)
from ..device_builtins.rt import TRACE_BUILTINS


class _CallsMixin(_NestedLaunchMixin):

    def _visit_call(self, node:ast.Call)->Translated:
        func:ast.expr = node.func
        # `module.Class(...)` is a structure constructor too (for example `rt.Ray(...)`),
        # exactly like the bare imported class name. Handled before keyword reordering,
        # because a structure constructor takes member names as keywords.
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            owner:object = self.resolve_global(func.value.id)
            if inspect.ismodule(owner):
                candidate:object = getattr(owner, func.attr, None)
                if isinstance(candidate, type):
                    if self._is_structure_class(candidate):
                        return self._visit_structure_constructor_call(node, candidate)
                    implied:Optional[np.dtype] = self._structure_from_construction(candidate)
                    if implied is not None:
                        self.plain_class_dtypes.add(implied)
                        return self._visit_structure_constructor_call(node, implied)
        # A random draw is decided before anything else, because its spellings belong to
        # the standard library and numpy rather than to this package: `random.random()`
        # and `np.random.random()` are ordinary module attributes whose meaning inside a
        # kernel body is the launch's stream, not the host's generator.
        random_result:Optional[Translated] = self._emit_random_call(node)
        if random_result is not None:
            return random_result
        trace_method:Optional[Translated] = self._visit_scene_method_trace(node)
        if trace_method is not None:
            return trace_method
        if node.keywords:
            # A structure constructor takes member names as keywords -- Ray(origin=p) is
            # how python's ctypes spelling addresses members -- so it is translated before
            # the positional reordering below, which only knows about plain functions.
            if isinstance(func, ast.Name):
                candidate:object = self.resolve_global(func.id)
                if isinstance(candidate, type) and self._is_structure_class(candidate):
                    return self._visit_structure_constructor_call(node, candidate)
                # A plain class the scan synthesized into a structure is a constructor too --
                # it has to be handled *here*, before keyword reordering, because reordering
                # fills a call's omitted arguments from `__init__`'s defaults, and a member
                # whose default is `None` would reach the device as a None constant.
                if isinstance(candidate, type):
                    implied:Optional[np.dtype] = self._structure_from_construction(candidate)
                    if implied is not None:
                        self.plain_class_dtypes.add(implied)
                        return self._visit_structure_constructor_call(node, implied)
            # A helper may be called with keywords; nothing below needs to know, so the
            # call is rewritten to positional order first, using the callee's signature.
            # Builtins take positional arguments only, so they keep refusing.
            node = self._reorder_keywords(node)
            if node.keywords:
                self._error("keyword arguments are not supported for this call", node)

        # A builtin is recognized by the *object* the callee resolves to, never by the
        # spelling of the name, so it does not matter whether it was imported, reached
        # through the package, or is a user function that merely shares the name.
        quaternion_result:Optional[Translated] = self._emit_quaternion_call(node)
        if quaternion_result is not None:
            return quaternion_result

        builtin:Optional[str] = self._builtin_call_name(node)
        if builtin is not None:
            if builtin in (PER_GROUP_BUILTINS + BLOCK_LOCAL_BUILTINS + ("work_size",)):
                self._error(
                    f"{builtin}() is a statement, not a value: use it on its own, as "
                    f"`name = {builtin}(...)`", node)
            # An atomic's index may name several axes (`atomic_add(a, (i, j), v)`), which is
            # the same row-major flattening a subscript uses, so it is flattened **instead of**
            # being visited as an expression: a bare tuple has no device value of its own. A
            # scalar index stays a flat offset, so the 1-D spelling keeps working on a
            # multidimensional array. The array is the first argument, which is where the
            # declared shape comes from.
            args:List[Translated] = []
            for position, argument in enumerate(node.args):
                if builtin in TRACE_BUILTINS and position == 0:
                    # The scene is not a device value: the launch replaced it by four
                    # arrays, so only its NAME reaches the emitter (see _scene_argument).
                    args.append(self._scene_argument(argument, node))
                elif (builtin in ATOMIC_BUILTINS and position == 1
                        and isinstance(argument, ast.Tuple)):
                    args.append(self._flatten_index(argument, node.args[0], node))
                else:
                    args.append(self._visit_expression(argument))
            return self._emit_gpu_builtin(builtin, args, node)

        # A registered device-side library function: recognized by the object the callee
        # resolves to, like a builtin, and emitted as the symbol the registry names.
        library:Optional[str] = self._library_call_name(node)
        if library is not None:
            library_args:List[Translated] = [
                self._visit_expression(argument) for argument in node.args]
            return self._emit_library_function(library, library_args, node)

        if isinstance(func, ast.Name):
            name:str = func.id
            if name == "complex":
                # Handled before the arguments are visited: `complex("3+4j")` names a string
                # that has no device value at all, and visiting it first would report
                # "unsupported constant" instead of the reason a caller can act on.
                return self._emit_complex_constructor(node)
            args = [self._visit_expression(a) for a in node.args]
            arg_codes:List[str] = [c for c, _ in args]
            # `v(args)` on a structure value is `v.__call__(args)`: the callee is a value,
            # not a function, and a class that defines `__call__` gives it a meaning.
            holder:DeviceType = self._lookup(name)
            if holder is not None and self._is_structure_operand(holder):
                owner:Optional[MagicOwner] = self._magic_owner(holder, CALL_METHOD)
                if owner is not None:
                    _cls, method = owner
                    return self._emit_device_call(
                        CALL_METHOD, method, [(name, holder)] + list(args), node,
                        self_param=_receiver_param_of(method), receiver_as_argument=True)

            if name in ("int", "float", "bool"):
                if len(args) != 1:
                    self._error(f"{name}() takes exactly 1 argument", node)
                # `int(box)` is `box.__int__()`, the way `abs(box)` is `box.__abs__()`:
                # a class that defines the conversion gives it a meaning, and a device
                # keeps it rather than casting the aggregate.
                converted:Optional[Translated] = self._emit_magic_conversion(
                    CONVERSION_METHODS[name], arg_codes[0], args[0][1], node)
                if converted is not None:
                    return converted
                # A python `int`/`float` has no width of its own, so the conversion follows
                # the same mapping a scalar argument does (`resolve_device_type`, the one
                # place that answers for the two builtins): under `int=np.int64` an
                # `int(x)` is a 64-bit conversion, not a 32-bit one. Hard-coding the bare
                # names made a mapped kernel truncate the conversion's own product while
                # the carried slot beside it was 64 bits wide (K-29's mapped spelling).
                # The spelling is the backend's (`long` is `long long` on CUDA C).
                t:DeviceType = {"int": self.type_map.get("int", "int"),
                                "float": self.type_map.get("float", "float"),
                                "bool": "bool"}[name]
                return f"(({self._device_type(t)})({arg_codes[0]}))", t

            if name in ("abs", "min", "max", "round", "pow"):
                # `abs(box)` and `round(box)` are single-argument calls on the class;
                # `min`/`max`/`pow` take two and are not method-shaped.
                if name in ("abs", "round") and len(args) == 1:
                    converted = self._emit_magic_conversion(
                        BUILTIN_METHODS[name], arg_codes[0], args[0][1], node)
                    if converted is not None:
                        return converted
                return self._emit_builtin(name, args, node)

            if name == "len":
                return self._emit_len(args, node)

            vec_name:Optional[str] = self._vec_type_name(name)
            if vec_name is not None:
                refusal:Optional[str] = kernel_vector_refusal(vec_name)
                if refusal is not None:
                    self._error(refusal, node)
                return self._emit_vec_constructor(vec_name, args, node)
            reason:Optional[str] = self._unsupported_vec_reason(self.resolve_global(name))
            if reason is not None:
                self._error(reason, node)

            target:object = self.resolve_global(name)
            if getattr(target, "is_pykernel", False):
                # A bare call of a kernel is a *device-side launch* when the child's body
                # declares its own domain (a magic loop), exactly as a bracket-less host call
                # is: the loop supplies the work size. A gid-style child has no in-body
                # domain for a device launch to read, so it stays the helper mistake
                # `_emit_device_call` names.
                if self._emit_nested_launch(node):
                    return "", "void"
            if isinstance(target, type):
                # A `ctypes.Structure` subclass is not an object in the python sense: it is a
                # layout, and a device type is generated from it, so `Ray(origin, direction)`
                # is a structure value -- a compound literal keyed by member name. Every
                # other class stays refused: there is nothing on the device to instantiate.
                from .. import structs

                structure:Optional[np.dtype] = structs.structure_dtype_of(target)
                if structure is not None:
                    return self._emit_structure_constructor(structs.register(structure),
                                                            structure, args, node)
                # A plain class whose value the body builds and then reads is a layout too,
                # decided by what the body does with it: the members it reads and the methods
                # it calls, typed from the arguments at this call site. Nothing here parses
                # the class's `__init__` or its annotations.
                implied:Optional[np.dtype] = self._structure_from_construction(target)
                if implied is not None:
                    self.plain_class_dtypes.add(implied)
                    return self._emit_structure_constructor(structs.register(implied),
                                                            implied, args, node)
                self._error(
                    f"'{name}' is a class: device code has no objects, so it cannot be "
                    f"constructed inside a kernel. Keep the values in separate scalar or "
                    f"vector variables, or pass a ctypes.Structure as a kernel argument",
                    node)
            if callable(target):
                return self._emit_device_call(name, target, args, node)
            self._error(f"unknown function '{name}'", node)

        if isinstance(func, ast.Attribute):
            receiver_name:Optional[str] = (func.value.id
                                           if isinstance(func.value, ast.Name) else None)
            if (receiver_name is not None and self.self_param
                    and receiver_name == self.self_param):
                args:List[Translated] = [self._visit_expression(a) for a in node.args]
                # The method belongs to the class the *receiver* is, not necessarily to the
                # kernel's own class: inside `Camera.render`, `scene.ray_color(...)` reaches
                # a Scene method, and a helper bound to a Scene receiver calls Scene's own
                # methods through `self.`. A receiver that is THIS kernel's own -- the
                # class the launch resolved the instance from -- answers from self_owner
                # directly: two classes with one layout share a dtype, and the dtype's
                # registered class is whoever registered it first, which is not a fact
                # about this receiver. A receiver a HELPER received travels as a
                # structure pointer, and the dtype is then the only answer there is.
                from .. import structs as _structs_module  # noqa: PLC0415

                receiver_owner:Optional[type] = None
                if self.receiver_as_argument:
                    receiver_t:DeviceType = self._lookup(self.self_param)
                    if isinstance(receiver_t, tuple) and is_ptr(receiver_t):
                        dtype:Optional[np.dtype] = _structs_module.dtype_for(receiver_t[1])
                        if dtype is not None:
                            receiver_owner = (_structs_module.declared_class_carrying(
                                dtype, func.attr)
                                or _structs_module.declared_class(dtype))
                call_owner:Optional[type] = receiver_owner or self.self_owner
                kind:str
                target:object
                kind, target = _self_member_call_kind(call_owner, func.attr)
                if kind in ("method", "classmethod", "staticmethod") and receiver_owner is not None \
                        and call_owner is not self.self_owner:
                    # A method of the receiver's class: the receiver is this call's first
                    # argument, so it binds positionally, exactly as `ray.at(t)` does.
                    return self._emit_device_call(
                        func.attr, target,
                        [(self.self_param, receiver_t)] + args, node,
                        self_param=(target.__code__.co_varnames[0]
                                    if getattr(target, "__code__", None) else "self"),
                        receiver_as_argument=True)
                if kind in ("method", "classmethod", "staticmethod"):
                    return self._emit_self_method_call(kind, target, func.attr, args, node)
                self._error(
                    f"calling self.{func.attr}() from device code is not supported: "
                    f"self.{func.attr} is {self._why_not_callable(kind, func.attr)}", node)
            if isinstance(func.value, ast.Call) and isinstance(func.value.func, ast.Name) \
                    and func.value.func.id == "super":
                # `super().method(args)` inside a device method: python's own spelling for
                # "the base implementation, called on this receiver". The base
                # implementation is an ordinary device helper like any other -- the base's
                # own body compiles `self.sample(i, j)` to a call to it -- so this resolves
                # to the same emission. The MRO's next carrier of the method is known at
                # translation time (the classes are python objects), and a zero-argument
                # `super()` needs no `__class__` cell walk because the owner IS the class
                # being translated. Zero-argument form only: the two-argument spellings
                # add nothing a device reader needs, and refusing them says so.
                if node.keywords or func.value.args:
                    self._error(
                        "only super().method(...) (no arguments) is supported from device "
                        "code: it calls the base implementation on this receiver", node)
                target:object = _super_target(self.self_owner, func.attr)
                if target is None:
                    self._error(
                        f"super().{func.attr}() cannot be resolved from device code: no "
                        f"base class of {self._owner_name(self.self_owner)} defines "
                        f"{func.attr} as a plain method", node)
                return self._emit_self_method_call("method", target, func.attr,
                                                   [self._visit_expression(a)
                                                    for a in node.args], node)
            module:object = (self.resolve_global(receiver_name)
                          if receiver_name is not None else None)
            if module is math or module is np:
                if module is np and func.attr in ("clip", "where"):
                    # np.clip/np.where read their own arguments: a None bound means "no
                    # bound" and must not be evaluated as a device expression.
                    return self._emit_numpy_elementwise_nodes(func.attr, node)
                args = [self._visit_expression(a) for a in node.args]
                if module is np:
                    if func.attr in _NUMPY_DEVICE_TYPES:
                        # np.float32(x): a cast, exactly what `(float)x` means on the device.
                        return self._emit_numpy_cast(func.attr, args, node)
                    elementwise:Optional[Translated] = self._emit_numpy_elementwise(
                        func.attr, args, node)
                    if elementwise is not None:
                        return elementwise
                return self._emit_math_call(func.attr, args, node, module_name=receiver_name or "")
            if isinstance(module, type):
                # Class.method(...): a class name is not a device value. The staticmethod
                # form is receiver-less; the *method* form carries an explicit receiver --
                # `Base.sample(self, i, j)` inside an override, python's spelling for a
                # one-off super-like call -- and the receiver is the instance this helper
                # already holds, so the call is the base helper invoked on it, exactly as
                # the base's own body spells it with `self.sample(...)`.
                kind, target = self_attr_kind(module, func.attr)
                if kind == "staticmethod":
                    args = [self._visit_expression(a) for a in node.args]
                    return self._emit_device_call(func.attr, target, args, node)
                if kind == "classmethod":
                    # `BUtils.cm(x)`: the callee's `cls` is THIS class, and its
                    # `cls.<attr>` reads are the class attributes' values -- facts
                    # the device can carry as compile-time constants (the class is
                    # a python object the translation reads directly), so no
                    # receiver struct has to travel. A `cls.<attr>` WRITE inside
                    # the callee has no caller to land on and is refused there
                    # with its reason.
                    args = [self._visit_expression(a) for a in node.args]
                    return self._emit_device_call(
                        func.attr, target, args, node,
                        self_param=_receiver_param_of(target),
                        class_constants=_class_constant_values(module),
                        class_owner=module)
                if kind == "method":
                    if not node.args:
                        self._error(
                            f"cannot call {receiver_name}.{func.attr}() from device code "
                            f"without the receiver: an instance method is "
                            f"{receiver_name}.{func.attr}(self, ...), or "
                            f"self.{func.attr}(...) inside one of its methods", node)
                    # The receiver may be spelled as this method's own receiver (`self`,
                    # python's super-like spelling): the receiver is then already what the
                    # callee should see, and the call takes the form `self.method(...)`
                    # already builds. A receiver that travels as a named parameter (this
                    # method received one as its own argument) is passed as the call's
                    # first argument; one that travels as the struct parameter names the
                    # struct; and one with no device representation at all (only `_self_`
                    # attribute parameters) forwards those -- the callee's `self.xxx`
                    # reads land on the same values either way.
                    first:ast.expr = node.args[0]
                    rest_args:List[Translated] = []
                    if isinstance(first, ast.Name) and self.self_param \
                            and first.id == self.self_param:
                        rest_args = [self._visit_expression(a) for a in node.args[1:]]
                        receiver_t:Optional[DeviceType] = self._lookup(self.self_param)
                        if receiver_t is not None:
                            return self._emit_device_call(
                                func.attr, target,
                                [(self.self_param, receiver_t)] + rest_args, node,
                                self_param=(target.__code__.co_varnames[0]
                                            if getattr(target, "__code__", None)
                                            else "self"),
                                receiver_as_argument=True)
                        if self.self_struct_members:
                            return self._emit_device_call(
                                func.attr, target,
                                [(self.self_param, self.self_struct_type)] + rest_args,
                                node,
                                self_param=(target.__code__.co_varnames[0]
                                            if getattr(target, "__code__", None)
                                            else "self"),
                                receiver_as_argument=True)
                        return self._emit_self_method_call("method", target, func.attr,
                                                           rest_args, node)
                    args = [self._visit_expression(a) for a in node.args]
                    return self._emit_device_call(
                        func.attr, target, args, node,
                        self_param=(target.__code__.co_varnames[0]
                                    if getattr(target, "__code__", None) else "self"),
                        receiver_as_argument=True)
                self._error(
                    f"cannot call {receiver_name}.{func.attr}() from device code: "
                    f"{receiver_name}.{func.attr} is {self._why_not_callable(kind, func.attr)}", node)
            if inspect.ismodule(module) and callable(getattr(module, func.attr, None)):
                # module.function(...): a plain helper reached through its module.
                args = [self._visit_expression(a) for a in node.args]
                return self._emit_device_call(func.attr, getattr(module, func.attr), args, node)
            # Anything else is a receiver that is a *value*: `ray.hit_sphere(...)` on a
            # structure, or a method reached through one of its members.
            return self._emit_method_on_value(func, node)

        # `inner[(n,)](args)`: one work item launches another kernel. Left until here so a
        # structure constructor and a helper's keyword call are already resolved.
        if self._emit_nested_launch(node):
            return "", "void"

        self._error("unsupported call expression", node)

    def _reorder_keywords(self, node:ast.Call)->ast.Call:
        """Rewrite a call with keyword arguments into positional order.

        Only a plain-python helper has a signature to bind against; anything else
        (builtin, gpu.*, vector constructor) keeps its keywords so the caller can
        report them. Defaults are filled in, matching what the host does for a kernel
        call, so the device function always receives one value per parameter.
        """
        func:ast.expr = node.func
        target:object = None
        if isinstance(func, ast.Name):
            target = self.resolve_global(func.id)
            if not callable(target) or getattr(target, "is_pykernel", False):
                return node
        elif (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
              and not (self.self_param and func.value.id == self.self_param)):
            module:object = self.resolve_global(func.value.id)
            target = getattr(module, func.attr, None)
            if not callable(target):
                return node
        else:
            return node

        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            return node

        positional:List[ast.expr] = list(node.args)
        supplied:Dict[str, ast.expr] = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                return node
            supplied[keyword.arg] = keyword.value

        ordered:List[ast.expr] = []
        for index, (name, parameter) in enumerate(signature.parameters.items()):
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                continue
            if index < len(positional):
                if name in supplied:
                    self._error(
                        "the argument '%s' is given both positionally and by keyword"
                        % name, node)
                ordered.append(positional[index])
            elif name in supplied:
                ordered.append(supplied[name])
            elif parameter.default is not parameter.empty:
                ordered.append(ast.Constant(value=parameter.default))
            else:
                self._error("missing required argument '%s'" % name, node)

        unknown = set(supplied) - set(signature.parameters)
        if unknown:
            self._error(
                "unknown keyword argument%s: %s"
                % ("" if len(unknown) == 1 else "s", ", ".join(sorted(unknown))), node)

        return ast.Call(func=node.func, args=ordered, keywords=[])


    def _owner_name(self, owner:Optional[type])->str:
        """A class's name for an error message, or the placeholder when there is none."""
        return owner.__name__ if owner is not None else "<unknown class>"
