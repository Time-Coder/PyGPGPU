from __future__ import annotations
import re
import ast
import os
import types
from typing import (Callable, Dict, FrozenSet, List, Optional, Tuple)
from .notation import (
    Translated,
)
from .call_defaults import _assemble_call_arguments
from .receivers import (
    _helper_globals,
)
from .walk import (
    short_hash,
    type_sig,
)
from .scalar_recursion import (
    mark_in_progress,
)
from .callable_program import callable_call_code, callable_definition
from .object_scene_members import extra_scene_arguments, propagate_written_arguments



class _DeviceCallMixin:

    def _emit_device_call(self, name:str, target:object, args:List[Translated], node:ast.Call,
                          self_param:str="",
                          receiver_as_argument:bool=False,
                          tuple_targets:Optional[List[str]]=None,
                          class_constants:Optional[Dict[str, object]]=None,
                          class_owner:Optional[type]=None,
                          leading_skips:int=0)->Translated:
        is_kernel_ref:bool = getattr(target, "is_pykernel", False)
        raw_func:Callable = (target.raw_func if is_kernel_ref else target)
        if is_kernel_ref:
            # A @kernel with a work size is a nested launch, handled in _visit_call before
            # this point; reaching here means it was called as if it were a helper.
            self._error(
                f"'{name}' is a @kernel function: from device code it is a *launch*, so give "
                f"it a work size -- `{name}[(total, local)](...)` -- rather than calling it "
                f"as a helper", node)
        if not isinstance(raw_func, types.FunctionType):
            # A builtin or a bound builtin method has no python source to translate, so it
            # cannot become a device function. Say which name it was rather than failing
            # inside inspect.getsource.
            self._error(
                f"'{name}' is not a python function this translator can compile into device "
                f"code (only functions defined in python source are supported)", node)

        # The call-site argument assembly -- the receiver/`_self_` forwarding, the
        # structure-argument addresses, the omitted-default accounting (K-17) --
        # lives in `call_defaults.py`, whose subject this is.
        args, callee_scene_members = extra_scene_arguments(
            self, node, args, receiver_as_argument)
        call_codes, param_types, self_types, receiver_offset, private_pointer_names = \
            _assemble_call_arguments(self, name, raw_func, args, node,
                                     self_param, receiver_as_argument,
                                     class_constants, leading_skips)

        if (self._rt_prim_intersect_callback is not None
                and self._rt_prim_intersect_func is not None
                and raw_func is self._rt_prim_intersect_func
                and not self._rt_prim_hit_return):
            # ``any_hit`` calls its class's ``intersect`` directly: reuse the already
            # compiled callback function instead of emitting a second copy.
            callback_name, callback_type, shape_args = self._rt_prim_intersect_callback
            parts = list(call_codes) + list(shape_args)
            return f"{callback_name}({', '.join(parts)})", callback_type

        # The helper's generated code embeds where its raise sites land in the *caller's*
        # table (`EXCEPTION_BASE`), so two call sites with different bases are two different
        # functions. Only a raising helper has a base at all, and a non-raising one keys
        # exactly as it always did.
        exception_base:int = len(self.raise_sites)
        # The pointer spaces travel in the key: a callee declared for a `__global` argument
        # and one declared for a `__private` value are two functions on OpenCL (K-22).
        sig_key:Tuple[Callable, Tuple[object, ...], int, int, FrozenSet[str],
                      Tuple[Tuple[str, str], ...]] = (
            raw_func, tuple(param_types), exception_base, leading_skips,
            frozenset(private_pointer_names), tuple(sorted(callee_scene_members.items())))
        entry:Optional[Dict[str, object]] = self.device_cache.get(sig_key)
        if entry is not None:
            if entry["status"] == "in_progress":
                # The site calls a function that is being translated right now: a
                # cycle. The key alone cannot say which frame -- a self-call's key
                # carries the caller's exception base, which differs from the callee's
                # own whenever an outer caller raises -- so the frame on the
                # in-progress entry (see scalar_recursion) is the authority. The
                # backends that allow recursion and the shapes whose signature the
                # call site can spell completely get native recursion instead of the
                # refusal: the generated C is a plain device function calling itself
                # by name, the code a hand-written CUDA file would carry. Everything
                # else keeps the refusal -- MSL and OpenCL C forbid recursion outright.
                admitted, return_type = self._native_recursion_admitted(raw_func,
                                                                        param_types)
                if admitted:
                    # The generated unit now recurses natively: the launch has to run
                    # with a per-thread stack large enough for the depth the user's
                    # data implies (see uses_native_recursion and the stack raise in
                    # _compile_kernels).
                    self.uses_native_recursion = True
                    return self._emit_recursive_site(raw_func, param_types,
                                                     call_codes, node, name,
                                                     return_type)
                self._error(
                    f"recursive call detected: '{name}' -- this backend's device "
                    f"functions cannot recurse (MSL and OpenCL C forbid it), so the "
                    f"call needs one of: a tail-recursive spelling, which the "
                    f"translator compiles into a loop automatically; a loop written "
                    f"by hand, which every backend runs; or launching this kernel on "
                    f"cuda or hip, whose device functions may recurse natively", node)
            # A cache hit on a cycle partner's *completed* entry needs no special
            # handling: the entry carries the final signature, and the forwarding
            # below is the ordinary one.
            # The callee's outer-scope values must be parameters of THIS caller too, and
            # a cache hit used to skip that registration -- only the miss path required
            # them. A helper that reaches a module constant only through a cached callee
            # then forwarded an argument it never declared: the generated unit referenced
            # `H_R` (or whatever the constant is) and the device compiler refused it with
            # `identifier "H_R" is undefined`. Requiring here keeps every caller of a
            # cached entry on the same footing as the first one.
            stored_outer:object = entry.get("outer_vars") or {}
            if isinstance(stored_outer, dict):
                for outer_name, outer in stored_outer.items():
                    self._require_outer_parameter(outer_name, outer, node)
            stored_params:object = entry.get("shape_params") or ()
            site_params:List[Tuple[str, int]] = (
                [(shape[0], shape[1]) for shape in stored_params]
                if isinstance(stored_params, list) else [])
            argument_codes:List[str] = (
                call_codes
                + self._site_shape_codes(raw_func, site_params, node, receiver_offset)
                + list(entry.get("outer_codes") or []))
            if entry.get("needs_prologue"):
                # The callee reads a work-item index, so it declared the six prologue
                # parameters; the caller passes its own (it has them, being a kernel or
                # another helper that received them the same way).
                argument_codes.extend(self._prologue_parameter_arguments())
            if tuple_targets is not None:
                # A tuple return: the destinations the call site unpacks into, appended in
                # the helper's own order (see render_device, which declares them last).
                # The same extend the miss path below makes. This hit path is the one a
                # *second* call site of the same helper takes -- only the first site
                # reaches the miss path -- and without it the site emitted a call with
                # too few arguments: the `_tuple_out` pointers are part of the signature,
                # so NVRTC refused the kernel at its first launch ("too few arguments in
                # function call").
                argument_codes.extend(tuple_targets)
            propagate_written_arguments(self, raw_func, node, entry.get("member_writes"), self_param)
            if entry.get("needs_exception"):
                # The callee can raise, so it declared the exception slot and stop flag; the
                # caller forwards its own. The site ids the callee emitted are already
                # absolute (its `raise_site_base` was this caller's total at render time), so
                # adopting its table is a plain extend.
                self._adopt_raise_sites(entry)
                argument_codes.append(self.EXCEPTION_SLOT)
                argument_codes.append(self.EXCEPTION_STOP)
            if entry.get("needs_random"):
                # The callee draws, so it declared the random state pointer and the caller
                # forwards its own -- which this caller must therefore carry, even if it
                # never draws directly.
                self._adopt_random_helper(entry)
                argument_codes.append(self._random_state())
            if entry.get("uses_trace"):
                self.uses_trace = True
            callable_call:Optional[Translated] = callable_call_code(entry, argument_codes)
            if callable_call is not None:
                self._optix_calls_callable = True
                return callable_call
            return (f"{entry['c_name']}({', '.join(argument_codes)})",
                    entry["return_type"])

        mark_in_progress(self.device_cache, sig_key, raw_func, param_types, self)
        try:
            # Through the facade, lazily: this mixin is imported by the module that
            # defines the class, and a top-level import would be a cycle.
            from . import FunctionTranslator
            callee_prim_hit = (
                (self._rt_prim_intersect_func is not None
                 and raw_func is self._rt_prim_intersect_func)
                or (self._rt_prim_hit_return
                    and getattr(raw_func, "__name__", "") == "intersect"))
            callee:FunctionTranslator = FunctionTranslator(
                raw_func, param_types, self.backend, _helper_globals(raw_func, self.resolve_global),
                self.device_cache,
                is_kernel=False, self_param=self_param, self_attr_types=self_types,
                self_owner=(class_owner if class_owner is not None else self.self_owner),
                launch_backend=self.launch_backend,
                self_struct_members=(self.self_struct_members
                                     if self_param and not receiver_as_argument
                                     else None),
                self_struct_type=(self.self_struct_type
                                  if self_param and not receiver_as_argument else None),
                receiver_as_argument=receiver_as_argument,
                # A cross-class classmethod call binds the callee's `cls` to a class
                # no caller value represents: its `cls.<attr>` reads are the class
                # attributes' own values, which travel as compile-time constants
                # (see class_constant_values). A same-class call passes the caller's
                # receiver instead, and the constants stay empty.
                class_constants=class_constants or {},
                # A device helper is translated *inside* the kernel's own translation unit, so
                # it has to make the same width choices the kernel does: a python complex
                # literal in a helper body follows the same `float=` mapping (see
                # `_python_complex_kind`). Without this the helper silently answered the
                # default while its caller was mapped to a double.
                type_map=self.type_map,
                object_scene_members=callee_scene_members,
                private_pointer_params=private_pointer_names,
                leading_skips=leading_skips,
                optix=self._optix_syntax,
                optix_scene_names=self._optix_scene_names,
                optix_callable_entries=self._optix_callable_entries,
                optix_callable_slots=self._optix_callable_slots,
                rt_prim_manifests=self.rt_prim_manifests,
                rt_prim_definitions=self.rt_prim_definitions,
                rt_prim_cache=self._rt_prim_cache,
                rt_prim_structs=self.rt_prim_structs,
                prim_hit_return=callee_prim_hit,
                prim_intersect_func=self._rt_prim_intersect_func,
                rt_prim_intersect_callback=self._rt_prim_intersect_callback)
            # A helper that raises writes `base + local id` into the slot, so it has to know
            # where its sites land in *this* caller's table **before** it translates -- the
            # number is baked into the emitted code, which is also why the base is part of
            # the cache key above.
            callee.raise_site_base = exception_base
            callee.translate()
            # The callee's own spelling of its receiver (its first parameter's name):
            # its member-write verdict is read under that name below.
            callee_param_name:str = callee.self_param or self_param
            c_name:str = self._device_func_name(raw_func, param_types)
            # A helper that indexes a multi-dimensional array needs that array's extents, and
            # they are parameters, not part of the pointer. They are appended to the helper's
            # signature under the helper's own names (`render_device` below), and each call
            # site passes the extents of the arrays *it* bound -- spelled in the caller's own
            # terms (`_self_grid_shape1` for an attribute the helper received), because the
            # launch reads the caller's `shapes_used` against the caller's parameter list.
            # The callee-side names travel in the entry (`shape_params`), so a second call
            # site with the same signature binds them to its own arrays instead of reusing
            # the first site's variables.
            shape_params:List[Tuple[str, int]] = list(callee.shapes_used)
            # A helper reaches outer-scope names the same way the kernel does, so it gets
            # the same parameters: the call site forwards its own (see below). The
            # callee's own entries travel with the cache entry, so a *second* caller that
            # hits this entry can require them on itself the way this caller did -- the
            # forwarding codes are the callee's names, and a caller that never declared
            # the parameters would emit a call to names it does not carry.
            outer_codes:List[str] = []
            for outer_name, outer in callee.outer_vars.items():
                self._require_outer_parameter(outer_name, outer, node)
                outer_codes.append(self._outer_argument(outer_name, outer))
            # The cycle this entry closes: the tokens the body's walk left in *this*
            # translator's lines are rewritten before the render -- the code string
            # below is built from these very lines, so the tokens must be gone by
            # then. A self-call's shapes are final here; a mutual partner's call is
            # pure-scalar by the bar the site checked, so its call needs no shape
            # argument (see _finish_recursive_sites).
            callee._finish_recursive_sites()
            if callee.uses_trace:
                self.uses_trace = True
            # A callee that writes its receiver's members makes THIS caller's receiver
            # writable too: the same structure travels down, the stores land in it, and
            # the launch has to read it back. The caller's signature must lose its
            # `const` (the callee's own verdict is what decided the callee's), or C
            # rejects the pointer hand-off and the device write never comes home. The
            # same forwarding a `const_cast` at the call site states for C states here
            # for the analysis: member writes flow out of the callee onto the caller.
            if (self_param and not receiver_as_argument and self.self_struct_members
                    and getattr(callee, "member_writes", None)
                    and callee_param_name in callee.member_writes):
                self.member_writes.add(self.self_param)
            callable_entry:Optional[Tuple[str, int, str]] = None
            if self._optix_syntax:
                callable_entry = callable_definition(
                    raw_func, param_types, c_name, callee, shape_params,
                    self._optix_callable_entries, self._optix_callable_slots)
            if callable_entry is not None:
                entry_name, optix_slot, rendered_code = callable_entry
            else:
                entry_name, optix_slot, rendered_code = c_name, -1, ""
            entry = {
                "status": "done",
                "c_name": c_name,
                "optix_callable": callable_entry is not None,
                "optix_entry": entry_name,
                "optix_slot": optix_slot,
                "return_type": callee.return_type,
                "uses_trace": bool(callee.uses_trace),
                "member_writes": set(callee.member_writes),
                # A tuple return's element types: the call site appends one `T*`
                # destination per element and passes it after every other argument
                # (render_device appends the matching declarations).
                "tuple_return_types": list(callee.tuple_return_types or []),
                "needs_prologue": callee._needs_prologue_parameters(),
                # The callee can raise, so its signature carries the exception slot and stop
                # flag; the call site forwards the caller's own (render_device appends the
                # matching declarations after everything else).
                "needs_exception": bool(getattr(callee, "has_raises", False)),
                # The raise sites this helper owns, with ids local to it. The caller rebases
                # them onto its own list when it forwards the call (see the call-site
                # branches), because the id the device writes indexes the *kernel's* table.
                "raise_sites": list(getattr(callee, "raise_sites", None) or []),
                "code": (rendered_code if callable_entry is not None
                         else callee.render_device(c_name, shape_params)),
                "shape_params": [list(shape) for shape in shape_params],
                "outer_codes": outer_codes,
                # The callee's outer-scope entries, in the order `outer_codes` forwards
                # them. A hit on this entry must require them on the *hitting* caller
                # exactly as the miss path did (see the hit branch below).
                "outer_vars": dict(callee.outer_vars),
                # Structure types this helper's signature or body mentions: the caller emits
                # their typedefs once, ahead of every device function.
                "structs": list(callee.private_structs),
                # The python file this function was written in: its device code goes to
                # that module's own source file (see pygpgpu.kernel.source_paths).
                "source_file": getattr(getattr(raw_func, "__code__", None),
                                        "co_filename", "") or "",
                # A helper's body may use quaternion arithmetic too; its generated functions
                # travel with the entry so the compile step can emit them once.
                "quaternion_helpers": dict(callee.quaternion_helpers),
                "quaternion_needs": set(callee.quaternion_needs),
                # The same for complex values: a helper's body may use them too.
                "complex_needs": set(callee.complex_needs),
                # Whether this helper draws random numbers: its signature then carries the
                # caller's state pointer, and every call site forwards its own (see the
                # call-site branches).
                "needs_random": bool(callee.uses_random),
                # Which host generator(s) the helper's draws came from, so a launch that
                # reaches this helper seeds from the same generator state the body named.
                "random_sources": tuple(sorted(callee.random_sources or ())),
                # Whether a draw in this helper's body asks for the header's double block,
                # so the compilation emits that block even when the kernel never does.
                "random_needs_double": bool(getattr(callee, "random_needs_double", False)),
            }
            # Recorded after `render_device`, so a definition the render itself
            # contributed (see _render_body's declaration fixup) is carried too: the
            # write step emits these beside the entry's own code, in whichever file
            # that code lands (see _compile_write's own and foreign prefixes).
            entry["device_helpers"] = list(callee.device_helpers)
            self.device_cache[sig_key] = entry
            propagate_written_arguments(self, raw_func, node, entry["member_writes"], self_param)
        except Exception:
            self.device_cache.pop(sig_key, None)
            raise

        # Device code has no shared state or atomics-free write-back for images, so an
        # image a helper samples or stores into has to be declared by the kernel itself.
        if callee.required_image_samplers or callee.required_image_surfaces:
            self._error(
                f"'{name}' uses an image parameter from a device helper, which is not "
                f"supported: sample or store the image in the kernel body instead", node)

        # print() on Metal writes into the *kernel's* output buffer, which reaches a
        # helper only as another kernel parameter -- and the helper machinery does not
        # thread one through (the OpenCL/CUDA paths print through the runtime's own
        # channel, which a helper reaches for free). Refuse rather than compile a
        # helper that names a buffer the helper signature never declares.
        if self._metal_syntax and getattr(callee, "has_print", False):
            self._error(
                f"'{name}' calls print() from a device helper, which the metal backend "
                f"does not support: a helper has no output buffer of its own. Move the "
                f"print() into the kernel body, or run the kernel on the opencl or cuda "
                f"backend", node)

        argument_codes:List[str] = (
            call_codes
            + self._site_shape_codes(raw_func, shape_params, node, receiver_offset)
            + list(entry.get("outer_codes") or []))
        if entry.get("needs_prologue"):
            # The callee declared Metal's six prologue parameters because its body reads
            # a work-item index; the caller has them (it is a kernel, or a helper that
            # received them the same way) and forwards them here.
            argument_codes.extend(self._prologue_parameter_arguments())
        if tuple_targets is not None:
            # A tuple return: the destinations the call site unpacks into, appended in
            # the helper's own order (see render_device, which declares them last).
            argument_codes.extend(tuple_targets)
        if entry.get("needs_exception"):
            # The callee can raise, so it declared the exception slot and stop flag; the
            # caller forwards its own. Its ids are already absolute (see the cache-key note).
            self._adopt_raise_sites(entry)
            argument_codes.append(self.EXCEPTION_SLOT)
            argument_codes.append(self.EXCEPTION_STOP)
        if entry.get("needs_random"):
            # The callee draws, so it declared the state pointer; the caller forwards its
            # own, which it must therefore carry even when it never draws directly.
            self._adopt_random_helper(entry)
            argument_codes.append(self._random_state())
        if entry.get("uses_trace"):
            self.uses_trace = True
        callable_call = callable_call_code(entry, argument_codes)
        if callable_call is not None:
            self._optix_calls_callable = True
            return callable_call
        return (f"{entry['c_name']}({', '.join(argument_codes)})", entry["return_type"])


    def _adopt_raise_sites(self, entry:Dict[str, object])->None:
        """Take a raising helper's sites onto this translation unit's own table.

        The helper emitted `raise_site_base + local id` into its code, and the base was this
        caller's total when the helper was rendered -- so the ids already line up with the
        positions the sites take here, and adopting them is a plain append.
        """
        if not entry.get("needs_exception"):
            return
        self.has_raises = True
        sites:object = entry.get("raise_sites") or []
        if not isinstance(sites, list):
            return
        for site in sites:
            self.raise_sites.append(dict(site))  # type: ignore[arg-type]


    def _device_func_name(self, func:Callable, types:List[object])->str:
        # A method of a class reads `Class_method`; a plain function keeps its own name.
        # The hash stays in the name because a helper monomorphizes per argument type
        # (`blend` over float and over float3 are two device functions), and two modules
        # can define the same helper name -- the hash covers both. Nothing is appended to
        # settle a collision: the hash is what keeps two helpers apart, so a numbered
        # suffix would only appear if the hash itself collided.
        base:str = func.__name__
        # A method is named after the class it is *defined on*, which `__qualname__` records:
        # `Ray.at` is `Ray_at`, never the receiving kernel's own class. A plain function has
        # no dot in its qualname, and a nested definition (`<locals>` in it) has no class --
        # but its owner CHAIN still discriminates two same-named methods of two classes,
        # which the bare name does not: `Base.sample` and `Derived.sample` defined in one
        # file's function body shared one C name, and a `super().sample(...)` call reached
        # the override's own body -- infinite recursion, an illegal address at first launch
        # (the K-17 family's second half). The chain is sanitized into the name instead of
        # dropped: every character a C identifier cannot carry becomes an underscore, so
        # `...<locals>.Base.sample` and `...<locals>.Derived.sample` stay two functions.
        qualname:str = getattr(func, "__qualname__", "")
        if "." in qualname:
            owner_name:str = qualname.rsplit(".", 1)[0]
            if "<" not in owner_name:
                base = f"{owner_name}_{func.__name__}"
            else:
                base = re.sub(r"\W", "_", qualname)
        module_file:str = getattr(getattr(func, "__code__", None), "co_filename", "")
        module_mark:str = os.path.basename(module_file) if module_file else ""
        signature:str = module_mark + '|' + type_sig(types)
        # The `int=`/`float=` mapping belongs in the hash for the same reason it is part of the
        # kernel's own C name: a python literal's width follows it, so one helper translated
        # under two mappings is two device functions -- with different bodies, and for a
        # complex value even a different return type. A source file carries every kernel that
        # was written in it, so without the mapping the two definitions would land on one name
        # and a C++ backend rejects them as "cannot overload functions distinguished by return
        # type alone".
        mapping_key:str = ",".join(f"{key}={self.type_map[key]}"
                                   for key in sorted(self.type_map))
        if mapping_key:
            signature += '|' + mapping_key
        return f"{base}_{short_hash(signature)}"


    def _device_qualifier(self)->str:
        """The storage qualifier a device function needs on this backend."""
        return "__device__ " if self.backend == "cuda" else ""


def _dependency_order(device_cache:Dict[object, object])->List[Dict[str, object]]:
    """Order cached device functions so each callee precedes its callers.

    The cache is populated depth-first, so a nested helper (e.g. `clamp01` called by
    `weight`) is completed after the helper that calls it. Emitting in insertion order
    would then reference a function C has not seen yet. Names are matched textually
    against each entry's generated code. This orders the definitions of exactly the
    cache this module owns -- it lived beside the host-region discovery for a while and
    moved here, so the nested-launch emitter no longer reaches up into the decorator
    for it.
    """
    entries:List[Dict[str, object]] = [e for e in device_cache.values()
                                       if isinstance(e, dict)
                                       and e.get("status") == "done"]
    if len(entries) <= 1:
        return entries

    # name -> entry, for the callee lookup
    by_name:Dict[str, Dict[str, object]] = {e["c_name"]: e for e in entries}
    ordered:List[Dict[str, object]] = []
    visiting:set = set()
    done:set = set()

    def visit(entry:Dict[str, object]) -> None:
        name:str = entry["c_name"]
        if name in done or name in visiting:
            # `visiting` breaks cycles: mutual recursion is rejected elsewhere anyway.
            return
        visiting.add(name)
        for other_name in by_name:
            if other_name != name and other_name in entry["code"]:
                visit(by_name[other_name])
        visiting.discard(name)
        done.add(name)
        ordered.append(entry)
    for entry in entries:
        visit(entry)
    return ordered
