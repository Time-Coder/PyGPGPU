from __future__ import annotations
from typing import (
    Dict,
    List,
    Optional,
    Tuple,
)
from .. import structs
from ..translator import (
    FunctionTranslator,
)
from .host_regions import (
    _host_created_values,
    _positional_argument_names,
)


class _CompileTranslateMixin:

    def _translate_body(self, plan:object, args:List[object], arg_types:List[object],
                    self_types:List[object], self_attrs:List[str],
                    owner:Optional[type], sig:str, backend:str, device_obj:object,
                    instance:object=None,
                    self_struct_members:Optional[Dict[str, str]]=None,
                    self_struct_type:object=None,
                    argument_names:Optional[List[str]]=None,
                    rt_prim_manifests:Optional[Dict[str, object]]=None)->object:
        """The translator and the device code it renders.

        The translator is built over the caller's argument types and the body's own
        scan, and the rendered code is one piece per magic loop: a body with several
        loops renders several kernels, launched in order so the arrays stay on the
        device between them.
        """
        if backend in ("cuda", "hip"):
            for plan.t in list(arg_types) + list(self_types):
                plan.base:str = (plan.t[1] if isinstance(plan.t, tuple) else plan.t)
                if plan.base == "half":
                    raise SyntaxError(
                        "fp16 (np.float16) arguments are not supported on the cuda backend: "
                        "NVRTC on this machine cannot resolve cuda_fp16.h; use np.float32 instead") from None

        plan.c_name:str = self._c_kernel_name(sig, backend, owner=owner)
        plan.device_cache:Dict[object, object] = {}
        # self_types leads with the receiver struct when the receiver travels as one, so
        # the attribute map pairs the array attributes with the types after it.
        plan.self_attr_types:Dict[str, object] = dict(zip(
            self_attrs, self_types[1:] if self_struct_members else self_types))

        # hip accepts CUDA syntax (threadIdx/atomicAdd/make_float4 etc.), so codegen goes through cuda
        plan.codegen_backend:str = ("cuda" if backend == "hip" else backend)
        # Statements above the magic loop that only build data are executed by the
        # interpreter, not translated: numpy decides the shape and dtype, and the resulting
        # object is what the kernel receives as a parameter (see
        # FunctionTranslator._host_created_assignment). The values and the line numbers were
        # computed once for this call, before the body was scanned (see _invoke_inner).
        plan.creation_values, plan._ = _host_created_values(self.raw_func, args, instance)
        plan.executed_lines:List[int] = list(getattr(self, "host_region_statements", []))
        plan.region_values:Dict[str, object] = dict(
            getattr(self, "host_region_snapshot", None) or plan.creation_values)
        # The class each STRUCTURE argument was actually built from. One dtype can stand
        # for several classes, so the dtype alone cannot say whose method `p.total` is --
        # but the launch has the instance the caller handed over, and its type is the
        # answer. Keyed by parameter name, which is what the translator's expressions carry.
        # `structure_dtype_of` excludes the vector types, which are ctypes classes too.
        plan.struct_arg_classes:Dict[str, type] = {}
        plan.parameter_names:List[str] = (list(argument_names) if argument_names
                                          else _positional_argument_names(self.raw_func))
        for plan.parameter_name, plan.value in zip(plan.parameter_names, args):
            # A union is a `ctypes` record as well but not a `Structure` subclass, so the
            # class is recognized through the shared predicate rather than `ctypes.Structure`.
            if not structs.is_ctypes_record(plan.value):
                continue
            # structure_dtype_of excludes the vector types, which are ctypes classes too.
            if structs.structure_dtype_of(plan.value) is None:
                continue
            plan.struct_arg_classes[plan.parameter_name] = type(plan.value)
        shared_prim_definitions:List[str] = []
        shared_prim_cache:Dict[object, object] = {}
        shared_prim_structs:List[object] = []
        prim_manifests:Dict[str, object] = dict(rt_prim_manifests or {})
        plan.translator:FunctionTranslator = FunctionTranslator(
            self.raw_func, list(arg_types) + list(self_types), plan.codegen_backend,
            self._resolve_global, plan.device_cache, is_kernel=True,
            self_param=self._self_param, self_attr_types=plan.self_attr_types,
            self_owner=owner, launch_backend=backend,
            self_struct_members=self_struct_members,
            self_struct_type=self_struct_type,
            struct_arg_classes=plan.struct_arg_classes,
            host_creation_values=plan.creation_values,
            host_region_values=plan.region_values,
            host_executed_lines=plan.executed_lines,
            type_map=self._type_map,
            argument_values=list(args),
            object_array_members=(getattr(self, "_object_array_members", None) or {}),
            object_scene_members=(getattr(self, "_object_scene_members", None) or {}),
            argument_names=(list(argument_names) if argument_names else None),
            rt_prim_manifests=prim_manifests,
            rt_prim_definitions=shared_prim_definitions,
            rt_prim_cache=shared_prim_cache,
            rt_prim_structs=shared_prim_structs)
        # `@kernel(domain="x")` names the parameter whose shape declares the iteration
        # domain. It is applied before `translate()` so the declaration is in place while the
        # magic loop is scanned -- a body cannot carry one of its own any more.
        if self._domain:
            self._apply_declared_domain(plan.translator)
        plan.translator.translate()
        traced: bool = any(getattr(candidate, "uses_trace", False)
                           for candidate in [plan.translator] + list(
                               getattr(plan.translator, "phase_translators", ()) or ()))
        if backend == "hip":
            if traced:
                from ...rt import hiprt

                usable, reason = hiprt.available(
                    str(getattr(device_obj, "arch", "") or ""))
                if not usable:
                    raise SyntaxError(
                        f"gpu.trace() has no hip implementation here: HIP RT is "
                        f"unavailable ({reason})")
        if backend == "metal":
            if traced:
                from ...rt import metal_scene

                usable, reason = metal_scene.available()
                if not usable:
                    raise SyntaxError(
                        f"gpu.trace() has no metal implementation here: Metal Ray "
                        f"Tracing is unavailable ({reason})")
        if traced and backend == "opencl":
            # OpenCL has no ray traversal: the refusal names the spec's
            # cross-backend rule (a backend without an implementation refuses
            # by name, never silently).
            raise SyntaxError(
                "gpu.trace() has no opencl implementation: the OpenCL kernel language "
                "this package targets has no ray-tracing API; trace on CUDA, HIP or "
                "Metal, or run the python backend for the serial oracle")
        # The name has to cover what the translator actually declares. `sig` is built from
        # the *argument types* the caller passed, which do not include the extent parameters
        # derived from the body, the outer-scope values or the shared buffers -- so a body
        # whose derived signature changed kept its old name, and the generated file ended up
        # holding two declarations of it ("more than one instance of overloaded function").
        # Re-deriving the name with the rendered declaration folds that into the same hash.
        # The helper closure's source digest folds in here too: a helper is monomorphized
        # inside this kernel's translation unit, so an edit inside a helper has to move the
        # name -- the generated file's bytes and the binary cache's key are both keyed on
        # them, and a fresh process would otherwise load a binary built from the old helper
        # (the in-process key folds the same digest; see _prepare_launch).
        plan.c_name = self._c_kernel_name(sig, backend,
                                     declaration=";".join(plan.translator.parameter_declarations()),
                                     owner=owner,
                                     helpers=self._helper_closure_digest())
        # One kernel per magic loop: a body with several renders several, launched in order
        # so the arrays stay on the device between them.
        plan.rendered:List[Tuple[str, str]] = plan.translator.render_kernels(plan.c_name)
        plan.optix_enabled = False
        plan.optix_raygen_body = None
        plan.optix_declarations = None
        plan.optix_reason = ""
        self._lower_optix_trace(plan, args, arg_types, self_types, owner, backend,
                                argument_names, self_struct_members, self_struct_type,
                                prim_manifests)

    def _traced_scenes(self, translator: object) -> List[object]:
        """The SCENE parameters one compiled entry's trace calls name.

        The generated sources carry each traced scene's manifest, keyed by the
        scene's kernel parameter name; a body with a trace call but no manifest
        (a triangle scene, or one whose manifest the caller did not pass)
        answers an empty list, which is still a traced body.
        """
        return list(self._rt_prim_manifests_for(translator))

    @staticmethod
    def _rt_prim_manifests_for(translator: object) -> Dict[str, object]:
        manifests: object = getattr(translator, "rt_prim_manifests", None)
        return dict(manifests) if isinstance(manifests, dict) else {}

    def _lower_optix_trace(self, plan:object, args:List[object], arg_types:List[object],
                           self_types:List[object], owner:Optional[type], backend:str,
                           argument_names:Optional[List[str]],
                           self_struct_members:Optional[Dict[str, str]],
                           self_struct_type:object,
                           rt_prim_manifests:Optional[Dict[str, object]]=None)->None:
        """Translate the body a second time as an OptiX raygen when it traces a scene.

        The linear CUDA traversal is already rendered as the fallback; an OptiX program is
        only possible for CUDA, a single magic-loop phase and a body that calls trace. When
        OptiX is not usable here the linear kernel simply runs as before.
        """
        translator = plan.translator
        traces:bool = bool(translator.uses_trace or any(
            phase.uses_trace for phase in translator.phase_translators))
        if backend != "cuda" or not traces:
            return
        body_translators:List[object] = list(translator.phase_translators) or [translator]
        for candidate in body_translators:
            if candidate.local_buffers or candidate.uses_barrier \
                    or candidate.nests_a_launch or candidate.uses_native_recursion:
                plan.optix_reason = (
                    "native recursion is rejected in an OptiX module (convert it to a loop)"
                    if candidate.uses_native_recursion
                    else ("work-group shared memory/barriers have no raygen lowering"
                          if candidate.local_buffers or candidate.uses_barrier
                          else "nested device launches have no OptiX dynamic parallelism"))
                return
        try:
            from ...rt.optix_tracer import available as _optix_available
            usable, reason = _optix_available()
        except Exception as error:  # noqa: BLE001 - one unavailable backend must not fail a launch
            usable, reason = False, str(error)
        if not usable:
            plan.optix_reason = reason
            return
        from ..translator import FunctionTranslator
        scene_names:List[str] = [
            parameter[len("_rt_vertices_"):]
            for parameter, _parameter_type in translator.params
            if parameter.startswith("_rt_vertices_")]
        plan.optix_scene_count:int = max(len(scene_names), 1)
        optix_shared_defs:List[str] = []
        optix_shared_cache:Dict[object, object] = {}
        optix_shared_structs:List[object] = []
        optix_translator = FunctionTranslator(
            self.raw_func, list(arg_types) + list(self_types), plan.codegen_backend,
            self._resolve_global, {}, is_kernel=True,
            self_param=self._self_param, self_attr_types=plan.self_attr_types,
            self_owner=owner, launch_backend=backend,
            self_struct_members=self_struct_members, self_struct_type=self_struct_type,
            struct_arg_classes=plan.struct_arg_classes,
            host_creation_values=plan.creation_values,
            host_region_values=plan.region_values,
            host_executed_lines=plan.executed_lines,
            type_map=self._type_map, argument_values=list(args),
            object_array_members=(getattr(self, "_object_array_members", None) or {}),
            argument_names=(list(argument_names) if argument_names else None),
            object_scene_members=(getattr(self, "_object_scene_members", None) or {}),
            optix=True, optix_scene_names=scene_names,
            rt_prim_manifests=dict(rt_prim_manifests or {}),
            rt_prim_definitions=optix_shared_defs, rt_prim_cache=optix_shared_cache,
            rt_prim_structs=optix_shared_structs)
        if self._domain:
            self._apply_declared_domain(optix_translator)
        optix_translator.translate()
        optix_phases:List[object] = list(optix_translator.phase_translators) \
            or [optix_translator]
        for candidate in [optix_translator] + optix_phases:
            if candidate.local_buffers or candidate.uses_barrier \
                    or candidate.uses_native_recursion or candidate.nests_a_launch:
                plan.optix_reason = (
                    "native recursion is rejected in an OptiX module (convert it to a loop)"
                    if candidate.uses_native_recursion
                    else "the OptiX lowering declared work-group storage or nested launches")
                return
        expected_phases:List[object] = list(translator.phase_translators) or [translator]
        if len(optix_phases) != len(expected_phases):
            plan.optix_reason = "the OptiX lowering changed the number of kernel phases"
            return
        from ...rt import optix_codegen, optix_kernel
        prim_manifests:Dict[str, object] = dict(rt_prim_manifests or {})
        prim_scene_classes:List[int] = []
        for scene_name in scene_names:
            manifest = prim_manifests.get(scene_name)
            classes = list(getattr(manifest, "classes", ()) or ()) if manifest else []
            prim_scene_classes.append(len(classes))
        any_prims:bool = any(value > 0 for value in prim_scene_classes)
        phase_declarations:List[List[str]] = []
        phase_bodies:List[str] = []
        for index, optix_phase in enumerate(optix_phases):
            declarations = list(expected_phases[index].parameter_declarations())
            if list(optix_phase.parameter_declarations()) != declarations:
                plan.optix_reason = "the OptiX lowering changed the kernel signature"
                return
            supported, reason = optix_kernel.can_lower(
                declarations, plan.optix_scene_count,
                sum(prim_scene_classes) if any_prims else 0)
            if not supported:
                plan.optix_reason = reason
                return
            try:
                binding_lines = [
                    (f"OptixTraversableHandle {optix_codegen.scene_handle_local(scene)} = "
                     f"params.{optix_codegen.scene_handle_field(scene)};")
                    for scene in range(plan.optix_scene_count)]
                if any_prims:
                    binding_lines.extend(
                        (f"OptixTraversableHandle "
                         f"{optix_codegen.scene_custom_handle_local(scene)} = "
                         f"params.{optix_codegen.scene_custom_handle_field(scene)};")
                        for scene in range(plan.optix_scene_count))
                for declaration in declarations:
                    name = optix_codegen.parameter_name(declaration)
                    binding_lines.append(f"{declaration} = params.{name};")
            except ValueError as error:
                plan.optix_reason = str(error)
                return
            phase_declarations.append(declarations)
            phase_bodies.append(optix_phase.render_optix_raygen_body(binding_lines))
        if any_prims:
            optix_translator._optix_scene_custom_handles.update({
                scene_name: optix_codegen.scene_custom_handle_local(scene_index)
                for scene_index, scene_name in enumerate(scene_names)
                if prim_manifests.get(scene_name) is not None})
        optix_prim_programs:List[str] = []
        for cache_key, source in optix_shared_cache.items():
            if (isinstance(cache_key, tuple) and cache_key
                    and cache_key[0] == "optix_programs"
                    and isinstance(source, str) and source
                    and source not in optix_prim_programs):
                optix_prim_programs.append(source)
        for source in list(optix_translator.optix_prim_programs):
            if source not in optix_prim_programs:
                optix_prim_programs.append(source)
        for optix_phase in optix_phases:
            for source in list(getattr(optix_phase, "optix_prim_programs", ()) or ()):
                if source not in optix_prim_programs:
                    optix_prim_programs.append(source)
        plan.optix_prim_programs = optix_prim_programs
        plan.optix_prim_scene_classes = (prim_scene_classes if any_prims else [])
        plan.optix_declarations = phase_declarations[0]
        plan.optix_raygen_body = phase_bodies[0]
        if len(phase_declarations) > 1:
            plan.optix_phase_declarations = phase_declarations
            plan.optix_phase_raygen_bodies = phase_bodies
        from ..translator.device_call import _dependency_order
        plan.optix_callables = list(optix_translator._optix_callable_entries)
        kernel_source_file = getattr(self.raw_func.__code__, "co_filename", "") or ""
        plan.optix_helper_pieces = [
            str(entry["code"]) for entry in _dependency_order(
                optix_translator.device_cache)
            if isinstance(entry.get("code"), str) and entry.get("code")
            and (not entry.get("source_file")
                 or entry.get("source_file") == kernel_source_file
                 or entry.get("optix_callable"))]
        plan.optix_helper_pieces.extend(
            piece for piece in optix_shared_defs if piece not in plan.optix_helper_pieces)
        # Foreign helper files included by the generated source carry the linear
        # primitive-traversal calls emitted by the ordinary translation. Their shared
        # definitions live on the main translator, not on the OptiX one, so carry them
        # into the raygen program as well; otherwise those includes name an undefined
        # ``_rt_prim_trace_scene_*`` helper at pipeline link time.
        plan.optix_helper_pieces.extend(
            piece for piece in translator.rt_prim_definitions
            if piece and piece not in plan.optix_helper_pieces)
        for dtype in optix_shared_structs:
            if dtype not in translator.rt_prim_structs:
                translator.rt_prim_structs.append(dtype)
        for helper_source in optix_translator.device_helpers:
            if helper_source not in translator.device_helpers:
                translator.device_helpers.append(helper_source)
        plan.optix_enabled = True
