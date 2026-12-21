from __future__ import annotations
import ast
import os

import numpy as np

from typing import (
    Dict,
    List,
    Optional,
    Set,
    Tuple,
)
from .. import source_paths


from ._compile_meta import _local_dtype_for, launch_meta_for


class _CompileKernelsMixin:

    def _compile_kernels(self, plan:object, args:List[object], arg_types:List[object],
                    self_types:List[object], self_attrs:List[str],
                    owner:Optional[type], sig:str, backend:str, device_obj:object,
                    instance:object=None,
                    self_struct_members:Optional[Dict[str, str]]=None,
                    self_struct_type:object=None)->object:
        """The compilation itself, and the description of the launch it produces.

        The description is what a later call reads: the shapes, the work size, the
        return slots, and the per-phase metadata a multi-pass body needs.
        """
        # The whole file is one translation unit: a nested launch anywhere in it makes NVRTC
        # reject the source, so the *file* decides the build path, not the kernel being
        # compiled. A module with one nesting kernel and one ordinary kernel must be built
        # by nvcc even when the ordinary kernel is launched first, so the decision reads the
        # file that was actually written (it accumulates every kernel of the module).
        plan.linked:bool = plan.translator.nests_a_launch
        if not plan.linked:
            try:
                with open(plan.source_path, "r", encoding="utf-8") as plan.file:
                    plan.linked = "<<<" in plan.file.read()
            except OSError:
                plan.linked = False
        # Native recursion in the unit (a call site admitted to a self-call or a mutual
        # cycle) makes the per-thread stack a correctness parameter: CUDA/HIP give each
        # thread a small fixed stack by default, and a frame that spills past it writes
        # through memory nobody owns -- a wrong answer rather than an error. The launch
        # raises the stack limit before the first launch when the current one is too
        # small (see _raise_stack_for_recursion); the flag travels in the launch meta so
        # a cached entry keeps answering it.
        plan.recursive:bool = bool(getattr(plan.translator, "uses_native_recursion", False)
                             or any(getattr(phase, "uses_native_recursion", False)
                                    for phase in plan.translator.phase_translators))
        # The write above and the compile below are one critical section. A sibling kernel
        # of this same module may be appending its definition concurrently, and the compile
        # keys its cached binary on the file's *content*: a compile that started between two
        # appends would cache a binary of a half-populated file, and the kernel appended last
        # would find no entry point of its own in it (`KeyError` naming the kernel). Holding
        # the lock across both steps makes the file's content and the binary that describes
        # it change together.
        # Atomic targets: static analysis cannot recognize pointer-cast writes, so force
        # them to writable. The set comes from the phase translators as well, and is
        # computed BEFORE the compile so the fpga Program can mark the other pointers
        # read-only in its argument layout (D12).
        plan.written_targets:Set[str] = set(plan.translator.atomic_targets)
        # Per top function: a multi-pass body renders one top per pass and each pass
        # writes its own arrays, so the fpga read-back flags follow the pass, not the union.
        plan.written_by_kernel:Dict[str, Set[str]] = {}
        for plan.name, _rendered in plan.rendered:
            plan.written_by_kernel[plan.name] = set(plan.written_targets)
        if plan.translator.phase_translators:
            for plan.phase_index, plan.phase_translator in enumerate(
                    plan.translator.phase_translators):
                plan.written_targets.update(plan.phase_translator.atomic_targets)
                phase_name:str = f"{plan.name}_p{plan.phase_index}"
                plan.written_by_kernel[phase_name] = set(plan.phase_translator.atomic_targets)
        with source_paths.write_lock(plan.source_path):
            try:
                plan.kernels:List[object] = [
                    self._backend_compile(plan.source_path, plan.name, backend, device_obj,
                                          linked=plan.linked,
                                          written_names=plan.written_targets,
                                          written_by_kernel=plan.written_by_kernel)
                    for plan.name, plan._ in plan.rendered]
            except KeyError:
                # A missing entry point: the unit itself was accepted (the build ran) but
                # does not export this kernel -- the stale-binary case, which the binary
                # cache's own mtime check already answers by rebuilding from source.
                # Rewriting the generated files here would discard the sibling kernels
                # other compiles of this module accumulated, so a KeyError reports as it is.
                raise
            except Exception as failure:
                # A backend whose compiler reports a *source* error (Vitis HLS: HlsCompileError)
                # is telling us the generated text is wrong, not damaged: the heal path below
                # re-renders the same text and would fail the same way, paying a second
                # synthesis for nothing. Only a build error that might be stale-file damage
                # takes the rewrite-and-retry path.
                if type(failure).__name__ == "HlsCompileError":
                    raise
                # A file can be damaged in ways the digest sidecar cannot see: text from a
                # previous package version whose generated shape changed (the forward-
                # declaration block did not exist before the owner-identity fix), a crashed
                # or truncated write, an indexer that saved a partial copy. The sidecar
                # describes the *python*, so all of these keep matching and the merge keeps
                # the damage forever. The one answer that is always right is the render this
                # process just built: rebuild every file this compilation writes from it
                # (headers, definitions and digests, discarding what the files held), then
                # retry once inside the same critical section. A build that fails again is
                # a real problem in the source or the backend, and its own error reports.
                plan.rewrite_plan = getattr(plan, "rewrite_plan", {}) or {}
                if plan.rewrite_plan:
                    for rewrite_path, (rewrite_header, rewrite_definitions, rewrite_python,
                                       rewrite_digest) in plan.rewrite_plan.items():
                        source_paths.rewrite_source(rewrite_path, rewrite_header,
                                                    rewrite_definitions, rewrite_python,
                                                    source_digest=rewrite_digest)
                    plan.kernels = [
                        self._backend_compile(plan.source_path, plan.name, backend,
                                              device_obj, linked=plan.linked,
                                              written_names=plan.written_targets,
                                              written_by_kernel=plan.written_by_kernel)
                        for plan.name, plan._ in plan.rendered]
                else:
                    raise
        # A phase kernel declares only the shapes it indexes itself, so its launch needs its
        # own trailing extent arguments rather than the ones the first kernel wants.
        plan.extra_shapes:List[List[Tuple[int, int]]] = []
        # The created objects each phase declares: mid = np.zeros(4) between two loops is
        # a parameter of the pass that reads it and of no other.
        plan.phase_created:List[List[str]] = []
        # The per-phase parameter metadata (empty for a single-phase body, which never
        # enters _translate_phase_kernels; the fallback below fills it from the translator).
        # A gid-style body has no phases and no magic loop: its launch arguments are the
        # shared prefix plus the extents, which the fast path already builds, and inventing
        # a per-phase list here would double-count the outer-scope parameters.
        plan.is_magic_body:bool = bool(getattr(plan.translator, "phases", None)) and \
            len(getattr(plan.translator, "phases", [])) == 1 and \
            any(isinstance(stmt, ast.For) for stmt in plan.translator.tree.body)
        plan.phase_carried:List[List[str]] = []
        plan.phase_param_names:List[List[str]] = []
        # Per phase, whether its kernel declares the return claim/site words (see
        # render_return_params): a pass whose only return runs in its host tail does not.
        plan.phase_claims:List[bool] = []
        # Metal's per-phase launch metadata. A body split into passes gives each pass its
        # own kernel, and the shared buffers / barrier counter / atomic lock a signature
        # declares are facts about *that* signature -- `render.parameter_declarations`
        # reads them off the phase's own translator. Reading them off the main translator
        # instead left every such argument out of the launch for a multi-pass body (the
        # main translator visits no loop, so its flags are all False), which bound the
        # wrong values in every later slot.
        plan.phase_has_barrier:List[bool] = []
        plan.phase_has_atomic64:List[bool] = []
        plan.phase_has_print:List[bool] = []
        plan.phase_print_leaves:List[List[str]] = []
        plan.phase_print_stride:List[int] = []
        plan.phase_local_counts:List[List[int]] = []
        plan.phase_local_dtypes:List[List[np.dtype]] = []
        if plan.translator.phase_translators:
            for plan.phase in plan.translator.phase_translators:
                plan.phase_index:Dict[str, int] = {
                    plan.name: position for position, (plan.name, plan._) in enumerate(plan.phase.params)}
                plan.extra_shapes.append([(plan.phase_index[array_name], dim)
                                     for array_name, dim in plan.phase.shapes_used])
                plan.phase_created.append(list(plan.phase.host_values))
                plan.phase_claims.append(bool(plan.phase._claims_on_device))
                plan.phase_has_barrier.append(bool(getattr(plan.phase, "has_barrier", False)))
                plan.phase_has_atomic64.append(bool(getattr(plan.phase, "has_atomic64", False)))
                plan.phase_has_print.append(bool(getattr(plan.phase, "has_print", False)))
                plan.phase_print_leaves.append(list(plan.phase.print_leaf_formats))
                plan.phase_print_stride.append(int(getattr(plan.phase, "print_stride", 1)))
                plan.phase_local_counts.append([count for plan._, plan._t, count
                                                in plan.phase.local_buffers])
                plan.phase_local_dtypes.append([
                    plan.local_dtype_for(plan._t) for plan._, plan._t, plan._c
                    in plan.phase.local_buffers])
        else:
            # One magic loop: the main translator *is* the only phase, and it binds the
            # created objects on itself.
            plan.phase_index:Dict[str, int] = {
                plan.name: position for position, (plan.name, plan._) in enumerate(plan.translator.params)}
            plan.extra_shapes.append([(plan.phase_index[array_name], dim)
                                 for array_name, dim in plan.translator.shapes_used])
            plan.phase_created.append(list(plan.translator.host_values))
            # The one phase is the main translator: its parameters and carried slots are
            # the launch's, and the per-phase metadata would otherwise stay empty (the
            # launch then aligns against nothing and drops every argument after the first).
            if plan.is_magic_body:
                plan.phase_carried.append(list(plan.translator.carried_scalars))
                plan.phase_param_names.append(list(dict(plan.translator.params)))
                plan.phase_claims.append(bool(plan.translator._claims_on_device))

        # The launch description records what the generated files looked like when this
        # entry was built: one stat per file, keyed by the paths this compilation wrote.
        # A later launch consults it (see _source_files_changed) -- the digest sidecar
        # describes the *python*, so it cannot see a file that lost text on disk another
        # way, and a cached entry served from it would outlive the damage forever.
        plan.source_mtimes:Dict[str, int] = {}
        for plan.mtime_path in plan.rewrite_plan:
            try:
                plan.source_mtimes[plan.mtime_path] = os.stat(plan.mtime_path).st_mtime_ns
            except OSError:
                plan.source_mtimes[plan.mtime_path] = 0

        plan.launch:object = plan.kernels[0]

        # The written targets (computed before the compile) are forced writable on every
        # kernel's argument table. A multi-pass body has **one kernel object per pass**,
        # each with its own argument table, and its loops live on the phase translators --
        # so reading only the main translator's set and forcing only `kernels[0]` left a
        # later pass's member store bound without the write flag.
        from ...constants import KernelFlags
        for plan.kernel in plan.kernels:
            for plan.target_name in plan.written_targets:
                if plan.target_name in plan.kernel._args:
                    plan.kernel._args[plan.target_name].kernel_flags = (
                        plan.kernel._args[plan.target_name].kernel_flags | KernelFlags.Writed)
            # The return slots are written by the device and read back on the host, so they
            # stay fully bidirectional. `atomicCAS(&_ret_claim[0], 0, 1)` *reads* the claim
            # word to compare it against zero, and a slot that was never uploaded would
            # compare against whatever the device buffer happened to hold -- the claim would
            # fire at random or never, and a launch would return the wrong site's value. That
            # is the same reason a write-only argument is still uploaded, applied to a slot
            # the library owns rather than to the caller's data.
            for plan.slot_name in (plan.translator.RETURN_CLAIM, plan.translator.RETURN_SITE):
                plan.slot_info:object = plan.kernel._args.get(plan.slot_name)
                if plan.slot_info is not None:
                    plan.slot_info.kernel_flags = (KernelFlags.Readed | KernelFlags.Writed)
            # print()'s output buffers are written by the device and read on the
            # host after the launch (the drain renders the records), so they are
            # fully bidirectional -- the same forcing the return slots above get.
            # The static analysis cannot see through the `_r` alias the records
            # write through, so the declaration decides.
            for plan.print_name in ("_print_head", "_print_buf"):
                plan.print_info:object = plan.kernel._args.get(plan.print_name)
                if plan.print_info is not None:
                    plan.print_info.kernel_flags = (
                        KernelFlags.Readed | KernelFlags.Writed)
        if bool(getattr(plan, "optix_enabled", False)):
            from ...rt import optix_kernel as _optix_kernel
            plan.optix_pointer_flags = {
                name: (bool(info.need_upload), bool(info.need_read_back))
                for name, info in plan.launch._args.items()}
            phase_declarations:object = getattr(plan, "optix_phase_declarations", None)
            optix_helpers:object = getattr(plan, "optix_helper_pieces", None)
            helper_pieces:List[str] = (list(optix_helpers) if isinstance(optix_helpers, list)
                                       else plan.device_prefix)
            if phase_declarations:
                phase_bodies:List[str] = list(
                    getattr(plan, "optix_phase_raygen_bodies", None) or [])
                scene_count:int = int(getattr(plan, "optix_scene_count", 1) or 1)
                prim_scenes:List[int] = list(
                    getattr(plan, "optix_prim_scene_classes", None) or [])
                prim_programs:List[str] = list(
                    getattr(plan, "optix_prim_programs", None) or [])
                plan.optix_phase_sources = [
                    _optix_kernel.program_source(plan.own_header, helper_pieces,
                                                 declarations, body, scene_count,
                                                 prim_scenes, prim_programs)
                    for declarations, body in zip(phase_declarations, phase_bodies)]
                plan.optix_source = plan.optix_phase_sources[0]
                plan.optix_phase_pointer_flags = [
                    {name: (bool(info.need_upload), bool(info.need_read_back))
                     for name, info in kernel._args.items()}
                    for kernel in plan.kernels]
            else:
                plan.optix_source = _optix_kernel.program_source(
                    plan.own_header, helper_pieces, plan.optix_declarations,
                    plan.optix_raygen_body,
                    int(getattr(plan, "optix_scene_count", 1) or 1),
                    list(getattr(plan, "optix_prim_scene_classes", None) or []),
                    list(getattr(plan, "optix_prim_programs", None) or []))
            plan.optix_source_dir = os.path.dirname(plan.source_path or "") or "."

        plan.param_index:Dict[str, int] = {plan.name: i for i, (plan.name, plan._) in enumerate(plan.translator.params)}
        # A multi-phase body is translated per phase, so the main translator indexes nothing;
        # the first phase's shapes are the ones this launch derives its work size from.
        plan.shapes_owner:object = (plan.translator.phase_translators[0]
                            if plan.translator.phase_translators else plan.translator)
        plan.shape_index:Dict[str, int] = {
            plan.name: position for position, (plan.name, plan._) in enumerate(plan.shapes_owner.params)}
        plan.shape_sources:List[Tuple[int, int]] = [
            (plan.shape_index[array_name], dim) for array_name, dim in plan.shapes_owner.shapes_used]
        if not plan.extra_shapes:
            # A single kernel: its own extents are the launch's.
            plan.extra_shapes = [list(plan.shape_sources)]
        # Each entry is (parameter index, dimension) for an array-sourced extent, or
        # (None, count) for a literal one (np.ndindex(2, 3)). A receiver-struct extent
        # is spelled `(self)->member` (or `(cls)->...` for a classmethod kernel) in the
        # translator's own spelling of the receiver name, so the parameter index is
        # looked up under that same name rather than a hard-coded "self".
        plan.self_param:str = (self._self_param if self._self_param else "self")
        plan.work_size_dims:List[Tuple[Optional[int], int]] = [
            (plan.param_index.get(plan.self_param), dim)
            if plan.name.startswith(f"({plan.self_param})->") else
            (plan.shape_index[plan.name], dim) if plan.name else (None, dim)
            for plan.name, dim in plan.shapes_owner.work_size_dims]
        # An `@kernel(domain=...)` declaration: expand each named array into its own
        # dimensions. The rank is only known at call time, so record (param, -1) markers and
        # let _invoke substitute the real per-dimension indices.
        if not plan.work_size_dims and plan.shapes_owner.declared_work_arrays:
            plan.work_size_dims = [(plan.shape_index[plan.name], -1)
                              for plan.name in plan.shapes_owner.declared_work_arrays]
        # The extent a dispatch computes on the host (`-5`): `len(<iterator>)`, compiled
        # once. A multi-pass body is sized by its first pass's domain, which is the one
        # `work_size_dims` above came from.
        plan.count_code:object = plan.shapes_owner.dispatch_count_code
        # local memory: opencl passes byte sizes at launch by parameter position; cuda uses __shared__ declarations and needs nothing passed
        plan.ctype_sizes:Dict[str, int] = {"bool": 1, "char": 1, "uchar": 1, "short": 2, "ushort": 2,
                                      "int": 4, "uint": 4, "long": 8, "ulong": 8,
                                      "float": 4, "double": 8}
        plan.local_sizes:List[int] = [plan.ctype_sizes.get(ctype, 4) * count for plan._, ctype, count in plan.translator.local_buffers]
        # Metal's shared buffers travel as device allocations (see `metal_codegen.barrier`
        # for why threadgroup memory is not used there): the launch needs the element
        # count per group and the element dtype, not a byte count. The numpy dtype maps
        # from the same table the byte sizes read, so one `local_buffers` record serves
        # both spellings.
        plan.local_dtype_for = _local_dtype_for
        plan.local_element_counts:List[int] = [count for plan._, ctype, count in plan.translator.local_buffers]
        plan.local_dtypes:List[np.dtype] = [
            _local_dtype_for(ctype) for plan._, ctype, count in plan.translator.local_buffers]
        # Images an OpenCL kernel samples need a sampler argument each; record which
        # parameter supplies the sampler so the launch can append it.
        plan.image_samplers:List[int] = [plan.param_index[plan.name]
                                    for plan.name in sorted(plan.translator.required_image_samplers)]
        # Return slots: one per distinct value type any return site writes, plus the
        # claim/site words. `arg_indices` maps an array a return site names to its
        # position in the launch arguments, so the result can hand back that same object.
        plan.returns:Dict[str, object] = {
            "slot_types": [plan.translator.return_slot_dtype(index)
                           for index in range(len(plan.translator.return_layout))],
            "slot_kinds": [entry["type"] for entry in plan.translator.return_layout],
            "sites": plan.translator.return_site_layout(),
            "arg_indices": {plan.name: position for plan.name, position in plan.param_index.items()},
        }
        return (plan.launch, plan.shape_sources, plan.work_size_dims, plan.local_sizes,
                plan.shapes_owner.uses_global_id, plan.image_samplers,
                plan.returns if plan.translator.has_returns else None,
                plan.translator.outer_vars,
                launch_meta_for(plan, self.host_region_snapshot))
