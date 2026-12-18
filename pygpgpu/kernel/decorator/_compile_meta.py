"""The launch metadata one compilation hands to the launch phases.

The dictionary is large but each entry is a fact about the generated kernel(s): parameter
order, per-phase extents and slots, return sites, print records, exception sites and the
OptiX program when the body was lowered to a raygen. Keeping its assembly here leaves
``_compile_kernels`` to the compilation itself (and below the 500-line ceiling).
"""
from __future__ import annotations

from typing import Dict, Set, Tuple

import numpy as np


# The numpy dtype a shared-buffer element travels as on Metal. It maps from the same
# translator spellings the byte-size table reads, so one `local_buffers` record serves
# both the launch (an element count and a dtype) and the byte size.
_LOCAL_DTYPES:Dict[str, np.dtype] = {
    "bool": np.dtype(np.bool_), "char": np.dtype(np.int8),
    "uchar": np.dtype(np.uint8), "short": np.dtype(np.int16),
    "ushort": np.dtype(np.uint16), "int": np.dtype(np.int32),
    "uint": np.dtype(np.uint32), "long": np.dtype(np.int64),
    "ulong": np.dtype(np.uint64), "float": np.dtype(np.float32),
    "double": np.dtype(np.float64),
}


def _local_dtype_for(ctype:str)->np.dtype:
    """The numpy dtype one shared-buffer element of `ctype` travels as on Metal."""
    return _LOCAL_DTYPES.get(ctype, np.dtype(np.float32))


def _random_sources_of(stage:object)->Tuple[str, ...]:
    """The host generators one translation unit drew from."""
    return tuple(sorted(getattr(stage, "random_sources", None) or ()))


def _merged_random_sources(translator:object, device_cache:Dict[str, object])->Tuple[str, ...]:
    """Every generator named by this kernel, its passes and the helpers it reaches.

    The launch's seed comes from these generators' states (see kernel/random.py), so a
    helper drawing from `np.random` must contribute that source even when the kernel body
    itself only called `random.random()`.
    """
    sources:Set[str] = set(_random_sources_of(translator))
    for stage in getattr(translator, "phase_translators", ()):
        sources.update(_random_sources_of(stage))
    for entry in device_cache.values():
        sources.update(entry.get("random_sources") or ())
    return tuple(sorted(sources))


def _merged_raise_sites(translator:object)->list:
    """Every raise site of this kernel, in the order the device ids will index them.

    A single-loop body has one translator; a body split into phases has one per phase, and
    the phases run in order -- each phase's kernel numbers its own sites from zero, so the
    ids have to be rebased onto the merged list for the host's lookup to land on the site
    that actually raised.
    """
    merged:list = []
    phase_translators = getattr(translator, "phase_translators", None) or []
    translators = phase_translators if phase_translators else [translator]
    for each in translators:
        sites = getattr(each, "raise_sites", None) or []
        if not sites:
            continue
        base = len(merged)
        for site in sites:
            entry = dict(site)
            entry["local_id"] = int(entry.get("id", 0))
            entry["id"] = base + entry["local_id"]
            merged.append(entry)
    return merged


def launch_meta_for(plan:object, host_region_snapshot:Dict[str, object])->Dict[str, object]:
    """The metadata dictionary the compiled entry publishes to the launch phases."""
    return {
        "param_names": {position: plan.name for position, (plan.name, plan._) in enumerate(plan.translator.params)},
        # Every kernel this body produced, in launch order: one per magic loop.
        "carried": list(plan.translator.carried_scalars),
        # Each carried slot's element type: the host allocates and reads the
        # slot at this width (`total = 0.0` is a float slot, and an int32 host
        # buffer under a `float*` parameter truncated every answer).
        "carried_types": {plan.name: plan.t for plan.name, plan.t in
                          ((plan.parameter_name, parameter_t[1])
                           for plan.parameter_name, parameter_t in plan.translator.params
                           if plan.parameter_name in plan.translator.carried_scalars
                           and isinstance(parameter_t, tuple)
                           and len(parameter_t) > 1)},
        "gap_names": list(plan.translator.gap_names),
        # `len(<the dispatch's iterator>)` compiled at translation: the extent the
        # host computes from the call's own values when the loop's domain is not a
        # single parameter (`range(x.shape[0] - 1)`, `range(0, n, 2)`).
        "count_code": plan.count_code,
        # The extra parameters each phase declares beyond the shared prefix: a gap
        # value belongs to the pass that reads it (see _translate_phase_kernels).
        "phase_carried": (plan.phase_carried if plan.phase_carried else
                          [list(plan.phase.carried_scalars)
                           for plan.phase in plan.translator.phase_translators]),
        # The statements between two passes: the host runs region i between
        # launch i and launch i+1 (see _run_host_region).
        "phase_gaps": getattr(plan.translator, "phase_gaps", []),
        # Each phase's parameters in order, so the launch aligns values to the
        # signature (a phase may declare a carried name the first kernel does not).
        "phase_param_names": (plan.phase_param_names if plan.phase_param_names else
                              [list(dict(plan.phase.params))
                               for plan.phase in plan.translator.phase_translators]),
        # Whether each phase's kernel declares the return claim/site words. A
        # single-phase body has one kernel (the main translator's) and no entry
        # here: the launch then treats it as claiming, which its signature says.
        "phase_claims": (plan.phase_claims if plan.phase_claims else
                         [bool(plan.phase._claims_on_device)
                          for plan.phase in plan.translator.phase_translators]),
        # Whether the main kernel declares the claim/site words. The fast path
        # launches that kernel with the argument list built once up front, so this
        # has to describe the *first* kernel: a phase of a multi-loop body is one
        # kernel of its own, while a single-loop body's only kernel is the main
        # translator's (see render_return_params).
        "main_claims": (bool(plan.translator.phase_translators[0]._claims_on_device)
                        if plan.translator.phase_translators
                        else bool(plan.translator._claims_on_device)),
        # Whether each kernel declares Metal's spin-barrier counter, and the
        # 64-bit atomic lock, and which shared buffers it expects. These are
        # per-kernel facts: `parameter_declarations` reads them off the
        # translator that renders *that* signature, so a multi-pass body's
        # second pass may declare none while the first declares both. The
        # single-phase fast path reads element 0 of each list.
        "has_barrier": ([bool(getattr(stage, "has_barrier", False))
                         for stage in plan.translator.phase_translators]
                        if plan.translator.phase_translators
                        else bool(getattr(plan.translator, "has_barrier", False))),
        "has_atomic64": ([bool(getattr(stage, "has_atomic64", False))
                          for stage in plan.translator.phase_translators]
                         if plan.translator.phase_translators
                         else bool(getattr(plan.translator, "has_atomic64", False))),
        # print()'s output records: whether each kernel writes them, and the
        # leaf-format table and record stride the host renderer reads. The
        # formats are per phase for the same reason the flags above are -- each
        # pass's switch numbers its own leaves from 0.
        "has_print": ([bool(getattr(stage, "has_print", False))
                       for stage in plan.translator.phase_translators]
                      if plan.translator.phase_translators
                      else bool(getattr(plan.translator, "has_print", False))),
        "print_leaves": (plan.phase_print_leaves
                         if plan.translator.phase_translators
                         else list(plan.translator.print_leaf_formats)),
        "print_stride": (plan.phase_print_stride
                         if plan.translator.phase_translators
                         else int(getattr(plan.translator, "print_stride", 1))),
        # Whether each kernel draws random numbers: such a kernel declares the
        # launch seed as its last parameter, and the launch appends the seed value
        # in that position (see render.random_seed_parameter and _build_phase_args).
        "uses_random": ([bool(getattr(stage, "uses_random", False))
                         for stage in plan.translator.phase_translators]
                        if plan.translator.phase_translators
                        else bool(getattr(plan.translator, "uses_random", False))),
        # The host generators whose states seed this launch's stream: the
        # kernel body, its passes and any device helper that draws.
        "random_sources": _merged_random_sources(
            plan.translator, plan.device_cache),
        "local_element_counts": (plan.phase_local_counts
                                 if plan.translator.phase_translators
                                 else list(plan.local_element_counts)),
        "local_dtypes": (plan.phase_local_dtypes
                         if plan.translator.phase_translators
                         else list(plan.local_dtypes)),
        # Every raise the generated code contains, in source order. Its index (plus
        # one) is the id the device writes into the exception slot, and the host
        # rebuilds the class, message and line from this table after the launch.
        "raise_sites": _merged_raise_sites(plan.translator),
        # The statements after the last magic loop, for a body split into passes:
        # `body_tail` above belongs to a single-loop body, whose translation never
        # enters _translate_phase_kernels. The last phase's own tail is the one the
        # host runs after the final launch.
        "phase_tail": (list(plan.translator.phase_translators[-1].body_tail)
                       if plan.translator.phase_translators else []),
        # The receiver-struct members whose values are loop extents, in the
        # order the -3 markers appear in work_size_dims (see _invoke's -3 branch).
        "work_size_members": list(getattr(plan.shapes_owner, "work_size_members", [])),
        # The statements after the last magic loop of a single-phase body: the host
        # runs them once, after the launch (see _run_host_region).
        "body_tail": getattr(plan.translator, "body_tail", []),
        "kernels": plan.kernels,
        # Whether the generated unit recurses natively: the launch raises the
        # per-thread stack limit before launching (see _raise_stack_for_recursion).
        "recursive": plan.recursive,
        # The trailing extent arguments each phase kernel needs, by phase.
        "kernel_shapes": plan.extra_shapes,
        "kernel_created": plan.phase_created,
        # Every created name any phase declares, so the host knows which objects
        # the launch has to supply (a returned creation below the loop included).
        "kernel_created_all": sorted({plan.name
                                      for names in plan.phase_created for plan.name in names}),
        # The plain values a host-region statement bound, in the device-parameter
        # order they were appended (a `w = len(label)` above the loop, an
        # arbitrary-precision number the kernel receives as a scalar), and the
        # values themselves for the launch to hand over.
        "host_values": list(plan.translator.host_scalars),
        "host_region_values": {plan.name: plan.value for plan.name, plan.value
                               in host_region_snapshot.items()
                               if plan.name in plan.translator.host_scalars},
        "subscript_indices": dict(plan.translator.subscript_indices),
        # name -> the widest *store* subscript, kept apart from the reads: a
        # partial store is python's broadcast and is legal, so only the
        # too-many direction is checked for it (see _check_shape_indices).
        "subscript_store_indices": dict(plan.translator.subscript_store_indices),
        # name -> the line of its widest subscript, and the offset that turns a
        # parsed-copy line into the user's own: the launch blames that statement,
        # not the loop, when a subscript names more indices than the rank.
        "subscript_lines": dict(plan.translator.subscript_lines),
        "subscript_columns": dict(plan.translator.subscript_columns),
        # name -> the subscript as the user wrote it, so the frame stand-in can
        # re-run that expression and let CPython draw its own caret.
        "subscript_texts": dict(plan.translator.subscript_texts),
        # The arrays a local was sliced from (`part = a[lo:hi]`): a slice is one
        # pointer at an offset, which is only the same thing as python's view when
        # the array has one dimension. Checked at launch, where the rank is known.
        "sliced_arrays": list(plan.translator.sliced_arrays),
        "source_first_line": int(getattr(plan.translator, "first_line", 1) or 1),
        "loop_line": int(getattr(plan.translator, "magic_loop_line", 0) or 0),
        # How many index names the magic loop unpacks: the launch checks it against
        # the number of dimensions its iteration domain actually has.
        "loop_names": len(plan.translator.work_item_indices),
        # The array behind a `np.ndindex(arr.shape)` domain (index into the device
        # parameter list, or -1), whose rank the loop must name one index per.
        "whole_shape_index": plan.param_index.get(plan.translator.nd_whole_shape_param, -1),
        # path -> st_mtime_ns of every generated file this entry was built from
        # (see _source_files_changed, which answers "did a file change on disk").
        "source_mtimes": dict(plan.source_mtimes),
        # The OptiX raygen lowering, when the body traced through a scene and OptiX was
        # usable at compile time. The launch path prefers it and falls back to the CUDA
        # `__global__` kernel for an argument shape the raygen cannot bind.
        "optix_enabled": bool(getattr(plan, "optix_enabled", False)),
        "optix_source": getattr(plan, "optix_source", None),
        "optix_source_dir": getattr(plan, "optix_source_dir", ""),
        "optix_declarations": list(getattr(plan, "optix_declarations", None) or []),
        "optix_pointer_flags": dict(getattr(plan, "optix_pointer_flags", None) or {}),
        "optix_phase_sources": list(getattr(plan, "optix_phase_sources", None) or []),
        "optix_phase_declarations": [
            list(entry) for entry in (getattr(plan, "optix_phase_declarations", None) or [])],
        "optix_phase_pointer_flags": list(
            getattr(plan, "optix_phase_pointer_flags", None) or []),
        "optix_callables": list(getattr(plan, "optix_callables", None) or []),
        "optix_scene_count": int(getattr(plan, "optix_scene_count", 1) or 1),
        "optix_prim_scene_classes": list(
            getattr(plan, "optix_prim_scene_classes", None) or []),
        "optix_reason": getattr(plan, "optix_reason", ""),
    }
