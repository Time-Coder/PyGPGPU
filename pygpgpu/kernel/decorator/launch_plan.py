"""The state one launch shares between its phases.

A namespace with a *declared vocabulary*, not a class with declared fields: the phases
bind about two hundred names between them, and a typed field for each would be a second
place to keep in step with the code that writes it. The vocabulary below is the
declared set, collected mechanically from the phase modules -- a phase that adds a name
adds it here, and the launch tests are the oracle that catches one it missed (an
omission raises the first time the launch reaches it, which is the point).

The contract has two halves:

- a declared name that has not been set yet reads as `None`, exactly as before -- a
  phase may read a value the phase before it did not produce, and the reading is
  explicit about what it expects;
- a name OUTSIDE the vocabulary raises `AttributeError`, on a read and on a write. That
  is the typo protection the plain namespace lacked: a typo'd read used to answer
  `None`, a typo'd write silently created the attribute, and no static checker could
  see either, because every access went through the namespace hooks.
"""


class LaunchPlan:
    """The state one launch carries from phase to phase."""

    #: The names the phases may set and read. A few entries may name attributes of a
    #: *shadowed* local (a loop variable the phases happen to call ``plan``) rather than
    #: of this object; an extra entry costs nothing, a missing one is the crash the
    #: launch tests catch, so the list errs on the side of complete.
    _VOCABULARY = frozenset((
        "_metal_print_records", "_metal_shared_buffers", "active_kernels",
        "arg_types", "args",
        "argument", "argument_names", "argument_values", "array_attrs",
        "backend", "base", "blocks", "bound_async",
        "bound_kernel", "built", "c_name", "cache_key",
        "callee_includes", "carried_names", "carried_slots", "carried_types", "codegen_backend",
        "complex_lines", "complex_need", "complex_needs", "created",
        "created_all", "created_objects", "creation_values", "ctype_sizes",
        "default_device", "deferred_arrays", "deferred_name", "deferred_value",
        "deferred_view", "device_cache", "device_key", "device_max_group",
        "device_max_items", "device_obj", "device_prefix", "dtype",
        "entries", "entry", "exception_state", "executed_lines",
        "extent", "extents_list", "extra_shapes", "field_dtype",
        "field_type", "file", "first_names", "foreign_digest",
        "foreign_digests", "foreign_entries", "foreign_header", "foreign_includes",
        "foreign_pieces", "foreign_prototypes", "foreign_source_file", "full",
        "future", "gap_names", "gap_namespaces", "gap_slots", "global_size",
        "has_atomic64", "has_barrier", "helper_include", "helper_pieces",
        "helpers_path", "holder", "host_executed", "host_region_snapshot",
        "host_region_values", "host_scalar_names", "host_value", "host_value_name", "host_value_names", "host_values_now",
        "image_samplers", "include_lines", "index", "is_magic_body",
        "kernel", "kernel_created", "kernel_obj", "kernel_shapes",
        "kernel_source_file", "kernels", "launch", "launch_args",
        "launch_meta", "library_header_lines", "library_includes", "linked",
        "local_dtype_for", "local_dtypes", "local_element_counts", "local_sizes",
        "loop_extents", "loop_names", "main_claims", "member_complex_needs",
        "member_index", "member_name", "member_quaternion_needs", "member_value",
        "mtime_path", "name", "needed", "object_array_members", "object_scene_members",
        "object_array_names", "object_binding", "ordered_entries", "ordered_foreign",
        "outer_object", "outer_state", "outer_vars", "outer_writable",
        "own_count", "own_entries", "own_header", "own_path",
        "count_code",
        "owner", "packed_value", "param_index", "parameter_name",
        "phase_geometry", "phase_names", "zero_work",
        "flat_items", "supplied_items",
        "parameter_names", "parameter_slots", "path", "phase",
        "phase_carried", "phase_claims", "phase_created", "phase_created_names",
        "phase_geometry", "phase_has_atomic64", "phase_has_barrier", "phase_has_print", "phase_index",
        "phase_kernel", "phase_launch_args", "phase_launch_values", "phase_local_counts",
        "phase_local_dtypes", "phase_names",
        "phase_param_names", "phase_shapes", "phase_translator", "pi",
        "pieces", "position", "prefix_names", "print_drain", "print_info", "print_name",
        "print_leaves", "print_stride",
        "prototype_lines",
        "quat_need", "quaternion_needs", "raise_sites", "random_double",
        "random_drawn", "random_lines", "random_seed", "random_sources",
        "random_used", "random_widths", "rank", "receiver",
        "receiver_as_value", "receiver_name", "receiver_values", "receiver_write_back",
        "record", "recursive", "region_globals", "region_locals",
        "region_values", "region_writable", "regions", "rendered",
        "result", "return_state", "returns", "rewrite_plan", "rt_prim_manifests",
        "optix_prim_programs", "optix_prim_scene_classes",
        "rt_prim_type_map", "scene_arguments", "scene_pending",
        "runtime_values", "self_attr_names", "self_attr_types", "self_attrs",
        "self_param", "self_struct", "self_struct_members", "self_struct_type",
        "self_types", "self_values", "shape", "shape_index",
        "shape_sources", "shapes_owner", "sig", "size",
        "slot", "slot_info", "slot_name", "slot_t",
        "source", "source_digest", "source_mtimes", "source_path",
        "struct_arg_classes", "struct_attrs", "structure_entries", "structure_entry",
        "supplied", "t", "tail_result", "tail_statements",
        "tail_writable", "target_name", "total", "translator",
        "typedefs", "unpack", "unpackers", "uses_global_id",
        "uses_random", "value", "whole", "work_size_dims",
        "written", "written_parameters", "written_targets",
    ))

    #: The declared names, as a concrete set, seeded into every instance's `__dict__` with
    #: `None` -- so an unset declared name reads `None` through ordinary dictionary lookup,
    #: with no `__getattr__` call on the read path. The values themselves are replaced by
    #: `__setattr__` below, which is what still turns a typo'd binding into an error.
    _UNSET = dict.fromkeys(_VOCABULARY)

    def __init__(self) -> None:
        # `dict.__setitem__` on the instance's own dict: the phases write about two hundred
        # names per launch, and routing each write through a python-level `__setattr__` was
        # one of the largest fixed costs a steady-state launch paid (measured at ~50 us).
        # The declared-names check still runs once per *new* attribute, because the set is
        # already present for every declared name -- `__setattr__` only fires for a name
        # whose lookup misses, which is exactly a name the phases did not declare.
        self.__dict__.update(self._UNSET)

    def __getattr__(self, name: str) -> object:
        # Reached only for a name the instance does not hold: a dunder probe by the copy
        # machinery, or a typo. Declared names are all seeded (see `_UNSET`), so an unset
        # declared read never lands here.
        raise AttributeError(
            f"LaunchPlan has no attribute {name!r}: the phases' vocabulary is "
            f"launch_plan.LaunchPlan._VOCABULARY -- add the name there if a phase "
            f"now sets it")

    def __setattr__(self, name: str, value: object) -> None:
        # A name outside the vocabulary (and not a dunder) raises here, at the binding
        # site, instead of silently creating state -- the typo protection the plain
        # namespace lacked. A declared name is already in the dict, so assignment through
        # `object.__setattr__` never reaches this hook... except that python calls the hook
        # for every assignment; the check below is therefore kept to one frozenset lookup
        # on the hot path and a string test only for a miss.
        if name not in self._VOCABULARY:
            if name.startswith("__"):
                object.__setattr__(self, name, value)
                return
            raise AttributeError(
                f"LaunchPlan has no attribute {name!r}: the phases' vocabulary is "
                f"launch_plan.LaunchPlan._VOCABULARY -- add the name there if a phase "
                f"now sets it")
        object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        return f"<LaunchPlan backend={getattr(self, 'backend', '')!r}>"


#: The answer the interpreter backend gives the first phase, so the facade knows the call
#: is already finished. A kernel that returns nothing answers None, so None cannot be the
#: signal.
ANSWERED = object()
