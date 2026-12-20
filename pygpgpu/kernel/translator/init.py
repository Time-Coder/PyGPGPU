# The constructor of the translator: the state every translation starts from.
from __future__ import annotations

import ast
import copy
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from .param_kinds import _refuse_parameter_kinds
from .tail_recursion_setup import convert_tail_recursion
from .notation import DeviceType, HostValueEntry, OuterVarEntry, ReturnLayoutEntry, ReturnPosition, Translated
from .source_text import parse_kernel_body, _source_first_line, _trimmed_source

if TYPE_CHECKING:
    from . import FunctionTranslator



class _InitMixin:

    def __init__(self, func:Callable, param_types:List[object], backend:str,
                     resolve_global:Callable[[str], Any], device_cache:Dict[object, object],
                     is_kernel:bool=False, self_param:str="",
                     self_attr_types:Optional[Dict[str, object]]=None,
                     self_owner:Optional[type]=None, launch_backend:Optional[str]=None,
                     host_creation_values:Optional[Dict[str, object]]=None,
                     host_executed_lines:Optional[List[int]]=None,
                     host_region_values:Optional[Dict[str, object]]=None,
                     self_struct_members:Optional[Dict[str, str]]=None,
                     self_struct_type:object=None,
                     struct_arg_classes:Optional[Dict[str, type]]=None,
                     receiver_as_argument:bool=False,
                     type_map:Optional[Dict[str, str]]=None,
                     argument_values:Optional[List[object]]=None,
                     object_array_members:Optional[Dict[str, List[Tuple[str, str]]]]=None,
                     object_scene_members:Optional[Dict[str, str]]=None,
                     argument_names:Optional[List[str]]=None,
                     class_constants:Optional[Dict[str, object]]=None,
                     leading_skips:int=0,
                     private_pointer_params:Optional[Set[str]]=None,
                     optix:bool=False,
                     optix_scene_names:Optional[List[str]]=None,
                     optix_callable_entries:Optional[List[str]]=None,
                     optix_callable_slots:Optional[Dict[object, int]]=None,
                     rt_prim_manifests:Optional[Dict[str, object]]=None,
                     rt_prim_definitions:Optional[List[str]]=None,
                     rt_prim_cache:Optional[Dict[object, object]]=None,
                     rt_prim_structs:Optional[List[object]]=None,
                     prim_hit_return:bool=False,
                     prim_intersect_func:Optional[Callable]=None,
                     rt_prim_intersect_callback:Optional[tuple]=None):
            # `@kernel(domain="x")` names the parameter whose shape declares the iteration
            # domain. The flattened scene names (when a Scene argument became four arrays)
            # have to travel to a phase translator too, or its positional parameters pair
            # with the wrong types (`origins` receiving the scene's `uint` index buffer).
            self.argument_names:Optional[List[str]] = (
                list(argument_names) if argument_names else None)
            self.func:Callable = func
            self.filename:str = getattr(getattr(func, "__code__", None), "co_filename", "<kernel>")
            self.backend:str = backend
            # The backend the kernel is actually launched on. hip reuses cuda code generation, so
            # backend is "cuda" for a hip kernel; decisions that depend on the runtime rather than
            # on the generated syntax (for example whether device printf is safe) must use this.
            self.launch_backend:str = (launch_backend or backend)
            # The code-generation shape, as opposed to the runtime: "opencl" and "metal" share
            # the C-family emission (kernels, pointers into buffers, atomics, the same vector
            # types), so every site that asks "is this the OpenCL-looking syntax" tests this
            # rather than the backend name -- and a site that needs Metal's own spelling tests
            # `metal_syntax`. Two properties rather than a name comparison keep the two
            # questions apart: "does this backend spell a kernel `__kernel void`" is not the
            # same question as "is this backend Metal's attributes".
            self._opencl_syntax:bool = backend in ("opencl", "metal")
            self._metal_syntax:bool = backend == "metal"
            # HLS C++ (the FPGA backend): plain C++14, so it shares CUDA's scalar spellings
            # and helper calls rather than OpenCL C's; no address-space qualifiers, no
            # built-in work-item intrinsics, and a kernel is a plain C++ function whose
            # body loops over the work items itself.
            self._hls_syntax:bool = backend == "fpga"
            self._c_syntax:bool = backend in ("cuda", "hip")
            # True while translating the raygen program of a kernel that calls trace: the
            # work item comes from OptiX's launch index and trace/ trace_any emit optixTrace.
            self._optix_syntax:bool = bool(optix)
            # The flattened scene parameter names in launch order, so the OptiX raygen
            # can pick the matching handle local and SBT offset for each trace call.
            self._optix_scene_names:List[str] = list(optix_scene_names or ())
            # A helper that receives an rt.Scene gets hidden per-scene device arguments;
            # this maps its Python scene name to the hidden handle argument's C name.
            self._optix_scene_handle_params:Dict[str, str] = {}
            # Map of a scene name to the raygen local carrying its custom-primitive GAS
            # handle (native OptiX custom primitives).
            self._optix_scene_custom_handles:Dict[str, str] = {}
            # Original scene parameter names the body can hand to helpers (flattened
            # to four arrays in the device signature).
            self._scene_parameter_aliases:Set[str] = set()
            # The shared callable registry for this OptiX translation: every promoted
            # monomorphized helper has one stable SBT slot and entry name.
            self._optix_callable_entries:List[str] = (
                optix_callable_entries if optix_callable_entries is not None else [])
            self._optix_callable_slots:Dict[object, int] = (
                optix_callable_slots if optix_callable_slots is not None
                else {})
            self._optix_calls_callable:bool = False
            # Ray-tracing custom primitive compile state: the per-scene manifests the launch
            # flattened, and shared callback definition/cache/struct lists passed through
            # helpers, phases and the second OptiX translation.
            self.rt_prim_manifests:Dict[str, object] = dict(rt_prim_manifests or {})
            self.rt_prim_definitions:List[str] = (
                rt_prim_definitions if rt_prim_definitions is not None else [])
            # OptiX-only native program pieces (IS/CH programs for custom primitives)
            # emitted after the Params block; never part of the CUDA fallback header.
            self.optix_prim_programs:List[str] = []
            self.optix_prim_scene_classes:Dict[str, int] = {}
            self._rt_prim_cache:Dict[object, object] = (
                rt_prim_cache if rt_prim_cache is not None else {})
            self.rt_prim_structs:List[object] = (
                rt_prim_structs if rt_prim_structs is not None else [])
            # True while translating a custom primitive's ``intersect`` callback: `return
            # None` lowers to the zero PrimHit record and the callback returns PrimHit.
            self._rt_prim_hit_return:bool = bool(prim_hit_return)
            self._rt_prim_intersect_func:Optional[Callable] = prim_intersect_func
            self._rt_prim_intersect_callback:Optional[tuple] = rt_prim_intersect_callback
            self.uses_trace:bool = False
            self.uses_barrier:bool = False
            self.resolve_global:Callable[[str], Any] = resolve_global
            self.device_cache:Dict[object, object] = device_cache
            self.is_kernel:bool = is_kernel
            # The parameter NAMES whose pointer is a local of the CALLER's -- a structure value
            # the call passed by address -- rather than a kernel argument's `__global` buffer.
            # OpenCL C defaults a function parameter's pointer to `__private`, and a callee that
            # claimed `__global` for one of these then refused the call ("changes address space
            # of pointer"); a callee that claimed nothing refused the `__global` argument
            # (`obj.method(x[i])`, K-22). The call site knows which is which and passes the set.
            self.private_pointer_params:Set[str] = set(private_pointer_params or ())
            # The argument types the kernel was specialized for; kept so a phase translator can
            # be built with the same signature (see _translate_phase_kernels).
            self.param_types:List[object] = list(param_types)
            # Kernels launched from this kernel's device code (`inner[(n,)](args)`). Each entry is
            # one rendered `__global__` function, emitted ahead of the outer kernel because C
            # requires a callee before its caller.
            self.nested_kernels:List[str] = []
            # callee -> the name its definition was given, so two launches share one definition.
            self.nested_seen:Dict[Callable, str] = {}
            # Device helpers a nested kernel needs, emitted once for the whole source.
            self.nested_helpers:List[str] = []
            # Device helpers this kernel's own body needs, emitted once for the whole source.
            # A built-in that a backend spells with a helper (the round-toward-zero forms, which
            # HIP has no intrinsic for) contributes one of these; C requires the definition
            # before the kernel that calls it.
            self.device_helpers:List[str] = []
            # Set when this function's body reads a work-item index (`get_global_id`, or a
            # `blockIdx`/`threadIdx` name that resolves to one). Metal needs it to decide
            # whether a helper has to receive the six prologue parameters; every other
            # backend ignores the flag (see `_needs_prologue_parameters`).
            self._uses_index_builtins:bool = False
            # One entry per magic loop when a body has several; each becomes its own kernel.
            self.phases:List[List[ast.stmt]] = []
            # Locals initialized above the magic loop and written inside it: one location for the
            # whole launch, carried as a one-element buffer (see _bind_carried_scalars).
            self.carried_scalars:List[str] = []
            # Names a statement between two magic loops computed on the host: each travels to the
            # pass that reads it as its own parameter (see _translate_phase_kernels).
            self.gap_names:List[str] = []
            # The statements of the gap that follows this phase's loop (set by
            # _translate_phase_kernels before the body is visited).
            self.phase_gap:List[ast.stmt] = []
            # The statements after the last magic loop of a single-phase body: host code, run
            # once after the launch (see _translate_magic_loop and PyKernel._run_host_region).
            self.body_tail:List[ast.stmt] = []
            # The whole-body carried set the main translator computed, so a phase that writes
            # one of these names keeps the shared slot (see _bind_carried_scalars).
            self.phase_carried_hint:List[str] = []
            # By-value arguments the body returns, promoted to pointers so the return reuses the
            # parameter instead of allocating a slot for a copy (see _promote_returned_parameters).
            self.promoted_parameters:Set[str] = set()
            # The promoted parameters a return site lands in, so no slot is allocated for them.
            self.promoted_returns:Set[str] = set()
            # Local names that are only another name for an array (`src = a`). The device reads
            # the same pointer, so the alias asks for its target's extents (see _shape_var).
            self._array_pointer_sources:Dict[str, str] = {}
            # A local bound to a slice (`part = a[lo:hi]`) keeps the length here: it is a
            # pointer into the same buffer plus an offset, and `part.shape[0]` answers this.
            self._array_slice_extents:Dict[str, str] = {}
            # The array parameters a local was sliced from (`part = a[lo:hi]`). A slice is a
            # pointer at an offset, which matches python's view only on a 1-D array, so the
            # launch checks the rank of each of these (see PyKernel._compile's sliced_arrays).
            self.sliced_arrays:List[str] = []
            # `enumerate([1.0, 2.0, ...])`: a literal list is a compile-time table, so its
            # elements are recorded here and the dispatch reads them (see the enumerate branch).
            self._enumerate_constants:List[float] = []
            # A name bound to a literal list that a loop enumerates (`weights = [1.0, 2.0]`):
            # the loop reads the elements themselves, so the binding is not device code.
            self._constant_list_names:Set[str] = set()
            self._constant_lists:Dict[str, List[float]] = {}
            self.phase_translators:List["FunctionTranslator"] = []
            self.self_param:str = self_param
            self.self_attr_types:Dict[str, object] = dict(self_attr_types or {})
            # The class the translated method belongs to, for deciding whether `self.name`
            # is a data attribute, an instance method, or a staticmethod. None for the
            # decoration-time body scan, where the class does not exist yet.
            self.self_owner:Optional[type] = self_owner
            # The class each STRUCTURE argument was actually built from. One dtype can stand
            # for several classes -- two classes with one layout share it -- so the dtype alone
            # cannot say whose method `p.total` is. The launch knows: the caller handed over an
            # instance, and its type is recorded here under the parameter's name.
            self.struct_arg_classes:Dict[str, type] = dict(struct_arg_classes or {})
            # An object ARGUMENT's ndarray members, keyed by the parameter the object
            # arrived as: parameter name -> [(member, device type)] -- the member left
            # the synthesized structure and travels as its own parameter named
            # `_<param>_<member>`, which is what every `item.arr` read in the body
            # binds to (see _visit_attribute's object-array branch).
            self.object_array_members:Dict[str, List[Tuple[str, str]]] = dict(
                object_array_members or {})
            self.object_scene_members:Dict[str, str] = dict(object_scene_members or {})
            # A cross-class classmethod call's `cls.<attr>` reads: the callee's cls is
            # a class no caller value represents, so its scalar attributes travel as
            # compile-time constants keyed by the attribute name (see
            # class_constant_values). Empty for every other shape -- a same-class
            # classmethod's cls is the caller's own receiver, which travels as one.
            self.class_constants:Dict[str, object] = dict(class_constants or {})
            # The receiver travels as one structure: member name -> the attribute it holds.
            # A member read of `self.<attr>` becomes a field read of the struct parameter, and
            # an ndarray attribute stays a separate `_self_<attr>` argument (the read/write
            # analysis and the shape plumbing need it apart).
            self.self_struct_members:Dict[str, str] = dict(self_struct_members or {})
            self.self_struct_type:object = self_struct_type
            # True when this function's receiver is its own first positional parameter
            # (`def at(self, t)` called as `ray.at(t)`), rather than a field-carrying struct
            # the caller packs separately (see _emit_device_call).
            self.receiver_as_argument:bool = receiver_as_argument
            # Objects the host already built for statements above the magic loop, keyed by the
            # name the body assigns them to (see _host_created_assignment). This dict is the
            # launch's own creation builder (`_host_created_values`), NOT the wider region
            # discovery: a creation the body names binds as a parameter only when the launch
            # can build it, or the shape check dies on the short argument list (K-16).
            self.host_creation_values:Dict[str, object] = dict(host_creation_values or {})
            # The values every *host region* bound, created or not, keyed the same way, and the
            # line numbers of the statements the interpreter actually ran. A statement in that
            # set is host work -- it runs once, on the host, before the launch -- so the device
            # must not run it too (see _host_statement_lines and _bind_host_statement). Wider
            # than the creation dict: the host statements' own bindings read it.
            self.host_region_values:Dict[str, object] = dict(
                host_region_values if host_region_values is not None
                else (host_creation_values or {}))
            # The caller's actual arguments, in positional order, so a compile-time fact the
            # body needs can read the *value* a parameter carries this launch. Only
            # `local_array_per_group`'s shape reads it today: a shared buffer's size is baked into
            # the generated source, so it specializes the kernel the way a type does, and
            # the value is part of the signature digest that hashes the C name.
            self.argument_values:List[object] = list(argument_values or [])
            # The plain values a host-region statement bound, by name -> device type (see
            # _bind_host_statement). They are parameters like any other, but they are not
            # *creations*, so the launch must not treat them as objects.
            self.host_scalars:Dict[str, DeviceType] = {}
            self.host_statement_lines:Set[int] = set(host_executed_lines or [])
            # The width a python `int`/`float` travels as (device type names, already resolved).
            # Every type query the translator makes on a *host* value -- a creation above the
            # loop, a constant it lifts -- goes through it, so a kernel and the objects it builds
            # agree on the width.
            self.type_map:Dict[str, str] = dict(type_map or {})

            try:
                # The dedented copy starts at the decorator line, so remember where that was in
                # the user's file: error line numbers are reported against the file, not the copy.
                self.first_line:int = _source_first_line(func)
                self.source_text:str = _trimmed_source(func)
                # A translator *owns* its tree: a multi-pass body hands each of its phases a
                # slice by assigning `phase.tree.body`, and a phase translator parses the same
                # text as the main one. `_parse_kernel_source` answers a cached tree, so the
                # copy is what keeps one phase's transplant from rewriting the main
                # translator's body (and every later phase's). It is paid once per compile,
                # not once per launch.
                tree:ast.Module = copy.deepcopy(parse_kernel_body(func))
                if not (tree.body and isinstance(tree.body[0], ast.FunctionDef)):
                    raise SyntaxError("decorated object must be a plain function") from None
                self.tree:ast.FunctionDef = tree.body[0]
            except SyntaxError as e:
                raise SyntaxError(f"cannot parse function source: {e}") from None
            if not is_kernel:
                # A self-recursive helper's tail calls become a loop before the walk:
                # the subject, and its refusals, live in tail_recursion_setup.py.
                convert_tail_recursion(self)

            self.params:List[Translated] = []
            self.shapes_used:List[Tuple[str, int]] = []
            # Structure parameters whose members the body assigns: a parameter in this set is
            # emitted without `const` (see render_kernel / render_device).
            self.member_writes:Set[str] = set()
            self.gid_param:Optional[str] = None
            self.work_size_dims:List[Tuple[str, int]] = []
            self.work_size_members:List[str] = []
            # The compiled `len(<iterator>)` of a dispatch whose extent the host has to
            # compute from the call's own values (`range(x.shape[0] - 1)`, `range(0, n, 2)`);
            # None when the extent is a parameter or a literal (see `-5` in the launch).
            self.dispatch_count_code:Optional[object] = None
            # One (array, dimension) source per dimension of the ndindex magic loop, in the
            # order the loop unpacks them (see _ndindex_extents). None for the other forms.
            self._nd_loop_extents:Optional[List[Tuple[str, int]]] = None
            # The array named by np.ndindex(arr.shape), whose rank is the loop's unpacking.
            self._nd_shape_holder:str = ""
            # name -> how many indices the body subscripts that array with (see
            # _record_subscript_indices); checked against the real shape at launch.
            self.subscript_indices:Dict[str, int] = {}
            # name -> how many indices a *store* subscripts that array with, kept apart
            # from the reads: a partial store is python's broadcast (the tail parameter
            # carries the sub-array's extent), while a partial read stays refused.
            self.subscript_store_indices:Dict[str, int] = {}
            # name -> the line of the widest such subscript, so the launch can blame that
            # statement rather than the loop when the count exceeds the array's rank.
            self.subscript_lines:Dict[str, int] = {}
            # name -> the column that subscript starts at, so the caret lands on the indexed
            # expression (`a[i, i]`), the way numpy's own IndexError points at it.
            self.subscript_columns:Dict[str, int] = {}
            # name -> the subscript as the user wrote it (`image[i, j, 2]`). The launch hands
            # it to the frame stand-in, which re-runs that very expression against an array of
            # the wrong rank so CPython draws its own caret instead of a synthetic one.
            self.subscript_texts:Dict[str, str] = {}
            # The magic loop's index variables, in unpack order. A subscript formed from
            # exactly these names addresses a different element per work item, which is what
            # makes a plain read-modify-write safe (see _augassign_is_race_free).
            self.work_item_indices:List[str] = []
            # Structure dtypes a private array created in the body mentions: their typedefs
            # have to be emitted even though they are not parameters.
            self.private_structs:List[object] = []
            # Dtypes synthesized from a plain class the body constructs (`ray = Ray(...)` on a
            # class that is not a ctypes.Structure). Their members are what the body reads, so a
            # construction may hand over more than that and the unread arguments are dropped --
            # a declared structure, whose layout is fixed, still refuses them.
            self.plain_class_dtypes:Set[np.dtype] = set()
            # Generated quaternion device functions, keyed by (name, body) so one definition is
            # emitted however many call sites ask for it.
            self.quaternion_helpers:Dict[str, str] = {}
            # The quaternion blocks a generated source needs, as the `QUAT_NEED_*` macro names. One
            # header serves both widths; only the blocks in use have to be compiled.
            self.quaternion_needs:Set[str] = set()
            # The complex blocks this source needs, as the `COMPLEX_NEED_*` macro names -- the
            # same contract as the quaternion widths: one header, and only the widths in use are
            # compiled (a `double` block does not compile where fp64 is absent).
            self.complex_needs:Set[str] = set()
            # Set when the body reads or writes a complex value at all, which is what decides
            # whether the generated source includes the complex header.
            self.uses_complex:bool = False
            # The headers a registered device-side library function asked for: what the registry
            # spells for them (a path, or a full `#include` line). The compile step turns them
            # into the include lines the generated source carries.
            self.device_library_headers:List[str] = []
            # The array whose whole shape a `np.ndindex(arr.shape)` loop iterates, when that is
            # how the domain was spelled: the launch checks its rank against the loop's names.
            self.nd_whole_shape_param:str = ""
            # The array whose shape declares the iteration domain, recorded from
            # `@kernel(domain=...)`; this is the gid-style counterpart of a magic loop's implied
            # domain. The rank comes from that array's runtime shape (a pointer type carries no
            # rank), so PyKernel expands it at call time.
            self.declared_work_arrays:List[str] = []
            # Set when the body calls gpu.get_global_id()/... , i.e. it dispatches on the launch
            # index and therefore needs an iteration domain from somewhere.
            self.uses_global_id:bool = False
            # Set once a magic loop is detected: it fixes the iteration domain, so a
            # `@kernel(domain=...)` declaration would be redundant.
            self.magic_loop_present:bool = False
            # The line of that loop (in the parsed copy's numbering), so a launch-time rank
            # check can blame the `for` statement instead of the whole kernel.
            self.magic_loop_line:int = 0
            # Image parameters that an OpenCL kernel samples. Each one needs a sampler
            # constant emitted next to the kernel, and the host side builds one sampler
            # per image, so this set drives that generation.
            self.required_image_samplers:Set[str] = set()
            # Image parameters a CUDA kernel stores into: those need a surface handle,
            # which is a separate device object from the texture.
            self.required_image_surfaces:Set[str] = set()
            self.atomic_targets:Set[str] = set()
            self._tmp_counter:int = 0
            # print() on Metal: the record table and stride the host renderer reads.
            self.has_print:bool = False
            self.print_leaf_formats:List[str] = []
            self.print_stride:int = 1
            self.local_buffers:List[Tuple[str, str, int]] = []
            self.return_type:Optional[object] = None
            # A device helper's `return a, b` (see _visit_return): the element types, in
            # order. The call site appends one `T*` output parameter per element and passes
            # the destinations it unpacks into; the helper stores through them.
            self.tuple_return_types:Optional[List[object]] = None
            # The element types read for the tuple call currently being unpacked (see
            # _tuple_call_element_count, which stashes them for _emit_tuple_call_unpack).
            self._pending_tuple_types:Optional[List[object]] = None
            # (line index, name, initial type) for every local declaration `_visit_assign`
            # emitted, so the renderer can rewrite one whose variable a later assignment
            # widened (float -> double; see _define).
            self._declaration_sites:List[Tuple[int, str, str]] = []
            # Locals whose declaration moves to the top of the function because their first
            # assignment is inside a branch or loop; python scopes a name to the whole
            # function, so a read after the block needs the declaration there.
            self._hoisted_declarations:List[Tuple[str, str, str]] = []
            self._hoisted_names:Set[str] = set()
            # A local bound to an array extent above the magic loop (`rows: int =
            # out.shape[0]`): the name resolves to (array, dim), which is what an
            # `np.ndindex(rows, ...)` bound needs to become the launch's extent parameter.
            self._shape_aliases:Dict[str, Tuple[str, int]] = {}
            # An ndenumerate index held as one name (`for index, v in ...`): the name stands
            # for the coordinate tuple, and a constant-ordinal subscript reads the
            # decomposition the head emitted (python's order, slowest first).
            self._ndenumerate_index_names:Dict[str, List[str]] = {}
            # Kernel return values. A kernel runs once per work item, so it cannot have a C
            # return value; every returned position becomes a device parameter instead (a
            # one-element buffer for a value, the array parameter's own name for an array) and
            # the first work item to reach a `return` claims the whole result.
            #
            # return_layout: one entry per value slot ({"ctype", "type"}), shared by every
            #   return site whose value has that C type.
            # return_sites: per `return` statement, its positions as the translator saw them.
            # _site_slot_map: per site, (position ordinal, slot index) pairs it writes.
            self.return_layout:List[ReturnLayoutEntry] = []
            self.return_sites:List[List[ReturnPosition]] = []
            self._site_slot_map:Dict[int, List[Tuple[int, int]]] = {}
            # True when statements currently being visited run once per work item after the
            # magic loop (see _visit_region and _visit_kernel_return).
            self.after_magic_loop:bool = False
            # True when statements currently being visited are inside (or after) the magic
            # loop, where building data would happen once per work item (see _visit_assign).
            self.creation_below_loop:bool = False
            # The conditions of the enclosing `if` blocks, innermost last. A store to a
            # launch-wide location is safe when a guard decides the same way for every work
            # item (`if i == 0:`); see `_store_is_guarded`.
            self._guard_conditions:List[ast.expr] = []
            # True while the statements being visited are the magic loop's own body -- one
            # execution per work item, as opposed to `after_magic_loop`, which means after the
            # dispatch. A shared store is racy in the first case and refused (see
            # `_named_outer_target`), and the two flags are deliberately separate because a
            # statement inside the loop is not "after" it.
            self.in_work_item_body:bool = False
            # True when any site returns a value; then the kernel needs the claim and site
            # parameters even if some other site is a bare `return`.
            self.has_returns:bool = False
            # True when a `return` actually reaches the generated device code. A body whose only
            # return sits after the magic loop hands its value back through the host tail (see
            # PyKernel._run_host_region), so it never claims, and the claim/site words it would
            # otherwise declare are two wasted uploads and two never-read parameters.
            self._claims_on_device:bool = False
            # The raises this kernel contains, in source order. Each entry is
            # {"class": <name>, "message": <literal or None>, "line": <user line>}, and its
            # index in this list is the id the device writes into the exception slot. A
            # device launch reports one status word and cannot carry a python object, so the
            # *data* of the failure travels instead and the host rebuilds the exception from
            # this table -- type, message and line all come back.
            self.raise_sites:List[Dict[str, object]] = []
            # Set when a call site inside the unit was admitted to native recursion:
            # the generated code calls itself (or a cycle partner) as a plain device
            # function, so the launch provides a per-thread stack (see
            # _compile_kernels's stack raise and PyKernel recursion_depth_hint).
            self.uses_native_recursion:bool = False
            # True when a raise reached the generated code, so the render adds the exception
            # slot and the host reads it after the launch.
            self.has_raises:bool = False
            # The line indexes where a raise left its exit statement, patched to the right
            # `return` once this unit's return type is known (see patch_raise_exits).
            self._raise_exit_lines:List[int] = []
            # How many real C loops enclose the statement being visited. Only a nested serial
            # `for`/`while` that is emitted as a loop counts: the magic loop itself does not,
            # because it becomes the work-item dispatch rather than a loop in the generated
            # source (see _visit_work_item_body). `break` and `continue` are meaningful only
            # while this is non-zero, which is what decides how they are translated.
            self.loop_depth:int = 0
            # Outer-scope variables: a name the body uses that is neither a parameter nor a
            # local becomes a device parameter instead (see _bind_outer_variables). Each entry
            # records how the host reaches the name ("closure" through a cell, "global" through
            # func.__globals__), its device type, and whether the body declares it writable
            # (`nonlocal`/`global`) -- which decides between `T* name` + `*name` and a plain `T`.
            self.outer_vars:Dict[str, OuterVarEntry] = {}
            # Values the host creates for the kernel: an assignment above the magic loop whose
            # right-hand side only builds data (np.zeros, np.full, ...) is executed by the
            # interpreter, not translated, and the object travels as a parameter (see
            # _host_created_assignment).
            self.host_values:Dict[str, HostValueEntry] = {}
            self.return_type:Optional[object] = None
            self.lines:List[str] = []
            self._indent:int = 1
            self.scopes:List[Dict[str, DeviceType]] = []

            args:List[ast.arg] = self.tree.args.args
            if leading_skips:
                # Parameters the caller does not and cannot supply: a descriptor's `__get__`
                # is declared `(self, instance, owner=None)`, and only the instance has a
                # device value -- the descriptor object and its owner class are host objects.
                # The skipped names are simply absent from the scope, so a body that reads one
                # is refused by name (see `_emit_descriptor_read`).
                args = args[leading_skips:]
            _refuse_parameter_kinds(self.tree.args)
            # Default values are accepted: a kernel argument is always supplied by the
            # caller, so a default is a convenience for reading the signature rather than
            # something the device code has to represent.
            from .init_binding import bind_parameter_scope  # noqa: PLC0415

            bind_parameter_scope(self, args, param_types, argument_names)
