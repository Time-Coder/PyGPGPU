from __future__ import annotations
import hashlib
from typing import (Dict, List, Optional, Set, Tuple)
from ..structs import dtype_for as structs_dtype_for
from .notation import (
    IMAGE,
    WORK_GROUP_VALUES,
    _CUDA_TYPE_NAMES,
    device_name,
)
from .predicates import (
    is_image,
    is_ptr,
)
from .hls_render import _HlsRenderMixin, hls_scalar_type


class _RenderMixin(_HlsRenderMixin):
    # The Metal render flags, class-level defaults so a translator that never
    # touched a barrier or a 64-bit atomic answers False without init work (see
    # `metal_codegen.barrier` and `atomics._emit_metal_cas_loop` for what each
    # one adds to the generated signature).
    has_barrier:bool = False
    has_atomic64:bool = False



    def _needs_prologue_parameters(self)->bool:
        """Whether this device function must receive Metal's work-item parameters.

        On OpenCL and CUDA the index builtins are *device intrinsics* -- `get_global_id`
        and `threadIdx` are symbols the runtime provides to every function. Metal has no
        such intrinsic: the prelude defines those names as macros over attribute-decorated
        **kernel parameters**, which exist only in the entry point's own scope.

        A helper that calls one therefore expands to a reference to a parameter it does
        not have. The generated MSL compiles into `'_mtl_thread_position' was not
        declared in this scope`, which names a name the user never wrote. Passing the six
        parameters down is what makes the helper legal, and it is only needed on Metal.
        """
        # `uses_global_id` is the translator's existing record of "the body names a
        # work-item index"; it is set where the index builtins are emitted.
        return self._metal_syntax and bool(self.uses_global_id)


    def _prologue_parameter_declarations(self)->List[str]:
        """`uint3 _mtl_thread_position [[thread_position_in_grid]]`, one per axis."""
        from ..metal_codegen import prologue_parameters
        return prologue_parameters()


    def _prologue_parameter_arguments(self)->List[str]:
        """The names a call site forwards for the six prologue parameters."""
        from ..metal_codegen import PROLOGUE_PARAMETERS
        return [name for _t, name, _a in PROLOGUE_PARAMETERS]


    def render_device(self, c_name:str,
                      shape_params:Optional[List[Tuple[str, int]]]=None,
                      callable_entry:bool=False)->str:
        """Render a device function.

        ``shape_params`` are the (array, dimension) extents this helper indexes. They travel
        as extra int parameters, because a pointer carries no extents and the helper's
        multi-dimensional subscripting needs them.

        ``callable_entry`` emits an ``extern "C" __device__`` OptiX continuation callable
        entry (the program-group entry name is the caller's ``c_name``).
        """
        params:List[str] = []
        outer_names:Set[str] = set(self.outer_vars) | set(self.host_values) | set(self.host_scalars)
        for name, t in self.params:
            if name in outer_names:
                continue
            if self._metal_syntax and name.startswith("_rt_handle_"):
                params.append(f"primitive_acceleration_structure {device_name(name)}")
                continue
            if is_ptr(t):
                # Every structure parameter is a pointer, and one whose members the body
                # never writes is `const` -- the same rule the kernel signature follows.
                from .. import structs as _structs_module  # noqa: PLC0415

                is_struct:bool = (_structs_module.dtype_for(t[1]) is not None
                                  if isinstance(t[1], str) else False)
                const:str = ("const " if is_struct and name not in self.member_writes
                             else "")
                # A structure pointer names the address space it lives in (K-22). The kernel
                # signature spells it (`__global` on OpenCL, `device` on Metal, nothing on
                # CUDA), but a device FUNCTION's parameters defaulted to OpenCL C's
                # `__private`, while the argument a caller passes is the kernel's own
                # `__global` pointer: `obj.method(x[i])` on an object ARGUMENT then failed on
                # AMD's OpenCL ("passing 'const __global T *__private' to parameter of type
                # 'const __private T *'"). NVIDIA's runtime accepted the mismatch, so only one
                # device refused. A structure VALUE the caller built in its own body is the
                # exception -- it IS `__private`, and claiming `__global` for it refuses the
                # call the other way ("changes address space of pointer"), so the call site
                # names those parameters (see `call_defaults._assemble_call_arguments`).
                space:str = ("" if name in self.private_pointer_params
                             else self._buffer_qualifier())
                params.append(f"{const}{space}{self._device_type(t[1])}* {device_name(name)}")
            elif isinstance(t, str) and structs_dtype_for(t) is not None:
                # A structure value that reached a device parameter by value (a helper's
                # receiver before the pointer rule, or a caller's own spelling) travels as
                # a pointer too: one spelling for every structure.
                const = ("const " if name not in self.member_writes else "")
                params.append(f"{const}{self._device_type(t)}* {device_name(name)}")
            elif isinstance(t, tuple) and t and t[0] in WORK_GROUP_VALUES:
                # A work-group buffer handed to a helper -- a per-group slice or a
                # block-local array. It is a *pointer* into the group's own storage, in the
                # space that storage lives in -- Metal spells that `threadgroup`, OpenCL
                # `__local`, and CUDA/HIP need no qualifier. Rendering the tuple itself would
                # print the internal type marker into the C source, which no compiler
                # accepts.
                space:str = ""
                if self._metal_syntax:
                    space = "threadgroup "
                elif self._opencl_syntax:
                    space = "__local "
                element:str = self._device_type(t[1])
                params.append(f"{space}{element}* {device_name(name)}")
            elif isinstance(t, tuple) and len(t) == 3 and t[0] == IMAGE:
                # An image parameter reaching a helper. It is the backend's own image
                # type -- `__read_only image2d_t` on OpenCL, a texture/surface object on
                # CUDA -- so the same spelling the kernel signature uses applies here.
                # Falling through would print the internal marker (`('image', 4,
                # 'float')`) into the C source, which no compiler accepts.
                params.append(f"{self._image_param_type(name, t)} {device_name(name)}")
            else:
                params.append(f"{self._device_type(t)} {device_name(name)}")
        # A structure in the signature needs its typedef emitted too, and this helper's own
        # `private_structs` is what the caller collects.
        from .. import structs

        for candidate in [t[1] if is_ptr(t) else t for _, t in self.params]:
            dtype:object = structs.dtype_for(candidate) if isinstance(candidate, str) else None
            if dtype is not None and dtype not in self.private_structs:
                self.private_structs.append(dtype)
        if isinstance(self.return_type, str):
            dtype = structs.dtype_for(self.return_type)
            if dtype is not None and dtype not in self.private_structs:
                self.private_structs.append(dtype)
        for array_name, dim in (shape_params or []):
            if dim >= 0:
                params.append(f"const int {self._shape_var(array_name, dim)}")
            else:
                # A negative dim is a sub-array extent (see _tail_var): the product of
                # the axes a partial store's index leaves, bound per launch.
                params.append(f"const int {self._tail_var(array_name, -dim - 2)}")
        # Outer-scope parameters come last, matching the call site (see _emit_device_call),
        # which forwards them after the helper's own arguments and shape extents.
        params.extend(self._outer_param_declarations(device=True))
        if self._needs_prologue_parameters():
            # Metal's work-item numbers are parameters, so a helper that reads one has to
            # receive them from its caller (see _needs_prologue_parameters).
            params.extend(self._prologue_parameter_declarations())
        # A tuple return's output parameters, after everything else (the call site
        # appends and passes them in the same order -- see _emit_device_call).
        for ordinal, element_t in enumerate(self.tuple_return_types or []):
            params.append(f"{self._device_type(element_t)}* _tuple_out{ordinal}")
        # The exception slot and stop flag, when this helper can raise. A raise writes them,
        # so the helper receives the kernel's own pointers from its caller -- a device
        # function cannot reach a kernel parameter any other way (the call site passes them
        # last; see _emit_device_call). The site ids themselves are already absolute: the
        # caller set `raise_site_base` before translating this helper.
        if self.has_raises:
            qualifier = self._buffer_qualifier()
            params.append(f"{qualifier}int* {self.EXCEPTION_SLOT}")
            params.append(f"{qualifier}int* {self.EXCEPTION_STOP}")
        # The random state a helper draws from: its caller's own stream, so a helper and
        # the body that calls it advance one sequence in source order. The call site passes
        # it last (see _emit_device_call), after the exception pointers.
        params.extend(self.random_state_parameter())
        ret:str = (self.return_type or "void")
        qualifier:str = ("extern \"C\" __device__ " if callable_entry
                         else self._device_qualifier())
        header:str = f"{qualifier}{self._device_type(ret)} {c_name}({', '.join(params)})"
        body:str = self._render_body()
        # No typedef block here: the caller emits every structure type once, ahead of all
        # the device functions (see PyKernel._compile). Repeating it per helper would define
        # the same struct twice, which C++ rejects.
        return f"{header}\n{{\n{body}\n}}"


    def _outer_param_declarations(self, device:bool=False)->List[str]:
        """C declarations for the parameters the host fills in at launch time.

        This covers both the outer-scope variables and the objects the kernel body
        creates: neither belongs to the python argument list, and both are appended to the
        device signature after everything the work size is derived from.
        """
        declarations:List[str] = []
        for name, outer in self.outer_vars.items():
            if is_ptr(outer["type"]):
                qualifier:str = "" if device else self._buffer_qualifier()
                declarations.append(f"{qualifier}{self._device_type(outer['type'][1])}* {name}")
            elif outer["writable"]:
                element:str = (self._return_param_type(outer["type"]) if device
                               else self._kernel_scalar_type(outer["type"]))
                qualifier = "" if device else self._buffer_qualifier()
                declarations.append(f"{qualifier}{element}* {name}")
            else:
                if not device:
                    self._hls_check_scalar(outer["type"], name)
                declarations.append(self._scalar_param(outer["type"], name))
        for name, entry in self.host_values.items():
            declarations.append(f"{self._host_value_declaration(name, entry, device)}")
        # The plain values a host-region statement bound: they are filled in at launch
        # time exactly like a creation, so they are declared with them. A scalar is a
        # plain parameter; an array the host built is a buffer, the same spelling a
        # creation of that shape gets.
        for name, t in self.host_scalars.items():
            if name in self.outer_vars:
                # The outer scope already declared it (an enclosing `nonlocal` slot): one
                # parameter, and it is the slot, not a second by-value copy.
                continue
            if is_ptr(t):
                qualifier = "" if device else self._buffer_qualifier()
                declarations.append(f"{qualifier}{self._device_type(t[1])}* {device_name(name)}")
            else:
                declarations.append(self._scalar_param(t, device_name(name)))
        return declarations


    def _host_value_declaration(self, name:str, entry:Dict[str, object], device:bool)->str:
        """The parameter declaration for one host-created object."""
        t:object = entry["type"]
        if is_ptr(t):
            qualifier:str = "" if device else self._buffer_qualifier()
            return f"{qualifier}{self._device_type(t[1])}* {device_name(name)}"
        return self._scalar_param(t, device_name(name))


    def _device_type(self, t:str)->str:
        """The backend's spelling of a scalar type name.

        The translator's internal names follow OpenCL (uchar, ushort, uint, ulong). CUDA
        C and HLS C++ do not define those four, so those paths write the full C form
        instead (HIP shares CUDA's generation). `half` has no spelling in the HLS
        dialect and is refused by name there, matching CUDA's fp16 refusal.

        `"blockid"` is the *marker* a local holding a group id carries (see
        `assign`), not a C type: the value is one component of a `blockIdx` read,
        whose type is `int`. Leaving the marker through to the generated text
        produced `blockid g = get_group_id(0);` -- an undeclared identifier.
        """
        if t == "blockid":
            return "int"
        if self._hls_syntax:
            return hls_scalar_type(t)
        if self._opencl_syntax:
            return t
        return _CUDA_TYPE_NAMES.get(t, t)


    def _kernel_scalar_type(self, t:object)->str:
        """A kernel parameter's C type.

        `bool` is not portable as a kernel parameter: OpenCL C refuses a `_Bool` kernel
        argument outright, and the CUDA/HIP argument binding has no bool entry. It travels
        as a byte instead, which every backend accepts; the device reads 0/1.
        """
        if t == "bool":
            return self._device_type("uchar")
        return self._device_type(t)


    def _scalar_param(self, t:object, name:str)->str:
        """One scalar kernel parameter, as its backend spells it.

        Metal is the odd one: an MSL kernel's plain by-value scalar is refused
        ("invalid type 'thread float' for input declaration"), because a scalar
        parameter without an address space lives in the `thread` space and kernel
        arguments must come from the device side. The MSL spelling is a
        `constant` reference -- the same parameter the scalar-in-`setBytes:`
        binding feeds, read-only to every work item.
        """
        if self._metal_syntax:
            return f"constant {self._kernel_scalar_type(t)}& {name}"
        return f"{self._kernel_scalar_type(t)} {name}"


    def parameter_declarations(self)->List[str]:
        """The kernel's parameter list, exactly as the generated signature spells it.

        Split out of `render_kernel` because the kernel's C name has to cover it: the name's
        hash is built from the *argument types* the caller passed, which do not include the
        extent parameters the translator derives, nor the outer-scope values, nor the shared
        buffers. A body whose derived signature changed therefore kept its old name, and the
        file then held two declarations of that name -- "more than one instance of overloaded
        function". Hashing the rendered list makes a changed signature a changed name.
        """
        # Outer-scope parameters are held in self.params so the host can index launch
        # arguments by name, but they are *declared* last: the host appends them after the
        # work-size/sampler/local-size arguments it derives (see PyKernel._invoke_inner).
        outer_names:Set[str] = set(self.outer_vars) | set(self.host_values) | set(self.host_scalars)
        params:List[str] = []
        for name, t in self.params:
            if name in outer_names:
                continue
            if self._metal_syntax and name.startswith("_rt_handle_"):
                params.append(f"primitive_acceleration_structure {device_name(name)}")
                continue
            if is_ptr(t):
                # A structure parameter is a pointer, and one the body never writes is
                # `const`: it says the member reads are all the callee does, which is the
                # information a reader of the generated source needs.
                from .. import structs as _structs_module  # noqa: PLC0415

                is_struct:bool = (_structs_module.dtype_for(t[1]) is not None
                                  if isinstance(t[1], str) else False)
                const:str = ("const " if is_struct and name not in self.member_writes
                             else "")
                qualifier = self._buffer_qualifier()
                params.append(
                    f"{qualifier}{const}{self._kernel_scalar_type(t[1])}* {device_name(name)}")
            elif is_image(t):
                params.append(f"{self._image_param_type(name, t)} {device_name(name)}")
            else:
                self._hls_check_scalar(t, name)
                params.append(self._scalar_param(t, device_name(name)))
        for array_name, dim in self.shapes_used:
            if dim >= 0:
                params.append(self._scalar_param("int", self._shape_var(array_name, dim)))
            else:
                # A negative dim is a sub-array extent (see _tail_var): the product of
                # the axes a partial store's index leaves, bound per launch.
                params.append(self._scalar_param("int", self._tail_var(array_name, -dim - 2)))
        # OpenCL sampling takes the sampler as a kernel argument; one per sampled
        # image, right after that image. The host binds a matching sampler per image,
        # so the Python-visible signature stays (image) only. Metal mirrors it: the
        # `sampler __sampler_for_X` parameter is bound with an MTLSamplerState built
        # from the Image's filter and address, and its pixel-coordinate convention
        # (`normalizedCoordinates=NO`) is what keeps the generated float2
        # coordinates texel-space.
        if self.backend == "opencl":
            for image_name in sorted(self.required_image_samplers):
                params.append(f"const sampler_t {self._sampler_name(image_name)}")
        elif self.backend == "metal":
            for image_name in sorted(self.required_image_samplers):
                params.append(f"sampler {self._sampler_name(image_name)}")
        for lc_name, lc_type, _ in self.local_buffers:
            if self._metal_syntax:
                # MSL spells the work-group address space `threadgroup`, and a
                # `threadgroup` buffer is a kernel parameter there too -- except
                # on the macOS 27.2 driver, where every threadgroup-memory read
                # that sits after a barrier answers 0 (see `metal_codegen.barrier`).
                # A shared buffer therefore travels as a **device** slice per
                # group: the launch allocates `groups * total` elements and the
                # body indexes its own group's slice, which is exactly what the
                # `buf[blockIdx][j]` spelling already means. The extra parameters
                # the barrier's spin needs ride along at the end.
                params.append(f"device {self._device_type(lc_type)}* {lc_name}")
            elif self._opencl_syntax:
                params.append(f"__local {self._device_type(lc_type)}* {lc_name}")

        # Outer-scope parameters after everything the launch derives the work size from,
        # matching the order the host appends them in (see PyKernel._invoke_inner).
        params.extend(self._outer_param_declarations(device=False))

        # Metal's spin barrier (see `metal_codegen.barrier` for why the plain fence is
        # not emitted there) arrives through a device counter the launch allocates per
        # group. One `atomic_uint` slot per threadgroup: the launch binds a buffer of
        # `threadgroup_count * 4` bytes and the device resets nothing -- the counter is
        # zero-initialized and every launch claim gets a fresh zeroed buffer. Declared
        # after the outer parameters, so the host appends the counter LAST (see
        # `_build_phase_args`'s metal branch, which appends it in the same position).
        if self._metal_syntax and self.has_barrier:
            params.append("device atomic_uint* _barrier_counter")

        # Return slots come last, after every parameter the work size and samplers derive
        # from, so appending them at launch time cannot disturb those positions.
        params.extend(self.render_return_params())

        # The exception slot and its stop flag, when the body raises: the same "appended
        # after everything the work size derives from" contract the return slots follow, so
        # the host appends these two buffers in the same order (see render_exception_params).
        params.extend(self.render_exception_params())

        # A Metal kernel whose atomics ride a 64-bit element (see
        # `atomics._emit_metal_cas_loop`) reads and writes that slot under a spin
        # lock, and the lock word is a kernel parameter like the slot itself: one
        # `atomic_uint` per slot element, zeroed by the launch, appended after
        # every parameter the host binds (the same trailing contract the counter
        # above follows).
        if self._metal_syntax and self.has_atomic64:
            params.append("device atomic_uint* _atomic_lock")

        # print()'s output records (see print_emit._emit_print_records): the head
        # counter the device allocates from, the record buffer, and the stride its
        # offset multiply uses -- one scalar, because a kernel's stride is the max
        # over its print sites and is known only once every site has been
        # translated. Declared after the lock and before the seed, the same
        # trailing contract the two buffers above follow; the host appends the
        # three values in the same order (see _build_phase_args).
        if self._metal_syntax and self.has_print:
            params.append("device atomic_uint* _print_head")
            params.append("device uint* _print_buf")
            params.append("uint _print_stride")

        # The launch seed a drawing kernel receives. Declared after every parameter the
        # work size derives from, and before Metal's prologue parameters, because the host
        # appends it last (see _build_phase_args) and never binds the prologue ones.
        params.extend(self.random_seed_parameter())

        # Metal's work-item numbers arrive as attribute-decorated parameters, not as
        # `get_global_id()` calls (see kernel/metal_codegen.py). They are declared after
        # every parameter the host binds, because the host never binds them: the dispatch
        # fills the attributes in. The names are the ones the prelude's macros expand
        # onto, so a body keeps its OpenCL spelling.
        if self._metal_syntax:
            from ..metal_codegen import prologue_parameters
            params.extend(prologue_parameters())

        self._hls_trailing_params(params)
        return params


    def signature_digest(self)->str:
        """A digest of what this kernel's device signature declares.

        The C name appends it, so a body whose derived parameters changed is a different
        name -- and the generated file then holds one declaration instead of two that
        collide.
        """
        return hashlib.md5(";".join(self.parameter_declarations()).encode("utf-8")).hexdigest()[:8]


    def render_optix_raygen_body(self, binding_lines:List[str])->str:
        """The work item's body as the inside of ``__raygen__main()``.

        The kernel's own parameter list can not be a function signature here -- a raygen
        takes no arguments and reads ``__constant__ Params params`` instead -- so the
        binding lines spell each parameter as a local read from its ``Params`` field.
        Binding lines precede the body (and its hoisted declarations), so a user variable
        that happens to be called ``params`` never shadows the global in the binding.
        """
        body_lines:List[str] = []
        body_lines.extend(self.random_entry_lines())
        body_lines.extend(self.lines)
        body_lines.append("")
        body:str = self._render_body(body_lines)
        prefix:str = "\n".join(f"    {line}" for line in binding_lines)
        return f"{prefix}\n{body}" if body else prefix

    def render_kernel(self, c_name:str)->str:
        if self._hls_syntax:
            return self._render_hls_kernel(c_name)
        params:List[str] = self.parameter_declarations()

        if self._metal_syntax:
            from ..metal_codegen import kernel_prefix
            prefix:str = kernel_prefix() + " "   # "kernel void ", the return type included
        else:
            prefix = "__kernel " if self._opencl_syntax else "__global__ "
        # Metal's prefix carries the return type (`kernel void`); every other backend
        # spells the qualifier alone, so the `void` is appended only for them.
        return_type:str = "" if self._metal_syntax else "void "
        header:str = f"{prefix}{return_type}{c_name}({', '.join(params)})"
        body_lines:List[str] = []
        if self.backend == "cuda":
            for lc_name, lc_type, lc_count in self.local_buffers:
                # `_device_type` because CUDA C has no `uint`: the shared array has to be
                # declared in the backend's spelling, not the translator's internal one.
                # One indent level, like a body statement: these lines are the kernel's
                # first declarations, not part of the signature.
                body_lines.append(
                    f"    __shared__ {self._device_type(lc_type)} {lc_name}[{lc_count}];")
        # The per-work-item random state, when the body (or a helper it reaches) draws: a
        # declaration and its seeding, ahead of the body so a helper later in it can take
        # the state's address.
        body_lines.extend(self.random_entry_lines())
        body_lines.extend(self.lines)
        # A blank line between the shared-memory declarations and the body reads as a
        # separate preamble; the renderer collapses and trims whatever follows.
        body_lines.append("")
        body:str = self._render_body(body_lines)
        # The structure types are emitted once by the caller, ahead of the whole source (see
        # PyKernel._compile): a helper may need them too, and two copies of the same struct
        # is an error in C++.
        # The body already ends with the separator rule applied: two braces that close a
        # block and its parent sit together, with no blank line between them.
        return f"{header}\n{{\n{body}\n}}"


    def render_kernels(self, c_name:str)->List[Tuple[str, str]]:
        """Every kernel this translation produces, as (name, rendered source).

        A body with one magic loop renders one kernel. A body with several renders one per
        phase, each named after the phase so the host can launch them in order; they share
        the source, so a phase's helpers and typedefs are emitted once alongside the first.
        """
        if not self.phase_translators:
            return [(c_name, self.render_kernel(c_name))]
        rendered:List[Tuple[str, str]] = []
        for index, phase in enumerate(self.phase_translators):
            phase_name:str = f"{c_name}_p{index}"
            rendered.append((phase_name, phase.render_kernel(phase_name)))
        return rendered
