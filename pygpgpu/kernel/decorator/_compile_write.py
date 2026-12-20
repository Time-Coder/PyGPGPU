from __future__ import annotations
import os
from typing import (
    Dict,
    List,
    Optional,
    Set,
    Tuple,
)
import numpy as np
from .. import structs
from .. import source_paths
from .host_regions import (
    _called_modules,
)
from ..translator import _dependency_order


def _remember_module_source(func:object, backend:str)->None:
    """Keep the module's python text in the cache, for a process with no source on disk.

    Called on the way into a compilation, where the text has just been read. Failures are
    swallowed on purpose: the store is what a *later* frozen process needs, and a cache that
    cannot be written (a read-only install directory) must not fail the launch that is
    already running.
    """
    try:
        from ..source_paths import store_module_source  # noqa: PLC0415 (import cycle)
        import inspect  # noqa: PLC0415

        module = inspect.getmodule(func)
        module_name:str = getattr(module, "__name__", "") or getattr(func, "__module__", "") or ""
        if not module_name:
            return
        source_file:str = getattr(getattr(func, "__code__", None), "co_filename", "") or ""
        module_file:str = getattr(module, "__file__", "") or source_file
        with open(module_file, "r", encoding="utf-8") as handle:
            text:str = handle.read()
        store_module_source(source_file, backend, module_name, text)
    except Exception:
        return



class _CompileWriteMixin:

    def _write_source(self, plan:object, args:List[object], arg_types:List[object],
                    self_types:List[object], self_attrs:List[str],
                    owner:Optional[type], sig:str, backend:str, device_obj:object,
                    instance:object=None,
                    self_struct_members:Optional[Dict[str, str]]=None,
                    self_struct_type:object=None)->object:
        """The generated file: its header, its definitions, and the includes that
        reach the other modules.

        The generated device code is split the way the python code is (see
        source_paths): a kernel and every helper written in its own module go to that
        module's source file, and a helper from another module goes to that module's
        file and is reached with one `#include`.
        """
        # The generated device code is split the way the python code is (see source_paths):
        # a kernel and every helper written in its own module go to that module's source
        # file, and a helper from another module goes to that module's file and is reached
        # with one `#include`. One file per python module means one compilation unit per
        # module, so a callee from another module still has to be reachable -- which is what
        # the include does (the preprocessor expands it before the compiler runs).
        plan.kernel_source_file:str = getattr(self.raw_func.__code__, "co_filename", "") or ""
        # Remember this module's python text beside the device code it generates, so a later
        # *frozen* process -- which has the bytecode but no `.py` -- can still translate. This
        # process has just read that text (`inspect.getsource`), so the write costs one file
        # read; a module translated for the first time in a build produces a cache tree that
        # already carries what the packaged application will need.
        _remember_module_source(self.raw_func, backend)
        # What the generated file records so a later call can tell whether it still
        # describes this module's text. mtime alone is not reliable (`git checkout` restores
        # the old stamp), so the digest is what actually decides.
        #
        # The digest is taken from the *code object*, not from the `.py` file, because a
        # frozen application has no source on disk: `co_filename` is then a bare relative
        # name and reading it raises. The code object is available either way (PyInstaller
        # answers it from the PYZ archive), and its digest is byte-identical in both kinds
        # of process -- which is what lets a cache warmed at build time be found at run
        # time. See `source_paths.digest.code_digest`.
        plan.source_digest:str = source_paths.object_source_digest(self.raw_func)
        # Each FOREIGN file's freshness is decided by *its own* python module's digest,
        # computed per write below (one compilation can touch several). The kernel's digest
        # stamped on them instead restarted a foreign file whenever a kernel from another
        # module wrote it: the test module's shared `.cl` was wiped by three known-failure
        # repros in a row, each drop taking the helper definitions a third module's kept
        # kernel file still calls -- "unresolved extern function" for a definition that was
        # on disk minutes earlier.
        plan.foreign_digests:Dict[str, str] = {}
        # The rebuild recipe per generated file this compilation writes: path -> (header
        # pieces, definitions, python source, digest). A build that fails on one of the
        # files is answered by rebuilding that file from here before reporting -- the one
        # way to repair damage no digest can see (see _compile_kernels).
        plan.rewrite_plan:Dict[str, Tuple[List[str], List[str], str, str]] = {}

        def module_of(entry:Dict[str, object])->str:
            """The python file a device function came from, spelled as a cache path."""
            return source_paths.source_path(plan.kernel_source_file, entry.get("source_file", ""),
                                            backend)

        # Device helper functions are emitted in dependency order: C requires a callee to be
        # declared before its caller, and the cache is filled depth-first (a nested helper
        # is finished *after* the helper that calls it). Emit leaves first.
        plan.ordered_entries:List[Dict[str, object]] = _dependency_order(plan.device_cache)
        plan.own_entries:List[Dict[str, object]] = [
            entry for entry in plan.ordered_entries
            if module_of(entry) == module_of({"source_file": plan.kernel_source_file})]
        plan.foreign_entries:Dict[str, List[Dict[str, object]]] = {}
        for entry in plan.ordered_entries:
            plan.path:str = module_of(entry)
            if plan.path == module_of({"source_file": plan.kernel_source_file}):
                continue
            plan.foreign_entries.setdefault(plan.path, []).append(entry)

        # The *synthesized* device helpers -- the vector-operation family, the floor
        # helpers, a HIP round-toward-zero helper, the float atomic -- have no python
        # module that owns them, so they cannot live in a per-module file: two modules
        # whose device code both does `float3` arithmetic would each write their own
        # `vec_sub_float3_float3` definition, and a unit that includes both files reads
        # the same definition twice ("has already been defined"). They all go to one
        # shared header per cache (see source_paths.append_helpers), which every file
        # this compilation writes includes; the per-module copies are nothing.
        plan.helper_pieces:List[str] = []
        for helper_source in plan.translator.device_helpers:
            if helper_source not in plan.helper_pieces:
                plan.helper_pieces.append(helper_source)
        # A Metal body that called `barrier()` spins through the device counter the
        # generated signature declares (`_barrier_counter`); the helper that reads it
        # is injected here, once per source, beside the other synthesized helpers
        # (see `metal_codegen.barrier` for why the plain fence is not emitted).
        if getattr(plan.translator, "has_barrier", False):
            from ..metal_codegen import barrier_helpers
            for helper_source in barrier_helpers():
                if helper_source not in plan.helper_pieces:
                    plan.helper_pieces.append(helper_source)
        # A multi-phase body translates its work-item code on the phase translators, whose
        # own device functions (a floored `%`, a HIP round-toward-zero helper) live on the
        # phase's list -- the main one never visits a loop, so its own list is empty for
        # such a body. The same question answers for this file's *callee* entries: their
        # bodies may name a synthesized helper, and the definition travels with the entry
        # (see _emit_device_call).
        for phase in list(getattr(plan.translator, "phase_translators", ()) or ()):
            for helper_source in list(getattr(phase, "device_helpers", ()) or ()):
                if helper_source not in plan.helper_pieces:
                    plan.helper_pieces.append(helper_source)
        for entry in plan.device_cache.values():
            for helper_source in entry.get("device_helpers") or []:
                if helper_source not in plan.helper_pieces:
                    plan.helper_pieces.append(helper_source)

        # A nested launch needs the callee's own `__global__` function in this same source:
        # the launch statement names a device function, and C requires it before its caller.
        plan.device_prefix:List[str] = (list(plan.translator.nested_helpers)
                                   + list(plan.translator.nested_kernels))
        plan.device_prefix.extend(entry["code"] for entry in plan.own_entries)
        plan.device_prefix.extend(
            piece for piece in plan.translator.rt_prim_definitions
            if piece and piece not in plan.device_prefix)

        # One forward-declaration block per file this pass writes, each naming only the
        # callees that file's own definitions call (see compilation_prototypes). A
        # foreign definition calls helpers the kernel's own file defines later -- the
        # base-class helper an override reaches sits behind the include -- and C refuses
        # a call it has not seen declared, which is exactly the
        # `identifier "Base_scale_<hash>" is undefined` these blocks remove. The
        # synthesized helpers are declared too, although the shared header declares them
        # as well: a line that names one costs nothing and keeps the calls covered
        # whatever order a file's includes land in.

        plan.structure_entries:List[object] = list(plan.translator.structure_dtypes())
        for entry in list(getattr(plan.translator, "rt_prim_structs", ()) or ()):
            if (entry, None) not in plan.structure_entries:
                plan.structure_entries.append((entry, None))
        for phase in list(getattr(plan.translator, "phase_translators", ()) or ()):
            for entry in list(phase.structure_dtypes()):
                if entry not in plan.structure_entries:
                    plan.structure_entries.append(entry)
        for entry in plan.device_cache.values():
            for plan.dtype in entry.get("structs", ()):
                if (plan.dtype, None) not in plan.structure_entries:
                    plan.structure_entries.append((plan.dtype, None))
        # Every structure this compilation reaches is declared by the kernel's own file. A
        # helper in another module names its types too, and that module's file is reached
        # from here, so the declaration has to be in scope before the include is read --
        # putting it in the helper's own file instead made a cycle of includes and, when two
        # modules shared one structure, the same declaration twice in one file. The entries
        # are (dtype, extent) pairs (see infer_ctype's record-array branch); the renderer
        # spells the extent-qualified name for a pair and the bare name for a dtype.
        plan.typedefs:str = (structs.render_structures(plan.structure_entries, plan.translator.backend)
                        if plan.structure_entries else "")
        # A structure member whose type a fixed header declares needs that header even when
        # the body never operates on the value: `struct S { c64 z; };` names `c64`, so the
        # declaration has to be in scope. Walking the member dtypes here is what covers that
        # case -- the translator only records a width when an operation uses one.
        from .. import complex as complex_support  # noqa: PLC0415 (import cycle)
        from .. import quaternion as quaternion_support  # noqa: PLC0415 (import cycle)

        plan.member_quaternion_needs:Set[str] = set()
        plan.member_complex_needs:Set[str] = set()
        for plan.structure_entry in plan.structure_entries:
            plan.dtype:object = (plan.structure_entry[0]
                                 if isinstance(plan.structure_entry, tuple)
                                 else plan.structure_entry)
            plan.record:np.dtype = plan.dtype if isinstance(plan.dtype, np.dtype) else np.dtype(plan.dtype)
            for plan.name in plan.record.names or ():
                plan.field_dtype:np.dtype = np.dtype(plan.record.fields[plan.name][0])
                if plan.field_dtype.subdtype is not None:
                    plan.field_dtype = plan.field_dtype.subdtype[0]
                plan.quat_need:Optional[str] = quaternion_support.needs(plan.field_dtype)
                if plan.quat_need is not None:
                    plan.member_quaternion_needs.add(plan.quat_need)
                plan.complex_need:Optional[str] = complex_support.needs(plan.field_dtype)
                if plan.complex_need is not None:
                    plan.member_complex_needs.add(plan.complex_need)

        # Quaternion structures and their arithmetic both come from a fixed header, copied
        # into the cache's include folder beside the generated source. The source needs only
        # the enable macros for the widths in use, then one include -- no declaration of its
        # own, because the header spells the two type names in advance.
        plan.quaternion_needs:Set[str] = set(plan.translator.quaternion_needs)
        # A member declared by the fixed header needs it even when the body never
        # operates on the value (see the walk above).
        plan.quaternion_needs.update(plan.member_quaternion_needs)
        for entry in plan.device_cache.values():
            plan.quaternion_needs.update(entry.get("quaternion_needs") or ())
        # The HLS dialect header: the shared generated source spells the toolchain-specific
        # parts (the top function, the interface and pipeline directives) as macros, and the
        # toolchain's header defines them. It is installed under the cache's
        # include/<toolchain>/ folder; the include line is spelled per generated file below,
        # relative to that file's own directory.
        plan.dialect_header_path:str = ""
        if getattr(plan.translator, "_hls_syntax", False):
            from ...fpga.toolchains import DEFAULT_TOOLCHAIN, install_dialect_header

            plan.toolchain = getattr(device_obj, "current_toolchain", DEFAULT_TOOLCHAIN)
            plan.dialect_header_path = install_dialect_header(self._cache_dir(backend),
                                                              plan.toolchain)
        plan.include_lines:str = ""
        if plan.quaternion_needs:
            from .. import quaternion as quaternion_header

            plan.include_lines = quaternion_header.include_line(
                tuple(sorted(plan.quaternion_needs)), backend, self._cache_dir(backend))

        # Complex values work the same way, from their own fixed header: the two structures
        # and every operation on them are declared there, so a source that includes it says
        # nothing else about a complex number. A helper's blocks travel with its cache entry,
        # exactly as a helper's quaternion widths do.
        plan.complex_needs:Set[str] = set(plan.translator.complex_needs)
        plan.complex_needs.update(plan.member_complex_needs)
        # A multi-loop body's device code lives on its phase translators: the main one
        # never visits a loop, so its own needs are empty while the passes that compute
        # with complex values live on the phases. Their blocks have to travel too.
        for phase in getattr(plan.translator, "phase_translators", ()):
            plan.complex_needs.update(phase.complex_needs)
        for entry in plan.device_cache.values():
            plan.complex_needs.update(entry.get("complex_needs") or ())
        # A complex scalar in a signature still needs its record declared even when the
        # body never operates on it (the complex header owns `c64`/`c128`).
        declaration_texts:List[object] = list(getattr(plan, "optix_declarations", None)
                                              or plan.translator.parameter_declarations())
        declaration_texts.extend(entry.get("code", "") for entry in plan.device_cache.values())
        declaration_text = "\n".join(text for text in declaration_texts if isinstance(text, str))
        if "c64" in declaration_text:
            plan.complex_needs.add("COMPLEX_NEED_FLOAT")
        if "c128" in declaration_text:
            plan.complex_needs.add("COMPLEX_NEED_DOUBLE")
        if plan.complex_needs:
            from .. import complex as complex_header

            plan.complex_lines:str = complex_header.include_line(
                tuple(sorted(plan.complex_needs)), backend, self._cache_dir(backend))
            plan.include_lines = (f"{plan.include_lines}\n{plan.complex_lines}" if plan.include_lines
                             else plan.complex_lines)

        # The random header works the same way: one include, plus the macro that opens the
        # double block only when a double draw was emitted. A helper's draws travel with its
        # cache entry, and a multi-loop body's passes carry their own.
        plan.random_double:bool = bool(plan.translator.random_needs_double)
        for phase in getattr(plan.translator, "phase_translators", ()):
            plan.random_double = plan.random_double or bool(phase.random_needs_double)
        plan.random_used:bool = bool(plan.translator.uses_random)
        for phase in getattr(plan.translator, "phase_translators", ()):
            plan.random_used = plan.random_used or bool(phase.uses_random)
        for entry in plan.device_cache.values():
            plan.random_double = plan.random_double or bool(entry.get("random_needs_double"))
            plan.random_used = plan.random_used or bool(entry.get("needs_random"))
        if plan.random_used:
            from .. import random as random_header

            plan.random_widths:Tuple[str, ...] = (("double", ) if plan.random_double
                                                 else ("float", ))
            plan.random_lines:str = random_header.include_line(
                plan.random_widths, backend, self._cache_dir(backend))
            plan.include_lines = (f"{plan.include_lines}\n{plan.random_lines}" if plan.include_lines
                             else plan.random_lines)

        # A registered device-side library function may need headers the compilation does
        # not have yet. A header the user ships as a *path* is copied into the cache's
        # include folder and included by name; a header given as a full `#include` line
        # (a system header, say) is carried into the generated source verbatim.
        plan.library_header_lines:List[str] = []
        if plan.translator.device_library_headers:
            from ..device_library import include_lines_for

            plan.library_header_lines = include_lines_for(
                backend, plan.translator.device_library_headers, self._cache_dir(backend))
        if plan.library_header_lines:
            plan.library_includes:str = "\n".join(plan.library_header_lines)
            plan.include_lines = (f"{plan.include_lines}\n{plan.library_includes}" if plan.include_lines
                             else plan.library_includes)

        # Every top-level definition is separated by one blank line: helper from helper,
        # helper from kernel. A trailing blank on each piece makes the join produce exactly
        # one, and the final trim drops the one after the last definition.
        # One piece per rendered kernel: the merge identifies a definition by its first
        # signature line, so a multi-phase body joined into a single piece would replace
        # only the first phase's group and leave the file's later phases in place -- the
        # file then held those phases twice and the next compile refused them ("already
        # been defined").
        plan.pieces:List[str] = [piece.rstrip("\n") for piece in plan.device_prefix]
        plan.pieces.extend(source.rstrip("\n") for _, source in plan.rendered)

        # One forward-declaration block per file this pass writes, each naming only the
        # callees that file's own definitions call (see compilation_prototypes). A
        # foreign definition calls helpers the kernel's own file defines later -- the
        # base-class helper an override reaches sits behind the include -- and C refuses
        # a call it has not seen declared, which is exactly the
        # `identifier "Base_scale_<hash>" is undefined` these blocks remove. The
        # synthesized helpers are declared too, although the shared header declares them
        # as well: a line that names one costs nothing and keeps the calls covered
        # whatever order a file's includes land in. The kernel's file's block is built
        # from its own pieces -- the nested helpers, the own entries and the rendered
        # kernels -- so a body that calls a foreign module's device function names it
        # here, and a body that calls nothing across the boundary names nothing.
        plan.prototype_lines:List[str] = source_paths.compilation_prototypes(
            list(plan.device_cache.values()), plan.device_prefix + plan.helper_pieces,
            own_codes=[piece for piece in plan.pieces if piece])

        plan.own_path:str = module_of({"source_file": plan.kernel_source_file})
        # The synthesized helpers go to the shared header now, before any file below is
        # assembled: the include each file writes is spelled *relative to that file*
        # (`include/device_helpers.h` from the cache root, `../include/...` from a
        # subdirectory), which is what a quoted include resolves against.
        plan.helpers_path:str = ""
        plan.helper_include:str = ""
        if plan.helper_pieces:
            plan.helpers_path = source_paths.append_helpers(
                os.path.join(self._cache_dir(backend), source_paths.INCLUDE_FOLDER,
                             source_paths.HELPERS_HEADER_NAME),
                plan.helper_pieces)
            plan.helper_include = source_paths.include_line(plan.own_path,
                                                            plan.helpers_path)
        # The includes come first: a callee from another module is a declaration this file
        # needs before anything that calls it. The order is the order the callees were
        # emitted, so a foreign helper that itself includes another is already covered.
        # A structure declared by another module: that module's file holds the `struct`,
        # and this file includes it rather than repeating the declaration. A structure with
        # no python class behind it stays with the file that uses it.
        # The includes are ordered the same way the definitions are: a module whose code
        # calls another module's function has to be reached after that callee, because C
        # requires a function before its caller. The definitions are already in dependency
        # order, so the modules are taken in the order their first definition appears.
        plan.ordered_foreign:List[str] = []
        for entry in plan.ordered_entries:
            plan.path:str = module_of(entry)
            if plan.path in plan.foreign_entries and plan.path not in plan.ordered_foreign:
                plan.ordered_foreign.append(plan.path)
        plan.foreign_includes:List[str] = [
            source_paths.include_line(plan.own_path, plan.path) for plan.path in plan.ordered_foreign]
        # A generated file is a *header* plus a list of definitions. The header names every
        # structure the file's own code uses and includes every other module it reaches;
        # the definitions are appended one at a time, so a module with several kernels keeps
        # all of them in one file. The header comes first because C needs a type before the
        # function that names it, and a callee before its caller.
        plan.own_header:List[str] = []
        if plan.dialect_header_path:
            # The dialect header comes first: every generated definition below spells the
            # toolchain-specific parts as its macros, and the include is relative to this
            # file's own directory.
            plan.own_header.append(source_paths.include_line(plan.own_path,
                                                             plan.dialect_header_path))
        if backend == "metal":
            # Metal's prelude: the `#include <metal_stdlib>` and the macros that give the
            # shared body its OpenCL index spellings (see kernel/metal_codegen.py). It
            # precedes the typedefs because the macros are the first thing the kernel body
            # needs -- and it must be first in the *file*, before any declaration.
            from ..metal_codegen import prelude
            plan.own_header.append(prelude())
        if plan.include_lines:
            # The fixed headers come BEFORE the typedef block: a structure member can name
            # `quatf` or `c64`, and that declaration has to be in scope when the structure
            # is declared, not after it.
            plan.own_header.append(plan.include_lines)
        if plan.helper_include:
            # The shared helper definitions: declared by their own leading block, defined
            # once for the whole cache, included before anything that calls them.
            plan.own_header.append(plan.helper_include)
        if plan.typedefs:
            plan.own_header.append(plan.typedefs)
        if plan.prototype_lines:
            # The declarations precede the includes: a pasted definition calls functions
            # whose definitions sit behind it (in this file's own pieces), and C requires
            # the declaration first (see compilation_prototypes). The block names what
            # THIS file's own pieces call -- the whole unit's callees were the old shape.
            plan.own_header.append(source_paths.prototype_block(plan.prototype_lines))
        if plan.foreign_includes:
            plan.own_header.append("\n".join(plan.foreign_includes))

        plan.written:Dict[str, str] = {}
        for plan.path, plan.entries in plan.foreign_entries.items():
            # A foreign module's file declares no structures of its own. The kernel's file
            # carries the whole typedef block ahead of the includes that reach these files,
            # and each declaration is guarded by its structure name, so the type is declared
            # once no matter how many files are compiled from it. Repeating the block here
            # would put every declaration in every file, which is a cycle of includes and a
            # duplicate definition in the one file two modules share.
            plan.foreign_header:List[str] = []
            if plan.dialect_header_path:
                # Spelled from THIS file's directory, like the helper include below.
                plan.foreign_header.append(source_paths.include_line(
                    plan.path, plan.dialect_header_path))
            # This file's own declarations: what ITS entries call, spelled against the
            # whole compilation's callee set (a helper defined in the kernel's file sits
            # behind this file's include, and C refuses a call it has not seen declared).
            plan.foreign_prototypes:List[str] = source_paths.compilation_prototypes(
                list(plan.device_cache.values()), plan.device_prefix + plan.helper_pieces,
                own_codes=[entry["code"] for entry in plan.entries if entry["code"]])
            if plan.foreign_prototypes:
                plan.foreign_header.append(source_paths.prototype_block(plan.foreign_prototypes))
            if plan.include_lines:
                plan.foreign_header.append(plan.include_lines)
            if plan.helper_include:
                # Spelled from THIS file's directory, which is where its own include
                # resolves against (`../include/device_helpers.h` from a subdirectory).
                plan.foreign_header.append(
                    source_paths.include_line(plan.path, plan.helpers_path))
            # A foreign module may itself call into a third module: every structure is
            # declared by the top-level file, but a *function* it calls has to be reached
            # from its own file, and only by the files that call it.
            plan.callee_includes:List[str] = [
                source_paths.include_line(plan.path, other) for other in plan.ordered_foreign
                if other != plan.path and other in _called_modules(plan.path, plan.foreign_entries)]
            if plan.callee_includes:
                plan.foreign_header.append("\n".join(plan.callee_includes))
            plan.foreign_source_file:str = plan.entries[0].get("source_file", "") or ""
            plan.foreign_digest:str = plan.foreign_digests.get(plan.foreign_source_file)
            if plan.foreign_digest is None:
                # A foreign file's freshness is decided by the module that *owns* it, which
                # this loop only knows by file name: the entry recorded which python file
                # the helper was written in. `object_source_digest` prefers the module's code
                # object, so this resolves the file back to its module rather than reading
                # the `.py` -- a frozen application has no source to read.
                plan.foreign_digest = source_paths.file_source_digest(plan.foreign_source_file)
                plan.foreign_digests[plan.foreign_source_file] = plan.foreign_digest
            # The synthesized helpers these entries' bodies call live in the shared
            # header now, which this file's own include reaches (see helper_include
            # above) -- they are no longer the foreign file's own prefix.
            plan.foreign_pieces:List[str] = [entry["code"] for entry in plan.entries
                                             if entry["code"]]
            plan.written[plan.path] = source_paths.append_source(
                plan.path, plan.foreign_header,
                [piece for piece in plan.foreign_pieces if piece],
                plan.foreign_source_file,
                source_digest=plan.foreign_digest)
            # What the heal path needs for this foreign file, kept per path: the header
            # pieces and the definitions, exactly as this render built them. A build that
            # fails on the file is answered by rebuilding it from here (see
            # _compile_kernels) -- the one shape that is always current. The prototype
            # block travels in the header piece it was built into.
            plan.rewrite_plan[plan.path] = (list(plan.foreign_header),
                                            [piece for piece in plan.foreign_pieces
                                             if piece],
                                            plan.foreign_source_file, plan.foreign_digest)

        plan.source_path:str = source_paths.append_source(
            plan.own_path, plan.own_header, [piece for piece in plan.pieces if piece],
            plan.kernel_source_file, source_digest=plan.source_digest)
        # The kernel's own file, for the same heal path: this render's header and pieces,
        # restamped with the kernel module's own digest.
        plan.rewrite_plan[plan.own_path] = (list(plan.own_header),
                                            [piece for piece in plan.pieces if piece],
                                            plan.kernel_source_file, plan.source_digest)
