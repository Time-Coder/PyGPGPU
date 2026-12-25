"""Progress log for the ray-tracing layer.

Plan:    ``docs/rt-plan.md`` (the contract this file reports against).
Status:  M0-M5 landed, plus the cross-backend contract, the first-class Ray, and v2
         custom primitives (``rt.Prim`` / ``rt.PrimHit`` / ``dirty`` rebuild epochs,
         heterogeneous primitive lists, host oracle, CUDA linear + OptiX, HIP RT, Metal
         source and OpenCL named refusal): the ``python`` backend runs the brute-force oracle; CUDA traces through
         ``trace``/``trace_any`` either in the linear device loop or, when OptiX is usable,
         as a generated OptiX raygen program (including promoted continuation callables) on
         the RT cores; HIP traces through a host-built HIP RT scene on every HIP device where
         HIP RT is available (verified on the development machine); Metal emits Metal Ray
         Tracing code and builds the host acceleration structure on macOS 11+ ray-tracing
         GPUs (implementation hardware-unverified on the Windows development machine --
         capability probe/named refusal and skip-aware tests); OpenCL refuses traversal by
         name. ``rt.Ray`` is the first-class ctypes record overload shared by all paths.

What landed
-----------
``pygpgpu/rt/``
    ``triangles.py``   ``Triangles``: the triangle build input, adopt-or-copy ownership,
                       exact-dtype validation, ``version`` bookkeeping.
    ``instance.py``    ``Instance``: transform snapshot + version, id/mask validation.
    ``scene.py``       ``Scene``: instances, per-(backend, device) reconciliation state
                       and binding slots; no ``build()``/``update()``.
    ``reconcile.py``   ``Action`` / ``SceneState``: the three constant-time tiers
                       (structure -> rebuild, geometry epoch -> rebuild, transform -> refit).
    ``oracle.py``      the brute-force traversal the ``python`` backend runs.
    ``hit.py``         ``Hit``, ``Ray``, ``MISS`` (the device value types).
    ``prim.py``        ``Prim`` / ``PrimHit`` / duck-typing validation and dirty epochs.
    ``prim_manifest.py`` primitive class/manifest/pack records and parameter names.
    ``prim_pack.py``   host per-primitive packing, bounds/inverse transforms, dirty refit.
    ``oracle_prims.py`` host-oracle custom primitive traversal and local/world transform.
    ``samples.py``     ``cube`` / ``quad`` / ``unit_triangle`` fixtures.

Kernel surface
    ``pygpgpu.kernel.builtins.rt_trace`` defines ``trace`` / ``trace_any``; they are
    exported from the top level. Object-argument scanning and argument typing recognize
    a ``Scene`` as an opaque handle, so the interpreter accepts one today.
    ``Scene.trace(...)`` / ``Scene.trace_any(...)`` are the OOP shorthand for the same
    builtins: host calls delegate to the oracle, and inside a kernel body the translator
    lowers the method spelling through the same builtin path (positional or keyword
    ``tmin``/``tmax``).

Tests
    ``tests/test_rt_scene.py``       ownership, validation, the reconciliation tiers.
    ``tests/test_rt_oracle.py``      every ``Hit`` field, misses, windows, transforms, ids.
    ``tests/test_rt_python_backend.py``  ``trace``/``trace_any`` from a real ``@kernel`` body.
    ``tests/test_rt_optix_probe.py`` SDK discovery, the ABI table, the exact table size.
    ``tests/test_rt_optix_pipeline.py``  the pipeline and a traced triangle against the oracle.
    ``tests/test_rt_kernel_optix.py``  a ``@kernel`` body lowered to an OptiX raygen
                                     program: hit/miss fields, windows, fallback, async.
    ``tests/test_rt_scene_methods.py`` ``Scene.trace`` / ``Scene.trace_any`` host and kernel
                                     shorthand through the same builtin lowering.
    ``tests/test_rt_custom_primitives.py`` host ``Prim``/``PrimHit`` contract and oracle.
    ``tests/test_rt_custom_primitives_cache.py`` Python backend, dirty epochs, refusals,
                                     cache identity for callback source edits.
    ``tests/test_rt_custom_primitives_backends.py`` cross-backend custom primitive parity,
                                     heterogeneous lists, OptiX/linear fallback, OpenCL refusal.
    ``tests/test_rt_custom_primitives_metal_source.py`` MSL source/parse coverage and probe reason.

Examples
    ``examples/22_rt_reference.py``  a CPU Whitted render over ``rt.Scene``; run it to
                                     write ``rt_reference.png``. It exercises the scene
                                     model end to end without a device.
    ``examples/22_rt_optix_context.py``  creates an OptiX device context and reads the RT
                                     core version -- the hardware-presence check.
    ``examples/22_rt_core_check.py`` reports whether the GPU is RT-capable, whether the
                                     OptiX runtime loads and answers the ABI table, and
                                     samples the RT-pipeline counters.
    ``examples/23_rt_performance.py`` the linear device loop's throughput, the baseline the
                                     BVH has to beat.
    ``examples/24_rt_optix.py``      the whole OptiX chain, with the acceleration structure's
                                     own behaviour printed.
    ``examples/25_rt_optix_benchmark.py``  the linear loop against the RT cores, same scene.
    ``examples/26_rt_optix_and_kernel.py`` a ``@kernel`` tracing many rays on the RT cores.
    ``examples/27_rt_shadow_rays.py`` a per-pixel ``@kernel`` rendering a shadowed frame,
                                     compared against the interpreter frame.
    ``examples/28_rt_custom_primitives.py`` renderer-defined ``Sphere`` + custom ``Box``
                                     primitives, mixed scene, ``update()`` rebuild and
                                     dirty clearing.

Known limits found while landing M0/M1
--------------------------------------
* ``np.asarray`` on a ``pygpgpu.numpy`` array answers a plain view, so adoption is
  decided on the caller's own object before normalization -- a normalization first would
  silently take the copy path.
* The oracle's nearest-hit search must bound ``t`` inside ``[tmin, tmax]`` *before*
  ``argmin``: a triangle behind the origin intersects at a negative ``t`` and would win.
* A winding-reversing instance transform (negative determinant -- a mirror) flips the
  face's own normal, so the oracle swaps the triangle's trailing corners to keep
  ``normal`` meaning "the face's normal, in world space".

M2 status: LANDED -- ``trace`` runs on CUDA and agrees with the oracle
-----------------------------------------------------------------------
M2 is in. A kernel body that calls ``trace`` / ``trace_any`` compiles, launches on the
CUDA backend and answers the same record the oracle does.

### What the four attempts taught, in the order it was learned

The first three were undone; the fourth found the root cause by reading the argument flow
end to end before editing.

1. **There are two argument lists.** ``_prepare_launch`` builds ``plan.args`` (normalized)
   but called ``self._compile(args, ...)`` with the caller's RAW arguments while handing
   over ``plan.arg_types`` -- which already described ``plan.args``. A scene was four arrays
   on one side and one object on the other. **The fix was one line:** flatten the scene in
   ``_prepare_launch`` and pass ``plan.args``.
2. **A scene's four names must expand in step with its four values.** The translator pairs
   parameter names with ``param_types`` by POSITION, so naming the four arrays without
   adding four names shifted everything after the scene: ``o`` answered ``uint`` because the
   scene's index buffer took its slot. ``flatten_scene_arguments`` therefore returns
   ``(values, names)`` and the names travel to the translator as ``argument_names``.
3. **A device helper must not name a user type.** It lives in the shared header, which is
   included before the kernel's typedef block and whose split drops any piece starting with
   ``#``. It answers through ``float*``/``unsigned*`` out-parameters and the caller assigns
   the record's fields.
4. **A helper's body must carry no blank line** (the source splits definitions on one), and
   **its first line is its whole signature** (the source declares a callee from that line).
5. **A scene's device key must be hashable.** An OpenCL ``Device.id`` is a ``c_void_p``,
   which cannot be a dict key; ``Scene._key`` now normalizes to (backend, class, name).
6. **A pygf vector cannot be cast to ``float64``**: ``np.asarray`` is patched process-wide
   and refuses the cast, so the oracle reads ``.x``/``.y``/``.z`` directly.

### Verified

``tests/test_rt_trace.py`` pins the python oracle, CUDA, HIP RT and the OpenCL refusal;
``tests/test_rt_cross_backend.py`` runs one set of tracing kernels on every available
device backend plus the oracle (record fields, misses, transforms/mirrors, windows,
``trace_any``, the ``Ray`` overload, tracing helpers and multiple scenes).

Measured on the RTX 4070, the canonical ray against the unit triangle:

| field | CUDA | oracle |
| --- | --- | --- |
| t | 1.0 | 1.0 |
| prim_id | 0 | 0 |
| inst_id | 3 | 3 |
| uv | 0.25, 0.25 | 0.25, 0.25 |
| normal.z | 1.0 | 1.0 |

### Still open

* **A float3 argument ARRAY binds.** ``o[i]`` read from an array parameter works on every
  backend once ``plan.prefix_names`` names the flattened arguments: the refusal that looked
  like a vector-packing problem ("cannot pack ndarray as 3-component vector") was really the
  name list one entry short, so ``o`` received the scene's index buffer. Pinned by
  ``test_cuda_reads_a_ray_from_a_float3_array``.
* **OpenCL refuses traversal by name** (it has no standard ray-tracing API for these
  kernels). CUDA, HIP and Metal have implementations; see below.
* **No acceleration structure on CUDA's linear fallback.** The CUDA fallback loop is linear
  over every triangle. Measured on the RTX 4070 by ``examples/23_rt_performance.py``: 768
  triangles per ray, 200 000 rays in 8.1 ms -- **24.6 Mray/s**. That is the baseline the
  OptiX BVH beat (and HIP RT applies its own BVH on the HIP backend).

### OptiX: the backend is built and measures 61x faster than the loop

The OptiX path is no longer a probe -- it is a working pipeline, reached through
``pygpgpu/rt/optix_tracer.py``:

```
pygpgpu/rt/
  optix_native.cpp   the host structures, BVH, pipeline, SBT and launch, in C++
  optix_native.py    builds and loads that library into __optixcache__
  optix_codegen.py   the raygen/closest-hit source and `nvcc --optix-ir`
  optix_ir_key.py    the OptiX IR cache key (source, arch, includes, SDK headers, nvcc)
  optix_ir_cache.py  persistent __optixcache__ IR cache shared by kernel and tracer
  optix_tracer.py    the pipeline a caller holds: build once, launch many
  optix_types.py     the ctypes mirror, pinned by tests/test_rt_optix_bindings.py
  optix.py           the function table, bound from the runtime
```

**Measured on the RTX 4070** (``examples/25_rt_optix_benchmark.py``, 768 triangles,
200 000 rays, same scene):

| traversal | time | throughput |
| --- | --- | --- |
| the ``trace`` builtin's linear loop | 7.9 ms | 25.2 Mray/s |
| OptiX BVH on the RT cores | 0.1 ms | **1537 Mray/s** |

**60.9x**, with the hit sets agreeing exactly (agreement 1.0000).

### Why the host structures live in C++, not ctypes

The ctypes mirror was written first and reached a state where **every** ``sizeof`` and
``offsetof`` matched the header -- and ``optixAccelComputeMemoryUsage`` still answered
``INVALID_VALUE``. The C++ half, transcribing the same fields through the real headers,
worked on its first run. The mirror is kept (and pinned), because ``optix_types`` documents
what the structures are; the *calls* go through ``optix_native.cpp`` so no layout can drift.

The specific traps the C++ half avoids, each one measured:

* ``OptixBuildInput``'s union is ``char pad[1024]`` -- 1032 bytes with the type, not 520.
* ``OptixPipelineLinkOptions`` has five fields; a zero-initialised 2-field struct sent a
  garbage ``maxTraversableGraphDepth``.
* ``OptixBuildInputOpacityMicromap`` is 48 bytes (enum, 4 bytes of padding, then pointers).
* ``OptixMotionOptions`` is an inline struct, not a pointer, inside ``OptixAccelBuildOptions``.
* ``pipelineLaunchParamsSizeInBytes`` must be identical at module creation and pipeline
  creation.
* The launch parameters must be ``__constant__ Params params;`` -- nothing else can read them.
* **The closest-hit program must write the payload**; empty, a hit is indistinguishable from
  a miss.
* ``optixTrace`` only exists in RG/CH/MS/CC programs, and payloads are ``unsigned int``.

``examples/24_rt_optix.py`` runs the whole chain and prints the acceleration structure's
behaviour; ``tests/test_rt_optix_pipeline.py`` traces the sample triangle and compares with
the oracle.

### A ``@kernel`` body is compiled as an OptiX raygen program

The ``trace``/``trace_any`` kernel builtins no longer stop at the linear loop when CUDA has
OptiX. ``pygpgpu/kernel/decorator/_compile_translate.py`` translates a trace-using body a
second time with ``optix=True``: work-item dispatch reads ``optixGetLaunchIndex().x``, and
``kernel/translator/rt_trace.py`` lowers each trace call to ``optixTrace``. The generated
CUDA kernel is still compiled alongside it as the fallback.

``pygpgpu/rt/optix_kernel.py`` owns the host side of that launch:

* ``optix_kernel.py`` obtains the program's OptiX IR through the shared persistent
  cache (``optix_ir_cache.cached_optix_ir``, so a program compiles once per cache key
  across processes, not once per process), caches the pipeline/BVH per ``(program,
  scene revision, device context)``, uploads the per-triangle instance table once per
  scene revision, packs the kernel's launch arguments into the ``Params`` block
  (``optix_kernel_params.py`` mirrors its ctypes layout), runs ``optixLaunch`` over
  the launch's flat work-item count and copies written arrays/slots back.
* The closest-hit and miss programs are the package's own (``optix_codegen.py``); the
  closest-hit payload is the same eight-slot record the batch Program uses, and the
  raygen's traversal helper fills ``Hit`` fields directly. The kernel body keeps writing
  its usual arrays, atomics and return slots.
* A body that calls ``trace`` still has its linear CUDA kernel available as the fallback:
  ``supports_launch`` rejects shape-only gaps (a ``gnp`` array, multiple scenes, an empty
  scene) and ``OptixTracer.available`` rejects a machine without the SDK/runtime, so the
  ordinary CUDA traversal runs there without changing the API. A multi-phase body,
  gid-style body or shared-memory body keeps the linear path for the same reason.
* Recursive Python helpers keep the shared recursion passes: tail-recursive and
  suspended-recursive helpers are converted to loops before codegen and therefore run
  inside the OptiX raygen program (pinned in `tests/test_rt_kernel_optix.py`). A
  non-convertible recursive helper that needs CUDA's native recursion is rejected by
  OptiX's module compiler (call graph recursion is disallowed there), so the lowering
  disables the OptiX path for that kernel and the linear CUDA kernel runs instead.
* ``launch()`` runs the OptiX launch on a worker thread and resolves the returned future
  after the read-backs and host tail; ``call()`` launches synchronously and runs the tail
  inline.

``tests/test_rt_kernel_optix.py`` pins the raygen path's hit/miss fields against the
oracle, the mirror-normal case, shadow-ray ``tmin``/``tmax``
windows, the miss ``t=inf`` spelling, scalar ``float3`` ray arguments, returned values,
asynchronous launches and the forced linear fallback. HIP and Metal trace through their
own backends (HIP RT / Metal Ray Tracing), and OpenCL emits no traversal (a deliberate
named refusal).

#### Persistent OptiX IR cache (`__optixcache__`)

Both `optix_kernel._ir_for(source, source_dir)` and `OptixTracer` (when constructed
from `source` rather than pre-built `ir`) go through one shared helper,
`optix_ir_cache.cached_optix_ir`, backed by `optix_ir_key.ir_cache_key`. Neither path
creates a throwaway `TemporaryDirectory` and throws the compiled IR away anymore:

* **Cache location and files.** Artifacts live in `pygpgpu/rt/__optixcache__` beside
  `pygpgpu_optix.dll` (the folder `optix_native.CACHE_FOLDER` names). Each entry is
  `<key>.cu` (the generated program source, kept for debugging and inspection),
  `<key>.optixir` (the compiled IR bytes), and their digest sidecars
  `<name>.source-digest` holding the SHA-256 of each file's bytes (the
  `source_paths` `digest_sidecar` convention). `PYGPGPU_OPTIX_CACHE_DIR` overrides
  the folder for isolated tests. `CACHE_FORMAT_VERSION` in the key namespaces future
  incompatible changes to compilation flags or record layout.
* **Key composition.** `<key>` is the SHA-256 of a canonical JSON record containing:
  `CACHE_FORMAT_VERSION`, the SHA-256 of the full generated source text, `arch`
  (`DEFAULT_ARCH = "sm_89"` unless the caller passes `arch=`), the effective SDK
  `include` directory and all discovered SDK include directories, caller
  `include_dirs`, the SHA-256 fingerprint of all SDK `.h`/`.hpp` header contents,
  the paths and SHA-256 contents of local headers (transitively) `#include`d from
  the source and resolved via `include_dirs`, and the toolchain identity
  (`nvcc` path, executable size/mtime stamp, `CUDA_PATH`/`CUDA_HOME`, and
  `nvcc --version` output).
* **Invalidation conditions.** Changing the generated source, `arch`, caller
  include directory, local header content, SDK include path, any SDK header content,
  or the `nvcc` toolchain/version produces a new key and therefore misses the old
  entry and recompiles with `nvcc --optix-ir`.
* **Integrity check and healing.** A cache hit (memory or disk) requires the on-disk
  `.optixir` to exist, be non-empty, and hash to the exact SHA-256 in its
  `.source-digest` sidecar. Missing, truncated, empty, or mismatched `.optixir`
  files -- and missing or wrong sidecars -- are treated as a miss even when the
  in-process `_IR_CACHE` still holds bytes for that key: the helper recompiles and
  atomically replaces both the `.optixir` and its sidecar, and never hands unverified
  bytes to `optixModuleCreate`. A damaged debugging `.cu` is rewritten on a disk hit
  without forcing recompilation. Compiler errors propagate unchanged and publish
  nothing (an empty `.optixir` is refused).
* **Concurrency and atomicity.** Every disk lookup, compile-on-miss and publication
  runs inside `source_paths.write_lock(ir_path)`, which combines a per-path
  `threading.RLock` with the cross-process OS advisory `.lock` file. Re-checking
  inside the lock means concurrent threads and concurrent processes compile one key
  at most once. Payloads and sidecars are written with `utils._atomic_write` (temp
  file plus `os.replace`), sidecar after payload, and `nvcc` runs in a private
  scratch directory inside `__optixcache__` that is cleaned up on exit.
* **In-process acceleration without losing persistence.** `optix_kernel._IR_CACHE`
  is the shared in-memory dict (`optix_ir_cache.MEMORY_CACHE`), keyed by the full
  cache key rather than bare source text. First-time compilation always writes
  `__optixcache__` before returning; subsequent calls in the same process reuse
  memory (while still confirming the disk artifact is intact), and a new process
  reads straight from disk.
* **Tests.** `tests/test_rt_optix_ir_cache.py` runs without a GPU (counting/fake
  `compile_to_optix_ir` and a stubbed native library): same-process repeat hits with
  `.optixir` + sidecar on disk, cleared `_IR_CACHE` disk hit, fresh `subprocess`
  interpreter hit with `nvcc --optix-ir` blocked, shared cache between `_ir_for` and
  `OptixTracer`, invalidation on source/arch/include/header/SDK/toolchain edits,
  healing after truncation/corruption/missing files, compiler-error propagation,
  multi-thread and multi-process single-compile races, and a real `nvcc --optix-ir`
  compile followed by a fresh process that reuses the `.optixir` with `nvcc` and
  `compile_to_optix_ir` both forbidden (skips only when SDK headers or `nvcc` are
  absent).

### Metal offline compile cache (persistent)

`pygpgpu/metal/oop/compile_cache.py` persists Metal's offline artifacts under the
same `__metalcache__` root as generated MSL sources: `<root>/pykernels/__metalcache__/`
holds `<key>.metal`, `<key>.air`, `<key>.metallib`, and SHA-256 `.source-digest`
sidecars. `program._compile_offline()` uses `cached_metallib()`; the first compile runs
`xcrun metal -c` and `xcrun metallib` in a scratch directory inside the cache, then
atomically publishes the three payloads. A later call or new process verifies the
`.metallib` digest and reuses it without invoking `xcrun`. The key covers the source
text, source path, compile options, include/search directories, header contents,
cache root, and `xcrun`/`metal`/`metallib` tool identities. Pinned by
`tests/test_metal_compile_cache.py`.

**Landed next (was planned here):** OptiX callable programs auto-promoted from tracing
Python helpers (CC continuation callables and callable SBT records); OptiX kernel
parameter/body coverage below; the cross-backend implementations
(HIP RT is verified on the development AMD GPU; Metal Ray Tracing is implemented and
hardware-unverified on a Mac; CUDA keeps OptiX with its linear fallback; Python is the
oracle; OpenCL refuses by name); and the first-class ``rt.Ray`` record (and
``trace(scene, ray)`` / ``scene.trace(ray)`` overloads preserving the origin/direction
shorthand). Details follow in the sections below; the design records live in
``docs/rt-callables-plan.md``, ``docs/rt-optix-binding-gaps.md``,
``docs/rt-backends-plan.md`` and ``docs/rt-ray-plan.md``. The v2 custom primitives
(`Prim` base class / duck-typed objects, `PrimHit` local intersection result, host
`bounds`, device `intersect` / `any_hit`, and the `dirty` rebuild flag) are landed --
see the section below and ``docs/rt-custom-primitives-plan.md``.

### Custom primitives (landed)

`pygpgpu/rt/prim.py` defines `Prim` (default `bounds`/`intersect`/`any_hit` raises plus
`update()` / `dirty`) and `PrimHit` (`t`, `normal`, optional `uv`, private `_hit`
presence word; custom per-hit attributes beyond `uv` are a future extension). Inheritance is optional: `Instance` accepts an `rt.Triangles`, one
duck-typed `Prim`, or a non-empty sequence of primitives; missing methods, unsupported
attribute types, malformed bounds, singular transforms, lambda/callable-object methods
and outer-scope callback state are refused with named errors.

`pygpgpu/rt/prim_manifest.py` and `prim_pack.py` pack each `(scene, backend, device,
type_map)` into class/instance/primitive-id arrays, per-primitive inverse transforms and
world bounds, per-class scalar structure rows (vector fields as `float3`-style members)
and per-primitive ndarray rows. `bounds()` runs only on a rebuild; transform-only edits
refit. The kernel's `int=`/`float=` mapping is part of the pack key, manifest digest and
kernel cache identity, so the same scene used under two mappings compiles and packs the
widths each kernel actually declares. Dirty epochs are tracked per primitive and
consumed per cached state; clearing is deferred until the launch (synchronous or settled
future) succeeds, so a translation, compile or device-build failure leaves `dirty` set
and the next call rebuilds. A singular `Instance.transform` is refused with one
formatted `ValueError` (naming the primitive class and position) across host pack
rebuild/refit and both oracle traversal entry points. Geometry belongs to the renderer:
the framework supplies the `rt.Prim` contract, while concrete shapes (such as the
ray-tracing example's own `Sphere`) implement it as ordinary `rt.Prim` subclasses.

The manifest's callback code digests and schema are folded into the kernel cache key and
C name; callback source edits recompile new callbacks/helpers instead of reusing stale
cached code. `kernel/translator/rt_prims.py` + `rt_prim_code.py` compile each concrete
class's `intersect`/`any_hit` methods into device callbacks, lower `PrimHit(...)`,
`return None`, `is None`/`is not None` and truthiness, dispatch heterogeneous primitive
lists by class id, and fill world-space `Hit` from local `PrimHit` using the inverse
transform's transpose for the normal and the ray's world direction for face forwarding.
`python` runs the oracle (`oracle.py` + `oracle_prims.py`); CUDA runs the generated
helper in both the OptiX raygen program (with a degenerate triangle GAS when a scene is
primitives-only) and the linear fallback; HIP runs it in the ordinary HIP RT kernel
path; Metal emits the MSL callback/helper source (C++14 syntax-checked off macOS,
hardware-unverified there, skip-aware); OpenCL refuses by name. Pinned by
`tests/test_rt_custom_primitives*.py` and `examples/28_rt_custom_primitives.py`.

### First-class ``rt.Ray`` (landed)

``pygpgpu/rt/hit.py`` defines ``Ray`` as a 32-byte ctypes record (origin/direction
``float3``, ``tmin``/``tmax``) with host properties returning numpy arrays and ``at(t)``.
The oracle, ``Scene.trace``/``trace_any`` and the kernel translator recognize a Ray
argument and unpack its four fields; the origin/direction shorthand is unchanged. Explicit
extra window arguments with a Ray are refused. Kernels can construct ``Ray`` values and
reuse them; helper forwarding and host/device field layout are covered by
``tests/test_rt_ray.py`` and the cross-backend suite.

### OptiX parameter coverage and multiple scenes (landed)

``optix_kernel_params.py`` mirrors CUDA's vector alignment (2/3/4-byte component widths,
including explicit padding) for by-value vectors, complex ``c64``/``c128`` records, image
texture/surface handles, ``ctypes.Union``/``Array`` records, ``gnp`` arrays staged through
their host bytes, and the named ``np.void`` pointer fallback. ``optix_codegen.py`` /
``optix_kernel.py`` support multiple ``Scene`` arguments as one GAS/Params handle pair per
scene with per-scene closest-hit entries and SBT offsets, multi-phase bodies (one OptiX
program source per pass, shared helper/cache), and gid-style bodies via the flat launch
index. Shared/work-group memory with ``barrier()``, nested launches and native recursion
remain explicit linear-CUDA fallbacks with recorded ``optix_reason``; pinned by
``tests/test_rt_kernel_optix_params.py``, ``tests/test_rt_kernel_optix_multi_scene.py``
and ``tests/test_rt_kernel_optix_body_shapes.py``.

### OptiX continuation callables (landed)

A Python helper called from a tracing body that itself reaches ``trace``/``trace_any`` is
promoted transitively to an OptiX **continuation callable** (CC) program. Pure helpers stay
ordinary ``__device__`` functions. Each monomorphized helper specialization gets a stable
SBT slot/entry name; call sites lower to ``optixContinuationCall<ReturnT>(slot, ...)``;
``optix_native.cpp`` creates ``OPTIX_PROGRAM_GROUP_KIND_CALLABLES`` groups, packs callable
SBT records and raises continuation depth/stack limits; the simple CST/CUDA source compiler
also resolves the trace helper before helper definitions and supplies the empty
``COMPLEX_UNUSED`` macro. Pinned by ``tests/test_rt_kernel_callables.py`` (pure helper,
tracing helper, specializations, nested helpers, tail-recursive callable).

### HIP RT backend (landed, verified on the development AMD GPU)

``pygpgpu/rt/hiprt.py`` lazily loads ROCm's ``hiprt*.dll``/``libhiprt*.so``, binds the
host C++ ABI through ctypes (struct layouts match ``hiprt_types.h``: 16/8/128/16/80/64
bytes for context/options/geometry/instance/scene/frame), extracts the architecture's raw
device bitcode from the ROCm ``hiprt*.bc`` bundle and links it through ``HipCompiler`` with
``filterFunc``/``intersectFunc`` stubs. ``pygpgpu/rt/hiprt_scene.py`` owns one HIP RT
context/geometry/scene plus device buffers per ``(scene, backend, device)``; a transform
edit refits in place with the same handles, a geometry edit rebuilds and releases the old
binding; empty scenes carry a null handle and miss on device. The flattened scene carries
a hidden ``_rt_handle_<scene>`` parameter (and helpers receive it through the shared scene
argument expansion); ``translator/rt_trace.py`` emits a HIP RT device helper for
``trace``/``trace_any``. A tracing body refuses by name with the capability reason when
HIP RT is unavailable, while a non-tracing scene kernel still launches. Pinned by
``tests/test_rt_kernel_hiprt.py`` (binding layouts, hit fields/windows/mirrors, Ray/helper/
two-scene/gid/empty, refit/rebuild, unavailable refusal) and the cross-backend suite.
Measured on the development AMD Radeon 610M (gfx1036, ROCm 7.2): HIP RT traversal hits
the unit triangle with the oracle's t/uv/normal/ids.

### Metal Ray Tracing backend (landed in source; hardware-unverified on this machine)

``pygpgpu/rt/metal_scene.py`` probes ``MTLPrimitiveAccelerationStructureDescriptor`` and
``supportsRaytracing`` on macOS, builds one primitive acceleration structure from the
world-space flattened triangles (with refit on transform-only edits and rebuild on
geometry changes), and reports the platform requirement off Darwin. The generated MSL
kernel declares the hidden scene handle as ``primitive_acceleration_structure`` (the
Metal argument-table binding uses ``setAccelerationStructure:atBufferIndex:``); a
``metal_trace_source`` helper uses ``intersector<triangle_data>`` to fill the same Hit
record fields, including the barycentric coordinates and the oracle's cross-product normal.
``tests/test_rt_cross_backend.py`` includes Metal in its available-backend parameterization
and skips it with the capability reason when unavailable. Because the development host is
Windows, the Metal path's runtime behavior has not been executed on hardware; that remains
to be verified on a macOS ray-tracing GPU.

### OpenCL and host-batch API

OpenCL still refuses traversal by name with a positioned message. The intermediate host
batch API (``rt.trace_optix`` / ``rt.trace_linear``) stays removed: every trace goes
through ``@kernel`` + ``trace``/``trace_any`` with ``pygpgpu.rt.oracle`` as the interpreter
reference.

### The intermediate host batch API was removed

An earlier intermediate step exposed ``rt.trace_optix(scene, origins, directions)`` and
``rt.trace_linear``: host calls that uploaded a ray batch, launched a raygen program and
copied the hit records back. That was not a designed part of the API and it forced a
host/device round trip on every batch, so it has been removed together with its tests.
All tracing now goes through the ``trace`` / ``trace_any`` builtins in a ``@kernel`` body;
``pygpgpu.rt.oracle`` remains the interpreter reference. A future batch convenience API
would have to be a thin wrapper over the kernel path, not a separate pipeline.

### The record is the same one `trace` answers

A hit record is only usable for shading if it carries what a shading pass needs, so the raygen
program fills all of it, not just "did it hit and where":

| field | from |
| --- | --- |
| `t` | `optixGetRayTmax()` |
| `prim_id` | `optixGetPrimitiveIndex()` |
| `position` | `origin + direction * t` (filled by the raygen traversal helper) |
| `normal` | the world-space corners' `cross(v2 - v1, v0 - v1)`, normalized, then flipped against the ray |
| `uv` | `optixGetTriangleBarycentrics()` |
| `inst_id` | the flattened per-triangle instance table indexed by `prim_id` |

The normal's formula is the oracle's own -- `cross(v2 - v1, v0 - v1)` rather than
Moller-Trumbore's `edge1 x edge2`, which points the opposite way -- and the face-forwarding
matches too, so both paths answer the same normal for the same hit. `tmin`/`tmax` are the same
window `trace` takes: a shadow ray is `tmax=distance_to_light`, and there is no second
"is there anything in this window" call.

Eight payload slots is the maximum `optixTrace` carries, and this record uses all eight:
`0` distance, `1` primitive, `2..4` the normal's three floats (as `__float_as_uint` bits),
`5` the hit flag, `6..7` the barycentrics. `OptixPipelineCompileOptions.numPayloadValues` says
`8` and OptiX refuses the module when a program asks for more than the pipeline declares -- a
mismatch reads as a compile error naming the payload index, not as a wrong answer.

The closest-hit program reads the world-space corners from the **build's own** vertex buffer
(`pygpgpu_optix_vertices`), not from a second upload: the corners the normal is computed from
must be the corners the acceleration structure was built on.

A miss is spelled the way the oracle spells it -- `hit` 0, `t` `inf`, both ids `0xFFFFFFFF`,
`normal` and `uv` zero -- and the raygen fills `position` only on a hit, so a miss cannot
produce a `nan` position.

Environment: OptiX is installed and the runtime works
-----------------------------------------------------Measured on the development machine (RTX 4070 Laptop, compute capability 8.9, driver
621.47), after the SDK was installed:

| Fact | Value |
| --- | --- |
| SDK headers | ``C:\\ProgramData\\NVIDIA Corporation\\OptiX SDK 9.1.0\\include`` (OptiX 9.1.0, OPTIX_VERSION 90100) |
| Runtime | ``...\\DriverStore\\FileRepository\\nvamsi.inf_amd64_75265c6c09dcecea\\nvoptix.dll`` |
| ABI table query | success (ABI 118) |
| optixDeviceContextCreate | success |
| OPTIX_DEVICE_PROPERTY_RTCORE_VERSION | 30 -- an RT core is present |

Two findings that shaped ``pygpgpu/rt/optix_probe.py``:

1. **OptiX 7+ ships the runtime inside the display driver**, not as ``optix_8.dll`` /
   ``optix_9.dll`` / ``nvoptix.dll`` on ``PATH``. ``find_runtime`` reads the registry for
   the SDK install path and globs the driver store package for ``nvoptix.dll``; a bare
   ``WinDLL`` by the old name fails on a correct install.
2. **``optixQueryFunctionTable`` demands the EXACT table size.** An 8 KB buffer answered
   ``7802 = OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH``, identical to a buffer that is too
   short. The size is ``sizeof(OptixFunctionTable)`` = 60 function pointers for ABI 118;
   ``tests/test_rt_optix_probe.py`` pins the count against the installed header.

``examples/22_rt_core_check.py`` prints the capability report;
``examples/22_rt_optix_context.py`` creates a device context and reads the RT core
version -- the "is the hardware there" answer, before any kernel is launched on it.

What has NOT been verified
--------------------------
* **Metal Ray Tracing on hardware.** The Metal path (device codegen, host acceleration
  structure/refit binding, argument-table binding and capability probe) is implemented and
  the tests are skip-aware with the macOS/ray-tracing requirement, but this Windows
  development machine has no Metal runtime, so it has not been executed on an Apple GPU.
  OpenCL is a deliberate named refusal.
* **The RT-core utilisation counters.** ``examples/22_rt_core_check.py`` samples them, and the
  throughput table above (1537 Mray/s against 25.2 Mray/s for the linear loop) is the
  behavioural evidence that the traversal really runs on the RT cores -- a linear loop cannot
  be 61x slower than a BVH unless the BVH is the hardware's. A counter sweep at the same
  instant has not been recorded.
* **Everything on a machine other than the development one.** The CUDA measurements are from
  an RTX 4070 Laptop (compute capability 8.9, driver 621.47); HIP RT was exercised on the
  machine's AMD Radeon 610M (gfx1036, ROCm 7.2). OptiX needs a current CUDA context on the
  calling thread, which the kernel OptiX launcher sets up itself. Without the SDK or runtime
  the kernel path falls back to its linear CUDA kernel; HIP RT and Metal report their
  capability reasons and refuse a tracing body by name when unavailable.

The image in ``rt_reference.png`` is the oracle's CPU render of the scene model, not a device
result; ``examples/27_rt_shadow_rays.py`` prints the device frame beside the reference one and
reports their largest per-pixel difference.


Custom primitives (native traversal)
------------------------------------
The `rt.Prim` backend path now uses the hardware traversal on OptiX (custom-primitive
AABB GAS + per-class IS/CH hitgroups + SBT index offsets) and on HIP RT (AABB-list geometry
+ function table + descriptor-carried dispatch function pointer), matching the existing
linear CUDA fallback and the Python oracle. Local-space ray directions are normalized and
`t` rescaled by the direction length so non-uniform instance scaling agrees with the
world AABBs. Metal keeps the linear compute-kernel helper (hardware-unverified off macOS).
Pinned by `tests/test_rt_optix_prim_programs.py`, `tests/test_rt_hiprt_prim_native.py`
and the existing custom-primitive suites. Never use `printf` in HIP device code on this
machine: the AMD driver resets and takes the display down (observed 2026-12-18).

Part 1 audit alignment (2026-12-18): the example's renderer-owned sphere primitive checks
both roots and returns the nearest hit inside `[tmin, tmax]` (outside hits,
inside-outgoing rays and tangent windows agree with `any_hit`); singular
`Instance.transform` raises the same formatted `ValueError`
from pack rebuild/refit and from both oracle entry points; custom-primitive pack/manifest
identity includes the kernel `int=`/`float=` mapping; `prim.dirty` is cleared only after
the launch succeeds; and `PrimHit` documents `uv` as its only optional field (custom
attributes remain future work). Metal custom primitives stay on the linear
compute-kernel helper and remain hardware-unverified off macOS; HIP custom primitives are
verified on the development AMD GPU without device `printf`.

Part 3: graph scenes, handwritten `kernel_import` tracing, and resident geometry (2026-12-19)
---------------------------------------------------------------------------------------------
Landed without the USD adapter. The design decisions are recorded in `docs/rt-plan.md`
(section 12) and `docs/rt-backends-plan.md`; the new pinned suites are
`tests/test_rt_graph_scene.py`, `tests/test_rt_kernel_import.py` and
`tests/test_rt_zero_copy_geometry.py` (29 + 11 + 12 tests on the development machine:
CUDA (OptiX + linear), HIP RT, OpenCL's named refusals, and the Python oracle; Metal is
skip-aware).

### 1. A `@graph` node kernel tracing an `rt.Scene`

* **The flatten is the same one a plain launch uses.** `graph/scene_binding.py` and
  `graph/scene_node.py` name a node's scene-derived device parameters from the flatten's
  own parameter names (`_rt_vertices_<s>`, `_rt_indices_<s>`, `_rt_instances_<s>`,
  `_rt_count_<s>`, `_rt_handle_<s>`, and the custom-primitive pack's arrays). The
  executor's `_kernel_binding` gives each scene-derived pointer a holder of its own and
  records it in `scene_order`/`scene_names`; every call, `_GraphSceneMixin` (composed by
  the CUDA and HIP executors before `_GraphGnpMixin`, so its stub `_upload` never shadows
  the gnp-aware one) re-flattens the node's scenes on the host, reconciles them (rebuild
  or refit), and fills the scene scalars and pointers -- a device-resident `gnp` triangle
  array binds through its own buffer, a host array uploads into a graph-lifetime buffer
  the executor owns. The scene's reconciled state is committed after the launch is
  enqueued (`rt_scene.commit_scene_states`), so a failed compile or device build leaves
  primitives dirty.
* **The audit reads a scene, never writes it.** The translator's escape rule counts a
  scene parameter handed to `trace` as written; `written_params_of` takes a `skip` set of
  graph parameters that are never written, and the graph's `_scene_flags` (Scene objects
  among the first call's bound values) exclude the scene from the read-back round. Two
  nodes reading one scene need no ordering (pinned), while plain arrays keep the audit.
* **The executor cache keys the scene by what a graph freezes about it**: triangle
  count, primitive count and each concrete primitive class with its callback source
  digests (`scene_binding.scene_signature`). What a call refreshes (vertex contents,
  transforms, instance ids, dirty flags) is left out, so a moved/refitted scene reuses its
  instantiation while a changed scene shape, primitive count/class or edited callback
  instantiates a new executor. The warm-up's layout match (`_fits_layout`) receives the
  scene's pointer list from its manifest this call, so an entry compiled with a different
  primitive pack never matches.
* **CUDA runs the linear traversal on graph nodes and says why.** A graph node is a
  plain CUDA kernel launch inside a CUDA graph and `optixLaunch` cannot be captured by
  one; the node records `rt_path="linear"` and `optix_reason` naming that fact, and the
  shared cache entry keeps its OptiX lowering for ordinary calls. HIP runs HIP RT (the
  handle is a flattened scalar filled per call). OpenCL is refused by the node's name
  (`NotImplementedError` naming the backend and the oracle), and Metal's graph executor
  refuses a scene node with its own reason (positional binding has no route for the
  flattened parameters and the acceleration-structure handle).
* **A traversal call directly in the graph body is refused at the statement**, for the
  bare builtins (`trace(...)`), their assignment form (`h = trace(...)`) and the method
  spellings (`scene.trace(...)`, `rt.trace_any(...)`), with the message pointing at a
  node kernel.

### 2. Handwritten `.cl` / `.cu` / `.hip` sources using the unified layer

* **The convention is the flattened names themselves** (`rt/handwritten.py`,
  `kernel_import/rt_scene.py`): a source declares a scene as `_rt_vertices_<s>` ..
  `_rt_count_<s>` (and `_rt_handle_<s>` on HIP/Metal, typed `unsigned long long` /
  `primitive_acceleration_structure`), fills a local Hit record through the traversal
  helper `__pygpgpu_rt_trace` (CUDA linear), `__pygpgpu_rt_trace_hiprt` (HIP RT) or
  `__pygpgpu_rt_trace_metal` (Metal), and calls it with the ray's six floats and window.
  The helper text is the package's own (`device_builtins/rt.py`), prepended to the
  compiled `clean_code` -- the compile key folds it in, so a plain source and an augmented
  one never share a cache entry; a source that does not name the helper is unchanged.
* **The Python wrapper expands the single `rt.Scene` argument on the host** (through the
  same `flatten_scene_arguments` a `@kernel` launch runs), binding and validating against
  the readable signature (`(out, scene: Scene, ...)`); the stub and the overload collapse
  say `scene: Scene`. A partial declaration (missing index/instance/count/handle names) is
  refused at import naming the missing parameters; a scene with custom `rt.Prim` geometry
  is refused at the call boundary with the module-callback reason; OpenCL refuses a
  traversing call by name before anything compiles. The scene is reconciled per call and
  its state committed after the launch lands (or the future settles).
* **Triangles are supported on CUDA and HIP; Metal's handwritten tracing compiles
  through `metal_trace_source` but is hardware-unverified.**

### 3. Resident `gnp` geometry used without a host round trip

* **`rt/device_geometry.py` decides when a scene's triangles ARE a resident buffer**: one
  triangle instance at the exact identity transform, an adopted contiguous float32
  vertex array of the device-resident layer whose binding on that `(backend, device)` is
  current (nothing changed on the host or on another device since it was copied, nothing
  queued). Everything else falls back to the host flatten and stays correct.
* **`flattened_arrays` returns the geometry's own vertex object** for that identity case
  (the world-space triangles are those bytes), so a consumer binds the resident buffer
  directly: HIP RT's `HiprtSceneBinding` builds its geometry on the array's buffer (the
  binding holds the buffer object alive and never frees it; an indexed geometry answers
  its host index rows, a soup needs none), and the OptiX entry adopts the buffer
  (`pygpgpu_optix_create_scenes_adopt`, zero-copy vertices, the pipeline never frees adopted
  memory, the entry keeps the buffer object alive). CUDA's linear traversal receives the
  flattened value through the ordinary launch path, which uploads from the host view when
  not resident.
* **A gnp array gained `resident_binding(backend, device)`** (the current device buffer,
  or None when stale/queued/absent). A host edit (`arr[...] = v`), a device write by a
  kernel, a transform edit, an indexed geometry, two instances or a non-contiguous view
  each make the predicate answer None: the next launch re-flattens on the host and
  rebuilds/refits through the existing reconciliation, and the oracle reads the newest
  bytes (through `as_host_array`, which replaces the old implicit `np.asarray` on a
  gnp array).
