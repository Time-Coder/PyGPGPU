# OptiX callable programs (DC/CC): landed design

**Status:** landed. Tracing helpers are auto-promoted to OptiX continuation callables (CC)
with callable SBT records; pure helpers stay ordinary device functions. Pinned by
`tests/test_rt_kernel_callables.py`.

## Landed decisions

* **CC is the continuation form for every promoted helper**; no direct-only (DC) promotion
  is needed yet. `optixContinuationCall<ReturnT>(sbtIndex, ...)` is emitted at call sites.
* **Auto-promotion is transitive** over the translator's call graph: a helper that calls
  `trace`/`trace_any` (directly or through another promoted helper) becomes CC; a pure
  helper remains an ordinary `__device__` function.
* **Scene access travels through hidden helper arguments**: an `rt.Scene` parameter on a
  helper is expanded into the four flattened arrays plus the hidden
  `_rt_handle_<scene>` parameter (and `trace` inside helpers reads the forwarded handle).
* **The callable set and every specialization are in the kernel's cache/identity**: each
  monomorphized `(helper, argument-type signature)` gets one stable SBT slot and entry name;
  the native OptiX library creates `OPTIX_PROGRAM_GROUP_KIND_CALLABLES` groups, packs the
  callable SBT records and raises continuation depth/stack limits.
* **Recursion:** tail/suspended recursion is converted to loops by the shared translator and
  runs through the callable program; native non-convertible recursion still forces the
  linear CUDA fallback with `optix_reason` because OptiX rejects recursive modules.
* **Fallback boundary:** unsupported parameter shapes, multi-pass/gid body shapes not
  lowerable, shared memory/barrier, nested launches, or missing SDK/runtime fall back to the
  ordinary linear CUDA kernel without changing the API.

## Goal

Let a `@kernel` body call ordinary Python helper functions with no decorator. The
translator already monomorphizes every helper into a device function keyed by its
argument types (`translator/device_call.py`, `device_cache`), so the starting point is
usable today.

Two cases have to stay distinct:

* **Pure helper** (arithmetic, shading math, no `trace`/`trace_any`): keep it as an
  ordinary `__device__` function inside the generated OptiX program. It is inlined or
  called directly from the raygen; this already works in the current kernel OptiX path.
  Promoting it to an OptiX callable adds SBT indirection and stack cost for no gain.
* **Callable helper** (a helper that itself calls `trace`/`trace_any`, or is meant to be
  invoked from another OptiX program kind such as CH/MS): compile it as an OptiX callable
  program and lower the call site to the OptiX callable call. No user decorator is
  needed; promotion is inferred.

The user-facing spelling stays a plain call:

```python
def shade_hit(scene, h, lights):
    ...
    return trace(scene, h.position, d)

@kernel
def render(pixels, scene, origins, directions, lights):
    for i in range(pixels.shape[0]):
        h = trace(scene, origins[i], directions[i])
        if h:
            pixels[i] = shade_hit(scene, h, lights)
```

## OptiX facts that decide the design

From the installed OptiX 9.1 headers:

* `OptixProgramGroupKind` has `OPTIX_PROGRAM_GROUP_KIND_CALLABLES`; the descriptor
  `OptixProgramGroupCallables` carries `moduleDC`/`entryFunctionNameDC` and
  `moduleCC`/`entryFunctionNameCC`.
* `optixDirectCall<ReturnT>(sbtIndex, args...)` is available in RG, IS, AH, CH, MS, DC
  and CC. A direct callable may call `optixTrace`, but secondary traces from
  subsequently called CH/MS/callable programs are an error.
* `optixContinuationCall<ReturnT>(sbtIndex, args...)` is available in RG, CH, MS and CC.
  Continuation callables **are** allowed to make secondary `optixTrace` calls.
* `OptixPipelineLinkOptions` carries `maxContinuationCallableDepth`,
  `maxDirectCallableDepthFromState` and `maxDirectCallableDepthFromTraversal`.
* The SBT has `callablesRecordBase`, `callablesRecordStrideInBytes` and
  `callablesRecordCount`; each callable program group gets an SBT callable record.

Consequence: a helper that can trace (or can be called from CH/MS/another callable) uses
**CC** (continuation callable). A pure helper stays an ordinary device function, or DC
only if a future dispatch feature asks for it.

## Work items

1. **Native OptiX host (`pygpgpu/rt/optix_native.cpp`, `optix_native.py`)**
   * Accept a list of callable entry names in `pygpgpu_optix_create`, create
     `OptixProgramGroupCallables` groups, include them in `optixPipelineCreate` and set
     the callable depth fields in `OptixPipelineLinkOptions`.
   * Pack callable SBT records after the program groups exist, store
     `callablesRecordBase/Stride/Count` on the pipeline and pass them in
     `OptixShaderBindingTable` at launch.
   * Export the callable count/index if allocation needs to grow the SBT; keep the
     existing three-group path byte-compatible for programs with no callables.

2. **Device codegen (`pygpgpu/rt/optix_codegen.py`, `translator/device_call.py`)**
   * Emit each promoted monomorphized helper as an `extern "C"` callable entry using the
     OptiX callable entry convention (confirm the exact prefix from the SDK samples on
     the target OptiX version; the descriptor names it via `entryFunctionNameDC/CC`).
   * Lower a call site to `optixContinuationCall<ReturnT>(sbtIndex, args...)` for CC (or
     `optixDirectCall` only where no secondary trace is possible), with the return type
     and argument list from the translator's monomorphized signature.
   * Give every `(helper function object, parameter type signature)` specialization one
     stable SBT slot; collect the slot list in the generated OptiX program metadata.
   * Keep struct/array/vector-by-value parameter restrictions in mind: only callable ABI
     spellings OptiX accepts; refuse or fall back to ordinary device helpers otherwise.

3. **Translator promotion and scene access**
   * Promotion rule: a helper whose translated body (transitively) calls `trace` or
     `trace_any`, or that is invoked from a context that requires a callable program,
     becomes CC. Pure helpers remain ordinary `__device__` functions.
   * `trace` inside a helper needs the scene handle and the per-triangle instance table.
     Either forward a hidden scene argument at the helper call site (handle pointer +
     instance table pointer), or let the helper read fixed fields of the program-global
     `Params` block; pick one and document it in the API contract.
   * Validate what happens across multiple scenes, closures/outer parameters captured by
     the helper, and nested/mutual callable calls (depth accounting is OptiX's
     `maxContinuationCallableDepth`; retain the existing refusal for unsupported shapes).
   * Recursion through CC is naturally expressible (`optixContinuationCall` from a CC to
     itself), but call graph depth limits and stack size must be tested.

4. **Host launch and cache (`pygpgpu/rt/optix_kernel.py`)**
   * Pipeline cache key must include the callable set/SBT layout; a second kernel with a
     different callable specialization set needs its own compiled program/pipeline key.
   * No per-call SBT rewrite for fixed callable tables; if dynamic dispatch is added later,
     update only the indexed SBT record.

5. **Tests (`tests/test_rt_kernel_callables.py`)**
   * Pure Python helper stays inline/ordinary device function and still works in raygen
     (already verified manually; pin it).
   * Helper containing `trace`/`trace_any` is promoted to CC and agrees with the oracle.
   * Every monomorphized specialization gets its own SBT slot and call site.
   * Secondary trace from CH/MS (once that exposure exists) and recursion through CC.
   * Unsupported callable signatures/refusals and the fallback policy on OptiX-less
     machines.

6. **Open decisions to settle when implementation starts**
   * Exact auto-promotion heuristic and whether an explicit opt-in/override is ever
     useful despite "no decorator" being the default.
   * Whether custom user-authored CH/MS programs are part of the same feature or a
     separate step after callable helpers.
   * Whether scene access inside a callable uses hidden arguments or Params-global
     fields.
   * Default callable depth limits and stack size policy.

## Landed state (for orientation)

* `pygpgpu/kernel/decorator/_compile_translate.py::_lower_optix_trace` translates a
  trace-using kernel a second time with `optix=True` and builds a raygen program.
* `pygpgpu/rt/optix_codegen.py::traced_program_source` emits
  `__raygen__main`, `__closesthit__main` (plus per-scene `__closesthit__sceneN`),
  `__miss__main`, the eight-slot payload record and the OptiX traversal helper.
* `pygpgpu/rt/optix_kernel.py` and `optix_kernel_params.py` own the Params layout,
  per-scene pipeline/instance cache, argument upload/read-back and async launch.
* `optix_native.cpp` creates RG/CH/MS and CALLABLES program groups, packs the raygen,
  hit/miss and callable SBT records, and raises continuation callable depth/stack limits.
* The translator (`translator/device_call.py` and `translator/callable_program.py`)
  promotes tracing helpers transitively, emits `__continuation_callable__...` CC entries,
  gives each specialization one stable SBT slot and emits
  `optixContinuationCall<ReturnT>(slot, ...)`.
* Unsupported shapes (missing SDK/runtime, native recursion, shared memory/barrier,
  nested launches, unsupported parameter kinds) keep the linear CUDA fallback with a
  recorded `optix_reason`; pure helpers stay ordinary device functions.
