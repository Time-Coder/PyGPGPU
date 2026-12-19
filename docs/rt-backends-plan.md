# Unified ray-tracing API across backends: landed contract

**Status:** landed. CUDA/OptiX (with its linear fallback), HIP RT (verified on the
development AMD Radeon 610M / ROCm 7.2), Metal Ray Tracing (implemented; hardware-unverified
on the Windows development machine and skip-aware on non-ray-tracing hosts), the Python
oracle, and OpenCL's named refusal all implement the same kernel spelling and result
contract. Pinned by `tests/test_rt_cross_backend.py`, `tests/test_rt_kernel_hiprt.py`,
`tests/test_rt_ray.py` and the OptiX suites. The OptiX-specific coverage stays in
`docs/rt-optix-binding-gaps.md` and the callable-program design in
`docs/rt-callables-plan.md`.

## Requirement

The user writes **one** ray-tracing kernel body and calls it the **same way on every
backend**. What changes is only the backend's own internal ray-tracing implementation;
the Python API, the device builtins and the `Hit` / `trace_any` results do not.

```python
from pygpgpu import kernel, rt, trace, trace_any, float3

@kernel
def shade(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = h.t if h else -1.0

vertices, indices = rt.samples.unit_triangle()
scene = rt.Scene([rt.Instance(rt.Triangles(vertices, indices), id=3)])

out = np.zeros(3, np.float32)
shade["cuda"](out, scene, origins, directions)       # or "hip", "metal", "python"
```

* No backend-specific spelling in the kernel body: always `trace(scene, origin,
  direction[, tmin[, tmax]])` / `trace_any(...)`.
* No backend-specific setup on the scene: `rt.Triangles` / `rt.Instance` / `rt.Scene`
  stay backend-neutral; there is no build/update call, each launch reconciles the scene
  for the `(backend, device)` it runs on.
* Backend selection uses the existing kernel/device selection (`k["cuda"]`,
  `k["hip"]`, `k["metal"]`, `config.default_device`, device selectors). Inside a
  backend, the runtime uses the backend's own RT implementation.
* The same body also runs on the Python interpreter backend as the serial oracle.
* A backend with no RT implementation must refuse traversal **by name** (OpenCL still
  does; unavailable HIP RT / Metal Ray Tracing hosts refuse by name with the capability
  reason), never silently produce a different answer.

## Per-backend RT implementations

| Backend | RT implementation | Device shape | Status |
| --- | --- | --- | --- |
| CUDA | **OptiX** (`optixTrace`, generated raygen + closest-hit/miss programs, promoted CC callables) | `@kernel` lowered to an OptiX raygen program; linear CUDA loop as fallback when OptiX is unavailable | **landed** (`docs/rt-progress.md`, `tests/test_rt_kernel_optix.py`) |
| CUDA (fallback) | Linear device traversal | ordinary `__global__` kernel loop | landed |
| HIP | **HIP RT** (`hiprtSceneTraversalClosest` / `AnyHit`, host-built `hiprtScene` from one world-space triangle mesh, bitcode linked through `HipCompiler`) | ordinary HIP kernel calling the HIP RT device API; scene handle travels as a hidden flattened-scene parameter | **landed and verified** on the development AMD GPU (`tests/test_rt_kernel_hiprt.py`) |
| Metal | **Metal Ray Tracing** (`primitive_acceleration_structure`, `intersector<triangle_data>`) | ordinary MSL compute kernel; host builds a primitive acceleration structure and binds it with `setAccelerationStructure:atBufferIndex:` | **implemented in source, hardware-unverified** here (`tests/test_rt_cross_backend.py`, capability probe in `rt/metal_scene.py`) |
| OpenCL | no standard ray-tracing API for the kernels this package targets | refuse by name; add a vendor RT path only if one exists later | refused by name |
| Python | brute-force host oracle (`rt.oracle`) | same body, serial interpreter | landed |

The backend compatibility differences that matter:

* **CUDA/OptiX** is the only one that *requires* a separate program kind: `optixTrace`
  is legal only in RG/CH/MS/CC programs, hence the second `@kernel -> raygen` translation
  and generated closest-hit/miss programs.
* **HIP RT** and **Metal Ray Tracing** expose ray traversal in ordinary kernel/shader
  code. Their `@kernel` body can stay on the normal per-backend compilation path and
  lower `trace` / `trace_any` to that backend's device API; no OptiX-style RG/CH/MS
  split is required.
* All of them must agree on the shared result contract: `Hit` fields (`hit`, `t`,
  `position`, `normal`, `uv`, `prim_id`, `inst_id`), miss spelling (`hit=0`, `t=inf`,
  ids `0xFFFFFFFF`, zero normal/uv/position), face-forwarded geometric normal,
  `tmin`/`tmax` window, `trace_any` bool, and scene reconciliation per
  `(backend, device)`.

## Implementation rules

1. **One scene model, per-backend acceleration structures.**
   `rt/triangles.py`, `rt/instance.py`, `rt/scene.py` and `rt/reconcile.py` remain the
   only scene authority. Each backend owns the host/device acceleration-structure build
   for its API and stores it through `Scene`'s per-`(backend, device)` state/binding
   (the same lifecycle `Image` follows). The reconciliation tiers (structure ->
   rebuild, geometry epoch -> rebuild, transform -> rebuild/refit) apply on every
   backend.
2. **One kernel surface, per-backend lowering.**
   `kernel/translator/rt_trace.py` is the single place lowering `trace`/`trace_any`.
   It dispatches on `launch_backend` (and the backend's selected RT implementation), not
   on spelling. CUDA may select between OptiX and the linear CUDA traversal; HIP selects
   HIP RT (and its fallback policy); Metal selects Metal Ray Tracing. Backends without
   an implementation raise a refusal naming the backend and the missing path.
3. **Backend-local RT backend selection.**
   Choosing OptiX vs linear CUDA, HIP RT vs its fallback, or the Metal path happens
   *inside* the backend and is invisible to the kernel author. Availability probes,
   build caches, native libraries and device handles stay per backend (CUDA native
   helper, HIP RT headers/library, Metal framework bindings), and lazy loading keeps
   `import pygpgpu` runtime-free.
4. **Same argument binding and copy policy.**
   Pipeline/acceleration-structure/device buffers are created per `(backend, device)`;
   array upload/read-back follows the same copy policy (written buffers are also
   uploaded; buffers neither read nor written are not copied). The CUDA kernel's
   `Params`/SBT block is an OptiX detail, not part of the shared kernel API; HIP RT and
   Metal can keep ordinary kernel arguments plus the scene handle/acceleration
   structure binding for their backend.
5. **Host batch API.**
   The earlier `rt.trace_optix` / `rt.trace_linear` host batch calls were removed as an
   intermediate design that forced host/device round trips on every batch. The current
   contract is kernel-only (`@kernel` + `trace` / `trace_any`), with the interpreter
   oracle as the reference; if a batch convenience spelling is ever added it should be a
   thin wrapper over the kernel path rather than a separate pipeline.
6. **Refusals and fallbacks are explicit.**
   Every backend either runs traversal or raises the named "no <backend>
   implementation" error at translation/launch; OptiX's linear CUDA fallback is
   internal to CUDA and must not change answers. A missing runtime/SDK must not silently
   switch backends.

## Tests to keep the contract honest

* Run the same ray-tracing `@kernel` sources against every available backend and the
  oracle; compare every `Hit` field, misses, transforms/mirrors, `trace_any`, and
  `tmin`/`tmax` (extend the existing `tests/test_rt_trace.py` /
  `tests/test_rt_kernel_optix.py` pattern with backend parameterization).
* Each backend's owner-level tests cover its own acceleration-structure build/release,
  scene reconciliation, and capability refusal when the RT runtime/GPU is absent
  (CUDA/OptiX has this in `tests/test_rt_optix_*.py`; add HIP RT and Metal analogues).
* Keep the interpreter backend as the backend-free oracle; no backend test should need
  a specific GPU to check its refusal wording or host-side reconciliation.

## Current state and existing records

* CUDA/OptiX raygen lowering, parameter binding and callable-program implementation:
  `docs/rt-progress.md`, `docs/rt-optix-binding-gaps.md`, `docs/rt-callables-plan.md`.
* **HIP RT** is implemented in `pygpgpu/rt/hiprt.py` + `hiprt_scene.py`, lowered by
  `kernel/translator/rt_trace.py` and compiled/linked by `hip/oop/hip_compiler.py`; the
  shared scene flattener passes a hidden handle for HIP so helpers forward scene handles.
  Capability refusal is named when `hiprt.available(arch)` is false.
* **Metal Ray Tracing** is implemented in `pygpgpu/rt/metal_scene.py`, the Metal codegen
  helper in `kernel/device_builtins/rt.py`, the `primitive_acceleration_structure` kernel
  declaration in `translator/render.py`, and the acceleration-structure argument binding in
  `metal/oop/kernel`/`program_info.py`. The capability probe names the macOS ray-tracing
  requirement; tests are skip-aware because the development machine is Windows.
* **OpenCL** remains a named refusal, and the interpreter backend remains the backend-free
  serial oracle. Existing tests for the cross-backend contract live in
  `tests/test_rt_cross_backend.py` (and the backend-specific tests beside them).

## Part 3: graph scenes, handwritten sources, resident geometry (landed 2026-12-19)

### `@graph` node kernels

| backend | a node kernel taking `rt.Scene` | recorded as |
| --- | --- | --- |
| CUDA | linear `__global__` kernel (OptiX `optixLaunch` is not graph-capturable) | `GraphNode.rt_path = "linear"`, `optix_reason` |
| HIP | HIP RT scene; the handle is a flattened scalar filled per call | `rt_path = "hiprt"` |
| python | the oracle launches the same body serially | — |
| OpenCL | refused by name (`NotImplementedError`) | — |
| Metal | refused by its graph executor's reason (positional binding has no scene route) | — |

The executor flattens the scene per call through the plain launch's
`flatten_scene_arguments`, binds scene-derived pointers to graph-lifetime buffers (or a
resident `gnp` array's own buffer), fills scene scalars (count, HIP handle, pack pointers),
and commits reconciled scene state after the launch is enqueued. The executor cache key
carries the scene signature (triangle/primitive counts, primitive classes and callback
digests); the layout match receives the scene's pointer list from its manifest so a
different primitive pack never matches a compiled entry. The audit treats the scene as
read-only.

### Handwritten `kernel_import` sources

The source declares the flattened scene names and calls the helper; the wrapper expands
one `rt.Scene` argument on the host and the stub says `scene: Scene`. The helper text is
prepended to the compiled `clean_code` and folded into the compile key. Triangles only;
custom `rt.Prim` scenes are refused at the call boundary; OpenCL refused by name; Metal
compiles through `metal_trace_source` (hardware-unverified). See `rt/handwritten.py`.

### Resident `gnp` geometry

`rt/device_geometry.py` answers when a scene's triangles ARE a resident device buffer (one
identity triangle instance, adopted contiguous float32 `gnp` vertices current on the
target `(backend, device)`). HIP RT builds on the array's buffer; OptiX adopts it
(`pygpgpu_optix_create_scenes_adopt`); the oracle and the host flatten read the newest
bytes through `as_host_array`; a host/device edit, a transform edit, an indexed geometry
or a non-contiguous array falls back and triggers the ordinary rebuild/refit. CUDA's
linear traversal uses the ordinary launch path.
