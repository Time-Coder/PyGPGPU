# OptiX kernel binding coverage gaps (landed)

**Status:** landed; companion to `docs/rt-callables-plan.md`. The list below is the design
record of gaps that were closed or explicitly kept as documented fallbacks.

The OptiX path is selected only when the kernel body and the actual launch arguments are
both covered by `pygpgpu/rt/optix_kernel_params.py` and `optix_kernel.py`. Anything not
covered falls back to the ordinary CUDA kernel, so the kernel still runs correctly; the
gap only means that call does not use the RT cores. This document records what landed and
which shapes remain explicit, named fallbacks.

## Landed state

All work items below landed on the development OptiX 9.1 / RTX 4070 machine; the "current
gap" wording is kept only as the design record that motivated each shape:

1. **2/3/4-component vector scalars and alignment** -- landed (`optix_kernel_params.py`
   explicit padding matching CUDA vector alignment; tested against nvcc offsets in
   `tests/test_rt_kernel_optix_params.py`).
2. **Complex scalars (`c64`/`c128`)** -- landed (two-real records, `COMPLEX_NEED_*` header,
   round-tripping through the Params mirror).
3. **`gnp.ndarray` arguments** -- landed (staged through host bytes / state machine).
4. **`ctypes.Union`/`ctypes.Array` and `np.void` pointer fallback** -- landed (`ctypes`
   records bind; an `np.void` pointer stays a named fallback reason because it has no
   mutable storage).
5. **Multiple `Scene` arguments** -- landed (one GAS per scene, per-scene Params
   handle/vertex fields, per-scene closest-hit entries/SBT offsets, revision-keyed cache;
   `tests/test_rt_kernel_optix_multi_scene.py`).
6. **Image/texture/surface handles** -- landed (Image bind_cuda handles packed as Params
   fields and read back through the existing texture/surface contract; tested in
   `tests/test_rt_kernel_optix_params.py`).
7. **Body shapes** -- multi-phase bodies and gid-style bodies landed (one optix program
   source per pass, flat launch index lowering; `tests/test_rt_kernel_optix_body_shapes.py`);
   shared/work-group memory with `barrier()`, nested launches and native recursion remain
   explicit linear-CUDA fallbacks with a recorded `optix_reason`.

The closure tests are `tests/test_rt_kernel_optix_params.py` (layout/offset pinning,
vectors, complex, union, void fallback, gnp, Image) and the sibling OptiX test files.

## 1. By-value 2- and 4-component vector scalars

Missing vector types: `float2`/`float4`, `double2`/`double4`, `int2`/`int4`,
`uint2`/`uint4`, `char2`/`char4`, `uchar2`/`uchar4`, `short2`/`short4`,
`ushort2`/`ushort4`, and the CUDA long/ulong 2/4 families that the translator can name.
Arrays of these dtypes already work through the pointer path; only by-value scalar
arguments are missing.

Work:

* Extend `_VECTOR_SPECS` / `_VECTOR_CLASSES` with every width (components tuple
  `("x", "y")`, `("x", "y", "z", "w")`) and component C type.
* Mirror CUDA's actual alignment from `vector_types.h`, not ctypes' natural alignment:
  `char2` align 2, `char4` align 4, `short2` align 4, `short4` align 8,
  `int2`/`uint2` align 8, `int4`/`uint4` align 16, `float2` align 8, `float4` align 16,
  `double2`/`double4` align 16 (3-component vectors stay naturally aligned, which is why
  they already work). ctypes has no field-alignment attribute for a structure field, so
  either compute explicit offsets and insert `_padN` byte fields into the Params mirror
  (the pattern `vec_types/layout._opencl_field_list` already uses), or use a per-field
  aligned wrapper; verify the offsets against the generated C++ struct.
* Generalize `_set_scalar` from three fixed components to the field's component tuple.
* Accept `pygf` vector instances and structured `np.void` scalar values (by component
  name) in `supports_launch`.
* Add a test that checks `ctypes.sizeof`/offsets of the Params mirror against nvcc's
  `offsetof` output for a signature that mixes a narrow scalar before and after a
  by-value vector, then runs a trace kernel with each vector type and compares the
  result against the oracle.

## 2. Complex scalar arguments (`c64` / `c128`)

A Python/numpy complex scalar is emitted as a by-value `c64` or `c128` record.

Work:

* Ensure the generated OptiX program's header (from the normal translation's
  `include_lines`) includes the complex header before the `Params` struct.
* Map `c64` -> two `c_float`, `c128` -> two `c_double` (field layout `re`, `im`; verify
  against the complex header's record), and build the field from a Python `complex`,
  `np.complex64`, `np.complex128`, or the matching record.
* By-value scalars are read-only; no read-back path is required unless the scalar is
  promoted to a return pointer (that is already a pointer field).
* Test a kernel that takes a complex scalar argument and traces; compare with the
  interpreter.

## 3. `gnp.ndarray` arguments

`supports_launch` rejects `pygpgpu.numpy.ndarray` because its newest bytes may live on a
device and the current launcher stages plain host arrays through its own allocations.

Work (choose one path at implementation time):

1. **Correct staged path first:** call `_ensure_host_bytes()` on each `gnp` array, copy
   it like a plain array, download into the view, and declare the host bytes current
   through the array's state machine (conservative copy-back); or
2. **Native device path:** resolve the array's existing CUDA binding address for the
   selected device and mark the binding device-written (`_mark_device_written`) after the
   launch, avoiding host round trips where possible.

Either way, `_bind_pointer`/`_DeviceCopy` must update the gnp state instead of assigning
through an ndarray view, and the zero-copy/device-resident tests should cover it. Add
tests for plain `gnp` input/output arrays, views, and a second launch reading the first
launch's output.

## 4. `ctypes.Union` and `np.void` pointer arguments

* `supports_launch` currently accepts only `ctypes.Structure`, and `_bind_pointer` stores
  byte data only for Structure. Generalize the structure copy path to `ctypes.Union` and
  `ctypes.Array` (byte extraction with `ctypes.string_at`/`memmove` is already the same);
  write-back needs the destination object's address only.
* A record scalar (`np.void`) passed to a pointer parameter has no mutable storage; either
  copy into a 1-element structured array carrier and copy back through the caller's
  carrier (if the launch path has one) or keep refusing it with a named message and tests
  pinning the fallback.

## 5. Multiple `Scene` arguments

Currently one kernel may trace one scene: `OptixTracer` builds one GAS, the program has
one `Params._pygpgpu_handle`, and the traversal helper resolves `inst_id` from one
instance table.

Work:

* Decide on the native representation: one BVH/accel per scene (preferred; handles every
  scene's own geometry and instance table) or a multi-GAS merged accel.
* Add per-scene fields to `Params` (handle, instance table pointer, and the vertex list
  the CH program needs), keyed by scene parameter name; have the raygen's trace lowering
  pick the handle/instances for the scene name it is tracing.
* Give the CH program the right scene's vertex list. The eight payload slots are all in
  use, so use per-scene hit-group SBT records (`optixGetSbtDataPointer`) or an equivalent
  scene-index carrier rather than stealing a payload slot.
* Keep scene reconciliation per `(scene, backend, device)`; the pipeline/entry cache key
  must include all scene revisions; release all per-scene buffers on stale entries.
* Test a kernel tracing scene A and scene B in the same body (hit/miss/inst_id/normals),
  and a launch where only one scene changed.

## 6. Image / texture / surface parameters

`Image` (and `cudaTextureObject_t` / `cudaSurfaceObject_t` handles) are rejected by the
declaration parser's scalar table, so they take the CUDA fallback.

Work has two layers and must first verify what OptiX accepts:

* **Host binding:** bind the `Image` before packing (the CUDA path already has
  `Image.bind_cuda()`), then carry the handle value in `Params` as an opaque 64-bit
  field.
* **Device lowering:** test whether `tex2D` / surface stores on CUDA texture objects
  compile and run inside an OptiX raygen program. If they do, only the declaration/handle
  packing is needed. If OptiX requires its own textures/samplers, extend the generated
  program with `__constant__` texture/sampler parameters or `OptixTexture`-style bindings
  and lower image sampling to OptiX calls; readback for surfaces follows the same
  `Image.read()` contract. Until verified, keep refusing by fallback; do not silently
  report an OptiX launch for an image kernel.

## 7. Body-shape gaps that keep the linear CUDA path

These are separate from parameter types and are currently excluded in
`_compile_translate.py::_lower_optix_trace`:

* **Multiple magic loops / multi-phase body:** could be lowered to consecutive OptiX
  launches (one raygen program per pass) or a single raygen with phase state; the launch
  path already has host-region plumbing. Needs a design for keeping `Params` and the
  scene handle valid across passes and for the host tail.
* **gid-style bodies** (`get_global_id`, `blockIdx`/`threadIdx`, `@kernel(domain=...)`):
  `optixLaunch` supports 1-D/2-D/3-D launch dimensions; a real lowering must map the
  axis queries (`get_global_id`, `get_local_id`, `get_group_id`, grid/block dims) either
  to `optixGetLaunchIndex`/`optixGetLaunchDimensions` for a one-group launch or refuse
  the multi-group semantics. Until then gid-style stays on CUDA.
* **shared/work-group memory and `barrier()`:** raygen has no CUDA work-group shared
  memory or `__syncthreads`; supporting this would need a different dispatch model (for
  example, block-local state via global scratch plus software barriers), not a simple
  parameter mapping. Leave on CUDA and document.
* **Nested device launches (`inner[...](...)`):** OptiX does not offer CUDA dynamic
  parallelism; leave on CUDA.
* **Native (non-convertible) recursion:** OptiX rejects recursive call graphs in a module
  (`Found call graph recursion`), while CUDA/HIP support them with a raised stack limit.
  Tail and suspended recursion are already converted to loops by the shared translator
  passes and work in the OptiX raygen program; a helper that still needs native recursion
  makes the compilation fall back to the linear CUDA kernel with a named reason.
* **Other CUDA-only features** (e.g. printf capture): verify each before enabling;
  unknown features should keep the compile-time fallback rather than failing the OptiX
  compile.

## Suggested order

1. 2/4-component vector scalars and `complex` scalar fields (pure binding work).
2. `ctypes.Union` / `np.void` pointer args.
3. `gnp.ndarray` support.
4. Multiple scenes (native SBT/Params work; unlocks real multi-scene kernels).
5. Image/texture handles after a feasibility probe.
6. Body-shape extensions as separate features (multi-pass first, then decide on gid-style;
   shared memory/nested launches are likely permanent CUDA-only).

Each item should add its tests beside the existing
`tests/test_rt_kernel_optix.py` (or a new sibling file named for its subject) and pin
both the OptiX result and the fallback reason recorded in `launch_meta["optix_reason"]`.
