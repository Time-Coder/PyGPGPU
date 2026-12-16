"""Progress log for the ray-tracing layer.

Plan:    ``docs/rt-plan.md`` (the contract this file reports against).
Status:  M0-M5 landed. The ``python`` backend runs the brute-force oracle; CUDA traces through
         the ``trace``/``trace_any`` kernel builtins in a linear device loop; OptiX runs the
         same queries as a ray-generation program on the RT cores, reached from the host
         through ``rt.trace_optix``. hip, opencl and metal refuse traversal by name.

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
    ``samples.py``     ``cube`` / ``quad`` / ``unit_triangle`` fixtures.

Kernel surface
    ``pygpgpu.kernel.builtins.rt_trace`` defines ``trace`` / ``trace_any``; they are
    exported from the top level. Object-argument scanning and argument typing recognize
    a ``Scene`` as an opaque handle, so the interpreter accepts one today.

Tests
    ``tests/test_rt_scene.py``       ownership, validation, the reconciliation tiers.
    ``tests/test_rt_oracle.py``      every ``Hit`` field, misses, windows, transforms, ids.
    ``tests/test_rt_python_backend.py``  ``trace``/``trace_any`` from a real ``@kernel`` body.
    ``tests/test_rt_optix_probe.py`` SDK discovery, the ABI table, the exact table size.
    ``tests/test_rt_optix_pipeline.py``  the pipeline and a traced triangle against the oracle.
    ``tests/test_rt_optix_trace_api.py``  ``rt.trace_optix`` against ``rt.trace_linear``: the
                                     hit set, every record field (including the normal and the
                                     barycentrics), the instance mapping and the ray window.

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
    ``examples/26_rt_optix_and_kernel.py`` ``trace`` inside a ``@kernel`` against
                                     ``rt.trace_optix`` side by side, and their agreement.
    ``examples/27_rt_shadow_rays.py`` the host render loop: two RT-core batches per frame
                                     (camera, then shadow), shaded and printed beside the
                                     ``trace_linear`` reference.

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

``tests/test_rt_trace.py`` (6 tests): the python backend traces through a kernel body; CUDA
answers every field the oracle does (t, prim_id, inst_id, uv, normal); ``trace_any`` agrees;
a transformed instance moves the hit; and hip/opencl refuse the call **by name**.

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
* hip / opencl / metal emit no traversal (a deliberate named refusal).
* **No acceleration structure.** The device loop is linear over every triangle. Measured on
  the RTX 4070 by ``examples/23_rt_performance.py``: 768 triangles per ray, 200 000 rays in
  8.1 ms -- **24.6 Mray/s**. That is the baseline a BVH has to beat.

### OptiX: the backend is built and measures 61x faster than the loop

The OptiX path is no longer a probe -- it is a working pipeline, reached through
``pygpgpu/rt/optix_tracer.py``:

```
pygpgpu/rt/
  optix_native.cpp   the host structures, BVH, pipeline, SBT and launch, in C++
  optix_native.py    builds and loads that library into __optixcache__
  optix_codegen.py   the raygen/closest-hit source and `nvcc --optix-ir`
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

### Still open

* **`trace` inside a `@kernel` still emits the linear loop**, and that is now a deliberate
  boundary rather than a gap. An OptiX raygen program cannot be an ordinary kernel (see
  below), so the two spellings have different launches; the RT-core path is
  ``rt.trace_optix``, called from the host. ``examples/26_rt_optix_and_kernel.py`` shows both
  side by side and checks that they agree.
* hip / opencl / metal emit no traversal (a deliberate named refusal).

### The scale curve, measured

``rt.trace_optix`` against the ``@kernel`` linear loop, 50 000 rays, growing scene
(RTX 4070):

| triangles | linear | OptiX | speedup |
| ---: | ---: | ---: | ---: |
| 768 | 3.8 ms | 7.3 ms | 0.5x |
| 3 072 | 8.6 ms | 6.5 ms | 1.3x |
| 12 288 | 28.1 ms | 6.7 ms | 4.2x |
| 49 152 | 117.6 ms | 9.2 ms | **12.7x** |

The OptiX column is nearly flat because a BVH makes traversal logarithmic in the triangle
count; the linear column grows with every triangle. A small scene therefore pays more for the
OptiX launch and per-call buffers than it saves -- which is why both spellings stay.

### The batch API: `rt.trace_optix`, and where it is called from

`trace_optix` is a **host** call, not a second emission of the `trace` builtin, and the reason
is a hard OptiX rule: `optixTrace` is only legal inside a ray-generation, closest-hit, miss or
callable program. A `__global__` kernel is none of those, so a `@kernel` body cannot contain
`optixTrace` at all. What the backend does instead is generate a raygen program of its own and
launch it over a batch of rays.

The two spellings therefore answer different questions, and both are needed:

| spelling | runs in | a batch is |
| --- | --- | --- |
| `trace(scene, o, d)` | a `@kernel` body | the work items the launch already has |
| `rt.trace_optix(scene, o, d)` | ordinary Python | every row of `o`/`d` |

Inside a `@kernel`, `trace` still lowers to the linear device loop -- deliberately, and the
docs' "Still open" note above records it. The RT-core path is the host batch call.

That shape is what a render loop wants anyway. A frame is a sequence of batches whose sizes are
all known before each launch:

```
camera rays    --trace_optix--> hits
hit points     --trace_optix, tmax = light distance--> shadow rays
shading        --numpy, or a @kernel over the flat arrays--> pixels
```

and a path tracer is the same loop with one batch per bounce. `examples/27_rt_shadow_rays.py`
is that loop: 64x36 camera rays, one shadow batch, a Lambert shade, printed twice -- once from
`trace_optix` and once from `trace_linear` -- with the largest per-pixel difference printed
after. On the RTX 4070 it reports `0.000000`.

### The record is the same one `trace` answers

A hit record is only usable for shading if it carries what a shading pass needs, so the raygen
program fills all of it, not just "did it hit and where":

| field | from |
| --- | --- |
| `t` | `optixGetRayTmax()` |
| `prim_id` | `optixGetPrimitiveIndex()` |
| `position` | `origin + direction * t` (host side, one vector op) |
| `normal` | the world-space corners' `cross(v2 - v1, v0 - v1)`, normalized, then flipped against the ray |
| `uv` | `optixGetTriangleBarycentrics()` |
| `inst_id` | recovered from `prim_id` through `triangle_instances(scene)` |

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
`normal` and `uv` zero -- and the host build of the record array never multiplies a direction
by an infinite `t`, so a miss cannot produce a `nan` position.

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
* **hip, opencl and metal.** No traversal is emitted for them. That is a refusal by name, not
  a silent fallback: the generated code would have no `optixTrace` equivalent, and Metal's ray
  tracing (`MTLAccelerationStructure`) has no binding here yet.
* **The RT-core utilisation counters.** ``examples/22_rt_core_check.py`` samples them, and the
  throughput table above (1537 Mray/s against 25.2 Mray/s for the linear loop) is the
  behavioural evidence that the traversal really runs on the RT cores -- a linear loop cannot
  be 61x slower than a BVH unless the BVH is the hardware's. A counter sweep at the same
  instant has not been recorded.
* **Everything on a machine other than the development one.** The measured numbers are from an
  RTX 4070 Laptop (compute capability 8.9, driver 621.47). OptiX needs a current CUDA context
  on the calling thread, which `trace_optix` sets up itself.

The image in ``rt_reference.png`` is the oracle's CPU render of the scene model, not a device
result; ``examples/27_rt_shadow_rays.py`` prints the device frame beside the reference one and
reports their largest per-pixel difference.

