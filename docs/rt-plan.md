# Ray tracing: design and v1 plan

**Status:** v1 design landed; v2 custom primitives (`rt.Prim` / `rt.PrimHit` / `dirty`
rebuild epochs, heterogeneous lists, built-in `rt.Sphere`) are also landed; the CUDA backend compiles a ``@kernel`` trace body into an
OptiX raygen program on the RT cores when OptiX is usable, keeping the linear device loop
as the fallback. This document is the executable contract for v1 -- every item below is
either a rule the code must follow or a test that must exist before the bullet is
considered done. The code lives in `pygpgpu/rt/`; the kernel-side builtins in
`pygpgpu/kernel/builtins/` + `pygpgpu/kernel/device_builtins/`; the per-backend bindings in
`pygpgpu/{cuda,hip,metal}/`.

Sections are labelled the way `docs/autodiff-plan.md` labels its own:

* **Decision** — settled; do not re-argue per file.
* **Contract** — a fact the tests must pin.
* **Non-goal** — named so it is not re-argued per file.

---

## 1. What v1 is, and what it is not

The kernel-visible surface is **two functions plus the two value types they carry**:

```python
h  = trace(scene, origin, direction)                       # -> Hit
h  = trace(scene, origin, direction, 1e-3, 1e30)           # explicit t window
oc = trace_any(scene, origin, direction, 1e-3, dist - 2e-3)  # -> bool (shadow ray)
```

Everything else is host-side scene construction, per-backend plumbing, and the
interpreter oracle. **Decision:** no `Ray` value type in v1; `origin`/`direction` are
separate arguments (`pygf.float3`, or a float3 array element). **Decision:** `trace` is a
plain function, not a `Scene` method — a `Scene` argument has no device struct and no
struct dtype to register a magic method against, and a top-level function is recognized
by object identity the way `atomic_add` is.

**Non-goals for v1** (each has a v2/v3 home in the design discussion, none is in scope):
custom primitives, spheres, curves, motion blur, vertex normals, multi-level scenes,
per-geometry shading dispatch, `trace` inside `@graph`, handwritten `.cl`/`.cu`/`.hip` use
of the unified layer, gnp device-resident geometry built zero-copy, and the USD adapter
(host-side, may land later without touching the kernel surface).

**Landed extensions beyond the initial v1 cut:** first-class `rt.Ray` overloads and
`Scene.trace`/`Scene.trace_any` kernel sugar; OptiX continuation callables (a tracing Python
helper called from a kernel body, promoted without a decorator); and the unified
cross-backend implementations (CUDA/OptiX + linear fallback, HIP RT, Metal Ray Tracing,
Python oracle, OpenCL named refusal). See `docs/rt-progress.md`, `docs/rt-ray-plan.md`,
`docs/rt-callables-plan.md`, `docs/rt-optix-binding-gaps.md` and
`docs/rt-backends-plan.md`.

---

## 2. The host-side model

### 2.1 `rt.Triangles(vertices, indices=None)`

**Decision — adopt-or-copy.** The constructor validates, then either *adopts* the caller's
array or takes a copy:

```python
def _own(array, dtype):
    a = np.asarray(array)
    _validate(a, dtype)                       # shape, exact dtype, non-empty
    if isinstance(a, gnp.ndarray) and a.flags.c_contiguous:
        return a, False                       # ADOPTED: the caller's buffer IS the scene
    return np.array(a, dtype=dtype, copy=True), True   # COPIED: the scene owns its bytes
```

* **Adopted** (a contiguous `gnp.ndarray` of the exact dtype): `tri.vertices` *is* the
  caller's object. Writing through it, through any alias, or through `np.copyto` writes
  the scene's bytes. The scene does not free it; it is the caller's to keep alive.
* **Copied** (plain numpy, float64, a non-contiguous view, a list, ...): the scene owns a
  normalized contiguous copy. Writing the caller's original array does not change the
  scene.
* **dtype is validated exactly, never silently converted** — a float64 array is refused
  with the `astype` spelling. Continuity is *not* validated for the copy path (a
  non-contiguous input is copied contiguous); a non-contiguous **gnp** input falls back
  to the copy path rather than being `ascontiguousarray`'d (which would be a new object
  the caller's writes would not reach).

**Contract.** `tri.vertices` / `tri.indices` are properties (not bare fields) so that
`tri.vertices = new_array` re-runs validation and switches the ownership mode; assigning
a `gnp.ndarray` adopts, assigning anything else copies. `indices=None` means "the
vertices are a triangle soup already" (every three consecutive vertices are one triangle);
when given, indices must be `(M, 3)` `uint32` and are not converted implicitly.

**Known boundary, documented in the docstring:** a write that bypasses numpy's protocol
(`.view(np.ndarray)[0] = v`, mutating `.base`) is not tracked on the adopted path. The
oracle and the device still agree — they both read the same buffer, whose epoch did not
move — but the change may not trigger a rebuild, so the BVH can lag. The contract is
*"write through the array's own indexing (or `np.copyto`), not through a raw view of it."*

### 2.2 `rt.Instance(geometry, transform=None, id=None, mask=0xFF)`

A four-field record: the geometry it references (`rt.Triangles` in v1), a 4×4 `float32`
**column-vector** world transform (identity when omitted), a `uint32` id the kernel sees as
`h.inst_id` (the instance's position in the scene when omitted), and a `uint32` mask
(`0xFF` when omitted; v1 does not expose ray-level masks).

**Contract.** `transform` is snapshotted on assignment (a 64-byte copy); assigning a new
matrix marks the instance dirty for a refit. The transform convention is `p' = M @ p`, the
same as every matrix in this package; USD's row-vector `GfMatrix4d` must be transposed by
the adapter.

### 2.3 `rt.Scene(instances)`

A host-side, lazily built, per-`(backend, device)` accelerated structure — the same
ownership model as `Image._bindings`. **Decision — no `build()` and no `update()` on the
user API.** The launch *is* the bookkeeping, via a three-tier reconciliation run before
every device launch (section 3).

**Contract — shared geometry is shared data.** Two `Scene`s may hold the same `Triangles`
or the same `Instance`; each builds its own BVH, but the bytes they read are one buffer
(on the adopted path) or two copies (on the copy path). This is gnp's own sharing rule:
sharing the object shares the content.

---

## 3. The launch-time reconciliation (single implementation point)

**Decision:** the scene check runs once, in `PyKernel`'s launch preparation, over every
`Scene` argument of the call — not per backend. The three facts it consults are all
constant-time (an object identity, two epoch integers, an instance version):

| Tier | Trigger | Action |
| --- | --- | --- |
| structure | `tri.indices` identity changed, `tri.vertices` reassigned to a new object, or the `Scene` is new | **rebuild** |
| geometry | `vertices.family.epoch` or `indices.family.epoch` moved (a protocol write) | **rebuild** |
| instance | only `Instance.transform` changed | **refit** |

Rules that make it reliable, not just present:

* **It runs on every launch**, so "forgot to call update" cannot exist — it is not a
  user-callable step whose omission leaves a stale BVH.
* **The first launch is the build**; there is no "not built yet" empty state.
* **It is per `(backend, device)`**: the same `Scene` on a second device builds a second
  structure the first time that device launches.
* **Structure changes are a new `Scene`.** Adding/removing instances or swapping a
  `Triangles` means constructing a new `Scene`; a `Scene` is a cheap host object whose
  structure only becomes device state at the first launch. The tier table above covers the
  in-place edits only.
* **Device build errors** (no OptiX runtime, out of memory) surface at the first use,
  matching the package-wide "a broken runtime fails where it is used" contract.

The reconciliation must read bytes through the gnp API (`_ensure_host_bytes()` before
reading, `to_device` for the upload), never `.view(np.ndarray)`, so an adopted array whose
newest bytes are on a device uploads correctly and the oracle sees the same bytes.

---

## 4. Kernel-side semantics (frozen)

### 4.1 Signatures

```python
trace(scene, origin, direction, tmin=1e-3, tmax=float("inf")) -> Hit
trace_any(scene, origin, direction, tmin=1e-3, tmax=float("inf")) -> bool
```

`scene` is a kernel parameter of type `rt.Scene`; `origin`/`direction` are
`pygf.float3` values. Ray-level `mask` is a **non-goal** in v1 (instance masks are kept);
a future version may add it as a trailing keyword without breaking the four positional
forms above.

**Decision -- the free functions are canonical, and `Scene.trace(...)` /
`Scene.trace_any(...)` are equivalent method sugar.** The host methods delegate to the
oracle; inside a kernel body the translator recognizes the Scene parameter (by the four
flattened arrays it produced) and lowers both spellings through the same builtin path,
including keyword `tmin`/`tmax`. This is one emitted traversal, not a second device
implementation.

### 4.2 The `Hit` record

| Field | Type | Meaning |
| --- | --- | --- |
| `hit` (also `if h:`) | bool | whether the ray intersected |
| `t` | float32 | ray parameter, `inf` on a miss |
| `position` | float3 | world-space hit point |
| `normal` | float3 | world-space geometric normal, face-forwarded |
| `prim_id` | uint32 | triangle index within its geometry; `0xFFFFFFFF` on a miss |
| `inst_id` | uint32 | the instance's `id`; `0xFFFFFFFF` on a miss |
| `uv` | float2 | barycentrics: `P = (1-u-v)P0 + uP1 + vP2` |

**Decision — the full set is frozen in v1.** It is the OptiX payload layout and the
formula all three loaders generate; a lean `trace_ids` is deferred until a measured
register-pressure need exists.

### 4.3 Semantics (pinned by the oracle)

| Rule | Definition |
| --- | --- |
| hit window | `tmin <= t <= tmax`, endpoints inclusive |
| miss | `hit=False`, `t=inf`, `prim_id=inst_id=0xFFFFFFFF`, position/normal/uv zero |
| face forwarding | `normal` is flipped to satisfy `dot(normal, direction) <= 0` |
| position | world space (instance transform applied) |
| triangles | nearest hit wins; exact ties are device-unspecified (oracle breaks them by lowest `prim_id`) |

---

## 5. Builtin registration and translator integration

**Decision — `trace`/`trace_any` are dual-sided builtins**, defined in
`kernel/builtins/trace.py`, listed in `builtins.__all__`, and given their device emission in
`kernel/device_builtins/rt.py`, exactly like `atomic_add`. The registry maps name ↔ object,
so `builtin_name_of` recognizes a call by the object it resolves to; a user's own
`def trace(...)` stays an ordinary device helper.

The `Hit` value is a synthesized record type in the translator (reusing the struct machinery
`objects.py`/`structs.py` already provides), so `h.t`, `h.prim_id`, and `if h:` translate as
ordinary member access and truthiness.

**Translator refusals** (each a `SyntaxError` positioned at the statement):

* a `trace`/`trace_any` call in a **host region** (above the first magic loop, between
  passes, or in the tail) — the host has no scene to traverse;
* a `trace`/`trace_any` call inside a **device helper** on a backend/context that cannot
  forward the scene handle (CUDA/OptiX promotes tracing helpers to continuation callables;
  HIP RT and Metal forward the hidden scene handle; the refusal is explicit where a shape is
  not supported);
* a `trace`/`trace_any` call inside a **`@graph` body** (OptiX's launch is not graph-capturable
  and the other backends have no graph accelerator node);
* an argument 0 that is not an `rt.Scene` parameter;
* **`opencl`** and any backend without an RT path — refused by name, pointing at the
  `python` backend for a serial reference.

**Construct-time refusals** (in `rt/`, before any launch): wrong dtype (naming the `astype`
spelling), wrong shape, an empty geometry, a non-4×4 transform, an id outside `uint32`.

---

## 6. Backend plumbing

| Concern | CUDA / OptiX | HIP / hiprt | Metal RT |
| --- | --- | --- | --- |
| structure | two-level AS (GAS + IAS) | `hiprtScene` | `MTLInstanceAccelerationStructure` |
| geometry | `optixBuildInput` triangles | `hiprtTriangleMeshPrimitive` | triangle geometry descriptor |
| instance | IAS instance | `hiprtGeomInstance` | instance descriptor |
| `trace` | `optixTrace` + synthesized payload | `hiprtSceneTrace` | `intersector::intersect` |
| `trace_any` | `optixTrace` hit flag (same payload/window) | any-hit query flag | `accept_first_intersection` |
| hit read | synthesized `__closesthit__` + one SBT record per instance | inline + auto-bound vertex buffers | inline + auto-bound vertex buffers |
| work-item id | `optixGetLaunchIndex` (raygen) | existing HIP launch | existing MSL dispatch |
| kernel args | params struct via SBT/constant | ordinary args + scene handle | ordinary args + `setAccelerationStructure` |
| build / update | `optixAccelBuild` / `UPDATE` | `hiprtBuildScene` / fast update | build command / refit |
| generated cache | `__optixcache__` + digest sidecar | `__hipcache__` | `__metalcache__` |

**Decision — inline trace model, and hit handling lives in the kernel body.** OptiX is
made to match hiprt/Metal by the package generating fixed `__closesthit__`/`__miss__`
programs (payload fill only) and a per-instance SBT; the user's kernel body *is* the raygen.
A consequence worth keeping: **trace depth is always 1** (every trace issues from raygen;
the synthesized hit programs never trace), so path tracing is a loop in the body. Per-material
SBT dispatch is explicitly not used — a kernel branches on `h.inst_id`/`h.prim_id` itself.

**Decision — the `_emit_nd_head` flat-fold is unchanged.** OptiX's launch index is plugged in
as the id source (total = `prod(domain)` on axis 0), and hiprt/Metal reuse the existing
launch paths plus a header include / accel-structure binding.

**OpenCL** has no ray-tracing extension here and is refused by name (section 5).

---

## 7. The `python` backend is the oracle

**Decision.** On the `python` backend, `trace`/`trace_any` run a brute-force host
implementation (nearest triangle / any occlusion over the scene's adopted-or-copied bytes),
so a CI machine with no GPU exercises every semantic. It is slow by design and correct by
construction; that is what makes it a test oracle rather than a second compilation.

**Contract — reads go through `_ensure_host_bytes()`.** `np.asarray` on a gnp array does
not sync, so the oracle must pull the family's newest bytes before scanning; otherwise it
would read stale host memory while a device holds newer content.

---

## 8. Cache identity

**Decision — a `Scene`'s composition enters the kernel's identity in v1 only through the
per-backend structure it binds** (the scene is a launch argument like an `Image`; the kernel's
*C signature* carries the handle type, not the scene's contents). No scene content is part
of `_source_signature`/`_c_name` in v1. (v2's custom primitives must fold a manifest into the
cache key because the intersect functions compile into the kernel's module; the hook point is
named here so v2 does not have to invent it.)

---

## 9. Delivery order (each step independently verifiable)

| Step | Content | Verification | Depends on |
| --- | --- | --- | --- |
| **M0** | `rt/` package: `Triangles`/`Instance`/`Scene`, validation, adopt-or-copy, version/dirty state, reconciliation state machine (host only) | pure host tests, no device | — |
| **M1** | python oracle: `trace`/`trace_any`, `Hit` semantics, field-by-field tests against numpy references | all CI | M0 |
| **M2** | builtin registration + translator recognition/refusals + `Hit` record type | refusal tests, generated-source checks | M0 |
| **M3** | HIP/hiprt device path (thinnest real path) | parity with oracle | M1–M2 |
| **M4** | Metal RT (verified on a Mac) | parity with oracle | M1–M2 |
| **M5** | CUDA/OptiX (PTX → pipeline(maxTraceDepth=1) → SBT, params launch) | parity with oracle | M1–M2 |
| **M6** | `examples/21_rt_whitted.py` + examples-harness backend table | end-to-end | all |

M0–M2 need no hardware, so the contract is pinned before the first device path. M3 is
first on hardware because it is the smallest binding that proves the unified semantics
against the oracle; M5 is last because its pipeline complexity would otherwise stall the
feedback loop.

**Status of delivery:** M0–M2 and M5 landed; M3 (HIP RT) landed and verified on the
development AMD GPU; M4's Metal implementation landed in source but remains
hardware-unverified on the Windows development machine (capability probe/named refusal and
skip-aware tests); M6's tracing example suite is covered by `examples/26_rt_*`,
`examples/27_rt_shadow_rays.py` and `tests/test_rt_cross_backend.py`.

**M0 is committed to the full adopt-or-copy rule** (not "copy first, adopt later"): the
dirty-tracking tests would otherwise have to be rewritten.

---

## 10. Test matrix

* **`tests/test_rt_scene.py`** (host only): adopt path (`gnp` contiguous → same object,
  no copy), copy path (plain / float64 / non-contiguous view / list), dtype refusal names
  the `astype` spelling, shape/empty validation, transform snapshot + dirty, id range,
  shared-geometry semantics.
* **`tests/test_rt_reconcile.py`** (host only): the three tiers — structure → rebuild,
  epoch → rebuild, transform-only → refit — driving the state machine through fake
  backends; "first launch is the build"; per-`(backend, device)` separation.
* **`tests/test_rt_oracle.py`** (python backend): every `Hit` field against a numpy
  reference, miss values, window endpoints, face forwarding, `trace_any`, ties broken by
  lowest `prim_id`.
* **`tests/test_rt_refusals.py`**: host region, device helper, `@graph` body, non-`Scene`
  argument 0, opencl-by-name — each with its positioned message.
* **`tests/test_rt_devices.py`** (`gpu_backend`-parameterized): kernel text parity with the
  oracle on every device that probes one; skipped (visibly) where none does.

---

## 11. Decisions taken (summary)

1. Two traversal functions plus `Scene` method sugar and the first-class `Ray` record
   (`Hit` remains the frozen result record).
2. Full `Hit` frozen in v1.
3. `Triangles` (a triangle build input), not `Mesh`.
4. No `build()`/`update()`; launch-time reconciliation in three constant-time tiers.
5. `Triangles` adopts a contiguous `gnp.ndarray` and copies everything else; dtype exact.
6. Shared objects share content (gnp's rule); structure change = a new `Scene`.
7. Inline trace model; hit handling in the kernel body; OptiX synthesized to match.
8. `python` is the oracle; OpenCL refuses by name.
