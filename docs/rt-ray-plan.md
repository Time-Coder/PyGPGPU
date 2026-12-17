# `rt.Ray` as a first-class record: landed design

**Status:** landed. `rt.Ray` is a 32-byte ctypes structure shared by host and device, with
`trace(scene, ray)` / `scene.trace(ray)` and `trace_any` overloads preserving the
origin/direction shorthand. Pinned by `tests/test_rt_ray.py` and the cross-backend suite.

## Landed shape

* `pygpgpu/rt/hit.py` declares `Ray` as a ctypes record: `origin`/`direction` (`float3`),
  `tmin`/`tmax` (`float`), default `1e-3` / `+inf`; host properties return numpy float64
  arrays and `at(t)` returns the point along the ray.
* `rt/oracle.py` and `Scene.trace`/`trace_any` unwrap a Ray's four fields; an explicit extra
  window with a Ray is refused (`a Ray carries its own ...`).
* The translator constructs `Ray` through the ordinary structure path and lowers a Ray
  overload of `trace`/`trace_any`/`scene.trace`/`scene.trace_any` by unpacking the record's
  four fields into the same internal traversal representation the shorthand uses. This works
  on CUDA (linear and OptiX), HIP RT, Metal Ray Tracing and the interpreter oracle.
* Local Ray values stay local device structures; helpers can receive a Ray through the
  ordinary structure argument path. Host-bound Ray kernel arguments are not required by the
  v1 cross-backend contract (the generic structure-pointer path remains available).

## Goal

Make `Ray` a host/device value type (a structure/record, mirroring `Hit`), so kernel
bodies can build rays once and pass them around, and let `trace`/`trace_any` accept a
Ray as an overload while keeping the existing `(origin, direction, ...)` spellings.

Target spelling:

```python
ray = Ray(origin, direction)                          # tmin/tmax defaults
shadow = Ray(hit.position + hit.normal * 5e-3,
             light_dir, tmax=light_distance)
hit = scene.trace(ray)
blocked = scene.trace_any(shadow)
```

The existing spellings stay valid:

```python
trace(scene, origin, direction, tmin=1e-3, tmax=inf)
scene.trace(origin, direction, ...)
scene.trace_any(origin, direction, ...)
```

`Ray` should not *replace* the origin/direction shorthand; the two forms are overloads
lowered through the same builtin path.

## Record layout

A fixed ctypes structure shared by host and device, like `Hit`:

| field | type | meaning |
| --- | --- | --- |
| `origin` | `float3` | ray origin |
| `direction` | `float3` | ray direction (not normalized; `t` keeps the caller's parameterization) |
| `tmin` | `float` | inclusive lower bound; default `1e-3` |
| `tmax` | `float` | inclusive upper bound; default `inf` (device window stand-in as today) |

Notes to settle during implementation:

* `Ray` currently stores numpy arrays in `__slots__`; the host API (`Ray(origin,
  direction, tmin, tmax)` and `at(t)`) must keep accepting Python sequences / numpy
  values and return a usable position. A ctypes-backed record with custom construction
  and an `at` method is one option; a plain Python class mapped to a registered record
  is another. Pick one and keep it consistent on host and on the Python backend.
* `float3` inside a structure is naturally aligned (align 4, size 12) in CUDA and in
  ctypes, so the record layout has no padding surprise; verify `ctypes.sizeof` against
  the generated C struct.
* Decide whether a Ray passed as an explicit `tmin`/`tmax` argument to `trace` is
  rejected, or the call-site window overrides the record's fields. The simplest
  contract: a Ray carries its window; use the fields as written, or add an explicit
  override only if a real use appears.

## Work items

1. **Record and host/Python-backend API (`pygpgpu/rt/hit.py`, `rt/oracle.py`)**
   * Give `Ray` the shared record layout and keep `Ray(origin, direction, tmin=1e-3,
     tmax=inf)` plus `at(t)` working on the host.
   * Add `Ray` overloads to `rt.oracle.trace`/`trace_any` and
     `Scene.trace`/`Scene.trace_any`: when the argument is a Ray, read
     `origin`/`direction`/`tmin`/`tmax` from the record.
   * The Python backend runs the body as written, so its `Ray` construction and
     `scene.trace(ray)` calls must work without device translation.

2. **Translator (`translator/rt_trace.py`, `translator/structures.py`, calls)**
   * Register a `Ray` constructor lowering in a kernel body: positional/keyword
     `origin`/`direction`/`tmin`/`tmax`, with omitted window fields filled by the same
     defaults the shorthand uses (`1e-3f` / the unbounded float32 value).
   * Lower field reads (`ray.origin`, `ray.direction`, `ray.tmin`, `ray.tmax`) through
     the ordinary structure-member path; a local `Ray` should stay a local C struct.
   * Add overload detection in `_emit_trace_builtin` (or a small binder in front of it):
     when the ray argument translates to the Ray record type, unpack its fields into
     the same internal representation the origin/direction form produces; both feed the
     linear CUDA traversal and the OptiX `optixTrace` lowering unchanged.
   * Reject a Ray whose type cannot be resolved statically, with a positioned error.
   * Decide whether a `Ray` expression can be passed to a device helper (by value or
     pointer) and whether `Ray` fields are mutable in a body (`ray.tmax = ...`); pin
     the chosen rule with tests.

3. **OptiX / linear CUDA lowering**
   * No new backend program is needed: once the Ray's four fields are unpacked, the
     existing linear helper and OptiX raygen helper receive the same origin,
     direction, tmin and tmax as the shorthand path.
   * Confirm a Ray constructed inside the raygen body stays a local struct (or folds
     into scalar registers) and does not add a Params field.

4. **Optional: Ray as a kernel/host-bound argument**
   * Defer unless needed: passing a `Ray` from the host as a kernel parameter requires
     the generic structure-argument binding/Params field support (`ctypes.Structure`
     pointer or by-value record) and the OptiX Params schema. Start with Ray
     constructed inside the kernel body; add host-bound Ray only when a use case asks
     for it.

5. **Tests (`tests/test_rt_ray.py` or beside `tests/test_rt_scene_methods.py`)**
   * Host `Ray` construction, fields, `at(t)`, and `scene.trace(ray)`/`trace_any(ray)`
     against the oracle.
   * Kernel body constructing `Ray(origin, direction)` and `Ray(origin, direction,
     tmin=..., tmax=...)`; `scene.trace(ray)` and `trace(scene, ray)` produce the same
     hits/misses/windows as the shorthand on Python, linear CUDA and OptiX.
   * Reuse one Ray for multiple calls; shadow-ray window via `tmax=...`; ray built
     from a hit (`hit.position + hit.normal * eps`).
   * The shorthand `scene.trace(origin, direction, ...)` remains unchanged.
   * Refusals: wrong field/argument shapes, unsupported positioning of a window.

## References

* Companion landed designs: `docs/rt-callables-plan.md`,
  `docs/rt-optix-binding-gaps.md`, `docs/rt-backends-plan.md`.
* Current implementations: `pygpgpu/rt/hit.py`, `pygpgpu/rt/scene.py`,
  `pygpgpu/rt/oracle.py`, `pygpgpu/rt/hiprt_scene.py`, `pygpgpu/rt/metal_scene.py`,
  `pygpgpu/kernel/translator/rt_trace.py`, `pygpgpu/rt/optix_kernel_params.py`.
