# Custom primitives (`Prim`, `PrimHit`, `dirty`): landed v2 contract

**Status:** landed. Pinned by `tests/test_rt_custom_primitives.py`,
`tests/test_rt_custom_primitives_cache.py`, `tests/test_rt_custom_primitives_backends.py`
and `tests/test_rt_custom_primitives_metal_source.py`; example
`examples/28_rt_custom_primitives.py`. Recorded 2026-12-17.

## User-facing model: a `Prim` base class, duck-typed

A custom primitive is an ordinary Python object with three methods:

```python
class Prim:
    """Base class for custom primitives; duck typing is accepted without inheriting."""

    dirty: bool = False

    def update(self) -> None:
        """Mark this primitive changed so the next launch rebuilds its structure."""
        self.dirty = True

    def bounds(self):
        """Host-side AABB: return (lower, upper), each a float3/numpy row."""
        raise NotImplementedError

    def intersect(self, ray: Ray) -> "PrimHit | None":
        """Device-side closest-hit test."""
        raise NotImplementedError

    def any_hit(self, ray: Ray) -> bool:
        """Device-side occlusion test (shadow rays, alpha/cutout)."""
        raise NotImplementedError
```

* `bounds()` is **host-side**: Scene reconciliation calls it when building/rebuilding the
  acceleration structure. It returns `(lower, upper)` in the primitive's local space.
* `intersect()` and `any_hit()` are **device-side** callbacks: the translator compiles
  them per backend (OptiX custom intersection / any-hit programs, HIP RT custom
  intersector callbacks, Metal intersection functions) and the Python backend calls the
  methods directly as the oracle.
* **Inheritance is optional.** `Instance` / `Scene` accept any object with callable
  `bounds`, `intersect` and `any_hit`; `Prim` only supplies defaults and documentation.

Example:

```python
class Sphere(rt.Prim):
    def __init__(self, center, radius):
        self.center = np.asarray(center, np.float32)
        self.radius = float(radius)
        self.dirty = True

    def bounds(self):
        r = self.radius
        return self.center - r, self.center + r

    def intersect(self, ray):
        # ray is an rt.Ray with origin, direction, tmin, tmax
        ...
        if not hit:
            return None
        return rt.PrimHit(t=t, normal=local_normal, uv=(u, v))

    def any_hit(self, ray):
        return self.intersect(ray) is not None
```

A non-subclass object works the same way if it defines those three methods.

## `PrimHit` vs `Hit`

`PrimHit` is the **local** result a primitive's `intersect()` returns; `Hit` remains the
full, uniform record `trace()` returns to kernels.

| record | fields | owner |
| --- | --- | --- |
| `PrimHit` | `t`, `normal`, optional `uv`/attributes | primitive callback |
| `Hit` | `hit`, `t`, `position`, `normal`, `uv`, `prim_id`, `inst_id` | framework |

The framework fills the complete `Hit` from `PrimHit`, the ray, and the instance context:

* `position = ray.origin + ray.direction * t` (world space);
* `normal` and `uv` transformed from primitive-local space to world space per the
  unified `Hit` contract (including face-forwarding rules);
* `prim_id` = the primitive's index within its instance's primitive list;
* `inst_id` = the `Instance.id`;
* `hit = 1.0` for a returned `PrimHit` inside `[tmin, tmax]`, `hit = 0.0` for `None` (miss).

`any_hit()` returns only `bool`; it never constructs a `PrimHit`.

## Scene / Instance spelling

`Instance`'s geometry slot accepts a `Triangles`, a single `Prim`, or a sequence of
`Prim`s (one instance transform/id shared by all primitives in the list; `prim_id` is
the list index):

```python
scene = rt.Scene([
    rt.Instance(Sphere([0.0, 0.0, 0.0], 1.0), id=0),
    rt.Instance([Sphere([2.0, 0.0, 0.0], 0.5), Box(...)],
                transform=move, id=1),
])
```

Kernel usage stays unchanged:

```python
@kernel
def render(out_image, scene, ...):
    for y, x in np.ndindex(out_image.shape[0], out_image.shape[1]):
        ...
        h = scene.trace(ray)
        blocked = scene.trace_any(shadow_ray)
```

`Triangles` stays the fast triangle path; `Prim` is the custom-geometry path, and both
feed the same `trace` / `trace_any` builtins and `Hit` contract.

## Dirty and rebuild policy

The user explicitly marks a changed primitive:

```python
sphere.center = new_center
sphere.update()           # sets dirty = True; next launch rebuilds
# or directly:
sphere.dirty = True       # next launch rebuilds; geometry data and AABB are refreshed
```

* `Prim.dirty` is a boolean; `True` means the scene's acceleration structure (and any
  device primitive data) must be rebuilt before the next launch.
* `Prim.update()` is the base class's convenience method: calling it simply sets
  `self.dirty = True`. Duck-typed primitives may call `prim.update()` if they provide it,
  or simply assign `prim.dirty = True`.
* A newly constructed primitive may start with `dirty = True` (its first scene build
  happens anyway on first launch).
* Scene reconciliation checks the primitives of an instance for `dirty is True` and
  returns `Action.REBUILD` for the affected device structure; after the rebuild the
  framework clears the flag to `False`.
* If the same primitive object is shared by multiple scenes/devices, consumption must be
  tracked so one scene's rebuild does not hide the change from another scene/device
  (record whether the dirty epoch was consumed per cached state; do not let one build
  silently clear another backend's pending rebuild).
* Changing only an `Instance.transform` still follows the existing transform-refit path;
  changing primitive data/callbacks requires `dirty = True` and rebuilds.
* Callback source/identity is part of the compile manifest and cache key (`docs/rt-plan.md`
  section 8: custom primitive intersections compile into the kernel module, so a callback
  or class-code change must produce a new kernel/program identity).

## Implementation notes

1. **Host scene binding**
   * `Instance` accepts `Prim` / sequence of duck-typed prims and validates the three
     callable methods.
   * Reconcile builds AABBs by calling `bounds()` on the host, uploads the primitive data
     the device callbacks read, and constructs the backend's custom-primitive
     acceleration structure.
   * Per-backend cache/state stays under `Scene`'s existing `(backend, device)` binding
     model; `dirty` participates in reconciliation.
2. **Translator / device data**
   * A `Prim` instance's attributes read by `intersect`/`any_hit` are packed into a
     per-primitive device record (or SoA arrays), using the existing object-to-structure
     machinery; unsupported Python dynamic state is refused with a positioned error.
   * `bounds` does not need device translation (host call). `intersect` / `any_hit`
     methods are translated per concrete primitive class; heterogeneous lists dispatch by
     primitive index to the right class's callback.
   * Local-space ray/hit convention and `Instance.transform` handling are handled once in
     the shared wrapper so every backend (and the oracle) agrees on world-space `Hit`.
3. **Backend mapping**
   * CUDA/OptiX: the per-scene primitive traversal helper is compiled into the generated
     OptiX raygen program (a degenerate triangle GAS is supplied when a scene has only
     custom primitives); the same helper runs in the linear CUDA fallback kernel.
   * HIP RT: the same callbacks/traversal helper compile in the ordinary HIP kernel path
     linked with HIP RT; triangle geometry still uses HIP RT's scene.
   * Metal: generated MSL callback/helper source in the compute kernel (C++14 parse-checked
     off macOS; hardware-unverified), with the same triangle intersector for triangles.
   * Python: call `bounds`, `intersect`, `any_hit` directly (oracle reference).
   * OpenCL: named refusal when no RT path exists.
4. **Built-in primitives**
   * `rt.Sphere` (`pygpgpu/rt/sphere.py`) implements the same `Prim` interface on the host
     and device while preserving the same `PrimHit`/`Hit` semantics.

## Tests added (landed)

* Host oracle with subclassed and duck-typed `Prim`s: hit/miss, `tmin/tmax`,
  `any_hit`, transforms, `dirty` rebuild trigger.
* Kernel body using `scene.trace(ray)` / `scene.trace_any(ray)` on Python, linear CUDA,
  OptiX, HIP RT and Metal (where available), comparing every `Hit` field with the oracle.
* Mixed primitive lists (different classes in one instance), `prim_id` / `inst_id`
  mapping, and `Prim` dirty rebuild after mutating attributes.
* `bounds()`/`intersect()`/`any_hit()` refusal tests for unsupported Python state and
  missing methods.
* Cache identity test: changing a callback body/class source creates a new program/cache
  entry, not a stale hit.

## Landed implementation summary

* **Host model and packing** (`pygpgpu/rt/prim.py`, `prim_manifest.py`, `prim_pack.py`):
  `Prim`, `PrimHit` (with the internal `_hit` presence word), duck-typed validation,
  `Instance` geometry normalization (`Triangles`, one `Prim`, or a sequence), and the
  `Scene` per-`(backend, device)` pack/refit/rebuild cache. `bounds()` is called only on a
  rebuild; transform-only edits refit the inverse matrices and world bounds. Dirty epochs
  are per primitive and consumed per cached state, so clearing `dirty` after one device or
  scene rebuild never hides the change from another cached state. Built-in `rt.Sphere`
  (`pygpgpu/rt/sphere.py`) uses the same contract.
* **Manifest and cache identity**: each primitive class contributes its callback code
  digests and packed attribute schema to the scene manifest; the manifest digest is folded
  into the kernel cache key and C kernel name, so callback/class source edits compile a new
  callback/helper/kernel instead of reusing a stale binary.
* **Host oracle** (`pygpgpu/rt/oracle.py`, `oracle_prims.py`): calls `bounds` never during
  traversal, `intersect(ray)` / `any_hit(ray)` directly in local space, and fills the
  world-space `Hit` (normal via inverse transpose, face-forwarded, position from the world
  ray, `prim_id` = list index, `inst_id` = instance id).
* **Device translation** (`kernel/translator/rt_prims.py`, `rt_prim_code.py`): each
  concrete primitive class's `intersect` and `any_hit` methods compile to device callbacks;
  scalar attributes pack into a per-class structured row (vectors as `float3`/`float2`
  members), ndarray attributes into per-primitive rows with runtime `shape` parameters fed
  from the manifest. `PrimHit(...)` lowers to the device structure, `return None` to the
  zero record, and `is None`/`is not None`/truthiness test the `_hit` word. A generated
  per-scene traversal helper transforms world rays to primitive-local space, dispatches by
  class id, and fills the uniform `Hit` record in world space. Heterogeneous lists dispatch
  to different class callbacks per primitive index.
* **Backends**: CUDA lowers the helper into both the OptiX raygen program (with a
  degenerate GAS placeholder when a scene has only custom primitives) and the linear CUDA
  fallback; HIP compiles the same callbacks in the ordinary HIP kernel path linked with
  HIP RT; Metal emits the MSL callback/helper source (parse-checked as C++14 off macOS and
  hardware-unverified there); OpenCL refuses by name; Python calls the methods directly.
* **Skip-aware coverage**: backend tests parameterize over Python plus available device
  backends, OptiX and forced linear CUDA are pinned separately, unavailable Metal skips
  with the capability reason, and OpenCL's named refusal is pinned.
