# Handoff: defect-reference fixes for PyGPGPU

## Where we are

The task: fix the defects recorded in `docs/kernel-and-graph-reference.md`
(G-01..G-17 for `@graph`, K-01..K-16 for `@kernel`). Read AGENTS.md first
(hard rules: English only, 500-line ceiling, Any budget, `python check.py`
must stay green, tests cover all backends via `gpu_backend`).

The user confirmed these semantic decisions:
- **G-10**: module constants must be RE-READ every call (like `@kernel` does),
  NOT frozen. NOT YET IMPLEMENTED.
- **G-11**: `launch().result()` must deliver the return value. DONE.
- **G-14**: classmethod graphs must work. DONE.
- **K-04**: refuse racy loop-carried array dependencies at translation time.
- **K-13**: document as a limit (device has no exception channel). DONE.
- **K-14**: add device refusals where feasible; python backend stays as-is
  (oracle is python's, not the device's). NOT YET DONE.

## Commits landed (newest first)

1. `de2fb71` — doc: remove K-10/K-11 rows/sections
2. `81666c6` — K-10 + K-11 (param_kinds.py, call_defaults.py)
3. `a79e857` — K-12 + K-01 (zero-length skip, INT32 overflow refusal)
4. `ede5acd` — G-11 + G-14 (future delivery, classmethod unwrap)
5. `0b0ed8f` — AGENTS.md updates for G-13/15/16 + G-17
6. `94fd707` — G-13 + G-15 + G-16 (numpy reading, file lines, causes)
7. `3bd693a` — G-06 (per-executor launch lock)
8. `84a5f2b` — doc: G-05 updates
9. `b7708da` — G-05 (gnp args use the array's own device copy)
10. `b92430b` — G-04 (bracket-vs-domain coverage)
11. `cbb693b` — G-08 + G-03 + G-09 + G-12 (build vet)
12. `6aeeccd` — G-01 + G-02 + G-07 (compile-only warm-up, dtype match)
13. `d276e70` — initial doc commit

## Defects FIXED (rows/sections already removed from the doc)

G-01 G-02 G-03 G-04 G-05 G-06 G-07 G-08 G-09 G-11 G-12 G-13 G-14 G-15 G-16
K-01 K-10 K-11 K-12

## Defects RECORDED, not fixed (rows/sections stay in the doc)

- **G-17** (S1): a creation's device buffer is never initialized — `np.zeros`
  reads uninitialized memory. NOT YET FIXED. Fix: executors zero the buffer
  (or fill from `plan.creation_fill`) once at instantiation.
- **G-10** (S3): module constants frozen on device, re-read by the oracle.
  User wants RE-READ semantics. NOT YET FIXED.
- **K-02..K-09, K-13, K-14, K-15, K-16**: not yet fixed.
- **K-13** is a documented limit (no exception channel on device) — the note
  is already in the doc, no code change needed.
- **K-14** needs device refusals added where feasible.

## Remaining work, in order

### 1. G-10: module constants re-read every call

This is the biggest remaining item. The plan records `arg_consts` (a
build-time scalar snapshot) and the executors fill the slot from the
snapshot. The oracle re-reads the module constant each call. The fix:

- `graph/literals.py` `LiteralFolder.literal_object()` folds `SCALE`,
  `W / 4`, etc. into build-time values. The build-time *folding* of `if
  DEBUG:` stays (it decides the topology); what changes is the call-site
  scalar.
- `GraphNode.arg_consts` currently stores the FOLDED value. Change it to
  store the fold's *provenance* (the AST expression) alongside the value.
- Each executor's scalar fill (`_fill_scalar` path) re-reads the constant
  from the graph function's globals when the provenance names a module
  global, instead of using the frozen value. A literal (`2.0`) stays
  frozen (python would too — a literal cannot change).
- The oracle already re-reads; no change there.
- The executor cache key (`_signature_of`) does NOT carry constant values
  (except on opencl where `_signature_of_frozen` does — opencl bakes
  scalars into the recording, so a changed constant re-instantiates, the
  same answer with one more recording).
- Test: define `SCALE = 2.0`, call the graph (device answers 2.0), change
  `SCALE = 5.0`, call again (device answers 5.0, oracle too).

Cost: touches `graph/literals.py`, `graph/plan.py` (GraphNode), all three
executors' scalar-fill paths, and `graph/arguments.py` (the binder that
snapshots). ~2-3 hours with tests.

### 2. K-02/K-03/K-05: race refusals in the magic loop

The doc's section 4.2 status table rows need updating after these. The
existing refusal machinery:

- `_visit_augassign` already refuses a racy `arr[f(i)] op= value` when the
  race-free proof fails and there is no atomic counterpart (`total = total
  + x[i]` is refused by `_non_atomic_writes` in phases.py).
- K-02: `v = v * 2` where `v` is a scalar PARAMETER — the rebind is per
  work item silently. Fix: in `_visit_assign` (assign.py), when the magic
  loop is being translated and the target is a scalar parameter
  (`self._lookup(target.id)` is a scalar DeviceType, not a pointer), refuse
  with "a scalar rebound inside the magic loop is per work item -- a
  carried scalar (`v += x[i]`, read after the loop) is the spelling that
  shares one location".
- K-03: `out[i] = acc` where `acc` is a carried slot — the read races with
  the atomic update. Fix: in `_visit_assign`, when the value reads a
  carried slot inside the loop, refuse with the reason.
- K-05: `p.mass = x[i]` — a plain store to a receiver member races. Fix:
  in `_visit_assign`'s member-store path (assign.py line ~144), refuse
  when inside the magic loop (the store lands in one struct pointer shared
  by every work item). The refusal message should name the race.

All three are translation-time refusals; no device code changes. Tests
follow the existing refusal test pattern (`test_kernel_signature_kinds.py`
style: `pytest.raises(SyntaxError, match=...)`).

### 3. K-04: racy loop-carried array dependency

`out[i + 1] = out[i] + 1` or `x[i] = x[i + 1]` — a write to one element
and a read from a different element of the same array. Fix: in
`_visit_assign`, when the target is a subscript on an array parameter and
the value reads a subscript on the SAME array with a DIFFERENT index
expression, refuse. The proof is textual (compare the two index
expressions after translation); `out[i] = out[i] * 2` (same index) stays
legal; `out[idx[i]] = out[idx[i]] * 2` stays legal. `out[i + 1] = out[i]`
refuses. The refusal names the race.

### 4. K-06: input written above the loop is lost on the device

`k(x, out): x[0] = 10.0; for i in ...: out[i] = x[i]` — the host region
runs on the caller's array, but the upload happens BEFORE it. Fix: in
`_phase2` (`_build_launch`), the host-region run (`_host_region_values`
discovery) must run before the upload. The host region's own writes
already land in the caller's array (they are python stores); the upload
that follows then carries them. The fix is likely to reorder the host
region execution before the `_bind_images`/upload step in `_phase2`, or
to mark the written array dirty so the upload picks it up. Check
`_phase2.py` for the upload flow.

### 5. K-07: kernel_import wrong-dtype pointer converts silently

A handwritten OpenCL kernel declared `float*` accepting a float64 array
converts and loses precision. Fix: in the kernel_import wrapper's argument
check (`kernel_import/` or `opencl/oop/kernel/_kernel_args.py`), when a
pointer argument's dtype doesn't match the declared type, refuse with the
types named. AGENTS.md says the Metal path already refuses; make OpenCL
(and CUDA/HIP if applicable) match.

### 6. K-08: inline block's local assignment after its loop lost

`total = 5.0` inside an `inline` block binds the block's own local. Fix:
either write back (like the carried-slot path) or refuse. The doc says
"It should be refused (the block already refuses `nonlocal`) or written
back." Refusing is simpler — find where the inline block walks its body
and refuse a local assignment after the last loop.

### 7. K-09: `obj.count += 1` in the loop is atomic over the member

The user said "或者把 K-09 做成原子操作" — the reference doc's 4.2 row
currently says **compiler error**; my doc edit in `rewrite_doc4.py`
already changed the row to `supported (atomic over the member)` but the
CODE has not been changed. Fix: in `_visit_augassign`'s member-store path
(augassign.py), when the target is a receiver member and the operation
has an atomic counterpart, emit the atomic (the member is a field of the
struct pointer every work item shares — the same shape `global X += 1`
already handles via `_emit_atomic_update` with `pointer_code`).

### 8. K-15: magic loop variable undefined after the loop on the device

`for i in range(...): ...` then `out[0] = i` — the tail runs on the host
where `i` was never bound. Fix: in the host-region scan (or in the
translator's tail construction), detect that the tail reads a name that is
only bound by the magic loop's target, and refuse with "the magic loop
variable is undefined after the loop on the device -- the tail is host
code". The scan can check: tail reads a name in `work_item_indices` (the
loop's own target names) that is not a carried slot.

### 9. K-16: creation sized with `int(...)` raises IndexError instead of the message

AGENTS.md documents: refused with "'tmp' cannot be created here: ...
could not be evaluated on the host". The refusal exists but an
`IndexError` escapes first. Fix: find where the creation-shape evaluation
runs (`_is_creation_shape`/`_is_host_evaluable` in `decorator.py` or
`host_regions.py`) and wrap the `x.shape[0]` read so an `IndexError`
becomes the documented message.

### 10. K-14: device refusals where feasible

The user said: add device refusals where the device can carry them,
document the rest; python backend stays permissive. The doc's section 4.4
lists the spellings: `x.shape[-1]`, `x.size`, `x.ndim`, `a[i][j]` on 2-D,
`zip(a, b)`, a `dict` argument, a 2-D argument for a body that indexes one
axis. Some of these are already refused by the translator (zip, dict);
check each and add the missing refusals, then update the doc rows.

### 11. G-17: creation buffer never initialized

The executors allocate the graph-lifetime buffer with the driver's raw
allocator and never write a byte. Fix: after allocating a creation's
`GraphBuffer` in each executor (`cuda/oop/graph_exec.py`,
`hip/oop/graph_exec.py`, `opencl/oop/graph_record.py`), zero the buffer
(or fill it from `plan.creation_fill[created.name]`). One write at
instantiation, not per call.

## After all fixes

Run `python check.py` (must be all green), the graph test package
(`tests/test_graph_defects/`), and the kernel test package
(`tests/test_kernel_*.py`). Then remove the fixed rows/sections from the
defect reference with the per-section-bounds pattern (NEVER over-wide cuts
-- see the handoff warning below), and update AGENTS.md's relevant
bullets.

## CRITICAL: the scripted-edit trap

While fixing G-13/G-15/G-16, a `text.index()` + slice removal deleted
every `@kernel` section (4-6) from the defect reference because the end
anchor matched an EARLIER occurrence than intended. Commit `a79e857`
restored them from git and re-applied with per-section bounds. The lesson:
**when removing a section, locate the start anchor, then locate the NEXT
known anchor AFTER it (not before), and verify the removed text contains
exactly the expected section body** (assert a distinctive phrase from the
section is in the removed text, assert nothing from the next section is).
Always verify with `python list_anchors.py`-style anchor counting after
each removal.

## Test file layout for defect fixes

- `tests/test_graph_defects/` — the graph defect tests, split by subject:
  warmup, coverage, build_refusals, arguments, gnp_args, return,
  classmethod, messages, threads.
- `tests/test_kernel_zero_length.py`, `tests/test_kernel_domain_limit.py`,
  `tests/test_kernel_signature_kinds.py` — the K fixes so far.
- New K tests go in `tests/test_kernel_race_refusals.py` (K-02/03/04/05),
  `tests/test_kernel_host_region_fix.py` (K-06), etc.

## The probe environment

The dev machine has cuda:0 (RTX 4070), hip:0 (gfx1036), opencl:0-2 (pocl
CPU). All three device backends run tests. The `gpu_backend` fixture
parameterizes; tests that need a specific backend use
`if gpu_backend not in ("cuda", "hip", "opencl"): pytest.skip(...)`.

## User's confirmed semantic decisions (repeated for the next session)

1. G-10: re-read every time (like @kernel).
2. G-11: correct return value. DONE.
3. G-14: classmethod graphs supported. DONE.
4. K-04: refuse at translation when read/write indices differ.
5. K-13: document only, no code fix. DONE (note already in doc).
6. K-14: device refusals where feasible, python backend permissive.
