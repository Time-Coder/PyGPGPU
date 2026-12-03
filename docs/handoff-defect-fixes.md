# Handoff: defect-reference fixes for PyGPGPU

## Where we are

The task: fix the defects recorded in `docs/kernel-and-graph-reference.md`
(G-01..G-17 for `@graph`, K-01..K-16 for `@kernel`). Read AGENTS.md first
(hard rules: English only, 500-line ceiling, Any budget, `python check.py`
must stay green, tests cover all backends via `gpu_backend`).

## State after the second session (2026-12)

Every recorded defect is FIXED. K-17 (newly discovered in this session) is
fixed too; only K-13 stays in the doc as a documented limit (no exception
channel on device; no code change needed).

What the second session fixed, one commit each (tests on every backend):

- **K-17** — FIXED: `_bind_omitted_defaults` (in
  `translator/call_defaults.py`, beside the extracted
  `_assemble_call_arguments`) counts the DECLARED parameters the call feeds --
  `len(args)` plus the declared-but-separately-fed leading ones (a method
  helper's receiver travels through `self_param`; a descriptor accessor's own
  receiver is skipped via `leading_skips`) -- instead of the plain `len(args)`
  that refused a method call's last supplied argument as omitted. A None
  default (`owner=None` of a descriptor `__get__`) stays unbound instead of
  failing `infer_ctype`. Three more halves fixed beside it: the receiver-code
  insertion no longer fires for calls that name no receiver (a plain helper, a
  descriptor accessor) -- 81666c6 had dropped the `self_param` guard and made
  every such call from a method kernel one argument too long;
  `_device_func_name` sanitizes a nested definition's full qualname chain into
  the device name (the bare `sample` collided between `Base.sample` and
  `Derived.sample` in one function body, so a `super().sample(...)` call
  reached the override's own body -- infinite recursion,
  CUDA_ERROR_ILLEGAL_ADDRESS at the first launch); and the caller's discovered
  attributes forward in every call shape (`self_types =
  dict(self.self_attr_types)`), which chains a class-attribute read through a
  receiver handed to a plain helper. Pinned by
  `tests/test_kernel_method_helpers.py`.

What the second session fixed, one commit each (tests on every backend):

- **K-02/K-03/K-05** — the per-item race refusals: `translator/per_item.py`
  (`_PerItemStateMixin`), one scan per body slice in `_translate_magic_loop`
  (`_scan_per_item_state`); the read refusal fires in `_visit_name`
  (`_refuse_per_item_read`), the parameter-store refusal in
  `_visit_assign`/`_visit_augassign` (`_refuse_per_item_parameter_store`),
  the member-store refusal in `assign.py`. Exemptions that keep pinned
  behavior legal: a full overwrite inside the body (the per-item
  accumulator), a `return`'s own value (`_in_return_value`), the RMW's own
  self-reference (`_per_item_suppressed_read`), a launch-wide guard
  (`_store_is_guarded`).
- **K-04** — `_refuse_cross_element_read` (same file): a write to one
  element that reads another of the SAME parameter array refuses; the proof
  is textual (same AST for the two index expressions). Guards: try/except
  around `_array_name` (nested members and call results have no name), and
  only pointer arrays fire (a private `bodyarr` is the item's own).
- **K-09** — `translator/member_atomic.py` (`_MemberAtomicMixin`): an
  augmented member update emits the device atomic over the member's own
  address. Struct-typed and vector members answer None and keep the
  structure-operator / vector-inplace paths (`_atomic_member_element`).
- **K-15** — `_refuse_host_region_loop_reads` in
  `translator/host_regions.py`: a tail or gap reading the magic loop's own
  variable refuses, unless the region binds the name first.
- **K-16** — the translator's creation binding reads the launch's own
  builder: `init.py` splits `host_creation_values` (what `_host_created_values`
  produced) from `host_region_values` (the region discovery, wider), and
  `_compile_translate.py` passes both. An unbuildable creation now refuses
  with the documented message instead of an IndexError in the shape check.
  `init.py` was over the line ceiling afterwards, so the tail-recursion
  conversion moved to `translator/tail_recursion_setup.py`.
- **K-06** — `_host_region_values` runs the HEADER (statements before the
  first magic loop) on the caller's own objects, for real: the header has no
  second run, so its stores must land before the upload. The gaps and the
  tail keep discovery copies -- each has its own real run later.
- **K-07** — `kernel_import._check_scalar_widths` refuses a wrong-dtype
  pointer argument (both types named); a struct/vector element type neither
  table carries stays the launch binding's business.
- **K-08** — `inline_kernels/site.py`'s `_refuse_a_tail_local_assignment`:
  an inline block's tail refuses a plain-name assignment; a tail carrying a
  value-returning `return` stays allowed, and `global`-declared names reach
  the module as python means.
- **K-14** — the spellings were already refused on devices; pinned by
  `tests/test_kernel_device_refusals.py` (the python-backend halves assert
  the oracle answers).
- **G-17** — `creation_initial_value` in `graph/bindings.py`; the executor
  writes the oracle's answer once at instantiation (CUDA/HIP synchronous
  `cuMemcpyHtoD_v2`/`hipMemcpyHtoD`, OpenCL `create_buffer(data, ...)`).
  HIP's GraphBuffer moved to its own `hip/oop/graph_base.py` (the line
  ceiling).
- **G-10** — `GraphNode.const_exprs` carries the argument's own expression
  for every non-literal constant; `const_slot_value` re-folds it against the
  defining module's CURRENT globals through `plan.const_folder` (the build's
  own folder). The opencl frozen-arguments key carries the re-read values
  (`_frozen_const_signature` -- a changed constant is one more recording).
  The binder returns a fifth table (`bind_site`).

## Commits landed (newest first)

1. `ba1df42` — K-17 (method-call parameter accounting + name collision + receiver forwarding)
2. `037a318` — handoff updated for the second session
3. `3252c70` — G-10 (constants re-read per call)
4. `162502d` — G-17 (creation buffer initialized)
5. `7be4283` — K-14 (pinned; doc section removed)
6. `0cd1f0c` — K-07 (pointer dtype gate)
7. `bcaccd6` — K-08 (inline tail local refused)
8. `b52dea8` — K-06 (header host region for real)
9. `9dc4efe` — K-05/K-09 follow-ups (struct members, nested member targets)
10. `2a96e23` — K-16 (documented creation refusal)
11. `8ce82f6` — K-17 recorded (pre-existing helper-call refusal)
12. `dfd46e9` — K-15 (host region loop-variable reads)
13. `b59d612` — K-04 (cross-element read refused)
14. `27548ee` — K-09 (member atomic)
15. `950895c` — K-02/K-03/K-05 (per-item race refusals)
16. `de2fb71` — doc: remove K-10/K-11 rows/sections
17. `81666c6` — K-10 + K-11 (param_kinds.py, call_defaults.py)
18. `a79e857` — K-12 + K-01 (zero-length skip, INT32 overflow refusal)
19. `ede5acd` — G-11 + G-14 (future delivery, classmethod unwrap)
20. `0b0ed8f` — AGENTS.md updates for G-13/15/16 + G-17
21. `94fd707` — G-13 + G-15 + G-16 (numpy reading, file lines, causes)
22. `3bd693a` — G-06 (per-executor launch lock)
23. `84a5f2b` — doc: G-05 updates
24. `b7708da` — G-05 (gnp args use the array's own device copy)
25. `b92430b` — G-04 (bracket-vs-domain coverage)
26. `cbb693b` — G-08 + G-03 + G-09 + G-12 (build vet)
27. `6aeeccd` — G-01 + G-02 + G-07 (compile-only warm-up, dtype match)
26. `d276e70` — initial doc commit

## Defects FIXED (rows/sections already removed from the doc)

G-01 G-02 G-03 G-04 G-05 G-06 G-07 G-08 G-09 G-10 G-11 G-12 G-14 G-15 G-16
G-17
K-01 K-02 K-03 K-04 K-05 K-06 K-07 K-08 K-09 K-10 K-11 K-12 K-14 K-15 K-16
K-17

## Defects RECORDED, not fixed (rows/sections stay in the doc)

- **K-13** is a documented limit (no exception channel on device) — the note
  is already in the doc, no code change needed.

## CRITICAL: the scripted-edit trap

While fixing G-13/G-15/G-16, a `text.index()` + slice removal deleted
every `@kernel` section (4-6) from the defect reference because the end
anchor matched an EARLIER occurrence than intended. Commit `a79e857`
restored them from git and re-applied with per-section bounds. The lesson:
**when removing a section, locate the start anchor, then locate the NEXT
known anchor AFTER it (not before), and verify the removed text contains
exactly the expected section body** (assert a distinctive phrase from the
section is in the removed text, assert nothing from the next section is).
Always verify with anchor counting after each removal. TWO more traps hit
in the second session, both caught before anything was committed:

1. **A section's end boundary is not always the next `<a id=` anchor.** The
   LAST defect section before a big table section (G-17 before section 4)
   must cut at the `## 4.` HEADING, or the whole table section is swept
   (the removed-text line count -- 124 instead of 24 -- is the tell).
2. **A file's line endings can be CRLF**, so a replacement pattern written
   with `\n` silently matches nothing. Read with `newline=""`, or match
   line-by-line, and assert every replacement actually changed the text.

## Test file layout for defect fixes

- `tests/test_graph_defects/` — the graph defect tests, split by subject:
  warmup, coverage, build_refusals, arguments, gnp_args, return,
  classmethod, messages, threads, creations (G-17), constants (G-10).
- `tests/test_kernel_race_refusals/` — the K-02/K-03/K-04/K-05/K-09/K-15
  package (scalars / arrays / members / member_atomic / host_regions).
- `tests/test_kernel_creation_refusal.py` (K-16),
  `tests/test_kernel_host_region_fix.py` (K-06),
  `tests/test_kernel_inline_tail.py` (K-08),
  `tests/test_kernel_device_refusals.py` (K-14),
  `tests/test_kernel_method_helpers.py` (K-17).
- Tests UPDATED to the refused shape (the guarded member store):
  `tests/test_kernel_generated_layout.py`,
  `tests/test_blackbox_usage_round2.py`,
  `tests/test_kernel_classmethod_kernels.py`. Their generated-source readers
  (`_source_of`/`_generated_source`, and `test_kernel_typing.py`'s) now target the
  kernel's own module file by SOURCE-STEM instead of "newest/first in the directory":
  the pykernels directory is shared by every module the process compiled, and a
  newest/first read raced whatever compiled around the launch.

## Final verification

Three full-suite runs on the final tree
(`python -m pytest tests/ -q --timeout 300`):

1. One failure: `test_kernel_method_calls.py::test_a_method_called_from_a_helper[cuda]`.
   That run had started on a cache tree written by the K-17 INTERMEDIATE code
   (the mid-fix verification executed the receiver-guard intermediate, whose
   generated sources carried an extra argument), so the profile was a
   mid-transition cache, not the final code.
2. Clean: 6415 passed, 742 skipped.
3. Clean: 6415 passed, 742 skipped.

Two consecutive clean runs on the final code. The one failure did not
reproduce standalone, in targeted groups, or in either later full run, and
the cache design cannot serve a stale binary (the `.meta` pickles the full
`clean_code`, validity is digest-based, the binary name embeds the source
hash) -- so a silent wrong-answer pickup is ruled out; the single flake was
the transition artifact above.

## The probe environment

The dev machine has cuda:0 (RTX 4070), hip:0 (gfx1036), opencl:0-2 (pocl
CPU). All three device backends run tests. The `gpu_backend` fixture
parameterizes; tests that need a specific backend use
`if gpu_backend not in ("cuda", "hip", "opencl"): pytest.skip(...)`.

## User's confirmed semantic decisions (repeated for the next session)

1. G-10: re-read every time (like @kernel). DONE.
2. G-11: correct return value. DONE.
3. G-14: classmethod graphs supported. DONE.
4. K-04: refuse at translation when read/write indices differ. DONE.
5. K-13: document only, no code fix. DONE (note already in doc).
6. K-14: device refusals where feasible, python backend permissive. DONE
   (they were all in place; pinned).
