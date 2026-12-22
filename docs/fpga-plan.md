# FPGA backend: performance, fixed-point and streaming (design plan)

**Status:** Track D (correctness/ABI prerequisites, section 10) is **landed** and pinned
by `tests/test_fpga_backend/` (`test_fpga_cpp_conformance.py`, `test_fpga_track_d.py`,
`test_fpga_zynq_transport.py`); Tracks A (performance), B (fixed-point), C (streaming)
and E (transports/simulation) are design only. The earlier FPGA backend (opt-in `fpga`
backend, Vitis HLS compile, Zynq Linux-agent transport, dialect macros) is described in
`pygpgpu/fpga/`. This file records the design and the contract the tracks share.

The project's chosen trade-off is **ease of use first, freedom second**: a user writes one
Python body, picks a device, and calls it. Every item below must keep that path unchanged
when the user says nothing; new capabilities arrive as defaults that are safe, or as
opt-in arguments on `@kernel` / a small type descriptor, never as required HLS knowledge.

Non-goals for this round: plugin architecture (discussed and deferred until real-board
validation is done), RTL/dataflow freedom exposed to the user (no hand-written HLS
directives or custom top-levels), and local simulation (`csim`/`cosim`).

---

## 1. Where the backend stands today

Facts from the current tree that the three tracks build on:

* **Generated HLS source** (`pygpgpu/kernel/translator/hls_render.py`): one static
  work-item helper `static void <c_name>_wi(..., const int _wi)` holding the translated
  body, and a top function declared through the dialect macros:

  ```cpp
  HLS_KERNEL_TOP(vecadd_bdfec016)(float* a, float* b, float* out, int _out_shape0)
  {
  HLS_IF_M_AXI(a, gmem0)
  HLS_IF_M_AXI(b, gmem1)
  HLS_IF_M_AXI(out, gmem2)
  HLS_IF_AXILITE(_out_shape0)
  HLS_IF_AXILITE_RETURN()
  for (int _wi = 0; _wi < (_out_shape0); ++_wi)
  {
  HLS_PIPELINE(1)
      vecadd_bdfec016_wi(a, b, out, _out_shape0, _wi);
  }
  }
  ```

* **Dialect header** (`pygpgpu/fpga/dialect/vitis/hls_dialect.h`, installed at
  `__fpgacache__/pykernels/include/<toolchain>/hls_dialect.h`): defines `HLS_KERNEL_TOP`,
  `HLS_IF_M_AXI`, `HLS_IF_AXILITE`, `HLS_IF_AXILITE_RETURN`, `HLS_PIPELINE` with
  `_Pragma` + stringification. The generated source is toolchain-neutral; the dialect
  header is the only place Vitis spelling lives.

* **Multi-pass bodies**: a body with several top-level magic loops is split into phases
  (`translator/phases.py:magic_loop_phases`), each phase renders its own kernel, and the
  launcher runs them in order. Between passes the arrays stay on the device only when
  the deferred-read-back policy allows it (`decorator/_phase_readback.py`); on the Zynq
  transport every launch currently ships the argument payload over TCP and the agent
  copies it into a contiguous DDR scratch region (`fpga/zynq/host.py:ZynqClient.launch`,
  `fpga/zynq/agent.py:Board.run`).

* **Types**: `translator/type_map.py` maps numpy dtypes to the scalar names
  (`char`..`ulong`, `float`, `double`, `half`, `c64`/`c128`); `@kernel(int=..., float=...)`
  and `config.type_map` override the widths of python `int`/`float` only. `infer_ctype`
  reads the runtime value (and `type_map`) to choose a parameter's device type.

* **Transport**: `fpga/zynq/` implements the `LINUX_AGENT` kind (SSH-pushed agent, TCP
  protocol, `/dev/mem` MMIO, AXI-Lite register map read from the `.xo`'s `hw.h`). The
  board's PL is built by `zynq/build_bitstream.tcl` from the kernel `.xo`; the PS runs
  Linux. `XRT`, `PCIE_DMA`, `SOFTCORE_AGENT`, `JTAG_BRIDGE` are enum placeholders only.

* **Python oracle**: the `python` backend executes the body as written; every feature
  below that changes device semantics must have an oracle answer that matches, or the
  feature refuses on the python backend with its reason.

---

## 2. Track A -- performance

The goal is higher throughput and lower launch cost without changing what a kernel body
means. All of Track A is transparent to a user who writes an ordinary kernel.

### A1. Automatic unrolling and pipelining of the work loop

Today the top function runs the helper once per `_wi` with `HLS_PIPELINE(1)`. The loop is
pipelined at II=1, but the loop body carries one work item per iteration, so the
scheduler cannot overlap independent items and the circuit is smaller but slower than it
needs to be.

**Design.** The renderer computes an unroll factor `U` for the work loop and emits an
outer loop over `ceil(bound / U)` iterations calling the helper `U` times, or emits
`HLS_UNROLL(U)` inside the loop and lets Vitis unroll it. Preferred emission: explicit
unrolled helper calls with a per-call guard, because it keeps the `_wi` argument exact
and does not depend on the compiler's loop-unroll heuristics:

```cpp
HLS_UNROLL()
for (int _wi = 0; _wi < (bound); ++_wi)
{
HLS_PIPELINE(1)
    helper(..., _wi);
}
```

The dialect macro `HLS_UNROLL(factor)` expands to `#pragma HLS UNROLL factor=<n>` on
Vitis; `HLS_PIPELINE(1)` stays on the inner loop. A helper that holds a per-item `return;`
guard remains correct under unrolling because the guard exits only that call.

**Legality analysis.** Unrolling `U` work items in one loop iteration is legal only when
items are independent. The translator already carries the facts:

* a *carried scalar* (`translator/carried.py`, `augassign.py`'s `racy` predicate) is
  shared by the whole launch; its updates are serialized by program order in the HLS
  loop, and unrolling would interleave `U` updates to the same slot in one cycle. If the
  body has any carried scalar, `U = 1` (keep the serial loop);
* a racy store (`arr[i] = arr[i + 1]`, cross-element reads refused by `_refuse_cross_
  element_read`) or a data-dependent index (`bins[image[i]] += 1`) forces `U = 1`;
* the plain element-wise body (`out[i] = f(a[i])`, `out[i] = a[i] * factor`) is
  independent; `U` defaults to the largest power of two up to a cap (8) that divides
  the bound or is handled by the guard;
* `U` is part of the kernel's cache signature and C name hash, because it changes the
  generated loop.

**User override: the options live on `PyKernel.compile`, not on `@kernel`.** They are
compile-time parameters of one specialization, so they travel with `compile` (E3):

```python
k["fpga:xc7z020"].compile((np.ndarray[tuple[int], np.float32],
                           np.ndarray[tuple[int], np.float32],
                           np.float32),
                          unroll=4, pipeline_ii=1, clock_period_ns=10.0)
```

`unroll` (`"auto"` default, `1` restores the current serial loop, or an integer),
`pipeline_ii` (maps to `HLS_PIPELINE(II)`, default `1`) and `clock_period_ns` (the target
clock period handed to the HLS compile -- `v++`'s `clock=<ns>` setting, which the HLS
scheduler uses when deciding whether a loop can meet `II` -- and the clock domain the
specialization belongs to in a multi-kernel bitstream: one fabric clock per distinct
period, see E3; `None` is the default-period domain). The options are
validated when `compile` runs and are part of the specialization's identity (they change
the generated source and its C name hash). On a call, the device looks for a compiled
entry matching `(kernel, sig)`; if one exists it is used with its options (the latest
`compile` for that signature wins when several were made with different options); if
none exists the call compiles with the defaults and adds it to the pending set. There is
no `@kernel(hls=...)` keyword and no `HlsOptions` object; a kernel stays
backend-neutral.

**Risk.** Unrolling increases area; the default cap (8) and the auto legality check keep
the common case safe. A report of the chosen `U` is printed under `print_info` and
recorded in the compile meta.

### A2. Memory access widening and burst

A work item that reads `a[i]` element by element issues one narrow AXI read per element.
Two changes, both generated from the access pattern the translator already sees:

* **Contiguous-vector loads**: when the body reads `U` consecutive elements of the same
  array (`a[i]`, `a[i+1]`, ...) under an unrolled loop, emit a single wide load when the
  element type is a scalar and the stride is one (`(a + i)[0..U-1]`), with a scalar tail
  for the remainder. On Vitis this is `HLS_IF_M_AXI` plus a `HLS_VECTOR_LOAD` macro that
  expands to a struct/packed load; the dialect header decides the spelling.
* **AXI burst hints**: the `m_axi` directive gains optional `max_read_burst_length` /
  `max_write_burst_length` values from the dialect (`HLS_IF_M_AXI_BURST(pname, bname,
  len)`) when the access is sequential and aligned. The agent/board side already hands
  the kernel a contiguous DDR region, so bursts are legal; the XRT path will need the
  same alignment guarantee.

**Detection scope.** The translator knows the index expression of every subscript
(`translator/subscripts.py`, `nd_index.py`). A pass in the HLS renderer classifies each
pointer argument as `sequential` (every access is `base + k * stride` with the loop
variable, or a constant offset from it), `strided`, or `unknown`; only `sequential`
gets bursts and wide loads. `unknown` keeps today's scalar access.

### A3. Multi-pass fusion (DATAFLOW)

A body with two magic loops is currently two launches: pass 0 writes its output to DDR,
the host reads it back or keeps it deferred, pass 1 reads it again. On FPGA the two
passes can live in one synthesized top function with an internal stream/ping-pong
buffer, removing the host round trip and the DDR traffic.

**Design.** Add an FPGA-only rendering path for a multi-pass body:

* when every phase boundary is *pure* (no host statements in the gap; the same
  predicate the deferred-read-back scan uses, `_phase_readback.deferred_arrays`), the
  HLS renderer emits ONE top function containing each phase's work-item helper as a
  nested region, connected by `HLS_DATAFLOW()`:

  ```cpp
  HLS_KERNEL_TOP(k_phase)(...) {
      HLS_IF_...
      HLS_DATAFLOW()
      {
          phase0_region(...);
          phase1_region(...);
      }
  }
  ```

  `HLS_DATAFLOW()` expands to `#pragma HLS DATAFLOW` on Vitis. Intermediate arrays that
  only one phase writes and the next reads become ping-pong buffers or `hls::stream`
  FIFOs (see Track C) instead of kernel parameters; the boundary arrays stay
  parameters.
* when a gap carries host statements, or a phase has a carried scalar across the
  boundary, the current multi-launch behavior is kept (and refused by name if the
  fusion is requested explicitly).
* The launch path sees one kernel (`<c_name>_p0` style names disappear for the fused
  form); `Program.kernels` and the return-slot machinery are unchanged because the
  fused top keeps the first phase's parameter list plus the merged outputs.

**Risk.** `DATAFLOW` requires the regions to be single-entry/single-exit and to use
FIFOs or ping-pong buffers; the translator's phase splitter already guarantees each
phase is a single magic loop. The first milestone restricts fusion to two phases with
no host gap and no carried scalars, then widens.

### A4. Host transfer and device residency

On Zynq the current launch path is: `ZynqClient.launch` serializes every array's bytes,
sends them with the launch request, and `Board.run` writes them into the scratch region
starting at offset 0 on every call. That is simple and correct, and it is the largest
per-launch cost for arrays that do not change.

**Design.**

* **Device-resident `gnp` arrays for fpga**: teach `pygpgpu/numpy` (the `gnp` binding
  layer) an fpga binding backed by the board's DDR scratch. The array keeps its epoch;
  `to_device` uploads only when the epoch moved; a launch that names the array passes
  its DDR offset instead of its bytes. The board agent protocol gains `alloc`, `write`,
  `read`, `free` messages (buffer ids + offsets) so the host can allocate a scratch
  slot once and reuse it. `Runtime.launch` accepts `gnp` arrays the same way the CUDA
  and OpenCL paths do.
* **Scratch reuse**: without `gnp`, the agent keeps a free-list of scratch regions keyed
  by `(kernel, argument index)` so repeated launches of the same kernel reuse the same
  addresses and the host skips the upload for arguments whose bytes did not change
  (content digest sent in the descriptor).
* **Deferred read-back on fpga**: `_phase_readback.deferred_arrays` already keeps
  intermediate arrays on the device between passes for the GPU backends; wire the fpga
  runtime into the same path so a multi-pass body does not copy intermediates home.

**Risk.** The protocol change must stay backward compatible with the stdlib-only agent
on the board: bump the agent fingerprint/version and let the host fall back to the
one-shot protocol when the board's agent predates the new messages.

### A5. Compile and cache

* The HLS options (`unroll`, `pipeline_ii`, fusion flag) join the source digest and the
  C name hash (`hls_render._render_hls_kernel` already changes the text; the digest in
  `HlsCompiler._digest` hashes the source bytes, so the cache invalidates naturally).
* `v++`'s synthesis report (`--report_level` / `csynth.xml`) is parsed when present and
  stored beside the artifact as `<stem>.<digest>.report.json` (LUT/FF/BRAM/DSP and the
  achieved II); `Device` / `Program` can expose it, and `print_info` prints one line.
  This is the raw material for later auto-tuning; no user-facing API in this round.

---

## 3. Track B -- fixed-point

FPGA arithmetic is dominated by fixed-point; `ap_fixed`/`ap_int` is the Vitis spelling.
The design keeps the "same body, python oracle" contract by making a fixed-point type a
small descriptor the user attaches to an array or a scalar, with the host buffer staying
a plain numpy integer array.

### B1. User-facing type

A new module `pygpgpu/fpga/fixed.py` (re-exported from `pygpgpu.fpga` and, if it proves
useful, from the top level later):

```python
from pygpgpu.fpga import Fxp, fxp_array

Q8_8 = Fxp(bits=16, int_bits=8, signed=True, rounding="rnd", saturation="sat")

x = fxp_array(np.zeros(1024, np.float32), Q8_8)   # host-visible float values
out = fxp_array(np.zeros(1024, np.float32), Q8_8)

@kernel
def scale(x, out, k):
    for i in range(out.shape[0]):
        out[i] = x[i] * k
```

* `Fxp` is an immutable value object: `bits`, `int_bits` (signed: includes the sign bit;
  fractional bits = `bits - int_bits`), `signed` (bool), `rounding` in
  `{"rnd", "rnd_conv", "trn", "trn_zero"}`, `saturation` in
  `{"sat", "sat_zero", "wrap", "wrap_sm"}`. Defaults: signed, `"rnd"`, `"sat"`.
  `Fxp(bits, int_bits)` also accepts `frac_bits=` as an alternative spelling.
* `fxp_array(values, fmt)` returns a numpy-array-like wrapper (`FixedArray`) whose
  **storage** is the minimal numpy integer dtype that holds `bits` (`int8/16/32/64`,
  `uint8/16/32/64`), values are quantized with the format's rounding/saturation at
  construction, and `__array__`/indexing present the real (float64) value to the host.
  For `bits > 64` (arbitrary `ap_int`), the first milestone refuses with the reason.
* A plain python scalar passed for a `Fxp` parameter is quantized with the same rule;
  a plain numpy integer array is **not** auto-promoted to fixed-point -- the caller
  wraps it in `fxp_array`, so a missing wrap is a type error, not a silent format
  change.
* `FixedArray` keeps the underlying integer buffer as its device payload
  (`tobytes()`), so the transport does not learn a new wire format: a fixed-point array
  travels as bytes of its storage dtype, exactly like an integer array.

### B2. Device type names and dialect macros

The translator's `DeviceType` is a scalar name or a `("*", base)` pointer. A fixed type
is a scalar name with a structured spelling that the type helpers parse:

```
fxp<s|u>:<bits>:<int_bits>:<rounding>:<saturation>
e.g. "fxp:s:16:8:rnd:sat"
```

* `translator/type_map.py`: add `is_fixed_type(name)` / `parse_fixed_type(name)` (or a
  small `FixedSpec` record imported by the translator) and a `device_type_for_fixed(fmt)`
  builder. `infer_ctype` recognizes a `FixedArray` (and a `Fixed` scalar wrapper) and
  answers the structured name; a plain array or scalar never produces one.
* `render._device_type` / `_kernel_scalar_type`: for a fixed name emit the dialect macro
  `HLS_FIXED(<bits>, <int_bits>, <rounding_macro>, <saturation_macro>)` (or
  `HLS_UFIXED` for unsigned), where the rounding/saturation spellings are macros the
  dialect header maps onto Vitis's `AP_RND`, `AP_SAT`, etc. The Vitis dialect header
  adds `#include "ap_fixed.h"` (or the HLS include path Vitis expects) and:

  ```cpp
  #define HLS_FIXED(W, I, Q, O)   ap_fixed<W, I, Q, O>
  #define HLS_UFIXED(W, I, Q, O)  ap_ufixed<W, I, Q, O>
  #define HLS_FXP_RND AP_RND
  #define HLS_FXP_SAT AP_SAT
  ...
  ```

* `is_ptr` and the rest of the translator keep working because a fixed scalar is still
  a scalar string; `_zero_for_type`, `_device_type`, casts, struct members, and
  `kernel_scalar_type` all go through the one render function.
* Fixed values are **fpga-only**: CUDA/OpenCL/HIP/Metal refuse a `FixedArray` argument
  by name ("fixed-point is an fpga-backend type; convert to float or int for <backend>"),
  which keeps the closed scalar set honest on every other backend.

### B3. Translation and arithmetic semantics

* Literals and python `int`/`float` mixed with a fixed operand are converted to the
  fixed type at the operation site (`(HLS_FIXED(...))(3.14)`), so the result stays in
  the fixed domain; a fixed operand meeting a plain `float` parameter promotes the
  plain operand to the fixed type of the fixed side (the parameter's declared type wins
  for the result).
* Binary operators `+ - * /`, comparisons, and unary `-` map directly to the C++
  operators (`ap_fixed` overloads them and applies the format's rounding/saturation on
  assignment). Compound assignment `x op= v` is a plain store under the HLS serial
  loop (Track A1 keeps `U = 1` when it targets a shared slot), and assignment truncates
  through the destination's `Q/O` mode -- exactly `ap_fixed`'s own rule.
* Math builtins (`sqrt`, `sin`, `cos`, `exp`, `log`, `abs`, `min`, `max`, `floor`,
  `ceil`, `rint`) use the `hls::` overloads (`hls_math.h`): the dialect header adds
  `HLS_FIXED_MATH_FUNC(name)` macros or a `using namespace hls;` guarded block, and the
  translator emits the dialect spelling instead of the float `sqrtf` family when any
  operand is fixed. Functions with no `ap_fixed` overload (`pow` for non-integer
  exponents, `erf`, ...) are refused by name with the spelling to use instead.
* Integer operations on a fixed value (`int(x)`, bit shifts, `& | ^`) are refused with
  the reason unless the operand is converted to its storage integer first
  (`x.raw()`); keeping bit operations out of the first milestone avoids committing to a
  rounding rule for them.
* The C name hash includes the rendered parameter list (already true), so two kernels
  with different `Fxp` formats are distinct specializations.

### B4. Host packing and transport

* **Scalar parameters**: `ZynqClient._scalar_bits` learns fixed names (`fxp:s:16:8:...`
  -> 16 bits) and packs the quantized raw bits into the AXI-Lite register. Vitis HLS
  maps an `ap_fixed` scalar kernel argument into one 32-bit register when `W <= 32`;
  `W > 32` scalar arguments are refused in the first milestone with the reason (pass a
  one-element array instead).
* **Arrays**: bytes are the storage dtype; `FixedArray` already holds the quantized
  integers, so `ZynqClient` and `Board.run` need no change. On read-back the wrapper
  dequantizes (`raw / 2**frac`) for host access; the bytes stay raw in the buffer.
* **Register map / `argument_layout`**: `HlsCompiler._parse_signature` reads the
  declared macro spelling (`HLS_FIXED(16, 8, ...)`), so the parser learns to accept a
  macro type as a scalar declaration with the bits read from the first argument. The
  `VarInfo.type_str` carries the structured name so the launch can classify the
  parameter without re-parsing C++.
* **`Fxp` is part of the kernel's cache identity**: the rendered signature contains the
  format, and the digest covers the source; nothing else is needed.

### B5. Python oracle

The `python` backend must answer what the device answers, within the format's rules.
`FixedArray` in the interpreter holds the same quantized integers; a small
`FixedScalar` value class implements `+ - * /`, comparisons, and the math functions by
computing in float64 and quantizing with the same `rounding`/`saturation` (this is the
oracle's definition, and the test suite compares it with the Vitis reference run where
hardware is available). Array reads return `FixedScalar`; stores quantize. The object
overhead is acceptable for the oracle's small test sizes; a numpy-vectorized path can
follow if needed.

### B6. Scope limits (first milestone)

* `bits <= 64`, signed and unsigned, the four rounding and four saturation modes above;
* scalar parameters `W <= 32`; arrays any width; no fixed-point vectors, struct
  members, or `c64`-like composite types in the first milestone (each refused by name
  with its reason);
* `hls::` math functions limited to the list in B3; everything else refuses by name.

---

## 4. Track C -- streaming

"Streaming" has two distinct meanings in this backend, and they have different costs.

### C1. Host-side chunked execution (transparent, no new device model)

A large array that does not fit the board's DDR scratch is processed in tiles: the host
splits it into chunks, launches the same kernel per chunk, and copies the output back
chunk by chunk. The kernel body is unchanged and **the caller writes nothing new**: the
chunking happens inside the fpga launch path, which computes the chunk size from the
device's scratch capacity, the array shapes and the element sizes, and loops the kernel
over the outer axis until the whole domain is covered.

* **Transparent by default.** `k["fpga:..."](a, b, out)` with arrays that fit the scratch
  is one launch, exactly as today. When the arrays do not fit, the same call runs the
  same kernel once per tile; `out` is filled in place and the call returns when every
  tile is done. `print_info` prints how many tiles were run and the tile size; the
  synthesis/cache path is unchanged because the kernel itself is not recompiled for a
  tile -- the tile is a smaller view of the same arrays, so the derived extent
  parameters (`_out_shape0`, ...) change per tile while the kernel stays one binary.
* **A device-level knob, not a per-call argument.** The default tile size is "the largest
  tile that fits the scratch"; `connect(..., chunk_bytes=...)` (or `Device` setting) can
  cap it for testing or to leave room for other buffers. There is no `k.chunked(...)`
  method: the same call handles both cases, so code written against a small board runs
  unchanged on a big one.
* **When the transparent path refuses.** Slicing a kernel is only equivalent to one
  launch when the kernel is element-wise in the outer axis:
  * a body with a *carried scalar* (a reduction accumulator shared by the launch, see
    A1) would give each tile its own accumulator instead of one -- the launch path
    detects it from the compiled plan (`carried_scalars`) and refuses the split with a
    message naming the reduction and suggesting a host-side loop that combines the
    partial results;
  * a body with a cross-element dependency that the translator already refuses
    (`_refuse_cross_element_read`) cannot be sliced either, and is refused the same way;
  * a stencil that reads `a[i + 1]` across the tile boundary needs a halo overlap; the
    first milestone refuses that split (the read is a parameter array access outside the
    loop's own index proof) and the message names the overlap spelling (launch the
    kernel yourself per tile with one extra element on each side);
  * a multi-pass body whose gap carries host statements is not sliced: the gap runs once
    between passes, not per tile, so the split would be wrong; such a body runs one
    launch when it fits and refuses the split when it does not;
  * a gid-style body (`get_global_id` / `@kernel(domain=...)`) has no magic loop to
    re-derive the tile extent from; its domain is the bracket, so the split is refused
    by name with the tile spelling.
* **Read-back and the host tail.** A tile's outputs come back into the caller's array
  view; the deferred-read-back policy of A4 applies per tile. A body tail (statements
  after the magic loop) is host work that runs once after the whole domain, not per
  tile: the split keeps it outside the tile loop.
* **Relationship to C2.** C1 needs only `Board` scratch management (Track A4) and the
  fpga launch path; it does not change the generated kernel, the transport protocol's
  argument format or the bitstream. It is the cheap way to handle large arrays on a
  Zynq board and can land before any AXI-Stream work. The queue streams of C2 are a
  different model (a kernel that consumes tokens instead of an array), not a
  replacement for C1: a large array still uses C1, a live token source uses C2.

### C2. Device-side streams (`hls::stream` / AXI-Stream)

This introduces a new parameter kind and a new execution model; it is the largest
change of the three tracks and should land after A1-A4 and B.

**What a stream is, and is not.** A device stream is an AXI4-Stream port: a channel that
carries one element per transfer, with no address and no random access. The kernel reads
tokens one after another and writes tokens one after another. A static numpy array
wrapped as a stream is only the *bounded* case: the bytes are already in memory and the
length is known before launch. True streaming input is data that **arrives while the
kernel runs** -- produced by a file, a socket, a sensor/upstream IP in the fabric, or a
previous stage -- and is fed into the port chunk by chunk, with the kernel consuming each
token as it arrives. The design therefore separates the device-side port (the kernel
parameter) from the host-side queue the user feeds and drains.

**Host-side queue, not a callback.** A stream parameter is a host-side **thread-safe
queue** (`Stream`). There is no function to pass: the user puts input tokens in and takes
output tokens out however they like -- prefilled from an array, from a file in a loop,
from a sensor thread, from an asyncio task bridged to a thread -- while the kernel runs.
Backpressure is the queue's own blocking behaviour.

```python
from pygpgpu.fpga import Stream

xs = Stream(np.float32, direction="in", capacity=4, depth=16)
ys = Stream(np.float32, direction="out", capacity=4, depth=16)

@kernel
def stream_scale(xs, ys, k):
    for x in xs:
        ys.put(x * k)

future = stream_scale["fpga:alveo"].launch(xs, ys, np.float32(2.0))
for block in read_blocks("frames.bin"):     # any loop, any thread, any source
    xs.put(block)                           # blocks while the queue is full
xs.close()                                  # end of input (needed when count is unknown)
for chunk in ys:                            # iterates until the kernel finishes and drains
    write_to_log(chunk)
future.result()
```

* **`Stream(dtype, *, direction="in"|"out", capacity=..., depth=..., count=None)`**
  * `dtype` -- the element type (a numpy dtype; a fixed-point descriptor later). Chunks
    put into an input stream are validated/converted to this type; output chunks are
    returned as arrays of it.
  * `direction` -- `"in"` (host -> device, only read in the kernel) or `"out"` (device ->
    host, only written in the kernel).
  * `capacity` -- how many chunks the host queue buffers; `put` blocks when full and
    `get` blocks when empty (backpressure). `capacity=None` means unbounded, which is
    convenient for a prefilled array or the python oracle.
  * `depth` -- the device-side FIFO depth (`HLS STREAM depth=`), separate from the host
    queue.
  * `count` -- the total token count when known; `None` means unknown length, ended by
    `close()` on the input (the runtime marks `last` on the final token) or by kernel
    completion on the output.
* **Input methods:** `put(chunk)` (one contiguous numpy array of the stream's dtype, or
  raw `bytes` whose length is a multiple of the element size), `close()` (end of stream;
  further `put` raises), `closed`. With a known `count`, the runtime closes after `count`
  tokens and a `put` past the count raises.
* **Output methods:** `get(timeout=None)` (next chunk as a numpy array; raises
  `StreamClosed` at end of output), `get(n)` (up to `n` tokens), iteration
  (`for chunk in ys:` yields chunks until the runtime closes the queue), and `close()`
  by the user to stop draining early. The runtime closes every output queue when the
  kernel finishes.
* A `Stream` is single-use per launch: reusing a closed stream raises. The queue is the
  whole host API; a convenience helper that reads a generator/file into `put` calls (or
  writes `get` chunks to a sink) can be added on top later without changing the contract.

**Launch behavior.**

* Streaming launches are normally non-blocking: `future = k.launch(xs, ys, k)` starts the
  kernel and its transport threads and returns at once; the user feeds `xs` and drains
  `ys` from any thread, then `future.result()` waits for the kernel and the transport
  threads to finish. This is the form that makes queue-based streaming deadlock-free,
  because the calling thread stays free to `put`/`get`.
* Blocking `k(xs, ys, k)` is still available: it starts the transport threads and waits.
  With queue streams the calling thread is then busy waiting, so the caller must feed
  inputs from another thread (or prefill an unbounded input queue and use an unbounded
  output queue). That is fine for a one-shot prefilled array; live streaming uses
  `.launch()`.
* Runtime threads: one feeder per input stream (`xs.get()` -> write to the device port,
  blocking on backpressure) and one drain per output stream (read the device port ->
  `ys.put()`, blocking on a full host queue). A slow consumer throttles the device
  through the port's ready signal; `close()` on an input queue sends end-of-stream
  (`last`). Cancelling the future stops the feeder at the next chunk boundary, closes the
  output queues and joins the threads.
* Python oracle: the same `Stream` objects. The oracle body runs in the launch worker
  thread; `for x in xs:` gets tokens from the queue until `close()`/`count`, `ys.put`
  puts chunks. `.launch()` works identically with no device.

**Kernel-side token loop.** A stream kernel has no magic loop over an array's shape;
`for x in xs:` is a **token loop**, translated as a loop in the top function:

* Known `count`: the top gets a hidden `int _xs_count` parameter (like the automatic
  `_out_shape0` extents) and emits
  `for (int _t = 0; _t < _xs_count; ++_t) { T x = xs.read(); ... }`; the port is
  `hls::stream<T>` with `HLS INTERFACE axis`.
* Unknown length (`count=None`): the port element is an `ap_axis` record carrying the
  `last` sideband (`HLS_AXIS(T)`), and the loop reads `ap_axis`, unpacks `.data` into the
  user's `x`, and exits after the token whose `.last` is set:
  `for (;;) { HLS_AXIS(T) _ax = xs.read(); T x = _ax.data; ...; if (_ax.last) break; }`.
  The user still writes `for x in xs:` and never sees `ap_axis`.
* `zip(xs, ys)` reads one token from each input per iteration; all inputs must agree on
  length (known counts equal, or all unknown with `last` aligned; a mismatch is a runtime
  error from the drain/feeder side).
* Cross-token state is an ordinary local declared before the loop and updated inside it
  (IIR filters, accumulators); it lives in the sequential loop, not in a shared slot.
* Explicit `xs.get()` / `ys.put(v)` / `xs.empty()` / `ys.full()` are the stream builtins
  (`translator/stream.py`), matching the host-side queue's `put`/`get` spelling. The
  translator lowers them to `hls::stream`'s own `read()` / `write()` in the generated
  C++ (`xs.get()` -> `xs.read()`, `ys.put(v)` -> `ys.write(v)`); `empty()`/`full()` map
  onto `hls::stream`'s `empty()`/`full()`. Anything else on a stream (subscript, `len`,
  shape, passing it to a helper expecting an array) refuses by name.
* Direction is checked at translation: `in` streams are read-only in the body, `out`
  streams write-only.

**Device rendering and dialect macros.** The dialect header gains:

```cpp
#define HLS_STREAM(T, name) hls::stream<T> name
#define HLS_STREAM_DEPTH(name, depth) _Pragma("HLS STREAM variable=name depth=depth")
#define HLS_AXIS(T) ap_axis<sizeof(T) * 8, 2, 5, 6>
#define HLS_IF_AXIS_STREAM(name) HLS_PRAGMA(HLS INTERFACE axis port=name)
#define HLS_DATAFLOW() _Pragma("HLS DATAFLOW")
```

A bounded stream parameter becomes `HLS_STREAM(float, xs)` + `HLS_STREAM_DEPTH(xs, 16)`
+ `HLS_IF_AXIS_STREAM(xs)`; an unknown-length one uses `hls::stream<HLS_AXIS(float)>`.
One AXI4-Stream port per stream, `TDATA` = the element type, `TLAST` driven by the last
token. `hls::stream` is the internal form; Vitis maps `axis` interfaces onto the
`hls::stream` parameter directly.

**Internal streams (Track A3).** A fused multi-pass body whose intermediate array is
written by phase N and read by phase N+1 in order can be lowered to an internal
`hls::stream<T>` between the two regions with `HLS_DATAFLOW()`, with no host-visible
stream parameter at all. This is the lowest-risk way to exercise the stream macros
before exposing external AXI-Stream ports.

**Where the tokens can come from (and cannot).**

* Host-fed streaming (the `Stream` queue above: any thread or loop calling `put`): the
  first target.
* On-chip / fabric sources: a camera pipeline, ADC, sensor, or another IP block driving
  the AXI-Stream port. These are **board-specific bitstreams** (the HLS IP's `axis` port
  is wired to that IP in Vivado instead of to the host), not something the generic
  runtime can create; the backend can still generate the kernel and the register map, and
  the user's custom `build_tcl` wires the stream source. This is a documented integration
  path, not an automatic feature.
* Another `@kernel`'s output stream: **not** connected across separate launches. Two
  launches are host-visible boundaries; the host drains one stream and feeds the next
  (through memory or through a `Stream` queue fed by the draining thread), or the two
  loops are written in one body and fused by A3 as an internal stream.

**Transport requirements.** External streams need a board-side channel that speaks
AXI-Stream and can feed it incrementally:

* **XRT (Alveo)**: XRT's OpenCL kernel interface maps `axis` ports to host streams
  (`cl_stream` / `xrt::stream`), and a blocking host write provides native backpressure.
  The feeder thread takes chunks from the `Stream` queue and writes them as the device is
  ready; the drain thread reads each chunk as it arrives and puts it on the output queue.
  This is the first transport for true host-fed streaming and belongs with the `XRT`
  kind implementation.
* **Zynq Linux agent**: the current `build_bitstream.tcl` wires the HLS IP's `m_axi`
  ports to `S_AXI_HP0`; there is no AXI DMA or stream FIFO in the design, and the
  `/dev/mem` MMIO path cannot push tokens into an AXI-Stream port. Streaming on Zynq
  needs a second bitstream template that instantiates an AXI DMA (or a stream FIFO
  driven by the PS), a driver/agent path for it, and register-map entries for the DMA
  control. Until then a stream kernel on `LINUX_AGENT` refuses by name with the reason
  and points at chunked execution (C1) as the supported way to stream large data on
  Zynq.
* **JTAG bridge / softcore**: not a stream transport; refuse by name.

**Host protocol.** Each stream argument travels as a `stream` descriptor (direction,
element type and bits, depth, token count or unknown, `last` flag mode) plus a payload
of the first chunk for an input; the transport then pulls further input chunks as the
device is ready and returns output chunks incrementally. On XRT that is the stream
write/read API; on a future Zynq DMA path it is a DMA transfer driven by the agent, not a
`/dev/mem` copy.

---

## 5. Dialect header contract (v2)

The shared source keeps spelling toolchain-specific parts as macros. The new macros
needed by this plan, all defined per toolchain in `dialect/<toolchain>/hls_dialect.h`:

| macro | purpose | Vitis spelling |
| --- | --- | --- |
| `HLS_UNROLL(factor)` | work-loop unroll (Track A1) | `_Pragma("HLS UNROLL factor=factor")` |
| `HLS_PIPELINE(ii)` | existing | `_Pragma("HLS PIPELINE II=ii")` |
| `HLS_DATAFLOW()` | region-level dataflow (A3, C2) | `_Pragma("HLS DATAFLOW")` |
| `HLS_IF_M_AXI_BURST(p, b, n)` | burst-length hint (A2) | `m_axi ... max_read_burst_length=n` |
| `HLS_FIXED(W, I, Q, O)` / `HLS_UFIXED(...)` | fixed-point type (B) | `ap_fixed<W,I,Q,O>` / `ap_ufixed<...>` |
| `HLS_FXP_RND` ... `HLS_FXP_SAT` ... | rounding/overflow spellings (B) | `AP_RND`, `AP_SAT`, ... |
| `HLS_STREAM(T, name)` / `HLS_STREAM_DEPTH(name, n)` | stream variable (C2) | `hls::stream<T> name` + `HLS STREAM` pragma |
| `HLS_AXIS(T)` | element with `last` sideband (C2, unknown length) | `ap_axis<sizeof(T) * 8, 2, 5, 6>` |
| `HLS_IF_AXIS_STREAM(name)` | stream port (C2) | `HLS INTERFACE axis port=name` |

The header carries `#define PYGPGPU_HLS_DIALECT_VERSION 2`; `install_dialect_header`
and `HlsCompiler` check the version the generated source requires against the header's
and refuse a mismatch by name (the generated source is written for a contract version,
not for one toolchain's current text). The dialect header text is already folded into
the artifact digest, so editing a macro invalidates the cached `.xo`.

---

## 6. Refusals and error messages

Every new feature follows the existing rule: refuse by name, with a position when there
is a source line, and name the spelling that works instead.

* Fixed-point on a non-fpga backend: "fixed-point is an fpga-backend type; convert ...".
* Fixed scalar wider than 32 bits: "pass a one-element fixed-point array instead".
* Unsupported `Fxp` width/mode, fixed vectors/struct members: name the limit.
* Streaming on `LINUX_AGENT`: name the missing DMA path and point at chunked execution.
* A `Stream` misuse: `put`/`get` on the wrong direction, `put` with a chunk whose dtype
  or byte length does not match the stream, `put` after `close()`, `put` past a known
  `count`, `get` after the user closed an output queue, reusing a stream in a second
  launch, a `zip` of streams with different lengths -- each refused or reported with both
  numbers.
* A host gap in a body asked to fuse (A3): name the gap statement.
* The `compile` options (`unroll`/`pipeline_ii`/`clock_period_ns`) on a non-fpga
  selector: `compile` is fpga-only and refuses by name; an unknown option or a bad value
  is a `ValueError` at the `compile` call.
* Dialect contract version mismatch: name both versions.

---

## 7. Testing strategy

* **Codegen tests** (`tests/test_fpga_backend/`): unroll emission and legality (carried
  scalar / racy store force `U = 1`; element-wise body gets `U > 1`), macro emission for
  every new dialect macro, fixed-type rendering and parsing, stream rendering.
* **Host C++ syntax check**: the existing `clang++`/`g++ -std=c++14 -fsyntax-only` test
  extends to every new generated shape; a small fake `ap_fixed.h`/`hls::stream` stub in
  the test folder lets the host compiler check fixed/stream spelling without Vitis.
* **Fake `v++`** (as today): options change the digest/artifact path, the artifact
  carries the chosen `U`, the report JSON is parsed when present.
* **Transport tests**: the in-memory `Mmio` fake covers scratch reuse, `gnp` bindings and
  the new agent messages; `XRT` and the Zynq DMA path get fake-driver tests until a real
  board is available.
* **Oracle tests**: every fixed-point and stream test runs on the `python` backend too
  and compares with the generated answer on a real device where one exists.
* **Real board**: the end-to-end Zynq test (cables connected) remains the acceptance gate;
  each track adds one kernel that exercises its feature on the board.

---

## 8. Milestones and order

1. **A1 + A2** -- auto unroll with legality analysis, `HLS_UNROLL`, burst hints and wide
   loads; the `compile` options (`unroll`/`pipeline_ii`/`clock_period_ns`). No host or
   transport change.
2. **A4** -- `gnp` bindings and scratch reuse for the Zynq agent; deferred read-back
   wired for fpga. Removes the per-launch copy cost.
3. **A3** -- two-phase DATAFLOW fusion for pure bodies, using internal streams where
   possible. Exercises `HLS_DATAFLOW`.
4. **B** -- `Fxp`/`fxp_array`, fixed-point codegen, host packing, oracle.
5. **C1** -- transparent host-side chunking in the fpga launch path (with the refusal
   cases for carried scalars, stencils, gapped multi-pass bodies and gid-style bodies),
   together with `connect(..., chunk_bytes=...)` and the A4 scratch management.
6. **C2** -- external streams: macros and translation first (with internal streams from
   A3 already proven), then the XRT transport, then the Zynq DMA bitstream template.

Tracks A1/A2 and A4 are independent of fixed-point and can land first; C2 waits for the
stream contract to be exercised by A3's internal streams, so the first external stream
transport is not also the first user of the macros.

---

## 9. Risks and open questions

* **Area cost of unrolling**: the auto cap and the carried-scalar legality check are the
  guard; the synthesis report (A5) will tell whether the cap should be 4 or 8.
* **`ap_fixed` promotion rules**: C++ expression templates can widen intermediate
  results; the translator must pin the result type at assignment and at every operation
  the body relies on, and the oracle must agree bit for bit. A conformance table over
  the `Fxp` modes is the test to write first.
* **Streaming on Zynq**: the DMA bitstream template is a substantial board-design piece
  (AXI DMA + PS driver); the plan keeps it behind `XRT` so streaming has a real target
  before the Zynq template is attempted.
* **Feeder/drain threading**: the feeder/drain threads block on the host queue and on the
  device stream port; a slow `put` side (bounded input queue full) must throttle the
  feeder without stalling the drain, and vice versa. The queue must be thread-safe, the
  blocking `.launch()` form must not be used with live queue streams from the same
  thread (documented above), and the test plan must cover a slow producer, a slow
  consumer, a producer that raises (the runtime closes the input and surfaces the error
  on `future.result()`), and a cancelled future (end-of-stream sent, queues closed,
  threads joined).
* **Unknown length on a bounded transport**: `last`-terminated streams need the
  transport to forward the sideband; a transport that only moves whole buffers (the
  one-shot Zynq protocol) cannot, which is another reason C2 starts on XRT.
* **Transparent chunking and the derived extents**: a tile is a smaller view of the same
  arrays, so every derived extent parameter (`_out_shape0`, `_out_tail1`, ...) changes per
  tile while the kernel binary stays the same. The launch path already rebuilds the
  extent arguments per call (`_build_phase_args`), so the tile loop must go through that
  same builder rather than reusing the first tile's argument list; a body that names two
  arrays of different outer lengths is refused by name (the tile must cover both, and a
  shorter array would be indexed past its end). A body whose loop reads `out.shape[0]`
  through a local alias (`rows = out.shape[0]`) gets the tile's extent automatically
  because the alias resolves to the same shape expression.
* **`gnp` + fpga**: the `gnp` binding layer is per-backend; adding fpga means a new
  binding class beside CUDA/OpenCL/Metal and must keep the epoch contract intact
  (`tests/test_gnp_transfers.py` is the existing pin).
* **Dialect contract versioning**: once a third toolchain (Quartus) is implemented, the
  version macro becomes a hard ABI check; until then it is a two-toolchain check.

---

## 10. Track D -- correctness and ABI fixes (prerequisites) -- landed

A pass over the generated source with a host C++ compiler (`clang++ -std=c++14
-fsyntax-only`) found that several shapes the translator already accepts do **not compile
as plain C++** on the fpga backend, and the Zynq host/bitstream side has a few gaps that
would only surface on a board. None of these is a new feature; they are prerequisites for
A/B/C to be meaningful on hardware. Each fix keeps the user-facing spelling unchanged
unless noted in section 12.

Landed: D1-D12 are implemented. The 49-case conformance harness (D7) compiles every
supported shape with `clang++`/`g++ -std=c++14 -fsyntax-only -Werror -Wno-unknown-pragmas`
(the index-vector axes `blockIdx.x`/`threadIdx.x`/`gridDim.x` now resolve to the HLS
work-loop counter `_wi` and 1 instead of CUDA symbols); the agent's pushed file list
includes the extracted `mmio.py`. A real Vitis 2026.2 `v++ --compile --mode hls` run on
this machine (part `xq7z045`) confirmed the `.xo` shape the ABI check reads: the zip holds
`component.xml` (bundle names on `spirit:busInterface`: `s_axi_control`, `s_axi_control_r`,
`m_axi_gmem0`, ...; the `spirit:port` entries are individual pins) and
`drivers/<top>_v1_0/src/x<top>_hw.h` (`// control` and `// control_r` sections with
`XK_CONTROL_ADDR_*` / `XK_CONTROL_R_ADDR_*` defines, 64-bit pointer base addresses as two
32-bit words). `abi_check` reads the busInterface bundles first (falling back to
bundle-shaped port names) and now accepts a real synthesized `.xo`. Remaining hardware-side
confirmations: the real Vitis `DATA_PACK` spelling and the streamed Zynq protocol against a
real board.

### D1. HLS C++ type spellings

The translator's internal scalar names are OpenCL's (`uchar`, `ushort`, `uint`, `ulong`,
`long`). Because `_opencl_syntax` includes `fpga`, `render._device_type` emits them
verbatim, and plain C++ rejects `uchar`/`uint` in signatures, locals, casts and structure
fields (verified: a `uint8` kernel and a ctypes struct with a `uint32` member both fail).
HLS C++ is C++14: the fix maps the internal names the way CUDA does
(`uchar`→`unsigned char`, `ushort`→`unsigned short`, `uint`→`unsigned int`,
`long`→`long long`, `ulong`→`unsigned long long`) in `_device_type`,
`structs/layout._backend_type_name` and `field_type`'s bool spelling, driven by
`_hls_syntax` rather than `_opencl_syntax`. `half`/`float16` is refused by name on fpga
(there is no `half` type in the dialect; the user converts to `float32`), matching CUDA.

### D2. The work-loop bound for every domain spelling

`hls_render._hls_loop_bound` reads `work_size_dims` and calls `_shape_var`/`_tail_var`,
which only exist for shape parameters. Verified failures: `range(n)` emits `_n_tail0`,
`range(8)` emits `__shape8`, `np.ndindex(2, 3)` emits `__shape3 * __shape2`, and
`@kernel(domain="a")` emits a loop of `1` (so the body runs once instead of over the
domain). A bracket on a gid-style body is ignored for the same reason.

**Fix.** Every fpga top takes one trailing hidden scalar `int _hls_count`, and the loop is
`for (int _wi = 0; _wi < _hls_count; ++_wi)`. The launch sets it to the product of
`plan.loop_extents` (already computed in `_phase3`, covering `range(...)`, literals,
`enumerate([...])`, `ndindex`, element loops and `domain=`), or to the bracket's total
work-item count when a bracket is given (the existing coverage rule applies: a bracket
smaller than the magic loop's domain is refused). This removes every
`_shape_var`/`_tail_var` use from the HLS renderer and makes `get_global_id(0)`/`domain=`
actually iterate. The extra scalar costs one AXI-Lite register. The bracket becoming
meaningful on fpga is a behaviour change (section 12).

### D3. Kernel-body `return` claim

`returns._visit_kernel_return_inner` emits
`atomic_cmpxchg((volatile __global int*)(&_ret_claim[0]), 0, 1) == 0` under
`_opencl_syntax` (verified: `__global` and `atomic_cmpxchg` are undeclared). The HLS work
loop is serial, so the claim is a plain check-and-set:
`if (_ret_claim[0] == 0) { _ret_claim[0] = 1; _ret_site[0] = ...; _ret0[0] = ...; }`. The
host-side return machinery, slots and site table are unchanged. `raise`/`assert` already
emit plain slot stores and stay as they are; the stop flag's checkpoint reads are plain
loads.

### D4. OpenCL-only builtins leaking into HLS

With `_opencl_syntax` true for fpga, the translator routes `clamp`, `select`, `mix`,
`saturate`, `mad`, `smoothstep`, `rsqrt`, `exp2`, `abs_diff`, `hadd`, `rhadd`, `mul24`,
`mad24`, `dot`, `cross`, `normalize`, `length`, `distance`, `any`, `all`, the vector
relations, vector math and `np.clip`/`np.minimum`/`np.maximum` through OpenCL's native
functions (verified: `clamp(a[i], 0.0f, 1.0f)` is undeclared). **Fix:** `fpga` leaves
`_opencl_syntax` (which stays OpenCL C + MSL); the HLS path takes the existing CUDA-style
lowerings -- plain C++ expressions for the scalar forms (`select` as the ternary,
`clamp` as `min`/`max`, `mix`/`smoothstep` as arithmetic) and the generated
`pygpgpu_*` device helpers for the vector forms (`vector_helpers.py`), which are ordinary
C++ functions. `_hls_syntax` is the flag that selects the C++ spellings where the two
differ (D1, D3, D8). The dialect header adds `#include <cmath>` and pulls the math names
into scope for the fixed headers (`complex.h`, `quat.h`, `random.h` call `sqrt`, `log`,
`cos`, `exp` unqualified).

### D5. Vector types in the dialect header

C++ has no `float4`; generated code declares `float4*` parameters and calls
`make_float4(...)`, `make_float2(...)` for swizzles and the `pygpgpu_*` helpers for
arithmetic (verified: `float4` is undeclared). The dialect header defines the vector
types the translator uses (`float2/3/4`, `int2/3/4`, `uint2/3/4`, `double2/3/4`) as small
structs with the `.x/.y/.z/.w` members and the `make_<type>(...)` constructors; on Vitis
these can be `hls::vector<T, N>` wrappers or plain structs (plain structs keep the field
names the swizzle emitter reads; a `DATA_PACK` pragma or a bit-accurate width is a
toolchain detail). The `(float4)(...)` compound-literal spelling is never emitted for
fpga because `_opencl_syntax` no longer includes it.

### D6. Complex, quaternion and random values

Arrays of `c64`/`c128` and quaternion structs travel as pointers to the fixed-header
structs and compile once D1/D4 land (`#include <cmath>` from the dialect header). A
complex or quaternion **scalar** parameter travels by value (`c64 value`), which Vitis
HLS does not accept as an `s_axilite` top parameter: the first milestone refuses it by
name ("pass a one-element array instead"), the same answer the fixed-point scalar width
limit gives. `print()` stays refused on fpga (D12).

### D7. Static conformance harness

The existing codegen test compiles one `vecadd` source. Replace it with a table-driven
harness (`tests/test_fpga_backend/test_fpga_cpp_conformance.py`) that generates one kernel
for every supported shape -- each scalar width and signedness, integer wrap stores,
vectors and swizzles, a struct with scalar/vector/array members, complex and random
bodies, kernel returns, `raise`/`assert`, every builtin family from D4, multi-pass bodies,
and every domain spelling from D2 -- and compiles each with `clang++` or `g++`
(`-std=c++14 -fsyntax-only -Werror -Wno-unknown-pragmas`) against the Vitis dialect header
plus small stub headers for `ap_fixed.h`/`hls_stream.h` when those tracks land. No Vitis,
no license and no board are needed; CI runs it on GPU-less runners.

### D8. Narrow integer stores

`store_wrap._wrap_for_store` picks the `fmod`/`trunc` wrap only under `_metal_syntax` or
`_opencl_syntax`; for plain C++ it relies on the C cast, which is undefined for a float
outside the destination's range. Under `_hls_syntax` use the defined form: convert the
float through `trunc` to `long long` (or `unsigned long long`) and cast that to the
narrow destination, which performs numpy's modulo for every value; the dialect header
includes `<cmath>` for `trunc`.

### D9. Structure fields and `DATA_PACK`

`structs/layout.py` maps member types with `_backend_type_name` (D1) and the bool field
spelling; a structure passed by pointer to a top function gets `HLS_DATA_PACK(<name>)`
from the dialect header so Vitis packs its members into the AXI word width instead of
padding each member to 32 bits. The host layout already matches the packed dtype.

### D10. Zynq transport correctness

* **Launch serialization.** `Runtime.launch` uses the single agent connection and the
  board's one DDR scratch region without holding a lock; two threads calling the same
  device interleave registers and buffers. `Runtime.launch` and `program` take the
  device's `_lock` (and `connect`/`disconnect` take it while swapping the client).
* **Kernel identity.** A kernel's C name hashes its signature, not its body, so editing a
  body keeps the name while the `.xo` content changes. `Runtime.launch` checks
  `kernel_name in client.kernels()` and would keep running the old bitstream. The agent's
  `hello` reports a digest per kernel (from the map JSON, which records the `.xo` digest
  and the build marker), and the host redeploys when the digest differs.
* **64-bit scalar parameters.** `Board.run` writes one 32-bit word per scalar, but a
  64-bit `long`/`double` occupies two `control` registers. The descriptor already carries
  `bits`; the agent writes `ceil(bits / 32)` consecutive words (low first), and the
  register-map parser merges a 64-bit scalar's two entries into one parameter slot.
* **Large payloads.** `ZynqClient.launch` joins every array into one `bytes` object
  (doubling memory) and `protocol.MAX_PAYLOAD_BYTES` caps a launch at 1 GiB. The client
  streams the header then each array's memoryview in 8 MiB blocks; the agent writes each
  block to DDR as it arrives; read-back streams the same way. A transfer that fails
  mid-way reports the array and offset instead of dropping the connection.
* **Bitstream cache key.** `_cached_build` keys on the `.xo` digest, part and board part
  only; a custom `build_tcl` edit reuses the old bitstream. Include the TCL file's digest
  (and the Vivado version) in the marker.
* **Compiler cache key.** `HlsCompiler._digest` uses the platform's basename; include the
  full platform path, the `v++` version (queried once) and the dialect header (already
  folded in).

### D11. Bitstream TCL wiring

`build_bitstream.tcl` connects `ps/M_AXI_GP0` directly to two slaves
(`s_axi_control`, `s_axi_control_r`) and every `m_axi_*` master directly to `S_AXI_HP0`;
a block design cannot connect one master to two slaves or several masters to one slave
without an interconnect, so `validate_bd_design` rejects it for any kernel with more than
one pointer argument (which is almost every kernel). The template adds an
`axi_interconnect` for the control slaves and an `axi_interconnect`/`smartconnect` for the
`m_axi` masters to `S_AXI_HP0`, and the build prints/validates the address map for every
`m_axi` port.

### D12. Post-compile ABI check, `print()` refusal and read-back flags

* **ABI check.** After `v++` produces the `.xo`, read its `component.xml`/`hw.h` and
  verify the AXI-Lite bundle names and register counts against the generated signature
  (one `control` bundle with `ap_ctrl` + scalars, one `control_r` with the pointer base
  addresses, one `m_axi` port per pointer). A mismatch fails on the host with the actual
  port names rather than on the board with a wrong register write. The two-bundle layout
  and the `component.xml`/`hw.h` shape were confirmed against a real Vitis 2026.2 HLS
  synthesis (see the Track D status note).
* **`print()` stays refused on fpga.** The existing translation-time refusal (write into
  an array and inspect it on the host, or run on opencl/cuda) is kept; no record buffer
  is added. The message is unchanged.
* **Read-back flags.** `HlsCompiler.argument_layout` marks every parameter `Readed |
  Writed`, so read-only inputs are copied back over TCP after every launch. The
  translator's `atomic_targets` set already names every written array (a store into an
  element records it); the fpga compile step sets `kernel_flags = Readed` for parameters
  not in that set and keeps the bidirectional default for the written ones and the
  return/exception slots.

---

## 11. Track E -- transports, deployment and host-side simulation

These are larger gaps the three tracks do not close by themselves.

### E1. XRT transport for array kernels (Alveo)

`Kind.XRT` is a placeholder, so an Alveo platform cannot run at all. Implement it for the
array model first: `v++ --link` the `.xo` into an `.xclbin` (with the platform's
connectivity/vivado flags), program the card through the Xilinx XRT OpenCL platform
already discovered by `_opencl_xilinx_platforms`, bind buffers and scalars through XRT's
kernel argument API, run and read back. `default_kind_for` gains the Alveo part prefixes
(`xcu*`, `xcau*` -> `XRT`; Versal platforms are classified by their platform name until a
Versal agent template exists) and a platform-based device chooses by platform metadata
rather than by part alone. Streaming on XRT (C2) builds on the same kind.

### E2. JTAG bridge for PL-only parts (`xc7a200t`)

A pure PL part has no processor to run the Linux agent, so its default kind is
`JTAG_BRIDGE` and `connect()` currently refuses. Implement it with a PL-only bitstream
template: `jtag_axi` master + AXI interconnect + the HLS IP + AXI BRAM (or an external DDR
if the board has one) for the arrays, and an `xsdb`/hw_server driver on the host that
writes/reads the BRAM and the AXI-Lite registers, starts the kernel and polls `ap_done`.
The kernel side does not change (`m_axi` + `s_axilite`); only the packaging TCL and the
transport class are new. The `connect()` target spelling for JTAG (a cable/server address
instead of an IP host) is a usage decision (section 12).

### E3. Multi-kernel bitstreams (the specialization problem)

Today every kernel gets its own Vivado build and flash, and switching between two kernels
rebuilds and reflashes. A bitstream can hold several HLS IPs behind one interconnect and
one `jtag_axi`/PS master: build once with every kernel in the set, then select the IP by
base address. The agent's register map grows a kernel -> base map.

**What a "kernel" is in the bitstream is a SPECIALIZATION, not the `@kernel` object.** A
decorated kernel has no device code of its own: the translator specializes it per call on
the argument types (`sig`, from `infer_ctype` of the actual values), the `int=`/`float=`
mapping, baked shared shapes, the receiver's class and the helper closure -- all folded
into the C name (`name_<hash>`) and the cache key. `k1` and `k2` are placeholders until
they are called with values:

* `k(a32, out32)` and `k(a64, out64)` are two different specializations, two HLS tops,
  two `.xo` files and two IPs in the bitstream (`k_<hash32>` and `k_<hash64>`);
* a call with a new dtype, a new `Fxp` format, a different `int=`/`float=` mapping, a
  different `local_array_per_group` shape from a parameter, or a different receiver
  subclass is another specialization;
* shapes, array lengths and scalar values are NOT part of the identity (except a
  `local_array_per_group` parameter shape): the same `k` over a length-8 and a length-1024
  array is one IP.

So `deploy(kernels=[k1, k2])` cannot mean "compile the function objects": it has to name
the specializations to include. **The design is an explicit `PyKernel.compile` plus a
deploy-on-call rule**:

```python
arg_types = (np.ndarray[tuple[int], np.float32],
             np.ndarray[tuple[int], np.float32],
             np.float32)
k["fpga:xc7z020"].compile(arg_types)
k["fpga:xc7z020"].compile((np.ndarray[tuple[int], np.float64],
                           np.ndarray[tuple[int], np.float64],
                           np.float32))
# mapping form, by parameter name
k["fpga:xc7z020"].compile({"a": np.ndarray[tuple[int], np.float32],
                           "out": np.ndarray[tuple[int], np.float32],
                           "factor": np.float32},
                          unroll=4, pipeline_ii=1, clock_period_ns=10.0)
# ... any number of specializations, on any kernels, for this device ...

k["fpga:xc7z020"](a32, out32, np.float32(2.0))   # first call on the device
```

**What `compile` does.** `k["fpga:..."].compile(arg_types, *, unroll="auto",
pipeline_ii=1, clock_period_ns=None)` -- the device comes from the selector bracket,
exactly as a call does (`k["fpga"]`, `k["fpga:0"]`, `k["fpga:<platform>"]`, a bare device
name, or the kernel's default device when the bracket names none); there is no
`device=` keyword. `arg_types` is **one** argument holding every parameter's type: a
tuple/list in declaration order, or a dict keyed by parameter name (missing names take
the parameter's default; a defaulted scalar may be omitted). It builds the same
specialization identity a call would (`sig` from `arg_types`, the `int=`/`float=`
mapping, helper closure, receiver class, baked shared shapes, the compile options), runs
the translator and `v++` for that one specialization -- one invocation with
`syn.top=<that specialization's top>` (cache hit if its `.xo` already exists) -- and
**registers it in the device's compiled set** under `(kernel, sig)`. It
never touches the board: no Vivado run, no flash. It returns a small handle (`c_name`,
`.xo` path, signature) for introspection. The bare `k.compile(arg_types)` is the same
with the kernel's default device (the selector it would use for a bare call).

**Options and the call path.** The options (`unroll`, `pipeline_ii`, `clock_period_ns`)
are part of the specialization identity: they change the generated source and its C name
hash, so `compile(arg_types)` and `compile(arg_types, unroll=4)` are two different
specializations (two `.xo`, two IPs if both deployed). On a call, the device looks for a
compiled entry matching `(kernel, sig)`; if one exists it is used with its options (the
latest `compile` for that signature wins when several were made with different options);
if none exists the call compiles with the defaults and adds it to the pending set.

**The synthesis unit is the top function, not the file (confirmed against Vitis 2026.2).**
A module's generated source holds every specialization of every kernel in that module, so
per-kernel options cannot be "compiler flags for the file". They do not need to be: `v++`
takes `syn.file=<source>` and `syn.top=<one top function>` in `kernel.cfg`, and `[hls]`
options such as `clock=<ns>` are read per invocation for that one top. Two tops in one
source therefore give two independent invocations with the same `syn.file` and different
`syn.top`, two `.xo` artifacts, and two IPs. The compiler wrapper is keyed accordingly:
`HlsCompiler.config_text(top)` / `artifact_path(top)` / `compile(top)` take the top
function, the digest folds the top name in as well as the source bytes, platform, dialect
header and `v++` version, and the artifact is named `<source>.<top>.<digest>.xo` (the work
directory also holds `impl/ip/<vendor>_com_hls_<top>_<ver>.zip`, so the `<top>.zip` is
picked explicitly). `Program.artifact_for(name)` synthesizes and caches per top, and a
multi-pass body's per-pass read-back flags follow the pass's own written set.

**Bitstream clocks: partition by clock period (decided).** A loaded bitstream (PL
configuration) is one set of clock networks, and every IP is synthesized against its
target period, so IPs with different `clock_period_ns` cannot share one clock net. The
bitstream therefore carries **one clock domain per distinct period** in its deploy set;
it is not collapsed to the tightest period and does not force a bitstream per period:

* **Grouping.** A specialization's `clock_period_ns` (normalized to a period in ns;
  `None` means the board/platform default period) is its clock-domain key. The deploy set
  is partitioned by that key. `unroll` and `pipeline_ii` stay purely per-specialization
  and never create a domain.
* **One fabric clock per domain.** On Zynq-7000 the PS exposes four fabric clocks
  `FCLK_CLK0..3`. The default period keeps `FCLK_CLK0` (a set with only default-period
  specializations generates the same single-clock design as today); the other distinct
  periods take the following clocks in ascending period order (tightest first), so the
  period -> `FCLK_CLKk` assignment is deterministic from the set. Each clock is
  programmed through the PS preset (`PCW_FPGA<k>_PERIPHERAL_FREQMHZ = 1000 / period_ns`);
  if the PS cannot generate the requested frequency exactly, the realized clock must not
  be faster than requested (round the period up), and the timing constraint uses the
  requested period.
* **Per-domain clock and reset.** Every IP of a domain connects `ap_clk` only to its
  domain's fabric clock, with its own `proc_sys_reset` whose `slowest_sync_clk` is that
  clock, driving the domain IPs' `ap_rst_n`.
* **Crossings are the interconnect's job, never a raw wire.** The PS `M_AXI_GP0` and
  `S_AXI_HP0` ports run on the PS's own interface clocks, so the control path and the
  `m_axi` data path each cross from a domain clock to a PS clock. The block design keeps
  one `axi_interconnect` per path whose per-port clock pins are driven by the clock of
  the side they belong to (`Snn_ACLK` / `Mnn_ACLK` per port); the interconnect inserts
  the clock conversion for a port whose clock differs from the other side's. A
  hand-written template may spell that crossing as an explicit AXI clock converter
  instead; either way no AXI channel is wired between two clock nets directly.
* **Limit and refusal.** More distinct periods than the PS exposes fabric clocks refuses
  at deploy with a `DeployError` naming the periods, the specializations in each and the
  limit (align the periods, or split into separate bitstreams / a full reconfiguration).
* **Build identity.** The generated TCL already depends on the set; the clock plan
  (period -> `FCLK_CLKk`, the PS frequency properties and the per-domain resets) is part
  of that generated text, so the build-cache key (sorted `(c_name, xo_digest)` pairs, part,
  board part, TCL digest, Vivado version) changes whenever the plan does. The agent is
  unchanged: it addresses kernels by AXI-Lite base and DDR, and clock domains are
  transparent to it. The compiled/deployed records may carry each kernel's period for
  diagnostics; the public helper tuples stay `(c_name, xo_digest)`.
* **Runtime.** A deploy set with a new period is a changed set and rebuilds/reflashes the
  bitstream as a whole (full reconfiguration); partial reconfiguration is out of scope
  for E3. The hardware limit is the PS fabric-clock count, not the clock region layout:
  two domains may share a clock region.

**What a call does.** Every fpga launch on a device, before launching, computes the
*deployed* set from the agent (`hello` reports each kernel's C name and `.xo` digest,
D10) and compares it with the device's *compiled* set:

1. if the called specialization was never compiled, compile it now (HLS, cached on
   disk) and add it to the compiled set;
2. `pending = compiled - deployed` (keyed on `(c_name, .xo_digest)`); a compiled entry
   whose C name is deployed with a different digest -- a body edit, new options -- counts
   as pending and replaces the old one;
3. if `pending` is empty: launch directly (the common steady state);
4. otherwise run **one** Vivado build whose IP set is `deployed ∪ pending` (= all
   compiled specializations for the device), flash it, push every kernel's register map,
   restart the agent with the kernel -> base table, update `deployed`, then launch.

So the user controls when the expensive Vivado run happens: compile everything wanted,
then the next call (of any kernel on that device) deploys the whole pending batch in one
bitstream together with the called specialization. Compiling more after a call leaves
them pending until the next call. No call ever pays more than one Vivado run, and a
session that never calls a new specialization pays none.

**Type-spec spelling.** There is no new `Array` wrapper: numpy's own annotation
spellings carry the element type (and optionally the shape), and a bare scalar type or
an example value works too:

* an array: `np.ndarray[tuple[int], np.float32]`, `np.ndarray[Any, np.dtype[np.float32]]`
  (`numpy.typing.NDArray[np.float32]`), `np.ndarray[np.float32]` (the one-argument
  shorthand numpy accepts), `np.ndarray[tuple[int, ...], np.dtype[np.float64]]`; the
  **element dtype** is read from the annotation's dtype argument (`typing.get_args`), the
  shape argument is validated against the kernel's declared shape use but is not part of
  a specialization -- any rank/shape of that dtype maps to the same kernel;
* a scalar type: a numpy scalar type or dtype (`np.float32`, `np.dtype("int64")`), a
  ctypes scalar class, or the device type name string -- the same spellings
  `@kernel(float=...)` accepts, plus `Fxp`/`Stream` descriptors when those tracks land;
* or an **example value** (`np.zeros(0, np.float32)`, `np.float32(1.0)`, a struct
  instance, a vector) -- a value goes through the same `infer_ctype` path a call does,
  which is the only way to spell a struct, vector, `Fxp` array or `Stream` unambiguously
  and the only way for a body whose specialization depends on a *value* (see below).

A parameter whose type cannot be inferred from a type spec (a struct class, a vector
type, a `local_array_per_group` shape taken from a parameter, an outer-scope value whose
type is inferred from the runtime value) needs an example value for that parameter inside
`arg_types`. The refusal names the parameter and the value spelling. `np.ndarray` without
a dtype argument (the unsubscripted class) is refused with the spelling above;
`np.ndarray[Any, Any]` is refused the same way because its dtype is untyped.

**State and edge cases.**

* The compiled and deployed sets live on the `Device` (per fpga device, keyed by
  `(c_name, .xo_digest)`), so `compile` on one kernel and a call on another share one
  bitstream. A fresh process starts with an empty compiled set and reads the deployed set
  from the agent: a call whose specialization is already flashed (matching digest)
  compiles from the disk cache and launches without Vivado.
* `compile` for a specialization that is already deployed is a no-op; a recompile that
  changes the `.xo` digest makes it pending again.
* A `compile` that fails (translator or `v++` refusal) raises `CompileError` and adds
  nothing to the set.
* A device with no connection (`LINUX_AGENT` before `connect`) can still compile (the
  `.xo` is host-side); the deploy step needs the board and is what `connect` enables.
* `device.compiled` / `device.deployed` (read-only views of the sets) and
  `device.deploy_pending()` (the explicit flush, same as the call-time step) let a user
  or test inspect/flush without launching.
* The bitstream's build cache key is the sorted list of `(c_name, xo_digest)` pairs plus
  part, board part, build TCL digest and Vivado version; an unchanged set reuses the
  bitstream and only reflashes when the board's digest differs. A specialization's
  `clock_period_ns` is already folded into its `.xo` (synthesized at that period), and
  the period -> fabric clock plan is part of the generated TCL, so a set with a new or
  changed period is a different key and rebuilds the bitstream.
* Specializations in one deploy set may request different `clock_period_ns`: they are
  grouped by period and each distinct period gets its own PS fabric clock (the default
  period on `FCLK_CLK0`, the others on the following clocks in ascending period order),
  each with its own reset; the AXI interconnects convert between a domain clock and the
  PS interface clocks. More distinct periods than the PS exposes fabric clocks refuses
  at deploy naming the periods and the limit. See E3, "Bitstream clocks".
* Memory/area grows with the number of specializations in the set; `device.forget(c_name)`
  (or a session reset) drops one from the compiled set so the next deploy builds without
  it.

**Cost model.** `v++` synthesis is per specialization and cached on disk; Vivado is one
run per changed `(c_name, xo_digest)` set (the union of deployed and pending at call
time); a call whose specialization is already deployed and has nothing pending costs
nothing; the first call after one or more `compile`s costs one Vivado run + one flash.

### E4. Board metadata and automatic `board_part`

`build_bitstream.tcl` takes `board_part` from `connect()`; a platform `.xpfm` usually
carries the board identity, so `platform_board_part(xpfm)` reads it and `connect()` uses
it when the caller did not pass one, failing with the expected spelling if the platform
has none.

### E5. Host-side simulation of the generated HLS C++ (`k["fpga:sim"]`)

Once D1-D8 land, the generated source is valid C++14 for plain kernels. A tiny C wrapper
that calls the top function with the caller's buffers, compiled with the host compiler
into a shared library and loaded through ctypes, runs the *generated* kernel on the CPU
without Vitis, a license or a board. This is a functional check of the translator and
emitter (and a fast oracle for fixed-point/stream tests) -- not a timing model.

**Spelling: `k["fpga:sim"]`**, a pseudo-device of the fpga backend selected the same way
as any device (`k["fpga:sim"]`, `k["fpga:sim"].launch(...)`, `k["fpga:sim"].compile(...)`,
`get_device("fpga:sim")`); `sim` is reserved and never appears in `list_devices()`
(which lists the real toolchain platforms/parts). It behaves like the other fpga
selectors:

* `k["fpga:sim"].compile(arg_types, *, unroll=..., pipeline_ii=..., clock_period_ns=...)`
  translates the specialization and builds the host shared library (cached under
  `__fpgacache__/pykernels/__fpgacache__/sim/` keyed by the source digest and host
  compiler version) -- no `v++`, no `.xo`;
* `k["fpga:sim"](args)` runs the generated kernel through ctypes on the caller's buffers,
  with the same scalar/array packing the device path uses (host-endian types, the
  vector/struct layouts the generated source declares); `launch()` returns a settled
  `Future` like the other fpga forms;
* the compile options have the same meaning as on the device (they shape the generated
  source, so `unroll`/`pipeline_ii` are exercised by the simulation), while
  `clock_period_ns` is accepted and ignored (no timing model);
* `sim` never deploys, never touches a board and does not participate in the device's
  compiled/deployed bitstream sets;
* a kernel whose generated source needs a Vitis-only feature (fixed-point `ap_fixed`
  without a host stub, `hls::stream` without a host stub) refuses on `sim` by name until
  the host stubs for that track land (D7's stub headers are the starting point).

`get_device("fpga:sim")` returns a device object whose `current_toolchain` is the
default toolchain and whose `name` is `sim`; it is excluded from `fpga_platforms()` and
`fpga_device_names()`.

### E6. Export a compiled specialization (`handle.export`)

Export hangs on the **compiled specialization handle** `k["fpga:..."].compile(arg_types, ...)`
returns, not on the bare `@kernel` object: a kernel object carries no types until a
specialization is named, so there is nothing to export from it. The handle knows the
`c_name`, the `.xo`, the signature and the device; exporting it writes everything needed
to take that specialization into the user's own Vitis/Vivado flow, so a traditional
engineer can add constraints, ILA/VIO, IP or a custom block design:

```python
h = k["fpga:xc7z020"].compile((np.ndarray[tuple[int], np.float32],
                               np.ndarray[tuple[int], np.float32],
                               np.float32))
h.export("exported/k_float32")
```

* the generated HLS C++ source(s) the specialization lives in (helpers included) and
  the dialect header `include/<toolchain>/hls_dialect.h`;
* the `v++` HLS config (`kernel.cfg`: platform/part, `syn.file`, `syn.top`);
* the compiled `.xo` for the handle's device (compiled by `compile` already);
* the Vivado bitstream TCL template and the device's recorded settings as
  `settings.json` (`platform_path`/`part`, `vitis_root`, and what `connect()` recorded:
  `board_part`, `ddr_base`, `ddr_size`, `remote_dir`, `kind`, `build_tcl`), so the TCL
  can be re-run with the same values;
* the specialization's register map / ABI summary (`<c_name>.json`: top name, parameter
  order, AXI-Lite offsets, `m_axi` ports) read from the `.xo`;
* a short `README` with the commands (`v++ --compile --mode hls --config kernel.cfg`,
  `vivado -mode batch -source build_bitstream.tcl ...`).

`export` is fpga-only (the handle exists only there), read-only for the runtime (no
board, no flashing) and returns the directory written. This is the "take over from
here" exit for freedom-oriented users; it adds no runtime behaviour. A convenience
`k["fpga:..."].export(directory)` on the kernel object is deliberately **not** provided:
with several compiled specializations it would not know which one to export.

### E7. Optional agent authentication

The agent binds `0.0.0.0` and accepts unauthenticated TCP; an optional shared token
(`connect(..., token=...)`, agent `--token`/environment) checked on every request closes
the obvious lab-network gap without changing the default single-machine flow.

---

## 12. Usage-affecting decisions

The following change what a user writes or what an existing spelling means. Confirmed
items are settled design; pending items are not implemented until confirmed.

**Confirmed:**

* **Compile options on `PyKernel.compile` (A1).** `compile(arg_types, *, unroll="auto",
  pipeline_ii=1, clock_period_ns=None)`; the options are part of the specialization
  identity, fpga-only, no `@kernel(hls=...)` keyword and no `HlsOptions` object.
* **`handle.export(directory)` (E6).** New method on the handle
  `k["fpga:..."].compile(...)` returns (fpga only; the bare kernel object has no types
  to export), exporting that specialization's sources, dialect header, `kernel.cfg`,
  the `.xo`, the Vivado TCL and the device settings (`settings.json`).
* **Multi-kernel bitstream (E3): `PyKernel.compile` and deploy-on-call.** The method is
  `k["fpga:..."].compile(arg_types, *, unroll=..., pipeline_ii=..., clock_period_ns=...)`
  (the device comes from the selector bracket, as on a call; a bare `k.compile(...)`
  uses the kernel's default device; `arg_types` is one tuple/list/dict of every
  parameter's type, using `np.ndarray[...]` annotations, scalar types and example values;
  no `Array` wrapper) and registers a specialization in the device's compiled set. Any
  fpga call on that device then deploys all compiled-but-not-deployed specializations
  (plus the called one, compiled if needed) in one Vivado run.
* **Host-side simulation spelling (E5): `k["fpga:sim"]`.** A reserved pseudo-device of
  the fpga backend (`k["fpga:sim"]`, `.launch()`, `.compile()`,
  `get_device("fpga:sim")`), excluded from `list_devices()`/`fpga_platforms()`; runs the
  generated C++ through a host-compiled shared library, no Vitis/license/board; options
  apply except `clock_period_ns` (ignored).
* **Clocks in a multi-kernel bitstream (E3): partition by clock period.** Specializations
  are grouped by `clock_period_ns` (normalized; `None` = the default-period domain); each
  distinct period gets its own PS fabric clock (`FCLK_CLK0` for the default period, the
  others on the following clocks in ascending period order) with its own reset, and the
  AXI interconnects convert between a domain clock and the PS interface clocks. More
  distinct periods than the PS exposes fabric clocks refuses at deploy. `unroll` and
  `pipeline_ii` remain per-specialization only. See E3, "Bitstream clocks".

**Pending:** none. The remaining decisions were settled as follows:

* **Bracket and `domain=` on fpga (D2) -- make them meaningful.** A bracket
  `k[(blocks, threads)]` is the work-item count for gid-style kernels (the same coverage
  rule as the GPU backends: a bracket smaller than the magic loop's domain is refused),
  and `@kernel(domain=...)` iterates the declared domain. Both go through the hidden
  `_hls_count` parameter (D2); nothing is silently ignored on fpga.
* **`print()` on fpga (D12) -- stays refused.** No record buffer; the translation-time
  refusal is kept.
* **E3 helper entries -- provided.** Read-only `device.compiled` and `device.deployed`
  (tuples of `(c_name, xo_digest)`), `device.deploy_pending()` (explicit flush, the same
  step a call runs), and `device.forget(c_name)` (drop one specialization from the
  compiled set).
* **JTAG `connect()` spelling (E2) -- `[user@]host:port` of the `hw_server`, defaulting
  to `localhost:3121`.** The same address grammar as the Linux agent, with the Xilinx
  hardware-server port as the default; an empty string means `localhost:3121` (the local
  cable). `xsdb` is still the tool that drives the cable.
* **Alveo default kind (E1) -- platform metadata first, part prefix as fallback.** A
  platform whose `.xpfm`/board metadata names a PCIe card (Alveo/`xcu*`/`xcau*` parts)
  defaults to `Kind.XRT`; the `default_kind_for` table gains the `xcu`/`xcau` prefixes so
  a part-level Alveo target also resolves to `XRT`. Zynq/ZynqUS+ keep `LINUX_AGENT`,
  Versal keeps `LINUX_AGENT` until a Versal agent template exists (its platforms default
  by name).
* **Agent token (E7) -- optional, default off.** `connect(..., token="...")` sends the
  token in the request header; the agent accepts `--token` or `PYGPGPU_AGENT_TOKEN` and,
  when set, rejects requests without it. With neither set the agent behaves exactly as
  today.
