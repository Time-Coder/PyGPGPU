# `@kernel` and `@graph` body reference

This document lists what a `@kernel` body and a `@graph` body may contain, what
is refused, and what silently computes something different from python. Every
row was observed on real devices, not inferred from the code:

| Backend | Device | Notes |
|---|---|---|
| cuda | NVIDIA GeForce RTX 4070 Laptop GPU | |
| hip | AMD gfx1036 (ROCm 7.2, Windows) | |
| opencl | pocl CPU device | `cl_khr_command_buffer` 0.9.4 |
| python | the interpreter backend | the oracle every device must agree with |

Tested at commit `8e47a79`. Each defect has an ID (`G-` for `@graph`, `K-` for
`@kernel`), a severity, a minimal reproducer, what python does, what the device
does, and the suspected cause where the code makes it clear. Severity:

- **S1 wrong result**: the call returns normally and the numbers are wrong.
- **S2 side effect then error**: the call raises, but only after changing the
  caller's data.
- **S3 divergence**: the device and the python backend disagree (one raises, or
  they answer differently), or a call fails with an internal error instead of a
  message.
- **S4 misleading message**: the refusal is correct but the message names the
  wrong cause or position.

The defects are recorded, not fixed. Each fix should come with a test that runs
the reproducer on every backend.

## Contents

1. [Defect summary](#1-defect-summary)
2. [`@graph`: what a body may contain](#2-graph-what-a-body-may-contain)
3. [`@graph`: defects](#3-graph-defects)
4. [`@kernel`: what a body may contain](#4-kernel-what-a-body-may-contain)
5. [`@kernel`: defects](#5-kernel-defects)
6. [Answers to the ten questions](#6-answers-to-the-ten-questions)
7. [Verified as working](#7-verified-as-working)

## 1. Defect summary

| ID | Severity | Area | One line |
|---|---|---|---|
| G-10 | S3 | graph constants | Module constants are frozen on the device and re-read by the oracle |
| K-01 | S1 | kernel size | Over 2**31 elements: HIP returns with nothing written; CUDA poisons the process |
| K-02 | S1 | kernel scalars | A scalar rebound inside the magic loop is per work item, not cumulative |
| K-03 | S1 | kernel scalars | A running value read inside the loop races or restarts per item |
| K-04 | S1 | kernel arrays | A loop-carried array dependency races with no diagnostic |
| K-05 | S1 | kernel objects | A plain store to an object member inside the loop races |
| K-06 | S1 | kernel host region | A write to an input above the loop is lost on the device |
| K-07 | S1 | kernel_import | A pointer argument of the wrong dtype is converted silently, losing precision |
| K-08 | S1 | inline block | A local assigned after the loop in a block never reaches the caller |
| K-09 | S3 | kernel objects | `obj.count += 1` in the loop fails with a raw compiler error |
| K-10 | S3 | kernel signature | Keyword-only and `*args` parameters crash with an internal `TypeError` |
| K-11 | S3 | kernel helpers | A helper's default or keyword-only argument fails |
| K-12 | S3 | kernel size | A zero-length array raises a driver error |
| K-13 | S3 | kernel semantics | Python raises, the device returns a value (several operations) |
| K-14 | S3 | kernel semantics | Python accepts, the device refuses (several spellings) |
| K-15 | S3 | kernel host region | The magic loop variable is undefined after the loop on the device |
| K-16 | S4 | kernel host region | A creation sized with `int(...)` raises `IndexError` instead of the documented message |
| G-17 | S1 | graph creations | A creation's device buffer is never initialized: `np.zeros` reads uninitialized memory |

## 2. `@graph`: what a body may contain

A `@graph` body is never executed on a device path. The builder walks it once
and records a fixed plan; the `python` backend runs it as written. Anything the
walk does not recognize is refused at the first call, before any launch.

### 2.1 Statements

| Statement | Status | Behaviour |
|---|---|---|
| `k[(n,)](a, b)` | supported | A spine node: runs after everything recorded before it |
| `k[(blocks, threads)](a)` | supported | Same, CUDA's pair spelling on every backend |
| `fa = k[(n,)].launch(a)` | supported | A free limb; `fa` is a token |
| `fa.wait()` / `fa.result()` | supported | Every later node depends on `fa` |
| `with fa, fb:` | supported | Nodes inside the block depend on `fa` and `fb` |
| `for i in range(3):` | supported | Unrolled at build; bounds must be literals or module constants |
| `if DEBUG:` (build-time value) | supported | Folded at build; only the taken branch reaches the plan |
| `if flag:` (graph parameter) | cuda only | A conditional node; hip/opencl refuse the plan |
| `tmp = np.zeros(4, dtype=np.float32)` | supported | A plan-owned buffer, see 2.4 |
| `return a` / `return a, b` | supported | Hands back graph parameters, see 2.5 |
| `pass`, comments | supported | Ignored |
| `k(a)` with no bracket | refused | The geometry is frozen; the build refuses the bracketless spelling |
| `x = 1`, `x = a + b` | refused | Message names the host work the plan cannot carry |
| `self.x = 1` | refused | Message names the receiver member store |
| `global X` / `nonlocal X` | refused | |
| `while ...:` | refused | The topology is fixed |
| `for x in seq:` / non-literal `range(n)` | refused | |
| `print(...)` | refused | Message names the builtin and why (`print` runs on the host) |
| `assert ...` | refused | |
| A docstring | supported | Inert python: it binds nothing and runs no work |
| `if flag:` nested in a runtime `if`, or runtime `elif` | refused | One branch level only |
| `if not flag:`, `if n > 0:` over a parameter | refused | The condition must be a bare parameter |
| `return` inside a runtime `if` | refused | |
| `return a + 1`, `return tmp` | refused | Only graph parameter names may be returned |

### 2.2 Callees

| Callee spelling | Status |
|---|---|
| A module-level `@kernel`, by bare name | supported |
| `self.<kernel>` in an instance-method graph | supported, read-only members (section 2.6) |
| `cls.<kernel>` in a classmethod graph | supported (both decoration orders) |
| `module.kernel` (any attribute that is not the receiver) | refused |
| A `kernel_import` kernel, by attribute or bound to a bare name | refused |
| A plain python function, even one that only launches kernels | refused |
| Another `@graph` | refused |
| An AD form (`k.grad()[...]`) | refused |
| `(k1 if DEBUG else k2)[...]` | refused |
| `k["cuda"](...)` | refused: select the backend on the graph object |

A node's kernel is also refused at build when it returns a value, launches
another kernel from device code, has more than one magic loop, carries
statements outside its dispatch loop (host-region code above it, a tail after
it), reads or writes an outer scope (`global`/`nonlocal`, a closure cell, a
module global), or is fed a python object through a graph parameter -- every
shape whose compiled signature would carry hidden device parameters the
node's argument mapping does not bind, refused at build with its reason.

### 2.3 Arguments of a node call

| Argument | Status | Behaviour |
|---|---|---|
| A graph parameter, by bare name | supported | Arrays upload and read back; scalars update per call |
| A literal or module constant (`2.0`, `SCALE`, `W / 4`) | supported | Snapshotted into the plan; see [G-10](#g-10) |
| A body creation (`tmp`) | supported | The plan's own buffer |
| `self.factor` (scalar member) | supported | Read from the instance per launch (baked on opencl) |
| `self.table` (array member) | supported | Graph-owned buffer refreshed per launch, read-only |
| Keyword arguments (`v=5.0`) | supported | |
| An omitted argument with a scalar default | supported | The default snapshots into the plan |
| An omitted argument with an array default | refused | |
| `a + 1`, `a[0]`, `obj.x` (non-receiver), a ternary | refused | "cannot evaluate" |
| A `for` loop variable | refused | "not a parameter of this graph" |
| `self` itself, as an argument | refused | |
| A python object (struct-like argument) | refused at build | A struct pointer the plan cannot bind |
| An `Image` | refused at the first call |
| A `gnp` array | supported (its own device copy) |
| A non-contiguous view | refused on output arrays |

### 2.4 Creations

Only `np.zeros`, `np.ones`, `np.empty` and `np.full`, assigned to one plain
name, with integer sizes known at build and `dtype=` given as a keyword
(`np.float32`, ...; `np.full` requires it).

| Spelling | Status |
|---|---|
| `np.zeros(4, dtype=np.float32)` | supported |
| `np.zeros(4, np.float32)`, a positional dtype | supported (numpy's own reading) |
| `np.zeros(2, 2)`, a positional int where the dtype slot sits | refused (numpy reads the second positional as the dtype) |
| `np.zeros((2, 3), ...)`, a tuple shape | refused |
| `np.zeros(n, ...)` over a parameter | refused |
| `np.zeros_like`, `np.arange`, `np.array`, `np.float32(2.0)` | refused |
| Creating one name twice, or shadowing a parameter or token | refused |
| `return tmp` | refused |

### 2.5 Returns

`return a` and `return a, b` hand back the caller's own objects, which the
launches wrote in place; `r[0] is a` holds. A scalar graph parameter may be
returned too. A bare `return` answers `None`. Nothing after a `return` reaches
the plan, on the blocking call AND through `launch().result()`.

### 2.6 The receiver (`self`)

In an instance-method graph, `self.<kernel>[...](...)` launches the owner
class's method kernel with the call's instance. Scalar members travel in a
struct, array members as their own buffers, and both are refreshed per call.
Members are read-only: a method kernel that writes `self.x`, `self.x += v` or
`self.arr[i]` is refused at build, and so is a module kernel that writes
through a member argument. The graph body itself cannot assign `self.x`.
Classmethod graphs work in either decoration order (a classmethod-OUTERMOST
graph's own bracket is python's binding rule -- a `MethodType` is not
subscriptable; the direct call and the `__func__` bracket are the spellings).

### 2.7 Calls, caching and concurrency

- The plan is built once per graph object, at the first call, from that call's
  argument types and receiver. Module constants are read at that moment
  ([G-10](#g-10)).
- One executor is built per backend, device and argument signature (dtypes and
  shapes, plus receiver member shapes; on opencl also scalar values).
- `g[backend](...)`, `g(...)`, `g.launch(...)` and keyword arguments work
  (a method graph's bare `GraphKernel` bracket resolves the receiver the
  way the bound call does).
- Sixteen `launch()` calls in flight from one thread are correct; calls from
  several threads on one graph object are correct too (the executor's
  per-call launch section is serialized).
- One graph object can be called on cuda, hip and opencl in one process.

## 3. `@graph`: defects

<a id="g-10"></a>
### G-10 (S3) Module constants are frozen on the device and re-read by the oracle

```python
SCALE = 2.0

@graph
def g(out):
    fill[(4,)](out, SCALE)

g["cuda"](out)      # 2.0
SCALE = 5.0
g["cuda"](out)      # device: still 2.0    python backend: 5.0
```

The same split applies to a folded `if DEBUG:`: the device keeps the branch
chosen at the first call, the python backend follows the new value. Freezing is
the documented plan contract, but the two backends answer differently.

<a id="g-17"></a>
### G-17 (S1) A creation's device buffer is never initialized

```python
@graph
def g(out):
    tmp = np.zeros(4, dtype=np.float32)
    copy[(4,)](tmp, out)

out = np.full(4, 7.0, np.float32)
g["cuda"](out)      # python: [0 0 0 0]   device: garbage (uninitialized pages)
```

The plan freezes the creation's shape and dtype, and the oracle creates a
fresh `np.zeros` per call (`empty` reads as zeros) -- but the executor
allocates the graph-lifetime buffer with the driver's raw allocator and
never writes a byte: `np.zeros`' answer on a device is whatever memory was
there. The plan's `creation_fill` (the `np.full` values) is read by the
oracle only. A fresh allocation that happens to land on zeroed pages
passes, which is why single runs looked correct. Found while fixing G-13
(a positional-dtype creation's buffer contents were garbage between tests).
The fix belongs on the executors: zero the buffer (or fill it from
`creation_fill`) once at instantiation.

## 7. Verified as working

These were checked for silent errors and were correct on every backend that
supports them: python's floor `//` and `%` for ints and floats, true division,
`round()` half to even, `int()` truncation, int32 overflow wrap, uint8 wrap,
shift counts past the width, chained comparisons, `and`/`or` operand values,
NaN in `max` and in `x != x`, complex arithmetic, int64 literals and
`int=np.int64`, float literals, ternaries and `while` loops inside a work item,
branch-scoped variables, value returns (first claim wins, tuples, `None`),
atomic `+=` on a shared scalar and on data-driven indices, `global X += 1`,
helpers writing array arguments (directly, through an alias, through a member),
partial writes keeping the rest of an array, read-only inputs left untouched,
recursion, method kernels re-reading members, multi-pass bodies and their
`launch()` chain, gap and tail host code, one kernel over many dtypes and
shapes, explicit brackets larger than the domain, `launch()`/`await`, 8
threads on one plain kernel, `gnp` arrays in plain calls, AD (gradients,
accumulation, branches, `abs` at 0, python backend), and `inline` blocks.

