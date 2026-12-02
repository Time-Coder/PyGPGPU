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
| G-01 | S1 | graph warm-up | The first call runs every node kernel one extra time on the caller's arrays |
| G-02 | S1 | graph cache | A second dtype reuses the first dtype's compiled kernel and reinterprets the bytes |
| G-03 | S1 | graph nodes | Code after a node kernel's loop is dropped on the device |
| G-04 | S1 | graph nodes | A bracket smaller than the loop domain leaves elements unwritten |
| G-05 | S1 | graph args | A `gnp` array argument stays all zeros (cuda/hip) |
| G-06 | S1 | graph threads | One graph object called from several threads mixes their arguments (cuda/hip) |
| G-07 | S2 | graph nodes | An unsupported node kernel raises only after it already ran once |
| G-08 | S3 | graph nodes | Unsupported node kernels fail at the first call with an internal error, not at build |
| G-09 | S3 | graph args | An omitted scalar default raises `KeyError` on the device |
| G-10 | S3 | graph constants | Module constants are frozen on the device and re-read by the oracle |
| G-11 | S3 | graph launch | `launch().result()` is `None` on a device and the return value on python |
| G-12 | S3 | graph nodes | A node without a work-size bracket builds, then fails on the device only |
| G-13 | S3 | graph creations | `np.zeros(2, 2)` is accepted by the plan and refused by numpy |
| G-14 | S3 | graph receiver | Classmethod graphs do not work in any decorator order |
| G-15 | S4 | graph refusals | Refusal positions point at the wrong line |
| G-16 | S4 | graph refusals | Several refusals name the wrong cause |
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
| `k(a)` with no bracket | **inconsistent** | Builds; device raises, python runs it ([G-12](#g-12)) |
| `x = 1`, `x = a + b` | refused | Only `name = kernel.launch(...)` may be assigned |
| `self.x = 1` | refused | Message names launch tokens ([G-16](#g-16)) |
| `global X` / `nonlocal X` | refused | |
| `while ...:` | refused | The topology is fixed |
| `for x in seq:` / non-literal `range(n)` | refused | |
| `print(...)` | refused | Message says `'print' is not defined` ([G-16](#g-16)) |
| `assert ...` | refused | |
| A docstring | refused | It is an expression statement ([G-16](#g-16)) |
| `if flag:` nested in a runtime `if`, or runtime `elif` | refused | One branch level only |
| `if not flag:`, `if n > 0:` over a parameter | refused | The condition must be a bare parameter |
| `return` inside a runtime `if` | refused | |
| `return a + 1`, `return tmp` | refused | Only graph parameter names may be returned |

### 2.2 Callees

| Callee spelling | Status |
|---|---|
| A module-level `@kernel`, by bare name | supported |
| `self.<kernel>` in an instance-method graph | supported, read-only members (section 2.6) |
| `cls.<kernel>` in a classmethod graph | **broken** ([G-14](#g-14)) |
| `module.kernel` (any attribute that is not the receiver) | refused |
| A `kernel_import` kernel, by attribute or bound to a bare name | refused |
| A plain python function, even one that only launches kernels | refused |
| Another `@graph` | refused |
| An AD form (`k.grad()[...]`) | refused |
| `(k1 if DEBUG else k2)[...]` | refused |
| `k["cuda"](...)` | refused: select the backend on the graph object |

A node's kernel is also refused at build when it returns a value, launches
another kernel from device code, or has more than one magic loop. Several other
kernel shapes are **not** refused at build and fail later, after running once
([G-07](#g-07), [G-08](#g-08)).

### 2.3 Arguments of a node call

| Argument | Status | Behaviour |
|---|---|---|
| A graph parameter, by bare name | supported | Arrays upload and read back; scalars update per call |
| A literal or module constant (`2.0`, `SCALE`, `W / 4`) | supported | Snapshotted into the plan; see [G-10](#g-10) |
| A body creation (`tmp`) | supported | The plan's own buffer |
| `self.factor` (scalar member) | supported | Read from the instance per launch (baked on opencl) |
| `self.table` (array member) | supported | Graph-owned buffer refreshed per launch, read-only |
| Keyword arguments (`v=5.0`) | supported | |
| An omitted argument with a scalar default | **broken** on devices ([G-09](#g-09)) |
| An omitted argument with an array default | refused | |
| `a + 1`, `a[0]`, `obj.x` (non-receiver), a ternary | refused | "cannot evaluate" |
| A `for` loop variable | refused | "not a parameter of this graph" |
| `self` itself, as an argument | refused | |
| A python object (struct-like argument) | **fails late** ([G-07](#g-07)) |
| An `Image` | refused at the first call |
| A `gnp` array | **wrong result** ([G-05](#g-05)) |
| A non-contiguous view | refused on output arrays |

### 2.4 Creations

Only `np.zeros`, `np.ones`, `np.empty` and `np.full`, assigned to one plain
name, with integer sizes known at build and `dtype=` given as a keyword
(`np.float32`, ...; `np.full` requires it).

| Spelling | Status |
|---|---|
| `np.zeros(4, dtype=np.float32)` | supported |
| `np.zeros(2, 3, dtype=...)` (extra positional ints) | **accepted as shape (2, 3)**, but numpy reads the second argument as a dtype ([G-13](#g-13)) |
| `np.zeros((2, 3), ...)`, a tuple shape | refused |
| `np.zeros(4, np.float32)`, positional dtype | refused, as "shape must be build-time ints" |
| `np.zeros(n, ...)` over a parameter | refused |
| `np.zeros_like`, `np.arange`, `np.array`, `np.float32(2.0)` | refused |
| Creating one name twice, or shadowing a parameter or token | refused |
| `return tmp` | refused |

### 2.5 Returns

`return a` and `return a, b` hand back the caller's own objects, which the
launches wrote in place; `r[0] is a` holds. A scalar graph parameter may be
returned too. A bare `return` answers `None`. Nothing after a `return` reaches
the plan. On a device, `launch().result()` answers `None` while the python
backend answers the value ([G-11](#g-11)).

### 2.6 The receiver (`self`)

In an instance-method graph, `self.<kernel>[...](...)` launches the owner
class's method kernel with the call's instance. Scalar members travel in a
struct, array members as their own buffers, and both are refreshed per call.
Members are read-only: a method kernel that writes `self.x`, `self.x += v` or
`self.arr[i]` is refused at build, and so is a module kernel that writes
through a member argument. The graph body itself cannot assign `self.x`.
Classmethod graphs do not work ([G-14](#g-14)).

### 2.7 Calls, caching and concurrency

- The plan is built once per graph object, at the first call, from that call's
  argument types and receiver. Module constants are read at that moment
  ([G-10](#g-10)).
- One executor is built per backend, device and argument signature (dtypes and
  shapes, plus receiver member shapes; on opencl also scalar values).
- `g[backend](...)`, `g(...)`, `g.launch(...)` and keyword arguments work.
- Sixteen `launch()` calls in flight from one thread are correct. Calls from
  several threads on one graph object are not ([G-06](#g-06)); one graph object
  per thread is correct.
- One graph object can be called on cuda, hip and opencl in one process.

## 3. `@graph`: defects

<a id="g-01"></a>
### G-01 (S1) The first call runs every node kernel one extra time

```python
@kernel
def bump(a):
    for i in range(a.shape[0]):
        a[i] += 1.0

@graph
def g(a):
    bump[(4,)](a)

a = np.zeros(4, np.float32)
g["cuda"](a)        # python: [1 1 1 1]   device: [2 2 2 2]
g["cuda"](a)        # python: [2 2 2 2]   device: [3 3 3 3]
```

The same doubling hits an atomic sum (4 ones sum to 8) and a shared-memory
histogram (every bin counts twice). All three backends. Later calls on the
same executor are correct; only the call that builds an executor doubles, and a
new executor is built for every new argument signature.

Cause: `_DevicePathMixin._warm_kernels` (`graph/device_path.py`) compiles each
node's kernel by launching it for real with the caller's own arrays, then the
graph launches it again. When the kernel's cache already holds a fitting entry
(a plain call ran first), the warm-up is skipped and the result is correct.

<a id="g-02"></a>
### G-02 (S1) A second dtype reuses the first dtype's compiled kernel

```python
@kernel
def fill2(out):
    for i in range(out.shape[0]):
        out[i] = 2.0

@graph
def g(out):
    fill2[(4,)](out)

g["cuda"](np.zeros(4, np.float32))
i32 = np.zeros(4, np.int32)
g["cuda"](i32)      # python: [2 2 2 2]   device: [1073741824 ...] (2.0f's bit pattern)
```

float64 first then float32 gives `[0, 2, 0, 2]`; int32 first then float32 gives
`3e-45`. All three backends. The executor cache key does carry the dtype, so a
second executor is built, but it picks the wrong compiled kernel.

Cause: `_fits_layout` (`graph/bindings.py`) matches a cache entry by pointer
parameter names only. Every dtype specialization of one kernel has the same
names, so the first entry in `kernel._cache` wins. The warm-up is also skipped
because `_has_compiled_kernel` already sees a "fitting" entry, so the right
specialization is never compiled.

<a id="g-03"></a>
### G-03 (S1) Code after a node kernel's loop is dropped

```python
@kernel
def tail_only(out):
    for i in range(out.shape[0]):
        out[i] = 1.0
    out[0] = 99.0       # post-processing

@graph
def g(out):
    tail_only[(4,)](out)

# python: [99 1 1 1]   device: [1 1 1 1], on every call
```

A plain `tail_only["cuda"](out)` gives `[99 1 1 1]`. The graph launches only
the compiled loop body; the kernel's host tail never runs.

<a id="g-04"></a>
### G-04 (S1) A bracket smaller than the loop domain leaves elements unwritten

```python
@graph
def g(out):
    fill2[(4,)](out)

out = np.zeros(8, np.float32)
g["cuda"](out)      # python: all 2   device: [2 2 2 2 0 0 0 0]
```

A plain call with the same bracket, `fill2["cuda"][(4,)](out)`, raises
`ValueError: the work size bracket (4,) launches 4 work items, but its magic
loop traverses (8,)`. The graph path has no such check. The opposite case, a
member array shorter than the bracket, reads out of bounds the same way.

<a id="g-05"></a>
### G-05 (S1) A `gnp` array argument stays all zeros

```python
from pygpgpu import numpy as gnp
a = gnp.zeros(4, dtype=np.float32)
g["cuda"](a)
a.tolist()          # python: [2 2 2 2]   cuda/hip: [0 0 0 0]   opencl: RuntimeError
```

`fill2["cuda"](a)` on the same `gnp` array gives `[2 2 2 2]`. The executor's
`_upload` skips a `gnp` array ("the graph reads the array's own buffer"), but
the recorded node is bound to the executor's buffer, not the array's.

<a id="g-06"></a>
### G-06 (S1) One graph object called from several threads mixes their arguments

```python
@graph
def g(out, v):
    fill[(4,)](out, v)

# 8 threads, each calling g["cuda"](outs[i], float(i)) 20 times
```

On cuda 5 of 8 outputs are wrong and on hip 4 to 5; no error is raised. The
same holds when each thread uses `g[backend].launch(...).result()`. One graph
object per thread is correct, the same calls made serially are correct, and
opencl was correct in these runs.

Cause: the executor keeps per-call state on itself with no lock. Each node's
`_NodeBinding` holds the scalar slots and the parameter array that the update
fills, and `launch` assigns `self._stream`, so two threads overwrite each
other's values between the fill and `cuGraphExecKernelNodeSetParams`.

<a id="g-07"></a>
### G-07 (S2) An unsupported node kernel raises only after it already ran once

```python
COUNTER = 0

@kernel
def bump_global(out):
    global COUNTER
    for i in range(out.shape[0]):
        out[i] = 1.0
        COUNTER += 1

@graph
def g(out):
    bump_global[(4,)](out)

g["cuda"](out)      # raises RuntimeError
COUNTER, out        # 4, [1 1 1 1]: the warm-up launch already wrote both
```

The same holds for an object argument (`obj.n = 7` is written back before the
error). This follows from [G-01](#g-01) and [G-08](#g-08).

<a id="g-08"></a>
### G-08 (S3) Unsupported node kernels fail at the first call with an internal error

Each of these kernels works as a plain call and on the python backend, but as a
graph node on a device it raises `RuntimeError: the graph node launching 'k'
has no compiled kernel for this device ... the warm-up missed this node`, or a
bare `KeyError`:

| Kernel shape | Device error |
|---|---|
| Statement above the loop that the loop reads (`k = 2.0`) | `KeyError: 'k'` |
| Statement above the loop that nothing reads | `KeyError: 'unused'` |
| Creation above the loop (`tmp = np.full(...)`) | RuntimeError "no compiled kernel" |
| An object argument (read or write of `obj.n`, `obj.arr[i]`, `obj.box.n`) | RuntimeError |
| `global` or `nonlocal` write | RuntimeError |
| Reading a module global or an outer array | `KeyError` / RuntimeError |

Cause: the kernel's translation adds hidden device parameters (host-region
values, outer-scope values, struct pointers) that the node's argument mapping
does not know, so `_fits_layout` rejects the compiled entry or the scalar fill
looks the hidden name up in `arg_params`. The build-time vet does not inspect
these shapes, so the plan is accepted.

<a id="g-09"></a>
### G-09 (S3) An omitted scalar default raises `KeyError` on the device

```python
@kernel
def fill_d(out, v=3.0):
    for i in range(out.shape[0]):
        out[i] = v

@graph
def g(out):
    fill_d[(4,)](out)

g["cuda"](out)      # KeyError: 'v'      python: [3 3 3 3]
```

Passing the value (`fill_d[(4,)](out, 3.0)` or `v=3.0`) works. The executors'
scalar fill looks the name up in `arg_params`; an omitted default is in
neither `arg_params` nor `arg_consts`.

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

<a id="g-11"></a>
### G-11 (S3) `launch().result()` differs between a device and python

For `return out`, `g["cuda"].launch(out).result()` is `None`, while
`g["python"].launch(out).result()` is the array. The blocking call answers the
array on both.

<a id="g-12"></a>
### G-12 (S3) A node without a work-size bracket fails on the device only

`k(out)` inside a graph body passes the build and runs on the python backend.
On a device it raises `ValueError: the graph node launching 'k' carries no
work-size bracket` at the first call. The build should refuse it.

<a id="g-13"></a>
### G-13 (S3) `np.zeros(2, 2)` is accepted by the plan and refused by numpy

The plan records a `(2, 2)` float64 buffer, while the python backend raises
`TypeError: Cannot interpret '2' as a data type`, because numpy reads the
second positional argument as the dtype. `np.zeros(4, np.float32)` (the
positional dtype numpy accepts) is refused as "shape must be build-time ints".

<a id="g-14"></a>
### G-14 (S3) Classmethod graphs do not work

| Spelling | Result |
|---|---|
| `@graph @classmethod` over a `@kernel @classmethod` | `SyntaxError: 'cls.k' is not a @kernel method of 'H'` |
| `@classmethod @graph` over a `@classmethod @kernel` | `TypeError: 'method' object is not subscriptable` |
| `H.run._plan_for(...)` | `AttributeError: '_BoundGraphMethod' object has no attribute '_plan_for'` |

The classmethod kernel itself works as a plain call (`H.k["cuda"](out)`).
Inside the graph body, `cls.k` resolves through the class `__dict__`, where the
kernel is a `PyKernel` wrapped as `_BoundKernelMethod`, which the vet does not
accept.

<a id="g-15"></a>
### G-15 (S4) Refusal positions point at the wrong line

Most graph refusals report `(file, line 2)` or another small number
regardless of where the offending statement is. The line is relative to the
graph function's own source, not to the file.

<a id="g-16"></a>
### G-16 (S4) Refusals that name the wrong cause

| Spelling | Message given | Actual cause |
|---|---|---|
| `x = 1` | "only `name = kernel.launch(...)` may be assigned ... a bare call is a statement" | a host assignment |
| `self.x = 1` | "a launch token binds to one plain name" | a receiver member store |
| `print("hi")` | "'print' is not defined" | `print` is not a kernel |
| A docstring | "expression statements are kernel launches" | a docstring |
| `*outs` parameter | "passes 'out' an expression the build cannot evaluate" | `*args` |
| `np.zeros(4, np.float32)` | "shape must be build-time ints" | positional dtype |
| A kernel_import callee | "a graph body calls kernels by name" | not a `@kernel` |

## 4. `@kernel`: what a body may contain

A `@kernel` body has three regions. Statements above the first magic loop and
after the last one run once on the host; the magic loop body runs once per work
item, in parallel. AGENTS.md records the full contract; this section lists
what was observed.

### 4.1 The magic loop and the work size

| Spelling | Status |
|---|---|
| `for i in range(x.shape[0])`, `range(1, n)`, `range(0, n, 2)`, `range(n - 1, -1, -1)` | supported |
| `for i in range(n)` over an int parameter | supported (counted domain); a float `n` is refused |
| `for i, j in np.ndindex(x.shape)`, 4-D included | supported |
| `for v in x` (element loop), `enumerate(x)` | supported |
| `zip(a, b)` | refused |
| `range(obj.arr.shape[0])` over a member | refused ("must be `<array>.shape[0]`") |
| `get_global_id(...)` | needs `@kernel(domain=...)` or a bracket |
| Bracket smaller than the domain | refused |
| Bracket larger than the domain | supported; the bounds guard skips the excess |
| Several magic loops | supported, one launch per pass |
| `break` in the magic loop | refused; `continue` works |
| Awkward sizes (1, 31, 33, 1025, 65537), N-D, F-order and transposed outputs | correct |
| A zero-length array | **driver error** ([K-12](#k-12)) |
| More than 2**31 elements | **wrong or fatal** ([K-01](#k-01)) |

### 4.2 Values carried across work items

| Spelling | Status |
|---|---|
| `total += x[i]`, read after the loop | supported: a shared slot updated atomically |
| `total = total + x[i]`, `prod *= x[i]`, a max via `if` | refused with "one location shared by every work item" |
| `out[idx[i]] += 1` (int or float) | supported: atomic |
| `out[idx[i]] *= 2` | refused |
| A scalar rebound in the loop (`v = v * 2`) | **per item, silently** ([K-02](#k-02)) |
| A running value read inside the loop (`out[i] = acc`) | **races** ([K-03](#k-03)) |
| `out[i + 1] = out[i] + 1`, `x[i] = x[i + 1]` | **races** ([K-04](#k-04)) |
| `global X; X += 1` | supported: atomic, written back |
| `global X; X = i` | refused as a race |
| `obj.mass = x[i]` in the loop | **races** ([K-05](#k-05)) |
| `obj.count += 1` in the loop | **compiler error** ([K-09](#k-09)) |

### 4.3 Arguments

| Argument | Status |
|---|---|
| numpy arrays of int8..int64, uint8..uint64, float32/64, bool, complex64/128 | supported |
| float16 | refused on cuda/hip |
| Non-contiguous input and output views, the same array twice | supported |
| python lists of numbers | supported (become arrays) |
| python int / float / bool / complex scalars | supported; out-of-range ints refused, floats overflow to inf as python's float32 does |
| A one-element array where a scalar is used | refused |
| Objects with attributes, `__slots__` objects | supported; attribute writes are written back |
| A `dict` | refused on devices, accepted by python ([K-14](#k-14)) |
| `None` default | refused |
| Keyword-only parameters, `*args` | **internal TypeError** ([K-10](#k-10)) |
| `gnp` arrays | supported |
| A `lambda` passed to `kernel(...)` | refused |

### 4.4 Statements and expressions

| Spelling | Status |
|---|---|
| `if`/`else`, ternaries, `while`, nested serial loops, tuple unpacking | supported |
| `and`/`or` returning an operand, chained comparisons | supported |
| `//` and `%` with python's floor semantics (int and float) | supported |
| `round()` half to even, `int()` truncation, int overflow wrap | match python |
| `abs`, `min`, `max`, NaN comparisons | match python |
| `assert` | supported: a failing item raises `AssertionError` on the host |
| `print()` | supported on cuda/opencl, refused on hip |
| Value `return` in the loop, after the loop (launch-wide value), tuples | supported |
| `x[-1]` | supported |
| `x.shape[-1]`, `x.size`, `x.ndim`, `a[i][j]` on a 2-D array | refused on devices, accepted by python ([K-14](#k-14)) |
| String literals, list comprehensions, walrus, `try`, `lambda`, nested `def` | refused |
| Helpers (plain functions), recursion including `fib` | supported |
| Helper with a default or keyword-only argument | **refused** ([K-11](#k-11)) |
| Class values with `__add__` | refused ("a structure cannot be used with '+'") |
| Method kernels, `self.helper(...)` | supported |

### 4.5 Host regions, scope and launches

| Behaviour | Status |
|---|---|
| A two-pass body, host code between passes reading device results, a tail | correct |
| A module global or closure variable changed between calls | re-read each call |
| An outer array's elements written without `global` | written back |
| Rebinding an outer array | refused |
| An input written above the loop | **lost on the device** ([K-06](#k-06)) |
| A variable first assigned in an `if` above the loop | refused |
| The magic loop variable read after the loop | **NameError on the device** ([K-15](#k-15)) |
| `launch()`, `await`, two launches writing one array, multi-pass `launch()` | correct |
| One kernel called from 8 threads | correct |
| One kernel called with six dtypes in turn | correct (contrast [G-02](#g-02)) |
| AD: `grad`, accumulation, `abs` at 0, branches, python backend | correct; a gather with repeated indices is refused by name |
| `inline` blocks: capture, re-capture per execution, `return` via `inline as` | correct |
| An `inline` block assigning a local after its loop | **lost** ([K-08](#k-08)) |

## 5. `@kernel`: defects

<a id="k-01"></a>
### K-01 (S1) More than 2**31 elements

```python
@kernel
def big_index(out):
    for i in range(out.shape[0]):
        out[i] = 1

out = np.zeros(2 ** 31 + 16, np.int8)
big_index["hip"](out)       # returns normally; count of written elements: 0
big_index["cuda"](out)      # RuntimeError CUDA_ERROR_ILLEGAL_ADDRESS
big_index["opencl"](out)    # RuntimeError
```

`2 ** 31 - 16` elements are correct on cuda. On hip the call returns with
nothing written. On cuda the error is sticky: every later launch in the same
process, of any kernel, fails with the same `CUDA_ERROR_ILLEGAL_ADDRESS`; only
a new process recovers. The index or the extent is a 32-bit `int` in the
generated code. A size check before the launch would turn all three into one
clear error.

<a id="k-02"></a>
### K-02 (S1) A scalar rebound inside the magic loop is per work item

```python
@kernel
def k(v, out):
    for i in range(out.shape[0]):
        v = v * 2.0
        out[i] = v

k["cuda"](2.0, out)         # python: [4 8 16 32]   device: [4 4 4 4]
```

Each work item starts from the parameter's value. The translator refuses the
read-after-loop forms of this ([4.2](#42-values-carried-across-work-items)) but
not a rebound parameter read inside the loop. It should refuse it, or document
it as per-item.

<a id="k-03"></a>
### K-03 (S1) A running value read inside the loop races

```python
@kernel
def prefix(x, out):
    acc = 0.0
    for i in range(x.shape[0]):
        acc += x[i]
        out[i] = acc

# x = ones(4):  python [1 2 3 4]   device [1 1 1 1]
```

When `acc` is read only inside the loop, each item gets its own `acc`. When it
is also read after the loop, it becomes one shared atomic slot, and the
in-loop reads race: with 4096 ones, 4093 elements differ from python while the
final total is right. A counter (`count += 1; out[i] = count`) behaves the
same.

<a id="k-04"></a>
### K-04 (S1) A loop-carried array dependency races

```python
@kernel
def shift_left(x):
    for i in range(x.shape[0] - 1):
        x[i] = x[i + 1]

x = np.arange(100000, dtype=np.float32)
shift_left["cuda"](x)       # 99998 of 100000 elements differ from python
```

`x[i + 1] = x[i]` leaves every element 0. `out[i + 1] = out[i] + 1` happened to
match python in these runs, which is luck, not ordering. Nothing warns; a body
that writes `a[f(i)]` and reads `a[g(i)]` with `f != g` could at least be
reported.

<a id="k-05"></a>
### K-05 (S1) A plain store to an object member inside the loop races

```python
@kernel
def k(p, x):
    for i in range(x.shape[0]):
        p.mass = x[i]

# python: x[-1]   device, 10 runs with n=4096: 8 distinct answers
```

The same store to a `global` is refused as a race; the member store should be
too.

<a id="k-06"></a>
### K-06 (S1) A write to an input above the loop is lost on the device

```python
@kernel
def k(x, out):
    x[0] = 10.0
    for i in range(out.shape[0]):
        out[i] = x[i]

# x = ones(4):  python out [10 1 1 1]   device out [1 1 1 1]
```

The host region runs on the caller's array, but the upload happens before it.

<a id="k-07"></a>
### K-07 (S1) `kernel_import`: a wrong-dtype pointer argument converts silently

```python
vecops.negate["opencl"](np.array([1e40, 16777217.0, 0.1, -2.5], np.float64), 4)
# result: [-inf, -16777216.0, -0.10000000149, 2.5]   (exact: [-1e40, -16777217, -0.1, 2.5])
```

The parameter is declared `float*`. A float64 array is converted to float32,
negated, and converted back, losing range and precision; an int64 array goes
through float the same way. AGENTS.md states that a `.metal` module refuses a
wrong dtype at the call; the OpenCL path does not. The kernel also accepts
`n = 100` over 4 elements (a handwritten kernel's own bound, by design).

<a id="k-08"></a>
### K-08 (S1) An `inline` block's local assignment never reaches the caller

```python
total = 0.0
with inline, kernel(default_device="cuda"):
    for i in range(out.shape[0]):
        out[i] = 1.0
    total = 5.0
total       # 0.0 on cuda and on python; plain python gives 5.0
```

The block runs as a separate function, so the assignment binds its own local.
It is consistent across backends, but it silently differs from the python the
block is written as. It should be refused (the block already refuses
`nonlocal`) or written back.

<a id="k-09"></a>
### K-09 (S3) `obj.count += 1` in the loop fails with a raw compiler error

```python
@kernel
def k(p, x):
    for i in range(x.shape[0]):
        p.count += 1
# python: 32   cuda: CompileError ... error: expression must be a modifiable lvalue
```

The member is passed as a read-only struct and the augmented store is emitted
as a plain C store. Either make it atomic (as `global X += 1` is) or refuse it
with a message.

<a id="k-10"></a>
### K-10 (S3) Keyword-only and `*args` parameters crash with an internal error

`def k(out, *, v)` and `def k(*arrays)` raise `TypeError: 'arguments' object is
not iterable` on devices. For the keyword-only case the python backend also
fails, differently (`takes 1 positional argument but 2 were given`). Both
should be a `SyntaxError` naming the unsupported parameter kind.

<a id="k-11"></a>
### K-11 (S3) A helper's default or keyword-only argument fails

`def helper(v, s=3.0)` called as `helper(x[i])` raises `SyntaxError: unknown
name 's'`; `def helper(v, *, s)` raises the internal `TypeError` of
[K-10](#k-10). Python runs both.

<a id="k-12"></a>
### K-12 (S3) A zero-length array raises a driver error

`fill["cuda"](np.zeros(0, np.float32))` raises `CUDA_ERROR_INVALID_VALUE`, hip
raises `hipError 1: invalid argument`, opencl raises `CL_INVALID_BUFFER_SIZE`.
Python does nothing, which is the expected answer. Later calls are unaffected.

<a id="k-13"></a>
### K-13 (S3) Python raises, the device returns a value

| Spelling | python backend | device |
|---|---|---|
| `a[i] ** -1` on int32 | `ValueError` | `[0.5, 0.25]` |
| `math.sqrt(-1.0)` | `ValueError` | `nan` |
| `x[i + 10]` out of range | `IndexError` | reads memory past the array |
| `a[i] // 0` on int | `0` (numpy) | `0` |

The last row agrees but only because numpy also answers 0; plain python would
raise `ZeroDivisionError`. Out-of-range reads are the most dangerous row.

<a id="k-14"></a>
### K-14 (S3) Python accepts, the device refuses

`x.shape[-1]`, `x.size`, `x.ndim`, `a[i][j]` on a 2-D array, `zip(a, b)`, a
`dict` argument, a 2-D argument for a body that indexes one axis, and an
`assert` that is false (the device raises, as python does). These are
documented limits, but the python backend accepts them, so a test that passes
on python fails on a device. The python backend could apply the same
structural refusals.

<a id="k-15"></a>
### K-15 (S3) The magic loop variable is undefined after the loop on the device

```python
@kernel
def k(out):
    for i in range(out.shape[0]):
        out[i] = 1.0
    out[0] = i
# python: [3 1 1 1]   cuda: NameError: name 'i' is not defined
```

The tail runs on the host, where the loop never ran. A refusal at translation
would be clearer than a `NameError` at run time.

<a id="k-16"></a>
### K-16 (S4) A creation sized with `int(...)` raises `IndexError`

```python
@kernel
def k(x, out):
    n = int(x.shape[0])
    tmp = np.zeros(n, np.float32)
    for i in range(out.shape[0]):
        out[i] = tmp[i]
# IndexError: list index out of range
```

AGENTS.md documents this as refused with "'tmp' cannot be created here: ...
could not be evaluated on the host". The message is missing; the refusal
itself is correct.

## 6. Answers to the ten questions

1. **Host pre/post code in a node kernel.** Not supported. A statement above
   the loop fails at the first call with `KeyError` ([G-08](#g-08)) after the
   kernel ran once; a tail after the loop is silently dropped
   ([G-03](#g-03)). A graph body has no host region of its own: put
   pre/post-processing in a python function that calls the graph.
2. **A node kernel writing object members.** A python object cannot be a node
   argument: the call raises after the member was already written once
   ([G-07](#g-07)). A graph body cannot write back to objects.
3. **`global`/`nonlocal` in a node kernel.** Fails at the first call after one
   real write ([G-07](#g-07)); even reading a module global fails
   ([G-08](#g-08)). A graph body refuses `global`/`nonlocal`. Module constants
   in the graph body itself are frozen at the first call ([G-10](#g-10)).
4. **Python helpers in a graph body.** Refused, even if the helper only
   launches kernels.
5. **A graph calling a graph.** Refused.
6. **Creations other than arrays.** Only `np.zeros/ones/empty/full` with
   integer sizes and a keyword dtype; no scalars, no tuple shapes
   ([2.4](#24-creations)).
7. **Several return values.** Yes, graph parameters only (`return a, b`). Not
   computed values or creations ([2.5](#25-returns)).
8. **`kernel_import` kernels.** Refused, by attribute or by bare name.
9. **Ternaries.** Refused everywhere, even over a module constant. Use an `if`
   statement: folded at build for a constant, a conditional node on cuda for a
   parameter.
10. **`self`/`cls`.** In an instance-method graph, `self.<kernel>` nodes read
    members; writes are refused at build, and the body cannot assign
    `self.x`. Classmethod graphs do not work ([G-14](#g-14)).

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

