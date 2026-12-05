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

Measured at commit `8e47a79`; the fixes were verified at `7752a49`. The
rows added since (`G-18`..`G-20`, `K-18`..`K-28`) were measured at `5cef6c5`. Each
defect has an ID (`G-` for `@graph`, `K-` for `@kernel`), a severity, a
minimal reproducer, what python does, what the device does, and the suspected
cause where the code makes it clear. Severity:

- **S1 wrong result**: the call returns normally and the numbers are wrong.
- **S2 side effect then error**: the call raises, but only after changing the
  caller's data.
- **S3 divergence**: the device and the python backend disagree (one raises, or
  they answer differently), or a call fails with an internal error instead of a
  message.
- **S4 misleading message**: the refusal is correct but the message names the
  wrong cause or position.

This document records the writing inventory below and the defects that still
stand. A defect whose fix landed is pinned by the tests that run its
reproducer on every backend (`tests/test_graph_defects/`,
`tests/test_kernel_race_refusals/`), and its row is removed from this
document -- only a limit no code can lift stays recorded.

## Contents

1. [Defect summary](#1-defect-summary)
2. [`@graph`: what a body may contain](#2-graph-what-a-body-may-contain)
3. [`@graph`: defects](#3-graph-defects)
4. [`@kernel`: what a body may contain](#4-kernel-what-a-body-may-contain)
5. [`@kernel`: defects](#5-kernel-defects)
6. [Answers to the ten questions](#6-answers-to-the-ten-questions)
7. [Verified as working](#7-verified-as-working)
8. [Decided changes (not implemented yet)](#8-decided-changes-not-implemented-yet)

## 1. Defect summary

| ID | Severity | Area | One line |
|---|---|---|---|
| G-18 | S3 | graph receiver | A node whose loop domain is a member array fails with an internal `KeyError`; python answers |
| G-19 | S4 | graph callees | `k["cuda"][(n,)](...)` refuses as "one work-size bracket", naming the wrong cause |
| G-20 | S3 | graph oracle | A receiver node's `["python"]` path launches on a device: the oracle is neither serial nor device-free |
| K-18 | S1 | opencl threads | 8 threads on one kernel, AMD OpenCL: wrong numbers or an untouched output, the call returning normally |
| K-19 | S1 | int shifts | A shift count at or past the width answers differently per backend, silently (section 7 lists it as correct) |
| K-20 | S1 | bounds | An atomic index past the end of its buffer writes to unknown device memory and returns normally |
| K-21 | S3 | opencl (pocl) | Any float-to-int store fails to link on PoCL, reported as `CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST` |
| K-22 | S3 | object methods | `obj.method(x[i])` does not compile on AMD OpenCL (`const __private` vs `__global`) |
| K-23 | S3 | vector return | `return float3(...)` raises an internal `AttributeError` on cuda |
| K-24 | S3 | vector compare | `a == b` on vectors in a ternary or `if` reaches the device compiler and fails there |
| K-25 | S3 | scoping | A local assigned in one branch and read unconditionally: the device answers 0, python leaks the previous value. Decided: refuse at translation |
| K-26 | S4 | selectors | `k["typo"]` is read as a device NAME: "no cuda device matches 'typo'" |
| K-27 | S3 | narrowing | `255 * color.r` stored into uint8: python raises `OverflowError`, the device clamps. Decided: fix the python backend |
| K-28 | S4 | control flow | `for ... else` refuses as "one location shared by every work item" |
| K-29 | S1 | int width | A private int accumulator that outgrows int32 wraps silently on every device; naming the width (`np.int64(0)`) is ignored |
| K-30 | S3 | loop index | Rebinding the magic loop's own index reaches the device compiler: `expression must be a modifiable lvalue` |
| K-31 | S1 | autodiff | `k.grad(loss="out")` on an ELEMENT-WISE loss answers an all-zero gradient on every backend, the python oracle included. Decided: a per-index seed |
| K-32 | S3 | shared memory | The python backend's shared buffer is per work item, so a gid-style body that writes then reads a neighbour slot answers zeros |
| K-33 | S3 | structures | `np.array([Pair(...), ...], dtype=Pair)` builds a (3, 2) array, not a struct array: every device refuses it, python raises |
| K-34 | S3 | records | `rec[i].i` on a numpy record array works on every device and raises `AttributeError` on the python backend |
| K-35 | S4 | print | `print("...%d..." % (...))` is refused as "unsupported constant", while the f-string spelling works |
| K-36 | S4 | host libraries | `cuda_libraries.*` needs the cuBLAS/cuFFT DLLs the install table says are not required |
| K-37 | S3 | images | On cuda an Image beside a plain array or a scalar raises a bare `CUDA_ERROR_INVALID_VALUE`; two Images work |
| K-38 | S3 | images | An int32 image reaches the OpenCL compiler as a `CompileError`; a float64 image raises an internal `KeyError: 'double'` |
| K-13 | S3 | kernel semantics | Python raises, the device returns a value (several operations) |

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
| Another `@graph` | refused ([8.4](#84-a-graph-may-call-another-graph-as-an-inlined-subgraph) decides it becomes an inlined subgraph) |
| An AD form (`k.grad()[...]`) | refused |
| `(k1 if DEBUG else k2)[...]` | refused |
| `k["cuda"](...)` | refused: select the backend on the graph object |
| `k["cuda"][(n,)](...)` | refused, but the message names two work sizes ([G-19](#g-19)) |

A node's kernel is also refused at build when it returns a value, launches
another kernel from device code, has more than one magic loop, carries
statements outside its dispatch loop (host-region code above it, a tail after
it), reads or writes an outer scope (`global`/`nonlocal`, a closure cell, a
module global), or is fed a python object through a graph parameter -- every
shape whose compiled signature would carry hidden device parameters the
node's argument mapping does not bind, refused at build with its reason.

A device selector in the body is refused today;
[8.3](#83-a-device-selector-in-the-body-is-ignored-with-a-warning-and-a-work-size-becomes-optional)
decides it is ignored with a warning instead.

### 2.3 Arguments of a node call

| Argument | Status | Behaviour |
|---|---|---|
| A graph parameter, by bare name | supported | Arrays upload and read back; scalars update per call |
| A literal or module constant (`2.0`, `SCALE`, `W / 4`) | supported | A literal snapshots; a constant re-reads per call |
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

Members are read-only today;
[8.1](#81-a-graph-node-may-write-a-receiver-member) decides a graph may write
them, the way a plain `@kernel` call does.

### 2.7 Calls, caching and concurrency

- The plan is built once per graph object, at the first call, from that call's
  argument types and receiver. A module-constant argument is re-read per call
  (a literal stays frozen).
- One executor is built per backend, device and argument signature (dtypes and
  shapes, plus receiver member shapes; on opencl also scalar values).
- `g[backend](...)`, `g(...)`, `g.launch(...)` and keyword arguments work.
- Sixteen `launch()` calls in flight from one thread are correct; calls from
  several threads on one graph object are correct too (the executor's
  per-call launch section is serialized).
- One graph object can be called on cuda, hip and opencl in one process.
- A bare call probes cuda, hip and opencl only, and reads neither
  `config.default_device` nor a per-graph list;
  [8.2](#82-a-graph-call-selects-its-backend-the-way-a-kernel-call-does)
  decides it walks the kernel's own selection path.

## 3. `@graph`: defects

<a id="g-18"></a>
### G-18 (S3) A node whose loop domain is a receiver-member array fails with an internal `KeyError`

```python
@kernel
def add_into(a, b):
    for i in range(a.shape[0]):
        b[i] = b[i] + a[i]

class Holder:
    def __init__(self, data):
        self.data = data

    @graph
    def run(self, other):
        add_into[(4,)](self.data, other)   # the loop's domain IS the member
        return other

Holder(np.ones(4, np.float32)).run(np.full(4, 2.0, np.float32))
# python backend: [3. 3. 3. 3.]
# cuda / hip / opencl: KeyError: "the node's domain names 'a', which no argument maps"
```

Reproduced on cuda, hip and opencl. The plan builds and the node's kernel
compiles; the failure is the graph's own bracket-vs-domain coverage check, which
runs in the warm-up (`graph/warmup.py`) before the executor exists.
`coverage.self_value_of` resolves the domain parameter through `node.arg_params`,
a `_self_<attr>` name and `node.arg_created`, but not through `node.arg_members`
-- while `bindings._extent_source` does answer `("member", name)` for the same
parameter, so the launch side knows the member and the coverage side does not. A
member array that is NOT the loop's domain is unaffected
(`tests/test_graph_receiver.py` covers that spelling). A bare `KeyError` raised
by a check of our own is an internal error, not a message.

<a id="g-19"></a>
### G-19 (S4) `k["cuda"][(n,)](...)` refuses as "one work-size bracket"

| Spelling | Message given | Actual cause |
|---|---|---|
| `copy["cuda"][(4,)](x, out)` | "a kernel call carries one work-size bracket" | the inner bracket is a device selector, not a second work size |
| `copy["cuda"][(4,)].launch(x, out)` | the same | the same |
| `copy[(4,)]["cuda"](x, out)` | "a graph body cannot select a backend" | correct |
| `copy["cuda"](x, out)` | "a graph body cannot select a backend" | correct |

The refusal itself is right -- a graph body cannot select a backend ([2.2](#22-callees))
-- but the double-bracket spelling reports two work sizes. `_resolve_callee` takes
the outer subscript as the work size and refuses any second subscript without
classifying it, where `@kernel`'s nested launch peels every bracket and separates
a string selector from a work size (`translator/nested_launch.py`). The message is
the same one a genuinely doubled work-size bracket gets, so the two spellings are
indistinguishable.

<a id="g-20"></a>
### G-20 (S3) A receiver node's python path launches on a device instead of running serially

```python
class Holder:
    def __init__(self):
        self.factor = 2.0

    @kernel
    def scale(self, x, out):
        for i in range(out.shape[0]):
            out[i] = self.factor * x[i]

    @graph
    def run(self, x, out):
        self.scale[(4,)](x, out)

h.run["python"](x, out)      # the oracle, selected explicitly
```

Measured on a machine with a device: the call answers the right numbers
(`[2. 2. 2. 2.]`, the same as `h.run["cuda"]`), but it is NOT the serial
interpreter run -- the output carries a real launch:

```
copy data to device for argument 'self'
launch CUDA Kernel('Holder_scale_8863ca8a') on Device('NVIDIA GeForce RTX 4070 Laptop GPU')
copy data to host for argument 'out'
```

So for a receiver node the oracle is the same device run a second time, and the
reference the device is checked against disappears: a translation bug on the
device side can never show up as a disagreement. On a machine with no graph
device the same call raises instead (`backend=None` -> `devices._default_target`
-> `RuntimeError(_no_runtime_message())`; read from the code path, not measured
here), which makes the one path that must never need a device unusable there.
The numbers agree wherever it runs, so this is not a wrong answer -- it is an
oracle that is not the oracle.

Suspected cause: `vet._receiver_kernel_of` files a method kernel under the
string key `"self.scale"`, `_kernel_names` turns every kernel-map key into a
parameter NAME of the synthetic function, and the body spells `self.scale` -- an
ATTRIBUTE access on the receiver, which never reads that name. The `["python"]`
bracket the oracle binds is therefore never called; the real call goes through
the instance (`PyKernel.__get__` -> `_BoundKernelMethod` -> `[(4,)]` ->
`_KernelCall` with `backend=None`), and a bracket-less backend is a bare call
that probes for a device. The synthetic function also carries a dead parameter
named `self.scale`, which is not a valid identifier.

Why it went unnoticed: `tests/test_graph_receiver.py` does assert that the
oracle agrees with the device, but inside a test that skips unless
`gpu_backend` is cuda, hip or opencl -- so it only runs where a device exists,
and there the call lands on that device anyway.

Scope: receiver-flow nodes only (`self.<kernel>` / `cls.<kernel>`). A
module-level kernel name binds to its `["python"]` bracket and runs serially.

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
| A zero-length array | supported: the launch is skipped, the host tail still runs |
| More than 2**31 elements | refused at the launch (the 32-bit index the code carries) |

### 4.2 Values carried across work items

| Spelling | Status |
|---|---|
| `total += x[i]`, read after the loop | supported: a shared slot updated atomically |
| `total = total + x[i]`, `prod *= x[i]`, a max via `if` | refused with "one location shared by every work item" |
| `out[idx[i]] += 1` (int or float) | supported: atomic |
| `out[idx[i]] += 1` with an index PAST the end of `out` | python raises `IndexError`; every device writes to unknown device memory and returns ([K-20](#k-20)) |
| `out[idx[i]] += 1` with a NEGATIVE index | every device drops the write; the python backend writes into the bytes BEFORE a view ([K-20](#k-20)) |
| `out[idx[i]] *= 2` | refused |
| A scalar rebound in the loop (`v = v * 2`) | refused: per-item is silent, the shared slot is the spelling |
| A running value read inside the loop (`out[i] = acc`) | refused (the reads race) |
| `out[i + 1] = out[i] + 1`, `x[i] = x[i + 1]` | refused: a loop-carried array dependency (the reads race) |
| `global X; X += 1` | supported: atomic, written back |
| `global X; X = i` | refused as a race |
| `obj.mass = x[i]` in the loop | refused (the stores race) |
| `obj.count += 1` in the loop | supported (atomic over the member) |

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
| A method of an object ARGUMENT (`obj.method(x[i])`) | supported; does NOT compile on AMD OpenCL ([K-22](#k-22)) |
| A `@property` on an object argument | supported |
| A list member of an object argument | supported |
| `dict` | refused on devices, accepted by python |
| `None` default | refused |
| Keyword-only parameters, `*args` | refused (the parameter kind named) |
| `gnp` arrays | supported |
| A `lambda` passed to `kernel(...)` | refused |

### 4.4 Statements and expressions

| Spelling | Status |
|---|---|
| `if`/`else`, ternaries, `while`, nested serial loops, tuple unpacking | supported |
| `and`/`or` returning an operand, chained comparisons | supported |
| `//` and `%` with python's floor semantics (int and float) | supported |
| `round()` half to even, `int()` truncation, int overflow wrap | match python |
| A float stored into a narrower integer slot (`255 * v` into uint8) | the device clamps; the python backend raises `OverflowError` ([K-27](#k-27)) |
| A float stored into an int array, on the PoCL CPU device | fails to link, reported as an execution error ([K-21](#k-21)) |
| `abs`, `min`, `max`, NaN comparisons | match python |
| `assert` | supported: a failing item raises `AssertionError` on the host |
| `print()` | supported on cuda/opencl, refused on hip |
| Value `return` in the loop, after the loop (launch-wide value), tuples | supported |
| `return float3(...)` built in the body | supported except cuda, which raises an internal `AttributeError` ([K-23](#k-23)) |
| A vector compared in a ternary or `if` (`if a == b:`) | fails in every device compiler ([K-24](#k-24)); `c = a < b; c.x` works |
| A vector component stored into a vector ARRAY element (`points[i].x = v`) | supported on devices; the python backend drops the write |
| `x << k`, `x >> k` with a count below the width | match python; at or past the width they differ per backend ([K-19](#k-19)) |
| `x[-1]` | supported |
| `x.shape[-1]`, `x.size`, `x.ndim`, `a[i][j]` on a 2-D array | refused on devices, accepted by python |
| String literals, list comprehensions, walrus, `try`, `lambda`, nested `def` | refused |
| Helpers (plain functions), recursion including `fib` | supported |
| Helper with a defaulted parameter the call omits | supported (the default binds) |
| Helper with a keyword-only parameter | refused (the kind named) |
| Class values with `__add__` | refused ("a structure cannot be used with '+'") |
| Method kernels, `self.helper(...)` | supported |

### 4.5 Host regions, scope and launches

| Behaviour | Status |
|---|---|
| A two-pass body, host code between passes reading device results, a tail | correct |
| A module global or closure variable changed between calls | re-read each call |
| An outer array's elements written without `global` | written back |
| Rebinding an outer array | refused |
| An input written above the loop | supported (written before the upload) |
| A variable first assigned in an `if` above the loop | refused |
| A variable first assigned in an `if` INSIDE the loop, read unconditionally | runs; the device answers the hoisted zero, python the previous iteration's value; decided: refuse ([K-25](#k-25)) |
| The magic loop variable read after the loop | refused (the tail is host code) |
| `for ... else` in a serial loop | refused as "one location shared by every work item" ([K-28](#k-28)) |
| A walrus `:=` in the body | refused ("unsupported expression: NamedExpr") |
| A generator helper, a `lambda` or a list comprehension in the body | refused |
| `launch()`, `await`, two launches writing one array, multi-pass `launch()` | correct |
| A work-size bracket of `0`, negative, or past 2**31 | refused with the reason named |
| A bracket smaller than the loop's domain | refused; a larger one runs |
| An unknown BACKEND spelling (`k["cuuda"]`) | refused, but read as a device name of the default backend ([K-26](#k-26)) |
| One kernel called from 8 threads | correct on cuda, hip, NVIDIA OpenCL and python; WRONG on AMD OpenCL ([K-18](#k-18)) |
| One kernel called with six dtypes in turn | correct |
| AD: `grad`, accumulation, `abs` at 0, branches, python backend | correct; a gather with repeated indices is refused by name |
| `inline` blocks: capture, re-capture per execution, `return` via `inline as` | correct |
| An `inline` block assigning a local after its loop | refused: the tail binds a local in the launch's own namespace, not the caller's |

## 5. `@kernel`: defects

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
DOCUMENTED LIMIT (K-13): the device has no exception channel, so these rows
are the model, not defects to fix -- python's answer is the oracle's, and a
body that needs python's raise must check on the host.

<a id="k-18"></a>
### K-18 (S1) Eight threads on one kernel: AMD OpenCL answers wrong numbers, or none

```python
@kernel
def saxpy(x, y, out, alpha):
    for i in range(out.shape[0]):
        out[i] = x[i] * alpha + y[i]

# 8 threads, each with its OWN arrays, released together by a Barrier:
saxpy["opencl:1"](x_t, y_t, out_t, float(t + 1))      # x_t = arange(1000) + t*1000
```

Measured on AMD gfx1036 through OpenCL, 8 threads, plain blocking calls: 15 of 20
trials had at least one thread wrong, with every thread holding its own private
arrays and nothing shared but the kernel object. Two shapes, both with the call
returning normally:

| Shape | What the thread got | What it means |
|---|---|---|
| untouched output | `[nan, nan, nan]` (the initial fill) | the call returned before the read-back landed |
| cross-talk | thread 0 got `[5.0, 5.0, 5.0]` where `5 = 0*5+5` | its own `x` (0) with ANOTHER thread's alpha and `y` |

cuda, hip, NVIDIA OpenCL and the python backend: 0 of 20 wrong. On the same AMD
device 2 and 4 threads are clean and 16 threads are wrong in 12 of 12 trials; the
size of the arrays does not matter (4 to 1,000,000 elements) and a kernel with
no scalar argument is affected the same way. `launch()` + `result()` is
affected too, but far less often: 1 to 3 of 20 trials, against 15 of 20 for the
blocking call.

Instrumented, the cause is in the OpenCL read-back path, and it is a RACE between
a buffer's release and the next caller's upload of the same pooled buffer
(`opencl/oop/kernel/_kernel_launch.py`, `_after_call`):

- `Kernel._call` holds `_arg_lock` across bind-and-enqueue, and that part is
  correct: every launch was handed its own thread's arguments, and every upload
  was read from the right array (both verified by tracing).
- `__call__` then waits `queue.wait(); Event.wait(all_events)` and returns, but a
  pooled buffer's `unuse()` is run from the COMPLETION CALLBACK, which OpenCL
  does not order against either wait (the fact the same method already works
  around for the copy). On NVIDIA the launch event is already complete when
  `_after_call` runs (96 of 96 times), so every release runs inline on the
  calling thread, before the call returns. On AMD the event is still pending in
  most launches (88 of 96 with the blocking call; 301 of 320 across three
  `launch()` runs), so the releases are queued on the driver's callback thread
  (284 of 319 releases ran on a thread other than the caller).
- The recorded timeline of one wrong trial: thread 1 queues the read of its
  output buffer `cb230`, the buffer is released 0.25 ms later from the driver
  thread, and thread 4 then uploads ITS `y` array into `cb230` -- while thread
  1's read is still queued on another queue. Thread 1 reads a mix (cross-talk),
  or nothing of its own (untouched output).

So the synchronous contract ("by the time `__call__` answers, the bytes are in
the caller's objects") holds for the copy but not for the buffer's return to the
pool. AGENTS.md records the same callback-ordering fact for the copy and for
`use`/`unuse`; the release is not covered by it.

<a id="k-19"></a>
### K-19 (S1) A shift count at or past the width answers differently per backend

```python
@kernel
def shift_by_data(a, k, out):          # int32 x, int32 k, int32 out
    for i in range(out.shape[0]):
        x = a[i]
        if i == 0:   out[i] = x << k[i]
        elif i == 1: out[i] = x >> k[i]
        elif i == 2: out[i] = x << k[i]      # x = 1
        else:        out[i] = x >> k[i]      # x = -8

a = [1, 8, 1, -8] (int32), k = [32, 32, 33, 40] (int32)
```

| Backend | `out` |
|---|---|
| python | `[0, 0, 0, -1]` |
| cuda | `[0, 0, 0, -1]` |
| hip, opencl (NVIDIA and AMD) | `[1, 8, 2, -1]` |

No error on any side; the shift count arrives as DATA, which is the shape a hash,
an RNG or a bit-packer uses. With counts below the width every backend agrees.
Section 7 below lists "shift counts past the width" among the things that were
checked and were correct -- that row is wrong for hip and opencl.

Suspected cause: `translator/operators.py` emits a shift as the bare C operator
`(left << right)` with no check on the count, and the folded-literal check that
guards `+ - * / // % **` (`_folded_int_value`) deliberately leaves `<<` and `>>`
out, so a literal count is unchecked too. A shift by >= the width is undefined
behaviour in C, and each compiler answers something else. Two further shapes
measured: `-8 >> 32` gives `-1` on python and cuda, `0` on the NVIDIA OpenCL
runtime (`-8` and `-4` on AMD's); and with a literal count the python backend
itself raises `OverflowError: Python int too large to convert to C long`
(`1 << 32` into an int32 out) where the device answers.

<a id="k-20"></a>
### K-20 (S1) An atomic index past the end writes to unknown device memory

```python
@kernel
def histogram(image, bins):
    for i in range(image.shape[0]):
        bins[image[i]] += 1

image = np.arange(8, 16, dtype=np.int32)      # every value is out of range
bins = np.zeros(8, dtype=np.int32)
histogram(image, bins)
```

python raises `IndexError: index 8 is out of bounds for axis 0 with size 8`.
Every device backend answers normally and leaves `bins` untouched: the atomic
adds went to device memory past the end of the 8-element buffer. A write, not a
read -- K-13's most dangerous row is an out-of-range READ, and this one lands in
whatever the allocator placed next door. The same kernel with a plain store
(`bins[image[i]] = 1`) behaves the same way, and a non-atomic store too.

The mirror image: with a NEGATIVE index (`atomic_add(bins, -2, 1)`), the python
backend writes through numpy's wrap-around into the bytes BEFORE the view
(`big[14]`, `big[15]` of the 24-element buffer the 8-element `bins` is a view
of) while every device drops the write. So the oracle is not a safe reference
here either: it silently writes outside the caller's view.

<a id="k-21"></a>
### K-21 (S3) Any float-to-int store fails to link on PoCL, reported as an execution error

```python
@kernel
def f2i(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + 0.0        # float32 in, int32 out

f2i["opencl:2"](np.array([1.9, -1.9, 3.0], dtype=np.float32),
                np.zeros(3, dtype=np.int32))
```

| Backend | Result |
|---|---|
| python, cuda, hip, NVIDIA OpenCL, AMD OpenCL | `[1, -1, 3]` |
| opencl:2 (PoCL CPU, the only CPU device here) | `RuntimeError: CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST(-14): ...` |

The message names an event wait, and a cold cache shows the real failure printed
first and then swallowed: pocl's native link fails with
`lld-link: error: undefined symbol: __fixsfti`, referenced from
`_pocl_kernel_f2i_..._workgroup`. `__fixsfti` is the compiler runtime's
float-to-int conversion helper; pocl's Windows build does not carry it.

Suspected cause, from the generated source: an integer store is always emitted
as a double cast, `out[i] = (int)(long long)(expr)`. For `int + int` the inner
cast is a no-op; for `float + float` into an int it is a float-to-64-bit-integer
conversion, which is the call that needs the helper. So this is not a corner
case: it is `out_int[i] = <anything float>`, one of the most ordinary lines a
user writes, and it makes the OpenCL CPU path unusable for it. Three things
compound it: `clBuildProgram` returns success (pocl defers the native link), so
`Program._build` raises nothing; the failure surfaces at the enqueue as an
unrelated status; and no test runs a float-to-int store on PoCL. The same cast
with a float64 source that exceeds the int64 range is undefined in C and was
measured answering `9223372036854775807` on cuda, `2032559808512` on hip and
`5076964154930102272` on both OpenCL runtimes, where the python backend raises
`OverflowError`.

<a id="k-22"></a>
### K-22 (S3) `obj.method(x[i])` does not compile on AMD OpenCL

```python
class WithMethod:
    def __init__(self, k): self.k = k
    def hit(self, v): return v * self.k

@kernel
def call_method(obj, x):
    out = np.zeros_like(x)
    for i in range(out.shape[0]):
        out[i] = obj.hit(x[i]) + 1.0
    return out
```

This is the README's `scene.hit(x[i])` shape. python, cuda, hip and NVIDIA
OpenCL answer `[5.0, 5.0, 5.0]`; AMD OpenCL (`opencl:1`) refuses:

```
error: passing 'const __global WithMethod_985f236f72 *__private' to parameter of type
       'const __private WithMethod_985f236f72 *'
  23 |     out[i] = (WithMethod_hit_d6d3c01b(obj, x[i]) + 1.0f);
  10 | float WithMethod_hit_d6d3c01b(const WithMethod_985f236f72* self, float v)
```

Suspected cause: the synthesized method takes its receiver as a plain
`const Structure*`, which in OpenCL C defaults to the `__private` address space,
while the object argument is a `__global` pointer -- and OpenCL enforces the
spaces, unlike CUDA. `self.method(...)` on a RECEIVER compiles (it spells the
space), so only a method of an object ARGUMENT is affected.

<a id="k-23"></a>
### K-23 (S3) `return float3(...)` raises an internal `AttributeError` on cuda

```python
@kernel
def ret_vec(out):
    for i in range(1):
        return float3(1.5, 2.5, 3.5)
```

| Backend | Result |
|---|---|
| python, hip, NVIDIA OpenCL, AMD OpenCL | `float3(1.5, 2.5, 3.5)` |
| cuda | `AttributeError: type object 'float3' has no attribute 'component_count'` |

Suspected cause: the return slot's work-size detection
(`cuda/oop/kernel/_kernel_launch.py`, `_detect_work_size`) asks a trailing
vector dimension for `.component_count()`. pygf's `float3` is the COMPACT
3-component layout and has no such attribute; the OpenCL table's padded `float3`
does. Consistent with that, `return float4(...)` works on cuda and so does
returning an element read from a float3 ARRAY -- only a float3 BUILT in the body
fails. The README's Mandelbrot returns a `float3` from a helper, so the shape is
a documented one.

<a id="k-24"></a>
### K-24 (S3) Comparing vectors in a condition reaches the device compiler

```python
@kernel
def vec_eq_if(out):
    for i in range(1):
        a = float3(1, 2, 3)
        b = float3(1, 2, 3)
        if a == b:            # the same with a ternary, and with `<` in an `if`
            out[0] = 1.0
```

The python backend answers `[1.0]` (a vector compare is component-wise, and the
`int3` result is truthy). Every device backend fails in the COMPILER, with the
generated source named and no translation-time message: cuda reports
`error: expression must have bool type (or be convertible to bool)`, hip
`HIP compilation failed`, and both OpenCL runtimes a `CompileError`. Reading a
component of the compare (`c = a < b; c.x`) works on every backend, so only the
vector used directly as a condition is affected. Suspected cause: the compare
emits the C comparison, which is not defined for a structure type, and the
translator has no `_truth_of` case for it.

<a id="k-25"></a>
### K-25 (S3) A local assigned in one branch and read unconditionally

```python
@kernel
def branch_local(a):
    out = np.zeros((4,), dtype=np.float32)
    for i in range(out.shape[0]):
        if a[i] > 0:
            v = 1.0
        out[i] = v            # no else
```

| Backend | `out` for `a = [1, -1, 5, -5]` |
|---|---|
| python (and plain CPython for the same body) | `[1.0, 1.0, 1.0, 1.0]` |
| every device | `[1.0, 0.0, 1.0, 0.0]` |

Plain CPython answers `[1.0, 1.0, 1.0, 1.0]` and so does the python backend: a
variable belongs to the FUNCTION, not to the block that first assigned it, so
the iteration that skipped the branch reads the value the iteration before it
left. That is python's own scoping rule and it is the correct answer -- the
DEFECT IS ON THE DEVICE SIDE: every device answers the hoisted zero
(`[1.0, 0.0, 1.0, 0.0]`), so a device backend's scoping does not agree with the
python backend's. Section 4.2 records the other half as a deliberate divergence
(a branch that never assigns at all: python raises `UnboundLocalError`, the
device reads the hoisted zero), which stays a documented limit because the
device has no exception channel to raise from.

DECIDED (K-25): refuse this read AT TRANSLATION. The refusal is correct, the
message names python's rule and the reason: a variable belongs to the function,
so the iteration that skips the branch reads the value the iteration before it
left; on the device each iteration is its own work item with a private local,
and "the iteration before it" is another work item -- a loop-carried dependency
in iteration order, the same shape as `out[i + 1] = out[i] + 1`, which the
package refuses as a race. No device can compute python's answer here.

The scope of the refusal, measured shape by shape (`a = [1, -1, 5, -5]`):

| Shape | python | every device | Under the decision |
|---|---|---|---|
| A. `if a[i] > 0: v = 1.0` then `out[i] = v`, directly in the body | `[1, 1, 1, 1]` | `[1, 0, 1, 0]` | refused |
| G. `v = 0.0` ABOVE the loop, then `if a[i] > 0: v = 1.0`, then `out[i] = v` | `[1, 1, 1, 1]` | `[1, 0, 1, 0]` | refused -- a value above the loop does not remove the leak |
| H. the same with the assignment in a NESTED `if/else`, the outer `if` having no `else` | `[0.5, 0.5, 1, 1]` | `[0.5, 0, 1, 0]` | refused |
| D. the branch never taken for any element | `UnboundLocalError` | `[0, 0, 0, 0]` | refused -- the same SOURCE shape as A, which a static rule cannot tell apart |
| B. the branch and the read both inside a SERIAL loop of one work item | `[4, 4, 4, 4]` | `[4, 4, 4, 4]` | NOT refused: the leak stays inside one thread and the device already matches python |
| C. a serial loop assigns, the body reads after it | `[0, 1, 2, 3]` | the same | legal |
| F. `if/else` with both branches assigning | `[1, -1, 1, -1]` | the same | legal |
| E. the read BEFORE any assignment in the body | `UnboundLocalError` | already refused: "'v' is assigned inside a branch or loop, so it has no value yet at this point: give it one before the branch" | already refused |

Two facts the implementation has to carry. (1) The existing refusal for E is
ORDER-based -- it fires when the read precedes the assignment -- so A, G and H
slip past it, and its own advice ("give it one before the branch") leads
straight to G, which diverges the same way. The rule that covers all of them
is: a read in the magic loop's body is refused whenever a path from the start
of the work item to that read does not assign the name, UNLESS the nearest
enclosing loop of the assignment is a serial loop that certainly runs, so the
value comes from an earlier iteration of the SAME work item (B, C). (2) G
widens the user-visible rule: "give the variable a value above the loop" does
not make a device match python either, so the message must say what does --
assign in an `else`, or compute the value without a conditional.

<a id="k-26"></a>
### K-26 (S4) `k["typo"]` is read as a device name

```python
k["nosuch"](x, out)     # ValueError: no cuda device matches 'nosuch'; available: NVIDIA GeForce RTX 4070 ...
k["cpu"](x, out)        # ValueError: no cuda device matches 'cpu'; ...
k["cuuda"](x, out)      # the same
```

A misspelled backend is a common mistake, and the message names the DEFAULT
backend's device list, not the spelling: it says no cuda device is called
`cuuda`, and it does so on a machine where `cuda` was never asked for. The
refusal is right (nothing matches); the cause is not named. Suspected cause:
`_parse_selector` falls back to "the whole string is a device identifier" for
any string that is not a backend alias, and the device lookup then runs against
the default backend. A bare device name IS a documented spelling
(`k["opencl:gfx1036"]`, `k["gfx1036"]`), so the fallback cannot go away; what is
missing is a word in the message that no BACKEND is spelled that way.

<a id="k-27"></a>
### K-27 (S3) A float that exceeds an integer slot: python raises, the device clamps

```python
@kernel
def palette_store(a, image):          # image is uint8
    for i in range(a.shape[0]):
        color = float3(a[i] * 1.0, a[i] * 2.0, a[i] * 3.0)
        image[i, 0] = 255 * color.r
        image[i, 1] = 255 * color.g
        image[i, 2] = 255 * color.b
```

This is the README Mandelbrot's last three lines. For `a = [0.1, 0.5]`:

| Backend | Result |
|---|---|
| python | `OverflowError: Python integer 382 out of bounds for uint8` |
| every device | `[[25, 51, 76], [127, 255, 126]]` |

The device is the useful answer here (it clamps through the float-to-integer
cast, as the README's image relies on) and the python backend is the one that
refuses, so the ORACLE cannot run a documented example: the Mandelbrot of the
README cannot be checked on `["python"]`. DECIDED: the fix is on the PYTHON
BACKEND -- it must store the way the device does (clamp through the cast), not
the device changing to raise. The same split
measured for `300.0` and `-1.0` stored into uint8 and for `1e30` into int64,
where python raises and every device answers a value.

<a id="k-28"></a>
### K-28 (S4) `for ... else` refuses, naming a shared location

```python
@kernel
def for_else(a):
    out = np.zeros((1,), dtype=np.float32)
    found = 0.0
    for j in range(a.shape[0]):      # a SERIAL loop inside the one work item
        if a[j] < 0:
            found = 1.0
            break
    else:
        found = 2.0
    out[0] = found
```

The python backend answers `[1.0]` / `[2.0]`; every device refuses with
"this variable is one location shared by every work item (it is accumulated
inside the loop and read after it), so a plain store here races". `found` is a
private local of ONE work item, written by a serial loop that is not the
dispatch; nothing is shared and nothing races. The refusal is a limit (the
translator does not support `for ... else`), and the message names the wrong
cause. Suspected cause: the loop-exit/accumulator scan sees the `break` and the
`else` as a carried value of the MAGIC loop.

<a id="k-29"></a>
### K-29 (S1) A private int accumulator that outgrows int32 wraps silently on every device

```python
@kernel
def sum_int(a, out):                 # out is int64
    total = 0
    for j in range(a.shape[0]):      # a SERIAL loop inside one work item
        total += int(a[j]) * 1000000
    out[0] = total

sum_int(np.array([3000, 3000, 3000], dtype=np.int32), np.zeros(1, dtype=np.int64))
```

| Backend | `out[0]` |
|---|---|
| python | `9000000000` |
| every device | `410065408` |

`total` is a private local of ONE work item (the inner loop is serial, not the
dispatch), so there is no race to refuse and nothing to warn about: the device
accumulates in a 32-bit `int` and stores the wrapped value into an int64 slot.
The float spelling is fine (`total = 0.0` answers `8999999488.0` everywhere), and
so is a scalar ARGUMENT that needs 64 bits (`np.int64(5_000_000_000)` answers
`5000000001` on every backend). A `total` that exceeds int32 with an int32 `out`
is expected to wrap; the python backend raises `OverflowError: Python int too
large to convert to C long` there while the devices answer `410065408`, which is
the same class as K-27 in the other direction.

Naming the width in the body does not help, and makes it worse:

```python
    total = np.int64(0)              # the user names the width
    for j in range(a.shape[0]):
        total += a[j] * 1000000
    out[0] = total
```

python answers `-3884901888` (numpy's own int64 arithmetic on the
`np.int32 * python-int` product, which is a 64-bit multiply) and every device
answers `0` -- the local is declared `int`, the products wrap, and the store
lands in an int64 slot. So on this spelling both sides are wrong, and they are
wrong differently.

Suspected cause: a local's device type comes from its first assignment
(`total = 0` is `int`), the mapping `int=np.int64` covers python `int` literals
and scalar ARGUMENTS, and neither the literal `np.int64(0)` nor a growing
accumulator widens a local. Section 7 lists "int32 overflow wrap" among the
things verified correct -- that row covers `a[i] * 2` stored back into an int32
array, not a wider destination.

<a id="k-30"></a>
### K-30 (S3) Rebinding the magic loop's own index reaches the device compiler

```python
@kernel
def rebind_index(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i]
        i = i + 1                # python: rebinding the loop variable does not steer the loop
        out[i] = -1.0
```

The python backend raises `IndexError: index 3 is out of bounds for axis 0 with
size 3` (the rebind only moves the local). Every device reports a COMPILER
error with the generated file named and no position in the user's source:

```
cuda:    g_f5_f13.cu:13: error: expression must be a modifiable lvalue
hip:     RuntimeError: HIP compilation failed for gfx1036: ...
opencl:  CompileError: Device('NVIDIA ...') reports: ...
```

Suspected cause: the magic loop's index is emitted as `const int i =
get_global_id(0);`, so an assignment to it is a C error rather than a
translation-time refusal. Reading the index is the normal case and works
(`out[i] = a[i] + i` matches python on every backend), and aliasing it to another
name works too (`j = i; out[j] = ...`); only assigning to the index itself
breaks. The refusal vocabulary already has the right message for a neighbouring
case ("the magic loop variable read after the loop" is refused with the reason);
this one has none.

<a id="k-31"></a>
### K-31 (S1) `k.grad(loss="out")` on an element-wise loss answers an all-zero gradient

```python
@kernel
def sumsq(x, out):
    for i in range(out.shape[0]):
        out[i] = x[i] * x[i]
    return out

grads = sumsq.grad(loss="out", wrt=["x"])(x, np.zeros(4, dtype=np.float32))
```

| Backend | `grads[0]` for `x = [0.5, 1.0, -1.5, 2.0]` | expected `2x` |
|---|---|---|
| python, cuda, hip, NVIDIA OpenCL, AMD OpenCL | `[0.0, 0.0, 0.0, 0.0]` | `[1.0, 2.0, -3.0, 4.0]` |

The forward pass is right (`out = [0.25, 1.0, 2.25, 4.0]`) and the call returns
normally, so a training loop reads "a gradient of zero" as a converged model. It
is the same on EVERY backend including the python oracle, so this is the AD
transform itself and not a code generator: `loss="out"` seeds the cotangent into
slot 0 of the named buffer, and an element-wise loss's contributions never reach
it. Measured, spelling by spelling:

| Spelling | `grads[0]` |
|---|---|
| `loss="out"` with `out` element-wise (`out[i] = ...`) | all zero |
| `loss="out"` with a 1-element `out` the kernel never accumulates into | all zero |
| `loss="out"` with `out[0] += x[i]*x[i]` (a real scalar slot) | `[1.0, 2.0, -3.0, 4.0]` correct |
| `loss="return"` on a carried scalar | `[1.0, 2.0, -3.0, 4.0]` correct |
| `Tape().backward(out)` over one launch of the element-wise form | all zero |
| `out` pre-filled with 1.0, or 7.0, before the call | all zero -- the form does not read a seed the caller left in the buffer |

So the two spellings that work are a carried scalar (`loss="return"`) and a
one-slot accumulator the kernel writes with `+=`; the element-wise spelling the
form accepts answers zero.

DECIDED (K-31): the form TRULY SUPPORTS an element-wise loss -- the seed lands
per index on the cotangent array of the named buffer, so `out[i] = f(x[i])`
with `loss="out"` answers `df/dx[i]` for every element. It is a fix of the
form, not a refusal: the element-wise loss is the most ordinary spelling of a
loss (one value per sample) and the forward pass already gets it right. What
the change has to carry:

1. **Every backend, the python backend included.** The zero is the oracle's
   too (`[0, 0, 0, 0]` on `["python"]`), so this is the transform and no device
   can be blamed; the fix is verified by the oracle agreeing with the device,
   not by a device agreeing with the oracle.
2. **`Tape` takes the same path** (`Tape().backward(out)` answered all zero over
   one launch of the element-wise form), and it seeds `ones` into the loss's
   cotangent buffer itself -- the per-index landing is what makes that seed
   reach the gradient.
3. **The two working spellings must not change:** `loss="return"` on a carried
   scalar and `loss="out"` on a one-slot accumulator both answered
   `[1.0, 2.0, -3.0, 4.0]`, and a one-element loss buffer must keep reading as
   the scalar it is.
4. **A value the caller left in the loss buffer is ignored today** (measured:
   pre-filling `out` with 1.0 or with 7.0 changed nothing). Open point for the
   maintainer, not settled by this row: with a per-index seed, does a
   caller-supplied value in the loss buffer become per-element WEIGHTS, or does
   the form keep deciding the seed itself (ones, the derivative of `sum(out)`)
   and ignore what the buffer held?
5. `jvp` is unaffected in principle (`poly.jvp(wrt=, tangent=)`) but refused
   this shape with "the body returns nothing, and no `out=` was named", which is
   the wrong cause for a body that writes `out` and returns it -- a separate
   message defect that sits beside this one.

<a id="k-32"></a>
### K-32 (S3) The python backend's shared buffer is per work item

```python
@kernel(domain="x")
def one_group_write_read(x, out):
    l = get_local_id(0)
    buf = local_array_per_group(8, np.int32)
    buf[blockIdx][l] = x[l] * 2
    barrier()
    out[l] = buf[blockIdx][(l + 1) % 8]     # the NEIGHBOUR slot, written by another work item
```

| Backend | `out` for `x = [1..8]`, launched `[(1, 8)]` |
|---|---|
| every device | `[4, 6, 8, 10, 12, 14, 16, 2]` (correct) |
| python | `[0, 0, 0, 0, 0, 0, 0, 0]` |

`local_array` (the block-local pair) shows the same shape: the devices answer
`[4, 6, 8, 10, 12, 14, 16, 2]` and the python backend answers
`[0, 0, 0, 0, 0, 0, 0, 2]`. AGENTS.md states the model -- the interpreter keeps
each group's array apart and `barrier()` is a no-op there, so "a body that
depends on another work item having written first gets the serial answer rather
than a device one" -- and this row is that model measured: the serial answer is
NOT the device's answer for a write-then-read-neighbour body, so a reduction
checked on `["python"]` disagrees with every device. The two-group case (each
group writing and reading its OWN slot) agrees everywhere, which is why the
existing tests do not see it. The oracle is wrong for the tree-reduction shape
the reduction example is built on: with a `atomic_max` over 4 groups of 64 the
python backend answered 27 (group 0's local maximum) where every device
answered 36.

<a id="k-33"></a>
### K-33 (S3) `np.array([Pair(...), ...], dtype=Pair)` is not a struct array

```python
class Pair(ctypes.Structure):
    _fields_ = [("i", ctypes.c_int), ("f", ctypes.c_float)]

rows = np.array([Pair(1, 1.5), Pair(2, 2.5), Pair(3, 3.5)], dtype=Pair)
# rows.shape == (3, 2)   <-- numpy flattened the constructor arguments
```

`np.array([...], dtype=Pair)` treats each `Pair(i, f)` as a SEQUENCE and builds a
`(3, 2)` array of the two members, so `rows[0]` is `array([(1, 1.0), (1, 1.5)])`
-- the second element is the PAIR again, not a field. Every device then refuses
`rows[i].i` with "too few indices for 'rows': python would select a sub-array
from its shape (3, 2), which a work item cannot represent. Index every
dimension", and the python backend raises
`ValueError: setting an array element with a sequence.` on the same line. The
documented spelling that works is `np.zeros(n, dtype=Pair)` filled element by
element (example 14 uses it), so the shape a user gets from the OBVIOUS
constructor is one nothing accepts -- and the two sides fail with different
errors, neither of which mentions that the array was built wrong.

<a id="k-34"></a>
### K-34 (S3) `rec[i].i` on a numpy record array: the device works, the oracle raises

```python
rec = np.zeros(3, dtype=[("i", np.int32), ("f", np.float32)])
rec["i"] = [1, 2, 3]; rec["f"] = [1.5, 2.5, 3.5]

@kernel
def read_record_attr(rec, out):
    for i in range(out.shape[0]):
        out[i] = rec[i].i + rec[i].f
```

| Backend | Result |
|---|---|
| every device | `[2.5, 4.5, 6.5]` |
| python | `AttributeError: 'numpy.void' object has no attribute 'i'` |

The subscript spelling (`rec[i]["i"]`) agrees everywhere, so only the attribute
one splits. This is the same family as K-27 (the device is right, the oracle
refuses a documented spelling) and as the vector-array component store
(`points[i].x = v` is dropped by the python backend and works on a device). A
record array is one of the two shapes the package documents for structures, and
the attribute spelling is what a reader of `numpy`'s own docs reaches for.

<a id="k-35"></a>
### K-35 (S4) `print("...%d..." % (...))` is refused as an unsupported constant

```python
@kernel
def print_formats(a):
    for i in range(a.shape[0]):
        print("i=%d f=%.2f e=%.3e g=%g s=%s b=%s x=%x" % (
            i, a[i], a[i], a[i], "str", True, i))
```

`SyntaxError: unsupported constant: 'i=%d f=%.2f e=%.3e g=%g s=%s b=%s x=%x'`.
The f-string spelling of the same line works on cuda and opencl
(`print(f"i={i} v={a[i]:.3f} pad={a[i]:>8.2f}")` printed
`i=0 v=1.500 pad=    1.50`), and so does `print("helper saw", v)` with plain
positional arguments -- including inside a HELPER, and with a bool expression.
So the `%`-format line is the one print spelling that is refused, and the message
names the STRING as unsupported rather than the operation: a reader cannot tell
that an f-string would work, or that the line is a print at all. The
`print()`-with-many-arguments refusal has the same shape for a different reason
("would need 576 printf calls for this one line, above the 512 a kernel allows"),
which does name its cause.

<a id="k-36"></a>
### K-36 (S4) `cuda_libraries` needs DLLs the install table says are not required

```python
from pygpgpu import cuda_libraries
cuda_libraries.gemm(a, b, out)
# FileNotFoundError: Could not find module 'cublas64_12.dll' (or one of its dependencies).
```

On a machine with the NVIDIA driver but no CUDA toolkit (the configuration the
README's install table calls sufficient -- "NVIDIA driver (includes NVRTC) | The
CUDA Toolkit is not required"), every `cuda_libraries` entry point raises
`FileNotFoundError`: `cublas64_12.dll` for gemm/axpy/scal/dot,
`cufft64_11.dll` for rfft/irfft. `hip_libraries` on the same machine answers
`0.000e+00` against numpy's `@`, so the machinery is right and the dependency is
what is missing. The refusal is correct; the README's dependency row is not --
a reader who follows the install table and reaches for `cuda_libraries` finds
out from a `FileNotFoundError` naming a DLL, with nothing saying which package
provides it.

<a id="k-37"></a>
### K-37 (S3) On cuda an Image beside a plain array or a scalar raises a bare driver error

```python
@kernel
def brighten(src, k, out):          # src is an Image, k a scalar, out a plain array
    for i, j in np.ndindex(src.shape[0], src.shape[1]):
        out[i, j] = src[i, j] * k

brighten["cuda:0"](Image(data), np.float32(2.0), np.zeros((4, 4), dtype=np.float32))
# RuntimeError: CUDA_ERROR_INVALID_VALUE(1): one or more of the parameters passed to
#               the API call is not within an acceptable range of values.
```

| Spelling on cuda | Result |
|---|---|
| two Images (`invert(src, dst)`) | correct, `0.000e+00` against numpy |
| an Image + a plain array (`read_only_image(src, out)`) | `CUDA_ERROR_INVALID_VALUE` |
| an Image + a scalar + a plain array | `CUDA_ERROR_INVALID_VALUE` |
| an Image + a scalar + an Image | `CUDA_ERROR_INVALID_VALUE` |

opencl answers all four correctly (`0.000e+00`), and the python backend runs the
body. The error names no argument, no line and no image fact, and the same
`CUDA_ERROR_INVALID_VALUE` is what a bad launch geometry or a wrong texture
descriptor would say, so a reader has nothing to act on. hip refuses images by
name with a proper message ("the hip backend does not support images (read):
HIP reuses CUDA code generation, which has no texture object type"), which is
the shape the cuda path is missing. The second call after the failure is still
`CUDA_ERROR_INVALID_VALUE`, so the context survives it.

<a id="k-38"></a>
### K-38 (S3) An int32 image reaches the OpenCL compiler; a float64 image raises `KeyError`

```python
src = Image(np.arange(16, dtype=np.int32).reshape(4, 4))
dst = Image(np.zeros((4, 4), dtype=np.int32))
invert["opencl:0"](src, dst)          # CompileError: Device('NVIDIA ...') reports: ...
```

| Spelling | python | cuda | opencl (both runtimes) |
|---|---|---|---|
| an int32 Image | `[1, 0, -1]` (numpy wrap) | refused by name: "sampling a int image is not supported on cuda: only float images can be sampled" | `CompileError` from the device compiler |
| a float64 Image | works | `TypeError: CUDA arrays do not support dtype float64; supported: uint8, uint16, uint32, int8, int16, int32, float16, float32` | `KeyError: 'double'` |

Both refusals are legitimate limits (OpenCL's `image2d_t` has no int32 or
double format), but neither opencl one is a message: the int32 case hands the
source to the compiler and reports whatever it says, and the float64 case raises
a bare `KeyError` from a format lookup. cuda's two refusals name the reason. The
python backend answers the int32 case with numpy's own wrap-around
(`1 - 0` in uint8 arithmetic), which is a third answer for one spelling.

## 6. Answers to the ten questions

1. **Host pre/post code in a node kernel.** Not supported. A statement above
   the loop, and a tail after it, refuse at build ("carries code above/after
   its dispatch loop"): a graph node is one launch, and a graph body has no
   host region of its own -- put pre/post-processing in a python function
   that calls the graph.
2. **A node kernel writing object members.** A python object cannot be a node
   argument: the build refuses it, and the caller's object is untouched. A
   graph body cannot write back to objects.
3. **`global`/`nonlocal` in a node kernel.** Refused at build (the
   declaration, a closure cell, and a module global read all refuse). A
   graph body refuses `global`/`nonlocal` too. A module-constant call-site
   argument is re-read per call; a literal stays frozen.
4. **Python helpers in a graph body.** Refused, even if the helper only
   launches kernels.
5. **A graph calling a graph.** Refused today;
   [8.4](#84-a-graph-may-call-another-graph-as-an-inlined-subgraph) decides a
   graph may call a graph as an inlined subgraph.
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
    `self.x`. Classmethod graphs work in either decoration order.

## 7. Verified as working

These were checked for silent errors and were correct on every backend that
supports them: python's floor `//` and `%` for ints and floats, true division,
`round()` half to even, `int()` truncation, int32 overflow wrap, uint8 wrap,
shift counts past the width (NOT correct on hip and opencl -- see K-19), chained
comparisons, `and`/`or` operand values,
NaN in `max` and in `x != x`, complex arithmetic, int64 literals and
`int=np.int64`, float literals, ternaries and `while` loops inside a work item,
branch-scoped variables (both branches assigning; one branch is K-25), value
returns (first claim wins, tuples, `None`; a float3 BUILT in the body is K-23),
atomic `+=` on a shared scalar and on data-driven indices (an index out of range
is K-20), `global X += 1`,
helpers writing array arguments (directly, through an alias, through a member),
partial writes keeping the rest of an array, read-only inputs left untouched,
recursion, method kernels re-reading members, multi-pass bodies and their
`launch()` chain, gap and tail host code, one kernel over many dtypes and
shapes, explicit brackets larger than the domain, `launch()`/`await`, 8
threads on one plain kernel (NOT on AMD OpenCL -- K-18), `gnp` arrays in plain
calls, AD (gradients,
accumulation, branches, `abs` at 0, python backend), and `inline` blocks.

## 8. Decided changes (not implemented yet)

Each entry states what the code does TODAY (measured), what was decided, and
what the change will have to carry. An entry leaves this section the way a
defect row leaves the document: implement it, pin it with a test on every
backend, drop the entry. Nothing here is a defect -- today's behaviour is the
safe failure mode in all three cases.

**The principle the entries below share: the device is decided by the TOP-LEVEL
call, and everything inside that call obeys the decision.** A graph's nodes run
on the context the graph object selected; a kernel's device-side child launch
runs on the device that is already executing it; a bracket inside a body cannot
re-decide either, so it is ignored with a warning rather than honoured or
refused. [8.2](#82-a-graph-call-selects-its-backend-the-way-a-kernel-call-does)
is about how the top-level call resolves its device,
[8.3](#83-a-device-selector-in-the-body-is-ignored-with-a-warning-and-a-work-size-becomes-optional)
is about a body bracket that must not override it, and
[G-20](#g-20) is this rule's one violation today -- the oracle's receiver node
re-decides by probing and lands on a device the caller never asked for. One
graph call runs on ONE device: the executor cache is keyed per
`backend|device|signature`, so a node has no way to ask for another one, and a
node kernel's own `@kernel(default_device=...)` is bypassed -- the graph passes
the backend and the device to the warm-up's prepare explicitly.

### 8.1 A graph node may write a receiver member

Today: members are READ-ONLY through a graph. A method kernel that writes
`self.x`, `self.x += v` or `self.arr[i]` is refused at build
(`vet._vet_receiver_writes`), a kernel that writes through a member ARGUMENT is
refused at the plan's first build (`device_path._vet_member_arguments`), and the
graph body itself cannot assign `self.x` ([2.6](#26-the-receiver-self)). The
executor packs the receiver per call into graph-owned storage (one struct buffer
per kernel, one buffer per member name) and never copies a member home, and the
audit orders nodes by graph parameters and creations only. Measured on the plain
path for contrast: a member scalar assignment (`self.factor = 9.0`) and a member
array store (`self.table[i] = self.table[i] + 1.0`) both reach the caller's
instance, so `@kernel` is read-write and `@graph` is the narrower contract.

Decided: a graph writes receiver members the way a plain `@kernel` call does.
Two pieces carry it:

1. **A member write-back round in the executors.** After the launch and its
   read-back, the receiver struct and the member buffers are copied home to the
   instance -- the same pairing `plan.receiver_write_back` gives the plain path
   (`(instance, holder, struct_attrs)`). The per-call refresh that packs them
   must not overwrite a write the same call made.
2. **Member data flow in the audit.** A member a node writes joins the audit as
   a data flow: every other node that touches it must be ordered against the
   writer by a declared edge, exactly as an array graph parameter is. Without it
   two unordered nodes may write one member and the answer would depend on which
   one the device ran first.

### 8.2 A graph call selects its backend the way a kernel call does

Today: `GraphKernel.__call__`, `.launch()` and the bound form call `_probe()`
(`device_path.py`), which walks `list_devices()` for cuda, hip and opencl only.
It reads neither `config.default_device` nor a per-graph list, so on a machine
with no graph device a bare call raises `ValueError("... no device of any of
them is available; select 'python' for the serial interpreter run")` and the
bracket (`g["python"](...)`) is the only spelling that reaches the oracle.
Measured for contrast: `config.default_device = ["python"]` makes a bare KERNEL
call run on the interpreter.

Decided: a graph walks the SAME selection path a kernel call does
(`devices._default_target`: `config.default_device`, then a per-object
`default_device=` list, then the built-in probe order), so the same explicit
fallback chain is available -- `config.default_device = ["cuda", "python"]`
makes a bare graph call try cuda and then run the oracle serially, exactly as it
does for a kernel. The "no silent fallback" policy is unchanged: the interpreter
is still never chosen unless a list names it, because it is the oracle -- serial,
`barrier()` is a no-op, and a racy shape the device refuses still computes.

### 8.3 A device selector in the body is ignored with a warning, and a work size becomes optional

Today: a device selector in the body is REFUSED, with no warning --
`k["cuda"](...)` ("a graph body cannot select a backend"), `k["cuda"][(n,)](...)`
and `k["cuda"][(n,)].launch(...)` ("a kernel call carries one work-size bracket",
the [G-19](#g-19) message), `k[(n,)]["cuda"](...)`. A call with no work-size
bracket at all is refused too ("carries no work-size bracket", the G-12 shape).

Decided: the rule a kernel's device-side launch already applies
(`translator/nested_launch.py`): every bracket is peeled, a STRING entry is a
selector the plan ignores with a `warnings.warn` naming it and the graph-object
spelling that does select, and anything else is a work size. A node with NO
work-size bracket derives its geometry the way a plain launch does -- from its
own magic loop's domain -- instead of refusing, so `k["cuda"](a, out)` is a
legal node: the selector is ignored (with the warning) and the size is automatic.

Three consequences the change has to carry:

1. **The oracle must ignore the selector too.** `_python_kernels()` binds
   `kernel["python"]`, a `_KernelCall` whose `__getitem__` lets a later string
   bracket OVERRIDE the backend, so a body selector would turn the serial run
   into a device launch unless the oracle's binding absorbs it.
2. **A node's geometry is still frozen per instantiation.** An automatic size is
   derived at the plan's first build from that call's shapes (the executor cache
   already keys on the argument signature), and the existing bracket-vs-domain
   coverage check keeps guarding a STATED bracket.
3. **A doubled work-size bracket still refuses** ("a kernel call carries one
   work-size bracket"), now with the selector entries classified rather than
   counted as work sizes.

### 8.4 A graph may call another graph, as an inlined subgraph

Today: a graph body may only call kernels, and a `@graph` callee is refused at
build whatever the spelling -- `inner(x, out)`, `inner[(4,)](x, out)` and
`inner.launch(x, out)` all answer "'inner' is not a @kernel function: a graph
body may only call kernels" (the same message a plain python function gets,
though [2.2](#22-callees) lists the two as separate rows), `inner["python"](x, out)`
answers the backend-selector refusal before the callee is even resolved, and
`fa = inner(x, out)` answers "only `name = kernel.launch(...)` binds a launch
token". No test pins any of these. There is no subgraph plumbing to build on
either: the CUDA and HIP graph bindings carry kernel nodes, conditional nodes and
instantiate only -- `cuGraphAddChildGraphNode` / `hipGraphAddChildGraphNode` are
not bound anywhere in the package, and OpenCL's command buffer has no
child-buffer concept.

Decided: a graph may call another graph, and the callee is a SUBGRAPH -- a
reusable DAG fragment, not a second execution path. The shape is an INLINED
expansion at plan build: the callee's own plan is built (recursively) and its
nodes are spliced into the parent's plan -- argument sources remapped onto the
parent's scope, node names prefixed, internal edges preserved, and the whole
block joining the parent's spine (a bare call) or becoming one limb
(`fa = sub.launch(...)`). The audit then sees the subgraph's writes as the
parent's own, so an ordering the body never declared across the boundary is
refused, and the warm-up, the coverage check and the executor cache need no new
code. A CUDA/HIP child-graph NODE (`cuGraphAddChildGraphNode`) is deliberately
NOT the shape: it would need a new driver binding, a sub-executor per
(subgraph, signature), a per-call parameter route that
`cuGraphExecKernelNodeSetParams` does not serve, an audit that cannot see
through an opaque child node, and an OpenCL fallback that is the inlined shape
anyway.

What the change has to carry:

1. **Argument mapping** follows the binder: the subgraph's own parameters bind
   positionally or by keyword to the parent's graph parameters, build-time
   scalars, creations and receiver members -- nothing else.
2. **Brackets.** A graph has no work size of its own (`_GraphCall` already says
   so), so a work-size bracket on a graph callee refuses; a backend selector
   follows
   [8.3](#83-a-device-selector-in-the-body-is-ignored-with-a-warning-and-a-work-size-becomes-optional)
   -- ignored with a warning, because the device is the top-level call's
   decision.
3. **A subgraph's return value has nowhere to go.** A body binds only
   `name = ....launch(...)` and a parent `return` names graph parameters only, so
   either a value-returning subgraph refuses or its value must be ignorable --
   one of the two has to be chosen rather than left to the first caller.
4. **Tokens stay inside, and a limb becomes a BLOCK.** The subgraph's own tokens
   cannot escape it, the way a conditional body's cannot; from the parent's side
   `fa.wait()` / `with fa:` must connect EVERY node of the block to what follows
   (`_Recording.parents` is a set of node indexes today, so a block is a new
   fact for it to carry).
5. **The oracle** binds the subgraph's name to its own `["python"]` form and
   builds and audits its plan too -- and inherits [G-20](#g-20)'s rule: a
   subgraph node must not re-decide the device.
6. **Recursion and cycles refuse.** A graph that calls itself, or A -> B -> A,
   would recurse at build; the node-edge rule ("edges only point at earlier
   nodes, so the spelling cannot build a cycle") does not cover a subgraph cycle.

