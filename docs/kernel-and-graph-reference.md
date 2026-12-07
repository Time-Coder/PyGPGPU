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
rows added since (`G-18`..`G-20`, `K-18`..`K-38`) were measured at `5cef6c5`. Each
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
| G-19 | S4 | graph callees | `pipeline["cuda"][(1, 4)]`'s second bracket answered `TypeError: not subscriptable`; it now names "a graph has no work size of its own" and the spelling that exists |
| K-13 | S3 | kernel semantics | Python raises, the device returns a value (several operations) |

## 2. `@graph`: what a body may contain

A `@graph` body is never executed on a device path. The builder walks it once
and records a fixed plan; the `python` backend runs it as written. Anything the
walk does not recognize is refused at the first call, before any launch.

### 2.1 Statements

| Statement | Status | Behaviour |
|---|---|---|
| `k[(1, n)](a, b)` | supported | A spine node: runs after everything recorded before it (one block of n threads) |
| `k(a, b)` with no bracket | supported | A legal node: the geometry is derived from its own magic loop's domain at the warm-up and frozen per instantiation -- a differently-shaped call instantiates another executor |
| `k[(bx, by)][(tx, ty)]`-style multi-axis pairs | supported | CUDA's pair spelling on every backend |
| `fa = k[(1, n)].launch(a)` | supported | A free limb; `fa` is a token |
| `fa = sub.launch(x, out)` (a graph callee) | supported | The callee's whole plan is spliced as ONE block (section 8.4): `fa` covers EVERY node of it |
| `fa.wait()` / `fa.result()` | supported | Every later node depends on `fa` -- for a subgraph limb, on every node of its block |
| `with fa, fb:` | supported | Nodes inside the block depend on `fa` and `fb` (for a subgraph token, on every node of its block) |
| `for i in range(3):` | supported | Unrolled at build; bounds must be literals or module constants |
| `if DEBUG:` (build-time value) | supported | Folded at build; only the taken branch reaches the plan |
| `if flag:` (graph parameter) | cuda only | A conditional node; hip/opencl refuse the plan |
| `tmp = np.zeros(4, dtype=np.float32)` | supported | A plan-owned buffer, see 2.4 |
| `return a` / `return a, b` | supported | Hands back graph parameters, see 2.5 |
| `pass`, comments | supported | Ignored |
| `k[n]` / `k[(n,)]` (a bare count) | refused | A bracket states a CUDA launch `(blocks, threads)` -- a bare count does not say which launch; `k(a)` with no bracket is the automatic-size spelling |
| `k["cuda"](...)`, `k["cuda"][(1, n)](...)`, `k[(1, n)]["cuda"](...)` | supported with a warning | A body bracket naming a device selector is IGNORED (`GraphBodySelectorWarning`): the device is the top-level call's decision (`pipeline['cuda'](...)` selects), and the work-size entry beside the selector, if any, is the node's bracket -- the same classification a device-side launch applies |
| Two work-size brackets on one call | refused | "a kernel call carries one work-size bracket" |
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
| `self.<kernel>` in an instance-method graph | supported; members read and written (section 2.6) |
| `cls.<kernel>` in a classmethod graph | supported (both decoration orders) |
| `module.kernel` (any attribute that is not the receiver) | refused |
| A `kernel_import` kernel, by attribute or bound to a bare name | refused |
| A plain python function, even one that only launches kernels | refused |
| Another `@graph` | supported: an inlined subgraph (section 8.4) |
| An AD form (`k.grad()[...]`) | refused |
| `(k1 if DEBUG else k2)[...]` | refused |
| `k["cuda"](...)` | supported with a warning: the selector is ignored (`GraphBodySelectorWarning`), the geometry derives from the loop's domain |
| `k["cuda"][(1, n)](...)` | supported with a warning: the selector is ignored, the `(1, n)` entry is the bracket |

A node's kernel is also refused at build when it returns a value, launches
another kernel from device code, has more than one magic loop, carries
statements outside its dispatch loop (host-region code above it, a tail after
it), reads or writes an outer scope (`global`/`nonlocal`, a closure cell, a
module global), or is fed a python object through a graph parameter -- every
shape whose compiled signature would carry hidden device parameters the
node's argument mapping does not bind, refused at build with its reason.

A device selector in the body is ignored with a warning
(`GraphBodySelectorWarning`, named for the device-side launch's own
`NestedLaunchWarning`): the oracle's `["python"]` brackets ride a proxy that
absorbs a selector the same way, so a body selector cannot re-decide the
backend the serial reference runs on either. A bracket-less call's geometry is
derived at the warm-up (`resolve_auto_work_sizes`, from the compiled entry's
launch dimensions over the call's values, `utils.detect_work_size`'s own
heuristic at the 256-per-group budget) and frozen on the node -- the plan is
shared by every executor, so a differently-shaped call's warm-up re-derives
from ITS values (the executor cache keys on the argument signature). A
gid-style body states its domain with the bracket alone, so a bracket-less
call of one refuses with the bracket spelling; a zero-length domain freezes
`(1, 1)`, whose bounds guard skips it.

### 2.3 Arguments of a node call

| Argument | Status | Behaviour |
|---|---|---|
| A graph parameter, by bare name | supported | Arrays upload and read back; scalars update per call |
| A literal or module constant (`2.0`, `SCALE`, `W / 4`) | supported | A literal snapshots; a constant re-reads per call |
| A body creation (`tmp`) | supported | The plan's own buffer |
| `self.factor` (scalar member) | supported | Read from the instance per launch (baked on opencl) |
| `self.table` (array member) | supported | Graph-owned buffer refreshed per launch; a write reaches the caller's array (see 2.6) |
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

Members are read-WRITE, the way a plain `@kernel` call is: a method kernel
that writes `self.x`, `self.x += v` or `self.arr[i]` reaches the caller's
instance -- the executors copy the written members home after the launch and
its read-back (the struct scalars through the packed holder, the array
members straight into the caller's ndarray), and the next call's refresh
packs the written value. So does a kernel writing through a member
ARGUMENT (`scatter[(1, 4)](out, self.table)`): the per-member buffer's bytes
read home to the caller's array. The graph body itself still cannot assign
`self.x = 1` (host work the plan cannot carry); mutate the member inside a
node kernel.

A member a node writes joins the audit as a data flow, exactly as an array
graph parameter is: every other node touching it must be ordered against
the writer by a declared edge, and the refusal names both nodes and the
token spelling. Two value facts decide what an ordered pair answers:

- **An array member flows device-side.** One graph-owned buffer per member
  NAME is shared by every kernel touching the member (a `_self_<attr>`
  parameter and a member argument bind the same buffer), so a writer's
  bytes reach a later reader, and the write-back brings the final bytes
  home -- the python oracle's own numbers.
- **A scalar member travels inside each kernel's packed struct.** Two nodes
  of the SAME kernel share one struct buffer and chain like the oracle
  does; a scalar member one kernel writes and ANOTHER kernel's node reads
  refuses at build (`the reader would see the instance's pre-call value`)
  -- the device has no channel carrying one kernel's write to another
  kernel's struct. Carry the product in an array member or a graph
  parameter.

Classmethod graphs work in either decoration order (a classmethod-OUTERMOST
graph's own bracket is python's binding rule -- a `MethodType` is not
subscriptable; the direct call and the `__func__` bracket are the spellings).

### 2.7 Calls, caching and concurrency

- The plan is built once per graph object, at the first call, from that call's
  argument types and receiver. A module-constant argument is re-read per call
  (a literal stays frozen).
- One executor is built per backend, device and argument signature (dtypes and
  shapes, plus receiver member shapes; on opencl also scalar values). A node
  whose call spelled no work-size bracket derives its geometry at the warm-up
  of THAT instantiation, so a differently-shaped call instantiates another
  executor whose warm-up re-derives the shape from its own values (8.3).
- `g[backend](...)`, `g(...)`, `g.launch(...)` and keyword arguments work.
- Sixteen `launch()` calls in flight from one thread are correct; calls from
  several threads on one graph object are correct too (the executor's
  per-call launch section is serialized).
- One graph object can be called on cuda, hip and opencl in one process.
- A bare call walks the kernel call's own selection path
  (`devices._graph_target`: `config.default_device`, then the graph's own
  `@graph(default_device=...)` list, then the built-in probe order; metal
  entries are skipped -- a graph has no metal API, and the interpreter is
  answered only when a list NAMES it, the no-silent-fallback policy).

## 3. `@graph`: defects

<a id="g-19"></a>
### G-19 (S4) `k["cuda"][(1, 4)](...)` refuses with the selector named

| Spelling | Message given | Actual cause |
|---|---|---|
| `copy["cuda"][(1, 4)](x, out)` | "a graph body cannot select a backend" | the first bracket is the device selector; the second names the launch |
| `copy["cuda"][(1, 4)].launch(x, out)` | the same | the same |
| `copy[(1, 4)]["cuda"](x, out)` | "a graph body cannot select a backend" | correct (the second bracket is the selector) |
| `copy["cuda"](x, out)` | "a graph body cannot select a backend" | correct |

The refusal itself is right -- a graph body cannot select a backend
([2.2](#22-callees)) -- but the double-bracket spelling used to report "a
kernel call carries one work-size bracket", the same message a genuinely
doubled work-size bracket gets, so the two spellings were
indistinguishable. The call now classifies the second bracket: a string is
a backend/device re-selection and refuses with its own cause named;
anything else refuses with "a graph body already selected '<backend>' --
a graph has no work size of its own" (`graph/call_forms.py`'s
`_GraphCall.__getitem__`).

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
| `k[(4,)]` / `k[4]` (a bare count) | refused: a bracket states a CUDA launch `(blocks, threads)`, and a bare count does not say which launch -- the same launch is `k[(1, 4)]`, or `None` derives it from the domain |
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
| `total += x[i]`, read after the loop | supported: a shared slot updated atomically; the slot takes the width the body names (`total = np.int64(0)` is a `long` slot) |
| `total = total + x[i]`, `prod *= x[i]`, a max via `if` | refused with "one location shared by every work item" |
| `out[idx[i]] += 1` (int or float) | supported: atomic |
| `out[idx[i]] += 1` with an index PAST the end of `out` | python raises `IndexError`; every device writes to unknown device memory and returns. A *literal* index the launch can prove wrong is refused at translation; a data-driven one is the caller's bounds |
| `out[idx[i]] += 1` with a NEGATIVE index | every backend drops the write, the python one included |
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
| A method of an object ARGUMENT (`obj.method(x[i])`) | supported on every backend, AMD OpenCL included |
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
| A float stored into a narrower integer slot (`255 * v` into uint8) | truncates toward zero and wraps modulo the width, on every backend and the oracle |
| A float stored into an int array, on the PoCL CPU device | supported: a float source takes the direct cast, with no 64-bit hop |
| `abs`, `min`, `max`, NaN comparisons | match python |
| `assert` | supported: a failing item raises `AssertionError` on the host |
| `print()` | supported on cuda/opencl, refused on hip; positional arguments, an f-string with numeric format specs, and a `%`-format string (`"%d %.2f" % (i, v)`) all print python's own text, including a negative value's sign under `%x` and a non-finite real's `inf`/`nan` (the spelling is the runtime's on AMD's OpenCL, so both are leaves). AMD's printf alone ignores the space sign flag and doubles a literal `%%` in an argument-less printf |
| Value `return` in the loop, after the loop (launch-wide value), tuples | supported |
| `return float3(...)` built in the body | supported on every backend |
| A vector compared in a ternary or `if` (`if a == b:`) | refused at translation, naming the component read or a component-wise test; `c = a < b; c.x` works |
| A vector component stored into a vector ARRAY element (`points[i].x = v`) | supported on devices; the python backend drops the write |
| `x << k`, `x >> k` with a count at or past the width | one answer on every backend: `0` for `<<`, the sign fill for `>>` |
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
| A variable first assigned in an `if` INSIDE the loop, read unconditionally | refused at translation: python leaks the previous iteration's value, which is another work item's |
| The magic loop variable read after the loop | refused (the tail is host code) |
| `for ... else` / `while ... else` | refused by naming the construct and the flag rewrite; an else block holding only `pass` is legal |
| A walrus `:=` in the body | refused ("unsupported expression: NamedExpr") |
| A generator helper, a `lambda` or a list comprehension in the body | refused |
| `launch()`, `await`, two launches writing one array, multi-pass `launch()` | correct |
| A work-size bracket of `0`, negative, or past 2**31 | refused with the reason named |
| A bracket smaller than the loop's domain | refused; a larger one runs |
| An unknown BACKEND spelling (`k["cuuda"]`) | refused, and the message says it is not a backend name either |
| One kernel called from 8 threads | correct on every backend and every device: each thread's output is its own |
| One kernel called with six dtypes in turn | correct |
| AD: `grad`, accumulation, `abs` at 0, branches, python backend | correct; a gather with repeated indices is refused by name |
| `inline` blocks: capture, re-capture per execution; a `return` in a block refused (a `with` cannot return from the enclosing function), and the `inline as` slot with it | correct |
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
5. **A graph calling a graph.** Supported: an inlined subgraph (section 8.4).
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
shift counts past the width, chained
comparisons, `and`/`or` operand values,
NaN in `max` and in `x != x`, complex arithmetic, int64 literals and
`int=np.int64`, float literals, ternaries and `while` loops inside a work item,
branch-scoped variables (both branches assigning; a value assigned unconditionally before
the branch; one branch is refused, see `tests/test_kernel_branch_assigned_local.py`), value
returns (first claim wins, tuples, `None`),
atomic `+=` on a shared scalar and on data-driven indices, `global X += 1`,
helpers writing array arguments (directly, through an alias, through a member),
partial writes keeping the rest of an array, read-only inputs left untouched,
recursion, method kernels re-reading members, multi-pass bodies and their
`launch()` chain, gap and tail host code, one kernel over many dtypes and
shapes, explicit brackets larger than the domain, `launch()`/`await`, 8
threads on one plain kernel (every backend and device), `gnp` arrays in plain
calls, an `Image` beside plain arrays and scalars on cuda/opencl in one process,
fresh images per launch and repeated launches over the same image (the binding
retries the array/surface/texture trio on fresh arrays, which is what the
driver's intermittent refusal asks for -- K-37), AD (gradients,
accumulation, branches, `abs` at 0, python backend), `inline` blocks, and a
`@graph` calling another `@graph` as an inlined subgraph (the spliced plan
answering the oracle's numbers on cuda, hip and opencl, creations and
constants crossing the boundary, and every 8.4 refusal).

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
refused ([8.2](#82-a-graph-call-selects-its-backend-the-way-a-kernel-call-does)
decided how the top-level call resolves its device; 8.3 is LANDED -- the body
bracket cannot override it, a selector inside a body is ignored with a warning
and a node's work size is optional; 8.4 is LANDED -- a graph body may call
another graph, and the callee is an inlined subgraph: the callee's own plan is
built and its nodes are spliced into the parent's plan, so a body bracket on a
subgraph call obeys the same top-level rule). One graph call runs on ONE device: the
executor cache is keyed per `backend|device|signature`, so a node has no way to
ask for another one, and a node kernel's own `@kernel(default_device=...)` is
bypassed -- the graph passes the backend and the device to the warm-up's prepare
explicitly.

### 8.4 A graph may call another graph, as an inlined subgraph -- LANDED

A graph body may call another `@graph`, and the callee is a SUBGRAPH -- a
reusable DAG fragment, inlined at plan build. The shape is NOT a CUDA/HIP
child-graph node (`cuGraphAddChildGraphNode` stays unbound): an opaque child
would need a new driver binding, a sub-executor per (subgraph, signature), a
per-call parameter route `cuGraphExecKernelNodeSetParams` does not serve, an
audit that cannot see through the child, and an OpenCL fallback that is the
inlined shape anyway. The inlined expansion needs none of that: the warm-up,
the coverage check and the executor cache need no new code, because a spliced
node is an ordinary `GraphNode`.

The mechanism (`pygpgpu/graph/subgraph.py` + `subgraph_sources.py`, composed
into the body build):

- **Resolution.** `_resolve_callee` (now `graph/callees.py`'s mixin) answers a
  `GraphKernel` for a graph callee, and `_record_call` dispatches on the callee
  kind: a kernel records ONE node, a graph expands to a BLOCK.
- **Argument sources** (`SubgraphSources`, a `("kind", payload)` pair per
  subgraph parameter): a parent graph parameter (by index), a parent body
  creation (by name), a receiver member (by attribute, a method graph's call
  site), or a build-time scalar (the call site's own text, snapshotted with its
  expression for the per-call re-read). A name the build cannot evaluate
  refuses exactly where a kernel call site's does.
- **The callee's plan** builds once per callee through a nested `BodyBuilder`
  whose expansion chain carries the parent's -- a callee already on the chain
  refuses (recursion/cycles: A -> B -> A would recurse at build, and the
  node-edge rule does not cover a subgraph cycle). The plan is audited per
  expansion with the array flags the sources' values decide, the same
  first-call fact a top-level graph derives.
- **The splice** renames every node `f"{prefix}.{sub_name}"` (the call site's
  own deduplicated name: `inner.fill`, `inner#2.fill` for a second call site),
  re-indexes internal edges onto the parent's node list, and gives every ENTRY
  node (no internal parent) the call site's own outer parents (the persistent
  set plus the `with` scopes) -- which is what orders the block against
  everything recorded before it. The callee's own creations are adopted
  (`inner.tmp`), renamed so the dotted prefix cannot collide with a parent
  creation's identifier.
- **A token covers the whole block.** `_Recording.tokens` maps a token name to
  a LIST of node indexes: `fa = sub.launch(...)` binds every spliced node, so
  `fa.wait()` / `fa.result()` and `with fa:` connect EVERY node of the block to
  what follows. A bare call's EXIT nodes (the block's nodes no internal edge
  consumes) join the persistent set, the spine's own rule. `plan.reduce()` then
  trims the direct edges the block's internal paths imply -- the reachability,
  and only the reachability, is the contract.
- **Constants travel per node.** `GraphPlan.const_folders` maps a node name to
  the folder whose scope its own constant expressions were spelled in (the
  callee's for spliced nodes, the parent's for the parent's own), and
  `const_slot_value` reads it: a module constant inside the callee re-reads
  against the callee's module, a call-site constant the parent passed re-reads
  against the parent's.
- **The audit sees through the boundary.** A spliced node's writes are the
  parent's own: two free limbs whose subgraphs write one array refuse with the
  same message a parent-level pair refuses with, and a limb write the parent's
  own node reads refuses without a `fa.wait()`.

The refusals, each at build with its reason: a work-size bracket on a graph
callee (a graph has no work size of its own -- the brackets belong to the
kernel calls inside its body); a backend selector is IGNORED with the 8.3
warning, on the build and on the oracle; a METHOD graph as callee (the receiver
flow does not cross the boundary); a value-returning subgraph (a subgraph's
return has nowhere to go -- write into an array parameter instead); a subplan
carrying a runtime conditional (one expansion level of branches is what the
executors carry); and recursion/cycles. `*args`/`**kwargs` at a subgraph call
site refuse; every parameter its signature declares must be bound.

The oracle runs the subgraph through its own serial form: `_python_kernels`
binds each subgraph name to a `_PythonSubgraph` proxy that absorbs a string
bracket with the same warning, refuses a work-size bracket (agreeing with the
build), and delegates to the callee's `["python"]` invocation -- a body selector
on a subgraph call cannot re-decide the backend the oracle runs on, and the
token waits are real blocking joins.

Pinned by `tests/test_graph_subgraph.py` (33 tests: the splice's names, argument
remapping and internal edges; creations adopted; constants snapshotted and
re-read; the device answering the oracle's numbers on every backend; the block
token covering every node; the audit's cross-boundary race refusals; and every
refusal above, on the build and on the oracle).
