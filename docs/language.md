# Python subset, types & OOP

Parakeet compiles a statically typed numerical subset of Python. Every runtime
value has a concrete scalar dtype or array rank known at compile time, while
structural Python values (tuples, plain Python objects, dataclasses,
`SimpleNamespace`, fixed-key dicts, sets, strings, slices, dtypes, functions)
dissolve completely during compilation.

### On this page

* [Type system and specialization](#type-system)
* [Rank, layout, and symbolic shape inference](#shape-and-rank)
* [Statements and control flow](#control-flow)
* [Functions and closures](#functions-and-closures)
* [Arrays, views, and indexing](#arrays-views-and-indexing)
* [Lists and dynamic loops](#lists-and-dynamic-loops)
* [Objects, plain Python classes, and OOP](#objects-parnnmodule-and-records)
* [Strings, alphabets, and tokenization](#strings-alphabets-and-tokenization)
* [Semantic hull and early rejection](#semantic-hull)
* [Differences from CPython / NumPy](#differences-from-cpython-numpy)

---

## Type system and specialization {#type-system}

Parakeet does not require type annotations. Instead, a `@par.jit` function acts
like a template: when you call `f(x, y)`, Parakeet inspects the arguments,
builds a **type key**, and compiles one cached native binary for that key.

### Scalar types: weak vs. strong (NumPy 2 / NEP 50)

Parakeet distinguishes two kinds of scalars, matching NumPy 2 (NEP 50) exactly:

* **Weak scalars** come from Python literals and Python `bool`, `int`, and
  `float` arguments (`WeakBool`, `WeakInt`, `WeakFloat`). They adopt the dtype
  of any strong array or NumPy scalar they combine with:
  * `float32_arr * 2.0` stays `float32` (no silent upcast to `float64`).
  * `int8_arr + 1` stays `int8`.
  * Two weak integers divided with `/` promote to `float64` (`int32_arr / 2`
    is `float64`).
* **Strong scalars** come from NumPy scalar values (`np.float32(1)`,
  `np.int32(7)`, `np.complex64(1+2j)`) and array element loads. Combining two
  strong types follows standard NumPy promotion (`int32 + float32 -> float64`,
  `float32 + float64 -> float64`).

Unsupported or reduced-precision scalar inputs are handled explicitly:
* **`float16`** and **`bfloat16`** arrays retain two-byte storage. Arithmetic rounds to the result dtype. Dot products of two half-precision arrays accumulate in float32, then round once. The bfloat16 NumPy boundary uses the optional `ml_dtypes` package.
* **`complex64` / `complex128`** lower to unboxed `(re, im)` float views across
  CPU, Metal (`complex64`), and CUDA, and compose with Wirtinger `par.grad` and
  `par.jvp`.
* **Unsupported objects** (object arrays, opaque C/IO objects, cyclic object
  graphs) raise a `TypeError` naming the unsupported type.

### Compile-time values vs. runtime values

| Python value | Representation inside `@par.jit` |
|---|---|
| `int`, `float`, `bool` | 64-bit signed integer, `float64`, `bool` (weak scalars) |
| NumPy scalars (`np.float32`, `np.complex64`, ...) | Exact strong scalar dtype (`complex` lowers to `(re, im)` pairs) |
| NumPy arrays (`ndarray`) | `ArrayType(dtype, rank, layout, unit_axes)` over `bool`, `int8`..`int64`, `uint8`..`uint64`, `float32`, `float64`, `complex64`, `complex128` |
| `RaggedArray` | Flat `values` array paired with 1D CSR `offsets` (variable-length rows, bytes, or lists) |
| `MaskedArray`, `Table`, `Series`, `DataFrame` | Compile-time records over dense arrays and `RaggedArray`s (zero Python object overhead) |
| Tuples (arbitrarily nested) | Compile-time structures (zero runtime overhead) |
| Plain Python classes, `SimpleNamespace`, `NamedTuple`, `@dataclass`, `par.nn.Module` | Compile-time records (zero `PyObject` overhead) with methods, `@property`, `__call__`, class constants, `super()` inheritance, operator dunders, and functional field rebinding |
| Fixed string-key `dict` | Compile-time record keyed by literal strings (key order is part of the type); supports `{**d, k: v}`, `{k: v for ...}`, `.get()`, `.keys()`, `.values()`, `.items()`, and `k in d` |
| Constant `set` / `frozenset` | Compile-time constant set (`{1, 3, 5}`, `{"G", "C"}`, `{... for ...}`) supporting `x in s` (lowering ASCII char sets to a 256-byte LUT) |
| `par.Alphabet` and `par.Vocab` | 256-entry categorical lookup tables for ASCII sequences and character tokenization (`DNA[seq]`, `vocab.encode(text)`) |
| Lists & comprehensions | Numeric literals/comprehensions build arrays; local `[]` lists unbox at compile time or promote to growable CPU buffers in dynamic loops |
| `slice`, `range`, `zip`, `enumerate`, `itertools` | Supported as values and zero-allocation iterators (`pairwise`, `islice`, `chain`, `product`, `batched`) |
| `None`, strings, compile-time f-strings, dtypes, functions, modules | Compile-time constants (f-strings and `str` methods fold when all parts are compile-time constants) |

### What goes into a specialization cache key

Calling `@par.jit` builds a specialization key from:

1. **Scalar argument types** (not values, except when a function body demands a
   compile-time constant such as `axis=`, in which case Parakeet automatically
   re-specializes on that argument's value).
2. **Array dtype, rank (`ndim`), contiguity (`C` vs. strided `S`), and unit axes
   (`dim == 1` booleans)**, not concrete lengths. Calling `f(x)` on a 1,000-row
   array and then a 1,000,000-row array reuses the exact same compiled binary.
3. **Container structure** (tuple lengths, record classes, dict key tuples,
   constant sets, strings, and callable identities).

### Branch and loop type joining

Every variable that stays live after an `if`/`else` or loop must have one
compatible type:

* **Compatible scalar types promote:** assigning `int` in one branch and `float`
  in the other widens both paths to `float`.
* **Compatible array types with the same rank join** to their promoted element
  dtype and dynamic shape.
* **Dead or incompatible branches:** if a variable is assigned incompatible
  types (for example an array in one branch and `None` in the other), compilation
  only fails if that variable is actually read afterward.

---

## Rank, layout, and symbolic shape inference {#shape-and-rank}

Parakeet separates **static rank** from **symbolic extents**:

* **Rank (`ndim`) is always known at compile time.** Every array expression
  produces a fixed tuple of `ndim` symbolic integer expressions `(d0, d1, ...)`.
  This is why operations whose output *rank* depends on runtime values (such as
  `np.squeeze(x)` without `axis=`) require an explicit `axis=` argument.
* **Extents (`shape[k]`) are symbolic integer expressions**, not compile-time
  constants. One compiled binary handles arbitrary sizes `(N, M)` without
  recompiling for every new input length.
* **Unit axes (`dim == 1`) are tracked in the type key** so NumPy broadcasting
  knows statically which axes broadcast and which must match. At runtime,
  mismatched non-unit dimensions raise `ValueError` (unless
  `bounds_check=False`).
* **Views carry symbolic offset and strides** (`offset`, `strides = (s0, s1, ...)`).
  Slicing (`x[1:-1, ::2]`), transposing (`x.T`), `np.newaxis`, and `np.broadcast_to`
  never copy data: they rewrite coordinate arithmetic before any optimizer pass
  runs ([Indexification](primitives.md#what-the-index-prefix-means)).

### How the symbolic shape lattice helps optimization

During optimization, Parakeet's `ShapeLattice` and `IndexFacts` track symbolic
equalities and bounds across the IR:

1. **Equality propagation:** when a runtime check proves `a == b` (for example
   broadcasting or `assert len(x) == len(y)`), downstream passes treat `a` and
   `b` as the same symbolic extent, enabling sibling fusion and eliminating
   redundant checks.
2. **Non-negativity and loop bounds:** loop index variables `i in range(n)`
   record `0 <= i < n`, allowing bounds checks on `x[i]` to fold away whenever
   `len(x) == n` is proven.
3. **Dynamic shape rebinding across loops:** a variable holding an array or
   `RaggedArray` may be rebound to a different runtime length on each iteration
   (as long as its rank and dtype match), such as `active = active[mask]` in
   iterative filtering or tree training.
4. **GPU power-of-2 shape buckets:** tiled CUDA and Metal schedules optionally
   propagate divisibility and power-of-2 bucket guards so aligned dimensions
   share one fast branchless tiled kernel without recompiling for every exact
   shape.

---

## Statements and control flow {#control-flow}

| Supported | Not supported (`UnsupportedError`) |
|---|---|
| Assignments (`=`, tuple unpack, `+=`, `:=`, annotations) | `try` / `except` / `finally` |
| `if` / `elif` / `else`, scalar `match` / `case` | `with` context managers |
| `for` (ranges, arrays, tuples, dicts, sets, records, `zip`, `enumerate`), `while`, loop `else` | `class` definitions inside `@jit` |
| `break`, `continue`, early `return` anywhere | Generators (`yield`) |
| Nested `def` and `lambda`, closures | `global` / `nonlocal` statements |
| `assert`, `raise` built-in exceptions (literal message), `pass`, `del` | `import` inside `@jit`, runtime f-strings, `print` |
| Compile-time f-strings (`f"{col}_mean"`), `str` `+`/`*` and methods, `sorted(..., reverse=...)` | Dynamic runtime string formatting |

Key loop and comprehension semantics:

* **Loop `else`** runs on normal exhaustion (including empty inputs) and is
  skipped by `break`. `zip(..., strict=True)` checks equal lengths.
* **Chained comparisons** (`0 <= i < n`) evaluate each reached operand once and
  short-circuit.
* **Cartesian, dependent, and filtered comprehensions:**
  * Independent multi-clause comprehensions (`[f(x, y) for x in xs for y in ys]`)
    compile to parallel multi-dimensional maps (rightmost iterator varies
    fastest) and fuse directly into scalar consumers like `sum(...)`.
  * Two-clause dependent or filtered comprehensions lower to two-pass parallel
    prefix-sum expansion (`IndexExpand` / `IndexMap` + `cumsum`), supporting
    nested read-to-k-mer flatmaps (`[kmer(r, j) for r in reads for j in range(len(r) - k + 1)]`)
    and filtered triangular pair searches (`[(i, j) for i in range(n) for j in range(i + 1, n) if sqdist(i, j) < r2]`).
  * Single-clause comprehensions over a `RaggedArray` that return variable-length
    1D slices (`[r for r, q in zip(reads, quals) if np.mean(q) >= 25.0]`,
    `[r[1:-1] for r in reads]`) return a `RaggedArray` via parallel `IndexExpand`.
* **Dict and set comprehensions:**
  * Over compile-time `tuple`/`list`/`dict`/`set` keys (`{k: v * 2 for k, v in d.items()}`,
    `{k for k in cols if k != "id"}`), they evaluate at compile time into
    compile-time `dict` / `frozenset`.
  * Over runtime iterables (`{kmer(r, j) for r in reads for j in range(len(r) - k + 1)}`,
    `{k: v for k, v in zip(keys, vals) if v > 0}`), set comprehensions lower to
    deduplicated sorted 1D arrays (`np.unique`) and dict comprehensions lower to
    a `SortedIndex` supporting `d[k]`, `d.get(k, default)`, `k in d`, and `len(d)`.

---

## Functions and closures

* **All helper calls are inlined** automatically; helpers do not need `@par.jit`.
  Because calls inline at compile time, recursion is not supported.
* Positional, keyword, default, keyword-only, `*args`, `**kwargs`, `**d`
  unpacking, `functools.partial`, and `operator.*` callables all work.
* Functions are first-class at compile time (pass them, store them, close over
  locals).
* **Globals and closures are read on every call**, just like Python. If a global
  changes type, a new specialization is compiled.

---

## Arrays, views, and indexing

Compiled code matches NumPy's view and mutation semantics:

```python
@par.jit
def f(x):
  v = x[1:]  # view of caller's array
  v[0] = 0  # mutates x in place
  x += 1  # visible to caller
  y = x * 2  # newly allocated array
  x[1:] = x[:-1]  # overlapping slice assignment is safe
  return y
```

* Basic slicing (`x[i, 1:-1, ::2, None, ...]`), integer-array indexing, and
  boolean masks work for both reads and writes.
* **`RaggedArray` indexing:** inside `@par.jit`, `rag[i]` returns a zero-copy
  slice of segment `i`, `rag[start:stop]` slices contiguous segments, and
  `rag[bool_mask]` / `rag[int_indices]` gather segments in parallel via
  [`IndexExpand`](primitives.md#expand).
* Returning an input returns the same object; returning a view returns a NumPy
  view over caller memory. Writing to a read-only array raises `ValueError`.
* Indices are bounds-checked (`IndexError`) and broadcast shapes are checked
  (`ValueError`). Pass `@par.jit(bounds_check=False)` once code is verified.

---

## Lists and dynamic loops

* **Numeric list literals** (`[1.0, 2.0, 3.0]`) and comprehensions build NumPy
  arrays directly.
* **Local scratch lists** (`outs = []; outs.append(...)`) stay unboxed at
  compile time in straight-line or unrolled code (so `np.stack(outs)` and
  `RaggedArray.from_sequences(outs)` allocate zero Python objects and compose
  with [`par.grad`](autodiff.md)), and automatically promote to a growable CPU
  buffer when mutated inside a runtime loop or dynamic branch.
* **Parallel & GPU scratch:** inside [`par.parfor`](operators.md#parfor) /
  [`par.map`](operators.md#map) bodies and GPU kernels, use
  [`par.fixed_list(capacity, dtype)`](operators.md#specialized-data-scratch-helpers)
  for a stack-allocated, zero-`malloc` buffer.
* **Shape rebinding & ragged arrays:** variables holding arrays or
  [`RaggedArray`](primitives.md#expand)s (flat values paired with CSR row
  offsets for variable-length rows) can be rebound to new shapes across `for` /
  `while` iterations (for example `active = active[mask]`).

---

## Objects, plain Python classes, and OOP {#objects-parnnmodule-and-records}

Ordinary user-defined Python classes work directly inside `@par.jit` and
`par.grad` **without any decorator, type annotations, `__slots__`, or special
fields** (even fieldless classes with only methods or class constants).
`types.SimpleNamespace`, `@dataclass` (frozen or non-frozen), `NamedTuple`,
fixed string-key `dict`, and `par.nn.Module` all compile the same way:

```python
class Portfolio:
  fee = 0.001  # class constants work with zero instance fields too

  def __init__(self, shares, entry_px, live_px):
    self.shares = shares
    self.entry_px = entry_px
    self.live_px = live_px

  @property
  def notional(self):
    return self.shares * self.live_px * (1.0 - self.fee)

  def rebalance(self, scale):
    self.shares = self.shares * scale
    return self
```

* **Zero boilerplate:** pass Python-constructed instances into `@par.jit`,
  construct new instances via `__init__` inside `@par.jit`, or return them back
  to Python with zero `PyObject` overhead in the compiled kernel. `@par.record`
  remains available as an optional explicit marker (for documentation or for
  classes inside framework namespaces).
* **Struct-like containers:** `types.SimpleNamespace(x=arr, scale=2.0)`,
  `@dataclass`, `NamedTuple`, and fixed string-key `dict`s all work out of the
  box (including empty / zero-field classes and `__slots__` classes).
* **Inheritance & `super()`:** subclass hierarchies can call
  `super().__init__(...)` and `super().method(...)` (both zero-arg `super()`
  and explicit `super(Cls, self)`), resolving MRO cleanly at compile time.
* **Methods & dunders:** pure methods, `@property`, `@staticmethod`,
  `@classmethod`, class constants, `__call__`, `__getitem__`, `__contains__`,
  `__iter__`, `__len__`, `__abs__`, and arithmetic/comparison dunders inline at
  compile time. Bound methods on objects (`par.map(model.forward, xs)`) work too.
* **Functional value semantics:** attribute assignments (`self.x = v`,
  `obj.x += v`) functionally rebind the local record chain (including inside
  loops and `par.grad` / `par.jvp`), while leaving the caller's Python instance
  unchanged. Cyclic object references fail cleanly with `TypeError`.
* Returning a record reconstructs its Python type while preserving NumPy view
  semantics for array fields.
* `par.tree_map` and `par.tree_map_arrays` walk nested tuples, dicts,
  dataclasses, `@par.record` classes, and `par.nn.Module` trees both in Python
  and inside `@par.jit`.

---

## Strings, alphabets, and tokenization

Strings and `list[str]` passed into `@par.jit` are packed into dense `uint8`
arrays (fixed length) or `RaggedArray[uint8]` (variable length). To map ASCII
characters to compact integer categories (whether DNA bases, GC masks, or
language-model tokens), use `par.Alphabet`, `par.Vocab`, or constant character
sets (`b in {"G", "C"}`):

```python
DNA = par.Alphabet("ACGT")  # 'A'->0, 'C'->1, 'G'->2, 'T'->3 (case-insensitive)
GC = par.Alphabet.mask("GC")  # 1 for G/C, 0 elsewhere
vocab = par.Vocab.from_text(corpus)  # sorted character vocabulary -> int64 IDs
```

Indexing `DNA[seq]`, `GC[seq]`, or testing `ch in {"G", "C"}` inside `@par.jit`
compiles directly to a 256-byte LUT gather with no `IntEnum` or dictionary
boilerplate.

---

## Semantic hull and early rejection {#semantic-hull}

Constructs outside Parakeet's compiled subset fail at compile time with an
informative exception pointing at the offending source line rather than silently
falling back or producing undefined behavior:

| Out-of-hull category | Examples | Compile-time error |
|---|---|---|
| **Host I/O, callbacks, and reflection** | `print()`, `open()`, `eval()`, `exec()`, `setattr()`, `globals()`, `locals()`, arbitrary C/Python host calls | `UnsupportedError` |
| **Global or captured state mutation** | `global x`, `nonlocal x`, mutating a global/captured `dict` or object attribute | `UnsupportedError` |
| **Unsupported control flow & callables** | generators (`yield` / `yield from`), `async def`, `try`/`except`, `with`, `import`, `class`, direct or mutual recursion | `UnsupportedError` |
| **Dynamic / heterogeneous containers** | non-string dict keys, runtime-indexed dicts or heterogeneous lists, object-dtype or masked NumPy arrays, cyclic object graphs, integers exceeding 64 bits | `StaticValueError`, `TypeInferenceError`, or `TypeError` |
| **Type or rank mismatches** | incompatible types across branches (array vs. `None`, 1D vs. 2D), runtime-computed `axis=`, mutating a frozen dataclass | `CompileError`, `StaticValueError`, or `TypeInferenceError` |
| **GPU target semantic hull** | `float64`, `erfc`/`lgamma`/`tgamma`, atomics, or >28 arrays on Metal; dynamic heap allocations, runtime buffer selection, nested parallel loops, or host-only calls inside GPU `ParLoop`s | `BackendUnavailable` (raised right after lowering by `par.verify_target_hull` before backend codegen; opt into CPU fallback via `par.options(device_fallback="warn")`) |

---

## Differences from CPython / NumPy

| Topic | Behavior in Parakeet |
|---|---|
| **One static type per variable** | Merging `int` and `float` across branches promotes both paths to `float`. Incompatible types (e.g. array and `None`) fail at compile time if used afterward. |
| **Static array rank** | Every array's `ndim` is fixed at compile time. Operations with value-dependent output rank (such as `np.squeeze(x)` without `axis=`) require an explicit `axis=`. |
| **Compile-time constants** | Arguments like `axis`, `keepdims`, `dtype`, and `shape` tuple length must be static. When passed as function arguments, Parakeet specializes on their values automatically. |
| **64-bit integer overflow** | Python `int`s compile to 64-bit signed integers that wrap on overflow (like NumPy `int64`), not arbitrary-precision bigints. |
| **Unentered loop variables** | A variable first assigned inside a loop keeps its final value after the loop, or `0` if the loop ran zero times (CPython raises `NameError`). |
| **Random number streams** | `np.random` uses Parakeet's parallel RNG ([`par.seed`](api.md)); values are statistically valid but differ from NumPy's stream. |
| **Parallel evaluation order** | Array expressions, comprehensions, and `par.map` run elements in parallel in unspecified order. User reductions run in parallel only when associativity is proved (`+`, `*`, `min`, `max`, `&`, `|`, `^`); otherwise left-to-right. |

---

**See also:** [Data-parallel operators](operators.md) · [Automatic differentiation](autodiff.md) · [Supported functions](supported.md) · [Errors & debugging](debugging.md)

## Typed array programs

Use `parakeet.dsl.program` when Python should construct a graph once, including in an interactive session where the builder has no retrievable source. Each input has a concrete shape and dtype. The builder checks broadcast extents, contraction dimensions and reduction axes. A bounded loop requires its body to preserve the state signature.

```python
import numpy as np
import parakeet.dsl as dsl

@dsl.program(dsl.TensorSpec((32, 8)), dsl.TensorSpec((8, 8)))
def advance(rows, weights):
    return dsl.for_loop(4, lambda i, state, w: (state @ w).tanh(), rows, weights)

rows = np.ones((32, 8), dtype=np.float32)
weights = np.eye(8, dtype=np.float32)
native = advance(rows, weights)
portable_ir = advance.stablehlo()
portable = advance(rows, weights, backend="stablehlo")
```

The native path uses Parakeet's array operations and Index transformations. The StableHLO path uses optional JAX for lowering and PJRT execution. Contractions request the highest operand precision so float32 inputs retain their precision on accelerators. JAX device placement controls the execution device. Enable JAX 64-bit types before running programs with 64-bit operands. Graphs can return a tensor or a flat tuple of tensors. A scalar int32 input can supply a loop bound at runtime.
