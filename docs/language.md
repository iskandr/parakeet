# Language and types

Parakeet compiles a statically typed numerical subset of Python. Runtime values
are typed scalars, N-dimensional arrays, or flat columnar structures such as
[`RaggedArray`](api.md#parakeet.RaggedArray), [`MaskedArray`](api.md#parakeet.arrow.MaskedArray), and lookup indices. Python control flow,
comprehensions, helper functions, and structural containers lower onto
coordinate-indexed array operators during call-time specialization.

Tuples, fixed-key dicts, `@dataclass`es, plain classes, `par.nn.Module`,
slices, and closures have no runtime object model: they dissolve at compile
time into arrays and scalars.

---

## Supported & unsupported Python subset

Parakeet compiles the numerical array subset of Python and fails loudly with a
source-located `CompileError` / `UnsupportedError` / `TypeError` whenever you
step outside it (see [Supported functions](supported.md) for the complete
function inventory and [Design & boundaries](philosophy.md#current-boundaries)
for backend and autodiff boundaries).

### Supported (compiled)

| Area | Supported features |
|---|---|
| **Arrays & math** | `np.ndarray`, views/slices/broadcasts, ufuncs, `np.einsum`, `np.linalg`, `np.random`, [`RaggedArray`](api.md#parakeet.RaggedArray), [`MaskedArray`](api.md#parakeet.arrow.MaskedArray), [`EncodedArray`](api.md#parakeet.EncodedArray), [`BitPackedArray`](api.md#parakeet.BitPackedArray), [`par.*` operators](operators.md) |
| **Control flow** | `if` / `elif` / `else`, scalar `match` / `case`, chained comparisons, `for`, `while`, loop `else`, `break`, `continue`, early `return`, `:=` (including filtered comprehensions and short-circuit `if`/`while`) |
| **Functions & scope** | Nested `def`, `lambda`, closures, live globals, `*args` / `**kwargs`, `functools.partial`, `operator.*` |
| **Comprehensions & builtins** | Array/ragged/dict/set comprehensions (including mutated list comprehensions), starred unpacking (`a, *mid, b = seq`), `range`, `zip`, `enumerate`, `itertools`, `sorted(..., key=..., reverse=...)`, `min`/`max(..., key=..., default=...)`, 3-arg `pow(a, b, mod)`, `assert`, `raise` (literal message), compile-time `str` / f-strings |
| **Compile-time structs & containers** | `@dataclass`, `NamedTuple`, plain Python classes, `par.nn.Module`, fixed string-key `dict`, `tuple`, mutable local `[]` / `set()` / `{}` / `dict()` / `defaultdict` (homogeneous keys), [`FrozenHashTable`](api.md#parakeet.FrozenHashTable), [`SortedIndex`](api.md#parakeet.SortedIndex) |

### Not supported (`UnsupportedError` / `TypeError`)

| Area | Not supported |
|---|---|
| **Arrays & math** | `np.ndarray(dtype=object)`, dynamic-`ndim` ops (e.g. `np.squeeze(x)` without `axis=`), `np.fft` |
| **Control flow** | `try` / `except` / `finally`, `with` context managers, `yield` / `yield from`, `async def` |
| **Functions & scope** | Direct or mutual recursion (helpers inline statically), `global` / `nonlocal` mutation, `import` / `class` inside `@jit` |
| **Comprehensions & builtins** | `print()`, file/network I/O, runtime string formatting, `eval` / `exec` |
| **Compile-time structs & containers** | Cyclic object graphs, opaque Python handles, heterogeneous runtime dicts/lists, dynamic `setattr` / reflection |

---

## Type system & specialization keys

A tuple of types passed to `isinstance` can contain a union. For example,
`isinstance(x, (str, int | float))` accepts a string, integer or float
when the input type is known during specialization.
[Type matching](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/lib/builtins_lib.py#L806)
checks nested alternatives from left to right.

Parakeet separates **static type/layout structure** (which enters the
specialization cache key) from **dynamic runtime extents** (so one compiled
binary serves arrays of length `1_000` and `1_000_000` without recompiling):

* **`ScalarType` & NumPy 2 (NEP 50) promotion:** Every scalar value carries a
  concrete `ScalarType` plus weak/strong provenance:
  * **Weak scalars** (Python `bool`, `int`, `float` literals and arguments)
    adopt the dtype of any strong array or NumPy scalar they combine with — so
    `float32_arr * 2.0` stays `float32`, and `int8_arr + 1` stays `int8`.
  * **Strong scalars** (NumPy scalars and array element loads) follow standard
    NumPy 2 type promotion.
* **`ArrayType(dtype, rank, layout, unit_axes)`:** Arrays specialize on element
  `dtype`, static `rank` (`ndim`), memory layout (`LayoutKey`), and statically
  known size-1 broadcast axes (`unit_axes`), while concrete axis lengths stay
  dynamic runtime `int64` values.
* **`LayoutKey` (`Packed`, `UnitAxis`, `Strided`):** Tracks whether each axis
  is unit-stride contiguous (`Packed` / C-contiguous), broadcast/size-1
  (`UnitAxis`), or generally strided (`Strided`), unlocking contiguous SIMD
  loads, zero-copy views, and `cblas_?gemm` / `cublasLt` dispatch without
  copying.
* **`DimInfo(lo, hi, align)` power-of-2 shape-bucket guards & per-function override:** When a tiled or
  GPU kernel queries dimension bounds or alignment (controlled by
  `config.shape_specialization` or per-function `@par.jit(shape_specialization=False)`), Parakeet
  coalesces and guards only the queried dimensions using a finite power-of-2 lattice
  `DimInfo(lo, hi, align)`. Aligned dimensions in the same bucket share one branchless tiled binary
  rather than recompiling per exact shape.
* **Dead record/dict field pruning before specialization:** Unused fields on dataclasses,
  compile-time records, fixed-key dicts, and adapted columnar containers (`DataFrame`, `Table`,
  `AlignmentBatch`) are pruned by `InputMask` prior to specialization, so varying unused metadata
  fields or dictionary key insertion orders reuse the same compiled specialization without
  recompiling.
* **Symbolic shape lattice (`IndexFacts`) & type joining:** `IndexFacts`
  propagates proven equalities (`assert len(x) == len(y)`) and loop bounds
  (`0 <= i < n`) to elide redundant bounds checks and unlock sibling fusion.
  Across `if`/`else` and loops, compatible scalar dtypes widen (`int` + `float`
  → `float`) and same-rank arrays join to their promoted dtype with dynamic
  extents (allowing rebinding such as `active = active[mask]`).

### Scalar families

| Scalar family | Supported dtypes | Notes |
|---|---|---|
| Boolean | `bool_` | Logical and mask operations |
| Signed integers | `int8`, `int16`, `int32`, `int64` | Python `int` compiles to wrapping 64-bit `int64` |
| Unsigned integers | `uint8`, `uint16`, `uint32`, `uint64` | Full bitwise ops (`popcount`, `clz`, `ctz`, `rotl`, `rotr`, `bswap`) |
| Half precision | `float16`, `bfloat16` | Native 2-byte storage across CPU, CUDA, `cublasLt`, and PyTorch; contractions accumulate in `float32` and round once (`bfloat16` NumPy interop uses optional `ml_dtypes`) |
| Standard floating point | `float32`, `float64` | Full CPU & CUDA support; Apple Metal supports `float32` (no hardware `float64`) |
| Complex | `complex64`, `complex128` | Unboxed `(re, im)` float views across CPU, Metal (`complex64`), and CUDA; Wirtinger [`par.grad`](api.md#parakeet.grad) / [`par.jvp`](api.md#parakeet.jvp) |

Unsupported inputs (NumPy `object` arrays, opaque I/O handles, cyclic object
graphs) raise a `TypeError` immediately at the call boundary.

---

## Data-parallel arrays & indexing

Arrays are Parakeet's core computational value. Views (`x[1:-1, ::2]`, `.T`,
`np.newaxis`, `np.broadcast_to`) are zero-copy coordinate arithmetic that fuses
away during elaboration rather than allocating copies.

| Array / index type | Runtime representation | Highlights |
|---|---|---|
| `np.ndarray` | `ArrayType(dtype, rank, layout, unit_axes)` | N-D dense arrays; views (slices, `.T`, `newaxis`, broadcasting) compile to zero-copy index arithmetic |
| `par.RaggedArray` | Flat `values` + 1D CSR `offsets` | Variable-length rows, strings, and sequences; supports `[i]`, `[start:stop]`, `[mask]`, `[indices]`, and [`par.grad`](api.md#parakeet.grad) |
| `par.MaskedArray` | `(data, valid)` array pair | Null-propagating arithmetic, Arrow validity bitmaps, guarded `IndexReduce(where=)` |
| `par.EncodedArray` | Integer `codes` + `domain` + optional `valid` | Dictionary-encoded Arrow arrays & pandas `Categorical` (`col == "label"`, `.static_strings()`) |
| `par.BitPackedArray` / `PackedRows` | Packed 1-, 2-, or 4-bit word views | `packed_hamming`, `packed_tanimoto`, `rolling_codes`, `reverse_complement_words` |
| `par.Alphabet` / `par.Vocab` | 256-entry L1-resident categorical LUT | Fast sequence and token encoding (`DNA[seq]`, `vocab.encode(text)`) |
| `par.FrozenHashTable` / `par.SortedIndex` | Compiled open-addressing hash table / sorted key lookup | Compiled joins, membership queries, and runtime dict comprehensions (`.keys()`, `.values()`, `.items()`, `iter`, `sorted`, `bool`) |
| Mutable local `{}` / `dict()` | Compiled dynamic open-addressing hash table + parallel value buffer | Homogeneous scalar, tuple, or byte keys; supports `d[k] = v`, `+=`, `get`, `in`, `pop`, `del`, `clear`, `len`, `bool`, `.keys()`, `.values()`, `.items()`, `iter`, `sorted`, and Python `dict` return |
| Numeric lists & local `[]` | Numeric literals/comprehensions build arrays; local `[]` unbox at compile time or promote to growable CPU buffers | Use `par.fixed_list(cap, dtype)` inside parallel CPU/GPU bodies |
| Constant `set` / `frozenset` & local `set()` | Constant ASCII char sets lower to 256-byte LUTs; local `set()` compiles for homogeneous scalar/tuple/byte keys | Supports `add`, `update`, `discard`, `in`, `len`, `sorted` |
| `collections.defaultdict(list\|set\|int\|float)` | Compiled build-then-freeze posting index | Write phase (`append`/`add`/`+=`) freezes on first read (`d.items()`, `d.get(k, ())`) |

A single repeat count applies to every element along the requested axis,
even if the count comes from a runtime slice of length one. For example,
`np.repeat(np.array([4, 7]), np.array([2]))` gives `[4, 4, 7, 7]`. A longer vector must match
the axis length. [Repeat count handling](https://github.com/iskandr/parakeet/blob/07336d43/parakeet/lib/numpy_lib.py#L881).

Repeated indices in a NumPy ufunc update can change the result after every
store. Starting with integer `10`, multiplying by `1.5` then `0.5` at the
same position stores `15` then `7`. The [typed update](https://github.com/iskandr/parakeet/blob/07336d43/parakeet/lib/numpy_lib.py#L1961)
preserves the fractional inputs until each multiplication finishes.

### Comprehension lowering

* **Independent multi-clause** (`[f(x, y) for x in xs for y in ys]`) elaborates
  to a parallel N-D [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap)
  and fuses directly into consumers like `sum(...)`.
* **Dependent or filtered** (`[kmer(r, j) for r in reads for j in range(len(r) - k + 1)]`,
  `[r for r, q in zip(reads, quals) if np.mean(q) >= 25.0]`) lowers to two-pass
  parallel prefix-sum expansion
  ([`IndexExpand`](ir-reference.md#parakeet.syntax.ir.IndexExpand)), returning a
  [`RaggedArray`](api.md#parakeet.RaggedArray) when elements are variable-length slices.
* **Runtime dict/set comprehensions** (`{k: v for k, v in zip(ks, vs) if v > 0}`)
  lower to [`SortedIndex`](api.md#parakeet.SortedIndex) / deduplicated sorted arrays (`np.unique`).

---

## Compile-time Python structs & modules

Parakeet is **not** an object-oriented runtime: there is no heap object
allocation, dynamic method dispatch, or `PyObject` boxing inside compiled code.
Instead, Python classes, `@dataclass`es, `NamedTuple`s, `SimpleNamespace`,
fixed string-key `dict`s, and `par.nn.Module` act strictly as **compile-time
structs** for grouping arrays, scalars, and helper methods. During elaboration,
every struct dissolves completely into its leaf arrays and scalars, and method
calls inline statically.

| Python grouping construct | Compile-time lowering |
|---|---|
| `@dataclass`, `NamedTuple`, `SimpleNamespace`, plain Python classes, `par.nn.Module` | Flattened to leaf arrays/scalars at specialization time; supports methods, `@property`, `@staticmethod`, `@classmethod`, `super()`, class constants, operator dunders, and functional field rebinding |
| Fixed string-key `dict` | Flattened to a compile-time record keyed by literal strings (`{**d, k: v}`, comprehensions, `.get()`, `.keys()`, `.values()`, `.items()`, `k in d`) |
| `tuple` | Flattened positional compile-time bundle (unpacking, indexing, slicing, concatenation) |

User-defined structs work inside `@par.jit` and [`par.grad`](api.md#parakeet.grad) without decorators,
type annotations, or `__slots__`:

```python
class Portfolio:
  fee = 0.001

  def __init__(self, shares, price):
    self.shares = shares
    self.price = price

  @property
  def value(self):
    return self.shares * self.price * (1.0 - self.fee)

  def scale(self, factor):
    self.shares = self.shares * factor  # functional local rebind
    return self
```

* Attribute updates (`self.x = v`) functionally rebind the local compile-time
  struct inside `@par.jit` (and differentiate cleanly under [`par.grad`](api.md#parakeet.grad) /
  [`par.jvp`](api.md#parakeet.jvp)), leaving the caller's Python object unchanged. Always return
  updated structs.
* Walk arbitrary nested tuples, dicts, dataclasses, and `par.nn.Module` trees
  with [`par.tree_map`](api.md#parakeet.tree_map) and [`par.tree_map_arrays`](api.md#parakeet.tree_map_arrays).

---

## Views, mutation & semantic boundaries

* **NumPy view semantics:** slicing (`x[1:-1, ::2]`), `.T`, and `reshape` alias
  caller memory; in-place array updates (`x += 1`, `x[1:] = x[:-1]`) mutate the
  caller's NumPy array safely (including overlapping slice copies). Writing to a
  read-only array raises `ValueError`.
* **Globals & closures:** read on every call just like Python (never stale
  constants).
* **Differences from CPython:**
  * Python `int` wraps at 64 bits (`int64`), not arbitrary precision.
  * Every array's `ndim` is static (`np.squeeze(x)` requires explicit `axis=`).
  * A variable first assigned inside a zero-trip loop evaluates to `0` rather
    than raising `NameError`.
  * `np.random` uses a counter-based parallel RNG (`par.seed(...)`) whose streams
    differ from NumPy's sequential MT19937/PCG64.
  * Parallel ops run in unspecified element order; user [`par.reduce`](api.md#parakeet.reduce) runs in
    parallel only when associativity is proven.
* **Fail-loud semantic hull:** constructs outside the CPU or GPU hull fail at
  compile time with `UnsupportedError`, `TypeInferenceError`, `StaticValueError`,
  or `BackendUnavailable` pointing to the exact source line.

---

**Next:** [Data-parallel operators](operators.md) covers Parakeet's complete
user-facing operator set and how each operator maps onto the compiler's
coordinate-driven IR primitives.
