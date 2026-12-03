# Arrays, types & Python subset

Parakeet is a **data-parallel, array-oriented compiler**. Every runtime value in
a compiled function is a typed scalar or an N-dimensional array (or a flat
columnar representation such as a `RaggedArray`, `MaskedArray`, or lookup
index). Python control flow, comprehensions, helper functions, and structural
containers all lower onto coordinate-driven array operators during
call-time specialization.

Structural Python abstractions — tuples, fixed-key dicts, `@dataclass`es, plain
classes, `par.nn.Module`, slices, and closures — have **no runtime object
model**: they dissolve completely at compile time into plain arrays and scalars.

---

## Data-parallel arrays & indexing

Arrays are Parakeet's core computational value. Views (`x[1:-1, ::2]`, `.T`,
`np.newaxis`, `np.broadcast_to`) are zero-copy coordinate arithmetic that fuses
away during elaboration rather than allocating copies.

| Array / index type | Runtime representation | Highlights |
|---|---|---|
| `np.ndarray` | `ArrayType(dtype, rank, layout, unit_axes)` | N-D dense arrays; views (slices, `.T`, `newaxis`, broadcasting) compile to zero-copy index arithmetic |
| `par.RaggedArray` | Flat `values` + 1D CSR `offsets` | Variable-length rows, strings, and sequences; supports `[i]`, `[start:stop]`, `[mask]`, `[indices]`, and `par.grad` |
| `par.MaskedArray` | `(data, valid)` array pair | Null-propagating arithmetic, Arrow validity bitmaps, guarded `Reduce(where=)` |
| `par.EncodedArray` | Integer `codes` + `domain` + optional `valid` | Dictionary-encoded Arrow arrays & pandas `Categorical` (`col == "label"`, `.static_strings()`) |
| `par.BitPackedArray` / `PackedRows` | Packed 1-, 2-, or 4-bit word views | `packed_hamming`, `packed_tanimoto`, `rolling_codes`, `reverse_complement_words` |
| `par.Alphabet` / `par.Vocab` | 256-entry L1-resident categorical LUT | Fast sequence and token encoding (`DNA[seq]`, `vocab.encode(text)`) |
| `par.FrozenHashTable` / `par.SortedIndex` | Compiled open-addressing hash table / sorted key lookup | Compiled joins, membership queries, and runtime dict comprehensions |
| Numeric lists & local `[]` | Numeric literals/comprehensions build arrays; local `[]` unbox at compile time or promote to growable CPU buffers | Use `par.fixed_list(cap, dtype)` inside parallel CPU/GPU bodies |
| Constant `set` / `frozenset` & local `set()` | Constant ASCII char sets lower to 256-byte LUTs; local `set()` compiles for homogeneous scalar/tuple/byte keys | Supports `add`, `update`, `discard`, `in`, `len`, `sorted` |
| `collections.defaultdict(list\|set\|int\|float)` | Compiled build-then-freeze posting index | Write phase (`append`/`add`/`+=`) freezes on first read (`d.items()`, `d.get(k, ())`) |

---

## Scalar types & NumPy 2 (NEP 50) promotion

Parakeet implements NumPy 2 (NEP 50) scalar promotion rules:

* **Weak scalars** (`bool`, `int`, `float` Python literals and arguments) adopt
  the dtype of any strong array or NumPy scalar they combine with — so
  `float32_arr * 2.0` stays `float32`, and `int8_arr + 1` stays `int8`.
* **Strong scalars** (NumPy scalars and array element loads) follow standard
  NumPy type promotion.

| Scalar family | Supported dtypes | Notes |
|---|---|---|
| Boolean | `bool_` | Logical and mask operations |
| Signed integers | `int8`, `int16`, `int32`, `int64` | Python `int` compiles to wrapping 64-bit `int64` |
| Unsigned integers | `uint8`, `uint16`, `uint32`, `uint64` | Full bitwise ops (`popcount`, `clz`, `ctz`, `rotl`, `rotr`, `bswap`) |
| Half precision | `float16`, `bfloat16` | Native 2-byte storage across CPU, CUDA, `cublasLt`, and PyTorch; contractions accumulate in `float32` and round once (`bfloat16` NumPy interop uses optional `ml_dtypes`) |
| Standard floating point | `float32`, `float64` | Full CPU & CUDA support; Apple Metal supports `float32` (no hardware `float64`) |
| Complex | `complex64`, `complex128` | Unboxed `(re, im)` float views across CPU, Metal (`complex64`), and CUDA; Wirtinger `par.grad` / `par.jvp` |

Unsupported inputs (NumPy `object` arrays, opaque I/O handles, cyclic object
graphs) raise a `TypeError` immediately at the call boundary.

---

## Static specialization & symbolic shapes

Parakeet separates **static structure** (compiled into the specialization key)
from **dynamic runtime extents**:

* **What enters the specialization key:** scalar types, array `(dtype, rank,
  layout, unit_axes)`, container schemas (tuple length, struct class, dict keys,
  callable identity), and any parameter demanded as a compile-time constant
  (`axis=`, `keepdims=`, `dtype=`).
* **What stays dynamic:** concrete array lengths. One compiled binary serves
  arrays of length `1_000` and `1_000_000` without recompiling.
* **Symbolic shape lattice:** `IndexFacts` propagates proven equalities
  (`assert len(x) == len(y)`) and loop bounds (`0 <= i < n`) to elide redundant
  checks and unlock sibling fusion. On tiled/GPU kernels, finite power-of-2
  shape buckets (`config.shape_specialization`) share one branchless binary
  across aligned dimensions.
* **Branch and loop type joining:** compatible numeric types widen across
  `if`/`else` and loops (`int` + `float` -> `float`); arrays of matching rank
  join to their promoted dtype and dynamic shape (and may rebind to new lengths
  across loop iterations, e.g. `active = active[mask]`).

---

## Control flow, comprehensions & functions

| Supported | Not supported (`UnsupportedError`) |
|---|---|
| `=`, tuple unpack, `+=`, `:=`, `del`, `pass` | `try` / `except` / `finally` |
| `if` / `elif` / `else`, scalar `match` / `case`, chained comparisons (`0 <= i < n`) | `with` context managers |
| `for` (ranges, arrays, tuples, dicts, sets, structs, `zip`, `enumerate`, `itertools`), `while`, loop `else`, `break`, `continue`, early `return` | Generators (`yield` / `yield from`), `async def` |
| Nested `def`, `lambda`, closures, `*args`/`**kwargs`, `functools.partial`, `operator.*` | Direct or mutual recursion (helpers inline at compile time) |
| `assert`, `raise` built-in exceptions (literal message) | `global` / `nonlocal` mutation, `import` / `class` inside `@jit` |
| Compile-time f-strings & `str` methods, `sorted(..., reverse=...)` | `print()`, file I/O, runtime string formatting |

### Comprehension lowering

* **Independent multi-clause** (`[f(x, y) for x in xs for y in ys]`) elaborates
  to a parallel N-D `Map` (`IndexMap`) and fuses directly into consumers like
  `sum(...)`.
* **Dependent or filtered** (`[kmer(r, j) for r in reads for j in range(len(r) - k + 1)]`,
  `[r for r, q in zip(reads, quals) if np.mean(q) >= 25.0]`) lowers to two-pass
  parallel prefix-sum expansion (`Expand` / `IndexExpand`), returning a
  `RaggedArray` when elements are variable-length slices.
* **Runtime dict/set comprehensions** (`{k: v for k, v in zip(ks, vs) if v > 0}`)
  lower to `SortedIndex` / deduplicated sorted arrays (`np.unique`).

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

User-defined structs work inside `@par.jit` and `par.grad` without decorators,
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
  struct inside `@par.jit` (and differentiate cleanly under `par.grad` /
  `par.jvp`), leaving the caller's Python object unchanged. Always return
  updated structs.
* Walk arbitrary nested tuples, dicts, dataclasses, and `par.nn.Module` trees
  with `par.tree_map` and `par.tree_map_arrays`.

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
  * Parallel ops run in unspecified element order; user `par.reduce` runs in
    parallel only when associativity is proven.
* **Fail-loud semantic hull:** constructs outside the CPU or GPU hull fail at
  compile time with `UnsupportedError`, `TypeInferenceError`, `StaticValueError`,
  or `BackendUnavailable` pointing to the exact source line.

---

**Next:** [Data-parallel operators](operators.md) covers Parakeet's complete
user-facing operator set and how each operator maps onto the 5-op SSA core and
index-space IR primitives.
