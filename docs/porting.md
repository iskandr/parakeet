# Porting code to Parakeet

Most Python numerical, scientific, and tabular code runs inside `@par.jit` with
very few edits. This guide shows what compiles directly, where Parakeet's
compile-time boundary sits, and the smallest idiomatic rewrite whenever code
crosses that boundary.

**On this page:**
[Quick mental model](#quick-mental-model) ·
[Porting pandas code](#porting-pandas-code) ·
[Porting NumPy and SciPy code](#porting-numpy-and-scipy-code) ·
[Porting Numba code](#porting-numba-code) ·
[Porting PyTorch and JAX code](#porting-pytorch-and-jax-code) ·
[Porting plain Python classes and structs](#porting-plain-python-classes-and-structs) ·
[Troubleshooting compiler errors](#troubleshooting-compiler-errors)

---

## Quick mental model

Parakeet compiles a Python function once per argument `(rank, dtype, record schema)`
and lowers every operation into eight coordinate-driven `Index*` primitives.
Four properties follow from that design:

1. **Static types and schemas, dynamic shapes:** Array lengths can vary freely
   across calls without recompiling. Column names, field names, and dtypes must
   be known at compile time.
2. **Functional value semantics on objects and tables:** Assigning `obj.x = v`,
   `d["k"] = v`, or `df["col"] = expr` rebinds the local variable inside
   `@par.jit` cleanly while leaving the caller's Python object untouched.
   Always return the updated object or array.
3. **Pure Python abstractions disappear at compile time:** Ordinary Python
   classes, `SimpleNamespace`, `@dataclass`, `parakeet.pandas` tables,
   closures, and comprehensions inline completely with zero `PyObject` overhead.
4. **General protocols instead of library sidecars:** Parakeet recognizes
   standard Python/NumPy/Arrow protocols (`__array__`, `__getattr__`,
   `__arrow_c_stream__`, lazy `scipy.*` and `pandas.*` callables), so idiomatic
   code usually works without rewriting to custom Parakeet APIs.

---

## Porting pandas code

Real `pandas.DataFrame` and `pandas.Series` arguments cross `@par.jit`
automatically (zero-copy via Arrow PyCapsules on pandas 3+, and via Arrow /
ExtensionArray / NumPy adapters on pandas 2.x). Most "10 Minutes to pandas" and
Kaggle-style pipelines compile unchanged:

```python
import numpy as np
import pandas as pd
import parakeet as par


@par.jit
def sales_summary(orders, rates):
  # Attribute & bracket access, functional column assignment, NumPy ufuncs on Series
  orders["rev"] = orders.price * orders.qty
  orders["log_rev"] = np.log(orders.rev)

  # String-key merge and string-key groupby with built-in callables
  joined = pd.merge(orders, rates, on="country", how="inner")
  joined["usd_rev"] = joined.rev * joined.fx_rate
  by_country = joined.groupby("country").usd_rev.agg([len, min, max])

  # Calendar extraction on naive datetime64 / Arrow timestamps
  months = joined.ts.dt.month
  return by_country, months
```

### Common pandas patterns and exact rewrites

| Pattern in existing pandas code | Status in Parakeet | Idiomatic Parakeet form |
|---|---|---|
| `df.col`, `df["col"]`, `df[["a", "b"]]`, `df[mask]`, `df.loc[mask, "col"]`, `df.iloc[:10]` | Works directly | Unchanged |
| `df["new"] = df.a * df.b`, `df.assign(new=lambda d: d.a * d.b)` | Works directly (returns locally updated `df`) | Return `df` (caller's Python frame is not mutated in place) |
| `np.log(df.price)`, `np.where(df.price > 100, df.rev, 0.0)` | Works directly via `__array__` protocol | Unchanged |
| `pd.merge`, `pd.concat`, `pd.merge_asof`, `pd.cut`, `pd.qcut`, `pd.isna`, `pd.notna` | Works directly (auto-registered when `pandas` is imported) | Unchanged |
| `df.groupby("country")` (numeric or string keys, single or multi-key) | Works directly (lexicographic string factorization) | Unchanged |
| `df.groupby("k").col.agg([len, min, max])`, `.size()`, `.count()`, `.first()`, `.last()`, `.nunique()`, `.transform()`, `.apply()` | Works directly | Unchanged |
| `df.ts.dt.{year,month,day,dayofweek,dayofyear,quarter,hour,minute,second,is_leap_year}` | Works directly on naive `datetime64` / Arrow timestamps | Convert timezone-aware timestamps to UTC naive before `@par.jit` |
| `df.apply(fn, axis=0)` and `df.apply(fn, axis=1)` | Works directly (compiled column loop / parallel row `IndexMap`) | Return uniform scalar or array type per column/row |
| `df.sort_values(..., inplace=True)` | Rejected (`inplace=True` violates Copy-on-Write) | `df = df.sort_values(...)` and return `df` |
| `df.query("price > 100 and active")` | Dynamic string-eval DSL is not supported | `df[(df.price > 100.0) & df.active]` |
| `pd.pivot_table(df, values="v", index="r", columns="c")` | Returns dense `PivotTable(index, columns, values)` instead of dynamically named columns | Read `piv.index`, `piv.columns`, and 2D matrix `piv.values` |
| `df["price"].fillna("Unknown")` (mixing float and string in one column) | Static column dtypes cannot mix float and string | Keep numeric sentinel or mask (`df["price"].fillna(0.0)` or `MaskedArray`) |
| Automatic `Index` / `MultiIndex` alignment on `s1 + s2` | Tables are positional (`0..N-1`) | Join explicitly with `pd.merge(df1, df2, on="key")` |

---

## Porting NumPy and SciPy code

Standard NumPy broadcasting, slicing, ufuncs, `np.einsum`, `np.linalg`,
`np.unique(..., return_inverse=True)`, `np.searchsorted`, and `scipy.{special,linalg,spatial.distance,signal}`
compile directly. A few habits unlock much better fusion and memory scaling:

1. **Keep broadcasting expressions natural:** Write `np.argmin(np.sum((q[:, None, :] - r[None, :, :]) ** 2, axis=2), axis=1)`
   or `scipy.spatial.distance.cdist(q, r)` directly. Parakeet's pairwise fold
   and monoidal tiling avoid materializing the `Q x R` intermediate matrix.
2. **Avoid `out=` and `where=` kwargs on ufuncs:** Write `y = np.where(mask, np.exp(x), 0.0)` instead of `np.exp(x, out=y, where=mask)`.
3. **Replace Python lists of variable-length arrays/strings with `par.RaggedArray`:**
   Pass `list[str]` directly (auto-packed into `RaggedArray[uint8]`), or pack
   ragged numeric rows via `par.RaggedArray.from_sequences(rows)`. Then filter
   or transform with standard list comprehensions: `[r for r, q in zip(reads, quals) if np.mean(q) >= 25.0]`.
4. **Replace `np.random.default_rng()` inside `@par.jit` with `np.random.*`:**
   Use `np.random.randn(...)`, `np.random.uniform(...)`, or `np.random.randint(...)`
   (or pass pre-generated noise arrays in from Python).

---

## Porting Numba code

Numba code often relies on explicit `for i in prange(n):` loops and manual
temporary buffers because Numba's array fusion is narrower. When porting from
Numba:

```python
# Numba style:
# @njit(parallel=True)
# def hist_sum(keys, vals, n_bins):
#   out = np.zeros(n_bins)
#   for i in range(len(keys)):
#     out[keys[i]] += vals[i]
#   return out

# Parakeet style (parallel thread-privatized IndexScatter on CPU and GPU):
@par.jit
def hist_sum(keys, vals, n_bins):
  return par.scatter_reduce(n_bins, keys, vals, op="add")
```

* **`for i in prange(n):`** -> `for i in par.parfor(n):` for explicit parallel
  loops, or a comprehension `[f(i) for i in range(n)]` / `par.map(f, x)` for
  pure elementwise transforms.
* **Manual prefix sums / EMA loops:** Plain sequential `for t in range(n): s = a * s + b * x[t]`
  recurrences are detected automatically and rewritten into parallel chunk scans.
* **Manual histogram loops with race conditions:** Use `par.scatter_reduce(n, idx, vals, op="add"|"min"|"max"|"mul")`
  or `np.add.at(out, idx, vals)` so Parakeet emits thread-privatized CPU buffers
  or GPU atomics automatically.
* **No `nopython=True` or type signatures needed:** `@par.jit` never falls back
  silently to Python objects and specializes automatically per `(rank, dtype)`.

---

## Porting PyTorch and JAX code

Parakeet compiles functional NumPy code with automatic differentiation and GPU
execution:

| PyTorch / JAX idiom | Parakeet equivalent |
|---|---|
| `jax.jit(fn)` | `@par.jit` |
| `jax.grad(fn)` / `jax.value_and_grad(fn)` | `par.grad(fn)` / `par.value_and_grad(fn)` |
| `jax.vmap(fn)` | `par.map(fn, xs)` |
| `jax.lax.scan(step, init, xs)` | Plain Python `for` loop (or `par.scan(op, xs, init=...)` for associative binary prefix scans) |
| `torch.nn.Module` / Flax module | `par.nn.Module`, `@dataclass`, or a plain Python class (see below) |
| `x.to("cuda")` / `jax.device_put(x)` | `x_gpu = par.to_device(x, backend="cuda")` (or `"metal"` on Apple Silicon) |
| Running a compiled kernel on GPU | `with par.options(backend="cuda"): out = fn(x_gpu)` |

> **GPU tip:** Keep inputs and outputs resident on GPU across iterations inside
> `with par.options(backend="cuda"):` and convert back once at the end with
> `par.to_host(out)` so host-device transfers do not dominate timing.

---

## Porting plain Python classes and structs

You do not need `@par.record` or `@dataclass` to pass structured state into
`@par.jit` or differentiate through it with `par.grad`:

```python
import numpy as np
import parakeet as par


class LinearModel:
  def __init__(self, w, b):
    self.w = w
    self.b = b

  def predict(self, x):
    return x @ self.w + self.b


class ResidualLinear(LinearModel):
  def __init__(self, w, b, skip=0.5):
    super().__init__(w, b)
    self.skip = skip

  def predict(self, x):
    return super().predict(x) + self.skip * np.sum(x, axis=1)


model = ResidualLinear(np.array([1.0, -2.0]), 0.5)


@par.jit
def loss(m, x, y):
  err = m.predict(x) - y
  return np.mean(err * err)


grads = par.grad(loss)(model, X, y)
```

* **What works automatically:** Plain user-defined classes (with or without
  `__slots__`, private `__name` mangling, class constants, `@property`,
  `@staticmethod`, `@classmethod`, `__call__`, operator dunders, `super()`),
  `types.SimpleNamespace`, `@dataclass`, `NamedTuple`, and fixed-key `dict`s.
* **Custom array-like wrappers:** Define `def __array__(self, dtype=None): ...`
  on a `@par.record` class and it works directly inside every NumPy ufunc and
  `np.where`. Define `__getattr__` for dynamic compile-time attribute lookup
  and `_pk_setitem(self, key, value)` for functional `obj[key] = value`
  rebinding.
* **What fails cleanly:** Cyclic object graphs (`TypeError`), C-extension /
  stdlib stateful objects (`re.Pattern`, `threading.Lock`, `sqlite3.Connection`,
  open files), and in-place mutation of caller-owned objects.

---

## Troubleshooting compiler errors

Parakeet raises three main compile-time error types:

* **`StaticValueError`:** A value that affects output schema, axis, or array
  rank (such as `axis=k`, a dictionary key, or a column name) depends on runtime
  array data. Pass it as a Python scalar/string argument or constant.
* **`TypeInferenceError`:** Incompatible types across `if`/`else` branches,
  missing record/DataFrame column, or unsupported operand type. Make both
  branches produce the same dtype/rank (for example, `0.0` vs. `0` is promoted,
  but returning a scalar in one branch and a 1D array in the other is not).
* **`UnsupportedError`:** A dynamic Python feature (such as recursion,
  `try`/`except`, generator `yield`, or `df.query(...)`) that cannot lower to
  static kernels. Replace recursion with a `for`/`while` loop and string-eval
  DSLs with direct Python expressions.

To inspect what Parakeet fused and lowered for your ported function, run
`fn.inspect(*args)` or `par.show_rewrite(fn, *args)`, or see
[Errors &amp; debugging](debugging.md).

---

**See also:** [Library wrappers (pandas, Arrow, SciPy)](wrappers.md) · [Python subset, types &amp; OOP](language.md) · [Performance &amp; tuning](performance.md) · [Errors &amp; debugging](debugging.md)
