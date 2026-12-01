# Library wrappers & Arrow / pandas interop

Parakeet does **not** build giant per-library compiler sidecars. Instead, four
thin, explicit wrapper modules (`parakeet.numpy`, `parakeet.scipy`,
`parakeet.arrow`, and `parakeet.pandas`) reimplement supported subsets of each
ecosystem API using Parakeet's general compile-time records and
[eight `Index*` primitives](primitives.md#why-this-set) (six irreducible plus
`IndexFilter` and `IndexTile`).

<figure markdown="span">
  ![Thin library wrappers lower onto Parakeet compile-time records and core Index* primitives](assets/diag-arrow-wrappers.svg)
  <figcaption><strong>Figure 1.</strong> Parakeet's explicit wrapper modules (<code>parakeet.numpy</code>, <code>parakeet.scipy</code>, <code>parakeet.arrow</code>, <code>parakeet.pandas</code>) dissolve into compile-time records and the same core <code>Index*</code> primitives, with zero library-specific IR.</figcaption>
</figure>

---

## Where each library is wrapped

| External library | Parakeet wrapper module | Internal implementation | Underlying `Index*` primitives |
|---|---|---|---|
| **NumPy** (`numpy`) | `parakeet.numpy` (`linalg`, `random`), also intercepted automatically on `import numpy as np` | [`parakeet/numpy.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/numpy.py) + `parakeet/lib/{numpy_lib,linalg_lib,random_lib,complex_lib,index_lib}.py` | `IndexMap`, `IndexReduce`, `IndexScan`, `IndexFilter`, `IndexScatter`, `IndexTile` |
| **SciPy** (`scipy`) | `parakeet.scipy` (`special`, `linalg`, `spatial.distance`, `signal`), also lazily registered on `import scipy` when installed | [`parakeet/scipy.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/scipy.py) (pure compiled Python + `np.linalg`) | `IndexMap`, `IndexReduce`, `IndexScan` (chunkwise `lfilter`), `IndexTile` (`cdist`) |
| **Apache Arrow** | `parakeet.arrow` (zero-dependency `ctypes` + PyCapsule C Data Interface) | [`parakeet/arrow.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/arrow.py) + [`RaggedArray`](primitives.md#expand) | Zero-copy `ndarray`, `RaggedArray` (`IndexExpand`), `MaskedArray` (`IndexMap` / `IndexReduce(where=)` / `IndexFilter`), `Table` |
| **pandas** (`pandas`) | `parakeet.pandas` (`Series`, `DataFrame`, `GroupBy`, `SeriesGroupBy`, `PivotTable`, `Rolling`, `Expanding`, `EWM`, `StringAccessor`, `DatetimeAccessor`, `merge`, `merge_asof`, `pivot_table`, `cut`, `qcut`, `concat`, `from_pandas`, `to_pandas`) | [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/pandas.py) over `parakeet.arrow` + `par.scatter_reduce` + `FrozenHashTable` | `IndexMap`, `IndexReduce(where=)`, `IndexScan` (`ewm.mean`), `IndexFilter`, `IndexExpand` (ragged/string cols), fused multi-channel `IndexScatter` |

---

### New methods in upstream libraries

A record-backed Python class keeps its methods. When a new method has available
Python source and composes supported operations, the frontend can inline it.
Unsupported calls still produce a compile-time diagnostic. Converting an object
to a wrapper record changes method lookup to that record's type. For example,
a new pandas method becomes available through the DataFrame wrapper when its
semantics are implemented there. A pure helper passed to `frame.pipe(fn)` can
already compose existing DataFrame operations in a compiled call.

Each explicit wrapper publishes `API_BASELINE`, `SUPPORTED_OPERATIONS`, and
`UNSUPPORTED_OPERATIONS`. The interop CI matrix compares these contracts with
pandas 2.2 on NumPy 2.0 and pandas 3.x on NumPy 2.x, including Arrow and SciPy
operations in both environments.

## How Parakeet tracks upstream library versions {#api-versioning}

External libraries change parameter names, defaults, and internal layouts across
releases (for example NumPy 2.1 renaming `reshape(newshape=)` to `shape=` and
`clip(a_min=, a_max=)` to `min=, max=`, Array API `correction=` alongside
`ddof=`, or pandas 2.x moving to pandas 3.0 Copy-on-Write and Arrow strings).
Parakeet handles upstream evolution without heavyweight version-bookkeeping
machinery:

1. **Protocol-first boundaries (no private internals):**
   * Arrow, pandas 3+, Polars, and DuckDB cross `@par.jit` via the stable C ABI
     PyCapsule protocol (`__arrow_c_array__` / `__arrow_c_stream__`), never
     PyArrow C++ headers or pandas `BlockManager` internals.
   * Boundary adapters use capability checks (`hasattr(obj, "__arrow_c_stream__")`,
     public ExtensionArray `__arrow_array__`, `isna()`, and `to_numpy()`, `hasattr(pd.DataFrame, "from_arrow")`) rather than
     brittle version-string comparisons.
2. **One canonical contract per wrapper (`api_info()`):**
   * Every wrapper module exposes `API_BASELINE` and `api_info()` stating its
     single canonical semantics (`NumPy 2.0+` NEP 50, `SciPy 1.13+` with
     `cholesky(lower=False)`, `Arrow C Data Interface 1.0`, `pandas 2.2+ / 3.x`
     with immutable Copy-on-Write semantics and `ddof=1` for `var`/`std`).
   * Compiled IR inside `@par.jit` never silently changes behavior depending on
     which upstream version is installed; thin Python boundary adapters
     normalize older layouts (such as pandas 2.x `object` strings or nullable
     `ExtensionArray`s) into the same canonical `Table` / `MaskedArray` /
     `RaggedArray` records.
3. **Lightweight cross-version kwargs (`aliases` & `compat_defaults`):**
   * In `parakeet/lib/core.py`, `@register(..., aliases=..., compat_defaults=...)`
     handles renamed parameters (`shape`/`newshape`, `min`/`a_min`, `max`/`a_max`,
     `correction`/`ddof`) and no-op optional defaults (`device=None`,
     `copy=None`, `like=None`, `mean=None`, `include_initial=False`) in one
     central dispatch check (~25 lines). Passing both old and new names raises a
     `TypeInferenceError`; passing an unsupported non-default value fails loudly
     with `UnsupportedError`.
   * Newer upstream function aliases (`np.concat`, `np.cumulative_sum`,
     `np.cumulative_prod`, `np.matrix_transpose`, `np.acos`, `np.pow`, etc.) are
     registered conditionally with `getattr(np, name, None)`, which `register()`
     skips cleanly on older releases.
4. **Live CI parity checks:**
   * Core CI tests remain strictly zero-dependency (NumPy only across macOS,
     Linux, and Windows on Python 3.11–3.14), while a dedicated `interop` CI job
     installs real `pyarrow`, `pandas`, and `scipy` to verify zero-copy
     round-trips and API parity on every pull request.

---

## How Arrow & pandas avoid a compiler sidecar

Five small, completely general compiler capabilities let columnar, temporal,
string, and nullable-array code compile natively without any pandas-specific IR:

1. **Generic record operators & protocols (`elab.py`, `builtins_lib.py`):** any
   `@dataclass`, plain class, or `@par.record` class can overload arithmetic,
   comparisons, unary ops, `len()`, `abs()`, `[]`, `in`, `iter()`, `callable()`,
   `__getattr__` (compile-time attribute delegation), `_pk_setitem` (functional
   `obj[k] = v` local rebinding alongside `d["k"] = v` on dicts), and
   `__array__` (automatic coercion inside every NumPy ufunc and `np.where`).
   `MaskedArray`, `Table`, `Series`, `DataFrame`, `GroupBy`, `SeriesGroupBy`,
   `PivotTable`, `Rolling`, `Expanding`, `EWM`, `StringAccessor`, and
   `DatetimeAccessor` are plain Python records that dissolve completely during
   [elaboration](internals.md#2-elaboration).
2. **Lazy optional module registration (`lib/core.py`):** just as `scipy.*`
   callables register lazily when `scipy` is imported, `pandas.*` callables
   (`pd.merge`, `pd.concat`, `pd.merge_asof`, `pd.cut`, `pd.qcut`,
   `pd.pivot_table`, `pd.isna`, `pd.notna`, `pd.Series`, `pd.DataFrame`)
   redirect cleanly to `parakeet.pandas` with zero hard dependency on `pandas`.
3. **Generalized `IndexScatter` & `IndexExpand`:**
   [`par.scatter_reduce(n, idx, vals, op=..., where=...)`](operators.md#scatter_reduce)
   exposes `IndexScatter`'s associative `add`, `mul`, `min`, and `max` ops with
   an optional validity `where` guard, and sibling fusion merges multiple
   `groupby` aggregations into **one single-pass `IndexScatter`**. Meanwhile,
   `RaggedArray[bool_mask]` and `RaggedArray[int_indices]` lower to two-pass
   parallel [`IndexExpand`](primitives.md#expand), and a single order-preserving
   8-byte prefix sort + exact tie-break on `RaggedArray[uint8]` unlocks string
   keys across `groupby`, `merge`, `unique`, `value_counts`, `sort_values`, and
   `drop_duplicates`.
4. **Zero-dependency Arrow PyCapsule & naive timestamp boundary (`arrow.py`, `signature.py`):**
   real `pandas.DataFrame` / `pandas.Series` (pandas 2.x and 3+) and any
   Arrow-compatible object (`__arrow_c_array__` / `__arrow_c_stream__`: PyArrow,
   Polars, DuckDB, nanoarrow) cross `@par.jit` automatically, including naive
   Arrow timestamps/dates (`tsn:` zero-copy `int64` nanoseconds, `tsu:`,
   `tsm:`, `tss:`, `tdD`, `tdm`).
5. **Pure integer calendar math (`.dt`):** `DatetimeAccessor` extracts
   `year`, `month`, `day`, `dayofweek`, `dayofyear`, `quarter`, `hour`,
   `minute`, `second`, `nanosecond`, and `is_leap_year` directly from `int64`
   epoch nanoseconds using Howard Hinnant's civil-from-days integer formulas.

---

## 1. NumPy (`parakeet.numpy`)

Use either `import numpy as np` or `import parakeet.numpy as pnp` inside
`@par.jit`; both invoke the exact same compiled handlers. See
[Supported functions](supported.md) for the auto-generated full function list,
or inspect live at runtime via `par.numpy.api_info()`, `par.numpy.supported()`,
`par.numpy.unsupported_kwargs()`, and `par.numpy.unsupported_submodules()`.

| Supported in `parakeet.numpy` | Not supported (with alternatives) |
|---|---|
| 76 ufuncs (plus Array API aliases `acos`, `asin`, `atan`, `pow`, `bitwise_invert`, ...) with NumPy 2 (NEP 50) broadcasting & promotion | Ufunc kwargs `out=`, `where=`, `casting=`, `subok=` (use `np.where` or slice assignment) |
| 119+ core array functions (`sum`, `mean`, `argmin`, `argsort`, `bincount`, `einsum`, `unique` incl. `return_inverse=True`, `searchsorted`, `np.{add,multiply,minimum,maximum}.at`, `concat`, `cumulative_sum`, `matrix_transpose`, ...) | Non-default `order=`, `like=`, non-scalar `initial=`; AD on non-`add` `.at()` |
| Cross-version kwargs: `reshape(shape=/newshape=)`, `clip(min=/max=)`, `std/var(correction=/ddof=)`, compatible no-op `device=`/`copy=`/`like=` | Non-CPU `device=`, `copy=True` forcing extra allocation, non-`None` `mean=` on `std`/`var` |
| `np.linalg`: `cholesky`, `det`, `eigh`, `eigvalsh`, `inv`, `lstsq`, `norm`, `pinv`, `qr`, `solve`, `svd` (2D & batched 3D) | Non-symmetric `eig`/`eigvals`; 4D+ `linalg` (wrap with `par.map`) |
| `np.random`: parallel `rand`, `randn`, `uniform`, `normal`, `randint`, `permutation`, `shuffle`, `seed` | `np.random.Generator` methods (`rng.normal`, etc.) inside `@par.jit` |
| `complex64` / `complex128` unboxed `(re, im)` views | `numpy.fft` (see `examples/fft.py`), `numpy.ma` (use `par.MaskedArray`), `numpy.polynomial`, `numpy.char` (use `RaggedArray[uint8]` + `par.Alphabet`), `datetime64` / `timedelta64` |

---

## 2. SciPy (`parakeet.scipy`)

`parakeet.scipy` works with **zero SciPy installation** (and lazily registers
matching real `scipy.*` callables only if your code imports `scipy`, adding
zero import overhead to `import parakeet`). Inspect live via
`par.scipy.api_info()`, `par.scipy.supported()`, and
`par.scipy.unsupported_submodules()`.

```python
import numpy as np
import parakeet as par
import parakeet.scipy as psp


@par.jit
def nearest_and_filter(q, r, x):
  # cdist fuses with argmin into a tiled pairwise fold (zero M x N matrix)
  nn = np.argmin(psp.spatial.distance.cdist(q, r, metric="sqeuclidean"), axis=1)
  # 1st-order IIR triggers chunkwise parallel affine scan across CPU cores
  ema = psp.signal.lfilter(np.array([0.2], np.float32), np.array([1.0, -0.8], np.float32), x)
  return nn, psp.special.expit(ema)
```

| Supported in `parakeet.scipy` | Not supported (with alternatives) |
|---|---|
| `special`: `erf`, `erfc`, `gamma`, `gammaln`, `expit`, `logit`, `logsumexp`, `softmax`, `ndtr`, `xlogy` (`float32` preserved) | Bessel/hypergeometric/beta functions (`jv`, `betainc`, etc.) |
| `linalg`: `cholesky(a, lower=False)`, `det`, `eigh`, `eigvalsh`, `inv`, `lstsq`, `norm`, `pinv`, `qr`, `solve`, `svd` | `lu`, `schur`, `expm`, `solve_triangular`, banded solvers |
| `spatial.distance`: `cdist`, `pdist` (`euclidean`, `sqeuclidean`, `cityblock`, `cosine`) | `KDTree`, `Delaunay`, `ConvexHull`, Mahalanobis/Minkowski metrics |
| `signal`: `lfilter` (general IIR/FIR; float promotion on integer inputs; 1st-order triggers chunkwise parallel scan) | `scipy.optimize`, `integrate`, `interpolate`, `sparse` (use `RaggedArray`), `stats`, `fft`, `ndimage`, `cluster` |

---

## 3. Apache Arrow (`parakeet.arrow`)

`parakeet.arrow` implements the Arrow C Data Interface (`ArrowSchema`,
`ArrowArray`, `ArrowArrayStream`) and PyCapsule protocol (`__arrow_c_array__`,
`__arrow_c_stream__`) directly in Python `ctypes` + NumPy. Zero-copy
ownership is tracked via `private_data` tokens and `release` callbacks.

```python
import parakeet as par


# Any Arrow-compatible object (PyArrow, Polars, DuckDB) crosses @par.jit directly:
@par.jit
def revenue(tbl):
  kept = tbl[tbl["qty"] >= 2.0]
  return (kept["price"] * kept["qty"]).sum()


# Parakeet RaggedArray, MaskedArray, and Table also export zero-copy via
# __arrow_c_array__ / __arrow_c_stream__:
#   pyarrow.table(my_parakeet_table)
#   pandas.DataFrame.from_arrow(my_parakeet_table)
```

| Supported in `parakeet.arrow` | Not supported |
|---|---|
| Primitives: `b` (`bool`), `c`/`C` (`int8`/`uint8`), `s`/`S`, `i`/`I`, `l`/`L`, `e` (`float16`), `f` (`float32`), `g` (`float64`) | `d:p,s[,w]` (`Decimal128`/`Decimal256`) |
| Naive temporal types: `tsn:` (zero-copy `int64` ns), `tsu:`, `tsm:`, `tss:`, `tdD`, `tdm` -> `int64` nanoseconds | `ts*:<tz>` / `tt*` / `ti*` timezone-aware timestamps, times, and intervals |
| Validity bitmaps (LSB-packed) -> `MaskedArray(data, valid)` | `vu`/`vz` (`Utf8View` / `BinaryView`) |
| `z`/`Z` (`Binary`/`LargeBinary`) & `u`/`U` (`Utf8`/`LargeUtf8`) -> `RaggedArray[uint8]` | `+w:n` (`FixedSizeList`), `+m` (`Map`), `+ud`/`+us` (Unions), `+r` (Run-End Encoded) |
| `+l`/`+L` (`List`/`LargeList`) -> `RaggedArray` | Dictionary-encoded arrays (decode to dense codes first) |
| `+s` (`Struct`/`RecordBatch`) & `ArrowArrayStream` (multi-batch concat) -> `Table` | Nullable top-level Structs |

Inspect live via `par.arrow.api_info()`, `par.arrow.supported()`, and
`par.arrow.unsupported()`.

---

## 4. pandas (`parakeet.pandas`)

`parakeet.pandas` provides a thin columnar `Series` / `DataFrame` / `GroupBy` /
`SeriesGroupBy` / `PivotTable` / `Rolling` / `Expanding` / `EWM` /
`StringAccessor` / `DatetimeAccessor` layer over `parakeet.arrow.Table`,
`MaskedArray`, and `RaggedArray`. Real `pandas.DataFrame` and `pandas.Series`
objects and top-level `pd.*` functions (`pd.merge`, `pd.concat`, `pd.cut`,
`pd.qcut`, `pd.merge_asof`, `pd.pivot_table`, `pd.isna`, `pd.notna`) compile
directly inside `@par.jit` (see also [`examples/pandas_workflows.py`](https://github.com/iskandr/parakeet/blob/master/examples/pandas_workflows.py)
and the [Porting code to Parakeet](porting.md#porting-pandas-code) guide).

### Example 1: Sales analytics with string-key joins, groupby, and pivot tables

```python
import numpy as np
import pandas as pd
import parakeet as par


@par.jit
def sales_report(orders, rates):
  # Attribute column access, functional df["col"] = expr, callable assign, NumPy ufuncs on Series
  orders["rev"] = orders.price * orders.qty
  orders = orders.assign(log_rev=lambda d: np.log(d.rev)).pipe(lambda d: d[d.price >= 15.0])

  # String-key merge, string-key groupby with [len, min, max], and dense pivot_table
  joined = pd.merge(orders, rates, on="country", how="inner")
  joined["usd_rev"] = joined.rev * joined.fx_rate
  by_country = joined.groupby("country").usd_rev.agg([len, min, max])
  piv = pd.pivot_table(joined, values="usd_rev", index="country", columns="dept", aggfunc="sum")
  return by_country, piv
```

### Example 2: Time series, missing-value interpolation, and `.dt` calendar math

```python
@par.jit
def timeseries_features(ts_df):
  clean = ts_df.val.interpolate()
  ema = clean.ewm(span=7).mean()       # lowers to chunkwise parallel affine IndexScan
  roll = clean.rolling(5).mean()       # fused rolling window
  is_weekend = ts_df.ts.dt.dayofweek >= 5
  return clean, ema, roll, ts_df.ts.dt.month, is_weekend
```

### Example 3: Cleaning, row/column `apply`, `describe`, `corr`, and `cut`

```python
@par.jit
def summarize_and_bin(df):
  col_ranges = df[["price", "qty"]].apply(lambda c: c.max() - c.min(), axis=0)
  row_totals = df.apply(lambda r: r["price"] * r["qty"], axis=1)
  desc = df[["price", "qty"]].describe()
  corr = df[["price", "qty"]].corr()
  bins = pd.cut(df.price, bins=5)
  return col_ranges, row_totals, desc, corr, bins
```

| Supported in `parakeet.pandas` | Boundary / alternative |
|---|---|
| `Series`: arithmetic/comparisons with null propagation, all NumPy ufuncs & `np.where` via `__array__`, `abs`/`clip`/`between`/`where`/`mask`/`replace`/`round`/`astype`/`map`/`apply`, `isna`/`isnull`/`notna`/`notnull`/`fillna`/`ffill`/`bfill`/`interpolate`/`dropna`, reductions & order stats (`sum`/`mean`/`min`/`max`/`count`/`std`/`var`/`any`/`all`/`idxmin`/`idxmax`/`median`/`quantile`/`corr`), `cumsum`/`cumprod`/`cummax`/`cummin`, `reset_index` | `Index` / `MultiIndex` automatic label alignment (tables are positional `0..N-1`; join explicitly with `pd.merge`) |
| `Series` windows, strings, dates & ranking: `shift`, `diff`, `pct_change`, `isin`, `sort_values`, `argsort`, `rank`, `nlargest`/`nsmallest`, `unique`/`nunique`/`value_counts` (numeric & string), `cut(x, bins)` (int or edges), `qcut(x, q)`, `expanding()`, `rolling(w)`, `ewm(alpha\|span\|halflife\|com)`, `str.{len,startswith,endswith,contains,lower,upper}`, `dt.{year,month,day,dayofweek,weekday,dayofyear,quarter,hour,minute,second,nanosecond,is_leap_year}` | `inplace=True` mutations (use Copy-on-Write return semantics); regex in `str.contains`; timezone-aware timestamps / `Period` / `Timedelta` |
| `DataFrame`: `df["col"]`, `df.col`, `df[["a", "b"]]`, `df[mask]`, `df["new"] = expr` (local functional rebinding), `df.loc[...]`, `df.iloc[...]`, `shape`, `copy`, `head`/`tail`, `select`, `assign(k=val_or_fn)`, `pipe`, `apply(axis=0\|1)`, `describe`, `corr`, `reset_index`, `drop`, `drop_duplicates` (numeric & string), `rename`, `dropna`, `fillna`, `sort_values` (numeric & string), `nlargest`/`nsmallest`, `len(df)`, `"col" in df`, `iter(df)` | Arbitrary mixed `object` columns; dynamic runtime `df.query(...)` / `df.eval(...)` string DSLs (write standard boolean masks) |
| `GroupBy` & `SeriesGroupBy`: single-key & multi-key `df.groupby(..., n_groups=None, as_index=True)` on numeric or string keys, attribute access `gb.col`, `.sum()`/`.mean()`/`.min()`/`.max()`/`.prod()`/`.count()`/`.size()`/`.var()`/`.std()`/`.first()`/`.last()`/`.nunique()`/`.agg(...)` (incl. `[len, min, max]`), `.transform()`, `.apply(fn)`, `pivot_table` | Static text categories produce named columns. Dynamic categories yield a dense `PivotTable(index, columns, values)` with a `to_pandas` export |
| Joins & concat: `df.merge` / `pd.merge(left, right, on=..., how="left"\|"inner")` (numeric or string keys), `pd.merge_asof`, `df.join_lookup(key_col, FrozenHashTable)`, `pd.concat(objs)` | Many-to-many join expansion |
| Interop: direct `pd.DataFrame` / `pd.Series` args and `pd.*` module calls in `@par.jit`, `from_pandas()`, `to_pandas()` | Custom Python UDFs inside `rolling` / `expanding` |

Inspect live via `par.pandas.api_info()`, `par.pandas.supported()`, and
`par.pandas.unsupported()`.

---

**See also:** [Porting code to Parakeet](porting.md) · [Supported functions](supported.md) · [Tabular / pandas benchmarks](release-benchmarks.md#tabular-pandas-and-idiomatic-python-styles) · [Python subset, types & OOP](language.md)

### Dictionary columns

Native pandas inputs retain their row labels. Columns from the same default range can compile directly to positional arithmetic. Independent default ranges align over their union, including length-one operands. Filtering carries the selected original labels. Non-null numeric, string and matching multi-level indexes support outer alignment. For functional column updates, return the frame from the compiled function. Call `parakeet.pandas.update_inplace(original, result)` outside compiled code to apply the returned columns to a native frame with an identical index and unique columns.

An Arrow dictionary array or a pandas Categorical enters a compiled function as an integer code buffer, its dictionary and an optional validity mask. Comparisons such as `column == "silver"` match the label in its dictionary. Missing rows compare unequal. UTF-8, binary and fixed-width numeric labels round trip through Arrow. Ordered chunks must agree on their dictionaries. Unordered chunks with different dictionaries are remapped on import.

For a small fixed UTF-8 dictionary, calling `column.static_strings()` on the imported column makes the ordered labels part of the compilation key. The dynamic form passes dictionary contents at runtime and can reuse code when labels change.

### PyTorch inference

A function that accepts dense PyTorch tensors can use `@par.jit` directly. CPU inputs retain NumPy-compatible strides and storage. CUDA inputs on the active device use DLPack and run on the current PyTorch stream. Tensor operations return PyTorch tensors. Pure shape and view operations retain shared input storage when the output is representable by PyTorch.

The adapter covers same-dtype arithmetic, matrix multiplication, transpose and reshape, reductions, common floating-point functions, linear projections, embeddings, softmax and layer normalization. Supported input dtypes include float16, bfloat16 (with `ml_dtypes`), float32, float64, bool, uint8 and signed integers through int64. Mixed tensor arithmetic, lazy conjugate tensors and sparse layouts require explicit conversion. Use detached parameters or `torch.no_grad()` for this inference boundary.

[PyTorch DLPack interoperability](https://docs.pytorch.org/docs/stable/dlpack.html)

### PyTorch autograd

Pass a native PyTorch module to `par.jit(model)` to compile its Python forward and differentiate on PyTorch’s active stream. The compiled callable takes the current parameter and buffer tensors on every invocation. Tied parameters accumulate their gradients in the original PyTorch parameter, including when it occurs more than once in a `ModuleList`. The two-block nanoGPT comparison uses the same module under eager PyTorch, `torch.compile` and Parakeet.

```python
model = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.Tanh(), torch.nn.Linear(12, 1))
predict = par.jit(model)
loss = predict(torch.randn(16, 8)).square().mean()
loss.backward()
```

The module adapter supports tensor arguments, registered children, and scalar configuration fields. Forward hooks, stochastic dropout and in-place parameter updates raise an error. PyTorch optimizers can update the original module after backward.

Decorate a pure array function with `@par.torch_op` to use it inside a PyTorch model. The body uses Parakeet or NumPy operations. PyTorch controls the outer loss and optimizer. Parakeet compiles the forward function and its vector-Jacobian product. Integer index tensors can accompany differentiable inputs.

```python
@par.torch_op
def weighted_gate(x, row_ids, weight):
    return np.tanh(x[row_ids] * weight)

loss = weighted_gate(x, row_ids, weight).sum()
loss.backward()
```

The bridge takes positional tensors on one CPU or CUDA device and returns a tensor or a flat tuple of tensors. It implements first-order gradients. Under autocast, half and bfloat16 arguments compute in float32. The CUDA path exchanges storage on PyTorch’s active stream. `par.from_dlpack(x)` borrows a CPU NumPy view or a CUDA DeviceArray. CUDA DeviceArray instances implement both DLPack export methods.

### xarray

A compiled function can accept eager xarray DataArray and Dataset objects. Dimension names and variable schemas specialize the function. Numerical payloads and coordinate buffers stay runtime inputs. Operations include named broadcasting, transpose, reductions, integer or slice `isel`, monotonic numeric `sel`, differences, shifts, and single-axis rolling and coarsened statistics. Reductions retain unconsumed coordinates. Reverse-mode derivatives preserve coordinates and differentiate data fields.

Shared labeled axes must have equal lengths and matching numeric coordinates. Align unequal indexes in xarray before calling the compiled function. The adapter accepts numeric dimension or scalar coordinates, scalar attributes, and NumPy or CUDA data. Coordinate-based selection requires an increasing index. Use `xarray.apply_ufunc` per chunk for Dask arrays.
