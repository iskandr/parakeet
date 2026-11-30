# Library wrappers & Arrow / pandas interop

Parakeet does **not** build giant per-library compiler sidecars. Instead, four
thin, explicit wrapper modules (`parakeet.numpy`, `parakeet.scipy`,
`parakeet.arrow`, and `parakeet.pandas`) reimplement supported subsets of each
ecosystem API using Parakeet's general compile-time records and
[six core `Index*` primitives](primitives.md#why-this-set).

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
| **pandas** (`pandas`) | `parakeet.pandas` (`Series`, `DataFrame`, `GroupBy`, `SeriesGroupBy`, `Rolling`, `Expanding`, `EWM`, `StringAccessor`, `merge_asof`, `cut`, `concat`, `from_pandas`, `to_pandas`) | [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/pandas.py) over `parakeet.arrow` + `par.scatter_reduce` + `FrozenHashTable` | `IndexMap`, `IndexReduce(where=)`, `IndexScan` (`ewm.mean`), `IndexFilter`, `IndexExpand` (ragged/string cols), fused multi-channel `IndexScatter` |

---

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
     `hasattr(ext, "_mask")`, `hasattr(pd.DataFrame, "from_arrow")`) rather than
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

Three small, completely general compiler capabilities let columnar and
nullable-array code compile natively without any pandas-specific IR:

1. **Generic record operators & compile-time containers (`elab.py`):** any
   `@dataclass` or `__parakeet_record__` class can overload Python arithmetic,
   comparisons, unary ops, `len()`, `abs()`, `[]`, `in`, and `iter()`, and build
   compile-time dicts, sets, and f-strings (`{**d, k: v}`,
   `{f"{k}_z": ... for k in cols}`). `MaskedArray`, `Table`, `Series`,
   `DataFrame`, `GroupBy`, `SeriesGroupBy`, `Rolling`, `Expanding`, `EWM`, and
   `StringAccessor` are plain Python records that dissolve completely during
   [elaboration](internals.md#2-elaboration).
2. **Generalized `IndexScatter` & `IndexExpand`:**
   [`par.scatter_reduce(n, idx, vals, op=..., where=...)`](operators.md#scatter_reduce)
   exposes `IndexScatter`'s associative `add`, `mul`, `min`, and `max` ops with
   an optional validity `where` guard, and sibling fusion merges multiple
   `groupby` aggregations into **one single-pass `IndexScatter`**. Meanwhile,
   `RaggedArray[bool_mask]` and `RaggedArray[int_indices]` lower to two-pass
   parallel [`IndexExpand`](primitives.md#expand) so tables with string columns
   filter and sort natively inside `@par.jit`.
3. **Zero-dependency Arrow PyCapsule & pandas boundary (`signature.py`):**
   real `pandas.DataFrame` / `pandas.Series` (pandas 2.x and 3+) and any
   Arrow-compatible object (`__arrow_c_array__` / `__arrow_c_stream__`: PyArrow,
   Polars, DuckDB, nanoarrow) cross the `@par.jit` boundary automatically with
   zero hard dependency on `pyarrow` or `pandas`.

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
| Primitives: `b` (`bool`), `c`/`C` (`int8`/`uint8`), `s`/`S`, `i`/`I`, `l`/`L`, `e` (`float16->float32`), `f` (`float32`), `g` (`float64`) | `d:p,s[,w]` (`Decimal128`/`Decimal256`) |
| Validity bitmaps (LSB-packed) -> `MaskedArray(data, valid)` | `td*`/`tt*`/`ts*`/`ti*` calendar & timezone-aware temporal types |
| `z`/`Z` (`Binary`/`LargeBinary`) & `u`/`U` (`Utf8`/`LargeUtf8`) -> `RaggedArray[uint8]` | `vu`/`vz` (`Utf8View` / `BinaryView`) |
| `+l`/`+L` (`List`/`LargeList`) -> `RaggedArray` | `+w:n` (`FixedSizeList`), `+m` (`Map`), `+ud`/`+us` (Unions), `+r` (Run-End Encoded) |
| `+s` (`Struct`/`RecordBatch`) & `ArrowArrayStream` (multi-batch concat) -> `Table` | Dictionary-encoded arrays (decode to dense codes first); nullable top-level Structs |

Inspect live via `par.arrow.api_info()`, `par.arrow.supported()`, and
`par.arrow.unsupported()`.

---

## 4. pandas (`parakeet.pandas`)

`parakeet.pandas` provides a thin columnar `Series` / `DataFrame` / `GroupBy` /
`SeriesGroupBy` / `Rolling` / `Expanding` / `EWM` / `StringAccessor` layer over
`parakeet.arrow.Table`, `MaskedArray`, and `RaggedArray`. Real
`pandas.DataFrame` and `pandas.Series` objects can be passed directly into
`@par.jit` (on both pandas 2.x and pandas 3+), where every operation compiles
onto `IndexMap`, `IndexReduce(where=)`, `IndexScan`, `IndexFilter`,
`IndexExpand`, and fused `IndexScatter`:

```python
import parakeet as par
import parakeet.pandas as ppd


@par.jit
def dept_report(df, bonuses):
  active = df[df["active"]]
  merged = active.merge(bonuses, on="dept", how="left")
  summary = merged.groupby("dept")["salary"].agg(["sum", "mean", "std", "count"])
  centered = merged["salary"] - merged.groupby("dept")["salary"].transform("mean")
  return summary.sort_values("mean", ascending=False), centered
```

| Supported in `parakeet.pandas` | Not supported (with alternatives) |
|---|---|
| `Series`: arithmetic/comparisons (`+`, `-`, `*`, `/`, `//`, `%`, `**`, `&`, `|`, `~`, comparisons) with null propagation, `abs`/`clip`/`between`/`where`/`mask`/`round`/`astype`/`map`/`apply`, `isna`/`notna`/`fillna`/`ffill`/`bfill`/`dropna`, reductions & order stats (`sum`/`mean`/`min`/`max`/`count`/`std`/`var`/`any`/`all`/`idxmin`/`idxmax`/`median`/`quantile`), `cumsum`/`cumprod`/`cummax`/`cummin` | `Index` / `MultiIndex` automatic label alignment (tables are positional `0..N-1`) |
| `Series` windows, strings & ranking: `shift`, `diff`, `pct_change`, `isin`, `sort_values`, `argsort`, `rank(method="average"|"min"|"max"|"first")`, `nlargest`/`nsmallest`, `unique`/`nunique`/`value_counts`, `cut(x, bins)`, `expanding().{sum,mean,min,max}`, `rolling(w).{sum,mean,min,max,var,std}`, `ewm(alpha|span|halflife|com).{mean,var,std}` (`mean` lowers to parallel affine scan; `var`/`std` are compiled sequential scans), `str.{len,startswith,endswith,contains,lower,upper}` | `inplace=True` mutations (immutable Copy-on-Write semantics matching pandas 3.0); regex in `str.contains` |
| `DataFrame`: `ppd.DataFrame({...})` (both Python and in-JIT), `df["col"]`, `df[["a", "b"]]`, `df[mask]` (including string/`RaggedArray` columns), `df.loc[...]`, `df.iloc[...]`, `shape`, `copy`, `head`/`tail`, `select`, `assign`, `drop`, `drop_duplicates`, `rename`, `dropna`, `fillna`, `sort_values`, `nlargest`/`nsmallest`, `len(df)`, `"col" in df`, `iter(df)` | Arbitrary Python `object` columns (UTF-8 strings are supported via `RaggedArray[uint8]`) |
| `GroupBy` & `SeriesGroupBy`: single-key `df.groupby(key_col, n_groups=None)`, multi-key `df.groupby(["k1", "k2"])`, and `df.groupby(...)["col"]` with `.sum()`/`.mean()`/`.min()`/`.max()`/`.prod()`/`.count()`/`.var()`/`.std()`/`.agg()`/`.transform()` (fuses sibling scatters) | Dynamic-cardinality string groupby (encode string keys to integer IDs first) |
| Joins & concat: `df.merge(right, on=..., how="left"|"inner")`, `merge_asof(left, right, on=..., direction="backward"|"forward"|"nearest")`, `df.join_lookup(key_col, FrozenHashTable, default=0)`, `parakeet.pandas.concat(objs)` | Many-to-many join expansion; timezone-aware `DatetimeIndex` / `PeriodIndex` / `Timedelta` |
| Interop: direct `pd.DataFrame` / `pd.Series` arguments in `@par.jit`, `from_pandas()`, `to_pandas()` (Arrow on pandas 3+, nullable `ExtensionArray`/string/NumPy adapter on pandas 2.x) | `pivot` / `pivot_table` / `melt` / `stack`, custom Python UDFs in `rolling`/`apply(axis=1)` |

Inspect live via `par.pandas.api_info()`, `par.pandas.supported()`, and
`par.pandas.unsupported()`.

---

**See also:** [Supported functions](supported.md) · [Tabular / pandas benchmarks](release-benchmarks.md#tabular-pandas-and-idiomatic-python-styles) · [Python subset, types & OOP](language.md)
