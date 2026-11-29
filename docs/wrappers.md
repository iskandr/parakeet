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
| **NumPy** (`numpy`) | `parakeet.numpy` (`linalg`, `random`), also intercepted automatically on `import numpy as np` | [`parakeet/numpy.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/numpy.py) + `parakeet/lib/{numpy_lib,linalg_lib,random_lib,complex_lib}.py` | `IndexMap`, `IndexReduce`, `IndexScan`, `IndexFilter`, `IndexScatter`, `IndexTile` |
| **SciPy** (`scipy`) | `parakeet.scipy` (`special`, `linalg`, `spatial.distance`, `signal`), also auto-registered on `import scipy` when installed | [`parakeet/scipy.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/scipy.py) (pure compiled Python + `np.linalg`) | `IndexMap`, `IndexReduce`, `IndexScan` (chunkwise `lfilter`), `IndexTile` (`cdist`) |
| **Apache Arrow** | `parakeet.arrow` (zero-dependency `ctypes` + PyCapsule C Data Interface) | [`parakeet/arrow.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/arrow.py) + [`RaggedArray`](primitives.md#expand) | Zero-copy `ndarray`, `RaggedArray`, `MaskedArray` (`IndexMap` / `IndexReduce(where=)` / `IndexFilter`), `Table` |
| **pandas** (`pandas`) | `parakeet.pandas` (`Series`, `DataFrame`, `GroupBy`, `from_pandas`, `to_pandas`) | [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/pandas.py) over `parakeet.arrow` + `par.scatter_reduce` + `FrozenHashTable` | `IndexMap`, `IndexReduce(where=)`, `IndexFilter`, fused multi-channel `IndexScatter` |

---

## How Arrow & pandas avoid a compiler sidecar

Three small, completely general compiler capabilities let columnar and
nullable-array code compile natively without any pandas-specific IR:

1. **Generic record operators & compile-time dicts (`elab.py`):** any
   `@dataclass` or `__parakeet_record__` class can overload Python arithmetic,
   comparisons, unary ops, `len()`, `abs()`, and `[]`, and build fixed
   string-key dicts via `{**d, k: v}` and `{k: f(v) for k, v in d.items()}`.
   `MaskedArray`, `Table`, `Series`, `DataFrame`, and `GroupBy` are plain
   Python records that dissolve completely during
   [elaboration](internals.md#2-elaboration).
2. **Generalized `par.scatter_reduce` + sibling fusion (`IndexScatter`):**
   [`par.scatter_reduce(n, idx, vals, op=..., where=...)`](operators.md#scatter_reduce)
   exposes `IndexScatter`'s associative `add`, `mul`, `min`, and `max` ops with
   an optional validity `where` guard, and sibling fusion merges multiple
   `groupby` aggregations (`sum`, `mean`, `min`, `max`, `prod`, `count`) over
   the same keys into **one single-pass `IndexScatter`**.
3. **Zero-dependency Arrow PyCapsule protocol (`signature.py` + `parakeet.arrow`):**
   any object implementing `__arrow_c_array__` or `__arrow_c_stream__`
   (PyArrow, pandas 3+, Polars, DuckDB, nanoarrow) crosses the `@par.jit`
   boundary automatically with zero copy and zero hard dependency on `pyarrow`
   or `pandas`.

---

## 1. NumPy (`parakeet.numpy`)

Use either `import numpy as np` or `import parakeet.numpy as pnp` inside
`@par.jit`; both invoke the exact same compiled handlers. See
[Supported functions](supported.md) for the auto-generated full function list,
or inspect live at runtime via `par.numpy.supported()`,
`par.numpy.unsupported_kwargs()`, and `par.numpy.unsupported_submodules()`.

| Supported in `parakeet.numpy` | Not supported (with alternatives) |
|---|---|
| 76 ufuncs with NumPy 2 (NEP 50) broadcasting & promotion | Ufunc kwargs `out=`, `where=`, `casting=`, `subok=` (use `np.where` or slice assignment) |
| 116 core array functions (`sum`, `mean`, `argmin`, `argsort`, `bincount`, `einsum`, `unique`, `searchsorted`, `np.{add,multiply,minimum,maximum}.at`, …) | Layout/dispatch kwargs `order=`, `like=`, non-scalar `initial=`; AD on non-`add` `.at()` |
| `np.linalg`: `cholesky`, `det`, `eigh`, `eigvalsh`, `inv`, `lstsq`, `norm`, `pinv`, `qr`, `solve`, `svd` (2D & batched 3D) | Non-symmetric `eig`/`eigvals`; 4D+ `linalg` (wrap with `par.map`) |
| `np.random`: parallel `rand`, `randn`, `uniform`, `normal`, `randint`, `permutation`, `shuffle`, `seed` | `np.random.Generator` methods (`rng.normal`, etc.) inside `@par.jit` |
| `complex64` / `complex128` unboxed `(re, im)` views | `numpy.fft` (see `examples/fft.py`), `numpy.ma` (use `par.MaskedArray`), `numpy.polynomial`, `numpy.char` (use `RaggedArray[uint8]` + `par.Alphabet`), `datetime64` / `timedelta64` |

---

## 2. SciPy (`parakeet.scipy`)

`parakeet.scipy` works with **zero SciPy installation** (and also registers
matching real `scipy.*` callables automatically when SciPy is installed).
Inspect live via `par.scipy.supported()` and `par.scipy.unsupported_submodules()`.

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
| `special`: `erf`, `erfc`, `gamma`, `gammaln`, `expit`, `logit`, `logsumexp`, `softmax`, `ndtr`, `xlogy` | Bessel/hypergeometric/beta functions (`jv`, `betainc`, etc.) |
| `linalg`: `cholesky(a, lower=False)`, `det`, `eigh`, `eigvalsh`, `inv`, `lstsq`, `norm`, `pinv`, `qr`, `solve`, `svd` | `lu`, `schur`, `expm`, `solve_triangular`, banded solvers |
| `spatial.distance`: `cdist`, `pdist` (`euclidean`, `sqeuclidean`, `cityblock`, `cosine`) | `KDTree`, `Delaunay`, `ConvexHull`, Mahalanobis/Minkowski metrics |
| `signal`: `lfilter` (general IIR/FIR; 1st-order triggers chunkwise parallel scan) | `scipy.optimize`, `integrate`, `interpolate`, `sparse` (use `RaggedArray`), `stats`, `fft`, `ndimage`, `cluster` |

---

## 3. Apache Arrow (`parakeet.arrow`)

`parakeet.arrow` implements the Arrow C Data Interface (`ArrowSchema`,
`ArrowArray`, `ArrowArrayStream`) and PyCapsule protocol (`__arrow_c_array__`,
`__arrow_c_stream__`) directly in Python `ctypes` + NumPy. Zero-copy
ownership is tracked via `private_data` tokens and `release` callbacks.

```python
import parakeet as par
import parakeet.arrow as pa_pk


# Any Arrow-compatible object (PyArrow, pandas 3+, Polars, DuckDB) crosses @par.jit directly:
@par.jit
def revenue(tbl):
  kept = tbl[tbl["qty"] >= 2.0]
  return (kept["price"] * kept["qty"]).sum()


# Parakeet RaggedArray, MaskedArray, and Table also export zero-copy via __arrow_c_array__ / __arrow_c_stream__:
# pyarrow.table(my_parakeet_table)  or  pandas.DataFrame.from_arrow(my_parakeet_table)
```

| Supported in `parakeet.arrow` | Not supported |
|---|---|
| Primitives: `b` (`bool`), `c`/`C` (`int8`/`uint8`), `s`/`S`, `i`/`I`, `l`/`L`, `e` (`float16→float32`), `f` (`float32`), `g` (`float64`) | `d:p,s[,w]` (`Decimal128`/`Decimal256`) |
| Validity bitmaps (LSB-packed) → `MaskedArray(data, valid)` | `td*`/`tt*`/`ts*`/`ti*` calendar & timezone-aware temporal types |
| `z`/`Z` (`Binary`/`LargeBinary`) & `u`/`U` (`Utf8`/`LargeUtf8`) → `RaggedArray[uint8]` | `vu`/`vz` (`Utf8View` / `BinaryView`) |
| `+l`/`+L` (`List`/`LargeList`) → `RaggedArray` | `+w:n` (`FixedSizeList`), `+m` (`Map`), `+ud`/`+us` (Unions), `+r` (Run-End Encoded) |
| `+s` (`Struct`/`RecordBatch`) & `ArrowArrayStream` (multi-batch concat) → `Table` | Dictionary-encoded arrays (decode to dense codes first) |

Inspect live via `par.arrow.supported()` and `par.arrow.unsupported()`.

---

## 4. pandas (`parakeet.pandas`)

`parakeet.pandas` provides a thin columnar `Series` / `DataFrame` / `GroupBy`
layer over `parakeet.arrow.Table` and `MaskedArray`, where every operation compiles
directly to `IndexMap`, `IndexReduce(where=)`, `IndexFilter`, fused
`IndexScatter`, and `FrozenHashTable`:

```python
import numpy as np
import parakeet as par
import parakeet.pandas as ppd


@par.jit
def dept_summary(df, bonus_index):
  active = df[df["active"]]
  enriched = active.assign(comp=active["salary"] + active.join_lookup("dept", bonus_index, default=0.0))
  gb = enriched.groupby("dept", 3)
  # All 4 groupby aggregations fuse into ONE single-pass IndexScatter!
  return gb.sum("comp"), gb.mean("comp"), gb.max("comp"), gb.count("comp")
```

| Supported in `parakeet.pandas` | Not supported (with alternatives) |
|---|---|
| `Series`: arithmetic/comparisons with null propagation, `isna`/`notna`/`fillna`/`dropna`, `sum`/`mean`/`min`/`max`/`count`/`std`/`var`/`cumsum` | `Index` / `MultiIndex` automatic label alignment (tables are positional `0..N-1`) |
| `DataFrame`: `df["col"]`, `df[mask]` (numeric / `MaskedArray` columns inside `@par.jit`; `RaggedArray` columns in Python), `select(*cols)`, `assign(**cols)`, `len(df)` | Arbitrary Python `object` columns; boolean-mask filtering `RaggedArray` columns inside `@par.jit` |
| `GroupBy`: `df.groupby(key_col, n_groups).sum() / .mean() / .min() / .max() / .prod() / .count()` (fuses sibling scatters) | Dynamic-cardinality string groupby (encode keys to integer group IDs `0..K-1` first) |
| Hash joins: `df.join_lookup(key_col, FrozenHashTable, default=...)` | Timezone-aware `DatetimeIndex` / `PeriodIndex` / `Timedelta` |
| Interop: `from_pandas()` / `to_pandas()` (zero-copy Arrow on pandas 3+, NumPy fallback on pandas 2.x) | `pivot` / `pivot_table` / `melt` / `stack`, `rolling` custom Python UDFs, dynamic `apply(axis=1)` |

Inspect live via `par.pandas.supported()` and `par.pandas.unsupported()`.
