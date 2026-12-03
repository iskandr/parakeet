# Library adapters

Parakeet does not maintain separate per-library IRs or runtimes. Protocol-based
adapters lower supported subsets of pandas, Apache Arrow, SciPy, xarray, and
domain array formats onto compile-time records and the core coordinate-indexed
operators ([Core IR & tiling](primitives.md)). Each adapter activates lazily on
import, adding no startup cost when the underlying library is unused.

<figure markdown="span">
  ![Library adapters lower onto Parakeet compile-time records and core Index* primitives](assets/diag-arrow-wrappers.svg)
  <figcaption><strong>Figure 1.</strong> Library adapters lower external container types into compile-time records and the core array operators, with no library-specific IR.</figcaption>
</figure>

Each adapter publishes `API_BASELINE`, `SUPPORTED_OPERATIONS`, and
`UNSUPPORTED_OPERATIONS` (via `par.<lib>.api_info()`). CI tests interop against
both pandas 2.2 / NumPy 2.0 and pandas 3.x / NumPy 2.x.

---

## pandas (`parakeet.pandas`) {#4-pandas-parakeetpandas}

`pandas.DataFrame` and `pandas.Series` inputs cross `@par.jit` via Arrow
PyCapsules on pandas 3+ and via Arrow / ExtensionArray / NumPy adapters on
pandas 2.x. Top-level `pd.merge`, `pd.concat`, `pd.merge_asof`, `pd.cut`,
`pd.qcut`, `pd.pivot_table`, `pd.isna`, and `pd.notna` dispatch automatically
when `pandas` is imported.

```python
import numpy as np
import pandas as pd
import parakeet as par


@par.jit
def sales_pipeline(orders, rates, min_qty=2):
  kept = orders.query("qty >= @min_qty and region in ('US', 'EU') and abs(price) > 0")
  kept["rev"] = kept.price * kept.qty
  kept["log_rev"] = np.log(kept.rev)

  joined = pd.merge(kept, rates, on="region", how="inner")
  summary = joined.groupby("region")["rev"].agg(["sum", "mean", "count"])
  months = joined.ts.dt.month
  return summary, months
```

### Supported subset

* **`df.query()` and `df.eval()`:** static column expressions with `@local`
  variables, boolean `&`/`|`/`and`/`or`/`not`, chained comparisons, membership
  (`in` / `not in` against tuples, lists, or sets on numeric, string,
  `Categorical`, and nullable columns), and math calls (`abs`, `sqrt`, `exp`,
  `log`, `minimum`, `maximum`, `where`).
* **Row labels & index alignment (`RowLabels`):** columns sharing a default
  `RangeIndex` take the dense positional path; unequal ranges and non-null
  numeric, string, or matching multi-level indexes outer-align, and filtering
  preserves original labels.
* **Copy-on-Write updates & `update_inplace`:** `df["new"] = expr` rebinds
  locally inside `@par.jit` without mutating caller frames. Apply returned
  columns back onto an existing frame with `parakeet.pandas.update_inplace(orig, res)`.
* **Nullable columns & `Categorical` (`EncodedArray`):** nullable `Int64`,
  `Float64`, and `boolean` columns lower to `MaskedArray(data, valid)` with
  null-propagating arithmetic and `IndexReduce(where=)`. `Categorical` and Arrow
  dictionary arrays lower to `EncodedArray(codes, domain, valid)`, supporting
  label comparisons (`col == "silver"`), `fillna` from the dictionary, and
  `.static_strings()` specialization.
* **Fused `groupby`, joins, and windows:** single- and multi-key `groupby`
  (numeric or string) fuses multi-metric `.agg([...])` into one multi-channel
  `IndexScatter`. Also supports `.transform()`, `.apply()`, `pivot_table`
  (static columns or `PivotTable.to_pandas()`), `pd.merge`, `pd.merge_asof`,
  `df.join_lookup(..., FrozenHashTable)`, `rolling()`, `expanding()`, `ewm()`
  (parallel chunkwise `IndexScan`), `.str.{len,startswith,endswith,contains,lower,upper}`,
  and naive `.dt.*` calendar fields.

---

## Apache Arrow (`parakeet.arrow`)

Zero-dependency implementation of the Arrow C Data Interface (`__arrow_c_array__`
and `__arrow_c_stream__`) in `ctypes` and NumPy. PyArrow, Polars, DuckDB, and
nanoarrow objects cross `@par.jit` directly; `par.RaggedArray`,
`par.MaskedArray`, `par.EncodedArray`, and `par.Table` export zero-copy back to
Arrow.

| Supported Arrow types | Lowered representation |
|---|---|
| Primitives (`bool`, `int8..64`, `uint8..64`, `float16/32/64`) | Zero-copy `np.ndarray` (or `MaskedArray` when validity bitmap present) |
| Naive timestamps & dates (`tsn:`, `tsu:`, `tsm:`, `tss:`, `tdD`, `tdm`) | `int64` epoch nanoseconds (`tsn:` zero-copy) |
| `Utf8` / `LargeUtf8` / `Binary` / `LargeBinary` / `List` / `LargeList` | `RaggedArray` (`values` + CSR `offsets`) |
| Dictionary-encoded arrays (`UTF-8`, binary, fixed-width numeric) | `EncodedArray(codes, domain, valid)` |
| `Struct` / `RecordBatch` / `ArrowArrayStream` | `par.Table` |

Unsupported Arrow types (`Decimal`, timezone-aware timestamps, `Utf8View`,
`FixedSizeList`, `Map`, `Union`, `RunEndEncoded`) raise `UnsupportedError`.

---

## SciPy (`parakeet.scipy`) {#2-scipy-parakeetscipy}

`parakeet.scipy` works without SciPy installed and intercepts real `scipy.*`
calls when `scipy` is imported.

```python
import numpy as np
import parakeet as par
import parakeet.scipy as psp


@par.jit
def search_and_smooth(q, r, x):
  # cdist fuses with argmin into a tiled pairwise fold (no Q x R matrix)
  nn = np.argmin(psp.spatial.distance.cdist(q, r, metric="sqeuclidean"), axis=1)
  # 1st-order IIR lowers to a parallel chunkwise affine IndexScan
  ema = psp.signal.lfilter(np.array([0.2], np.float32), np.array([1.0, -0.8], np.float32), x)
  return nn, psp.special.expit(ema)
```

* **`special`:** `erf`, `erfc`, `gamma`, `gammaln`, `expit`, `logit`, `logsumexp`, `softmax`, `ndtr`, `xlogy`
* **`linalg`:** `cholesky(a, lower=False)`, `det`, `eigh`, `eigvalsh`, `inv`, `lstsq`, `norm`, `pinv`, `qr`, `solve`, `svd`
* **`spatial.distance`:** `cdist`, `pdist` (`euclidean`, `sqeuclidean`, `cityblock`, `cosine`)
* **`signal`:** `lfilter` (general IIR/FIR; 1st-order compiles to parallel chunkwise scan)
* **Sparse matrices (`par.from_scipy`, `par.from_anndata`):** borrow SciPy
  CSR/CSC matrices (`CompressedMatrix`) and in-memory `AnnData`
  (`AnnotatedMatrix`) for `matrix @ rhs` and `par.normalize_rows`.

---

## xarray

Eager `xarray.DataArray` and `xarray.Dataset` objects cross `@par.jit` on CPU
and CUDA: dimension names and schemas specialize while numeric payloads and
coordinates stay runtime buffers.

* Supports named broadcasting, `transpose`, reductions (`sum`, `mean`, `cumsum`,
  `argmin`, `argmax`), `isel`, monotonic `sel` (including `datetime64`
  coordinates with exact, nearest, and partial ISO ranges such as `"2025-02"`),
  `diff`, `shift`, single-axis `rolling`, multi-axis `coarsen`, and
  metadata-preserving reverse-mode AD.
* Align unequal coordinates in xarray before `@par.jit`; for Dask-backed arrays,
  invoke compiled kernels per chunk via `xarray.apply_ufunc`.

---

## Sequence, ragged, and molecular formats

Boundary adapters for ragged arrays, bioinformatics, cheminformatics, and
molecular structures:

| Library | Adapter / type | Lowering |
|---|---|---|
| Awkward Array | `par.from_awkward(arr)` | Borrows sliced numeric and record buffers through up to two ragged levels |
| RDKit | `par.from_molecules(mols)`, `par.from_fingerprint(fp)` | Packs molecular graphs (`MolGraph`) and bit fingerprints (`BitPackedArray`) for Tanimoto and message passing |
| ASE & Biotite | `par.from_atoms(atoms)`, `par.from_biotite_sequence(seq)`, `par.from_sequence_alignment(aln)` | Coordinates and annotations (`AtomTable`), periodic neighbor lists (`Neighbors`, `periodic_neighbors`, differentiable `pair_energy`), and ordered symbol domains (`SymbolArray`, `SequenceAlignment`) |
| PyTorch Geometric | `par.from_graph(data)` | Homogeneous `MolGraph` message passing (`message_sum`) |
| pysam / FASTA / FASTQ / tokenizers | `par.from_pysam`, `par.from_alignment_arrow`, `par.read_sequences`, `par.TokenBatch` | Alignment snapshots, coverage/pileup, FASTA/FASTQ batches, and ragged token IDs |

---

**See also:** [PyTorch](pytorch.md) · [Bioinformatics](bioinformatics.md) · [Supported functions](supported.md) · [Porting](porting.md)
