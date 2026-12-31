# Library adapters

Parakeet does not maintain separate per-library IRs or runtimes. Protocol-based
adapters separate cleanly into two layers:

1. **Data adapters** wrap external container layouts onto Parakeet's
   compile-time data representations (`Table`, [`RaggedArray`](api.md#parakeet.RaggedArray), [`MaskedArray`](api.md#parakeet.arrow.MaskedArray),
   [`EncodedArray`](api.md#parakeet.EncodedArray), [`BitPackedArray`](api.md#parakeet.BitPackedArray), [`CompressedMatrix`](api.md#parakeet.CompressedMatrix)), which dissolve into
   dense leaf buffers and scalars during specialization.
2. **Operation adapters** lower external library APIs (NumPy, pandas, SciPy,
   PyTorch) directly onto Parakeet's 5 core data-parallel operators ([`Map`](ir-reference.md#parakeet.ssa.ir.Map),
   [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce), [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur), [`Expand`](ir-reference.md#parakeet.ssa.ir.Expand), [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter); see [Core IR & tiling](primitives.md)).

Each adapter activates lazily on import, adding no startup cost when the
underlying library is unused, and publishes `API_BASELINE`,
`SUPPORTED_OPERATIONS`, and `UNSUPPORTED_OPERATIONS` via `par.<lib>.api_info()`.
CI tests interop against both pandas 2.2 / NumPy 2.0 and pandas 3.x / NumPy 2.x.

<figure markdown="span">
  ![Library adapters lower onto Parakeet compile-time records and core Index* primitives](assets/diag-arrow-wrappers.svg)
  <figcaption><strong>Figure 1.</strong> Data and operation adapters lower external containers and library APIs into compile-time records and the 5 core operators, with no library-specific IR.</figcaption>
</figure>

---

## 1. Data adapters {#data-adapters}

Data adapters adapt zero-copy or packed external containers at the `@par.jit`
boundary so kernels operate directly on flat numeric buffers and compile-time
schemas. Today, data adapters accept in-memory buffers (eagerly materializing
`ArrowArrayStream` batches and requiring `AnnData.isbacked == False`); planned
lazy/on-disk descriptors (`LazyTable`, `BackedAnnData`) live at the
[Library Adapter ↔ Execution Engine boundary](execution-engine.md#where-lazy-and-disk-resident-objects-live)
rather than inside the 5-op compiler IR.

### Apache Arrow (`parakeet.arrow`)

Zero-dependency implementation of the Arrow C Data Interface (`__arrow_c_array__`
and `__arrow_c_stream__`) in `ctypes` and NumPy. PyArrow, Polars, DuckDB, and
nanoarrow objects cross `@par.jit` directly; `par.RaggedArray`,
`par.MaskedArray`, `par.EncodedArray`, and `par.Table` export zero-copy back to
Arrow.

| Supported Arrow types | Lowered representation |
|---|---|
| Primitives (`bool`, `int8..64`, `uint8..64`, `float16/32/64`) | Zero-copy `np.ndarray` (or [`MaskedArray`](api.md#parakeet.arrow.MaskedArray) when validity bitmap present) |
| Naive timestamps & dates (`tsn:`, `tsu:`, `tsm:`, `tss:`, `tdD`, `tdm`) | `int64` epoch nanoseconds (`tsn:` zero-copy) |
| `Utf8` / `LargeUtf8` / `Binary` / `LargeBinary` / `List` / `LargeList` | [`RaggedArray`](api.md#parakeet.RaggedArray) (`values` + CSR `offsets`) |
| Dictionary-encoded arrays (`UTF-8`, binary, fixed-width numeric) | `EncodedArray(codes, domain, valid)` |
| `Struct` / `RecordBatch` / `ArrowArrayStream` | `par.Table` |

Unsupported Arrow types (`Decimal`, timezone-aware timestamps, `Utf8View`,
`FixedSizeList`, `Map`, `Union`, `RunEndEncoded`) raise `UnsupportedError`.

### pandas `DataFrame` / `Series` containers

`pandas.DataFrame` and `pandas.Series` inputs cross `@par.jit` via Arrow
PyCapsules on pandas 3+ and via Arrow / ExtensionArray / NumPy adapters on
pandas 2.x:

* **Compile-time `Table` dissolution & dead-column pruning:** column schemas dissolve during
  elaboration and unused columns are pruned before specialization via `InputMask`, so generated
  loops access only referenced leaf buffers and reuse specializations across varying unused columns.
* **Row labels & index alignment (`RowLabels`):** columns sharing a default
  `RangeIndex` take the dense positional path; unequal ranges and non-null
  numeric, string, or matching multi-level indexes outer-align, and filtering
  preserves original labels.
* **Nullable & dictionary columns:** nullable `Int64`, `Float64`, and `boolean`
  columns lower to `MaskedArray(data, valid)` with null-propagating arithmetic
  and guarded `Reduce(where=)`. `Categorical` and Arrow dictionary arrays lower
  to `EncodedArray(codes, domain, valid)` with label comparisons
  (`col == "silver"`), `fillna` from the dictionary, and `.static_strings()`
  specialization.
* **Copy-on-Write updates & `update_inplace`:** `df["new"] = expr` rebinds
  locally inside `@par.jit` without mutating caller frames; apply returned
  columns back onto an existing frame with
  `parakeet.pandas.update_inplace(orig, res)`.

### xarray

Eager `xarray.DataArray` and `xarray.Dataset` objects cross `@par.jit` on CPU
and CUDA: dimension names and schemas specialize at compile time while numeric
payloads and coordinates stay runtime buffers.

* Supports named broadcasting, `transpose`, reductions (`sum`, `mean`, `cumsum`,
  `argmin`, `argmax`), `isel`, monotonic `sel` (including `datetime64`
  coordinates with exact, nearest, and partial ISO ranges such as `"2025-02"`),
  `diff`, `shift`, single-axis `rolling`, multi-axis `coarsen`, and
  metadata-preserving reverse-mode AD.
* Align unequal coordinates in xarray before `@par.jit`; for Dask-backed arrays,
  invoke compiled kernels per chunk via `xarray.apply_ufunc`.

### SciPy sparse & `AnnData`

* **[`par.from_scipy`](api.md#parakeet.from_scipy):** borrows SciPy CSR/CSC sparse matrices into
  [`CompressedMatrix`](api.md#parakeet.CompressedMatrix) (zero-copy `data`, `indices`, `indptr`) for `matrix @ rhs`
  and [`par.normalize_rows`](api.md#parakeet.normalize_rows).
* **[`par.from_anndata`](api.md#parakeet.from_anndata):** adapts in-memory `AnnData` matrices into
  [`AnnotatedMatrix`](api.md#parakeet.AnnotatedMatrix) (wrapping `CompressedMatrix` plus observation/variable
  `Table` metadata).

### Sequence, ragged, and molecular containers

Boundary data adapters for ragged arrays, bioinformatics, cheminformatics, and
molecular structures:

| Library | Adapter / type | Compile-time lowering |
|---|---|---|
| Awkward Array | `par.from_awkward(arr)` | Borrows sliced numeric and record buffers through up to two ragged [`RaggedArray`](api.md#parakeet.RaggedArray) levels |
| RDKit | `par.from_molecules(mols)`, `par.from_fingerprint(fp)` | Packs molecular graphs ([`MolGraph`](api.md#parakeet.MolGraph)) and bit fingerprints ([`BitPackedArray`](api.md#parakeet.BitPackedArray)) for Tanimoto and message passing |
| ASE & Biotite | `par.from_atoms(atoms)`, `par.from_biotite_sequence(seq)`, `par.from_sequence_alignment(aln)` | Coordinates and annotations ([`AtomTable`](api.md#parakeet.AtomTable)), periodic neighbor lists (`Neighbors`, `periodic_neighbors`, differentiable `pair_energy`), and ordered symbol domains (`SymbolArray`, `SequenceAlignment`) |
| PyTorch Geometric | `par.from_graph(data)` | Homogeneous [`MolGraph`](api.md#parakeet.MolGraph) message passing (`message_sum`) |
| pysam / FASTA / FASTQ / tokenizers | [`par.from_pysam`](api.md#parakeet.from_pysam), [`par.iter_pysam`](api.md#parakeet.iter_pysam), [`par.from_alignment_arrow`](api.md#parakeet.from_alignment_arrow), [`par.read_sequences`](api.md#parakeet.read_sequences), `par.TokenBatch` | Streaming BAM/CRAM alignment batches (`AlignmentGeometry`, optional QNAME & raw aux bytes), compiled BAM aux tag extractors (`integer_tag`, `float_tag`, `char_tag`, `string_tag`, `array_tag`), multi-locus CIGAR primitives (`cigar_geometry`, `project_loci`, `soft_clip_bounds`, `splice_junctions`, `decode_bases`), FASTA/FASTQ batches ([`RaggedArray`](api.md#parakeet.RaggedArray)), and ragged token IDs |

---

## 2. Operation adapters {#operation-adapters}

Operation adapters map standard library calls onto Parakeet's 5 core operators
([`Map`](ir-reference.md#parakeet.ssa.ir.Map), [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce), [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur), [`Expand`](ir-reference.md#parakeet.ssa.ir.Expand), [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter)) so user functions written in
plain Python run identically with `@par.jit` removed.

### NumPy array API & ufuncs (`parakeet.numpy`)

Standard NumPy expressions — ufuncs, `np.bitwise_count`, broadcasting, slicing,
`np.where`, reductions (`sum`, `mean`, `var`, `argmin`, `argmax`), `np.cumsum`,
boolean masking (`x[mask]`), `np.bincount`, `np.add.at`, `np.einsum`, and `@` —
elaborate directly into coordinate-driven [`Map`](ir-reference.md#parakeet.ssa.ir.Map), [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce) (with `mean`/`var`/
`softmax` lowered as [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) payloads), [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur) (1D `Scan`), [`Expand`](ir-reference.md#parakeet.ssa.ir.Expand) (`K ∈ {0, 1}`
`Filter`), and [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter). See [Supported functions](supported.md) for the
complete NumPy function table.

### pandas (`parakeet.pandas`) {#4-pandas-parakeetpandas}

For joins and grouped aggregations, measure the same boundary used in
your application. Passing a DataFrame to the compiled function includes
input conversion on every call. Reusing preconverted columns can amortize
that work. The [pandas benchmarks](release-benchmarks.md#tabular-pandas-and-idiomatic-python-styles)
distinguish those cases. The [reuse calculation](performance.md#first-call-and-reuse)
shows how many calls recover a higher first-call cost.

Top-level `pd.merge`, `pd.concat`, `pd.merge_asof`, `pd.cut`, `pd.qcut`,
`pd.pivot_table`, `pd.isna`, and `pd.notna`, plus `DataFrame`/`Series` methods,
dispatch automatically when `pandas` is imported:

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

* **`df.query()` and `df.eval()`:** static column expressions with `@local`
  variables, boolean `&`/`|`/`and`/`or`/`not`, chained comparisons, membership
  (`in` / `not in` against tuples, lists, or sets on numeric, string,
  `Categorical`, and nullable columns), and math calls (`abs`, `sqrt`, `exp`,
  `log`, `minimum`, `maximum`, `where`), lowered to [`Expand`](ir-reference.md#parakeet.ssa.ir.Expand) (`Filter`) and
  [`Map`](ir-reference.md#parakeet.ssa.ir.Map).
* **Fused `groupby`, joins, and windows:** single- and multi-key `groupby`
  (numeric or string) fuses multi-metric `.agg([...])` into a single
  multi-channel [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter) ([`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter)). Also supports `.transform()`,
  `.apply()`, `pivot_table` (static columns or `PivotTable.to_pandas()`),
  `pd.merge`, `pd.merge_asof`, `df.join_lookup(..., FrozenHashTable)`,
  `rolling()`, `expanding()`, `ewm()` (parallel chunkwise 1D [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur) /
  [`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan)), `.str.{len,startswith,endswith,contains,lower,upper}`, and naive
  `.dt.*` calendar fields.

### SciPy (`parakeet.scipy`) {#2-scipy-parakeetscipy}

Real `scipy.*` calls intercept automatically when `scipy` is imported (and
`parakeet.scipy` also works directly without SciPy installed):

```python
import numpy as np
import scipy.signal
import scipy.spatial.distance
import scipy.special
import parakeet as par


@par.jit
def search_and_smooth(q, r, x):
  # cdist fuses with argmin into a tiled pairwise Reduce (no Q x R matrix)
  nn = np.argmin(scipy.spatial.distance.cdist(q, r, metric="sqeuclidean"), axis=1)
  # 1st-order IIR lowers to a parallel chunkwise affine 1D Recur (Scan)
  ema = scipy.signal.lfilter(np.array([0.2], np.float32), np.array([1.0, -0.8], np.float32), x)
  return nn, scipy.special.expit(ema)
```

* **`special`:** `erf`, `erfc`, `gamma`, `gammaln`, `expit`, `logit`,
  `logsumexp`, `softmax`, `ndtr`, `xlogy` ([`Map`](ir-reference.md#parakeet.ssa.ir.Map) / [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce) [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) payloads).
* **`linalg`:** `cholesky(a, lower=False)`, `det`, `eigh`, `eigvalsh`, `inv`,
  `lstsq`, `norm`, `pinv`, `qr`, `solve`, `svd`.
* **`spatial.distance`:** `cdist`, `pdist` (`euclidean`, `sqeuclidean`,
  `cityblock`, `cosine`), fusing into tiled pairwise [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce) folds.
* **`signal`:** `lfilter` (general IIR/FIR; 1st-order compiles to parallel
  chunkwise 1D [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur) / `Scan`).

### Tensor contractions & `einops` (`einsum`, `tensordot`, `einops`, `opt_einsum`)

Parakeet compiles general tensor contractions and axis rearrangements directly into
[`Map`](ir-reference.md#parakeet.ssa.ir.Map) and [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce)
operators inside `@par.jit` (and eagerly via [`par.einops`](api.md#parakeet.einops)):

* **NumPy contractions:** `np.einsum` (arbitrary subscripts, broadcasting ellipses, diagonals,
  traces, implicit/explicit outputs, `optimize=` path planning, and casting checks) and
  `np.tensordot` (integer and sequence axes) lower directly to fused contractions and participate
  in GVE pushdown and matrix-unit tiling.
* **`einops` (`par.einops` and imported `einops` calls):** [`rearrange`](api.md#parakeet.einops.rearrange),
  [`reduce`](api.md#parakeet.einops.reduce) (including general user-defined scalar combiners), and
  [`repeat`](api.md#parakeet.einops.repeat) compile inside `@par.jit` and run eagerly via
  `par.einops.*`; `einops.parse_shape`, `einops.pack`, and `einops.unpack` are also supported inside `@par.jit`.
* **`opt_einsum`:** `opt_einsum.contract`, `opt_einsum.contract_path`, and
  `opt_einsum.contract_expression` compile cleanly inside `@par.jit`, choosing multi-operand
  contraction trees while fusing elementwise prologues and epilogues.

### PyTorch (`nn`, FX, and `torch.compile`)

`par.jit(module)`, `@par.torch_op`, and `torch.compile(..., backend="parakeet")`
lower PyTorch `nn.Module` graphs and tensor ops onto the 5 core operators,
borrowing CUDA pointers zero-copy on PyTorch's active stream and integrating
with `torch.autograd` via compiled VJP adjoints. See
[PyTorch & autograd](pytorch.md) for the full API.

---

**See also:** [PyTorch](pytorch.md) · [Execution Engine](execution-engine.md) · [Bioinformatics](bioinformatics.md) · [Supported functions](supported.md) · [Porting](porting.md)
