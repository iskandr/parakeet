# Execution Engine

Parakeet separates compilation from runtime execution. The **Compiler** lowers a
specialized Python function into algebraic operator IR over the 5 core
operators ([`Map`](ir-reference.md#parakeet.ssa.ir.Map), [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce), [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur), [`Expand`](ir-reference.md#parakeet.ssa.ir.Expand), [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter)), tiles it for on-chip
cache and shared SRAM, and emits target kernels. The **[`ExecutionEngine`](api.md#parakeet.runtime.ExecutionEngine)** owns
everything that depends on live device state at call time: VRAM budgeting,
[`ExecutionPlan`](api.md#parakeet.runtime.ExecutionPlan) selection, host-device streaming overlap, vendor-library
workspace accounting, and the boundary to external streaming I/O.

<figure markdown="span">
  ![ExecutionEngine and ExecutionPlan architecture: inputs, direct and chunked dispatch modes, VRAM pressure degradation ladder, and streaming I/O boundary outside the 5-op kernel IR](assets/diag-execution-engine.svg)
  <figcaption><strong>Figure 1.</strong> <code>ExecutionEngine</code> inputs, <code>ExecutionPlan</code> dispatch across <code>direct</code>, <code>chunked_1stream</code>, and <code>chunked_2stream</code>, the live VRAM pressure degradation ladder, and the strict boundary separating streaming I/O from the 5-op kernel IR.</figcaption>
</figure>

---

## Inputs and `ExecutionPlan` dispatch

At invocation time, the [`ExecutionEngine`](api.md#parakeet.runtime.ExecutionEngine) combines four inputs to choose an
[`ExecutionPlan`](api.md#parakeet.runtime.ExecutionPlan):

1. **Compiled specialization + [`FootprintReport`](api.md#parakeet.FootprintReport):** the compiled 5-op kernels
   and sweep-line peak live memory estimate (`spec.footprint`: resident inputs,
   staged host inputs, and peak intermediate temporaries).
2. **[`TargetProfile`](api.md#parakeet.TargetProfile):** hardware compute units, cache and SRAM budgets,
   unified vs. discrete memory, and host-device transfer bandwidth.
3. **[`VendorLibRegistry`](api.md#parakeet.backends.vendor_libs.VendorLibRegistry):** late post-fusion cost-model decisions (`cblas_?gemm`,
   `cublasLt`, MPS) plus any required library workspace bytes.
4. **Live VRAM & `memory_budget`:** active ceiling from `config.memory_budget`
   (or `config.vram_budget_bytes`) combined with a live `cuMemGetInfo` query on
   discrete CUDA GPUs.

From those inputs, `ExecutionEngine` dispatches one of three execution modes:

| Mode | When selected | Execution mechanics |
|---|---|---|
| `direct` | `peak_bytes + vendor_workspace <= active_budget` | Single launch using warm device arenas and captured Concurrent CUDA Graph DAGs. Zero arena eviction and zero chunking overhead. |
| `chunked_1stream` | Working set exceeds `active_budget`, or free VRAM lacks double-buffer headroom / roofline gain | Strip-mines the specialization along an algebraically streamable axis into chunks of size `N_chunk`, combining partial states across chunks on a single stream. |
| `chunked_2stream` | Oversized working set, `config.cuda_overlap = True`, `2×` staging fits within budget, and compute/transfer roofline justifies overlap | Uses two non-blocking CUDA streams and a bounded [`PinnedHostPool`](api.md#parakeet.backends.cuda_overlap.PinnedHostPool) to overlap `H2D(i+1) || Compute(i) || D2H(i)` with explicit CUDA events preserving exact chunk order. |

### Out-of-core chunking across all 5 core operators

`chunked_1stream` and `chunked_2stream` operate over the full 5-operator basis
using algebraic properties proven by the compiler (`spec.algebra`):

- **[`Map`](ir-reference.md#parakeet.ssa.ir.Map):** independent slices concatenate directly along the streamed axis.
- **[`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce):** partial chunk accumulators merge via the inferred associative
  [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) combiner (`+`, `*`, `min`, `max`, `logaddexp`, bitwise, or structured
  multi-field [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) payloads such as `mean`, `var`, `softmax`, and Top-K).
- **[`Recur`](ir-reference.md#parakeet.ssa.ir.Recur):** 1D `Scan` carries the terminal chunk state forward into chunk
  `i + 1`; N-D `Wavefront` streams causal hyperplane strips in rolling storage.
- **[`Expand`](ir-reference.md#parakeet.ssa.ir.Expand):** including the `K ∈ {0, 1}` `Filter` specialization, compacts
  per-chunk counts and offsets and merges chunk segments in exact source order.
- **[`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter):** associative [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) updates accumulate into a shared destination
  buffer across chunks; `op="assign"` (`ordered=True`) preserves strict source
  order across chunk boundaries.

If an operation reads the full global extent (`len(x)`) or global row coordinate
as a value in a way that cannot be decomposed across chunks, the engine refuses
to slice it silently and raises a diagnostic `MemoryError` naming the largest
buffers from [`FootprintReport`](api.md#parakeet.FootprintReport).

---

## Live VRAM budgeting and degradation ladder

On CUDA, `par.config.memory_budget = "auto"` (the default) queries live free
VRAM via `cuMemGetInfo` and sets the working ceiling to **80% of live free
VRAM**. Passing an explicit ceiling (`memory_budget="4GiB"` or
`vram_budget_bytes=...`) enforces a fixed byte limit on any backend; setting
`memory_budget="off"` (or `0`) disables automatic chunking.

```python
import parakeet as par

with par.options(backend="cuda", memory_budget="4GiB"):
  out = my_kernel(large_input)
```

When live free VRAM drops — either before launch or between chunks due to
concurrent GPU processes or PyTorch allocations — the [`ExecutionEngine`](api.md#parakeet.runtime.ExecutionEngine) walks a
three-step **VRAM pressure degradation ladder** rather than failing with an
unhandled driver OOM:

1. **Evict idle arenas:** release idle cached device scratch arenas, Split-K
   workspaces, and freelist blocks, then re-query `cuMemGetInfo`. If the
   working set now fits, proceed without degrading the plan.
2. **Drop `chunked_2stream` to `chunked_1stream`:** release the second staging
   slot in [`TwoStreamChunkPipeline`](api.md#parakeet.backends.cuda_overlap.TwoStreamChunkPipeline) and [`PinnedHostPool`](api.md#parakeet.backends.cuda_overlap.PinnedHostPool), halving transient
   staging footprint while keeping streaming active.
3. **Shrink chunk size (`N_chunk`):** re-query `cuMemGetInfo` between chunks
   and reduce `N_chunk` for remaining iterations. If even a minimal chunk cannot
   fit, raise a diagnostic `MemoryError` listing the offending buffers.

---

## Late vendor-library matching and workspace accounting (`VendorLibRegistry`)

Vendor libraries (`cublasLt` on CUDA, OpenBLAS/Accelerate/MKL on CPU, MPS on
Metal) are never lowered eagerly in the frontend. Dense contractions remain pure
`Map(Reduce)` operators through algebraic rewriting, autodiff, and fusion. Only
after bufferization does [`VendorLibRegistry`](api.md#parakeet.backends.vendor_libs.VendorLibRegistry) evaluate remaining contraction
candidates ([`VendorCandidate`](api.md#parakeet.backends.vendor_libs.VendorCandidate)) against an analytical cost model:

- **Fusion-first invariant:** candidates with a fused prologue, a fused
  non-native epilogue, or a monoidal tiling plan (FlashAttention, cut
  cross-entropy, RBF message passing, pairwise folds) always stay on Parakeet's
  compiled kernels (`use_vendor=False`).
- **Workspace reservation:** when `VendorLibRegistry` selects a vendor library
  that requires scratch memory — notably `cublasLt`, which reserves a **32 MiB**
  device workspace (`lt_workspace`) — [`ExecutionEngine`](api.md#parakeet.runtime.ExecutionEngine) adds those workspace
  bytes to `FootprintReport.peak_bytes` before deciding between `direct`,
  `chunked_1stream`, and `chunked_2stream`.
- **Chunk-shape re-evaluation:** when out-of-core chunking shrinks an outer
  extent from `N` to `N_chunk`, the vendor-vs-compiled cost model is
  re-evaluated on the chunked shape `(N_chunk, ...)` so small chunks that fall
  below vendor launch/heuristic thresholds route to compiled kernels instead of
  paying vendor overhead.

Disable vendor dispatch with `par.options(vendor_libs=False)` or
`par.options(blas=False)`.

---

## Streaming boundary and selective column pruning

Streaming I/O and container schemas intentionally stop at the [`ExecutionEngine`](api.md#parakeet.runtime.ExecutionEngine)
and specialization boundary; they do **not** enter the 5-op kernel IR:

- **Kernels only see concrete in-memory batches:** a compiled specialization
  takes dense leaf buffers and scalars of dynamic extent `N_chunk`. Keeping file
  handles, Parquet/Arrow record-batch readers, BAM/BGZF decompressors, and
  multi-GPU work-stealing queues outside the IR keeps all 5 core operators pure,
  differentiable, and portable across CPU, Metal, and CUDA.
- **Automatic schema-first projection & predicate pushdown for [`ArrowStreamSource`](api.md#parakeet.arrow.ArrowStreamSource):**
  when a caller passes an [`ArrowStreamSource`](api.md#parakeet.arrow.ArrowStreamSource) (from
  [`par.scan_parquet`](api.md#parakeet.arrow.scan_parquet),
  [`par.from_arrow_stream(..., lazy=True)`](api.md#parakeet.arrow.from_arrow_stream), or
  `ArrowStreamSource.from_tables`) directly to `@par.jit` — or calls
  [`ExecutionEngine.run_stream_query`](api.md#parakeet.runtime.ExecutionEngine) — the engine
  specializes the function schema-first (without pulling any batches), analyzes the
  stream plan via `analyze_stream_plan`, pushes `plan.live_columns` (from inter-procedural
  `LiveFields` analysis) and conservative `plan.predicate_clauses` down to the source,
  and executes the stream according to `plan.mode`.
- **In-memory `Table` / `RecordBatch` inputs:** passing a `pandas.DataFrame`, Arrow
  `RecordBatch`, or [`Table`](api.md#parakeet.arrow.Table) dissolves the container into
  flat array leaves during elaboration so generated loops never load unread columns.
  Backed `.h5ad` / Zarr sparse stream adapters remain future work (`from_anndata`
  currently loads in memory).

---

## End-to-end walkthrough: Virtual Compound Screening {#end-to-end-walkthrough-virtual-compound-screening}

Consider screening a compound library with molecular properties and 2048-bit
Morgan fingerprints (`uint64`, `W = 32`) against a batch of queries.

The top-k screening function in
[`examples/bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py)
is plain NumPy 2 — removing `@par.jit` runs the exact same code in standard
NumPy:

```python
import numpy as np
import parakeet as par


@par.jit
def screen_compounds(mw, logp, mol_id, fps, queries, max_mw=500.0, max_logp=5.0, k=10):
  keep = (mw <= max_mw) & (logp <= max_logp)
  ids = mol_id[keep]
  lib = fps[keep]

  pop_q = np.sum(np.bitwise_count(queries), axis=1)
  pop_l = np.sum(np.bitwise_count(lib), axis=1)
  inter = np.sum(np.bitwise_count(queries[:, None, :] & lib[None, :, :]), axis=2)
  denom = pop_q[:, None] + pop_l[None, :] - inter
  sim = np.where(
    denom > 0,
    inter.astype(np.float32) / np.maximum(denom, 1).astype(np.float32),
    np.float32(0.0),
  )
  top_idx = np.argsort(-sim, axis=1, kind="stable")[:, :k]
  rows = np.arange(len(queries))[:, None]
  return ids[top_idx], sim[rows, top_idx]
```

### What runs today

1. **In-memory multi-core CPU Top-K (`screen_compounds`):** compiles the boolean
   filter ([`Expand`](ir-reference.md#parakeet.ssa.ir.Expand) with `K ∈ {0, 1}`), bitwise `&` + `np.bitwise_count`
   popcount ([`Map`](ir-reference.md#parakeet.ssa.ir.Map) + [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce)), Tanimoto ratio, and `np.argsort(..., kind="stable")`
   on CPU with exact bit-for-bit NumPy parity. Because `np.argsort` materializes
   the `Q × N` similarity matrix and allocates per-row sort scratch, it runs
   in-memory on CPU today and is not yet lowered to CUDA or chunk-streamed via a
   Top-K combiner.
2. **Zero-`O(Q × N)` tiled 1-NN on CPU and CUDA (`tanimoto_nearest_hit_numpy`):**
   for nearest-neighbor (`k = 1`) screening over unpacked bit arrays in the same
   gallery, the broadcasted pairwise Tanimoto score fuses directly into an
   ordered tiled [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce) fold on both CPU and CUDA with zero `Q × N` matrix
   allocation. (The packed `uint64` variant `tanimoto_nearest_hit` uses
   [`par.popcount`](api.md#parakeet.popcount) + ordered [`par.fold`](api.md#parakeet.fold) and currently materializes intermediate
   `Q × N` intersection/denominator buffers.) [`VendorLibRegistry`](api.md#parakeet.backends.vendor_libs.VendorLibRegistry) leaves bitwise
   integer popcount on compiled kernels with zero `cublasLt` workspace reserved.
3. **Host batching + 5-op out-of-core streaming:** when reading a wide
   28-column Parquet file on the host today, the caller projects the 4 needed
   columns (`columns=["mw", "logp", "mol_id", "fps"]`) and passes concrete
   in-memory batches into `@par.jit` (overlapping GIL-free decompression with
   compiled execution). For workloads expressed directly in the 5 core operators
   ([`Map`](ir-reference.md#parakeet.ssa.ir.Map), [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce), [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur), [`Expand`](ir-reference.md#parakeet.ssa.ir.Expand), [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter)), [`ExecutionEngine`](api.md#parakeet.runtime.ExecutionEngine) already
   chunks oversized arrays automatically across `chunked_1stream` and
   `chunked_2stream` under `memory_budget`.

### Data-Parallel Streaming I/O Boundary (`#291`, `#765`, `#812`)

Parakeet provides lazy, schema-first disk-to-GPU streaming via
[`ArrowStreamSource`](api.md#parakeet.arrow.ArrowStreamSource)
([`par.scan_parquet`](api.md#parakeet.arrow.scan_parquet) and
[`par.from_arrow_stream(..., lazy=True)`](api.md#parakeet.arrow.from_arrow_stream)),
while keeping [`from_arrow`](api.md#parakeet.arrow.from_arrow) eager for backward compatibility and
`from_anndata` in-memory until backed `.h5ad` / Zarr adapters land.
[`StreamedAxis`](api.md#parakeet.compiler.StreamedAxis) decomposes data-parallel queries
over unbounded chunk streams via Parakeet's inferred combiner witnesses (`analyze_combiner_ir` /
`AlgebraicGraph`), pushes live columns and conservative row-group min/max
predicates down to the reader, transfers packed 1-bit Arrow validity bitmaps
([`PackedValidityColumn`](api.md#parakeet.arrow.PackedValidityColumn)), and
supports both an **automatic `@par.jit(source)` / `run_stream_query` path** and
a **manual low-level combiner / 3-stage overlap API**.

#### Automatic streaming via `@par.jit(source)` and `ExecutionEngine.run_stream_query`

Passing an [`ArrowStreamSource`](api.md#parakeet.arrow.ArrowStreamSource) directly to any
[`@par.jit`](api.md#parakeet.jit) function (or invoking
`get_execution_engine().run_stream_query(jit_fn, source, ...)`) consumes `StreamPlan`
automatically without manually attaching column projections, row-group predicates, or
reimplementing the reduction:

```python
import numpy as np
import parakeet as par
from parakeet.arrow import scan_parquet


@par.jit(backend="c")
def positive_total(t):
  x = t["x"]
  return np.sum(x[x > 0.0])


src = scan_parquet("measurements.parquet")
total = positive_total(src)
```

Before pulling a single batch from `src`, `ExecutionEngine.run_stream_query`:

1. Specializes `positive_total` on a synthetic schema-derived [`Table`](api.md#parakeet.arrow.Table)
   (0 batches read).
2. Classifies the pre-lowering IR with `analyze_stream_plan`, failing fast with
   `NonStreamableError` (e.g. global `np.sort`, reversed/strided/shifted views `x[::-1]`,
   `x[::2]`, `x[1:] - x[:-1]`, fixed-row loads `x[0]`, or cross-chunk gathers) or
   `NonRewindableStreamError` (2-pass queries on one-shot streams) before reading data.
3. Automatically calls `source.select_columns(plan.live_columns)` and
   `source.set_row_group_predicates(plan.predicate_clauses)` so unread columns and
   non-matching row groups are skipped at the reader.
4. Executes according to `plan.mode`:
   - `chunk_local` ([`Map`](ir-reference.md#parakeet.ssa.ir.Map), [`Expand`](ir-reference.md#parakeet.ssa.ir.Expand) / filter,
     inner-axis [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce) and [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur)):
     runs each chunk and concatenates along axis 0.
   - `monoid_reduce` / `external_spill` ([`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce) and
     [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter) eliminating the streamed axis):
     synthesizes exact chunk mergers from inferred IR combiners via `analyze_combiner_ir`
     (handling both standard aggregations and arbitrary user-defined associative
     [`par.reduce`](api.md#parakeet.reduce) / [`par.scatter_reduce`](api.md#parakeet.scatter_reduce) payloads)
     and runs them through `ExecutionEngine.run_streaming_3stage`.
   - `prefix_scan` ([`Recur`](ir-reference.md#parakeet.ssa.ir.Recur) with causal streamed axis):
     carries the terminal chunk state across chunks using the inferred associative combiner.
   - `two_pass` (e.g. centering or z-score on a rewindable source): streams top-level
     scalar reduction passes using `source.rewind()` before the final map pass.

#### Manual streaming combiners and 3-stage overlap (`run_streaming_3stage`)

For custom multi-field streaming algorithms, global-offset statistics, or explicit
staging/spill control, use `StreamingCombiner`, `stream_reduce`, `stream_prefix_scan`,
`stream_two_pass`, `SpillableGroupMap`, and `ExecutionEngine.run_streaming_3stage` directly
(built-in combiners include `welford_combiner`, `logsumexp_combiner`,
`global_argmax_combiner`, `topk_combiner`, and `gram_matrix_combiner`):

- **1-chunk H2D lookahead:** when `stage_h2d` is supplied to `run_streaming_3stage`,
  the loop issues `stage_h2d(chunk_{c+1})` before executing `update_chunk(state, staged_c, offset_c)`
  (`stage 0 -> stage 1 -> update 0 -> stage 2 -> update 1 -> ...`), overlapping I/O prefetch,
  staging, and updates while incrementing `stats.h2d_transfers` and `stats.gpu_updates`
  accurately (host-only runs without `stage_h2d` or `is_gpu=True` increment
  `stats.chunks_processed` and leave `stats.gpu_updates == 0`).
- **Ordered disk spilling:** when `state_bytes_fn` and `spill_watermark_bytes` are set,
  spilled partial states are serialized off active memory to a temporary directory and
  merged strictly left-to-right in input order (followed by any unspilled tail), preserving
  exact semantics for non-commutative associative combiners.

#### Current streaming limits

- **Global-offset reductions (`argmax` / `argmin` / Top-K):** bare `np.argmax(t["x"])`
  returns only an index without the winning value needed to merge across chunks; use
  `stream_reduce(src, global_argmax_combiner("x"))` or `topk_combiner(k, "x")` explicitly.
- **Explicit asynchronous GPU overlap:** `run_streaming_3stage` drives 1-chunk lookahead
  through the caller's `stage_h2d` callback; native two-stream CUDA double buffering via
  [`TwoStreamChunkPipeline`](api.md#parakeet.backends.cuda_overlap.TwoStreamChunkPipeline)
  currently operates on oversized in-memory arrays under `memory_budget` rather than
  directly inside `run_stream_query`.
- **Complex multi-pass queries:** on rewindable sources, `two_pass` queries that do not
  decompose into top-level scalar reduction passes plus chunk-local maps fall back to
  materializing the column- and predicate-pruned stream; non-rewindable sources always
  raise `NonRewindableStreamError` up front.

#### Where lazy and disk-resident objects live

Lazy / disk-resident containers live strictly at the **Library Adapter ↔
Execution Engine boundary**, never inside the 5-op compiler IR:

```text
  Parquet / ArrowArrayStream
           │  (metadata + pull handle only — 0 bytes read)
           ▼
  Library Adapter: ArrowStreamSource                   [runtime descriptor]
           │
           ├──► Compiler (schema only) ──► compiled 5-op kernel + live_columns + StreamPlan
           │
           └──► ExecutionEngine (run_stream_query / run_streaming_3stage)
                  ├─ streamable   ──► pull chunk(live_cols, preds) ──► kernel ──► merge/concat ──► drop chunk
                  └─ unstreamable ──► fail loudly before I/O (NonStreamableError / NonRewindableStreamError)
```

1. **Library Adapter layer (`parakeet/arrow.py`) — Runtime source descriptors:**
   - [`ArrowStreamSource`](api.md#parakeet.arrow.ArrowStreamSource) holds only schema metadata
     (column names, dtypes, nullability, row-group statistics) and a pull handle — **zero
     bytes read** on construction or during schema-first specialization.
2. **Compiler (`frontend/elab.py` + 5-op IR) — Unchanged, compiles one chunk:**
   - The compiler never introduces Parquet, HDF5, or file-I/O IR nodes.
   - During specialization, a schema-derived [`Table`](api.md#parakeet.arrow.Table) dissolves
     into flat leaf buffers across the 5 core operators ([`Map`](ir-reference.md#parakeet.ssa.ir.Map),
     [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce), [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur),
     [`Expand`](ir-reference.md#parakeet.ssa.ir.Expand), [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter)).
   - Inter-procedural `LiveFields` analysis identifies the exact live columns touched by
     the kernel before I/O starts, and `analyze_stream_plan` extracts conservative row-group
     predicates proven necessary for every observable output and effect.
3. **Execution Engine (`parakeet/runtime/engine.py`) — Lazy pull loop & safety rail:**
   - For data-parallel streamable workloads, [`ExecutionEngine`](api.md#parakeet.runtime.ExecutionEngine)
     drives chunk pulling, H2D lookahead, associative merging, and ordered disk spilling.
   - For non-streamable operations (global sort, cross-chunk gather, reversed/strided/shifted
     views, or fixed-row scalar loads), `ExecutionEngine` **fails loudly before reading
     the stream**, preventing silent host-RAM OOMs.

See [`examples/bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py)
and [Bioinformatics & structural biology](bioinformatics.md#3-2048-bit-morgan-fingerprint-tanimoto-screening)
for the runnable NumPy 2 implementation and parity check.

---

**See also:** [Backends & GPUs](backends.md) · [Configuration](configuration.md) · [Compiler pipeline](internals.md) · [Core IR & tiling](primitives.md)
