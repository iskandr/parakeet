# API reference

Complete public API exported on the top-level `parakeet` module, its
user-facing submodules, its compiler-inspection namespace (`parakeet.compiler`),
and its runtime modules (`parakeet.runtime`, `parakeet.backends.vendor_libs`,
`parakeet.backends.cuda_overlap`).

For conceptual guides and runnable examples, see [Operators](operators.md),
[Autodiff](autodiff.md), [Execution Engine](execution-engine.md),
[Library adapters](wrappers.md), and the [IR reference](ir-reference.md).

## Package & import layout {#package-layout}

Most programs only need `import parakeet as par`. Optional library and domain
adapters activate lazily on attribute access or import so unused dependencies
add zero startup cost.

### Everyday user imports

| Import | Purpose |
|---|---|
| `import parakeet as par` | `@par.jit`, autodiff (`grad`, `value_and_grad`, `jvp`, `vjp`, `hvp`), data-parallel operators (`map`, `reduce`, `fold`, `scan`, `filter`, `scatter_reduce`, `wavefront`, `parfor`), `config` / `options`, core containers (`RaggedArray`, `RecordArray`, `Table`, `MaskedArray`, `SortedIndex`, `FrozenHashTable`, `BlockMask`) |
| `par.nn` | Compile-time neural-network modules (`Module`, `Linear`, `LayerNorm`, `RMSNorm`, `CausalSelfAttention`, `TransformerBlock`) and activations / losses |
| `par.optim` | Compiled optimizers (`sgd_step`, `adam_init`, `adam_step`, `Adam`) |
| `par.einops` | Zero-dependency `rearrange`, `repeat`, and `reduce` inside `@par.jit` and NumPy |
| `par.numpy` | Explicit NumPy API namespace (identical to `import numpy as np` inside `@par.jit`) |
| `par.errors` | Exception hierarchy (`ParakeetError`, `UnsupportedError`, `BackendUnavailable`, `CompileError`) |
| `par.testing` | Differential test helpers comparing compiled backends against NumPy (`check`, `expect`, `eq`, `same`) |

### Optional library & domain adapters (lazy)

| Import | Purpose |
|---|---|
| `par.arrow` | Zero-dependency Apache Arrow C Data / PyCapsule adapter (`from_arrow`, `to_arrow`, `scan_parquet`, `Table`, `MaskedArray`) |
| `par.pandas` | pandas `DataFrame` / `Series` interop (`from_pandas`, `to_pandas`, `update_inplace`) |
| `par.scipy` | SciPy `special`, `linalg`, `spatial`, and `signal` operations inside `@par.jit` |
| `par.torch` | PyTorch tensor / `nn.Module` interop and `torch_op` autograd bridge |
| `par.xarray` | Labeled `DataArray` / `Dataset` interop (`from_xarray`) |
| `par.alignment` | Columnar BAM/CRAM/Arrow alignments (`from_pysam`, `iter_pysam`, `AlignmentGeometry`), compiled BAM aux tag extractors (`integer_tag`, `float_tag`, `string_tag`, `array_tag`), and multi-locus CIGAR primitives (`cigar_geometry`, `project_loci`, `decode_bases`) |
| `par.atomistic` | Atomic coordinates, molecular graphs, and periodic neighbor lists (ASE / Biotite / RDKit / PyG) |
| `par.sparse` | CSR/CSC `CompressedMatrix` and `AnnotatedMatrix` adapters (SciPy sparse / AnnData) |

### Compiler inspection & runtime

| Import | Purpose |
|---|---|
| `par.compiler` | Specialization inspection (`typed_repr`, `show_rewrite`, `RewriteReport`), inferred algebraic laws (`AlgebraicSignature`, `AlgebraicGraph`, `OperatorAlgebraicProfile`, `PropertyProof`), memory footprints (`FootprintReport`), and progressive-lowering verifiers (`LoweringLevel`, `verify`, `verify_level`, `verify_target_hull`) |
| `parakeet.runtime` | `ExecutionEngine`, VRAM chunking plans (`ExecutionPlan`, `ExecutionMode`, `PressureStep`) |
| `parakeet.backends.*` | Low-level runtime hooks (`VendorLibRegistry`, `TwoStreamChunkPipeline`) |

Internal compiler packages (`parakeet.frontend`, `parakeet.syntax`,
`parakeet.ssa`, `parakeet.transforms`, `parakeet.backends`, `parakeet.lib`,
`parakeet.core_ops`) are omitted from `par.__all__` and documented in the
[Compiler pipeline & package layout](internals.md#package-layout) guide.

---

## Compiling & specialization

::: parakeet.jit
    options:
      members: [specialize, specializations, inspect]

::: parakeet.record

::: parakeet.macro

::: parakeet.run

::: parakeet.run_python_fn

::: parakeet.specialize

::: parakeet.typed_repr

::: parakeet.measure_compilation

Use this [context manager](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/compilation.py#L112)
to measure how much compilation a call triggers. For a compiled function
`f`, the first block can include specialization and device preparation.
Calling it again with the same input types usually reuses both.

```python
import numpy as np
import parakeet as par

@par.jit
def square(x):
    return x * x

x = np.arange(1024, dtype=np.float32)
with par.measure_compilation() as cold:
    square(x)
with par.measure_compilation() as warm:
    square(x)

print(cold["combined_compile_ms"], warm["combined_compile_ms"])
```

Read each result after its block exits. Overlapping compilation intervals
count once, including when a block creates several specializations.
See [first-call timing](performance.md#first-call-and-reuse) for field definitions.

::: parakeet.Specialization
    options:
      members: [operators, ir, algebra, algebraic_signature, footprint, source, kernels, signature]

For a function `f` compiled with [`@par.jit`](#parakeet.jit), inspect
`f.specialize(x).compile_phases_ms` to see how long Parakeet spent on
elaboration, optimization, lowering and backend construction. The
`total_compile_ms` field measures specialization through the backend build.
CUDA can compile device code later, during the [first call](performance.md#first-call-and-reuse).
The same dictionary accumulates that additional time in `deferred_cuda_ms`.
Use `combined_compile_ms` for the total across the lifetime of that specialization.
For a single call or a group of calls, use
[`par.measure_compilation`](#parakeet.measure_compilation).

Two functions with different specializations can still share some build
work. With GCC or Clang, the CPU backend can [reuse compiled `-O3` runtime support](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/toolchain.py#L706)
(slab allocator, runtime allocation/release helpers, parallel radix `argsort`, finite checks, and incremental dense/micro
GEMM/GEMV and outlined Jacobi SVD/eigh support compiled on demand) alongside a single unified, header-trimmed precompiled
header while keeping each module's buffers, locks and counters separate.
Multi-worker CPU specializations also split (when non-trivial or reusing cached workers, including loop-free dispatch entries
`>= 8 KiB`) into a cold orchestration unit plus
[alpha-canonical per-worker `.o` objects](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/toolchain.py#L863)
compiled in parallel at full `-O3 -march=native` (batching large sets of small cache-missed workers) and reused across shapes and
model depths that share the same compiler, flags and runtime code.
Each call still reads its own thread settings. To measure a cold build, start a new process with an empty `PARAKEET_CACHE_DIR` before
importing Parakeet.

Static multi-use hints and fresh-producer absorption materialize repeated
multi-array expressions on the first elaboration pass without restarts. If a
loop still indexes several arrays formed by earlier expressions, the compiler
can discover them together before it restarts elaboration.
[This optimization](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/frontend/arrays.py#L310)
preserves the values the arrays held when they were created, including
when the loop mutates an input.

---

## Automatic differentiation

::: parakeet.grad

::: parakeet.value_and_grad

::: parakeet.jvp

::: parakeet.vjp

::: parakeet.linearize

::: parakeet.linear_transpose

::: parakeet.hvp

::: parakeet.jacfwd

::: parakeet.jacrev

::: parakeet.hessian

::: parakeet.stop_gradient

::: parakeet.checkpoint

::: parakeet.jvp_for

::: parakeet.vjp_for

::: parakeet.custom_vjp

::: parakeet.custom_jvp

---

## Data-parallel operators

See [Operators](operators.md#operator-reference) for usage patterns, tiling
guarantees, and examples of every core operator.

### Mapping & grids

::: parakeet.map

::: parakeet.imap

::: parakeet.each

::: parakeet.allpairs

::: parakeet.outer_map

::: parakeet.pmap1

::: parakeet.pmap2

::: parakeet.pmap2_trim

::: parakeet.parfor

### Reductions & folds

::: parakeet.reduce

::: parakeet.ireduce

::: parakeet.fold

::: parakeet.topk

::: parakeet.topk_fold

### Scans & wavefronts

::: parakeet.scan

::: parakeet.iscan

::: parakeet.wavefront

::: parakeet.batched_wavefront

::: parakeet.soft_align

### Filtering, expansion & ragged

::: parakeet.filter

::: parakeet.filter_reduce

::: parakeet.ifilter_reduce

::: parakeet.flatmap

::: parakeet.filter_pairs

::: parakeet.grouped_matmul

::: parakeet.ragged_matmul

::: parakeet.ragged_partition

::: parakeet.partition_by_size

::: parakeet.segment_ids

::: parakeet.segmented_map

::: parakeet.segmented_parfor

::: parakeet.segmented_reduce

::: parakeet.segmented_scan

::: parakeet.segmented_softmax

::: parakeet.segmented_logsumexp

::: parakeet.segmented_log_softmax

::: parakeet.nested_segmented_logsumexp

::: parakeet.varlen_flash_attention

::: parakeet.block_sparse_attention

::: parakeet.ipa_attention

::: parakeet.spatial_cutoff_sum

::: parakeet.morton_order

::: parakeet.tanimoto_topk

### Scatter & histograms

::: parakeet.scatter

::: parakeet.iscatter

::: parakeet.scatter_add

::: parakeet.scatter_reduce

::: parakeet.segmented_histogram2d

---

## Execution Engine, backends & VRAM budgeting

See [Execution Engine](execution-engine.md), [Backends & GPUs](backends.md),
and [Configuration](configuration.md) for runtime scheduling, memory budgets,
vendor-library matching, and two-stream overlap.

::: parakeet.runtime.ExecutionEngine

::: parakeet.runtime.ExecutionPlan

::: parakeet.runtime.ExecutionMode

::: parakeet.runtime.PressureStep

::: parakeet.runtime.VendorWorkspaceEstimate

::: parakeet.runtime.get_execution_engine

::: parakeet.backends.vendor_libs.VendorLibRegistry

::: parakeet.backends.vendor_libs.VendorDecision

::: parakeet.backends.vendor_libs.VendorCandidate

::: parakeet.backends.vendor_libs.VendorOpKind

::: parakeet.backends.vendor_libs.get_vendor_registry

::: parakeet.backends.cuda_overlap.TwoStreamChunkPipeline

::: parakeet.backends.cuda_overlap.OverlapStats

::: parakeet.backends.cuda_overlap.PinnedHostPool

::: parakeet.available_backends

### `parakeet.openmp_available` {#parakeet.openmp_available}

Lazy module-level boolean attribute (`bool`) that probes the local C toolchain on first access and returns `True` when the `"openmp"` backend is available (`parakeet.available_backends().get("openmp") == "ok"`), or `False` otherwise.

::: parakeet.target_profile

::: parakeet.TargetProfile

::: parakeet.MatrixUnit

::: parakeet.target.PipelineBudget

::: parakeet.target.choose_pipeline_budget

::: parakeet.to_device

::: parakeet.to_host

::: parakeet.DeviceArray

::: parakeet.from_dlpack

::: parakeet.estimate_memory_footprint

::: parakeet.FootprintReport

::: parakeet.options

::: parakeet.seed

::: parakeet.clear_cache

::: parakeet.inspect_cache_entry

::: parakeet.prewarm_core

---

## Data-parallel inspection & rewrites (`parakeet.compiler`) {#algebraic-inspection-rewrites}

Algebraic properties, post-specialization algebraic type signatures, and peak memory footprints
are inferred per specialization on [`Specialization.algebra`](#parakeet.Specialization.algebra),
[`Specialization.algebraic_signature`](#parakeet.Specialization.algebraic_signature), and
[`Specialization.footprint`](#parakeet.Specialization.footprint). Compiler-inspection and
algebraic-graph types are grouped under `parakeet.compiler` (and remain lazily accessible
on top-level `parakeet` for compatibility). See the
[IR reference](ir-reference.md) for every `AlgebraicGraph`, `Index*`, and `parakeet.ssa.ir`
node class.

::: parakeet.algebraic_signature

::: parakeet.compiler.AlgebraicSignature

::: parakeet.compiler.OperatorAlgebraicProfile

::: parakeet.compiler.PropertyProof

::: parakeet.compiler.ElementProof

::: parakeet.inspect_algebraic_properties

::: parakeet.compiler.AlgebraicGraph

::: parakeet.compiler.StreamedAxis

::: parakeet.compiler.CallNode

::: parakeet.compiler.FrontierPort

::: parakeet.compiler.BoundaryProfile

::: parakeet.compiler.BoundaryAction

::: parakeet.compiler.compute_boundary_profile

::: parakeet.compiler.classify_call_boundary

::: parakeet.compiler.LiveFieldsInfo

::: parakeet.compiler.analyze_live_fields

::: parakeet.compiler.FunctionAlgebraicSummary

::: parakeet.show_rewrite

::: parakeet.RewriteReport

---

## Bitwise, sequence & parsing helpers

::: parakeet.popcount

::: parakeet.clz

::: parakeet.ctz

::: parakeet.rotl

::: parakeet.rotr

::: parakeet.bswap

::: parakeet.f32_to_bf16

::: parakeet.bf16_to_f32

::: parakeet.packed_hamming

::: parakeet.packed_tanimoto

::: parakeet.reverse_complement_words

::: parakeet.rolling_codes

::: parakeet.rolling_symbol_ids

::: parakeet.split_bytes

::: parakeet.parse_int64

::: parakeet.parse_float32

::: parakeet.parse_float64

---

## Neural-network helpers, optimizers, trees & containers

[Scaled dot-product attention](#parakeet.nn.scaled_dot_product_attention)
uses an upper-left causal mask. For two queries and three keys, the first
query can read key 0 and the second can read keys 0 and 1. An additional
boolean mask can exclude more keys. A row with no allowed keys returns zeros.

For [layer normalization](#parakeet.nn.layer_norm) and
[RMS normalization](#parakeet.nn.rms_norm), a vector parameter indexes
the selected axis. On a 2 × 3 input, `axis=0` takes a length-two gain,
one scale per row. [Implementation](https://github.com/iskandr/parakeet/blob/07336d43/parakeet/nn.py#L55).

::: parakeet.nn
    options:
      members: [Module, Linear, LayerNorm, Embedding, MLP, CausalSelfAttention, TransformerBlock, relu, gelu, silu, softmax, log_softmax, layer_norm, rms_norm, causal_mask, scaled_dot_product_attention, cross_entropy]

::: parakeet.optim
    options:
      members: [sgd_step, adam_init, adam_step, Adam]

::: parakeet.tree_map

::: parakeet.tree_map_arrays

::: parakeet.tree_leaves

::: parakeet.tree_array_leaves

::: parakeet.fixed_list

::: parakeet.Alphabet

::: parakeet.Vocab

::: parakeet.RaggedArray

::: parakeet.RecordArray

A nonempty list of ASCII strings is packed into writable bytes and row
offsets. For example, `["AC", "", "T"]` yields the bytes `b"ACT"` and
offsets `[0, 2, 2, 3]`. Lists that mix strings and bytes retain the
original byte values. A non-ASCII string reports the position inside
the offending row. [Input conversion](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/frontend/signature.py#L695).

::: parakeet.EncodedArray

::: parakeet.BitPackedArray

A [packed slice](https://github.com/iskandr/parakeet/blob/07336d43/parakeet/packed.py)
with a fixed unit step shares the original storage. A compiled slice
whose step is supplied at runtime returns unpacked values even for step
one. For example, `view[::-2]` reads every other item in reverse order.
A zero step raises `ValueError`.

::: parakeet.FrozenHashTable

::: parakeet.SortedIndex

::: parakeet.CompressedMatrix

::: parakeet.AnnotatedMatrix

::: parakeet.AlignmentBatch

::: parakeet.AlignmentGeometry

::: parakeet.CigarGeometry

::: parakeet.LocusProjection

::: parakeet.AtomTable

::: parakeet.MolGraph

::: parakeet.Neighbors

::: parakeet.Intervals

::: parakeet.EventStream

::: parakeet.BlockMask

::: parakeet.PackedRows

::: parakeet.SequenceReads

::: parakeet.SequenceAlignment

::: parakeet.SymbolArray

::: parakeet.TokenBatch

---

## Library adapters (`arrow`, `pandas`, `scipy`, `torch`, `xarray`, sparse & bio/atomistic)

See [Library adapters](wrappers.md) and [PyTorch & autograd](pytorch.md) for
full adapter tables and version compatibility details.

::: parakeet.torch.torch_op

::: parakeet.arrow
    options:
      members: [MaskedArray, Table, ArrowStreamSource, PackedValidityColumn, DictionaryRemapper, from_arrow, from_arrow_stream, scan_parquet, to_arrow, to_arrow_stream]

::: parakeet.pandas
    options:
      members: [Series, DataFrame, GroupBy, SeriesGroupBy, Rolling, Expanding, EWM, StringAccessor, DatetimeAccessor, merge, merge_asof, cut, qcut, concat, pivot_table, from_pandas, to_pandas, update_inplace]

::: parakeet.scipy
    options:
      members: [digamma, erf, erfc, gamma, gammaln, expit, logit, ndtr, xlogy, logsumexp, softmax, cholesky, det, eigh, eigvalsh, inv, lstsq, norm, pinv, qr, solve, svd, cdist, pdist, lfilter]

::: parakeet.xarray
    options:
      members: [DataArray, Dataset, from_xarray]

### Sparse, alignment, sequence & atomistic adapters

::: parakeet.from_scipy

::: parakeet.from_anndata

::: parakeet.normalize_rows

::: parakeet.from_pysam

::: parakeet.iter_pysam

::: parakeet.integer_tag

::: parakeet.float_tag

::: parakeet.char_tag

::: parakeet.string_tag

::: parakeet.array_tag

::: parakeet.cigar_geometry

::: parakeet.project_loci

::: parakeet.soft_clip_bounds

::: parakeet.splice_junctions

::: parakeet.decode_bases

::: parakeet.from_alignment_arrow

::: parakeet.from_packed_columns

::: parakeet.from_awkward

::: parakeet.from_atoms

::: parakeet.from_molecules

::: parakeet.from_graph

::: parakeet.from_fingerprint

::: parakeet.from_biotite_sequence

::: parakeet.from_sequence_alignment

::: parakeet.from_sequence_rows

::: parakeet.read_sequences

---

## Diagnostics, verification & exceptions

To check a result against Python, use the [worked example](algebra.md#checking-a-specialization).
To investigate a mismatch, pass the function and its inputs to
[`par.find_broken_transform`](#parakeet.find_broken_transform). The IR
verifiers below check structural constraints such as variable scope. A
well-formed program can still compute an incorrect value.

::: parakeet.find_broken_transform

::: parakeet.verify

::: parakeet.LoweringLevel

::: parakeet.verify_level

::: parakeet.check_target_hull

::: parakeet.verify_target_hull

::: parakeet.TargetHullViolation

::: parakeet.errors
    options:
      members:
        - ParakeetError
        - CompileError
        - UnsupportedError
        - TypeInferenceError
        - StaticValueError
        - BackendError
        - BackendUnavailable
        - CCompilerError
        - InternalError
        - FallbackWarning
        - SourceLocation

## Tensor manipulation (`einops`)

::: parakeet.einops
    options:
      members: [rearrange, repeat, reduce]

## Testing helpers

::: parakeet.testing
    options:
      members: [check, same, expect, eq]
