# API reference

Complete public API exported on the top-level `parakeet` module and its
submodules.

## Compiling & specialization

::: parakeet.jit
    options:
      members: [specialize, specializations, inspect]

::: parakeet.record

::: parakeet.run

::: parakeet.specialize

::: parakeet.typed_repr

::: parakeet.Specialization
    options:
      members: [operators, ir, algebra, footprint, source, kernels, signature]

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

## Backends, devices & VRAM budgeting

::: parakeet.available_backends

::: parakeet.target_profile

::: parakeet.to_device

::: parakeet.to_host

::: parakeet.DeviceArray

::: parakeet.from_dlpack

::: parakeet.estimate_memory_footprint

::: parakeet.FootprintReport

::: parakeet.options

::: parakeet.seed

::: parakeet.clear_cache

---

## Algebraic inspection & rewrites

Algebraic properties and peak memory footprints are inferred per specialization
on [`Specialization.algebra`](#parakeet.Specialization.algebra) and
[`Specialization.footprint`](#parakeet.Specialization.footprint). The functions
below provide thin standalone convenience wrappers (without native compilation
for `inspect_algebraic_properties`):

::: parakeet.inspect_algebraic_properties

::: parakeet.AlgebraicGraph

::: parakeet.show_rewrite

::: parakeet.RewriteReport

---

## PyTorch interop

See [PyTorch & autograd](pytorch.md) for `par.jit(torch.nn.Module)`, zero-copy
CUDA borrowing (`from_torch` / `to_torch` / `torch_stream`), and supported
functional operations.

::: parakeet.torch_op

---

## Data-parallel operators

All top-level operators are documented with signatures and examples in
[Data-parallel operators](operators.md#operator-reference):

* **Mapping & grids:** [`par.map`](operators.md#map), [`par.imap`](operators.md#imap), [`par.allpairs`](operators.md#allpairs), [`par.outer_map`](operators.md#outer_map), [`par.parfor`](operators.md#parfor)
* **Reductions & folds:** [`par.reduce`](operators.md#reduce), [`par.ireduce`](operators.md#ireduce), [`par.fold`](operators.md#fold), `par.topk`, `par.topk_fold`
* **Scans & wavefronts:** [`par.scan`](operators.md#scan), [`par.wavefront`](operators.md#wavefront), [`par.batched_wavefront`](operators.md#batched_wavefront), [`par.soft_align`](operators.md#soft_align)
* **Filtering, expansion & ragged:** [`par.filter`](operators.md#filter), [`par.filter_reduce`](operators.md#filter_reduce), [`par.flatmap`](operators.md#flatmap), [`par.filter_pairs`](operators.md#filter_pairs), `par.grouped_matmul`, `par.segmented_map`, `par.segmented_reduce`, `par.segmented_scan`, `par.segmented_softmax`, `par.segmented_logsumexp`, `par.segmented_log_softmax`, `par.nested_segmented_logsumexp`, `par.varlen_flash_attention`
* **Scatter & histograms:** [`par.scatter_add`](operators.md#scatter_add), [`par.scatter_reduce`](operators.md#scatter_reduce), `par.segmented_histogram2d`
* **Typed array programs:** [`par.dsl.program`](operators.md#typed-array-programs), `par.dsl.TensorSpec`, `par.dsl.for_loop`

---

## Neural-network helpers, optimizers, trees & containers

::: parakeet.nn
    options:
      members: [Module, Linear, LayerNorm, Embedding, MLP, CausalSelfAttention, TransformerBlock, relu, gelu, silu, softmax, log_softmax, layer_norm, rms_norm, causal_mask, scaled_dot_product_attention, cross_entropy]

::: parakeet.optim
    options:
      members: [sgd_step, adam_init, adam_step, Adam]

::: parakeet.tree_map

::: parakeet.tree_map_arrays

::: parakeet.Alphabet

::: parakeet.Vocab

::: parakeet.RaggedArray

::: parakeet.EncodedArray

::: parakeet.BitPackedArray

::: parakeet.FrozenHashTable

::: parakeet.SortedIndex

---

## Ecosystem wrappers (`arrow`, `pandas`, `scipy`, sparse & atomistic)

See [pandas, Arrow, SciPy & xarray](wrappers.md) for full adapter tables and
version compatibility details.

::: parakeet.arrow
    options:
      members: [MaskedArray, Table, from_arrow, to_arrow, to_arrow_stream]

::: parakeet.pandas
    options:
      members: [Series, DataFrame, GroupBy, SeriesGroupBy, Rolling, Expanding, EWM, StringAccessor, DatetimeAccessor, merge, merge_asof, cut, qcut, concat, pivot_table, from_pandas, to_pandas, update_inplace]

* **Sparse, genomic & atomistic adapters:** `par.from_scipy`, `par.from_anndata`,
  `par.normalize_rows`, `par.from_pysam`, `par.from_alignment_arrow`,
  `par.from_packed_columns`, `par.from_awkward`, `par.from_atoms`,
  `par.from_molecules`, `par.from_graph`, `par.from_fingerprint`,
  `par.from_biotite_sequence`, `par.from_sequence_alignment`,
  `par.read_sequences`, `par.TokenBatch`.

---

## Diagnostics, verification & exceptions

::: parakeet.find_broken_transform

::: parakeet.verify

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

## Testing helpers

::: parakeet.testing
    options:
      members: [check, same, expect, eq]
