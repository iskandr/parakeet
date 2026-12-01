# API reference

## Compiling

::: parakeet.jit
    options:
      members: [specialize, specializations, inspect]

::: parakeet.record

::: parakeet.run

::: parakeet.specialize

::: parakeet.typed_repr

::: parakeet.Specialization
    options:
      members: [operators, ir, source, kernels, signature]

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

## Backends, devices, and settings

::: parakeet.available_backends

::: parakeet.target_profile

::: parakeet.to_device

::: parakeet.to_host

::: parakeet.DeviceArray

::: parakeet.options

::: parakeet.seed

::: parakeet.clear_cache

## Data-parallel operators

All top-level data-parallel operators are documented with signatures and
examples in [Data-parallel operators](operators.md#operator-reference):

[`par.map`](operators.md#map),
[`par.allpairs`](operators.md#allpairs),
[`par.outer_map`](operators.md#outer_map),
[`par.reduce`](operators.md#reduce),
[`par.fold`](operators.md#fold),
[`par.scan`](operators.md#scan),
[`par.imap`](operators.md#imap),
[`par.ireduce`](operators.md#ireduce),
[`par.parfor`](operators.md#parfor),
[`par.filter`](operators.md#filter),
[`par.filter_reduce`](operators.md#filter_reduce),
[`par.flatmap`](operators.md#flatmap),
[`par.filter_pairs`](operators.md#filter_pairs),
[`par.scatter_add`](operators.md#scatter_add),
[`par.scatter_reduce`](operators.md#scatter_add),
[`par.wavefront`](operators.md#wavefront),
[`par.batched_wavefront`](operators.md#batched_wavefront),
[`par.soft_align`](operators.md#soft_align).

## Neural-network helpers, optimizers, trees, and sequences

::: parakeet.nn
    options:
      members: [Module, Linear, LayerNorm, Embedding, MLP, CausalSelfAttention, TransformerBlock, causal_mask, scaled_dot_product_attention, cross_entropy]

::: parakeet.optim
    options:
      members: [sgd_step, adam_init, adam_step, Adam]

::: parakeet.tree_map

::: parakeet.Alphabet

::: parakeet.Vocab

## Library wrappers (`numpy`, `scipy`, `arrow`, `pandas`)

See [Library wrappers & Arrow / pandas](wrappers.md) for supported/unsupported
tables and the cross-version API compatibility policy.

::: parakeet.arrow
    options:
      members: [MaskedArray, Table, from_arrow, to_arrow_capsule]

::: parakeet.pandas
    options:
      members: [Series, DataFrame, GroupBy, SeriesGroupBy, Rolling, Expanding, EWM, StringAccessor, merge_asof, cut, concat, from_pandas, to_pandas]

### Sparse and columnar inputs

Pass a SciPy CSR or CSC matrix directly to a compiled function that uses `matrix @ rhs`. `parakeet.from_scipy(matrix)` exposes its data, indices and pointers as borrowed arrays. Duplicate entries contribute independently. `parakeet.normalize_rows(matrix, target)` scales floating CSR data and preserves rows whose sum is zero. In-memory AnnData inputs expose `X`, `obs`, `var`, and their row names. Adapter validation runs at conversion time. Convert once and use `parakeet.to_device` to reuse the same buffers across GPU calls.

`parakeet.from_pysam(records)` snapshots records that share a reference header. `parakeet.from_alignment_arrow(source)` accepts SAM text fields, including Arrow dictionary reference names. For the polars-bio `chrom` schema, pass `position_base=0` or `position_base=1` to match the reader configuration. The resulting positions start at zero. Missing reference or mate positions use −1. A missing template length uses the SAM convention of zero.

`parakeet.from_packed_columns(source, references)` borrows the numerical fields of a normalized Arrow batch. Supply integer vectors `chrom_id, pos, mapq, flag, tlen, rnext, pnext, lengths`, a list of uint32 words per row for `cigar`, and lists of uint8 bytes for `seq` and `qual`. Each row's first base occupies the high nibble. `parakeet.alignment.coverage` counts aligned bases over a half-open interval, and `pileup_codes` returns a base code or −1 per read.

## Structured folds and rewrite inspection

::: parakeet.show_rewrite

::: parakeet.RewriteReport

::: parakeet.fold

## Diagnostics and verification

::: parakeet.find_broken_transform

::: parakeet.verify

::: parakeet.check_target_hull

::: parakeet.verify_target_hull

::: parakeet.TargetHullViolation

## Exceptions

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

### Local sets and grouped lookup

Inside a compiled function, `set()` accepts homogeneous integer or boolean keys, fixed tuples of such scalars, and one-dimensional uint8 slices. Byte keys snapshot their contents. Use `add`, `update`, `discard`, membership, iteration, `len`, or `sorted`. Return `sorted(s)` for a Python list or `np.array(sorted(s))` for numeric arrays. Iteration order is unspecified. A set mutated from another parallel iteration or while iterating raises a compile-time error.

`collections.defaultdict(list)` and `defaultdict(set)` build posting lists with `d[key].append(value)`, `d[key].add(value)` and `d[key].update(values)`. The first read freezes the index. Iterating `d.items()` then gives insertion-ordered keys and slices of the grouped values. Lists preserve insertion order, and set buckets remove duplicates. Use `d.get(key, ())` for an empty posting list on a miss. Direct lookup of a missing key raises `KeyError` at this read-only stage. Scalar factories `int` and `float` support accumulation with `+=`. The compiler diagnoses interleaved build and lookup in the same loop, aliased bucket writes and returning a raw mutable container.

### Time coordinates and coarsening

Native xarray datetime coordinates retain their NumPy time unit. The compiler borrows the underlying signed integer ticks, specializes on their unit and returns the original coordinate dtype. On strictly monotonic coordinates, `.sel` supports exact and nearest timestamps and inclusive ISO calendar ranges in either index order. A partial string such as `"2025-02"` selects a calendar period for a daily or finer index. A runtime `numpy.datetime64` argument selects a single timestamp. Equidistant nearest queries prefer the larger label.

`DataArray.cumsum`, `argmin` and `argmax` accept a named dimension. Coarsening on multiple named axes computes one joint reduction and skips missing floating values. Dataset selection and reductions act on the variables containing each named dimension. Dataset differentiation treats coordinates and attributes as metadata.
