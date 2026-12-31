# Data-parallel operators

The top-level `parakeet` module provides explicit data-parallel operators that
elaborate onto the same coordinate-indexed operators ([`Map`](ir-reference.md#parakeet.ssa.ir.Map), [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce), [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur),
[`Expand`](ir-reference.md#parakeet.ssa.ir.Expand), [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter) and their bufferized `Index*` form) as NumPy expressions
and comprehensions. Each operator works inside `@par.jit` and directly from
ordinary Python (compiling callable arguments on demand).

## Complete operator set & IR mapping

| Goal | User-facing operator(s) | 5-Op SSA Core | Bufferized `Index*` lowering |
|---|---|---|---|
| Transform slices or index grids in parallel | [`par.map`](#map), [`par.imap`](#imap), [`par.parfor`](#parfor) | [`Map`](primitives.md#map) | [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap) |
| Pairwise or N-ary Cartesian products | [`par.allpairs`](#allpairs), [`par.outer_map`](#outer_map) | [`Map`](primitives.md#map) | [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap) (tiles with [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce)) |
| Associative reductions & multi-field folds (`mean`, `var`, `softmax` as [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) payloads) | [`par.reduce`](#reduce), [`par.ireduce`](#ireduce), [`par.fold`](#fold), [`par.topk`](api.md#parakeet.topk), [`par.topk_fold`](api.md#parakeet.topk_fold) | [`Reduce(fold)`](primitives.md#reduce-and-fold) | [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce) |
| Prefix scans & 1D recurrences (1D `Scan` specialization) | [`par.scan`](#scan) | [`Recur(offsets=((-1,),))`](primitives.md#scan) | [`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan) |
| General N-D causal stencils & DP (N-D `Wavefront` specialization) | [`par.wavefront`](#wavefront), [`par.batched_wavefront`](#batched_wavefront), [`par.soft_align`](#soft_align) | [`Recur(offsets, step)`](primitives.md#wavefront) | [`IndexWavefront`](ir-reference.md#parakeet.syntax.ir.IndexWavefront) |
| Boolean compaction & guarded reduction (`Filter`: `K ∈ {0, 1}`) | [`par.filter`](#filter), [`par.filter_reduce`](#filter_reduce) | [`Expand(is_filter=True)`](primitives.md#filter-and-expand) | [`IndexFilter`](ir-reference.md#parakeet.syntax.ir.IndexFilter) / `IndexReduce(where=)` |
| 1-to-K ragged expansion & segmented ops | [`par.flatmap`](#flatmap), [`par.filter_pairs`](#filter_pairs), [segmented ops](#segmented-and-ragged-operators) | [`Expand`](primitives.md#expand) (+ [`Map`](ir-reference.md#parakeet.ssa.ir.Map)/[`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce)) | [`IndexExpand`](ir-reference.md#parakeet.syntax.ir.IndexExpand) (+ [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap)/[`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce)) |
| Histograms & indexed accumulation (`assign` as `ordered=True` payload) | [`par.scatter_add`](#scatter_add), [`par.scatter_reduce`](#scatter_reduce), [`par.segmented_histogram2d`](api.md#parakeet.segmented_histogram2d) | [`Scatter(fold)`](primitives.md#scatter) | [`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter) |

---

## Mapping & Cartesian grids {#operator-reference}

### `par.map(f, *args, axis=0)` {#map}

Apply `f` in parallel along `axis` (or element-wise with broadcasting when
`axis=None`). Non-array arguments pass through unchanged; `f` may return a
scalar, tuple, or fixed-shape array (stacked along the mapped axis).

```python
par.map(lambda row: row / np.sum(row), X)
par.map(lambda a, b: a * a + b, x, y, axis=None)
```

### `par.imap(f, shape)` {#imap}

Construct an array of `shape` where entry `(i, j, ...)` equals `f(i, j, ...)`.
Indices unpack automatically when `f` accepts `len(shape)` parameters.

```python
causal = par.imap(lambda i, j: i >= j, (T, T))  # fuses with zero allocation
```

### `par.allpairs(f, x, y, axis=0)` & `par.outer_map(f, *args)` {#allpairs}

<a id="outer_map"></a>

Evaluate `f(x[i], y[j])` over all pairs `(i, j)` (or N-ary Cartesian products
with [`par.outer_map`](api.md#parakeet.outer_map)). Composes with [`par.fold`](api.md#parakeet.fold) or `np.argmin` into a tiled
kernel that never allocates the `N × M` score matrix:

```python
par.allpairs(lambda a, b: np.sum((a - b) ** np.float32(2)), X, C)
```

### `par.parfor(f, shape)` {#parfor}

Run `f(i, ...)` in parallel over `shape` for side effects on disjoint slices
(or with per-lane `par.fixed_list(capacity, dtype)` stack scratch). For pure
outputs, prefer NumPy expressions, comprehensions, [`par.map`](api.md#parakeet.map), or [`par.imap`](api.md#parakeet.imap).

---

## Reductions & structured folds

### `par.reduce(f, *args, init=None, axis=None, map=None)` {#reduce}

Reduce globally (`axis=None`), along a single axis, or along a **tuple of axes**
(`axis=(1, 2)`), optionally fusing a `map=` producer.

Parakeet's [algebraic property inference](algebra.md#algebraic-property-inference)
analyzes arbitrary user combiners — not just built-in ufuncs — so associative
combiners like `np.add`, `np.maximum`, `np.logaddexp`, custom log-sum-exp
lambdas, and associative `@dataclass` or [`MaskedArray`](api.md#parakeet.arrow.MaskedArray) combiners automatically
run in parallel. Non-associative combiners execute sequentially left-to-right.

```python
par.reduce(np.logaddexp, logits, axis=-1)
par.reduce(np.add, x, y, map=np.multiply)  # fused dot product
par.reduce(lambda a, b: np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b))), x)
```

### `par.ireduce(f, shape, init=None, combine=np.add)` {#ireduce}

Reduce `f(i, ...)` directly over coordinate grid `shape` without allocating an
intermediate array (great for custom semirings like tropical min-plus). During
staged elaboration, [`par.ireduce`](api.md#parakeet.ireduce), `np.sum`, and lifted reduction loops all
converge directly onto `Reduce(fold)` ([`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce) / [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce)):

```python
par.ireduce(lambda r: a[i, r] + b[r, j], k, combine=np.minimum)
```

### `par.fold(lift, merge, x, init=None, *, axis=None, indexed=False, emit=None)` {#fold}

Ordered associative reduction over multi-field tuple or `NamedTuple` states:

* `lift` maps each element (or `(value, idx)` when `indexed=True`) to a state.
* `merge(left, right)` combines adjacent states strictly **left-to-right**,
  preserving exact tie-breaking and NaN order.
* `emit` optionally projects the final state (when omitted along an `axis`,
  returns the lane state structure directly as a tuple/`NamedTuple`/record of
  field arrays).

```python
# Exact argmin carrying (best_dist, best_idx) with first-index tie breaking
par.fold(
  lambda v, i: (v, i),
  lambda a, b: a if a[0] <= b[0] else b,
  scores,
  axis=1,
  indexed=True,
  emit=lambda state: state[1],
)
```

---

## Prefix scans

### `par.scan(f, *args, init=None, axis=0, map=None, emit=None)` {#scan}

Running prefix fold along `axis` (generalizing `np.cumsum`/`np.cumprod`).
Combiners proven associative by property inference (including custom functions
and structured states) compile to a 3-stage parallel prefix scan ([`Recur`](ir-reference.md#parakeet.ssa.ir.Recur) →
[`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan)), while affine/bilinear recurrences trigger
[chunkwise state-space duality](algebra.md#chunkwise-state-space-duality).

```python
par.scan(np.add, x, y, map=lambda a, b: a - b)
par.scan(lambda acc, v: 0.9 * acc + 0.1 * v, x)
```

---

## Filtering, expansion & segmented ops

### `par.filter` / `par.filter_reduce` / `par.flatmap` / `par.filter_pairs` {#filter}

<a id="filter_reduce"></a><a id="flatmap"></a><a id="filter_pairs"></a>

* **`par.filter(pred, *args, map=None)`:** compact elements satisfying `pred`
  (equivalent to `x[pred(x)]`).
* **`par.filter_reduce(f, pred, *args, map=None, init=None, axis=None)`:**
  fuses into a zero-allocation guarded [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce)
  (same path as `np.sum(x[x > 0])`) and lowers in parallel across CPU cores and
  GPU blocks for arbitrary associative/commutative payloads (both seeded and
  unseeded, single- and multi-field).
* **`par.flatmap(count_fn, emit_fn, *xs)`:** two-pass lock-free 1-to-K ragged
  expansion returning `RaggedArray(values, offsets)`.
* **`par.filter_pairs(pred, x, y, value_fn=None)`:** compact matching pairs
  `(i, j)` into a [`RaggedArray`](api.md#parakeet.RaggedArray) without allocating an `N × M` mask.

### Segmented & ragged operators {#segmented-and-ragged-operators}

For `RaggedArray(values, offsets)` inputs:

* [`par.segmented_map`](api.md#parakeet.segmented_map), [`par.segmented_reduce`](api.md#parakeet.segmented_reduce), [`par.segmented_scan`](api.md#parakeet.segmented_scan),
  [`par.segmented_softmax`](api.md#parakeet.segmented_softmax), [`par.segmented_parfor`](api.md#parakeet.segmented_parfor), [`par.segmented_histogram2d`](api.md#parakeet.segmented_histogram2d),
  [`par.grouped_matmul`](api.md#parakeet.grouped_matmul) (variable-height ragged GEMM against shared or per-group
  weights), [`par.varlen_flash_attention`](api.md#parakeet.varlen_flash_attention).
* **`par.segmented_logsumexp(r, beta=1.0, return_weights=False)`** and
  **`par.segmented_log_softmax(r)`** compute numerically stable temperature-scaled
  segmented log-reductions (supporting negative-infinity masking and exact AD).
* **`par.nested_segmented_logsumexp(values, inner, outer)`** pools across two
  CSR offset levels directly on device with full reverse-mode AD.

---

## Histograms & scatter

### `par.scatter_add(n, idx, vals, where=None)` {#scatter_add}

Accumulate `vals[i]` into output bin `idx[i]` of length `n` (or pass a keyed
generator `((k, v) for ...)`). Compiles to thread-privatized histograms on CPU,
parallel atomics on CUDA, sibling fusion for shared `idx`, and an exact gather
adjoint under [`par.grad`](api.md#parakeet.grad). Also triggered by `np.bincount`, `np.add.at`, and
canonical `out[idx[i]] += v` loops.

### `par.scatter_reduce(n, idx, vals, op="add", where=None, init=None)` {#scatter_reduce}

Generalized scatter-reduce supporting shorthand names (`"add"`/`"sum"`,
`"mul"`/`"prod"`, `"min"`, `"max"`, `"bitand"`, `"bitor"`, `"bitxor"`,
`"assign"`) or **any user-defined binary callable** `(acc, val) -> new_acc`
(NumPy ufuncs such as `np.logaddexp`, Python lambdas, or `@par.jit` functions),
with optional `where` mask and explicit `init`. Associativity, commutativity,
canonical primitive ops, and identities are inferred from the combiner IR via
`analyze_combiner_ir` to dispatch native hardware atomics, lock-free CUDA
`atomicCAS` loops, thread-privatized multicore merges, or deterministic
sequential execution. Multiple calls sharing `(idx, where)` fuse into a single
multi-channel [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter) /
[`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter).

```python
group_max = par.scatter_reduce(n_groups, keys, vals, op="max", where=valid)
group_lse = par.scatter_reduce(n_groups, keys, vals, op=np.logaddexp)
group_or  = par.scatter_reduce(n_groups, keys, probs, op=lambda a, b: a + b - a * b, init=0.0)
```

---

## General N-D wavefront stencils & DP

### `par.wavefront` {#wavefront}

Execute causal dynamic programming or stencil recurrences along parallel
hyperplanes in rolling memory (never allocating the full grid):

* **2D / banded DP:** `par.wavefront(step_fn, shape, init_top, init_left, *,
  init_corner=None, band=None, track_max=False)` sweeps anti-diagonals
  `i + j = d` in `O(M)` rolling storage (`step_fn(top, left, diag, i, j)`).
* **General N-D stencils (rank ≥ 2):** pass explicit static `offsets=` (and
  optional hyperplane `normal=` for skewed dependence cones). Each hyperplane
  runs as an independent parallel map, keeping only as many rolling planes as
  the largest predecessor lag:

```python
@par.jit
def sweep_3d(x):
  def step(neighbors, coord):
    a, b, c = neighbors
    return x[coord] + 0.125 * (a + 2.0 * b + c)

  return par.wavefront(
    step,
    x.shape,
    0.0,
    offsets=((2, 0, 0), (0, 1, 0), (1, 0, 2)),
  )
```

### `par.batched_wavefront` & `par.soft_align` {#batched_wavefront}

<a id="soft_align"></a>

* **`par.batched_wavefront(step_fn, m_lens, n_lens, ...)`:** runs `B`
  independent variable-length 2D wavefronts in parallel across CPU threads or
  GPU lanes using a shared ring buffer.
* **`par.soft_align(scores, gap_penalty, *, temperature=1.0, band=None, local=True)`:**
  differentiable log-semiring soft alignment with `O(N)` forward memory and an
  `O(√M · N)` checkpointed VJP under [`par.grad`](api.md#parakeet.grad).

---

## Scratch & byte-parsing helpers {#specialized-data-scratch-helpers}

| Helper | Purpose |
|---|---|
| `par.fixed_list(capacity, dtype=np.float32)` | Stack-allocated, zero-`malloc` per-lane scratch list for CPU, CUDA, and Metal parallel bodies |
| [`par.split_bytes`](api.md#parakeet.split_bytes), [`par.parse_int64`](api.md#parakeet.parse_int64), [`par.parse_float32`](api.md#parakeet.parse_float32), [`par.parse_float64`](api.md#parakeet.parse_float64) | Zero-`PyObject` delimiter splitting into `RaggedArray[uint8]` and compiled ASCII numeric parsing |
| [`par.partition_by_size`](api.md#parakeet.partition_by_size), [`par.ragged_partition`](api.md#parakeet.ragged_partition), [`par.morton_order`](api.md#parakeet.morton_order), [`par.block_sparse_attention`](api.md#parakeet.block_sparse_attention) | Adaptive ragged dispatch and spatial blocking helpers |

---

**Next:** [Automatic differentiation](autodiff.md) shows how [`par.grad`](api.md#parakeet.grad),
[`par.jvp`](api.md#parakeet.jvp), [`par.vjp`](api.md#parakeet.vjp), and [`par.hvp`](api.md#parakeet.hvp) differentiate through all of these
operators — or jump to [Five-op SSA IR & tiling](primitives.md) to see the 5-op
SSA core and bufferized `Index*` primitives directly.
