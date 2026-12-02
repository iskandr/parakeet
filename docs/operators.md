# Data-parallel operators

This page covers the complete set of user-facing data-parallel operators on the
top-level `parakeet` module and shows how every one of them lowers onto
Parakeet's 7 core index-space IR primitives. Every operator works **both**
inside `@par.jit` (fusing seamlessly with NumPy and Python code) **and**
directly from ordinary Python (compiling callable arguments on demand).

## Complete operator set & IR mapping

| Goal | User-facing operator(s) | Lowered `Index*` primitive |
|---|---|---|
| Transform slices or index grids in parallel | [`par.map`](#map), [`par.imap`](#imap), [`par.parfor`](#parfor) | [`IndexMap`](primitives.md#map) |
| Pairwise or N-ary Cartesian products | [`par.allpairs`](#allpairs), [`par.outer_map`](#outer_map) | [`IndexMap`](primitives.md#map) (tiles with `IndexReduce`) |
| Associative reductions & multi-field folds | [`par.reduce`](#reduce), [`par.ireduce`](#ireduce), [`par.fold`](#fold), `par.topk`, `par.topk_fold` | [`IndexReduce`](primitives.md#reduce-and-fold) |
| Prefix scans & recurrences | [`par.scan`](#scan) | [`IndexScan`](primitives.md#scan) |
| Boolean compaction & guarded reduction | [`par.filter`](#filter), [`par.filter_reduce`](#filter_reduce) | [`IndexFilter`](primitives.md#filter-and-expand) |
| 1-to-K ragged expansion & segmented ops | [`par.flatmap`](#flatmap), [`par.filter_pairs`](#filter_pairs), [segmented ops](#segmented-and-ragged-operators) | [`IndexExpand`](primitives.md#expand) (+ `IndexMap`/`IndexReduce`) |
| Histograms & indexed accumulation | [`par.scatter_add`](#scatter_add), [`par.scatter_reduce`](#scatter_reduce), `par.segmented_histogram2d` | [`IndexScatter`](primitives.md#scatter) |
| General N-D causal stencils & DP | [`par.wavefront`](#wavefront), [`par.batched_wavefront`](#batched_wavefront), [`par.soft_align`](#soft_align) | [`IndexWavefront`](primitives.md#wavefront) |
| Source-independent typed graphs & StableHLO | [`par.dsl.program`](#typed-array-programs) | Lowered to `Index*` IR or StableHLO |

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
with `par.outer_map`). Composes with `par.fold` or `np.argmin` into a tiled
kernel that never allocates the `N × M` score matrix:

```python
par.allpairs(lambda a, b: np.sum((a - b) ** np.float32(2)), X, C)
```

### `par.parfor(f, shape)` {#parfor}

Run `f(i, ...)` in parallel over `shape` for side effects on disjoint slices
(or with per-lane `par.fixed_list(capacity, dtype)` stack scratch). For pure
outputs, prefer NumPy expressions, comprehensions, `par.map`, or `par.imap`.

---

## Reductions & structured folds

### `par.reduce(f, *args, init=None, axis=None, map=None)` {#reduce}

Reduce globally (`axis=None`), along a single axis, or along a **tuple of axes**
(`axis=(1, 2)`), optionally fusing a `map=` producer.

Parakeet's [algebraic property inference](algebra.md#algebraic-property-inference)
analyzes arbitrary user combiners — not just built-in ufuncs — so associative
combiners like `np.add`, `np.maximum`, `np.logaddexp`, custom log-sum-exp
lambdas, and associative `@dataclass` or `MaskedArray` combiners automatically
run in parallel. Non-associative combiners execute sequentially left-to-right.

```python
par.reduce(np.logaddexp, logits, axis=-1)
par.reduce(np.add, x, y, map=np.multiply)  # fused dot product
par.reduce(lambda a, b: np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b))), x)
```

### `par.ireduce(f, shape, init=None, combine=np.add)` {#ireduce}

Reduce `f(i, ...)` directly over coordinate grid `shape` without allocating an
intermediate array (great for custom semirings like tropical min-plus):

```python
par.ireduce(lambda r: a[i, r] + b[r, j], k, combine=np.minimum)
```

### `par.fold(lift, merge, x, init=None, *, axis=None, indexed=False, emit=None)` {#fold}

Ordered associative reduction over multi-field tuple or `NamedTuple` states:

* `lift` maps each element (or `(value, idx)` when `indexed=True`) to a state.
* `merge(left, right)` combines adjacent states strictly **left-to-right**,
  preserving exact tie-breaking and NaN order.
* `emit` optionally projects the final state.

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
and structured states) compile to a 3-stage parallel prefix scan (`IndexScan`),
while affine/bilinear recurrences trigger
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
  with `init`, fuses into a zero-allocation guarded reduction (same path as
  `np.sum(x[x > 0])`).
* **`par.flatmap(count_fn, emit_fn, *xs)`:** two-pass lock-free 1-to-K ragged
  expansion returning `RaggedArray(values, offsets)`.
* **`par.filter_pairs(pred, x, y, value_fn=None)`:** compact matching pairs
  `(i, j)` into a `RaggedArray` without allocating an `N × M` mask.

### Segmented & ragged operators {#segmented-and-ragged-operators}

For `RaggedArray(values, offsets)` inputs:

* `par.segmented_map`, `par.segmented_reduce`, `par.segmented_scan`,
  `par.segmented_softmax`, `par.segmented_parfor`, `par.segmented_histogram2d`,
  `par.grouped_matmul` (variable-height ragged GEMM against shared or per-group
  weights), `par.varlen_flash_attention`.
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
adjoint under `par.grad`. Also triggered by `np.bincount`, `np.add.at`, and
canonical `out[idx[i]] += v` loops.

### `par.scatter_reduce(n, idx, vals, op="add", where=None)` {#scatter_reduce}

Associative scatter-reduce supporting `op` in `"add"`/`"sum"`, `"mul"`/`"prod"`,
`"min"`, or `"max"` (or the matching NumPy ufunc) with optional `where` mask.
Multiple calls sharing `(idx, where)` fuse into a single multi-channel
`IndexScatter`.

```python
group_max = par.scatter_reduce(n_groups, keys, vals, op="max", where=valid)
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
  `O(√M · N)` checkpointed VJP under `par.grad`.

---

## Scratch & byte-parsing helpers {#specialized-data-scratch-helpers}

| Helper | Purpose |
|---|---|
| `par.fixed_list(capacity, dtype=np.float32)` | Stack-allocated, zero-`malloc` per-lane scratch list for CPU, CUDA, and Metal parallel bodies |
| `par.split_bytes`, `par.parse_int64`, `par.parse_float32`, `par.parse_float64` | Zero-`PyObject` delimiter splitting into `RaggedArray[uint8]` and compiled ASCII numeric parsing |
| `par.partition_by_size`, `par.ragged_partition`, `par.morton_order`, `par.block_sparse_attention` | Adaptive ragged dispatch and spatial blocking helpers |

---

## Typed array programs & StableHLO export {#typed-array-programs}

When you want to build a statically shaped, source-independent array graph once
(for example dynamically in an interactive session or code generator) and run it
either through Parakeet's native pipeline or via **StableHLO / JAX PJRT**, use
`par.dsl.program`:

```python
import numpy as np
import parakeet.dsl as dsl


@dsl.program(dsl.TensorSpec((32, 8), np.float32), dsl.TensorSpec((8, 8), np.float32))
def advance(rows, weights):
  return dsl.for_loop(4, lambda i, state, w: (state @ w).tanh(), rows, weights)


rows = np.ones((32, 8), dtype=np.float32)
weights = np.eye(8, dtype=np.float32)

native_out = advance(rows, weights)                      # Parakeet Index* IR -> CPU/GPU
hlo_text = advance.stablehlo()                           # StableHLO MLIR text
hlo_out = advance(rows, weights, backend="stablehlo")    # optional JAX PJRT execution
```

`TensorSpec` validates shapes, broadcast extents, contraction dimensions, and
reduction axes (`bool_`, `int32`, `int64`, `float32`, `float64`) at graph
construction time. Bounded `dsl.for_loop` accepts either a static integer or a
runtime scalar `int32` bound and requires a shape-preserving carry state.

---

**Next:** [Automatic differentiation](autodiff.md) shows how `par.grad`,
`par.jvp`, `par.vjp`, and `par.hvp` differentiate through all of these
operators — or jump to [Index-space IR & tiling](primitives.md) to see the 7
underlying `Index*` primitives directly.
