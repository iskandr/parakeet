# Operators & compilation walkthrough

How Parakeet lowers Python and NumPy into eight coordinate-driven `Index*`
primitives, why that basis is minimal, and how real kernels compile end to end.

**On this page:**
[Why an operator algebra](#why-compile-through-an-operator-algebra) ·
[What `Index` means](#what-the-index-prefix-means) ·
[The operator basis](#why-this-set) ·
[All eight operators](#the-eight-operators) ·
[Worked walkthroughs](#worked-end-to-end-compilation-walkthroughs) ·
[Inspecting your own functions](#inspecting-your-own-functions)

## Why compile through an operator algebra?

NumPy is fast on a single call, but composing operations hits two walls:

* **Wasted memory traffic:** `np.tanh(x * a) + b` sweeps RAM three times and
  allocates two temporaries; four lines of attention allocate three `O(T²)`
  matrices.
* **Slow custom loops:** anything outside a built-in ufunc (pairwise search,
  custom folds, dynamic programming, tree splits) either blows up memory via
  broadcasting or drops into CPython.

Traditional compilers flatten array code into C `for`-loops and then try to
recover parallelism and cache reuse via fragile dependence analysis. Parakeet
takes the opposite approach: it keeps array programs in **algebraic operator
form** until the final lowering step, so fusion, tiling, and differentiation
stay small, sound algebraic rewrites.

---

## What does the `Index` prefix mean? {#what-the-index-prefix-means}

At the Python surface, operators are **array-driven**: `par.map(f, X)` iterates
over `X`, `X[:, None] - Y[None, :]` broadcasts shapes, `X.T` permutes axes, and
`X[::2]` strides. Optimizing array-driven nodes directly would require a
combinatorial explosion of fusion rules (`Map ∘ Transpose`, `Reduce ∘ Broadcast`,
`Map ∘ Slice`, …).

During [elaboration](internals.md#2-elaboration), Parakeet **indexifies** every
array expression into a **coordinate-driven** `Index*` primitive:

* **No input array operands:** an `Index*` node takes only an integer
  coordinate box `shape = (N₀, N₁, …)` and a body parameterized by integer
  indices `(i, j, …)` that read whatever buffers they need (`A[i, k]`, `B[k, j]`).
* **Views vanish:** broadcasting, transposes, slices, comprehensions, and
  `allpairs` collapse into plain integer index arithmetic before any optimizer
  pass runs.

<figure markdown="span">
  ![Indexification collapses diverse array-driven Python and NumPy operations into coordinate-driven IndexMap and IndexReduce primitives](assets/diag-indexification.svg)
  <figcaption><strong>Figure 1.</strong> Indexification normalizes broadcasting, transposes, slices, comprehensions, and explicit <code>par.*</code> calls into coordinate-driven <code>IndexMap</code> and <code>IndexReduce</code> primitives.</figcaption>
</figure>

One fusion rule (`IndexMap` into `IndexReduce`) then handles `np.sum(x * x)`,
`np.sum(x.T[::2])`, `a @ b.T`, `np.einsum`, and broadcasting 1-NN with zero
special cases.

---

## A minimal, fundamental operator basis {#why-this-set}

Parakeet's IR has **six mathematically irreducible primitives** that partition
array computation by **data-dependence topology** and **output cardinality**,
plus one `0/1` boolean shortcut (`IndexFilter`) and one optimizer-derived
blocking schedule (`IndexTile`).

<figure markdown="span">
  ![Parakeet index-space operator basis: six irreducible dependence patterns, IndexFilter shortcut, and IndexTile schedule](assets/diag-operator-basis.svg)
  <figcaption><strong>Figure 2.</strong> Parakeet's index-space operator basis: six irreducible dependence patterns (green &amp; blue), the <code>0/1</code> boolean shortcut <code>IndexFilter</code>, and the optimizer-derived blocking schedule <code>IndexTile</code> (amber).</figcaption>
</figure>

### Generality, ragged inputs, and tiling at a glance

Because Parakeet indexifies array expressions during elaboration, **none of the
eight operators take array operands directly**. Each operator takes only an
integer index box `shape` and a body that reads arbitrary `k` buffers (and
ragged CSR slices `offsets[i]..offsets[i+1]`) via `Load(buf, addr)`. As a
result, multi-input and ragged computations work inside every operator with no
special arity or ragged variants.

| Operator | Dimensionality | `k` inputs / ragged inputs | Tiling & blocking | Basis role |
|---|---|---|---|---|
| [`IndexMap`](#map) | Arbitrary N-D (`shape = (N₀, N₁, …)`) | Any `k` buffers, any rank, ragged CSR indexing | Wrapped in `IndexTile` when enclosing a reduction or pairwise fold | **Irreducible.** Pure 0-dependency 1-to-1 grid |
| [`IndexReduce`](#reduce-and-fold) | Arbitrary N-D, multi-`Fold`, multi-`Carry`, optional `where` | Any `k` buffers / ragged slices | K-tiled, `2×4` register-jammed, L1-strip interchanged, GPU shared-memory & warp-reduced | **Irreducible.** Collapses N-D box to scalar/tuple state in `O(1)` registers |
| [`IndexScan`](#scan) | 1-D prefix (`n`); nests inside `IndexMap` for N-D axes | Any `k` buffers / ragged slices | 3-stage parallel chunk scan; affine/bilinear loops tiled into chunked GEMMs | **Irreducible.** Linear `0..i` prefix chain |
| [`IndexScatter`](#scatter) | Arbitrary N-D source `shape`, multi-channel (`+`, `*`, `min`, `max`, `=`), optional `where` | Any `k` buffers / ragged slices | Thread-privatized partial buffers on CPU/GPU when `dest_size` fits budget; sequential fallback otherwise | **Irreducible.** Irregular colliding writes (and exact AD adjoint of gather `x[idx]`) |
| [`IndexWavefront`](#wavefront) | 2-D `(m, n)` anti-diagonal DP, optional `band`, multi-field state | Any `k` buffers | Parallel along anti-diagonals in `O(m)` rolling rings (not yet 2-D cache-tiled) | **Irreducible class (currently 2-D).** Multi-axis causal DP (`(i-1,j)`, `(i,j-1)`, `(i-1,j-1)`) |
| [`IndexExpand`](#expand) | 1-D outer domain `n`, multi-output flat CSR `RaggedArray` | Any `k` buffers; primary producer/consumer of `RaggedArray` | Two-pass parallel count -> prefix sum -> parallel fill | **Irreducible for 1-to-K ragged output.** Variable-length compaction (`flatmap`, 1-clause ragged comprehensions; 2-clause read-to-k-mer comprehensions use an equivalent `IndexMap` + `cumsum` + `IndexMap` expansion) |
| [`IndexFilter`](#filter-and-expand) | 1-D (`[0, n)`) boolean predicate -> `int64` indices + `count` | Any `k` buffers | Two-pass parallel chunk count + prefix-sum compaction | **`0/1` shortcut of `IndexExpand`.** Kept explicit so `Filter ∘ Filter -> p ∧ q` and `Filter ∘ Reduce -> IndexReduce(where=...)` fire cheaply |
| [`IndexTile`](#tile) | Arbitrary N-D blocking (`tile_shape` with `None` for untiled axes) + `TileStage` scratch | Any `k` staged operands/prologues, any rank | *Is* the tiling representation (`level = "cache" | "shared" | "register"`) | **Derived locality schedule** over `IndexMap` + `IndexReduce` (carries GPU `SharedTilePlan` / `MonoidalTilePlan` metadata for CUDA/Metal codegen) |

### Why tiling has its own IR node (`IndexTile`)

Tiling is a **schedule**, not a new mathematical operation: every `IndexTile`
computes the exact same values as its untiled `IndexMap` / `IndexReduce` body.
Parakeet keeps `IndexTile` explicit in the IR for two reasons:

1. **Scratch staging (`TileStage`):** Tiling pays off by loading a reused tile
   of inputs (or a fused prologue like `relu(A[i, k])`) once into CPU L1 cache
   or GPU `__shared__` / `threadgroup` memory and reusing it across all `(i, j)`
   in the tile. A plain strip-mined loop has no structured place to hoist that
   cooperative tile load and barrier.
2. **Multi-level composition:** Because `IndexTile.body` holds ordinary
   operator IR, cache blocking (`level="cache"`), GPU shared memory
   (`level="shared"`), and register jamming (`level="register"`) nest cleanly
   before lowering to loops.

### When Parakeet can (and cannot) tile

**Parakeet can tile:**

* **Map-of-reduction (`tiling.py`):** any `IndexMap` of rank `>= 2` wrapping
  one `IndexReduce` (any reduction rank, any number of folds, straight-line
  prologue/epilogue) where operands have reusable indices (`A[i, k]`
  independent of `j`, `B[k, j]` independent of `i`, or `k`-only vectors) above
  `MIN_STATIC_SIZE = 256` (or dynamic sizes). Also **reduction interchange**
  when the inner reduction is strided and the outer map's last axis is
  unit-stride (`np.sum(X, axis=0)`).
* **Ordered pairwise folds (`pairwise_fold.py`):** `IndexMap` wrapping an
  ordered `IndexReduce` (`argmin`, `topk_fold`, `par.fold`) over an inner score
  map, tiled into `(query_strip, ref_tile)` blocks merged strictly
  left-to-right with zero `Q × R` allocation.
* **Rescaled-monoid reductions (`monoid_tile.py`):** multi-pass row
  normalizations (`max` -> `exp(x - max)` -> `sum` -> weighted sum, such as
  attention, Gaussian RBF, LogSumExp, and linear cross-entropy) merged via an
  associative `(m, l, O)` monoid in one SRAM pass.
* **Chunkwise scans (`tile_scan.py`):** affine (`s = a*s + b`) and bilinear
  matrix-state recurrences split into parallel chunks.

**Parakeet cannot tile (today):**

* **Non-associative or impure reductions:** arbitrary user `par.reduce` whose
  combiner is not proved associative, or bodies with array stores / unhoistable
  checks inside the reduction.
* **Zero-reuse elementwise maps:** pure 1-to-1 `IndexMap`s (`y = a + b`) gain
  nothing from tiling.
* **Irregular data-dependent inner loads:** indirect gathers (`A[idx[i], k]`)
  that break rectangular tile bounds.
* **2-D wavefront DP (`IndexWavefront`):** currently uses 1-D rolling
  anti-diagonal rings rather than 2-D cache-blocked diamond tiles.
* **Unrelated sibling reductions inside one `IndexMap`** that do not match a
  monoidal or row-pipeline pattern.

---

## The eight operators: traversal, generation, and contours {#the-eight-operators}

### 1. `IndexMap`: independent N-D grid {#map}

* **Dependence & shape:** `0` inter-cell dependencies; arbitrary N-D `1-to-1` output grid (all coordinates sit on wave `t = 0`).
* **Rewrites unlocked:** vertical chain fusion (`np.tanh(x * a) + b`), sibling merging (`sin(x), cos(x)`), nested map flattening, and CUDA horizontal batching.
* **Triggers:** NumPy ufuncs, broadcasting, slices, `np.where`, comprehensions, `@` / `einsum` outer grid, [`par.map`](operators.md#map), [`par.imap`](operators.md#imap), [`par.allpairs`](operators.md#allpairs), [`par.outer_map`](operators.md#outer_map), [`par.parfor`](operators.md#parfor).

<figure markdown="span">
  ![IndexMap traversal and generation contour: independent parallel N-D grid](assets/op-index-map.svg)
  <figcaption><strong>Figure 3.</strong> <code>IndexMap</code>: every coordinate <code>(i, j)</code> sits on the same parallel wave (<code>t = 0</code>) and generates <code>out[i, j]</code> independently.</figcaption>
</figure>

### 2. `IndexReduce`: N-D axis collapse, multi-`Carry` folds & guarded reductions {#reduce-and-fold}

* **Dependence & shape:** collapses an arbitrary N-D box into one or more scalar accumulators (`folds`), each optionally carrying extra [monoid](algebra.md#what-is-a-monoid) state fields (`Carry`) and an optional `where` predicate guard.
* **Execution:** associative combiners (`+`, `*`, `min`, `max`, bitwise) run as an `O(log K)` parallel tree; ordered `Carry` folds (`argmin`, Welford variance, [`par.fold`](operators.md#fold)) stream in `O(1)` registers and merge strictly left-to-right to keep exact tie and NaN semantics.
* **Triggers:** `sum`, `prod`, `min`, `max`, `mean`, `var`, `argmin`, `argmax`, inner dot of `@` / `einsum`, [`par.reduce`](operators.md#reduce), [`par.ireduce`](operators.md#ireduce), [`par.fold`](operators.md#fold), `par.topk_fold`.

<figure markdown="span">
  ![IndexReduce traversal contour: parallel binary reduction tree vs ordered left-to-right carry](assets/op-index-reduce.svg)
  <figcaption><strong>Figure 4.</strong> <code>IndexReduce</code>: associative combiners collapse in an <code>O(log K)</code> parallel tree (left), while ordered <code>Carry</code> folds merge left-to-right to preserve exact tie and NaN semantics (right).</figcaption>
</figure>

### 3. `IndexScan`: running prefixes & recurrences {#scan}

* **Dependence & shape:** 1D causal prefix chain `y[i] = x₀ ⊕ … ⊕ xᵢ` with a fused `emit` block (`np.cumsum(x) * 2 + 1` in one pass); multi-axis scans compose cleanly by nesting `IndexScan` inside an outer `IndexMap`.
* **Execution:** associative combiners run a 3-stage parallel chunk scan (local scan → chunk-totals scan → parallel offset add); affine and bilinear `for t:` loops rewrite via [chunkwise state-space duality](algebra.md#chunkwise-state-space-duality).
* **Triggers:** `np.cumsum`, `np.cumprod`, affine/bilinear `for t in range(T):` loops, [`par.scan`](operators.md#scan).

<figure markdown="span">
  ![IndexScan traversal contour: causal prefix chain and 3-stage parallel chunk scan](assets/op-index-scan.svg)
  <figcaption><strong>Figure 5.</strong> <code>IndexScan</code>: logical left-to-right prefix dependence executes via a 3-stage parallel chunk scan (or chunked GEMMs via chunkwise state-space duality for affine/bilinear recurrences).</figcaption>
</figure>

### 4. `IndexFilter`: `0/1` boolean compaction shortcut {#filter-and-expand}

* **Dependence & shape:** `0/1` specialization of `IndexExpand` that evaluates `pred(i) ∈ {0, 1}` in parallel, prefix-sums kept counts, and compacts matching indices in order (`K ≤ N`).
* **Rewrites unlocked:** merges chained filters (`Filter ∘ Filter → p ∧ q`) and folds `Filter ∘ Reduce` (`np.sum(x[x > 0])`) directly into a zero-allocation guarded `IndexReduce(where=...)`.
* **Triggers:** boolean masks `x[mask]`, `np.nonzero`, `np.flatnonzero`, [`par.filter`](operators.md#filter), [`par.filter_reduce`](operators.md#filter_reduce), `par.split_bytes`.

<figure markdown="span">
  ![IndexFilter traversal contour: boolean mask compacted in order via prefix offsets](assets/op-index-filter.svg)
  <figcaption><strong>Figure 6.</strong> <code>IndexFilter</code>: evaluates <code>pred(i)</code> in parallel, computes compacted offsets via prefix sum, and writes only kept items in order.</figcaption>
</figure>

### 5. `IndexExpand`: two-pass `1-to-K` ragged emission {#expand}

* **Dependence & shape:** lock-free variable-length `1-to-K` fan-out (generalizing `IndexFilter` to any `cᵢ ≥ 0`) emitting one or more flat arrays paired with CSR `offsets` as a `RaggedArray(values, offsets)`.
* **Execution:** Pass 1 evaluates `count_fn(i)` in parallel and exclusive-scans CSR `offsets`; Pass 2 evaluates `emit_fn(i, k)` for `0 ≤ k < cᵢ` in parallel with zero locks or dynamic reallocation.
* **Triggers:** [`par.flatmap`](operators.md#flatmap), [`par.filter_pairs`](operators.md#filter_pairs), CIGAR expansion, sparse pair emission.

<figure markdown="span">
  ![IndexExpand traversal contour: count, prefix offsets, and parallel 1-to-K ragged emission](assets/op-index-expand.svg)
  <figcaption><strong>Figure 7.</strong> <code>IndexExpand</code>: two-pass lock-free 1-to-K expansion (count → CSR prefix offsets → parallel emit into <code>RaggedArray</code>).</figcaption>
</figure>

### 6. `IndexScatter`: N-D data-dependent indexed accumulation {#scatter}

* **Dependence & shape:** arbitrary N-D input domain folding one or more channels (`updates`) into data-dependent bins `buf[target] ⊕= val` via an associative combiner (`+`, `*`, `min`, `max`, `assign`), with optional `where` guard.
* **Rewrites unlocked:** algebraic transpose (adjoint) of gather `x[idx]` under [`par.grad`](autodiff.md); sibling scatters sharing `target` fuse into one pass, lowering to thread-privatized histograms on CPU and parallel `atomicAdd` on CUDA.
* **Triggers:** `np.bincount`, `np.add.at`, canonical `out[idx[i]] += v` loops, inverted `[np.sum(v[idx == b]) for b in range(n)]`, [`par.scatter_add`](operators.md#scatter_add), `par.segmented_histogram2d`.

<figure markdown="span">
  ![IndexScatter traversal contour: irregular crossing writes folding into shared destination bins](assets/op-index-scatter.svg)
  <figcaption><strong>Figure 8.</strong> <code>IndexScatter</code>: irregular data-dependent writes collide on target bins and fold via an associative <code>⊕</code> (privatized on CPU, atomic on GPU).</figcaption>
</figure>

### 7. `IndexWavefront`: anti-diagonal hyperplane recurrences {#wavefront}

* **Dependence & shape:** multi-axis causal recurrence where cell `(i, j)` reads `(i−1, j)`, `(i, j−1)`, and `(i−1, j−1)`. Sweeps anti-diagonals `d = i + j` sequentially while running all cells on each diagonal in parallel in a `3`-slot rolling ring buffer (`O(M)` RAM instead of `O(M · N)`).
* **Capabilities today:** multi-field tuple / `NamedTuple` states (e.g. 3-state affine-gap Gotoh), custom semirings, diagonal banding (`|i − j| ≤ band`), batched variable-length grids, and `O(√M · N)` checkpointed AD (`par.soft_align`).
* **N-D generalization ([Issue #116](https://github.com/iskandr/parakeet/issues/116)):** the same geometry extends directly to rank `k ≥ 2` and any causal offset cone `Δ ∈ ℕᵏ \ {0}`, running every `(k − 1)`-D hyperplane `i₀ + … + iₖ₋₁ = d` in parallel with `O(w · ∏_{j>0} Nⱼ)` rolling slices (3D MSA, 3D/4D Gauss-Seidel PDEs).
* **Triggers:** [`par.wavefront`](operators.md#wavefront), [`par.batched_wavefront`](operators.md#batched_wavefront), [`par.soft_align`](operators.md#soft_align).

<figure markdown="span">
  ![IndexWavefront traversal contour: anti-diagonal hyperplanes i+j=d with 3-neighbor causal dependencies](assets/op-index-wavefront.svg)
  <figcaption><strong>Figure 9.</strong> <code>IndexWavefront</code>: sweeps diagonal contours <code>d = i + j</code> sequentially while running all cells on each diagonal in parallel using a 3-slot rolling ring buffer.</figcaption>
</figure>

### 8. `IndexTile`: optimizer-emitted composable N-D blocking {#tile}

* **Dependence & shape:** never written by users; partitions an arbitrary N-D index space into blocks (`tile_shape`), staging input slices into explicit on-chip `TileStage` buffers (`cache`, `shared`, or `register`) and nesting ordinary operator IR (including inner `IndexTile`s).
* **Targets unified:** drives CPU L1/L2 cache blocking and `2×4` register jamming, Apple Metal `threadgroup` + `simdgroup_matrix` tiles, and NVIDIA CUDA `__shared__` double-buffered `cp.async` + TF32 `mma.sync` kernels from one IR (following [Hielscher 2013](https://cs.nyu.edu/media/publications/eric_h.pdf)).
* **Triggers:** automatic on `IndexMap` wrapping `IndexReduce` (`@`, `einsum`, tropical products, 1-NN, attention, linear cross-entropy, RBF).

<figure markdown="span">
  ![IndexTile traversal contour: coarse parallel output tiles with blocked K-strip SRAM staging](assets/op-index-tile.svg)
  <figcaption><strong>Figure 10.</strong> <code>IndexTile</code>: partitions outputs into parallel tiles and streams K-strips through fast on-chip L1 cache or GPU shared memory.</figcaption>
</figure>

---

## Worked compilation walkthroughs {#worked-end-to-end-compilation-walkthroughs}

Each walkthrough below starts from ordinary Python/NumPy and shows the exact
compiled schedule Parakeet produces. (See [Algebraic optimization](algebra.md)
for the fusion and tiling diagrams, and [Compiler architecture: Lowered IR](internals.md#lowered-ir)
for raw SSA loop IR.)

### 1. Causal self-attention (`O(T²)` NumPy → `O(T)` tiled kernel) {#walkthrough-attention}

Start from four lines of ordinary NumPy:

```python
@par.jit
def causal_attention(q, k, v):
  causal = par.imap(lambda i, j: i >= j, (q.shape[0], k.shape[0]))
  s = np.where(causal, (q @ k.T) * 0.125, -1e9)
  e = np.exp(s - np.max(s, axis=-1, keepdims=True))
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v
```

Three general passes transform this function:

1. **Indexification & delayed fusion** fold `causal`, `* 0.125`, and `np.where`
   directly into `Q @ K.T` (so no `T × T` boolean mask is ever allocated),
   leaving three `O(T²)` float buffers (`scores`, `exp_s`, `weights`).
2. **`normalize`** hoists `row_max` and `row_sum` out of the column loop so
   each row reduction runs once instead of `T` times.
3. **[Rescaled-monoid tiling](algebra.md#rescaled-monoid-tiling) + [affine tile-interval mask pruning](algebra.md#affine-tile-interval-mask-pruning)**
   recognize the softmax-weighted contraction as an associative rescaled
   [monoid](algebra.md#what-is-a-monoid) `(m, l, o)` and drop all three
   `O(T²)` buffers. `TileInterval` proves upper-triangular tiles
   (`j0 > i0 + BM - 1`) are fully masked and skips loading them, while interior
   tiles run branchless.

**Naive execution** runs 4 separate passes and allocates three `O(T²)` buffers
(`scores`, `exp_s`, `weights`). **After monoidal tiling + mask pruning**,
Parakeet runs a single parallel tiled pass with zero `O(T²)` buffers:

```python
out = np.empty((T, D), np.float32)
for i0 in parallel_range(0, T, BM):
  Q_tile = stage(q[i0 : i0 + BM])
  m, l, o = fill(-inf), fill(0.0), zeros((BM, D))

  for j0 in range(0, T, BN):
    if j0 > i0 + BM - 1:  # affine mask pruning: skip upper triangle
      continue
    K_tile = stage(k[j0 : j0 + BN])
    V_tile = stage(v[j0 : j0 + BN])
    full = j0 + BN - 1 <= i0  # interior -> branchless
    m, l, o = monoid_step(m, l, o, Q_tile, K_tile, V_tile, full)

  out[i0 : i0 + BM] = o / l[:, None]
```

Verify what fired with `par.show_rewrite(causal_attention, q, k, v).summary()`
(see [Rewrite rules catalog](rewrites.md)):

```text
Parakeet Algebraic Rewrite Report for `causal_attention`
  Laws triggered : Rescaled Semiring Monoid Tile Fusion, Affine Tile-Interval Mask Pruning
  Monoidal plans : flash_monoid
  Operators      : IndexMap 5 -> 1 | IndexTile 1 | IndexScatter 0 -> 0 | Carry folds 0
```

---

### 2. Exact 1-NN (broadcasting NumPy → tiled pairwise fold) {#walkthrough-1nn}

```python
@par.jit
def nearest(x, y):
  delta = x[:, None, :] - y[None, :, :]
  d2 = np.sum(delta ** 2, axis=2)
  return np.argmin(d2, axis=1)
```

[Indexification](#what-the-index-prefix-means) turns the 3D broadcast `delta`
and squared sum `d2` directly into index expressions inside `argmin`, eliminating
both the `(Q, R, D)` difference tensor and `(Q, R)` distance matrix.
**[Ordered pairwise fold tiling](algebra.md#ordered-pairwise-folds-and-privatized-scatter)**
then blocks the search into `16 × 128` L1/SRAM score tiles merged strictly
left-to-right so ties and NaNs keep NumPy's exact first-index rule:

Naive NumPy allocates `(Q, R, D)` and `(Q, R)` buffers. Parakeet compiles the
same expression into an `8 KiB` L1 (or `16 KiB` GPU SRAM) tiled fold:

```python
out = np.empty(Q, np.int64)
for q0 in parallel_range(0, Q, 16):
  best_d, best_j = fill(+inf), zeros(16, np.int64)
  for r0 in range(0, R, 128):  # ordered in r0
    tile = microtile_2x4(x[q0 : q0 + 16], y[r0 : r0 + 128])
    best_d, best_j = merge_ordered(best_d, best_j, tile, r0)
  out[q0 : q0 + 16] = best_j
```

On CUDA and Metal, the same pass emits a 2-stage schedule: Stage 1 computes
`16 KiB` shared-memory tiles and writes `O(Q · #tiles)` partial winners; Stage 2
merges partial winners in global reference order.

---

### 3. Boolean masking → zero-allocation `FilterReduce` {#walkthrough-filter}

```python
@par.jit
def pos_sum(x):
  return np.sum(x[x > 0.0])
```

Because the compacted index array has no other consumer and `add` has identity
`0.0`, **`filter fusion`** collapses `IndexFilter` + `IndexReduce` into a single
guarded parallel reduction with zero allocation and no gather bounds check:

Instead of allocating a compacted index list and reading `x` twice, Parakeet
emits one guarded parallel reduction:

```python
partials = parallel_chunks(N)
for chunk in partials:
  acc = 0.0
  for i in chunk:
    if x[i] > 0.0:
      acc += x[i]
total = sum(partials)
```

---

## Inspecting your own functions

```python
import parakeet as par

# 1. Summary of algebraic laws triggered and operator counts
print(par.show_rewrite(causal_attention, q, k, v).summary())

# 2. Generated C and GPU kernel source
spec = causal_attention.specialize(q, k, v)
print(spec.source)  # host C
print(spec.kernels)  # CUDA or Metal kernels
```

**Next:** [Algebraic optimization](algebra.md) explains the six mathematical identities
that eliminate `O(N²)` memory, parallelize `O(T)` recurrences, and rematerialize
gradients without quadratic tapes.
