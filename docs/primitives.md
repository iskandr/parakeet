# Operators & compilation walkthrough

## Why compile through an operator algebra?

NumPy is fast on any single operation because each call drops into compiled C
or Fortran. The bottleneck shows up when you **compose** operations:

* **Streaming expressions allocate and re-read memory.** A one-line formula
  like `np.tanh(x * a) + b` makes three sweeps over RAM and allocates two
  temporary arrays. A four-line attention function allocates three `O(T²)`
  matrices.
* **Custom algorithms fall back to Python.** Anything that does not fit a
  single NumPy ufunc (pairwise distances, custom folds, banded DP, tree splits)
  either explodes memory with broadcasting or drops into a slow CPython loop.

Traditional compilers lower array code straight into nested C `for`-loops and
then try to *re-discover* parallelism, associativity, and cache reuse through
fragile loop-nest dependence analysis. Introduced at
[USENIX HotPar '12](https://www.usenix.org/conference/hotpar12/workshop-program/presentation/rubinsteyn)
and in the [PyData Boston '13](https://vimeo.com/73895275) and
[PyData NYC '13](https://vimeo.com/79556629) talks—and formalized in the NYU
PhD theses of
[Eric Hielscher (2013)](https://cs.nyu.edu/media/publications/eric_h.pdf) and
[Alex Rubinsteyn (2014)](https://cs.nyu.edu/media/publications/rubinsteyn_alex.pdf)—Parakeet
does the opposite: **it keeps array programs in algebraic operator form until
the final lowering step.** Because independence, associativity, and data reuse
stay explicit in the IR, fusion, cache/GPU tiling, and differentiation become
small, sound algebraic rewrites.

---

## What does the `Index` prefix mean? {#what-the-index-prefix-means}

In compiler output (`par.show_rewrite`, `spec.operators`), internal primitives
carry an `Index` prefix: `IndexMap`, `IndexReduce`, `IndexScan`, `IndexFilter`,
`IndexExpand`, `IndexScatter`, `IndexWavefront`, and `IndexTile`.

Why not just `Map` and `Reduce`?

At the Python surface, operators are **array-driven**: `par.map(f, X)` iterates
over elements of `X`, `par.allpairs(f, X, Y)` takes pairs of slices,
`X[:, None] - Y[None, :]` broadcasts shapes, `X.T` permutes axes, and `X[::2]`
strides. If the optimizer worked directly on array-driven nodes, it would need
separate fusion and tiling rules for every combination (`Map ∘ Transpose`,
`Reduce ∘ Broadcast`, `Reduce ∘ AllPairs`, `Map ∘ Slice`, …).

Instead, elaboration **indexifies** every array expression into a
**coordinate-driven** operator:

* An `Index*` node takes **no input arrays of its own**—only a rectangular
  integer coordinate box `shape = (N₀, N₁, …)` and a body parameterized by
  integer coordinates `(i, j, …)` that explicitly indexes whatever arrays it
  needs (`A[i, k]`, `B[k, j]`).
* **Broadcasting, transposes, slices, views, comprehensions, and `allpairs`
  vanish into simple index expressions** before any middle-end pass runs.

<figure markdown="span">
  ![Indexification collapses diverse array-driven Python and NumPy operations into coordinate-driven IndexMap and IndexReduce primitives](assets/diag-indexification.svg)
  <figcaption><strong>Figure 1.</strong> Indexification normalizes broadcasting, transposes, slices, comprehensions, and explicit <code>par.*</code> calls into coordinate-driven <code>IndexMap</code> and <code>IndexReduce</code> primitives.</figcaption>
</figure>

That single normalization is why one fusion pass (`IndexMap` into `IndexReduce`)
automatically handles `np.sum(x * x)`, `np.sum(x.T[::2])`, `a @ b.T`,
`np.einsum('ij,jk->ik', a, b)`, and `np.argmin(np.sum((x[:, None] - y[None, :])**2, axis=2), axis=1)`
without a single special case for broadcasting or transposes.

---

## Why this exact set of core operators? {#why-this-set}

Everything you write in NumPy, Python, or `par.*` lowers into **seven source
primitives** (`IndexMap`, `IndexReduce`, `IndexScan`, `IndexFilter`,
`IndexExpand`, `IndexScatter`, `IndexWavefront`), and the locality optimizer
introduces an **eighth (`IndexTile`)** when blocking reductions for cache or
GPU shared memory.

This set is not arbitrary—it partitions array computation by **data-dependence
topology** (which coordinates depend on which) and **output cardinality**
(1-to-1, N-to-1, 1-to-K, or irregular writes). Several primitives *can* be
defined mathematically in terms of others, and Parakeet keeps them distinct
strictly when doing so unlocks a cleaner algebraic rewrite or lower memory
footprint:

| Primitive | Dependence & output shape | Can it be defined via another primitive? | Why Parakeet keeps it distinct |
|---|---|---|---|
| `IndexMap` | 0 dependencies · 1-to-1 N-D grid | Bijective `IndexScatter` (or 1D `IndexExpand` with `cᵢ = 1`) | Expresses pure shape-preserving parallelism directly for vertical & sibling fusion |
| `IndexReduce` | N-to-1 collapse along axes | Mathematically the final element of `IndexScan` | Discarding intermediate prefixes enables `O(1)` register accumulators, unordered tree reductions, and cache/SRAM tiling |
| `IndexScan` | 1D causal prefix chain (`0..i`) | **Irreducible** to `IndexMap` without `O(N²)` work | Captures all linear recurrences (`cumsum`, EMA, IIR, Mamba-2) with 3-stage parallel scans and Law 4 chunked GEMMs |
| `IndexFilter` | Boolean compaction (`K ≤ N`) | **Special case of `IndexExpand`** with count `cᵢ ∈ {0, 1}` | Boolean predicates enable `Filter ∘ Filter` conjunction (`p ∧ q`) and zero-allocation `Filter ∘ Reduce` guarded loops |
| `IndexExpand` | Variable 1-to-K ragged fan-out | **Irreducible** to fixed-shape `IndexMap` | Lock-free two-pass count → prefix-sum → emit for `RaggedArray` outputs (tokenizers, CIGAR expansion, sparse pairs) |
| `IndexScatter` | Data-dependent colliding writes | **Irreducible** without `O(N·B)` dense indicator matrix | Algebraic transpose (adjoint) of gather `x[idx]`; compiles to CPU privatized histograms and GPU atomics |
| `IndexWavefront` | Multi-axis causal recurrences | **Irreducible** to `IndexMap` or 1D `IndexScan` | Schedules anti-diagonal hyperplanes in parallel with `O(M)` rolling memory instead of `O(M·N)` DP tables |
| `IndexTile` | Blocked `Map(Reduce)` schedule | **Derived** by the optimizer over `IndexMap` + `IndexReduce` | Makes cache/SRAM staging and hardware matrix units explicit in one target-independent IR |

---

## The eight operators: traversal, generation, and contours {#the-eight-operators}

### 1. `IndexMap` — independent N-D grid {#map}

Evaluates a pure body independently at every coordinate of an N-D box. Because
there are zero inter-cell dependencies, all coordinates sit on contour `t = 0`:
vertical chains collapse (`np.tanh(x * a) + b`), sibling maps merge
(`sin(x), cos(x)`), and nested maps flatten into one parallel grid.

* **NumPy / Python:** ufuncs, broadcasting, slices, `np.where`, comprehensions, `@` / `einsum` outer grid
* **`par.*`:** `par.map`, `par.each`, `par.imap`, `par.allpairs`, `par.outer_map`, `par.parfor`

<figure markdown="span">
  ![IndexMap traversal and generation contour: independent parallel N-D grid](assets/op-index-map.svg)
  <figcaption><strong>Figure 2.</strong> <code>IndexMap</code>: every coordinate <code>(i, j)</code> sits on the same parallel wave (<code>t = 0</code>) and generates <code>out[i, j]</code> independently.</figcaption>
</figure>

### 2. `IndexReduce` — axis collapse & ordered folds {#reduce-and-fold}

Combines values across a reduction box into scalar accumulators. Associative
combiners (`+`, `*`, `min`, `max`, bitwise ops) split across threads and SIMD
lanes in an `O(log K)` binary reduction tree; structured `Carry` state
(`argmin`, Welford variance, `par.fold`) streams in `O(1)` registers and merges
tiles in strict left-to-right order so first-index ties and NaNs stay exact.

* **NumPy / Python:** `sum`, `prod`, `min`, `max`, `mean`, `var`, `argmin`, `argmax`, inner dot of `@` / `einsum`
* **`par.*`:** `par.reduce`, `par.ireduce`, `par.fold`, `par.topk_fold`

<figure markdown="span">
  ![IndexReduce traversal contour: parallel binary reduction tree vs ordered left-to-right carry](assets/op-index-reduce.svg)
  <figcaption><strong>Figure 3.</strong> <code>IndexReduce</code>: associative combiners collapse in an <code>O(log K)</code> parallel tree (left), while ordered <code>Carry</code> folds merge left-to-right to preserve exact tie and NaN semantics (right).</figcaption>
</figure>

### 3. `IndexScan` — running prefixes & recurrences {#scan}

Computes running prefixes `y[i] = x₀ ⊕ … ⊕ xᵢ` along an axis. Associative
combiners execute as a 3-stage parallel chunk scan (local scan → chunk-totals
scan → parallel offset add), consumer maps fuse directly into `emit`
(`np.cumsum(x) * 2 + 1` in one pass), and affine/bilinear `for t:` loops
rewrite via [Law 4 chunkwise duality](algebra.md#law-4-chunkwise-state-space-duality).

* **NumPy / Python:** `np.cumsum`, `np.cumprod`, affine/bilinear `for t in range(T):` loops
* **`par.*`:** `par.scan`

<figure markdown="span">
  ![IndexScan traversal contour: causal prefix chain and 3-stage parallel chunk scan](assets/op-index-scan.svg)
  <figcaption><strong>Figure 4.</strong> <code>IndexScan</code>: logical left-to-right prefix dependence executes via a 3-stage parallel chunk scan (or Law 4 chunked GEMMs for affine/bilinear recurrences).</figcaption>
</figure>

### 4. `IndexFilter` — boolean predicate compaction {#filter-and-expand}

Evaluates a boolean predicate `pred(i) ∈ {0, 1}` across an index domain,
computes destination positions via prefix sum, and compacts kept items into a
dense output of length `K ≤ N`. Although mathematically a `0/1` special case of
`IndexExpand`, keeping `IndexFilter` explicit lets the optimizer fuse chained
filters (`Filter ∘ Filter → p ∧ q`) and collapse `Filter ∘ Reduce`
(`np.sum(x[x > 0])`) into a zero-allocation guarded loop.

* **NumPy / Python:** boolean masks `x[mask]`, `np.nonzero`, `np.flatnonzero`, delimiter splitting
* **`par.*`:** `par.filter`, `par.filter_reduce`, `par.split_bytes`

<figure markdown="span">
  ![IndexFilter traversal contour: boolean mask compacted in order via prefix offsets](assets/op-index-filter.svg)
  <figcaption><strong>Figure 5.</strong> <code>IndexFilter</code>: evaluates <code>pred(i)</code> in parallel, computes compacted offsets via prefix sum, and writes only kept items in order.</figcaption>
</figure>

### 5. `IndexExpand` — two-pass 1-to-K ragged emission {#expand}

Generalizes `IndexFilter` to arbitrary variable-length emission without locks or
serial dynamic resizing: Pass 1 evaluates `count_fn(i) ≥ 0` in parallel and
prefix-sums counts into CSR `offsets`; Pass 2 evaluates `emit_fn(i, k)` for
`0 ≤ k < cᵢ` in parallel straight into a `RaggedArray(values, offsets)`.

* **NumPy / Python:** variable-length expansion, sparse pair emission
* **`par.*`:** `par.flatmap`, `par.filter_pairs`

<figure markdown="span">
  ![IndexExpand traversal contour: count, prefix offsets, and parallel 1-to-K ragged emission](assets/op-index-expand.svg)
  <figcaption><strong>Figure 6.</strong> <code>IndexExpand</code>: two-pass lock-free 1-to-K expansion (count → CSR prefix offsets → parallel emit into <code>RaggedArray</code>).</figcaption>
</figure>

### 6. `IndexScatter` — data-dependent indexed accumulation {#scatter}

Accumulates values associatively into data-dependent destination bins
(`out[idx[i]] ⊕= val[i]`). `IndexScatter` is the algebraic transpose (adjoint)
of gather (`x[idx]`) under `par.grad`. Sibling scatters sharing an index array
merge into a single pass, lowering to thread-privatized histograms on CPU and
parallel `atomicAdd` on CUDA GPUs.

* **NumPy / Python:** `np.bincount`, `np.add.at`, `for i: out[idx[i]] += v`, inverted `[np.sum(v[idx == b]) for b in range(n)]`
* **`par.*`:** `par.scatter_add`, `par.segmented_histogram2d`

<figure markdown="span">
  ![IndexScatter traversal contour: irregular crossing writes folding into shared destination bins](assets/op-index-scatter.svg)
  <figcaption><strong>Figure 7.</strong> <code>IndexScatter</code>: irregular data-dependent writes collide on target bins and fold via an associative <code>⊕</code> (privatized on CPU, atomic on GPU).</figcaption>
</figure>

### 7. `IndexWavefront` — anti-diagonal hyperplane recurrences {#wavefront}

Schedules multi-axis dynamic programming recurrences along parallel
anti-diagonals `d = i + j` in `O(M)` rolling memory whenever cell `(i, j)`
depends on its causal neighbors `(i−1, j)`, `(i, j−1)`, and `(i−1, j−1)`—never
allocating the full `M × N` DP table. Supports multi-field tuple / `NamedTuple`
states (such as 3-state Gotoh affine-gap alignment), custom semirings, diagonal
banding, and checkpointed reverse-mode AD (`par.soft_align`).

**Generalizing wavefronts to 3D, 4D, and arbitrary recurrences:** Today,
`par.wavefront` and `IndexWavefront` are specialized to **2D** grids with the
3-neighbor `(top, left, diag)` stencil. The underlying geometry generalizes
directly to **arbitrary rank `k ≥ 2`** and **general causal stencil cones**:
for any set of non-negative causal offsets `Δ ∈ ℕᵏ \ {0}`, all cells on the
`(k − 1)`-dimensional hyperplane `i₀ + i₁ + … + iₖ₋₁ = d` are mutually
independent and execute in parallel, collapsing memory from `O(∏ Nⱼ)` to
`O(w · ∏_{j>0} Nⱼ)` rolling slices (covering 3D multiple-sequence alignment,
3D/4D Gauss-Seidel PDE sweeps, and general wavefront recurrences). This
generalization is tracked in [Issue #116](https://github.com/iskandr/parakeet/issues/116).

* **NumPy / Python:** banded & anti-diagonal 2D recurrences, semiring sequence alignment
* **`par.*`:** `par.wavefront`, `par.batched_wavefront`, `par.soft_align`

<figure markdown="span">
  ![IndexWavefront traversal contour: anti-diagonal hyperplanes i+j=d with 3-neighbor causal dependencies](assets/op-index-wavefront.svg)
  <figcaption><strong>Figure 8.</strong> <code>IndexWavefront</code>: sweeps diagonal contours <code>d = i + j</code> sequentially while running all cells on each diagonal in parallel using a 3-slot rolling ring buffer.</figcaption>
</figure>

### 8. `IndexTile` — optimizer-emitted locality blocking {#tile}

Following [Hielscher (2013)](https://cs.nyu.edu/media/publications/eric_h.pdf),
users never write `IndexTile` directly: middle-end passes rewrite `IndexMap`
wrapping `IndexReduce` (`@`, `einsum`, 1-NN, attention, CCE, RBF) into nested
`IndexTile` operators with explicit `TileStage` buffers—driving CPU L1/L2 cache
blocking, `2×4` register jamming, GPU `__shared__` / `threadgroup` memory,
Metal `simdgroup_matrix`, and CUDA TF32 `mma.sync` from one IR.

<figure markdown="span">
  ![IndexTile traversal contour: coarse parallel output tiles with blocked K-strip SRAM staging](assets/op-index-tile.svg)
  <figcaption><strong>Figure 9.</strong> <code>IndexTile</code>: partitions outputs into parallel tiles and streams K-strips through fast on-chip L1 cache or GPU shared memory.</figcaption>
</figure>

<figure markdown="span">
  ![Vertical, filter-reduce, and sibling fusion collapse memory passes](assets/diag-fusion.svg)
  <figcaption><strong>Figure 10.</strong> Algebraic fusion collapses vertical chains, boolean filter-reductions, and sibling passes into single-pass loops with zero intermediate allocations.</figcaption>
</figure>

---

## Worked compilation walkthroughs {#worked-end-to-end-compilation-walkthroughs}

Each walkthrough below starts from ordinary Python/NumPy and shows the exact
compiled schedule Parakeet produces. (To inspect raw SSA loop IR, see
[Compiler architecture: Lowered IR](internals.md#lowered-ir).)

### 1. Causal self-attention (`O(T²)` NumPy → `O(T)` tiled kernel) {#walkthrough-attention}

Start from four lines of ordinary NumPy:

```python
@par.jit
def causal_attention(q, k, v):
  causal = par.imap(lambda i, j: i >= j, (q.shape[0], k.shape[0]))
  s = np.where(causal, (q @ k.T) * np.float32(0.125), np.float32(-1e9))
  e = np.exp(s - np.max(s, axis=-1, keepdims=True))
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v
```

<figure markdown="span">
  ![Causal attention compiled from 3 O(T^2) buffers to 1 tiled kernel with Law 5 block skipping](assets/diag-attention-tiling.svg)
  <figcaption><strong>Figure 11.</strong> Causal attention compiled from naive NumPy into a single monoidally tiled kernel with Law 5 upper-triangular block skipping.</figcaption>
</figure>

Three general passes transform this function:

1. **Indexification & delayed fusion** fold `causal`, `* 0.125`, and `np.where`
   directly into `Q @ K.T` (so no `T × T` boolean mask is ever allocated),
   leaving three `O(T²)` float buffers (`scores`, `exp_s`, `weights`).
2. **`normalize`** hoists `row_max` and `row_sum` out of the column loop so
   each row reduction runs once instead of `T` times.
3. **`monoidal tiling` (Law 1 + Law 5)** recognizes the softmax-weighted
   contraction as an associative rescaled monoid `(m, l, o)` and drops all three
   `O(T²)` buffers. `TileInterval` (Law 5) proves upper-triangular tiles
   (`j0 > i0 + BM - 1`) are fully masked and skips loading them, while interior
   tiles run branchless.

<div class="pk-xform" markdown>
<div class="pk-xform-col pk-xform-col--before" markdown>
<div class="pk-xform-title">Naive execution <span class="pk-xform-badge">4 passes · 3 × O(T²) buffers</span></div>

```python
scores = np.empty((T, T), np.float32)
for i in range(T):
  for j in range(T):
    dot = sum(q[i, d] * k[j, d] for d in range(D))
    scores[i, j] = dot * 0.125 if i >= j else -1e9

exp_s = np.empty((T, T), np.float32)
for i in range(T):
  row_max = max(scores[i, :])
  exp_s[i, :] = np.exp(scores[i, :] - row_max)

weights = exp_s / np.sum(exp_s, axis=1, keepdims=True)
out = weights @ v
```
</div>
<div class="pk-xform-col pk-xform-col--after" markdown>
<div class="pk-xform-title">Compiled schedule (Law 1 + Law 5) <span class="pk-xform-badge">1 pass · 0 O(T²) buffers</span></div>

```python
out = np.empty((T, D), np.float32)
for i0 in parallel_range(0, T, BM):
  Q_tile = stage(q[i0 : i0 + BM])
  m, l, o = fill(-inf), fill(0.0), zeros((BM, D))

  for j0 in range(0, T, BN):
    if j0 > i0 + BM - 1:  # Law 5: skip upper triangle
      continue
    K_tile = stage(k[j0 : j0 + BN])
    V_tile = stage(v[j0 : j0 + BN])
    full = j0 + BN - 1 <= i0  # interior -> branchless
    m, l, o = monoid_step(m, l, o, Q_tile, K_tile, V_tile, full)

  out[i0 : i0 + BM] = o / l[:, None]
```
</div>
</div>

Verify what fired with `par.show_rewrite(causal_attention, q, k, v).summary()`:

```text
Parakeet Algebraic Rewrite Report for `causal_attention`
  Laws triggered : Law 1: Rescaled Semiring Monoid Tile Fusion, Law 5: Affine Tile-Interval Mask Pruning
  Monoidal plans : flash_monoid
  Operators      : IndexMap 5 -> 1 | IndexTile 1 | IndexScatter 0 -> 0 | Carry folds 0
```

---

### 2. Exact 1-NN (broadcasting NumPy → tiled pairwise fold) {#walkthrough-1nn}

```python
@par.jit
def nearest(x, y):
  delta = x[:, None, :] - y[None, :, :]
  d2 = np.sum(delta ** np.float32(2), axis=2)
  return np.argmin(d2, axis=1)
```

<figure markdown="span">
  ![Exact 1-NN streams 16x128 score tiles in L1/SRAM with left-to-right ordered carry merge](assets/diag-pairwise-1nn.svg)
  <figcaption><strong>Figure 12.</strong> Exact 1-NN pairwise fold tiling streams 16×128 score tiles in L1/SRAM with ordered carry merges, eliminating the Q×R distance matrix.</figcaption>
</figure>

Indexification turns the 3D broadcast `delta` and squared sum `d2` directly
into index expressions inside `argmin`—eliminating both the `(Q, R, D)`
difference tensor and `(Q, R)` distance matrix. **Law 6 (`pairwise fold tiling`)**
then blocks the search into `16 × 128` L1/SRAM score tiles merged strictly
left-to-right so ties and NaNs keep NumPy's exact first-index rule:

<div class="pk-xform" markdown>
<div class="pk-xform-col pk-xform-col--before" markdown>
<div class="pk-xform-title">Naive NumPy <span class="pk-xform-badge">O(Q · R · D) + O(Q · R) RAM</span></div>

```python
delta = x[:, None, :] - y[None, :, :]  # (Q, R, D)
d2 = np.sum(delta**2, axis=2)  # (Q, R): 64 MiB
out = np.argmin(d2, axis=1)  # (Q,)
```
</div>
<div class="pk-xform-col pk-xform-col--after" markdown>
<div class="pk-xform-title">Parakeet Tiled Fold <span class="pk-xform-badge">8 KiB L1 / 16 KiB SRAM</span></div>

```python
out = np.empty(Q, np.int64)
for q0 in parallel_range(0, Q, 16):
  best_d, best_j = fill(+inf), zeros(16, np.int64)
  for r0 in range(0, R, 128):  # ordered in r0
    tile = microtile_2x4(x[q0 : q0 + 16], y[r0 : r0 + 128])
    best_d, best_j = merge_ordered(best_d, best_j, tile, r0)
  out[q0 : q0 + 16] = best_j
```
</div>
</div>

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

<div class="pk-xform" markdown>
<div class="pk-xform-col pk-xform-col--before" markdown>
<div class="pk-xform-title">Before filter fusion <span class="pk-xform-badge">2 passes · index alloc</span></div>

```python
kept = [i for i in range(N) if x[i] > 0.0]
total = sum(x[i] for i in kept)
```
</div>
<div class="pk-xform-col pk-xform-col--after" markdown>
<div class="pk-xform-title">After filter fusion <span class="pk-xform-badge">1 pass · 0 allocations</span></div>

```python
partials = parallel_chunks(N)
for chunk in partials:
  acc = 0.0
  for i in chunk:
    if x[i] > 0.0:
      acc += x[i]
total = sum(partials)
```
</div>
</div>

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
