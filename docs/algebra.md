# Algebraic optimization

Parakeet does not optimize programs by matching hardcoded neural-network layer
names ("FuseAttention", "FuseLinearCrossEntropy"). Instead, every optimization
lives at the level of [coordinate-driven array operators](primitives.md) and
follows a clean conceptual progression:

1. **Eliminate temporaries (Classical fusion):** merge producer-consumer chains,
   boolean filters, and sibling traversals into single-pass loops.
2. **Stay in fast memory (Locality tiling):** block map-of-reduction nests into
   L1/L2 cache, registers, and GPU shared memory via [`IndexTile`](primitives.md#tile).
3. **Break algebraic barriers (Associativity, distributivity, and structure):**
   overcome row-wide normalizations, multi-tensor contraction chains, serial
   recurrences, and masked or differentiated intermediates that defeat
   classical fusion alone.

**On this page:**
[Pass ordering](#pass-order) ·
[What is a monoid?](#what-is-a-monoid) ·
[Assumptions](#assumptions) ·
[Classical fusion](#stage-1-classical-fusion-eliminating-temporaries) ·
[Classical tiling](#stage-2-classical-tiling-staying-in-cache-and-sram) ·
[Algebraic barriers](#three-algebraic-walls) ·
[Associative accumulator rewrites](#associative-accumulator-rewrites) ·
[Contraction &amp; recurrence restructuring](#contraction-and-recurrence-restructuring) ·
[Structure-preserving shortcuts](#structure-preserving-shortcuts)

Because these rewrites match mathematical structure rather than library APIs,
the exact same passes accelerate Gaussian kernel regression, exact 1-NN, GBDT
histograms, and IIR filters alongside causal attention, linear cross-entropy,
and state-space models.

---

## Why passes run in this order {#pass-order}

Parakeet's middle end ([`parakeet/transforms/pipeline.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/transforms/pipeline.py);
see [Compiler pipeline](internals.md#3-middle-end-passes) for the full pass
table) is structured in phases:

```text
Phase 1 — Canonicalization & lifting
  loop lift -> dead code -> normalize -> recurrence interchange
  -> index network planning -> map distribution & private workspace tiling

Phase 2 — Classical fusion (1-to-1 / same-domain merging)
  vertical fusion -> filter fusion -> sibling fusion

Phase 3 — Algebraic barrier-breakers (associativity & distributivity rewrites)
  contraction reassociation -> monoidal tiling -> row pipeline fusion
  -> chunkwise scan -> pairwise fold tiling

Phase 4 — Locality scheduling (cache & GPU blocking)
  projected reduction tiling -> reduction interchange
  -> shared-factor tiling -> tiling -> OpSchedule
```

### Why algebraic rewrites differ from classical fusion

* **Classical fusion** never changes *what* is computed logically.
  It only inlines a producer into a consumer when every output coordinate
  `(i, j)` depends on one known coordinate of the producer (`Map -> Map`,
  `Map -> Reduce`, `Filter -> Reduce`, or sibling passes over the same grid).
* **Fusion hits a barrier** whenever a consumer needs a whole-row summary
  before it can proceed: `softmax` needs `max(row)` before `exp(x - max)`, and
  needs `sum(exp)` before dividing and multiplying by `V`. Classical vertical
  fusion cannot fuse across that row-wide barrier.
* **Algebraic barrier-breakers** use **associativity and distributivity** to
  change the algorithm itself: planning optimal factor elimination across
  multi-tensor index networks, reassociating `(A @ B) @ C` to `A @ (B @ C)`,
  replacing multi-pass softmax + matmul with a single-pass rescaled monoid
  `(m, l, O)`, splitting serial recurrences into parallel affine chunks
  `(a2*a1, a2*b1 + b2)`, and splitting ordered folds (`argmin`, `par.fold`)
  into left-to-right tile merges.

### Why the ordering matters

1. **Classical fusion runs before algebraic tiling:** it collapses chains like
   `scale * (Q @ K.T) + mask` into one clean operator and merges sibling passes
   so downstream algebraic rewrites see canonical operator patterns instead of
   fragmented chains.
2. **Contraction planning and reassociation run before monoidal tiling:**
   reordering low-rank contractions (such as latent attention
   `Q @ (K_proj @ C_kv)`) shrinks dimensions *before* SRAM tiling picks tile
   shapes.
3. **Algebraic barrier-breakers run before general tiling:**
   if general `tiling` ran first, it would eagerly tile `Q @ K.T` into a
   materialized `N × N` matrix and destroy single-pass SRAM fusion. Running
   monoidal and pairwise tiling first claims those multi-stage patterns; general
   tiling then blocks whatever standard contractions and strided reductions
   remain.

---

The private workspace tiling pass can move independent per-lane scratch storage into a bounded outer tile. It interleaves lanes at a common logical scratch index, preserves each lane’s serial recurrence and retains the full traceback where the result requires it.

## What does "monoidal" mean here? {#what-is-a-monoid}

You will see the word **monoid** throughout Parakeet's optimizer ("monoidal
tiling", "rescaled semiring monoids", `flash_monoid`, `monoid_lse`). Despite
the abstract-algebra name, the idea is simple and concrete:

A **monoid** `(S, ⊕, e)` is just three things:

1. A **state** `S` (a scalar or a small tuple of numbers, like `(m, l, o)`).
2. A **combine rule** `⊕` that merges two partial states and is **associative**:
   `(a ⊕ b) ⊕ c = a ⊕ (b ⊕ c)`, meaning you can parenthesize and group chunks
   in any tree without changing the mathematical answer.
3. An **identity** `e` for empty chunks (`e ⊕ a = a ⊕ e = a`).

**Why does associativity matter so much for compilers?** If a computation is a
monoid, Parakeet does **not** have to scan an entire row sequentially or store
a giant intermediate matrix first. Instead, it can cut a row or sequence into
cache-sized tiles (or parallel CPU/GPU chunks), summarize each tile into a tiny
register state `S`, and merge those tile summaries with `⊕`:

| Workload | State `S` | Associative combine `⊕` | Identity `e` | Commutative? |
|---|---|---|---|---|
| `np.sum(x)` | `s` | `s₁ + s₂` | `0` | Yes |
| `np.max(x)` | `m` | `max(m₁, m₂)` | `-∞` | Yes |
| **[Rescaled-monoid tiling](#rescaled-monoid-tiling):** Softmax attention / RBF | `(m, l, o)` | Rescaled merge: `m = max(m₁, m₂)`, rescale `l, o` by `exp(mᵢ − m)` | `(-∞, 0, 0)` | Yes |
| **[Chunkwise state-space duality](#chunkwise-state-space-duality):** Linear recurrence (`s = a·s + b`) | `(a, b)` | Affine composition: `(a₂·a₁, a₂·b₁ + b₂)` | `(1, 0)` | **No** (left-to-right chunks) |
| **[Ordered pairwise folds](#ordered-pairwise-folds-and-privatized-scatter):** Exact `argmin` / [`par.fold`](operators.md#fold) | `(best, idx)` | Keep left on `≤` tie (or first NaN) | Empty sentinel `⊥` (or user `init=`; semigroup seeded per chunk) | **No** (left-to-right chunks) |

Notice the last two rows: **associativity does not require commutativity!**
Affine composition `(a₂, b₂) ∘ (a₁, b₁)` and first-index `argmin` are *not*
commutative (`a ⊕ b ≠ b ⊕ a`), yet because they are **associative**, Parakeet
can still process chunks in parallel and merge chunk summaries in left-to-right
order, getting full parallelism and `O(1)` scratch memory while preserving exact
sequence and tie-breaking semantics.

---

## Assumptions Parakeet makes about your code {#assumptions}

Compilers earn speed by transforming your code under a semantic contract. Here
is every assumption Parakeet relies on that may differ subtly from naive
left-to-right CPython execution:

* **Floating-point reassociation (last-ULP differences):** IEEE 754 floating
  point is not strictly associative (`(a + b) + c` can differ from
  `a + (b + c)` in the last ULP). Parallel reductions,
  [rescaled-monoid tiling](#rescaled-monoid-tiling),
  [contraction reassociation](#bilinear-contraction-reassociation),
  [chunkwise scans](#chunkwise-state-space-duality), and privatized
  [`IndexScatter`](primitives.md#scatter) assume real-arithmetic
  associativity, the same trade-off made by NumPy's pairwise summation and
  cuBLAS. On CUDA, opting into `par.config.tensor_cores = True` additionally
  uses TF32 (10-bit mantissa) for FP32 matrix multiplies, matching PyTorch's
  `allow_tf32=True`.
* **Pure, race-free parallel bodies:** Functions passed to `par.map`,
  `par.imap`, `par.reduce`, `par.fold`, `par.scan`, `par.wavefront`, and
  parallel comprehensions must not mutate shared external arrays (or rely on
  evaluation order). Inside `@par.jit`, Parakeet tracks array aliasing for
  top-level delayed fusion, but explicit `par.parfor` bodies must write to
  disjoint indices.
* **Exact order where it matters, vs. GPU atomics:** `par.fold` and
  `np.argmin`/`np.argmax` preserve **exact left-to-right tie and NaN order**
  even when tiled. Arbitrary user reducers whose associativity cannot be proved
  run sequentially left-to-right. By contrast, `IndexScatter` (`par.scatter_add`,
  `np.bincount`, `np.add.at`) uses parallel `atomicAdd` on CUDA GPUs, so floating-point
  scatter results may vary in the last ULP from run to run.
* **Static ranks, 64-bit ints, and value specialization:** Every array's `ndim`
  is fixed at compile time (e.g. `np.squeeze(x)` needs `axis=` if a dimension
  is dynamic), Python `int`s compile to 64-bit wrapping integers (`int64`, not
  arbitrary-precision bigints), and static arguments like `axis`, `keepdims`,
  and `dtype` trigger automatic specialization.
* **NumPy API & optional kwargs:** Inside `@par.jit`, Parakeet intercepts calls
  to real `numpy` functions (see [Supported functions](supported.md)). Core
  kwargs (`axis`, `keepdims`, `dtype`, `initial`, `ddof`, `rtol`, `atol`)
  match NumPy 2, while a few optional kwargs (`out=`, `order=`, `where=` on
  ufuncs) are not yet implemented ([Issue #117](https://github.com/iskandr/parakeet/issues/117)).

---

## Stage 1: Classical fusion (eliminating temporaries)

Before lowering operators to loops, Parakeet collapses three kinds of wasted
memory traffic:

<figure markdown="span">
  ![Vertical, filter-reduce, and sibling fusion collapse memory passes](assets/diag-fusion.svg)
  <figcaption><strong>Figure 1.</strong> Stage 1 fusion merges vertical producer-consumer chains, boolean filter-reductions, and sibling passes into single-pass loops with zero temporary arrays.</figcaption>
</figure>

Before Stage 1 fusion, these expressions sweep memory multiple times and
allocate temporaries:

```python
y = np.tanh(x * alpha) + beta   # 3 passes, 2 temporaries
s = np.sum(x[x > 0])            # allocates compacted filtered array
lo, hi = np.min(x), np.max(x)   # sweeps x twice
```

After Stage 1 fusion, each runs in a single pass with zero temporary buffers:
`y[i] = tanh(x[i] * alpha) + beta` becomes one parallel map, `np.sum(x[x > 0])`
becomes a guarded reduction (`IndexReduce(where=x[i] > 0)`), and `lo, hi` merge
into one multi-fold pass.

---

## Stage 2: Classical tiling (staying in cache and SRAM)

Fusion alone does not fix nested contractions like `C = A @ B` or min-plus
matrix products: computing `C[i, j]` reads an entire row of `A` and column of
`B`, sweeping DRAM over and over.

When an [`IndexMap`](primitives.md#map) wraps an
[`IndexReduce`](primitives.md#reduce-and-fold), Parakeet blocks the iteration
space into an [`IndexTile`](primitives.md#tile) with explicit `TileStage`
buffers (cooperative tiles loaded once into L1 cache or GPU shared memory):

* **CPU:** L1/L2 cache blocking + `2×4` register jamming + target-aware
  reduction interchange (`np.sum(X, axis=0)` hoists strided inner reductions
  outside contiguous strips).
* **Apple Metal:** `threadgroup` shared-memory staging + automatic IEEE FP32
  `simdgroup_matrix` hardware tiles.
* **NVIDIA CUDA:** `__shared__` double-buffered `cp.async` staging + opt-in
  TF32 `mma.sync` Tensor Cores (`config.tensor_cores = True`).

---

## Breaking algebraic barriers {#three-algebraic-walls}

Classical fusion and tiling hit hard barriers on modern workloads. Parakeet
organizes its higher-level algebraic rewrites by the mathematical structure they
exploit:

<div class="pk-prim-grid" markdown>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Associative Accumulator &amp; Tiling Rewrites</strong></div>

Softmax (`max` + `sum(exp)`), `argmin`, and shared-bin histograms depend on a
whole row before producing outputs.
[Rescaled-monoid tiling](#rescaled-monoid-tiling) and
[ordered pairwise folds &amp; privatized scatter](#ordered-pairwise-folds-and-privatized-scatter)
lift the accumulator into an associative carry state so tiles stream in `O(1)`
scratch memory.
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Contraction &amp; Recurrence Restructuring</strong></div>

Matrix chains `(U @ Vᵀ) @ Wᵀ` blow up FLOPs in the wrong order, and `for t:`
recurrences have `O(T)` serial depth.
[Bilinear contraction reassociation](#bilinear-contraction-reassociation) and
[chunkwise state-space duality](#chunkwise-state-space-duality) reassociate
contractions and fold recurrences into parallel `C = 64` chunkwise GEMMs.
</div>

<div class="pk-prim-card pk-prim-card--wide" markdown>
<div class="pk-prim-head"><strong>Structure-Preserving Shortcuts</strong></div>

Reverse-mode AD naively saves `O(T²)` attention scores, and causal/window masks
waste half (or 99%) of the tiles.
[Algebraic rematerialization](#algebraic-rematerialization) saves only compact
`O(T·D)` sufficient statistics for on-chip recomputation, while
[affine tile-interval mask pruning](#affine-tile-interval-mask-pruning) skips
dead tiles statically via coordinate boxes.
</div>

</div>

Below is each named rewrite paired with the exact transformation it performs.

---

## Associative accumulator & tiling rewrites {#associative-accumulator-rewrites}

### Rescaled-monoid tiling {#rescaled-monoid-tiling}

<a id="law-1-rescaled-semiring-monoids"></a>

Softmax attention, linear cross-entropy, and Gaussian/RBF kernel regression all
normalize by a row-wide `max` and `sum(exp(...))` before taking a weighted
sum, naively allocating `O(N · M)` or `O(M · V)` intermediates.

Tracking the running maximum `m`, normalizing denominator `l`, and unnormalized
output `o` forms an associative [monoid](#what-is-a-monoid) `(S, ⊕, e)`:

<div class="pk-eq">
m = max(m₁, m₂)<br>
(m₁, l₁, o₁) ⊕ (m₂, l₂, o₂) = (<br>
&nbsp;&nbsp;m,<br>
&nbsp;&nbsp;l₁ · exp(m₁ − m) + l₂ · exp(m₂ − m),<br>
&nbsp;&nbsp;o₁ · exp(m₁ − m) + o₂ · exp(m₂ − m)<br>
)
</div>

Because `⊕` is associative, tiles reduce in cache or GPU shared memory and
merge in any grouping with zero score-matrix allocation:

<figure markdown="span">
  ![Causal attention compiled from naive O(T^2) buffers to tiled monoid with block skipping](assets/diag-attention-tiling.svg)
  <figcaption><strong>Figure 2.</strong> Rescaled-monoid tiling + affine mask pruning: naive causal attention allocates three O(T²) buffers, while Parakeet streams (m, l, o) tiles on-chip and skips upper-triangular blocks before loading K or V.</figcaption>
</figure>

**Triggered automatically by the `monoidal tiling` pass on:**

* **Softmax attention (`flash_monoid`):** streams `K, V` tiles against `Q` with
  zero `S`/`P` allocation (and splits `T_kv` across threadblocks for short-query
  `split_k` decode).
* **Linear cross-entropy (`monoid_lse`):** tiles `H @ W` over vocabulary `V`
  using the scalar `(m, l)` monoid, eliminating the `M × V` logit tensor.
* **Gaussian / RBF kernel regression (`score_op="sqdist"`):** fuses
  `-γ · ‖xᵢ − yⱼ‖²` into the exact same streaming kernel.

### Ordered pairwise folds & privatized scatter {#ordered-pairwise-folds-and-privatized-scatter}

<a id="law-6-privatized-scatter-ordered-multi-state-carries"></a>

Two core patterns sit outside standard dense linear algebra:

* **Ordered pairwise tile folds (`pairwise fold tiling`):**
  [`IndexReduce`](primitives.md#reduce-and-fold) carries multiple scalar fields
  (`Fold.carries`, such as `(min_dist, idx)` or `(weight_sum, value_sum)`)
  across L1/SRAM score tiles merged strictly left-to-right, eliminating
  `O(Q · R)` distance matrices in exact 1-NN and inverse-distance smoothing
  while preserving NumPy's exact first-index rule on ties and NaNs.
* **Keyed histogram fusion ([`IndexScatter`](primitives.md#scatter)):** sibling
  [`par.scatter_add`](operators.md#scatter_add), `np.add.at`, inverted
  `[np.sum(v[idx == b]) for b in range(n)]`, or `for i: h[idx[i]] += v[i]`
  loops sharing an index array merge into one thread-privatized CPU pass or
  atomic CUDA pass (e.g. GBDT grad/Hessian histograms and 6-channel BAM
  pileups).

<figure markdown="span">
  ![Exact 1-NN tiled pairwise fold preserves first-index tie semantics in 8 KiB L1 / 16 KiB SRAM](assets/diag-pairwise-1nn.svg)
  <figcaption><strong>Figure 3.</strong> Ordered pairwise fold tiling: exact 1-NN streams 16×128 score tiles in 8 KiB L1 / 16 KiB SRAM and merges (min_dist, idx) carries in strict left-to-right order.</figcaption>
</figure>

---

## Contraction & recurrence restructuring {#contraction-and-recurrence-restructuring}

### Bilinear contraction reassociation & shared-KV tiling {#bilinear-contraction-reassociation}

<a id="law-3-bilinear-contraction-reassociation-shared-kv-tiling"></a>

Chaining two bilinear contractions (`(U @ Vᵀ) @ Wᵀ`, such as latent attention
`K = C_kv @ W_uk`, `V = C_kv @ W_uv`) can cost orders of magnitude more FLOPs
and memory in the wrong parenthesization:

<div class="pk-eq">
For A: (M, K), B: (K, R), C: (R, P): &nbsp;&nbsp;(A · B) · C  =  A · (B · C) &nbsp;&nbsp;(pick min( M·R·(K + P),  K·P·(M + R) ) FLOPs)
</div>

```python
# Expanded (lower FLOPs during long-query prefill; materializes K, V):
K = C_kv @ W_uk
V = C_kv @ W_uv
O = softmax(Q @ K.T) @ V

# Absorbed (lower FLOPs during short-query decode; stays in compressed C_kv):
Q_abs = Q @ W_uk.T
O = (softmax(Q_abs @ C_kv.T) @ C_kv) @ W_uv
```

The `contraction reassociation` pass emits a runtime shape-guarded branch so
short-query decode runs [rescaled-monoid attention](#rescaled-monoid-tiling)
directly over compressed `C_kv`, while long-query prefill takes the lower-FLOP
expanded branch. For grouped-query attention (GQA), the head-group axis `G`
folds into the query tile so all `G` query heads share one SRAM load of `K` and
`V`.

### Chunkwise state-space duality {#chunkwise-state-space-duality}

<a id="law-4-chunkwise-state-space-duality"></a>

Plain Python recurrences (`for t in range(T): s = a[t] * s + b[t]`) have `O(T)`
serial depth. Because affine maps compose associatively,
`(a₂, b₂) ∘ (a₁, b₁) = (a₂ · a₁, a₂ · b₁ + b₂)`, the `chunkwise scan` pass
partitions time into chunks of `C = 64` and turns both scalar affine loops
(EMA, IIR, Kalman) and bilinear matrix-state loops (Mamba-2) into division-free
parallel [`IndexScan`](primitives.md#scan)s and GEMMs:

<figure markdown="span">
  ![Chunkwise state-space duality rewrites an O(T) serial recurrence into 4 parallel chunked steps](assets/diag-chunkwise-scan.svg)
  <figcaption><strong>Figure 4.</strong> Chunkwise state-space duality splits an O(T) serial recurrence into parallel intra-chunk matmuls, a 64× shorter inter-chunk scan, and parallel state readout.</figcaption>
</figure>

You write the natural `O(T)` recurrence:

```python
for t in range(T):
  S = a[t] * S + k[t][:, None] * v[t][None, :]
  out[t] = q[t] @ S
```

Parakeet rewrites it into chunk-parallel GEMMs plus a `64×` shorter inter-chunk
scan (`C = 64`):

```python
L, A = chunk_decay_products(a, C=64)  # parallel, zero-safe
Y_intra = ((Q_c @ K_c.T) * L) @ V_c   # parallel over chunks
B_c = K_scaled.T @ V_c                # parallel chunk summaries
S_in = scan_affine(A, B_c)            # 64× shorter recurrence
out = Y_intra + (Q_c @ S_in)          # parallel readout
```

Because `chunkwise scan` runs before Stage 2 tiling, the chunk GEMMs flow
directly into CPU register tiles, Metal `simdgroup_matrix`, and CUDA TF32
Tensor Cores.

---

## Structure-preserving shortcuts {#structure-preserving-shortcuts}

### Algebraic rematerialization in reverse-mode AD {#algebraic-rematerialization}

<a id="law-2-algebraic-rematerialization-in-reverse-mode-ad"></a>

A naive reverse-mode tape saves every forward intermediate, bringing back
`O(T²)` memory for attention and `O(M · V)` memory for cross-entropy. Before
loop lowering, Parakeet's [`algebraic_vjp`](autodiff.md) rules substitute
sufficient-statistic adjoints that save only `O(T · D)` tensors and recompute
score tiles on-chip during backpropagation:

<figure markdown="span">
  ![Algebraic rematerialization saves only (Q, K, V, O, lse) and recomputes score tiles on-chip](assets/diag-rematerialization.svg)
  <figcaption><strong>Figure 5.</strong> Algebraic rematerialization replaces O(T²) attention tapes and O(M·V) logit tapes with O(T·D) sufficient statistics, recomputing score tiles on-chip during backpropagation.</figcaption>
</figure>

* **Attention backward (`flash_monoid_bwd`):** saves `(Q, K, V, O, lse)`,
  recomputes `P = exp(S − lse)` and `dS = P · (dO @ Vᵀ − D)` tile-by-tile, and
  composes with forward-over-reverse `par.hvp`.
* **Cross-entropy backward (`cce_bwd`):** saves `(H, W, targets, lse)` and
  recomputes `p[i, v] = exp(hᵢ · wᵥ − lseᵢ)` on-chip.
* **LayerNorm / RMSNorm & softmax VJPs:** collapse multi-pass backward graphs
  into one pass (`dS = P · (dP − ∑ P · dP)`, dropping the `max` adjoint).

### Affine tile-interval mask pruning {#affine-tile-interval-mask-pruning}

<a id="law-5-affine-tile-interval-mask-pruning"></a>

Causal masks (`j <= i`), sliding windows (`i - j <= W`), and banded matrices
evaluate millions of entries that are immediately discarded. Parakeet's
`TileInterval` analyzer propagates each tile's coordinate box
`[i₀, i₀ + Bₘ − 1] × [j₀, j₀ + Bₙ − 1]` through affine index predicates to
classify every tile before loading data:

Instead of loading `K` and `V` for every tile and checking `i >= j` on every
element, `TileInterval` classifies each tile upfront:

```python
for j0 in range(0, T, BN):
  if j0 > i0 + BM - 1:     # always false -> skip tile completely
    continue
  load(K[j0 : j0 + BN], V[j0 : j0 + BN])
  if j0 + BN - 1 <= i0:    # always true -> branchless inner loop
    accumulate_branchless(Q, K, V)
  else:                    # diagonal tile -> per-element mask
    accumulate_masked(Q, K, V)
```

Sliding-window masks (`(j <= i) & (i - j <= W)`) drop automatically from
`O(N²)` to `O(N · W)` work. For runtime boolean mask arrays, GPU threadblocks
cooperatively check whether any entry in the tile is true and skip empty tiles
before loading values.

---

## Algebraic property inference & core `AlgebraicGraph` {#algebraic-property-inference}

Rather than hardcoding every associative combiner, semiring, or cross-statement
fusion rule as isolated pass-local heuristics, Parakeet lifts its typed
`Index*` operator IR into a single finite, non-recursive **core algebraic graph**
(`AlgebraicGraph` in `parakeet/transforms/algebraic_graph.py`) paired with
symbolic property inference (`parakeet/transforms/algebraic_properties.py`):

* **Core operator DAG (`AlgExpr`):** aligns directly with Parakeet's `Index*`
  operators — `InputNode`, `CoordNode` (first-class coordinates for index-only
  expressions like `imap(lambda i: i * i, (N,))` and masks), `MapExpr`,
  `ReduceExpr`, `ScatterExpr`, `ExpandExpr` (unifying `IndexExpand` and
  `IndexFilter`), `RecurrenceExpr` (unifying 1D `IndexScan`, order-$k$ IIR, and
  multi-D `IndexWavefront` over acyclic offset cones), plus `CondExpr`,
  `LoopExpr`, and `OpaqueOp`.
* **Stratified value summaries:** every input and output decomposes into
  `PrimarySummary` (scalar or array leaf with `(pointwise_axes, core_axes)`
  partitioning), `StaticSummary`, `TupleSummary`, and `RecordSummary` (covering
  dataclasses, `MaskedArray`, `RaggedArray`, `Table`, and `DataFrame` records
  uniformly with full container transparency).
* **Cross-statement & cross-output relations (`AlgebraicRelation`):**
  forward propagation tracks `SharedInputs` (overlapping producers across
  multi-input reductions and scans), `EqualReduction` (`X.sum(0).sum() == X.sum(1).sum()`),
  `Normalized` (`P = X / X.sum(axis=1)[:, None]` and `softmax`), and `Separable`
  outer products/sums.
* **Explicit exactness & refutation:** every certified law records its
  exactness (`EXACT`, `FP_REASSOC`, `FP_RESCALED`, or `APPROX`), synthesized
  identity, and stability facts; non-associative combiners are refuted with a
  concrete counterexample witness.

You can inspect the inferred summary, laws, and `AlgebraicGraph` for **any plain
Python function, lambda, dataclass combiner, or `DataFrame` transform without
triggering native JIT compilation**:

```python
import numpy as np
import parakeet as par

summary = par.inspect_algebraic_properties(
    lambda a, b: np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b))),
    1.0,
    2.0,
)
print(summary)
# [rescaled_monoid] out: associative commutative exactness=fp_rescaled op=logaddexp identity=(-inf,)
```

Proven laws and `AlgebraicGraph` relations directly power:

* parallel custom combiners in `par.reduce`, `par.fold`, and `par.scan`
  (including dataclass and `MaskedArray` states),
* Generalized Variable Elimination over inferred semirings such as log-space
  `(logaddexp, +)`,
* cross-statement **contraction-marginal** (`(A @ B).sum(0) -> A.sum(0) @ B`)
  and **contraction-scan** (`cumsum(A @ B, 0) -> cumsum(A, 0) @ B`) pushdown,
* **single-pass dual-marginal fusion** (`X.sum(0), X.sum(1)` in one row-major
  strip pass), **terminal scan elimination** (`cumsum(x)[-1] -> sum(x)`), and
  **equal total-reduction deduplication**.

---

**Next:** [Rewrite rules catalog](rewrites.md) gives the exact pass-by-pass
reference table. See the [Kernel gallery](gallery.md) for runnable examples of
every law.
