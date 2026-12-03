# Algebraic graph & optimization

This page explains how Parakeet infers mathematical properties **per
specialization** (alongside types, ranks, shapes, and layouts), builds a unified
**`AlgebraicGraph`** over the [5-op value-level SSA core and `Index*` IR](primitives.md),
caches analyses incrementally in `AnalysisContext`, and applies structure-driven
rewrites — accelerating attention, Cut Cross-Entropy, GBDT histograms, 1-NN,
Gaussian RBF, IIR filters, and state-space models with the exact same general
passes rather than hardcoded layer names.

---

## 1. Core `AlgebraicGraph` (`AlgExpr` + `AlgebraicRelation`) {#algebraic-property-inference}

Defined in `parakeet/transforms/algebraic_graph.py`, `AlgebraicGraph` provides a
single finite, non-recursive DAG used by `Specialization.algebra`,
`AnalysisContext`, VRAM streaming (`memory_budget.py`), and algebraic rewrites:

### Operator nodes (`AlgExpr`)

| Node | 5-Op SSA / `Index*` IR | Semantics |
|---|---|---|
| `InputNode` | External parameter | Scalar or tensor parameter leaf with `Extent` / `SegmentedAxis` axes |
| `CoordNode` | Index coordinate | First-class coordinate leaf (`arange`, `imap(lambda i: i**2, (N,))`, causal masks) |
| `MapExpr` | `SSAMap` / `IndexMap` | Independent functor over rectangular (`Extent`) or ragged (`SegmentedAxis`) axes; tracks `linear_in` & `separable_op` |
| `ReduceExpr` | `SSAReduce` / `IndexReduce` | Contraction / marginal over eliminated axes; attaches inferred `CoupledGroupLaw` & `SemiringLaw` |
| `RecurrenceExpr` | `SSARecur` / `IndexScan` / `IndexWavefront` | Causal dependence over any acyclic offset cone (unifying 1D scans, order-k IIR, and N-D wavefronts) |
| `ExpandExpr` | `SSAExpand` / `IndexExpand` / `IndexFilter` | `1-to-K` ragged domain expansion (`is_filter=True` is the `0/1` boolean compaction case) |
| `ScatterExpr` | `SSAScatter` / `IndexScatter` | Indexed / grouped accumulation into destination buckets with associative ops (or ordered `assign`) |
| `CondExpr` / `LoopExpr` / `OpaqueOp` | `If` / `ForRange` / `While` / opaque calls | Structured control flow and explicit semantic boundaries |

### Incremental `AnalysisContext` caching

Across middle-end passes, a single `AnalysisContext` caches `(def_use,
index_facts, buffer_alias, algebraic_laws, algebraic_graph)`:

* Local expression edits re-index only the modified statement's `def_use` while
  keeping `index_facts` and structurally hashed `Fold` combiner laws intact.
* Statement insertions, deletions, fusions, and outlining mark only affected
  connected components of `algebraic_graph` dirty rather than rebuilding every
  analysis from scratch.
* Under verifier mode (`config.verify = True` / `PARAKEET_VERIFY_ANALYSIS=1`),
  incremental state is checked against a full rebuild after every rewriting pass.

### Cross-statement & cross-output relations (`AlgebraicRelation`)

Forward propagation over `AlgebraicGraph` derives four reusable relations across
statement and helper boundaries:

* **`SharedInputs`:** identifies nodes sharing input leaves or intermediate
  producers (unlocking sibling fusion and shared-factor tiling).
* **`EqualReduction`:** proves two multi-axis reductions collapse the same root
  tensor under the same associative op (e.g. `X.sum(0).sum() == X.sum(1).sum()`).
* **`Normalized`:** tracks tensors whose reduction along an axis equals a known
  constant (e.g. `P = X / X.sum(axis=1, keepdims=True)` or `softmax`).
* **`Separable`:** records expressions factoring across disjoint axis subsets
  via a binary combine op (outer products/sums).

---

## 2. Per-specialization algebraic property inference (`spec.algebra`)

Algebraic properties in Python are **never inferred on an untyped function in
the abstract** — `a + b` means exact integer addition on `int64`, floating-point
reassociative addition on `float32`, or elementwise array addition on `2D`
tensors. Parakeet therefore infers algebraic laws **per specialization**,
alongside types, ranks, symbolic shapes, and memory layouts.

`parakeet/transforms/algebraic_properties.py` analyzes arbitrary scalar and
structured combiners — including user lambdas, `@dataclass` states, and
`MaskedArray` combiners — and certifies:

* **Associativity, commutativity & identity synthesis** (`CoupledGroupLaw`),
  including rescaled monoids like `logaddexp`.
* **Distributivity, semirings & homomorphisms** (`SemiringLaw`, `HomomorphismLaw`):
  symbolically proves arbitrary pure binary distributivity
  $h(a \oplus b, c) = h(a, c) \oplus h(b, c)$ (covering arithmetic `(+, *)`,
  tropical `(min, +)` / `(max, +)`, bottleneck `(min, max)`, Boolean `(or, and)`,
  bitwise `GF(2)`, **inferred log-space `(logaddexp, +)`**, and custom pairwise
  expressions `h(x, y)`) as well as cross-monoid homomorphisms
  $f(a \oplus_{\text{in}} b) = f(a) \oplus_{\text{out}} f(b)$ (e.g.
  `neg: (min) ↔ (max)`, `not: (or) ↔ (and)`, `exp: (+) → (*)` under `fast_math`).
* **Explicit exactness & counterexamples:** every certified law records its
  exactness level (`EXACT`, `FP_REASSOC`, `FP_RESCALED`, or `APPROX`) plus
  stability facts; non-associative combiners are refuted with a concrete
  counterexample witness.
* **Stratified value summaries:** `PrimarySummary` (with `(pointwise_axes,
  core_axes)` partitioning), `StaticSummary`, `TupleSummary`, and
  `RecordSummary` (full container transparency for dataclasses, `MaskedArray`,
  `RaggedArray`, and `DataFrame` records).

Inspect inferred laws and the `AlgebraicGraph` directly on any compiled
[`Specialization`](api.md#parakeet.Specialization) via `spec.algebra` (lazily
computed and cached):

```python
import numpy as np
import parakeet as par


@par.jit
def smooth_max(a, b):
  return np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b)))


spec = smooth_max.specialize(1.0, 2.0)
print(spec.algebra)
# [rescaled_monoid] out: associative commutative exactness=fp_rescaled op=logaddexp identity=(-inf,)
print(spec.algebra.graph.format())
```

For quick exploration on a plain Python function or lambda **without compiling
native C/CUDA code**, [`par.inspect_algebraic_properties(fn, *args)`](api.md#parakeet.inspect_algebraic_properties)
provides a thin convenience wrapper over the exact same per-specialization
elaborator:

```python
summary = par.inspect_algebraic_properties(
  lambda a, b: np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b))),
  1.0,
  2.0,
)
```

Proven laws directly unlock parallel execution for custom `par.reduce` /
`par.fold` / `par.scan` combiners, log-space GVE, and automatic
`vram_budget_bytes` chunked streaming.

---

## 3. Generalized Variable Elimination (GVE) & log-space GVE {#bilinear-contraction-reassociation}

<a id="law-3-bilinear-contraction-reassociation-shared-kv-tiling"></a>

`index_network.py` and `reassociate.py` generalize matrix-chain ordering to
multi-tensor contractions over arbitrary distributive semirings (standard
`(+, *)`, tropical `(min, +)` / `(max, +)`, Boolean, `GF(2)`, and **inferred
log-space `(logaddexp, +)`**):

* **Variable elimination planner (`index_network planning`):** eliminates
  reduced indices in the order that minimizes roofline FLOPs and intermediate
  payload width across >2 factors of arbitrary rank (including opaque nonlinear
  factor payloads and multi-field semimodule states). Exact binary-partition
  search handles small networks, ordered interval DP handles matrix chains and
  BLAS calls, and greedy hypergraph elimination scales to larger factor graphs.
* **Bilinear contraction reassociation (`contraction reassociation`):** for
  multi-head latent attention (`K = C_kv @ W_uk`, `V = C_kv @ W_uv`), emits a
  shape-guarded branch so short-query decode absorbs `W_uk` into `Q` and runs
  tiled attention directly over compressed `C_kv`, while long-query prefill
  takes the lower-FLOP expanded path:

<div class="pk-eq">
For A: (M, K), B: (K, R), C: (R, P): &nbsp;&nbsp;(A · B) · C  =  A · (B · C) &nbsp;&nbsp;(pick min( M·R·(K + P),  K·P·(M + R) ) FLOPs)
</div>

For grouped-query attention (GQA), the head-group axis `G` folds into the query
tile so all `G` query heads share one SRAM load of `K` and `V`.

---

## 4. Cross-statement algebraic graph rewrites

Powered by `AlgebraicGraph`, `algebraic_rewrites.py` applies algebraic
identities across top-level statements and helper boundaries before fusion and
tiling:

| Rewrite | Transformation | Complexity / Memory Win |
|---|---|---|
| **General contraction & homomorphism pushdown** | Lifts single-use producer-consumer `IndexReduce` chains (arbitrary rank, arbitrary tensor count, any symbolically proven semiring or homomorphism — e.g. `(A @ B).sum(0)`, `min_plus(X, Y).min(1)`, `(-min_plus(X, Y)).max(1)`, 3-tensor mixed-rank custom `logaddexp`) into `index_network` GVE | Eliminates $O(MN)$ / $O(IJM)$ intermediates and chooses optimal multi-tensor elimination trees |
| **Contraction-scan pushdown** | `Y = A @ B; np.cumsum(Y, axis=0)` → `np.cumsum(A, 0) @ B` (and `axis=1`) | Eliminates extra $M \times N$ scan pass and buffer |
| **Single-pass dual-marginal fusion** | `a = f(i, j).sum(0); b = f(i, j).sum(1)` | One cache-friendly row-major strip pass evaluating `f(i, j)` once |
| **Terminal scan elimination** | `s = scan(⊕, x); s[-1]` → `reduce(⊕, x)` | Drops $O(N)$ scan buffer; 2-pass scan → 1-pass reduction |
| **Equal total-reduction dedup** | `a = X.sum(0); b = X.sum(1); a.sum(), b.sum()` | Reuses first scalar total instead of reducing twice |

---

## 5. Classical fusion & monoidal online tiling {#pass-order}

### Stage 1: Classical fusion {#stage-1-classical-fusion-eliminating-temporaries}

Vertical (`Map→Map`, `Map→Reduce`, `Scan→Map`), filter (`Filter→Filter`,
`Filter→Reduce → IndexReduce(where=)`), and sibling fusion collapse memory
passes with zero temporaries:

<figure markdown="span">
  ![Vertical, filter-reduce, and sibling fusion collapse memory passes](assets/diag-fusion.svg)
  <figcaption><strong>Figure 1.</strong> Classical fusion merges vertical producer-consumer chains, boolean filter-reductions, and sibling passes into single-pass loops with zero temporary arrays.</figcaption>
</figure>

### What is a monoid? {#what-is-a-monoid}

A **monoid** `(S, ⊕, e)` consists of a compact register state `S`, an
**associative** combine rule `⊕` (`(a ⊕ b) ⊕ c = a ⊕ (b ⊕ c)`), and an identity
`e`. Associativity — even without commutativity — lets Parakeet partition rows
or sequences into cache/SRAM tiles, summarize each tile in `O(1)` registers,
and merge tile summaries without materializing `O(N²)` intermediates:

| Workload | State `S` | Associative combine `⊕` | Commutative? |
|---|---|---|---|
| Softmax attention / RBF / CCE | `(m, l, o)` | Rescaled merge: `m = max(m₁, m₂)`, rescale `l, o` by `exp(mᵢ − m)` | Yes |
| Exact 1-NN / `par.fold` | `(best, idx)` | Keep left on `≤` tie (or first NaN) | **No** (left-to-right chunks) |
| Affine recurrence (`s = a·s + b`) | `(a, b)` | `(a₂·a₁, a₂·b₁ + b₂)` | **No** (left-to-right chunks) |

### Rescaled-monoid tiling (FlashAttention, CCE & RBF) {#rescaled-monoid-tiling}

<a id="law-1-rescaled-semiring-monoids"></a>

<div class="pk-eq">
m = max(m₁, m₂)<br>
(m₁, l₁, o₁) ⊕ (m₂, l₂, o₂) = (m,  l₁·exp(m₁ − m) + l₂·exp(m₂ − m),  o₁·exp(m₁ − m) + o₂·exp(m₂ − m))
</div>

<figure markdown="span">
  ![Causal attention compiled from naive O(T^2) buffers to tiled monoid with block skipping](assets/diag-attention-tiling.svg)
  <figcaption><strong>Figure 2.</strong> Rescaled-monoid tiling + affine mask pruning: naive causal attention allocates three O(T²) buffers, while Parakeet streams (m, l, o) tiles on-chip and skips upper-triangular blocks before loading K or V.</figcaption>
</figure>

Triggered automatically by `monoidal tiling` on:

* **FlashAttention (`flash_monoid`):** streams `K, V` tiles against `Q` with
  zero `T × T` allocation (including `split_k` decode across threadblocks).
* **Cut Cross-Entropy (`monoid_lse`):** tiles `H @ W` and `logsumexp` over
  vocabulary `V` with zero `M × V` logit buffer on GPU and CPU (including
  BLAS-tiled chunked SGEMM/DGEMM on CPU and direct `par.map` row forms).
* **Gaussian / RBF regression (`score_op="sqdist"`):** fuses `-γ · ‖xᵢ − yⱼ‖²`
  into the same streaming kernel.

### Ordered pairwise folds & privatized scatter {#ordered-pairwise-folds-and-privatized-scatter}

<a id="law-6-privatized-scatter-ordered-multi-state-carries"></a>

* **Exact 1-NN (`pairwise fold tiling`):** blocks `(query_strip, ref_tile)`
  score tiles in L1/SRAM and merges `(min_dist, idx)` strictly left-to-right,
  eliminating `O(Q · R)` matrices while keeping NumPy's exact first-index rule.
* **Keyed histogram fusion (`IndexScatter`):** merges sibling scatters sharing
  `idx` into one thread-privatized CPU pass or atomic CUDA kernel.

<figure markdown="span">
  ![Exact 1-NN tiled pairwise fold preserves first-index tie semantics in 8 KiB L1 / 16 KiB SRAM](assets/diag-pairwise-1nn.svg)
  <figcaption><strong>Figure 3.</strong> Ordered pairwise fold tiling: exact 1-NN streams score tiles in L1/SRAM and merges <code>(min_dist, idx)</code> carries strictly left-to-right.</figcaption>
</figure>

---

## 6. Chunkwise State-Space Duality (SSD / Mamba-2) {#chunkwise-state-space-duality}

<a id="law-4-chunkwise-state-space-duality"></a>

Plain `for t in range(T):` affine recurrences (`s = a[t] * s + b[t]`) and
bilinear matrix-state loops (`S = a[t] * S + k[t][:, None] * v[t][None, :]`)
have `O(T)` serial depth. Because affine maps compose associatively,
`chunkwise scan` splits time into `C = 64` chunks and emits division-free
parallel intra-chunk GEMMs + a `64×` shorter inter-chunk `IndexScan` + parallel
readout:

<figure markdown="span">
  ![Chunkwise state-space duality rewrites an O(T) serial recurrence into 4 parallel chunked steps](assets/diag-chunkwise-scan.svg)
  <figcaption><strong>Figure 4.</strong> Chunkwise state-space duality splits an O(T) serial recurrence into parallel intra-chunk matmuls, a 64× shorter inter-chunk scan, and parallel readout.</figcaption>
</figure>

---

## 7. Structure-preserving shortcuts

### Algebraic rematerialization in reverse-mode AD {#algebraic-rematerialization}

<a id="law-2-algebraic-rematerialization-in-reverse-mode-ad"></a>

Rather than saving `O(T²)` attention scores or `O(M · V)` logits on the
backward tape, reverse-mode AD applies a general rematerialization policy
**before** unified `IndexTile` scheduling: any pure `Map` intermediate whose
element count exceeds its producers (such as `S: M × N` from `Q: M × D, K: N × D`
or logits `Z: M × V` from `H: M × D, W: D × V`) is marked rematerializable from
compact `O(M)` / `O(M · D)` sufficient statistics (`(Q, K, V, O, m, l)` or
`(H, W, targets, lse)`). Unified `IndexTile` scheduling then tiles both forward
and backward score recomputation on-chip (composing cleanly with
forward-over-reverse `par.hvp`):

<figure markdown="span">
  ![Algebraic rematerialization saves only (Q, K, V, O, lse) and recomputes score tiles on-chip](assets/diag-rematerialization.svg)
  <figcaption><strong>Figure 5.</strong> Algebraic rematerialization replaces O(T²) attention tapes and O(M·V) logit tapes with O(T·D) sufficient statistics, recomputing score tiles on-chip during backpropagation.</figcaption>
</figure>

### Affine tile-interval mask pruning {#affine-tile-interval-mask-pruning}

<a id="law-5-affine-tile-interval-mask-pruning"></a>

`TileInterval` propagates each tile's coordinate box
`[i₀, i₀ + Bₘ − 1] × [j₀, j₀ + Bₙ − 1]` through affine predicates (`j <= i`,
`i - j <= W`) before loading data: dead upper-triangular tiles are skipped
before loading `K`/`V`, fully active interior tiles run branchless, and
sliding-window attention drops automatically from $O(N^2)$ to $O(N \cdot W)$.

---

## Floating-point & purity assumptions {#assumptions}

* **Floating-point reassociation:** parallel reductions, rescaled-monoid tiling,
  GVE/reassociation, chunkwise scans, and CUDA atomics assume real-arithmetic
  associativity. On well-conditioned inputs this yields last-ULP differences
  matching NumPy pairwise summation and cuBLAS; on **ill-conditioned
  catastrophic cancellation** (for example summing `[1e308, -1e308, 1.0]`,
  where `(1e308 + (-1e308)) + 1.0 == 1.0` while `1e308 + ((-1e308) + 1.0) == 0.0`),
  reassociation can differ by the cancelled magnitude. Arbitrary-weight
  single-pass rescaled fusion (`w * (|x| / max(|x|))**p`, `w * exp(x - max(x))`)
  is therefore gated on `fast_math=True` so large weights cannot spuriously
  overflow before rescaling under default options. Opting into
  `config.tensor_cores = True` uses TF32 on CUDA `sm_80+`.
* **Exact order where required:** `argmin`/`argmax` always preserve exact
  left-to-right tie and NaN order, and unproven user reducers run sequentially.
  Note that `par.fold` with a proven associative combiner can regroup across
  threads under `backend="multicore"`; pass `backend="c"` (serial C execution)
  when strict left-to-right floating-point evaluation order is required on
  ill-conditioned sums.
* **Pure parallel bodies:** functions passed to `par.map`/`reduce`/`fold`/`scan`
  must not mutate shared external arrays.

---

**Next:** [Rewrite rules catalog](rewrites.md) lists every rewrite rule,
triggering condition, and soundness guard.
