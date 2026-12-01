# Rewrite rules catalog

This reference maps each algebraic rewrite to its compiler pass. See
[Algebraic optimization](algebra.md) for the conceptual walkthrough and
[why passes run in phase order](algebra.md#pass-order), and
[Design, boundaries, and history](philosophy.md#origins-and-research-lineage)
for Parakeet's background.

---

## Where rewrites run

1. **During [elaboration](internals.md#2-elaboration):** array expressions stay
   *delayed* (lazy index-to-value expressions without a materialized buffer),
   so simple producer-consumer chains fuse on construction.
2. **In the middle end:** the passes in `parakeet.transforms.pipeline.PASSES`
   rewrite the emitted [coordinate-driven operator IR](primitives.md#what-the-index-prefix-means)
   (`IndexMap`, `IndexReduce`, `IndexScan`, `IndexFilter`, `IndexExpand`,
   `IndexScatter`, `IndexWavefront`) before loop lowering. Inspect what fired
   on any function with
   [`par.show_rewrite(fn, *args).summary()`](primitives.md#inspecting-your-own-functions).

---

## Fusion rules {#fusion}

See [Algebraic optimization: Stage 1 fusion](algebra.md#stage-1-classical-fusion-eliminating-temporaries)
for the memory-pass diagram.

### Pointwise recurrence interchange

When a time loop repeatedly maps over the same one-dimensional domain and
every loop-carried value is read at its own lane, Parakeet can run the time
loop inside a parallel map. Each lane loads its initial state through the
original input view and writes its final state once. Coupled states, such as
the three coordinates of a vectorized Runge–Kutta step, update together.
The compiler checks the first and subsequent layouts separately. Neighbor
reads and unproved shape changes retain the source loop.

### Ordering distributive reductions

For a pure map of reductions, the compiler identifies which free and reduced
indices each factor reads. A partial result keeps an index only while another
factor or the final output needs it. For example, in
`any(A[i,j] & B[j,k] & C[k])`, the compiler can reduce `B[j,k] & C[k]` over
`k` once per `j`, then combine the result with each row of `A`. This rule also
covers sum-product expressions with computed factors, integer min-max and
max-min folds, and chains of singly consumed matrix products.

The planner minimizes scalar iteration count and breaks ties by intermediate
size. It searches all binary partitions through eight commuting factors and
uses ordered interval dynamic programming for longer products and BLAS calls.
Networks above 32 factors retain their original schedule. A specialization
can serve other shapes that choose the same order. Empty dimensions retain
the source schedule. The pass preserves shape checks and shared results.
Disable it with `skip_transforms=("index network planning",)`.

### Distributing a rectangular map

An independent map can contain several operations on a private array of length
`K`. For a lane `i`, the compiler expresses element `j` at the flat index
`i * K + j` and exposes each producer and consumer as a separate map. A scalar
reduction result that crosses between maps needs one element per lane. Fusion
can then consume the intermediate arrays and choose a streaming tile.

The GPU pass requires a lane-invariant allocation size and preserves zero-trip
shape checks. It commits the transformation when fusion removes the expanded
arrays or proves the surviving ones have the same element count as an output.
The same rule applies to comprehensions and nested `par.map` calls after
lowering to the operator IR.

### Producer-consumer (vertical) fusion

| Before (separate passes) | After (1 pass, 0 temporaries) | Example |
|---|---|---|
| `Map(g, Map(f, X))` | `Map(g ∘ f, X)` (with affine inversion for transpose/slices) | `np.tanh(x * a) + b` |
| `Reduce(g, +, Map(f, X))` | `Reduce(g ∘ f, +, X)` | `np.sum(x * x)` |
| `Scatter(+, idx, Map(f, X))` | `IndexScatter(+, idx, f)` | `np.bincount(idx, weights=w * s)` |
| `Map(g, Scan(f, +, X))` | `IndexScan(f, +, emit=g)` (fused into scan's emit block) | `np.cumsum(x) * 2 + 1` |
| `Reduce(g, +, Filter(p, X))` | `IndexReduce(g, +, where=p, X)` (guarded loop, no index buffer) | `np.sum(x[x > 0])` |
| `Filter(q, Filter(p, X))` | `IndexFilter(p ∧ q, X)` (single short-circuit compaction) | `x[x > 0][x[x > 0] < 1]` |

**Safety guards:**

* **Alias safety:** every delayed array snapshots the store counter; a
  potentially aliasing store before consumption restarts elaboration with that
  array materialized eagerly.
* **Multi-use duplication guard:** an expensive delayed array fuses at most
  once so repeated uses or loop bodies never recompute it.
* **Empty-mask semantics:** filter-reduce requires single use of compacted
  indices and an explicit identity `init` (so `np.min(x[mask])` still raises
  `ValueError` on an empty mask).

### Nested and sibling (horizontal) fusion

| Before (separate or nested passes) | After (merged operator) | Example |
|---|---|---|
| Nested independent maps | Single flattened N-D `IndexMap` | `[[f(x, y) for y in Y] for x in X]` |
| Sibling maps over same domain | Multi-output `IndexMap` (one pass) | `a, b = np.sin(x), np.cos(x)` |
| Sibling reductions over same domain | Multi-fold `IndexReduce` (one pass) | `lo, hi = np.min(x), np.max(x)` |
| Sibling scatters on same `idx` | Multi-channel `IndexScatter` | `par.scatter_add(B, idx, g)` + `h` |
| Two-pass `max` + `sum(exp(x - m))` | Single-pass online `(m, s)` carry fold | `logsumexp` / `softmax` |

On CUDA, independent contiguous elementwise maps of differing sizes (such as
updating dozens of parameter tensors in an Adam step) also batch horizontally
into one disjoint-union kernel to cut launch overhead.

---

## Tiling, locality, and shape specialization

* **Generalized `IndexTile` + `TileStage`:** blocks any rank `>= 2`
  [`IndexMap`](primitives.md#map) wrapping one
  [`IndexReduce`](primitives.md#reduce-and-fold) (arbitrary folds, structured
  `Carry` states, and prologues/epilogues) into explicit on-chip tile buffers
  (`TileStage`), driving CPU L1/L2 cache tiles, `2×4` register jamming, GPU
  `__shared__` / `threadgroup` staging, Metal `simdgroup_matrix`, and CUDA TF32
  `mma.sync` from one IR.
* **Target-aware reduction interchange:** guided by `TargetProfile` (L1/L2
  cache size, GPU shared memory, warp width). On CPU, strided associative inner
  reductions (`np.sum(X, axis=0)`) hoist outside L1-sized output strips; on
  GPU, interchange is skipped so warps stay coalesced across columns. Stencils
  are left untiled.
* **Associativity & linear algebra:** reductions parallelize and vectorize only
  when the combiner is provably associative (`+`, `*`, `min`, `max`, `and`,
  `or`, `&`, `|`, `^`); arbitrary user folds keep strict left-to-right order.
  `a @ b` lowers to `Map(Reduce(+))` so prologues and epilogues fuse, while
  standalone CPU float `a @ b` dispatches to NumPy's `cblas_?gemm` unless
  `config.blas = False`.
* **Value & shape-bucket specialization:** size-1 broadcast dimensions are
  static constants, compile-time arguments (`axis`, `keepdims`, tuple lengths)
  specialize automatically, and tiled/GPU passes propagate power-of-2 shape
  buckets and divisibility (`DimInfo(lo, hi, align)`) so aligned sizes
  (`128, 256, 512, 1024, 4096`) share one branchless fast-path binary.

Scalar algebraic simplifications (`x + 0`, `x * 1`, `x ** 2 → x * x`, zero-copy
view arithmetic, and redundant broadcast/bounds check elimination) happen on
the fly during IR construction, delegating low-level CSE, LICM, unrolling, and
SIMD codegen to `clang`/`gcc`/NVRTC/Metal.

---

## Operator differentiation rules

`par.grad` attaches one reverse rule per algebraic operator (rather than
differentiating flattened loops). See [Automatic differentiation](autodiff.md)
and [Algebraic rematerialization](algebra.md#algebraic-rematerialization).

| Forward operator | Reverse adjoint given output cotangent `ȳ` |
|---|---|
| `Map(f, X)` (elementwise) | `Map((∂f/∂x) * ȳ, X)` (summed over broadcast axes) |
| `Reduce(+, X)` | `broadcast(ȳ, X.shape)` |
| `Reduce(max, X)` | `ȳ * (X == result) / tie_count` |
| `Reduce(*, X)` | `zero_safe(ȳ * result / X)` |
| `Scan(+, X)` | `ReverseScan(+, ȳ)` |
| `A @ B` | `ȳ @ B.T`, `A.T @ ȳ` |
| `X[idx]` (gather) | `par.scatter_add(len(X), idx, ȳ)` |
| `par.scatter_add(n, idx, v)` | `ȳ[idx]` (gather) |
| `np.sort(X)` | `scatter(ȳ, inverse_permutation)` |

Arbitrary non-elementary reductions use `O(√N)` checkpointed reverse replay,
general `par.map` bodies differentiate per element with thread-privatized
adjoints, and runtime `if c: A else: B` evaluates both pure branches and
selects values and adjoints by `c`.

---

**Next:** [Supported functions](supported.md) lists the complete API and wrapper
coverage, or return to [Compiler pipeline](internals.md) for the end-to-end
execution walkthrough.
