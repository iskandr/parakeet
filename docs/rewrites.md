# Rewrite rules catalog

A scannable reference of every rewrite pass in
`parakeet/transforms/pipeline.py`, its triggering pattern, and the soundness
guards that keep transformations semantics-preserving. Inspect which rewrites
fired on any function with `par.show_rewrite(fn, *args).summary()`.

---

## Outlining & canonicalization

| Pass | Triggering pattern | Transformation | Soundness guards |
|---|---|---|---|
| **Repeated-block outlining** (`outline.py`) | ≥2 structurally identical contiguous top-level slices (e.g. stacked Transformer blocks & VJP slices) | Extracts one shared sub-function invoked via [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) ($O(1)$ IR & compile time in depth) | No control-flow escapes (`Break`/`Continue`), no external `Incref`/`Release`, transitive alias closure on escaping buffers, no nested-only var escaping slice |
| **Loop lift** (`loop_lift.py`) | Canonical `for` loops computing elementwise writes, reductions, or `out[idx[i]] += v` scatters | Lifts to [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap), [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce), or [`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter) | Proves loop-independent bounds, pure RHS, no cross-iteration aliasing on output buffer |
| **Normalize** (`normalize.py`) | Size-1 `keepdims` map axes; row-invariant inner reductions inside outer maps | Squeezes unit axes and hoists invariant reductions outside the inner axis | Preserves broadcast/empty-axis checks and purity |
| **Pointwise recurrence interchange** (`recurrence.py`) | Time `for` loop repeatedly mapping over a 1D domain where each lane reads only its own index | Moves time loop inside one parallel [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap) (state stays in lane registers) | Rejects neighbor reads, unproved shape changes, and aliasing writes |

---

## Data-parallel graph & contraction planning

| Pass | Triggering pattern | Transformation | Soundness guards |
|---|---|---|---|
| **Contraction-marginal pushdown** (`algebraic_rewrites.py`) | `Y = A @ B` followed by `Y.sum(axis=0\|1\|None)` | Rewrites to `A.sum(0) @ B`, `A @ B.sum(1)`, or `A.sum(0) @ B.sum(1)` ($O(MNK) \to O(MK + NK)$) | `Y` must be freshly allocated, pure, single-use (dead everywhere outside producer/consumer), unmutated between statements, identity `init = 0`; empty-axis guard prevents `0 * inf` / `0 * nan` mismatch |
| **Contraction-scan pushdown** (`algebraic_rewrites.py`) | `Y = A @ B` followed by `np.cumsum(Y, axis=0\|1)` | Rewrites to `np.cumsum(A, 0) @ B` or `A @ np.cumsum(B, 1)` | Single-use dead `Y`, unmutated operands, pure factors, identity `init = 0` |
| **Terminal scan elimination** (`algebraic_rewrites.py`) | `s = scan(⊕, x)` whose only live use is `s[-1]` (`n - 1`) | Replaces [`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan) + $O(N)$ buffer with single-pass [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce) | `s` freshly allocated and dead everywhere else; preserves `IndexError` on empty input when `init is None` |
| **Equal total-reduction dedup** (`algebraic_rewrites.py`) | `a = X.sum(0); b = X.sum(1); a.sum(), b.sum()` | Reuses first scalar total instead of reducing twice | Identical root 2D buffer (unmutated between reads), matching result dtype and associative `add` |
| **Single-pass dual-marginal fusion** (`algebraic_rewrites.py`) | `a = f(i, j).sum(0)` and `b = f(i, j).sum(1)` over the same pure 2D expression `f` | Fuses into one cache-friendly row-major strip pass (`DUAL_MARGINAL_STRIP = 64`) | Pure `f`, identical shapes, no intervening mutation of any buffer read by `f`, matching associative op and identity `init` |
| **Index network planning / GVE** (`index_network.py`) | Distributive `IndexMap(IndexReduce(...))` over ≥2 factors (`(+,*)`, tropical `(min/max,+)`, Boolean, `GF(2)`, inferred `(logaddexp,+)`) | Chooses minimum-cost variable elimination order via exact partition search, interval DP, or greedy hypergraph planner | Preserves shape checks, shared results, non-empty dimensions (`empty` dims retain source schedule to avoid `0 * inf`), and purity |
| **Contraction reassociation** (`reassociate.py`) | Chained bilinear contractions `(A @ B) @ C` (including latent attention `Q @ (C_kv @ W_uk)ᵀ`) | Emits runtime shape-guarded branch selecting lower-FLOP parenthesization | Pure operands, no intervening mutation, associative distributive arithmetic |

---

## Classical fusion {#fusion}

| Pass | Triggering pattern | Transformation | Soundness guards |
|---|---|---|---|
| **Map distribution & private workspace** (`map_distribution.py`) | Independent [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap) allocating lane-private scratch arrays | Distributes rectangular scratch into outer maps or interleaves bounded GPU workspace tiles | Lane-invariant allocation size; preserves zero-trip checks; commits only when fusion eliminates or bounds intermediates |
| **Vertical fusion** (`fusion.py`) | `Map→Map` (incl. affine views/transposes), `Map→Reduce`, `Map→Filter`, `Map→Scatter`, `Scan→Map`, nested independent maps | Single-pass fused operator with zero intermediate allocation | **Alias safety** (store-counter check prevents fusing past aliasing mutations), **single-use cost guard** (never duplicates expensive producers), pure body |
| **Filter fusion** (`fusion.py`) | `Filter→Filter` (`x[p][q]`); `Filter→Reduce` (`np.sum(x[x > 0])`) | `IndexFilter(p ∧ q)`; zero-alloc guarded `IndexReduce(where=p)` | Single use of compacted indices; **non-identity `init` guard** requires explicit identity `init` so empty `np.min(x[mask])` still raises `ValueError` |
| **Sibling fusion** (`fusion.py`) | Adjacent maps, reductions, or scatters over the same domain/index; two-pass `max` + `sum(exp(x - m))` | Multi-output [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap), multi-fold [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce), multi-channel [`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter), online `(m, s)` fold; CUDA disjoint-union batching | Proven equal symbolic extents (`IndexFacts`), no intervening mutation of shared inputs, pure bodies |

---

## Data-parallel tiling, scans & locality

| Pass | Triggering pattern | Transformation | Soundness guards |
|---|---|---|---|
| **Monoidal tiling** (`monoid_tile.py`) | Row-normalized contractions (`softmax(Q @ Kᵀ) @ V`, `logsumexp(H @ W)`, Gaussian RBF, causal/window masks) | Single-pass [`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile) with [`MonoidalTilePlan`](ir-reference.md#parakeet.syntax.ir.MonoidalTilePlan) (`flash_monoid`, `monoid_lse`, CPU BLAS-tiled `monoid_lse`) + `TileInterval` mask pruning | Verified associative rescaled monoid `(m, l, o)`, no intermediate reuse outside consumer, pure mask predicate |
| **Row pipeline fusion** (`fusion.py`) | Multi-stage per-row reduction + normalization chains (LayerNorm, RMSNorm) | Single-pass GPU warp-row pipeline | Matching row extents, pure elementwise stages |
| **Chunkwise scan** (`tile_scan.py`) | Affine (`s = a*s + b`) or bilinear matrix-state `for t:` loops | Division-free `C = 64` chunkwise GEMMs + parallel inter-chunk [`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan) | Exact affine/bilinear form verified on loop body; zero-safe decay products (no division by `cumprod(a)`) |
| **Pairwise fold tiling** (`pairwise_fold.py`) | [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap) wrapping ordered [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce) (`argmin`, [`par.fold`](api.md#parakeet.fold), `topk_fold`) over pairwise scores | Blocked L1/SRAM score tiles merged strictly left-to-right | Preserves exact left-to-right tie-breaking and NaN semantics |
| **Projected / interchanged / shared-factor / general tiling** (`tiling.py`, `shared_factors.py`) | Rank `≥ 2` map wrapping reduction (`@`, `einsum`, tropical); strided CPU `sum(axis=0)`; sibling contractions sharing a factor | [`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile) + [`TileStage`](ir-reference.md#parakeet.syntax.ir.TileStage) (CPU L1/L2 + `2×4` register tiles, CPU BLAS, CUDA `cublasLt` / TF32 WMMA, Metal `simdgroup_matrix`) | Associative combiner, no unhoistable checks or indirect gathers breaking tile bounds, disjoint output buffers |

---

## Operator differentiation rules

[`par.grad`](api.md#parakeet.grad) / [`par.jvp`](api.md#parakeet.jvp) emit adjoints directly as `Index*` operators:

| Forward operator | Reverse adjoint (`ȳ`) |
|---|---|
| `Map(f, X)` | `Map((∂f/∂x) * ȳ, X)` (summed over broadcast axes) |
| `Reduce(+, X)` / `Reduce(max, X)` / `Reduce(*, X)` | `broadcast(ȳ)` / `ȳ * (X == res) / tie_count` / zero-safe `ȳ * res / X` |
| `Scan(+, X)` | `ReverseScan(+, ȳ)` |
| `A @ B` | `ȳ @ B.T`, `A.T @ ȳ` |
| Gather `X[idx]` ↔ `par.scatter_add(n, idx, v)` | Exact linear transpose ([`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter) ↔ [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap) gather) |
| Attention / Cut Cross-Entropy / LayerNorm | Algebraic rematerialization (`flash_monoid_bwd`, `cce_bwd`) saving only `O(T · D)` statistics |
| [`IndexWavefront`](ir-reference.md#parakeet.syntax.ir.IndexWavefront) | Differentiated structurally via SSA [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur) VJP & JVP on parallel hyperplanes (`ssa/autodiff.py`) |

---

**See also:** [Algebraic graph & optimization](algebra.md) · [Compiler pipeline](internals.md) · [Errors & debugging](debugging.md)
