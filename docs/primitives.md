# Index-space IR & tiling

This page introduces Parakeet's internal IR: **7 core coordinate-driven
`Index*` primitives** (`IndexMap`, `IndexReduce`, `IndexScan`, `IndexFilter`,
`IndexExpand`, `IndexScatter`, `IndexWavefront`), plus the optimizer-emitted
locality schedule (`IndexTile`) and outlined reusable blocks (`CallSub`). Every
NumPy expression, comprehension, PyTorch module, pandas query, and
[user-facing operator](operators.md) lowers onto these 7 primitives during
[elaboration](internals.md#2-elaboration).

## What the `Index` prefix means {#what-the-index-prefix-means}

At the Python surface, operations are *array-driven* (`X[:, None] - Y[None, :]`,
`X.T`, `X[::2]`). Optimizing array-driven nodes directly causes a combinatorial
explosion of rules (`Map ∘ Transpose`, `Reduce ∘ Broadcast`, …).

Parakeet **indexifies** every expression into a coordinate-driven `Index*`
operator that takes only an integer coordinate box `shape = (N₀, N₁, …)` and a
body parameterized by integer indices `(i, j, …)`. Views, broadcasts,
transposes, slices, and ragged CSR accesses collapse into plain integer address
arithmetic before optimization begins.

<figure markdown="span">
  ![Indexification collapses diverse array-driven Python and NumPy operations into coordinate-driven IndexMap and IndexReduce primitives](assets/diag-indexification.svg)
  <figcaption><strong>Figure 1.</strong> Indexification normalizes broadcasting, transposes, slices, comprehensions, and explicit <code>par.*</code> calls into coordinate-driven <code>IndexMap</code> and <code>IndexReduce</code> primitives.</figcaption>
</figure>

---

## The operator basis {#why-this-set}

The IR is organized by **data-dependence topology** and **output cardinality**:
irreducible dependence primitives (`IndexMap`, `IndexReduce`, `IndexScan`,
`IndexScatter`, `IndexWavefront`, `IndexExpand`), the `0/1` boolean compaction
shortcut (`IndexFilter`), the optimizer-emitted locality schedule (`IndexTile`),
and outlined reusable blocks (`CallSub`).

<figure markdown="span">
  ![Parakeet index-space operator basis: irreducible dependence patterns, IndexFilter shortcut, and IndexTile schedule](assets/diag-operator-basis.svg)
  <figcaption><strong>Figure 2.</strong> Parakeet's index-space operator basis: irreducible dependence patterns, the <code>0/1</code> boolean shortcut <code>IndexFilter</code>, and the optimizer-derived blocking schedule <code>IndexTile</code>.</figcaption>
</figure>

| IR Node | Domain & Cardinality | Execution & Tiling | Role |
|---|---|---|---|
| [`IndexMap`](#map) | Arbitrary N-D box, `1-to-1` independent | Parallel grid; wrapped in `IndexTile` when enclosing reductions | Irreducible 0-dependency grid |
| [`IndexReduce`](#reduce-and-fold) | Arbitrary N-D box → scalar/tuple `Fold` + `Carry`, optional `where` | `O(log K)` parallel tree (associative) or ordered left-to-right `Carry` | Irreducible axis collapse |
| [`IndexScan`](#scan) | 1-D causal prefix + fused `emit` (nests in `IndexMap` for N-D) | 3-stage parallel chunk scan or chunkwise GEMM duality | Irreducible prefix recurrence |
| [`IndexFilter`](#filter-and-expand) | 1-D boolean predicate → compacted `int64` indices + count | Two-pass count + prefix sum; folds into `IndexReduce(where=)` | `0/1` shortcut of `IndexExpand` |
| [`IndexExpand`](#expand) | 1-D outer domain → `1-to-K` flat `RaggedArray` + CSR offsets | Lock-free two-pass count → prefix sum → parallel emit | Irreducible ragged expansion |
| [`IndexScatter`](#scatter) | N-D source → data-dependent destination bins (`+`, `*`, `min`, `max`, `=`) | Thread-privatized CPU partials or GPU atomics; AD adjoint of gather | Irreducible irregular accumulation |
| [`IndexWavefront`](#wavefront) | N-D causal grid with static predecessor `offsets` & hyperplane `normal` | Parallel per hyperplane in bounded rolling ring planes | Irreducible N-D causal stencil/DP |
| [`IndexTile`](#tile) | N-D blocking (`tile_shape`) + on-chip `TileStage` scratch | CPU L1/L2 + `2×4` register tiles; Metal/CUDA shared memory + matrix units | Derived composable locality schedule |
| [`CallSub`](#callsub) | Outlined homogeneous sub-function call | Optimized & compiled once; invoked across repeated layers | $O(1)$ deep-model IR & compile scaling |

---

## Core IR nodes {#the-eight-operators}

### `IndexMap` {#map}

Zero inter-cell dependencies; every coordinate sits on wave `t = 0`. Triggers on
ufuncs, broadcasting, slices, `np.where`, comprehensions, `par.map`, `par.imap`,
`par.allpairs`, `par.outer_map`, and `par.parfor`.

<figure markdown="span">
  ![IndexMap traversal and generation contour: independent parallel N-D grid](assets/op-index-map.svg)
  <figcaption><strong>Figure 3.</strong> <code>IndexMap</code>: every coordinate <code>(i, j)</code> executes independently on wave <code>t = 0</code>.</figcaption>
</figure>

### `IndexReduce` {#reduce-and-fold}

Collapses an N-D coordinate box into one or more scalar accumulators (`folds`)
with optional `Carry` state fields and optional `where` predicate guard.
Associative combiners (built-in or proven by
[algebraic property inference](algebra.md#algebraic-property-inference)) run as
parallel trees; ordered `Carry` folds (`argmin`, `par.fold`, `topk_fold`) merge
strictly left-to-right to preserve exact tie and NaN rules.

<figure markdown="span">
  ![IndexReduce traversal contour: parallel binary reduction tree vs ordered left-to-right carry](assets/op-index-reduce.svg)
  <figcaption><strong>Figure 4.</strong> <code>IndexReduce</code>: parallel tree reduction for associative combiners vs. ordered left-to-right <code>Carry</code> merges.</figcaption>
</figure>

### `IndexScan` {#scan}

1-D causal prefix `y[i] = x₀ ⊕ … ⊕ xᵢ` with a fused `emit` block. Associative
combiners execute via a 3-stage parallel chunk scan; affine and bilinear `for`
loops rewrite via [chunkwise state-space duality](algebra.md#chunkwise-state-space-duality).

<figure markdown="span">
  ![IndexScan traversal contour: causal prefix chain and 3-stage parallel chunk scan](assets/op-index-scan.svg)
  <figcaption><strong>Figure 5.</strong> <code>IndexScan</code>: logical prefix dependence lowered to a 3-stage parallel chunk scan or chunked GEMMs.</figcaption>
</figure>

### `IndexFilter` {#filter-and-expand}

`0/1` specialization of `IndexExpand` kept explicit so `Filter ∘ Filter → p ∧ q`
and `Filter ∘ Reduce → IndexReduce(where=...)` fire with zero intermediate
allocation.

<figure markdown="span">
  ![IndexFilter traversal contour: boolean mask compacted in order via prefix offsets](assets/op-index-filter.svg)
  <figcaption><strong>Figure 6.</strong> <code>IndexFilter</code>: parallel predicate count, prefix offsets, and compacted emission.</figcaption>
</figure>

### `IndexExpand` {#expand}

Lock-free two-pass `1-to-K` ragged expansion (`count_fn` → exclusive prefix sum
→ parallel `emit_fn`) powering `par.flatmap`, `par.filter_pairs`, ragged
comprehensions, and `RaggedArray` gathers.

<figure markdown="span">
  ![IndexExpand traversal contour: count, prefix offsets, and parallel 1-to-K ragged emission](assets/op-index-expand.svg)
  <figcaption><strong>Figure 7.</strong> <code>IndexExpand</code>: lock-free two-pass 1-to-K expansion into <code>RaggedArray</code>.</figcaption>
</figure>

### `IndexScatter` {#scatter}

Multi-channel associative scatter (`+`, `*`, `min`, `max`, `=`) with optional
`where` guard. Exact AD adjoint of gather `x[idx]`; sibling scatters sharing
`target` fuse into one thread-privatized CPU pass or atomic CUDA kernel.

<figure markdown="span">
  ![IndexScatter traversal contour: irregular crossing writes folding into shared destination bins](assets/op-index-scatter.svg)
  <figcaption><strong>Figure 8.</strong> <code>IndexScatter</code>: colliding writes fold associatively via privatized CPU buffers or GPU atomics.</figcaption>
</figure>

### `IndexWavefront` {#wavefront}

General N-D causal hyperplane recurrence parameterized by static predecessor
`offsets` and hyperplane `normal`. Large 2D and N-D causal sweeps automatically
use **macro-tile hyperplane blocking** (reducing parallel barriers by 32×–64×
while improving cache locality inside each tile) and bounded rolling ring
storage. Supports both forward-mode linearization (`par.jvp`) and **$O(\sqrt{T})$
checkpointed reverse-mode AD** (`par.grad` / `par.value_and_grad` / `par.vjp`)
on CPU and CUDA.

<figure markdown="span">
  ![IndexWavefront traversal contour: anti-diagonal hyperplanes i+j=d with 3-neighbor causal dependencies](assets/op-index-wavefront.svg)
  <figcaption><strong>Figure 9.</strong> <code>IndexWavefront</code>: parallel hyperplane sweep in bounded rolling storage.</figcaption>
</figure>

### `IndexTile` {#tile}

Optimizer-emitted composable N-D blocking schedule (`level = "cache" | "shared"
| "register"`) with explicit `TileStage` scratch buffers. Drives CPU L1/L2
blocking + `2×4` register jamming, Metal `threadgroup` + `simdgroup_matrix`,
and CUDA `__shared__` + TF32 `mma.sync` from one unified IR node.

<figure markdown="span">
  ![IndexTile traversal contour: coarse parallel output tiles with blocked K-strip SRAM staging](assets/op-index-tile.svg)
  <figcaption><strong>Figure 10.</strong> <code>IndexTile</code>: parallel output tiles streaming K-strips through on-chip cache or GPU shared memory.</figcaption>
</figure>

### `CallSub` {#callsub}

Invocation of an outlined homogeneous sub-function created by
`outline_repeated_blocks` (`outline.py`). Encapsulates repeated deep-model
blocks (such as Transformer layers and their reverse-mode VJP slices) so every
middle-end pass, lowering step, and native compiler invocation runs **once per
unique block** rather than once per layer.

---

## Inspecting your own functions {#inspecting-your-own-functions}

Every artifact of a compiled specialization lives on `spec = fn.specialize(*args)`:

```python
import parakeet as par

spec = fn.specialize(*args)
print(spec.algebra)             # inferred algebraic laws & AlgebraicGraph
print(spec.footprint.format())  # peak live input + intermediate memory
print(spec.operators)           # pre-pass Index* operator IR
print(spec.ir)                  # lowered loop IR
print(spec.source)              # host C source
print(spec.kernels)             # CUDA / Metal kernels

# Summary of which algebraic rewrites fired
print(par.show_rewrite(fn, *args).summary())
```

---

**Next:** [Algebraic graph & optimization](algebra.md) explains how Parakeet
infers algebraic properties per specialization (`spec.algebra`), lifts `Index*`
IR into `AlgebraicGraph`, and runs GVE, cross-statement pushdown, and monoidal
tiling.
