# Index-space IR & tiling

This page documents Parakeet's internal operator IR: the **5-op value-level SSA
core** (`parakeet/ssa/`), its explicit control-flow nodes, the post-AD
`IndexTile` locality schedule, and how late `bufferize` lowers those 5
topological primitives onto bufferized `Index*` statements for multi-target code
generation.

For the full end-to-end journey from Python syntax through SSA optimization,
autodiff, tiling, and backend lowering, see the
[compiler architecture visual abstract](internals.md) (`diag-compiler-overview.svg`).

---

## Direct staged elaboration (no separate `indexify` pass) {#what-the-index-prefix-means}

At the Python surface, operations are *array-driven* (`X[:, None] - Y[None, :]`,
`X.T`, `X[::2]`, `np.sum(x, axis=1)`). Optimizing array-driven nodes directly
causes a combinatorial explosion of rules (`Map ∘ Transpose`,
`Reduce ∘ Broadcast`, …).

Parakeet avoids a separate middle-end "indexification" pass altogether:
**staged frontend elaboration** turns delayed array expressions directly into
coordinate-driven operators parameterized only by an integer coordinate box
`shape = (N₀, N₁, …)` and a body indexed by integer coordinates `(i, j, …)`.
Views, broadcasts, transposes, slices, and ragged CSR accesses disappear into
plain coordinate indexing (`TensorGet(src, c0, ..., ck)` in value-level SSA IR)
during elaboration itself:

* `x[:, None] - y[None, :]`, `x.T * 2.0`, `par.allpairs(...)`, and independent
  comprehensions all elaborate directly to **`Map`** (`SSAMap` / `IndexMap`).
* `par.ireduce(...)`, `np.sum(...)`, `np.argmin(...)`, `par.fold(...)`, and
  lifted reduction loops all converge directly to **`Reduce(fold)`**
  (`SSAReduce` / `IndexReduce`).

<figure markdown="span">
  ![Staged elaboration collapses diverse array-driven Python and NumPy operations directly into coordinate-driven Map and Reduce operators](assets/diag-indexification.svg)
  <figcaption><strong>Figure 1.</strong> Staged frontend elaboration lowers broadcasts, transposes, slices, comprehensions, and explicit <code>par.*</code> calls directly into coordinate-driven <code>Map</code> / <code>IndexMap</code> and <code>Reduce</code> / <code>IndexReduce</code> operators with no separate middle-end indexification pass.</figcaption>
</figure>

---

## The 5-op value-level SSA core (`parakeet/ssa/`) {#why-this-set}

Parakeet separates **data-dependence topology** (5 value-level SSA primitives),
**algebraic combiners** (`Fold` + `Carry`), and **locality schedules**
(`IndexTile` / `IndexTileHint`):

| 5-Op SSA Core (`parakeet/ssa/`) | Inputs → Output(s) | Semantics & Edge-Case Preservation | Bufferized `Index*` Lowering |
|---|---|---|---|
| [`SSAMap`](#map) (`Map`) | `(coord -> tuple[scalar]) -> tuple[Tensor]` | 0-dependence N-D grid. Pure `TensorGet(src, c0, ..., ck)` reads replace flat buffer stride arithmetic. | `IndexMap` |
| [`SSAReduce`](#reduce-and-fold) (`Reduce`) | `(coord -> values) -> tuple[scalar]` | N-D collapse parameterized by any `Fold` + `Carry` with optional `where` guard. Parallel tree when `analyze_combiner_ir` proves associativity; ordered left-to-right `Carry` otherwise. | `IndexReduce` |
| [`SSARecur`](#wavefront) (`Recur`) | `causal N-D grid -> tuple[Tensor]` | **Unifies 1D scans and N-D wavefronts.** Parameterized by negative causal `offsets`, boundary `init_regions`, `step_body`, multi-field `fields`, and optional diagonal `band`. When 1D with `offsets == ((-1,),)` and proven associative/affine/matrix law → 3-stage parallel chunk scan / SSD; otherwise → hyperplane-blocked rolling wavefront. | `IndexScan` (1D) / `IndexWavefront` (N-D) |
| [`SSAExpand`](#expand) (`Expand`) | `1-to-K ragged -> (flat_vals, offsets, total)` | Lock-free two-pass count → exclusive prefix sum → parallel emit. Preserves exact `offsets` and `total`. `0/1` boolean compaction (`is_filter=True`) is the `count ∈ {0, 1}` specialization with algebraic rule `Reduce(Expand(0/1, p), body) → Reduce(body, where=p)`. | `IndexExpand` / `IndexFilter` (`is_filter=True`) |
| [`SSAScatter`](#scatter) (`Scatter`) | `indexed accumulation -> tuple[Tensor]` | Functional indexed accumulation parameterized by a `Fold` (`add`/`mul`/`min`/`max`/`bit*`/custom CAS). Explicit `op="assign"` mandates `ordered=True` and is never reordered when duplicate destinations are possible. | `IndexScatter` |

### Explicit control flow, functional views & post-AD schedules

Keeping topology minimal does not hide control flow or memory semantics:

* **Explicit control flow (in SSA IR):** `SSAIf` (with `SSAPhi` value merges),
  `SSAWhile`, `SSAForRange` (dynamic-trip or non-affine loops that do not lift
  into `SSARecur`), `SSACheck` (bounds/domain guards, hoisted when
  loop-invariant and never silently dropped), and [`SSACallSub` / `CallSub`](#callsub)
  (outlined homogeneous layer blocks for $O(1)$ deep-model scaling).
* **Functional views & updates (in SSA IR):** `SliceView` (carrying explicit
  `view_of` lineage), `SetItem`, and `SetSlice` represent in-place NumPy views
  and mutations as versioned SSA tensor values. During late
  `parakeet.ssa.bufferize`, updates reuse storage in-place whenever no earlier
  SSA consumer or saved AD primal remains live past the mutation point, and
  insert minimal copy-on-write copies otherwise.
* **Post-AD schedule annotations (`IndexTile` / `IndexTileHint`):** attached
  **after** autodiff and **before** late bufferization, wrapping `Map`,
  `Reduce`, and `Recur` subgraphs with cache/SRAM/monoidal blocking schedules
  without altering value semantics.

<figure markdown="span">
  ![Parakeet index-space operator basis: irreducible dependence patterns, IndexFilter shortcut, and IndexTile schedule](assets/diag-operator-basis.svg)
  <figcaption><strong>Figure 2.</strong> How the 5 topological dependence patterns map onto bufferized <code>Index*</code> primitives (including the <code>0/1</code> <code>IndexFilter</code> specialization and the 1D/N-D lowering of <code>Recur</code>) plus the post-AD <code>IndexTile</code> blocking schedule.</figcaption>
</figure>

---

## Detailed operator semantics & traversal contours {#the-eight-operators}

### `Map` (`SSAMap` / `IndexMap`) {#map}

Zero inter-cell dependencies; every coordinate sits on wave `t = 0`. Triggered
by ufuncs, broadcasting, slices, `np.where`, independent comprehensions,
`par.map`, `par.imap`, `par.allpairs`, `par.outer_map`, and `par.parfor`.

<figure markdown="span">
  ![IndexMap traversal and generation contour: independent parallel N-D grid](assets/op-index-map.svg)
  <figcaption><strong>Figure 3.</strong> <code>Map</code> / <code>IndexMap</code>: every coordinate <code>(i, j)</code> executes independently on wave <code>t = 0</code>.</figcaption>
</figure>

### `Reduce` (`SSAReduce` / `IndexReduce`) {#reduce-and-fold}

Collapses an N-D coordinate box into one or more scalar accumulators (`folds`)
with optional `Carry` state fields and optional `where` predicate guard.
`par.ireduce`, `np.sum`, `np.argmin`, `par.fold`, and lifted reduction loops all
elaborate directly here. Associative combiners (built-in or proven by
[algebraic property inference](algebra.md#algebraic-property-inference)) run as
parallel trees; ordered `Carry` folds (`argmin`, `par.fold`, `topk_fold`) merge
strictly left-to-right to preserve exact tie and NaN rules.

<figure markdown="span">
  ![IndexReduce traversal contour: parallel binary reduction tree vs ordered left-to-right carry](assets/op-index-reduce.svg)
  <figcaption><strong>Figure 4.</strong> <code>Reduce</code> / <code>IndexReduce</code>: parallel tree reduction for associative combiners vs. ordered left-to-right <code>Carry</code> merges.</figcaption>
</figure>

### `Recur` — 1D prefix scan (`SSARecur` → `IndexScan`) {#scan}

When `SSARecur` has rank 1 and causal displacement `offsets = ((-1,),)`, it
represents a 1-D causal prefix `y[i] = x₀ ⊕ … ⊕ xᵢ` with a fused `emit` block
and lowers to `IndexScan`. Associative combiners execute via a 3-stage parallel
chunk scan; affine and bilinear recurrences rewrite via
[chunkwise state-space duality](algebra.md#chunkwise-state-space-duality).

<figure markdown="span">
  ![IndexScan traversal contour: causal prefix chain and 3-stage parallel chunk scan](assets/op-index-scan.svg)
  <figcaption><strong>Figure 5.</strong> 1D <code>Recur</code> / <code>IndexScan</code>: logical prefix dependence lowered to a 3-stage parallel chunk scan or chunked GEMMs.</figcaption>
</figure>

### `Expand` — 0/1 boolean compaction (`SSAExpand(is_filter=True)` → `IndexFilter`) {#filter-and-expand}

The `count ∈ {0, 1}` specialization of `SSAExpand` (`is_filter=True`, lowering
to `IndexFilter`) enables direct algebraic simplification rules
`Filter ∘ Filter → p ∧ q` and `Reduce(Expand(0/1, p), body) → Reduce(body, where=p)`
with zero intermediate allocation.

<figure markdown="span">
  ![IndexFilter traversal contour: boolean mask compacted in order via prefix offsets](assets/op-index-filter.svg)
  <figcaption><strong>Figure 6.</strong> <code>Expand(is_filter=True)</code> / <code>IndexFilter</code>: parallel predicate count, prefix offsets, and compacted emission.</figcaption>
</figure>

### `Expand` — 1-to-K ragged expansion (`SSAExpand` → `IndexExpand`) {#expand}

Lock-free two-pass `1-to-K` ragged expansion (`count_body` → exclusive prefix
sum → parallel `emit_body`) producing `(flat_vals, offsets, total)`. Powers
`par.flatmap`, `par.filter_pairs`, ragged comprehensions, and `RaggedArray`
gathers.

<figure markdown="span">
  ![IndexExpand traversal contour: count, prefix offsets, and parallel 1-to-K ragged emission](assets/op-index-expand.svg)
  <figcaption><strong>Figure 7.</strong> <code>Expand</code> / <code>IndexExpand</code>: lock-free two-pass 1-to-K expansion into <code>RaggedArray</code>.</figcaption>
</figure>

### `Scatter` (`SSAScatter` / `IndexScatter`) {#scatter}

Multi-channel indexed accumulation parameterized by a `Fold` (`add`, `mul`,
`min`, `max`, bitwise ops, or custom CAS) with optional `where` guard. Exact AD
adjoint of gather `x[idx]`; sibling scatters sharing destinations fuse into one
thread-privatized CPU pass or atomic CUDA kernel. Explicit `op="assign"` always
sets `ordered=True` so duplicate destination writes preserve source order.

<figure markdown="span">
  ![IndexScatter traversal contour: irregular crossing writes folding into shared destination bins](assets/op-index-scatter.svg)
  <figcaption><strong>Figure 8.</strong> <code>Scatter</code> / <code>IndexScatter</code>: colliding writes fold associatively via privatized CPU buffers or GPU atomics (or execute in order for <code>assign</code>).</figcaption>
</figure>

### `Recur` — N-D causal wavefront (`SSARecur` → `IndexWavefront`) {#wavefront}

General N-D causal hyperplane recurrence parameterized by static predecessor
`offsets`, boundary `init_regions`, optional diagonal `band`, and hyperplane
`normal`. Large 2D and N-D causal sweeps automatically use **macro-tile
hyperplane blocking** (reducing parallel barriers while improving cache locality
inside each tile) and bounded rolling ring storage. Supports both forward-mode
linearization (`par.jvp`) and **$O(\sqrt{T})$ checkpointed reverse-mode AD**
(`par.grad` / `par.value_and_grad` / `par.vjp`) on CPU and CUDA.

<figure markdown="span">
  ![IndexWavefront traversal contour: anti-diagonal hyperplanes i+j=d with 3-neighbor causal dependencies](assets/op-index-wavefront.svg)
  <figcaption><strong>Figure 9.</strong> N-D <code>Recur</code> / <code>IndexWavefront</code>: parallel hyperplane sweep in bounded rolling storage.</figcaption>
</figure>

### `IndexTile` (post-AD locality schedule) {#tile}

Optimizer-emitted composable N-D blocking schedule (`level = "cache" | "shared"
| "register"`) with explicit `TileStage` scratch buffers. Attached **after** AD
so one unified scheduler tiles both forward and backward graphs — driving CPU
L1/L2 blocking + `2×4` register jamming, Metal `threadgroup` +
`simdgroup_matrix`, and CUDA `__shared__` + `mma.sync` Tensor Cores from one
representation.

<figure markdown="span">
  ![IndexTile traversal contour: coarse parallel output tiles with blocked K-strip SRAM staging](assets/op-index-tile.svg)
  <figcaption><strong>Figure 10.</strong> <code>IndexTile</code>: parallel output tiles streaming K-strips through on-chip cache or GPU shared memory.</figcaption>
</figure>

### `CallSub` (outlined homogeneous blocks) {#callsub}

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
print(spec.operators)           # pre-pass operator IR
print(spec.ir)                  # lowered loop IR
print(spec.source)              # host C source
print(spec.kernels)             # CUDA / Metal kernels

# Summary of which algebraic rewrites fired
print(par.show_rewrite(fn, *args).summary())
```

---

**Next:** [Algebraic graph & optimization](algebra.md) explains how Parakeet
infers algebraic properties per specialization (`spec.algebra`), caches analyses
in `AnalysisContext`, and runs GVE, cross-statement pushdown, and monoidal
tiling.
