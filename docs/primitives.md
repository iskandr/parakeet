# Core IR and tiling

Parakeet represents array computations in two closely related coordinate-indexed
operator IRs:

* The bufferized `Index*` IR (`parakeet.syntax.ir`), emitted by staged
  elaboration and consumed by the default middle-end passes.
* The 5-operator value-level SSA IR (`parakeet.ssa.ir`), shipped as an opt-in
  bridge (`config.ssa_ir = True`, default `False`) that lifts, verifies,
  simplifies, and bufferizes back to `Index*` IR before middle-end passes, and
  serves as the target pre-bufferization IR (`#253` / `#133`).

Node names link to their class definitions in the
[IR reference](ir-reference.md). See [Compiler pipeline](internals.md) for the
stage-by-stage pass order.

---

## Why "value-level SSA"? (`Index*` IR vs. `parakeet.ssa`) {#why-ssa}

A natural question is whether the default `Index*` IR (`parakeet.syntax.ir`) is
already in SSA form. **It is not** — `parakeet.syntax.ir` is an *imperative,
bufferized* IR for both scalars and arrays:

* **Mutable buffers (`BufType`):** arrays are heap allocations
  ([`Alloc`](ir-reference.md#parakeet.syntax.ir.Alloc)) mutated in place via
  [`Store`](ir-reference.md#parakeet.syntax.ir.Store) and read via
  [`Load`](ir-reference.md#parakeet.syntax.ir.Load), so two array variables can
  silently alias the same backing pointer.
* **Mutable scalars (`Assign`):** loop accumulators and branches reassign the
  same [`Var`](ir-reference.md#parakeet.syntax.ir.Var) in place with
  [`Assign`](ir-reference.md#parakeet.syntax.ir.Assign) rather than producing
  fresh definitions and explicit $\phi$-merges.

In contrast, `parakeet.ssa.ir` is **value-level tensor SSA**:

* Every tensor and scalar is an **immutable single-assignment value**
  ([`SSAVal`](ir-reference.md#parakeet.ssa.ir.SSAVal) with
  [`TensorType`](ir-reference.md#parakeet.ssa.ir.TensorType)) produced directly
  by one of the 5 core operators (`Map`, `Reduce`, `Recur`, `Expand`,
  `Scatter`), functional view/update ops
  ([`SliceView`](ir-reference.md#parakeet.ssa.ir.SliceView),
  [`SetItem`](ir-reference.md#parakeet.ssa.ir.SetItem),
  [`SetSlice`](ir-reference.md#parakeet.ssa.ir.SetSlice)), or an explicit
  [`SSAPhi`](ir-reference.md#parakeet.ssa.ir.SSAPhi) merge at control-flow
  joins.
* There are **no** `Alloc`, `Load`, or `Store` nodes until late
  `bufferize_ssa_to_ir` assigns storage and inserts minimal copy-on-write
  copies. Eliminating pointer aliasing and in-place mutation makes structural
  autodiff (`ssa_jvp` / `ssa_vjp` / `ssa_hvp`), algebraic fusion, and
  rematerialization sound by construction.

*(Naming note: conceptually the 5 operators are simply `Map`, `Reduce`,
`Recur`, `Expand`, and `Scatter`. During the Wave 6 transition while both IRs
coexist, their Python classes in `parakeet.ssa.ir` carry an `SSA` prefix —
`SSAMap`, `SSAReduce`, `SSARecur`, `SSAExpand`, `SSAScatter` — to avoid name
collisions with `parakeet.syntax.ir` (`If`, `ForRange`, `While`, `Function`)
and Python builtins.)*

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
plain coordinate indexing during elaboration itself:

* `x[:, None] - y[None, :]`, `x.T * 2.0`, `par.allpairs(...)`, and independent
  comprehensions all elaborate directly to [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap)
  (lifted to [`SSAMap`](ir-reference.md#parakeet.ssa.ir.SSAMap) with pure
  [`TensorGet`](ir-reference.md#parakeet.ssa.ir.TensorGet) reads under `ssa_ir=True`).
* `par.ireduce(...)`, `np.sum(...)`, `np.argmin(...)`, `par.fold(...)`, and
  lifted reduction loops all converge directly to [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce)
  (lifted to [`SSAReduce`](ir-reference.md#parakeet.ssa.ir.SSAReduce)).

<figure markdown="span">
  ![Staged elaboration collapses diverse array-driven Python and NumPy operations directly into coordinate-driven IndexMap and IndexReduce primitives](assets/diag-indexification.svg)
  <figcaption><strong>Figure 1.</strong> Staged frontend elaboration lowers broadcasts, transposes, slices, comprehensions, and explicit <code>par.*</code> calls directly into coordinate-driven <code>IndexMap</code> and <code>IndexReduce</code> operators with no separate middle-end indexification pass.</figcaption>
</figure>

---

## The 5-op value-level SSA core (`parakeet/ssa/`) {#why-this-set}

The 5-op value-level SSA IR separates **data-dependence topology** (5 core ops
over [`TensorType`](ir-reference.md#parakeet.ssa.ir.TensorType)
[`SSAVal`](ir-reference.md#parakeet.ssa.ir.SSAVal) values), **algebraic
combiners** ([`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) +
[`Carry`](ir-reference.md#parakeet.syntax.ir.Carry)), and **locality schedules**
([`IndexTileHint`](ir-reference.md#parakeet.ssa.ir.IndexTileHint) /
[`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile)):

| 5-Op SSA Core (`parakeet.ssa.ir`) | Inputs → Output(s) | Semantics & Edge-Case Preservation | Bufferized `Index*` IR (`parakeet.syntax.ir`) |
|---|---|---|---|
| [`SSAMap`](ir-reference.md#parakeet.ssa.ir.SSAMap) ([details](#map)) | `(coord -> tuple[scalar]) -> tuple[Tensor]` | 0-dependence N-D grid. Pure [`TensorGet`](ir-reference.md#parakeet.ssa.ir.TensorGet) reads replace flat buffer stride arithmetic. | [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap) |
| [`SSAReduce`](ir-reference.md#parakeet.ssa.ir.SSAReduce) ([details](#reduce-and-fold)) | `(coord -> values) -> tuple[scalar]` | N-D collapse parameterized by any [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) + [`Carry`](ir-reference.md#parakeet.syntax.ir.Carry) with optional `where` guard (`mean`, `var`, and `softmax` are [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) payloads, not separate operators). Parallel tree when `analyze_combiner_ir` proves associativity; ordered left-to-right [`Carry`](ir-reference.md#parakeet.syntax.ir.Carry) otherwise. | [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce) |
| [`SSARecur`](ir-reference.md#parakeet.ssa.ir.SSARecur) ([1D](#scan) · [N-D](#wavefront)) | `causal N-D grid -> tuple[Tensor]` | **Unifies 1D `Scan` and N-D `Wavefront` specializations.** Parameterized by negative causal `offsets`, boundary `init_regions`, `step_body`, multi-field `fields`, and optional diagonal `band`. When 1D with `offsets == ((-1,),)` (`Scan`) → 3-stage parallel chunk scan / SSD; otherwise (N-D `Wavefront`) → hyperplane-blocked rolling wavefront. | [`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan) (1D) / [`IndexWavefront`](ir-reference.md#parakeet.syntax.ir.IndexWavefront) (N-D) |
| [`SSAExpand`](ir-reference.md#parakeet.ssa.ir.SSAExpand) ([filter](#filter-and-expand) · [expand](#expand)) | `1-to-K ragged -> (flat_vals, offsets, total)` | Lock-free two-pass count → exclusive prefix sum → parallel emit. Preserves exact `offsets` and `total`. `Filter` (`is_filter=True`) is the `K ∈ {0, 1}` specialization with rule `Reduce(Expand(K ∈ {0, 1}, p), body) → Reduce(body, where=p)`. | [`IndexExpand`](ir-reference.md#parakeet.syntax.ir.IndexExpand) / [`IndexFilter`](ir-reference.md#parakeet.syntax.ir.IndexFilter) (`is_filter=True`) |
| [`SSAScatter`](ir-reference.md#parakeet.ssa.ir.SSAScatter) ([details](#scatter)) | `indexed accumulation -> tuple[Tensor]` | Functional indexed accumulation parameterized by a [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) (`add`/`mul`/`min`/`max`/`bit*`/custom CAS). `assign` is the `ordered=True` payload and is never reordered when duplicate destinations are possible. | [`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter) |

### Explicit control flow, functional views & shipping status

* **Explicit control flow (in SSA IR):** [`SSAIf`](ir-reference.md#parakeet.ssa.ir.SSAIf) (with [`SSAPhi`](ir-reference.md#parakeet.ssa.ir.SSAPhi) value merges),
  [`SSAWhile`](ir-reference.md#parakeet.ssa.ir.SSAWhile), [`SSAForRange`](ir-reference.md#parakeet.ssa.ir.SSAForRange) (dynamic-trip or non-affine loops that do not lift
  into [`SSARecur`](ir-reference.md#parakeet.ssa.ir.SSARecur)), [`SSACheck`](ir-reference.md#parakeet.ssa.ir.SSACheck)
  (bounds/domain guards, hoisted when loop-invariant and never silently dropped),
  and [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) / [`SSACallSub`](ir-reference.md#parakeet.ssa.ir.SSACallSub)
  (outlined homogeneous layer blocks for $O(1)$ deep-model scaling).
* **Functional views & updates (in SSA IR):**
  [`SliceView`](ir-reference.md#parakeet.ssa.ir.SliceView) (explicit `view_of`
  lineage), [`SetItem`](ir-reference.md#parakeet.ssa.ir.SetItem), and
  [`SetSlice`](ir-reference.md#parakeet.ssa.ir.SetSlice) represent NumPy views
  and mutations as versioned SSA tensors; `bufferize_ssa_to_ir` reuses storage
  in-place when no earlier SSA consumer remains live past the mutation point and
  inserts minimal copy-on-write copies otherwise.
* **Shipping status vs. Wave 6 target:** On `master`, `config.ssa_ir` defaults
  to `False`. When enabled (`par.options(ssa_ir=True)`), `pipeline.run` lifts
  `Index*` IR to SSA, runs `verify_ssa` + `ssa_algebraic_simplify`, and
  bufferizes back to `Index*` IR **before** running middle-end optimization and
  [`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile) scheduling. Moving
  autodiff and unified [`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile) scheduling directly onto the SSA IR ahead of
  late bufferization is in-progress Wave 6 work (`#253` / `#133`).

<figure markdown="span">
  ![Parakeet index-space operator basis: irreducible dependence patterns, IndexFilter shortcut, and IndexTile schedule](assets/diag-operator-basis.svg)
  <figcaption><strong>Figure 2.</strong> How the 5 topological dependence patterns map onto bufferized <code>Index*</code> primitives (including the <code>0/1</code> <code>IndexFilter</code> specialization and the 1D/N-D lowering of <code>Recur</code>) plus the optimizer-derived <code>IndexTile</code> blocking schedule.</figcaption>
</figure>

---

## Detailed operator semantics & traversal contours {#the-eight-operators}

### [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap) / [`SSAMap`](ir-reference.md#parakeet.ssa.ir.SSAMap) {#map}

Zero inter-cell dependencies; every coordinate sits on wave `t = 0`. Triggered
by ufuncs, broadcasting, slices, `np.where`, independent comprehensions,
[`par.map`](api.md#parakeet.map), [`par.imap`](api.md#parakeet.imap), [`par.allpairs`](api.md#parakeet.allpairs), [`par.outer_map`](api.md#parakeet.outer_map), and [`par.parfor`](api.md#parakeet.parfor).

<figure markdown="span">
  ![IndexMap traversal and generation contour: independent parallel N-D grid](assets/op-index-map.svg)
  <figcaption><strong>Figure 3.</strong> <code>IndexMap</code> / <code>SSAMap</code>: every coordinate <code>(i, j)</code> executes independently on wave <code>t = 0</code>.</figcaption>
</figure>

### [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce) / [`SSAReduce`](ir-reference.md#parakeet.ssa.ir.SSAReduce) {#reduce-and-fold}

Collapses an N-D coordinate box into one or more scalar accumulators
([`Fold`](ir-reference.md#parakeet.syntax.ir.Fold)) with optional
[`Carry`](ir-reference.md#parakeet.syntax.ir.Carry) state fields and optional
`where` predicate guard. [`par.ireduce`](api.md#parakeet.ireduce), `np.sum`, `np.argmin`, [`par.fold`](api.md#parakeet.fold), and
lifted reduction loops all elaborate directly here; higher-level statistics and
normalizers (`mean`, `var`, `softmax`) lower as structured [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) payloads
rather than separate operators. Associative combiners
(built-in or proven by
[algebraic property inference](algebra.md#algebraic-property-inference)) run as
parallel trees; ordered [`Carry`](ir-reference.md#parakeet.syntax.ir.Carry) folds (`argmin`, `par.fold`, `topk_fold`) merge
strictly left-to-right to preserve exact tie and NaN rules.

<figure markdown="span">
  ![IndexReduce traversal contour: parallel binary reduction tree vs ordered left-to-right carry](assets/op-index-reduce.svg)
  <figcaption><strong>Figure 4.</strong> <code>IndexReduce</code> / <code>SSAReduce</code>: parallel tree reduction for associative combiners vs. ordered left-to-right <code>Carry</code> merges.</figcaption>
</figure>

### [`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan) / 1D [`SSARecur`](ir-reference.md#parakeet.ssa.ir.SSARecur) {#scan}

1-D causal prefix `y[i] = x₀ ⊕ … ⊕ xᵢ` with a fused `emit` block (represented
in `parakeet/ssa/` as rank-1 [`SSARecur`](ir-reference.md#parakeet.ssa.ir.SSARecur) with `offsets = ((-1,),)`). Associative
combiners execute via a 3-stage parallel chunk scan; affine and bilinear
recurrences rewrite via
[chunkwise state-space duality](algebra.md#chunkwise-state-space-duality).

<figure markdown="span">
  ![IndexScan traversal contour: causal prefix chain and 3-stage parallel chunk scan](assets/op-index-scan.svg)
  <figcaption><strong>Figure 5.</strong> <code>IndexScan</code> / 1D <code>SSARecur</code>: logical prefix dependence lowered to a 3-stage parallel chunk scan or chunked GEMMs.</figcaption>
</figure>

### [`IndexFilter`](ir-reference.md#parakeet.syntax.ir.IndexFilter) / [`SSAExpand`](ir-reference.md#parakeet.ssa.ir.SSAExpand) (`is_filter=True`) {#filter-and-expand}

`Filter` ([`IndexFilter`](ir-reference.md#parakeet.syntax.ir.IndexFilter)) is the `K ∈ {0, 1}` specialization of `Expand`,
enabling direct algebraic simplification rules `Filter ∘ Filter → p ∧ q` and
`Filter ∘ Reduce → IndexReduce(where=p)` with zero intermediate allocation.

<figure markdown="span">
  ![IndexFilter traversal contour: boolean mask compacted in order via prefix offsets](assets/op-index-filter.svg)
  <figcaption><strong>Figure 6.</strong> <code>IndexFilter</code> / <code>SSAExpand(is_filter=True)</code>: parallel predicate count, prefix offsets, and compacted emission.</figcaption>
</figure>

### [`IndexExpand`](ir-reference.md#parakeet.syntax.ir.IndexExpand) / [`SSAExpand`](ir-reference.md#parakeet.ssa.ir.SSAExpand) {#expand}

Lock-free two-pass `1-to-K` ragged expansion (`count_body` → exclusive prefix
sum → parallel `emit_body`) producing `(flat_vals, offsets, total)`. Powers
[`par.flatmap`](api.md#parakeet.flatmap), [`par.filter_pairs`](api.md#parakeet.filter_pairs), ragged comprehensions, and [`RaggedArray`](api.md#parakeet.RaggedArray)
gathers.

<figure markdown="span">
  ![IndexExpand traversal contour: count, prefix offsets, and parallel 1-to-K ragged emission](assets/op-index-expand.svg)
  <figcaption><strong>Figure 7.</strong> <code>IndexExpand</code> / <code>SSAExpand</code>: lock-free two-pass 1-to-K expansion into <code>RaggedArray</code>.</figcaption>
</figure>

### [`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter) / [`SSAScatter`](ir-reference.md#parakeet.ssa.ir.SSAScatter) {#scatter}

Multi-channel indexed accumulation parameterized by a [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) (`add`, `mul`,
`min`, `max`, bitwise ops, or custom CAS) with optional `where` guard. Exact AD
adjoint of gather `x[idx]`; sibling scatters sharing destinations fuse into one
thread-privatized CPU pass or atomic CUDA kernel. Explicit `op="assign"` always
sets `ordered=True` so duplicate destination writes preserve source order.

<figure markdown="span">
  ![IndexScatter traversal contour: irregular crossing writes folding into shared destination bins](assets/op-index-scatter.svg)
  <figcaption><strong>Figure 8.</strong> <code>IndexScatter</code> / <code>SSAScatter</code>: colliding writes fold associatively via privatized CPU buffers or GPU atomics (or execute in order for <code>assign</code>).</figcaption>
</figure>

### [`IndexWavefront`](ir-reference.md#parakeet.syntax.ir.IndexWavefront) / N-D [`SSARecur`](ir-reference.md#parakeet.ssa.ir.SSARecur) {#wavefront}

General N-D causal hyperplane recurrence parameterized by static predecessor
`offsets`, boundary `init_regions`, optional diagonal `band`, and hyperplane
`normal`. Large 2D and N-D causal sweeps automatically use **macro-tile
hyperplane blocking** (reducing parallel barriers while improving cache locality
inside each tile) and bounded rolling ring storage. Supports both forward-mode
linearization ([`par.jvp`](api.md#parakeet.jvp)) and **$O(\sqrt{T})$ checkpointed reverse-mode AD**
([`par.grad`](api.md#parakeet.grad) / [`par.value_and_grad`](api.md#parakeet.value_and_grad) / [`par.vjp`](api.md#parakeet.vjp)) on CPU and CUDA.

<figure markdown="span">
  ![IndexWavefront traversal contour: anti-diagonal hyperplanes i+j=d with 3-neighbor causal dependencies](assets/op-index-wavefront.svg)
  <figcaption><strong>Figure 9.</strong> <code>IndexWavefront</code> / N-D <code>SSARecur</code>: parallel hyperplane sweep in bounded rolling storage.</figcaption>
</figure>

### [`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile) (blocking & monoidal locality schedule) {#tile}

Optimizer-emitted composable N-D blocking schedule (`level = "cache" | "shared"
| "register"`) with explicit `TileStage` scratch buffers (and corresponding
[`IndexTileHint`](ir-reference.md#parakeet.ssa.ir.IndexTileHint) metadata in
SSA IR). Drives CPU L1/L2 blocking + `2×4` register jamming, Metal
`threadgroup` + `simdgroup_matrix`, and CUDA `__shared__` + `mma.sync` Tensor
Cores from one unified IR node.

<figure markdown="span">
  ![IndexTile traversal contour: coarse parallel output tiles with blocked K-strip SRAM staging](assets/op-index-tile.svg)
  <figcaption><strong>Figure 10.</strong> <code>IndexTile</code>: parallel output tiles streaming K-strips through on-chip cache or GPU shared memory.</figcaption>
</figure>

### [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) (outlined homogeneous blocks) {#callsub}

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
infers algebraic properties per specialization (`spec.algebra`), lifts `Index*`
IR into [`AlgebraicGraph`](ir-reference.md#parakeet.transforms.algebraic_graph.AlgebraicGraph), and runs GVE, cross-statement pushdown, and monoidal
tiling.
