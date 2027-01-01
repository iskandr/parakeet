# IR & data-parallel graph reference

Complete auto-generated reference for every internal compiler representation in
Parakeet:

* [`AlgebraicGraph`](#algebraic-graph-nodes-relations) nodes, cross-statement
  relations, and inferred algebraic laws (`parakeet.transforms.algebraic_graph`,
  `parakeet.transforms.algebraic_properties`).
* [Bufferized `Index*` IR](#bufferized-index-ir-parakeetsyntaxir) statements,
  control flow, scalar expressions, and lowered GPU/CPU tiling plans
  (`parakeet.syntax.ir`).
* [5-op value-level SSA IR](#opt-in-5-op-value-level-ssa-ir-parakeetssair)
  nodes (`parakeet.ssa.ir`, always-on in `pipeline.run`).

For conceptual walkthroughs of how these IRs fit together, see
[Compiler pipeline](internals.md), [Core IR & tiling](primitives.md), and
[Data-parallel optimization](algebra.md).

---

## Data-parallel graph nodes & relations {#algebraic-graph-nodes-relations}

::: parakeet.transforms.algebraic_graph.AlgebraicGraph

::: parakeet.transforms.algebraic_graph.AlgExpr

::: parakeet.transforms.algebraic_graph.InputNode

::: parakeet.transforms.algebraic_graph.CoordNode

::: parakeet.transforms.algebraic_graph.MapExpr

::: parakeet.transforms.algebraic_graph.ReduceExpr

::: parakeet.transforms.algebraic_graph.ScatterExpr

::: parakeet.transforms.algebraic_graph.ExpandExpr

::: parakeet.transforms.algebraic_graph.RecurrenceExpr

::: parakeet.transforms.algebraic_graph.CondExpr

::: parakeet.transforms.algebraic_graph.LoopExpr

::: parakeet.transforms.algebraic_graph.OpaqueOp

::: parakeet.transforms.algebraic_graph.AlgebraicRelation

::: parakeet.transforms.algebraic_graph.SharedInputs

::: parakeet.transforms.algebraic_graph.EqualReduction

::: parakeet.transforms.algebraic_graph.Normalized

::: parakeet.transforms.algebraic_graph.Separable

### Inferred combiner laws & summaries

::: parakeet.transforms.algebraic_properties.CoupledGroupLaw

::: parakeet.transforms.algebraic_properties.SemiringLaw

::: parakeet.transforms.algebraic_properties.HomomorphismLaw

::: parakeet.transforms.algebraic_properties.FunctionAlgebraicSummary

::: parakeet.transforms.algebraic_properties.StabilityFacts

::: parakeet.transforms.algebraic_properties.StructuralInvariant

::: parakeet.transforms.algebraic_properties.Exactness

---

## Bufferized `Index*` IR (`parakeet.syntax.ir`) {#bufferized-index-ir-parakeetsyntaxir}

### Core 5-op Index statements

::: parakeet.syntax.ir.IndexMap

For independent slice accumulations, `split_slice_rows` records the
number of original ranges. The [tiling pass](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/transforms/tiling.py#L3571)
can divide each range into smaller subranges. The field survives lowering
to [`ParLoop`](#parakeet.syntax.ir.ParLoop) so CUDA can assign one warp per
subrange. A zero leaves scheduling unchanged.

::: parakeet.syntax.ir.IndexReduce

On CUDA targets, associative 1-D and N-D scalar or multi-fold reductions lower
to a [`BlockReducePlan`](#parakeet.syntax.ir.BlockReducePlan) executed by
coalesced 256-thread blocks with warp-shuffle and shared-memory trees (or
order-preserving contiguous slices for non-commutative associative monoids),
with Direct PTX emission for checked-free commutative and witnessed-argument
reductions.

::: parakeet.syntax.ir.Fold

::: parakeet.syntax.ir.Carry

::: parakeet.syntax.ir.IndexScan

For example, a cumulative sum produces one prefix per input element.
When the compiler proves the combiner associative, CUDA can use a
[`ChainedScanPlan`](#parakeet.syntax.ir.ChainedScanPlan) to compute these
prefixes in one kernel. A block reads earlier tiles’ partial results in
order, so the combiner need not commute. See the
[lowering conditions](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/transforms/lowering.py#L2758).

::: parakeet.syntax.ir.IndexWavefront

::: parakeet.syntax.ir.IndexFilter

On CUDA targets, parallel filters (`np.nonzero`, boolean masking, `np.unique`,
tie-group compaction) lower to a two-pass
[`BlockFilterPlan`](#parakeet.syntax.ir.BlockFilterPlan) using 256-thread
warp-ballot compaction over 2048-element tiles.

::: parakeet.syntax.ir.IndexExpand

::: parakeet.syntax.ir.IndexScatter

On CUDA targets, associative and commutative scatters (both built-in atomic
operations and user-defined scalar `Fold` combiners) lower to
[`BlockScatterPlan`](#parakeet.syntax.ir.BlockScatterPlan), which privatizes
small histograms in shared memory and falls back to grid-stride global atomics
within the same kernel when `dest_size` exceeds the shared-memory budget.

::: parakeet.syntax.ir.ScatterUpdate

Sibling scatters over the same index domain can fuse into one multi-target
[`IndexScatter`](#parakeet.syntax.ir.IndexScatter) where each
[`ScatterUpdate`](#parakeet.syntax.ir.ScatterUpdate) carries its own optional
flat destination index. When an update omits `target`, it uses the enclosing
operation’s index. Cloning preserves the override, destination size, mask
and scheduling hint. See the [reconstruction helper](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/ssa/analysis.py).

[Fusion](https://github.com/iskandr/parakeet/blob/07336d43/parakeet/transforms/fusion.py#L2847)
keeps updates separate if one explicitly reads a destination written by
the other. A fused target can depend on a local variable. Its definition
must precede the destination calculation in the combined loop.

A [buffer export](https://github.com/iskandr/parakeet/blob/07336d43/parakeet/ssa/bufferize.py)
can share storage only when its layout matches and later writes preserve
the live value. A strided view can require a copy even when its shape
matches the destination.

::: parakeet.syntax.ir.IndexTile

::: parakeet.syntax.ir.OpSchedule

::: parakeet.syntax.ir.AxisBinding

### Functions, buffers & control flow

::: parakeet.syntax.ir.Function

::: parakeet.syntax.ir.ArrayParam

::: parakeet.syntax.ir.ArrayResult

::: parakeet.syntax.ir.Scope

::: parakeet.syntax.ir.Stmt

::: parakeet.syntax.ir.Alloc

::: parakeet.syntax.ir.Load

::: parakeet.syntax.ir.Store

::: parakeet.syntax.ir.Assign

When an [`Assign`](#parakeet.syntax.ir.Assign) moves a buffer into a loop
variable, that variable owns the buffer even if later code never reads its
elements. The [liveness analysis](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/transforms/simplify.py#L140)
keeps the releases that free the previous buffer on the next iteration and
the last buffer at scope exit.

::: parakeet.syntax.ir.ForRange

::: parakeet.syntax.ir.While

::: parakeet.syntax.ir.If

::: parakeet.syntax.ir.Break

::: parakeet.syntax.ir.Continue

::: parakeet.syntax.ir.Check

::: parakeet.syntax.ir.ErrorInfo

::: parakeet.syntax.ir.CallSub

::: parakeet.syntax.ir.Incref

::: parakeet.syntax.ir.Release

::: parakeet.syntax.ir.ReleaseScope

::: parakeet.syntax.ir.Comment

### Scalar expressions

::: parakeet.syntax.ir.Expr

::: parakeet.syntax.ir.Var

::: parakeet.syntax.ir.Const

::: parakeet.syntax.ir.Prim

When integer minima and maxima are nested, each operand appears once in
the [generated code](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/cfamily.py#L254).
For example, the inner maximum in `min(max(i, 0), n)` is passed as one
argument to the outer minimum. Source size grows linearly with the number
of bounds in a chain.

::: parakeet.syntax.ir.Cast

::: parakeet.syntax.ir.RtCall

::: parakeet.syntax.ir.Null

### Lowered parallel loops & tiling plans

The CPU scheduler estimates how much work each iteration performs before
flattening multidimensional reductions. For example, reducing an `m × n`
slice contributes both dimensions to the cost of the enclosing
[`ParLoop`](#parakeet.syntax.ir.ParLoop). This helps the scheduler decide how
many workers to use even when the output is small.

A flat [`ParLoop`](#parakeet.syntax.ir.ParLoop) with expensive arithmetic
can carry a constant work estimate. The [CPU scheduler](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/runtime_c.py#L1471)
uses it to reduce the number of elements required per worker without
exceeding the thread limit. Independent flat loops can share a parallel
region when their weights agree. When `nchunks <= nthreads`, CPU parallel
regions use NUMA-affine static chunk-to-worker assignment, and buffer pointers
proven non-overlapping by [`_compute_fresh_bufs`](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/c.py#L128)
carry `PARAKEET_RESTRICT` qualifiers.

::: parakeet.syntax.ir.ParLoop

::: parakeet.syntax.ir.SharedTilePlan

Some float32 contractions write different regions of the result to
different output arrays. For example, a training step can compute the
query, key and value projection gradients together. CUDA can divide a
long reduction among more blocks when all partial sums choose the same
destination. On the standard float32 path, partial output tiles retain
the original stores to limit compilation time. The [store analysis](https://github.com/iskandr/parakeet/blob/master/parakeet/backends/kernel_lower_tiled.py)
checks conditions and indices, including intermediate variables. If an
index depends on a partial sum, the original schedule is preserved.

::: parakeet.syntax.ir.MonoidalTilePlan

::: parakeet.syntax.ir.TileStage

::: parakeet.syntax.ir.TileRowFold

::: parakeet.syntax.ir.ColumnReducePlan

::: parakeet.syntax.ir.BlockResidentPlan

::: parakeet.syntax.ir.ChainedScanPlan

::: parakeet.syntax.ir.BlockReducePlan

::: parakeet.syntax.ir.BlockFilterPlan

::: parakeet.syntax.ir.BlockScatterPlan

::: parakeet.syntax.ir.WarpRowReducePlan

::: parakeet.syntax.ir.WarpRowStage

---

## 5-op value-level SSA IR (`parakeet.ssa.ir`) {#opt-in-5-op-value-level-ssa-ir-parakeetssair}

::: parakeet.ssa.ir.Function

::: parakeet.ssa.ir.TensorType

::: parakeet.ssa.ir.ValueType

::: parakeet.ssa.ir.Val

::: parakeet.ssa.ir.Const

::: parakeet.ssa.ir.LiteralTensor

::: parakeet.ssa.ir.TensorGet

::: parakeet.ssa.ir.Stmt

::: parakeet.ssa.ir.Map

::: parakeet.ssa.ir.Reduce

::: parakeet.ssa.ir.Recur

::: parakeet.ssa.ir.RecurInitRegion

::: parakeet.ssa.ir.Expand

::: parakeet.ssa.ir.Scatter

::: parakeet.ssa.ir.ScatterUpdate

::: parakeet.ssa.ir.SliceView

::: parakeet.ssa.ir.SetItem

::: parakeet.ssa.ir.SetSlice

::: parakeet.ssa.ir.If

::: parakeet.ssa.ir.Phi

::: parakeet.ssa.ir.LoopCarry

::: parakeet.ssa.ir.ForRange

::: parakeet.ssa.ir.While

::: parakeet.ssa.ir.StopGrad

::: parakeet.ssa.ir.Checkpoint

::: parakeet.ssa.ir.CustomAD

::: parakeet.ssa.ir.CallSub

::: parakeet.ssa.ir.Check

::: parakeet.ssa.ir.LegacyStmt

::: parakeet.ssa.ir.IndexTileHint

::: parakeet.ssa.ir.BridgeFromBuf

::: parakeet.ssa.ir.BridgeToBuf
