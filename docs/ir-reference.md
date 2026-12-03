# IR & algebraic graph reference

Auto-generated API reference for Parakeet's internal operator IRs and algebraic
analysis structures:

* [`AlgebraicGraph`](#algebraic-graph-nodes-relations) nodes, cross-statement
  relations, and inferred algebraic laws (`parakeet.transforms.algebraic_graph`,
  `parakeet.transforms.algebraic_properties`).
* [Bufferized `Index*` IR](#bufferized-index-ir-parakeetsyntaxir) statements
  emitted by staged elaboration and optimized by middle-end passes
  (`parakeet.syntax.ir`).
* [Opt-in 5-op value-level SSA IR](#opt-in-5-op-value-level-ssa-ir-parakeetssair)
  nodes (`parakeet.ssa.ir`, enabled via `config.ssa_ir = True`).

---

## `AlgebraicGraph` nodes & relations {#algebraic-graph-nodes-relations}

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

### Inferred algebraic laws

::: parakeet.transforms.algebraic_properties.CoupledGroupLaw

::: parakeet.transforms.algebraic_properties.SemiringLaw

::: parakeet.transforms.algebraic_properties.HomomorphismLaw

---

## Bufferized `Index*` IR (`parakeet.syntax.ir`) {#bufferized-index-ir-parakeetsyntaxir}

::: parakeet.syntax.ir.IndexMap

::: parakeet.syntax.ir.IndexReduce

::: parakeet.syntax.ir.Fold

::: parakeet.syntax.ir.Carry

::: parakeet.syntax.ir.IndexScan

::: parakeet.syntax.ir.IndexWavefront

::: parakeet.syntax.ir.IndexFilter

::: parakeet.syntax.ir.IndexExpand

::: parakeet.syntax.ir.IndexScatter

::: parakeet.syntax.ir.IndexTile

::: parakeet.syntax.ir.CallSub

---

## Opt-in 5-op value-level SSA IR (`parakeet.ssa.ir`) {#opt-in-5-op-value-level-ssa-ir-parakeetssair}

::: parakeet.ssa.ir.TensorType

::: parakeet.ssa.ir.SSAVal

::: parakeet.ssa.ir.TensorGet

::: parakeet.ssa.ir.SSAMap

::: parakeet.ssa.ir.SSAReduce

::: parakeet.ssa.ir.SSARecur

::: parakeet.ssa.ir.SSAExpand

::: parakeet.ssa.ir.SSAScatter

::: parakeet.ssa.ir.SliceView

::: parakeet.ssa.ir.SetItem

::: parakeet.ssa.ir.SetSlice

::: parakeet.ssa.ir.IndexTileHint
