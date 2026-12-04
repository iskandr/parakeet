# IR & algebraic graph reference

Complete auto-generated reference for every internal compiler representation in
Parakeet:

* [`AlgebraicGraph`](#algebraic-graph-nodes-relations) nodes, cross-statement
  relations, and inferred algebraic laws (`parakeet.transforms.algebraic_graph`,
  `parakeet.transforms.algebraic_properties`).
* [Bufferized `Index*` IR](#bufferized-index-ir-parakeetsyntaxir) statements,
  control flow, scalar expressions, and lowered GPU/CPU tiling plans
  (`parakeet.syntax.ir`).
* [Opt-in 5-op value-level SSA IR](#opt-in-5-op-value-level-ssa-ir-parakeetssair)
  nodes (`parakeet.ssa.ir`, enabled via `config.ssa_ir = True`).

For conceptual walkthroughs of how these IRs fit together, see
[Compiler pipeline](internals.md), [Core IR & tiling](primitives.md), and
[Algebraic optimization](algebra.md).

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

### Inferred algebraic laws & summaries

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

::: parakeet.syntax.ir.IndexReduce

::: parakeet.syntax.ir.Fold

::: parakeet.syntax.ir.Carry

::: parakeet.syntax.ir.IndexScan

::: parakeet.syntax.ir.IndexWavefront

::: parakeet.syntax.ir.IndexFilter

::: parakeet.syntax.ir.IndexExpand

::: parakeet.syntax.ir.IndexScatter

::: parakeet.syntax.ir.ScatterUpdate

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

::: parakeet.syntax.ir.Cast

::: parakeet.syntax.ir.RtCall

::: parakeet.syntax.ir.Null

### Lowered parallel loops & tiling plans

::: parakeet.syntax.ir.ParLoop

::: parakeet.syntax.ir.SharedTilePlan

::: parakeet.syntax.ir.MonoidalTilePlan

::: parakeet.syntax.ir.TileStage

::: parakeet.syntax.ir.TileRowFold

::: parakeet.syntax.ir.ColumnReducePlan

::: parakeet.syntax.ir.WarpRowReducePlan

::: parakeet.syntax.ir.WarpRowStage

---

## Opt-in 5-op value-level SSA IR (`parakeet.ssa.ir`) {#opt-in-5-op-value-level-ssa-ir-parakeetssair}

<span id="parakeet.ssa.ir.SSAFunction"></span>

::: parakeet.ssa.ir.Function

::: parakeet.ssa.ir.TensorType

<span id="parakeet.ssa.ir.SSAType"></span>

::: parakeet.ssa.ir.ValueType

<span id="parakeet.ssa.ir.SSAVal"></span>

::: parakeet.ssa.ir.Val

<span id="parakeet.ssa.ir.SSAConst"></span>

::: parakeet.ssa.ir.Const

<span id="parakeet.ssa.ir.SSALiteralTensor"></span>

::: parakeet.ssa.ir.LiteralTensor

::: parakeet.ssa.ir.TensorGet

<span id="parakeet.ssa.ir.SSAStmt"></span>

::: parakeet.ssa.ir.Stmt

<span id="parakeet.ssa.ir.SSAMap"></span>

::: parakeet.ssa.ir.Map

<span id="parakeet.ssa.ir.SSAReduce"></span>

::: parakeet.ssa.ir.Reduce

<span id="parakeet.ssa.ir.SSARecur"></span>

::: parakeet.ssa.ir.Recur

::: parakeet.ssa.ir.RecurInitRegion

<span id="parakeet.ssa.ir.SSAExpand"></span>

::: parakeet.ssa.ir.Expand

<span id="parakeet.ssa.ir.SSAScatter"></span>

::: parakeet.ssa.ir.Scatter

<span id="parakeet.ssa.ir.SSAScatterUpdate"></span>

::: parakeet.ssa.ir.ScatterUpdate

::: parakeet.ssa.ir.SliceView

::: parakeet.ssa.ir.SetItem

::: parakeet.ssa.ir.SetSlice

<span id="parakeet.ssa.ir.SSAIf"></span>

::: parakeet.ssa.ir.If

<span id="parakeet.ssa.ir.SSAPhi"></span>

::: parakeet.ssa.ir.Phi

<span id="parakeet.ssa.ir.SSAForRange"></span>

::: parakeet.ssa.ir.ForRange

<span id="parakeet.ssa.ir.SSAWhile"></span>

::: parakeet.ssa.ir.While

<span id="parakeet.ssa.ir.SSACallSub"></span>

::: parakeet.ssa.ir.CallSub

<span id="parakeet.ssa.ir.SSACheck"></span>

::: parakeet.ssa.ir.Check

<span id="parakeet.ssa.ir.SSALegacyStmt"></span>

::: parakeet.ssa.ir.LegacyStmt

::: parakeet.ssa.ir.IndexTileHint

<span id="parakeet.ssa.ir.SSABridgeFromBuf"></span>

::: parakeet.ssa.ir.BridgeFromBuf

<span id="parakeet.ssa.ir.SSABridgeToBuf"></span>

::: parakeet.ssa.ir.BridgeToBuf
