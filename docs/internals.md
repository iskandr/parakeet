# Compiler pipeline

This page traces the end-to-end compilation pipeline — from call-time
specialization and direct staged elaboration into the 5-op value-level SSA core
(`parakeet/ssa/`), through `AnalysisContext`-backed algebraic simplification and
pre-tile autodiff, unified `IndexTile` scheduling, late `bufferize`, VRAM budget
streaming, and multi-target C, Apple Metal, and NVIDIA CUDA code generation.

<figure markdown="span">
  ![Parakeet compiler visual abstract: Python array syntax through staged elaboration, 5-op value-level SSA core, algebraic graph and SSA autodiff, unified IndexTile scheduling and late bufferization, to C/OpenMP, Metal, CUDA/PTX, and optional vendor BLAS](assets/diag-compiler-overview.svg)
  <figcaption><strong>Figure 1.</strong> High-level architecture of Parakeet: direct staged elaboration into the 5-op value-level SSA core, algebraic optimization and autodiff <em>before</em> tiling, unified <code>IndexTile</code> scheduling and late alias-safe <code>bufferize</code>, and target lowering with optional late-matched vendor BLAS.</figcaption>
</figure>

<figure markdown="span">
  ![Worked graphical abstract: exact 1-NN from broadcasted Python through two-tier specialization, semantic operator IR, algebraic fusion and online monoid tiling to a single-pass CUDA kernel](assets/parakeet-compiler-pipeline.svg)
  <figcaption><strong>Figure 2.</strong> Worked graphical abstract of exact Euclidean 1-nearest neighbor (<code>Q[:, None, :] - R[None, :, :]</code>): from Python source through the two-tier specialization key, coordinate-driven operator IR, algebraic fusion + online monoid tiling + <code>OpSchedule</code>, to a single zero-allocation CUDA kernel.</figcaption>
</figure>

---

## 1. Specialization {#1-specialization}

Calling `@par.jit` classifies arguments — array dtype, rank, `LayoutKey`
(`Packed`, `UnitAxis`, `Strided`), scalar types, compile-time struct schemas,
and callable identities — into a **type key**. Globals and closures are
classified on every call and passed as hidden arguments. When a tiled/GPU
schedule queries alignment or bucket bounds, Parakeet guards only queried
dimensions via a finite power-of-2 lattice (`DimInfo(lo, hi, align)`) so aligned
sizes share one branchless binary.

## 2. Direct staged elaboration (no separate `indexify` pass) {#2-elaboration}

The frontend (`parakeet/frontend/`) is a **staged interpreter** walking the
Python AST with compile-time values:

* **Direct coordinate lowering:** There is **no** separate middle-end
  "indexification" pass. Delayed array expressions (NumPy broadcasts, slices,
  transposes, comprehensions, and `par.*` operators) elaborate directly into
  coordinate-driven index-parallel operators (`TensorGet(src, coords)` in SSA IR
  / flat loads after bufferization). In particular, `par.ireduce`, `np.sum`,
  and lifted reduction loops all converge directly to `Reduce(fold)`
  (`SSAReduce` / `IndexReduce`).
* **Compile-time Python structs dissolve:** Tuples, plain classes,
  `@dataclass`, `par.nn.Module`, fixed-key dicts, `DataFrame`s, closures, and
  helper calls dissolve completely into leaf arrays and scalars during
  elaboration.
* **Arrays** are either *concrete* (backing tensor/buffer plus shape and
  strides) or *delayed* (coordinate-to-value closures that fuse on
  construction).
* **Automatic restarts** handle loop type widening, eager materialization of
  multi-use or aliased delayed arrays (batched to minimize restart count), and
  on-demand value specialization (`axis=`, `keepdims=`, size-1 axes).

## 3. 5-op value-level SSA core (`parakeet/ssa/`) & AD-before-tiling {#3-ssa-core-and-ad}

Parakeet's core operator architecture (`parakeet/ssa/`) represents tensors as
**value-level SSA values** (`TensorType(dtype, shape)`), separating
**data-dependence topology** (5 core ops: `SSAMap`, `SSAReduce`, `SSARecur`,
`SSAExpand`, `SSAScatter`) from **algebraic combiners** (`Fold` + `Carry`) and
**locality schedules** (`IndexTileHint` / `IndexTile`). Explicit control flow
(`If` + `Phi`, `While`, `ForRange`, `Check`, `CallSub`) and functional
views/updates (`SliceView`, `SetItem`, `SetSlice`) live directly in the SSA IR
(see [Index-space IR & tiling](primitives.md) for the complete op catalog).

**Single-owner pass order (AD before tiling):**

```text
Direct Staged Elaboration (5-op SSA / coordinate-driven IR)
  → Repeated-Block Outlining (CallSub: O(1) compile time in depth L)
  → Algebraic Normalize & Simplify (AlgebraicGraph + AnalysisContext: GVE, reassociate, fusion)
  → Autodiff (JVP / VJP on operator IR + general rematerialization policy)
  → Algebraic Simplify on primal + adjoint graph
  → Unified IndexTile Scheduling (tiles BOTH forward & backward streaming monoids)
  → Late Bufferize (in-place alias reuse, copy-on-write for live/mutated primals, flat strides)
  → Lowered Loop IR, Target-Hull Verification & Multi-Target Codegen (+ optional vendor BLAS)
```

* Differentiating **before** `IndexTile` scheduling lets one unified streaming
  monoid and cache/SRAM tiler schedule both forward and backward passes instead
  of maintaining separate forward/backward workload matchers.
* During **late `bufferize`** (`parakeet/ssa/bufferize.py`), functional updates
  (`SetItem`, `SetSlice`, `SSAScatter`) reuse backing buffers **in-place** when
  no earlier SSA consumer or saved AD primal remains live past the mutation
  point, inserting a minimal copy-on-write copy only when required for
  soundness.

## 4. Repeated-block outlining (`CallSub`) {#3-block-outlining}

Deep models (`L`-layer Transformers, ResNets, stacked MLPs) elaborate to `L`
structurally identical forward blocks and `L` identical reverse-mode VJP blocks.
Before the middle-end passes run, `outline_repeated_blocks`
(`parakeet/transforms/outline.py`) fingerprints contiguous top-level slices,
verifies live-in / live-out buffer safety, and outlines each equivalence class
into a single sub-function invoked via `CallSub`. Each unique sub-function is
optimized and lowered once, making compile time and IR size **$O(1)$ in model
depth `L`**.

## 5. Middle-end passes & `AnalysisContext` {#3-middle-end-passes}

`parakeet/transforms/pipeline.py` runs demand-driven passes gated by a single
`IRFeatures` scan (skipping passes whose required IR nodes are absent). An
incremental `AnalysisContext` caches `(def_use, index_facts, buffer_alias,
algebraic_laws, algebraic_graph)` across passes, updating only affected blocks
or connected components on IR rewrites and retaining structural `Fold` combiner
laws across passes. Inspect the live pass order via
`parakeet.transforms.pipeline.names()` and disable individual passes via
`config.skip_transforms`. When `config.verify` is enabled, `par.verify` (and
`parakeet.ssa.verify_ssa` on SSA functions) checks types, scoping, SSA
dominance, and buffer ownership after every pass.

| Phase | Pass | Module | Responsibility |
|---|---|---|---|
| **Outlining** | `block outlining` | `outline.py` | Outline repeated homogeneous layer blocks into `CallSub` sub-functions |
| **Canonicalization & lifting** | `loop lift` | `loop_lift.py` | Lift eligible sequential loops into map, scatter, and reduction operators |
| | `dead code` | `simplify.py` | Eliminate unused pure operators and allocations to a fixed point |
| | `normalize` | `normalize.py` | Squeeze unit `keepdims` axes and hoist row-invariant reductions |
| | `pointwise recurrence interchange` | `recurrence.py` | Interchange independent lane maps outside scalar time recurrences |
| **Algebraic graph & GVE** | `algebraic graph rewrites` | `algebraic_rewrites.py` | Cross-statement contraction-marginal & contraction-scan pushdown, terminal scan elimination, dual-marginal fusion, equal total-reduction dedup |
| | `index network planning` | `index_network.py` | Generalized Variable Elimination (GVE) over distributive & inferred log-space semirings |
| | `map distribution` / `private workspace tiling` | `map_distribution.py` | Distribute lane-private maps and bound mutable per-lane GPU scratch |
| **Classical fusion** | `vertical fusion` | `fusion.py` | Fuse `Map→Map`, `Scan→Map`, `Map→Reduce/Filter/Scatter`, and flatten nested maps |
| | `filter fusion` | `fusion.py` | Merge adjacent filters and fold `Filter→Reduce` into guarded `Reduce(where=)` |
| | `sibling fusion` | `fusion.py` | Merge sibling maps, reductions, same-key scatters, and online `logsumexp` |
| **Algebraic barrier-breakers** | `contraction reassociation` | `reassociate.py` | Reorder chained bilinear contractions by FLOP cost (incl. MLA absorption) |
| | `monoidal tiling` | `monoid_tile.py` | Rescaled-monoid tiling (FlashAttention, Cut Cross-Entropy, RBF, CPU BLAS-tiled `monoid_lse`) + affine mask pruning |
| | `row pipeline fusion` | `fusion.py` | Collapse multi-stage per-row reduction + normalization chains into single-pass GPU warp pipelines |
| | `chunkwise scan` | `tile_scan.py` | Rewrite affine and bilinear matrix-state loops into parallel chunkwise scans |
| | `pairwise fold tiling` | `pairwise_fold.py` | Fuse pairwise score producers into ordered CPU/GPU tile-summary folds (1-NN) |
| **Locality & scheduling** | `projected reduction tiling` | `tiling.py` | Tile projected multi-axis reductions across lanes and neighboring outputs |
| | `reduction interchange` | `tiling.py` | Hoist strided associative inner reductions outside L1 strips on CPU |
| | `shared-factor tiling` | `shared_factors.py` | Combine sibling reductions sharing an input factor over a virtual output axis |
| | `tiling` | `tiling.py` | Emit cache/register tiles on CPU, shared-memory / matrix-unit tiles on CUDA & Metal, and single-pass CUDA atomic reductions |
| | `schedule` | `schedule.py` | Attach target-specific `OpSchedule` metadata cleanly decoupled from operator semantics |

## 6. Lowered IR & target-hull verification {#lowered-ir}

Lowering (`lowering.py`) turns all operator statements into scalar `ForRange`
loops and one parallel loop construct, `ParLoop`, followed by
`verify_target_hull` (`verify.py`) to reject GPU-incompatible loops before
codegen. Memory management is statically scoped (buffers free on scope exit;
refcounting applies only to escaping results).

```python
spec = rms.specialize(np.ones(1024, dtype=np.float64))
print(spec.algebra)             # inferred algebraic laws & AlgebraicGraph
print(spec.footprint.format())  # estimated peak live memory footprint
print(spec.operators)           # pre-pass operator IR
print(spec.ir)                  # lowered loop IR after all passes
```

Trace every pass that modifies a function with `fn.trace_passes(*args, _trace=cb)`.

## 7. VRAM budget streaming, target codegen & optional vendor BLAS

* **VRAM budget streaming (`memory_budget.py`):** estimates peak live input +
  intermediate bytes via sweep-line analysis (`par.estimate_memory_footprint`).
  When `config.vram_budget_bytes > 0` is exceeded, algebraically streamable
  maps, associative reductions, and scans automatically execute in bounded
  axis-0 chunks.
* **Shared C-family scalar core (`backends/cfamily.py`):** CPU, Metal, and CUDA
  share identical scalar math helpers (NumPy floor div/mod, NaN-propagating
  min/max, counter-based RNG).
* **Host C / OpenMP (`backends/c.py`):** outlines each `ParLoop` into a
  context-struct worker (deduplicating alpha-identical bodies) dispatched via
  function pointer (persistent thread pool, OpenMP, GCD, or sequential).
* **Metal & CUDA / Direct PTX (`metal.py`, `cuda.py`, `ptx.py`, `cublas_lt.c`, `cuda_rt.py`):**
  emits MSL (`simdgroup_matrix`) or CUDA (NVRTC, Direct PTX, `nvcc`), emits
  inline PTX `mma.sync` Tensor Core kernels for fused `fp16`/`bf16`/TF32
  contractions, and captures resident calls into **Concurrent CUDA Graph DAGs**
  scheduled via buffer-level RAW/WAR/WAW hazard analysis.
* **Late-matched optional vendor libraries (`cblas_?gemm` / `cublasLt`):** dense
  `(+, *)` contractions stay as pure `Map(Reduce)` operators throughout
  algebraic optimization and fusion — never eagerly lowered in the frontend.
  During target lowering (when `config.blas = True`), eligible remaining dense
  and strided-batch contractions dispatch to `cblas_?gemm` on CPU or `cublasLt`
  on CUDA **unless compiled fusion** (such as monoidal attention, Cut
  Cross-Entropy, or fused nonlinear epilogues) has already eliminated the
  intermediate and won.

---

**Next:** [Index-space IR & tiling](primitives.md) catalogs the 5-op value-level
SSA core, explicit control flow, bufferized `Index*` primitives, `IndexTile`,
and `CallSub`.
