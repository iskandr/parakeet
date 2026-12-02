# Compiler pipeline

This page traces the end-to-end compilation pipeline — from call-time
specialization and staged elaboration through repeated-block outlining,
`AlgebraicGraph` optimization, loop lowering, VRAM budget streaming, and
multi-target C, Apple Metal, and NVIDIA CUDA code generation.

```mermaid
flowchart LR
  A["1. Specialization\n(types, layout, shape buckets)"] --> B["2. Elaboration & AD\n(staged AST -> Index* IR)"]
  B --> C["3. Repeated-Block Outlining\n(CallSub: O(1) in depth L)"]
  C --> D["4. AlgebraicGraph & Rewrites\n(property inference, GVE, pushdown)"]
  D --> E["5. Fusion & Monoidal Tiling\n(vertical/sibling, Flash, CCE, SSD)"]
  E --> F["6. Schedule, Lowering & Hull\n(IndexTile -> ParLoop, target hull)"]
  F --> G["7. VRAM Streaming & Codegen\n(vram_budget_bytes -> C / Metal / CUDA / PTX / Graph DAG)"]
```

<figure markdown="span">
  ![Parakeet compiler pipeline from Python source through operator algebra and loop IR to C, CUDA, and Metal](assets/diag-pipeline.svg)
  <figcaption><strong>Figure 1.</strong> Parakeet's compilation pipeline: type/shape specialization and staged elaboration, algebraic operator optimization, loop lowering, and multi-target C / Metal / CUDA code generation.</figcaption>
</figure>

<figure markdown="span">
  ![Worked graphical abstract: exact 1-NN from broadcasted Python through two-tier specialization, semantic operator IR, algebraic fusion and online monoid tiling to a single-pass CUDA kernel](assets/parakeet-compiler-pipeline.svg)
  <figcaption><strong>Figure 2.</strong> Worked graphical abstract of exact Euclidean 1-nearest neighbor (<code>Q[:, None, :] - R[None, :, :]</code>): from Python source through the two-tier specialization key, semantic operator IR, algebraic fusion + online monoid tiling + <code>OpSchedule</code>, to a single zero-allocation CUDA kernel.</figcaption>
</figure>

---

## 1. Specialization {#1-specialization}

Calling `@par.jit` classifies arguments — array dtype, rank, `LayoutKey`
(`Packed`, `UnitAxis`, `Strided`), scalar types, container schemas, and callable
identities — into a **type key**. Globals and closures are classified on every
call and passed as hidden arguments. When a tiled/GPU schedule queries
alignment or bucket bounds, Parakeet guards only queried dimensions via a finite
power-of-2 lattice (`DimInfo(lo, hi, align)`) so aligned sizes share one
branchless binary.

## 2. Elaboration & autodiff {#2-elaboration}

The frontend (`parakeet/frontend/`) is a **staged interpreter** walking the
Python AST with compile-time values:

* **Compile-time structures** (tuples, classes, `@dataclass`, `par.nn.Module`,
  fixed-key dicts, `DataFrame`s, closures, helper calls) dissolve completely.
* **Arrays** are either *concrete* (buffer pointer, offset, shape, strides) or
  *delayed* (index-to-value closures that fuse on construction).
* **Automatic restarts** handle loop type widening, eager materialization of
  multi-use or aliased delayed arrays (batched to minimize restart count), and
  on-demand value specialization (`axis=`, `keepdims=`, size-1 axes).
* **Autodiff (`autodiff.py`, `jvp.py`, `algebraic_vjp.py`, `wavefront_ad.py`)**
  runs during elaboration and emits adjoints as ordinary `Index*` operators,
  applying [algebraic rematerialization](algebra.md#algebraic-rematerialization)
  before any middle-end pass runs.

## 3. Repeated-block outlining (`CallSub`) {#3-block-outlining}

Deep models (`L`-layer Transformers, ResNets, stacked MLPs) elaborate to `L`
structurally identical forward blocks and `L` identical reverse-mode VJP blocks.
Before the middle-end passes run, `outline_repeated_blocks`
(`parakeet/transforms/outline.py`) fingerprints contiguous top-level slices,
verifies live-in / live-out buffer safety, and outlines each equivalence class
into a single sub-function invoked via `CallSub`. Each unique sub-function is
optimized and lowered once, making compile time and IR size **$O(1)$ in model
depth `L`**.

## 4. Middle-end passes {#3-middle-end-passes}

`parakeet/transforms/pipeline.py` runs demand-driven passes gated by a single
`IRFeatures` scan (skipping passes whose required IR nodes are absent). Inspect
the live pass order via `parakeet.transforms.pipeline.names()` and disable
individual passes via `config.skip_transforms`. When `config.verify` is enabled,
`par.verify` checks types, scoping, and buffer ownership after every pass.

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
| | `filter fusion` | `fusion.py` | Merge adjacent filters and fold `Filter→Reduce` into guarded `IndexReduce` |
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

## 5. Lowered IR & target-hull verification {#lowered-ir}

Lowering (`lowering.py`) turns all operator statements into scalar `ForRange`
loops and one parallel loop construct, `ParLoop`, followed by
`verify_target_hull` (`verify.py`) to reject GPU-incompatible loops before
codegen. Memory management is statically scoped (buffers free on scope exit;
refcounting applies only to escaping results).

```python
spec = rms.specialize(np.ones(1024, dtype=np.float64))
print(spec.algebra)             # inferred algebraic laws & AlgebraicGraph
print(spec.footprint.format())  # estimated peak live memory footprint
print(spec.operators)           # pre-pass Index* operator IR
print(spec.ir)                  # lowered loop IR after all passes
```

Trace every pass that modifies a function with `fn.trace_passes(*args, _trace=cb)`.

## 6. VRAM budget streaming & multi-target codegen

* **VRAM budget streaming (`memory_budget.py`):** estimates peak live input +
  intermediate bytes via sweep-line analysis (`par.estimate_memory_footprint`).
  When `config.vram_budget_bytes > 0` is exceeded, algebraically streamable
  maps, associative reductions, and scans automatically execute in bounded
  axis-0 chunks.
* **Shared C-family scalar core (`backends/cfamily.py`):** CPU, Metal, and CUDA
  share identical scalar math helpers (NumPy floor div/mod, NaN-propagating
  min/max, counter-based RNG).
* **Host C (`backends/c.py`):** outlines each `ParLoop` into a context-struct
  worker (deduplicating alpha-identical bodies) dispatched via function pointer
  (threads, OpenMP, GCD, or sequential).
* **Metal & CUDA (`metal.py`, `cuda.py`, `ptx.py`, `cublas_lt.c`, `cuda_rt.py`):**
  emits MSL (`simdgroup_matrix`) or CUDA (NVRTC, Direct PTX 7.8, `nvcc`),
  dispatches eligible affine dense/strided-batch contractions to `cublasLt`
  (`fp16`/`bf16`/FP32), emits inline PTX TF32 WMMA when `tensor_cores=True`,
  and captures resident calls into **Concurrent CUDA Graph DAGs** scheduled via
  buffer-level RAW/WAR/WAW hazard analysis.

---

**Next:** [Index-space IR & tiling](primitives.md) catalogs the core `Index*`
and `CallSub` IR nodes.
