# Compiler pipeline

Parakeet compiles a specialized Python function in seven stages: call-time
specialization, staged elaboration and autodiff, repeated-block outlining,
algebraic normalization and fusion, tiling / out-of-core chunking /
bufferization, target scheduling and lowering, and native code generation with
late vendor-library matching.

| Stage | Compiler term | What happens in Parakeet |
|---|---|---|
| **1** | **Call-Time Specialization** | Classifies dtypes, ranks, `LayoutKey`, scalar/struct schemas, and power-of-2 alignment buckets (`DimInfo`) |
| **2** | **Front-End Elaboration & Autodiff** | Staged interpreter lowers Python / NumPy / `par.*` syntax directly into coordinate-driven `Index*` operators (and `grad`/`jvp`/`hvp` adjoints); dissolves Python structs |
| **3** | **Repeated-Block Outlining** | Fingerprints homogeneous layers and outlines each equivalence class into [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) ($O(1)$ compile time in depth `L`) |
| **4** | **Algebraic Normalization & Fusion** | Shared `AnalysisContext`, always-on 5-op SSA IR (`parakeet/ssa/`), [`AlgebraicGraph`](ir-reference.md#parakeet.transforms.algebraic_graph.AlgebraicGraph) rewrites, GVE, contraction reassociation, and producer-consumer / sibling fusion |
| **5** | **Tiling, Out-of-Core Chunking & Bufferization** | On-chip cache/SRAM tiling ([`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile), [`MonoidalTilePlan`](ir-reference.md#parakeet.syntax.ir.MonoidalTilePlan), [`SharedTilePlan`](ir-reference.md#parakeet.syntax.ir.SharedTilePlan), `WavefrontBlocking`), live-VRAM out-of-core chunking (`memory_budget="auto"` via `cuMemGetInfo`), and alias-safe bufferization / arena planning |
| **6** | **Target Scheduling & Lowering** | Attaches [`OpSchedule`](ir-reference.md#parakeet.syntax.ir.OpSchedule) (CPU threads/SIMD, GPU grid/block/warp/Tensor-Core geometry), lowers to [`ParLoop`](ir-reference.md#parakeet.syntax.ir.ParLoop) / [`ForRange`](ir-reference.md#parakeet.syntax.ir.ForRange), enforces the 5-level progressive-lowering verifier ([`LoweringLevel`](api.md#parakeet.LoweringLevel) / [`verify_level`](api.md#parakeet.verify_level)) + [`verify_target_hull`](api.md#parakeet.verify_target_hull), and plans CUDA Graph DAGs |
| **7** | **Code Generation & Late Vendor-Library Matching** | Emits C99, Apple Metal (MSL), capability-parameterized CUDA C++ / Direct PTX (`mma.sync`, `cp.async`, `stmatrix`, TMA/clusters, opt-in `wgmma` / `tcgen05`), and late-matches eligible dense contractions to `cblas_?gemm` / `cublasLt` when compiled fusion does not win |

<figure markdown="span">
  ![Parakeet compiler architecture: from Python, NumPy, PyTorch, and pandas code through type specialization and coordinate lowering, 5-op SSA IR and autodiff, algebraic fusion and tiling, to native CPU, Metal, CUDA, and optional vendor BLAS](assets/diag-compiler-overview.svg)
  <figcaption><strong>Figure 1.</strong> Parakeet's compilation pipeline from Python array code through type specialization, 5-op value-level SSA IR &amp; autodiff, algebraic fusion &amp; tiling, and verified lowering to C/OpenMP, Metal, CUDA/PTX, and optional vendor BLAS.</figcaption>
</figure>

<figure markdown="span">
  ![Worked graphical abstract: exact 1-NN from broadcasted Python through two-tier specialization, semantic operator IR, algebraic fusion and online monoid tiling to a single-pass CUDA kernel](assets/parakeet-compiler-pipeline.svg)
  <figcaption><strong>Figure 2.</strong> Worked graphical abstract of exact Euclidean 1-nearest neighbor (<code>Q[:, None, :] - R[None, :, :]</code>): from Python source through the two-tier specialization key, coordinate-driven operator IR, algebraic fusion + online monoid tiling + <code>OpSchedule</code>, to a single zero-allocation CUDA kernel.</figcaption>
</figure>

## Package layout {#package-layout}

User-facing entry points, data containers, and library adapters live at the top
level (`parakeet.nn`, `parakeet.optim`, `parakeet.arrow`, `parakeet.pandas`,
`parakeet.scipy`, `parakeet.torch`, `parakeet.xarray`, `parakeet.alignment`,
`parakeet.atomistic`, `parakeet.sparse`, `parakeet.compiler`; see the
[Package & import layout](api.md#package-layout) in the API reference). All
compiler internals are organized into eight subpackages:

| Subpackage | Role in the compiler |
|---|---|
| `parakeet/frontend/` | Python AST elaboration (`elab.py`), argument classification & container dissolution (`signature.py`, `arrays.py`, `table_index.py`, `labeled_time.py`, `torch_modules.py`), direct 5-op SSA emission (`ssa_emit.py`), and source/diagnostic helpers |
| `parakeet/syntax/` | Bufferized `Index*` operator IR (`ir.py`), expression constructors (`ops.py`), compile-time records (`records.py`), values (`values.py`), and cloning (`clone.py`) |
| `parakeet/ssa/` | 5-op value-level SSA IR (`Map`, `Reduce`, `Recur`, `Expand`, `Scatter`), forward/reverse/higher-order AD (`autodiff.py`, `frontend_ad.py`), SSA simplifier (`simplify.py`), loop lifting (`loop_lift.py`), verifier (`verify.py`), and alias-safe bufferization (`bufferize.py`) |
| `parakeet/transforms/` | Middle-end pass pipeline (`pipeline.py`): algebraic property inference (`algebraic_properties.py`), `AlgebraicGraph` rewrites (`algebraic_graph.py`, `algebraic_rewrites.py`), GVE (`index_network.py`), fusion (`fusion.py`), monoidal & pairwise tiling (`monoid_tile.py`, `pairwise_fold.py`, `tile_scan.py`, `tiling.py`), VRAM budgeting (`memory_budget.py`), scheduling (`schedule.py`), lowering (`lowering.py`), and progressive verification (`verify.py`, `contracts.py`) |
| `parakeet/backends/` | Target codegen and native toolchains: shared scalar C-family helpers (`cfamily.py`), host C/multicore (`c.py`, `runtime_c.py`, `host_plan_exec.py`), Apple Metal (`metal.py`), NVIDIA CUDA / Direct PTX / CUDA Graphs (`cuda.py`, `ptx.py`, `cuda_rt.py`, `cuda_overlap.py`, `kernel_ir.py`, `kernel_lower_*.py`, `kernel_emit_*.py`), C/disk toolchain (`toolchain.py`), and late vendor BLAS matching (`blas.py`, `vendor_libs.py`) |
| `parakeet/lib/` | Staged lowering implementations for Python builtins, NumPy (`numpy_lib.py`, `linalg_lib.py`, `random_lib.py`, `complex_lib.py`), data-parallel operators (`adverbs.py`, `expand_lib.py`, `ragged_lib.py`, `spatial_lib.py`, `wavefront_lib.py`), `einops`, and byte/table expressions |
| `parakeet/core_ops/` | Shared precompiled Tier-1 core operations (`ops.py`, `registry.py`) cached under `PARAKEET_CACHE_DIR/core/` |
| `parakeet/runtime/` | Unified `ExecutionEngine` (`engine.py`) coordinating VRAM-budgeted chunking, streaming execution, and device lifecycle |

---

## 1. Specialization {#1-specialization}

Calling `@par.jit` classifies arguments — array dtype, rank, `LayoutKey`
(`Packed`, `UnitAxis`, `Strided`), scalar types, compile-time struct schemas,
and callable identities — into a **type key**. Globals and closures are
classified on every call and passed as hidden arguments. When a tiled/GPU
schedule queries alignment or bucket bounds, Parakeet guards only queried
dimensions via a finite power-of-2 lattice (`DimInfo(lo, hi, align)`) so aligned
sizes share one branchless binary.

## 2. Coordinate lowering & autodiff {#2-elaboration}

The frontend (`parakeet/frontend/`) walks the Python AST with compile-time
types and shapes and lowers expressions directly into coordinate-indexed array
operators:

* **Direct coordinate lowering:** Delayed array expressions (NumPy broadcasts,
  slices, transposes, comprehensions, and `par.*` operators) compile directly
  into coordinate-indexed statements ([`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap),
  [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce),
  [`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan),
  [`IndexFilter`](ir-reference.md#parakeet.syntax.ir.IndexFilter),
  [`IndexExpand`](ir-reference.md#parakeet.syntax.ir.IndexExpand),
  [`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter),
  [`IndexWavefront`](ir-reference.md#parakeet.syntax.ir.IndexWavefront)). In
  particular, [`par.ireduce`](api.md#parakeet.ireduce), `np.sum`, and lifted reduction loops all converge
  to [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce) parameterized
  by [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold) and
  [`Carry`](ir-reference.md#parakeet.syntax.ir.Carry).
* **Compile-time Python structs dissolve:** Tuples, plain classes,
  `@dataclass`, `par.nn.Module`, fixed-key dicts, `DataFrame`s, closures, and
  helper calls dissolve completely into leaf arrays and scalars during
  elaboration.
* **Arrays** are either *concrete* (buffer pointer, offset, shape, strides) or
  *delayed* (coordinate-to-value closures that fuse on construction).
* **Automatic restarts** handle loop type widening, eager materialization of
  multi-use or aliased delayed arrays (batched to minimize restart count), and
  on-demand value specialization (`axis=`, `keepdims=`, size-1 axes).
* **5-op SSA autodiff (`parakeet/ssa/autodiff.py`, `parakeet/ssa/frontend_ad.py`):**
  Forward-mode ([`par.jvp`](api.md#parakeet.jvp)), reverse-mode ([`par.grad`](api.md#parakeet.grad), [`par.vjp`](api.md#parakeet.vjp)),
  and higher-order ([`par.hvp`](api.md#parakeet.hvp), including zero-$O(T^2)$ attention
  JVP and HVP) differentiate directly on the 5-op value-level SSA IR with general
  rematerialization, then bufferize back into ordinary `Index*` operators for
  [algebraic rematerialization](algebra.md#algebraic-rematerialization) and middle-end tiling.

## 3. Repeated-block outlining (`CallSub`) {#3-block-outlining}

Deep models (`L`-layer Transformers, ResNets, stacked MLPs) elaborate to `L`
structurally identical forward blocks and `L` identical reverse-mode VJP blocks.
At the start of `parakeet/transforms/pipeline.py`, `outline_repeated_blocks`
(`parakeet/transforms/outline.py`) fingerprints contiguous top-level slices,
verifies live-in / live-out buffer safety, and outlines each equivalence class
into a single sub-function invoked via
[`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub). Each unique
sub-function is optimized and lowered once, making compile time and IR size
**$O(1)$ in model depth `L`**.

## 4. 5-op value-level SSA bridge (`parakeet/ssa/`) {#3-ssa-core-and-ad}

`parakeet/ssa/` ships the **5-op value-level SSA core**
([`Map`](ir-reference.md#parakeet.ssa.ir.Map),
[`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce),
[`Recur`](ir-reference.md#parakeet.ssa.ir.Recur),
[`Expand`](ir-reference.md#parakeet.ssa.ir.Expand),
[`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter)), verifier
(`verify_ssa`), SSA algebraic simplifier (`ssa_algebraic_simplify`), and
alias-safe bufferizer (`bufferize_ssa_to_ir`).

* **Always-on 5-op SSA stage:** the frontend emits 5-op value-level SSA directly
  (`DirectSSAEmitter`) with exact provenance; `pipeline.run` then runs SSA loop
  lifting (`lift_ssa_loops`), [`verify_level`](api.md#parakeet.verify_level),
  `ssa_algebraic_simplify`, schedule attachment (`ssa_attach_schedules`), and
  late bufferization (`bufferize_ssa_to_ir`) before running the `Index*`
  optimization passes and `schedule_ops` (pass bisection via
  `par.options(skip_transforms=("ssa ir",))` remains supported like every other
  pipeline stage).

### Progressive-lowering verification (Levels 0–4)

When `config.verify` is enabled, [`verify_level`](api.md#parakeet.verify_level) enforces the structural
invariants of each lowering level in [`LoweringLevel`](api.md#parakeet.LoweringLevel):

1. **`VALUE_SSA` (0):** 5-op value-level SSA (`Map`, `Reduce`, `Recur`, `Expand`, `Scatter`).
2. **`ALGEBRAIC_SSA` (1):** Post-AD / simplified 5-op SSA with no residual AD boundaries (`StopGrad`, `Checkpoint`, `CustomAD`).
3. **`BUFFERIZED_OPS` (2):** Bufferized `Index*` operators with verified scopes and buffer types (no premature `ParLoop`).
4. **`SCHEDULED_OPS` (3):** Every `Index*` operator carries a valid hardware [`OpSchedule`](ir-reference.md#parakeet.syntax.ir.OpSchedule).
5. **`LOWERED_LOOPS` (4):** Zero unlowered `Index*` operators remain, plus [`verify_target_hull`](api.md#parakeet.verify_target_hull) checks.

## 5. Middle-end passes (`Index*` IR) {#3-middle-end-passes}

`parakeet/transforms/pipeline.py` runs demand-driven passes gated by a single
`IRFeatures` scan (skipping passes whose required IR nodes are absent). Inspect
the live pass order via `parakeet.transforms.pipeline.names()` and disable
individual passes via `config.skip_transforms`. When `config.verify` is enabled,
[`par.verify`](api.md#parakeet.verify) checks types, scoping, and buffer ownership after every pass.

| Phase | Pass | Module | Responsibility |
|---|---|---|---|
| **Outlining** | `block outlining` | `outline.py` | Outline repeated homogeneous layer blocks into [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) sub-functions |
| **Canonicalization & lifting** | `loop lift` | `loop_lift.py` | Lift eligible sequential loops into map, scatter, and reduction operators |
| | `dead code` | `simplify.py` | Eliminate unused pure operators and allocations to a fixed point |
| | `normalize` | `normalize.py` | Squeeze unit `keepdims` axes and hoist row-invariant reductions |
| | `pointwise recurrence interchange` | `recurrence.py` | Interchange independent lane maps outside scalar time recurrences |
| **Algebraic graph & GVE** | `algebraic graph rewrites` | `algebraic_rewrites.py` | Cross-statement contraction-marginal & contraction-scan pushdown, terminal scan elimination, dual-marginal fusion, equal total-reduction dedup |
| | `index network planning` | `index_network.py` | Generalized Variable Elimination (GVE) over distributive & inferred log-space semirings |
| | `map distribution` / `private workspace tiling` | `map_distribution.py` | Distribute lane-private maps and bound mutable per-lane GPU scratch |
| **Classical fusion** | `vertical fusion` | `fusion.py` | Fuse `Map→Map`, `Scan→Map`, `Map→Reduce/Filter/Scatter`, and flatten nested maps |
| | `filter fusion` | `fusion.py` | Merge adjacent filters and fold `Filter→Reduce` into guarded `IndexReduce(where=)` |
| | `sibling fusion` | `fusion.py` | Merge sibling maps, reductions, same-key scatters, and online `logsumexp` |
| **Algebraic barrier-breakers** | `contraction reassociation` | `reassociate.py` | Reorder chained bilinear contractions by FLOP cost (incl. MLA absorption) |
| | `monoidal tiling` | `monoid_tile.py` | Rescaled-monoid tiling (FlashAttention, Cut Cross-Entropy, RBF, CPU BLAS-tiled `monoid_lse`) + affine mask pruning |
| | `row pipeline fusion` | `fusion.py` | Collapse multi-stage per-row reduction + normalization chains into single-pass GPU warp pipelines |
| | `chunkwise scan` | `tile_scan.py` | Rewrite affine and bilinear matrix-state loops into parallel chunkwise scans |
| | `pairwise fold tiling` | `pairwise_fold.py` | Fuse pairwise score producers into ordered CPU/GPU tile-summary folds (1-NN) |
| **Locality & scheduling** | `projected reduction tiling` | `tiling.py` | Tile projected multi-axis reductions across lanes and neighboring outputs |
| | `reduction interchange` | `tiling.py` | Hoist strided associative inner reductions outside L1 strips on CPU |
| | `shared-factor tiling` | `shared_factors.py` | Combine sibling reductions sharing an input factor over a virtual output axis |
| | `tiling` | `tiling.py` | Emit [`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile) cache/register tiles on CPU, shared-memory / matrix-unit tiles on CUDA & Metal, and single-pass CUDA atomic reductions |
| | `schedule` | `schedule.py` | Attach target-specific [`OpSchedule`](ir-reference.md#parakeet.syntax.ir.OpSchedule) metadata cleanly decoupled from operator semantics |

## 6. Tiling, out-of-core chunking & bufferization {#tiling-chunking-bufferization}

Space-time decomposition and memory planning happen across three coordinated levels:

* **On-chip tiling (L1/L2 cache & GPU SRAM):** `monoid_tile.py`, `tile_scan.py`,
  `pairwise_fold.py`, `wavefront_blocking.py`, and `tiling.py` emit
  [`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile) plans so contractions,
  rescaled-monoid reductions (FlashAttention, Cut Cross-Entropy, RBF), scans,
  and stencils stay resident in cache or GPU shared memory without materializing
  $O(N^2)$ intermediates.
* **Out-of-core chunking / streaming (`memory_budget.py` & [`ExecutionEngine`](api.md#parakeet.runtime.ExecutionEngine)):**
  estimates peak live input + intermediate bytes via sweep-line liveness
  ([`par.estimate_memory_footprint`](api.md#parakeet.estimate_memory_footprint)). With `config.memory_budget = "auto"`
  (default on CUDA), the [Execution Engine](execution-engine.md) queries live
  free VRAM (`cuMemGetInfo`), chooses between `direct`, `chunked_1stream`, and
  `chunked_2stream`, accounts for [`VendorLibRegistry`](api.md#parakeet.backends.vendor_libs.VendorLibRegistry) workspaces, and walks the
  VRAM pressure degradation ladder when free memory tightens.
* **Bufferization & storage planning:** maps tensor values to concrete scoped
  buffers (`Alloc` / `Load` / `Store` / `Release`) with liveness-based arena
  packing on CUDA and copy-on-write alias guards (`bufferize_ssa_to_ir` in the
  5-op SSA path).

## 7. Lowered IR, target scheduling & target-hull verification {#lowered-ir}

Lowering (`lowering.py`) turns all operator statements into scalar [`ForRange`](ir-reference.md#parakeet.syntax.ir.ForRange)
loops and one parallel loop construct, [`ParLoop`](ir-reference.md#parakeet.syntax.ir.ParLoop), followed by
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

## 8. Target codegen & late vendor-library matching

* **Shared C-family scalar core (`backends/cfamily.py`):** CPU, Metal, and CUDA
  share identical scalar math helpers (NumPy floor div/mod, NaN-propagating
  min/max, counter-based RNG).
* **Host C / OpenMP (`backends/c.py`):** outlines each [`ParLoop`](ir-reference.md#parakeet.syntax.ir.ParLoop) into a
  context-struct worker (deduplicating alpha-identical bodies) dispatched via
  function pointer (persistent thread pool, OpenMP, GCD, or sequential).
* **Metal & CUDA / Direct PTX (`metal.py`, `cuda.py`, `ptx.py`, `cublas_lt.c`, `cuda_rt.py`):**
  emits MSL (`simdgroup_matrix`) or CUDA (NVRTC, Direct PTX, `nvcc`), emits
  inline PTX `mma.sync` Tensor Core kernels for fused `fp16`/`bf16`/TF32
  contractions, and captures resident calls into **Concurrent CUDA Graph DAGs**
  scheduled via buffer-level RAW/WAR/WAW hazard analysis.
* **Late-matched optional vendor libraries (`cblas_?gemm` / `cublasLt`):** dense
  `(+, *)` contractions stay as pure `IndexMap(IndexReduce)` operators
  throughout algebraic optimization and fusion — never eagerly lowered in the
  frontend. During target lowering (when `config.blas = True`), eligible
  remaining dense and strided-batch contractions dispatch to `cblas_?gemm` on
  CPU or `cublasLt` on CUDA **unless compiled fusion** (such as monoidal
  attention, Cut Cross-Entropy, or fused nonlinear epilogues) has already
  eliminated the intermediate and won.

---

**Next:** [Five-op SSA IR & tiling](primitives.md) catalogs the opt-in 5-op
value-level SSA core, bufferized `Index*` primitives, [`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile), and
[`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub); [Execution Engine](execution-engine.md) documents runtime dispatch,
VRAM budgeting, [`VendorLibRegistry`](api.md#parakeet.backends.vendor_libs.VendorLibRegistry) workspace accounting, and the streaming I/O
boundary.
