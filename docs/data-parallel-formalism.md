# Formal Data-Parallel Graph & Boundary Peeling

This architecture note formalizes Parakeet's high-level data-parallel
intermediate representation, inter-procedural boundary peeling across modular
subfunctions, transparent `Array[Record]` structure-of-arrays (SoA)
distribution, algebraic out-of-core streaming (`StreamedAxis`), and the lowering
boundary into typed GPU `KernelIR`. It serves as the formal design basis for
[roadmap issue #759](https://github.com/iskandr/parakeet/issues/759)
([#761](https://github.com/iskandr/parakeet/issues/761)–[#765](https://github.com/iskandr/parakeet/issues/765)).

For the existing implemented passes and rewrite catalog, see
[Data-parallel optimization](algebra.md), [Rewrite rules](rewrites.md), and the
[IR & data-parallel graph reference](ir-reference.md).

---

## 1. Design Principle: Stay Coarse and Data-Parallel

Parakeet's central invariant is that array computations stay at the **highest
possible data-parallel abstraction level** until hardware code generation.
Rather than decomposing programs early into scalar element instructions
(`ALLOC`, `LOAD`, `ADD`, `STORE`), every optimization operates on a **compact
hierarchical graph of coarse data-parallel combinators** parameterized by:

1. **Structured index domains** (rectangular extents and dependent ragged axes),
2. **Product and record value types** (automatically distributed into SoA), and
3. **Inferred algebraic witnesses** (never hardcoded allowlists of scalar ops).

When Python code contains sequential repetition — repeated neural-network
layers (`for block in model.blocks:`), `par.tree_map` leaf updates, or
imperative loops — the compiler hoists that repetition upward into modular
subfunctions or data-parallel combinators *before* running the middle-end,
keeping IR size `O(1)` in model depth.

---

## 2. The Hierarchical Data-Parallel Calculus

Parakeet's persistent coarse graph (extending
[`AlgebraicGraph`](ir-reference.md#parakeet.transforms.algebraic_graph.AlgebraicGraph))
is a **scale-invariant, hierarchical term-DAG**. The exact same formalism
describes an inner loop body, a basic block of statements, a reusable
[`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) subfunction, and an
entire top-level function.

### 2.1 Index Domains (`D`)

Every data-parallel operator executes over a finite structured index domain:

```text
Domain D  ::=  E₁ × E₂ × ... × Eₖ               (rectangular Extent product)
            |  Σ (i ∈ D₁) D₂(i)                 (dependent SegmentedAxis / ragged CSR)
            |  StreamedAxis(n_c)                (unbounded chunk-delimited stream axis)
```

Rectangular domains lower to affine N-D loop nests and hardware tile grids;
dependent domains lower to segmented CSR offsets and ragged compaction/dispatch;
`StreamedAxis` lowers to bounded-memory chunked `(init, update_chunk, merge_states, finalize)`
streaming without introducing separate IR frameworks.

### 2.2 Types & Recursive Product-Type Isomorphism (`Array[Record] ≅ Record[Array]`)

Value types are closed under scalars, arrays over domains, and named products
(tuples, Python classes, `@par.record`, `MaskedArray`, `RaggedArray`):

```text
Type T  ::=  Scalar                              (bool, i8..i64, u8..u64, f16, bf16, f32, f64)
          |  Record(f₁: T₁, ..., fₖ: Tₖ)        (product type)
          |  Array[T, D]                         (data-parallel collection over domain D)
```

Parakeet enforces the **distributive product-type isomorphism** recursively as a
canonicalization law of the type system:

```text
Array[ Record(f₁: T₁, ..., fₖ: Tₖ), D ]   ≅   Record( f₁: Array[T₁, D], ..., fₖ: Array[Tₖ, D] )
```

Consequences:

* **Zero-copy field projection & indexing:** Indexing `xs[i]` on an
  `Array[Record, D]` yields a compile-time `Record(f₁: xs.f₁[i], ...)` without
  emitting any memory load until a field is actually used.
* **Nested & ragged records distribute uniformly:** `Array[Edge(src: Point(x, y), dst: Point(x, y), w: f32), N]`
  canonicalizes to five contiguous arrays `(src.x, src.y, dst.x, dst.y, w)`.
  Optional/nullable records `Record(val: T, valid: bool)` distribute directly to
  `(val: Array[T, D], valid: Array[bool, D])`.
* **Inter-procedural dead-field elimination:** For any graph node or
  subfunction `G`, define its live field mask `LiveFields(G, p)` recursively
  from field projections reached by `G`'s outputs. Unused fields are never
  loaded from DRAM, never passed across [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub)
  boundaries, and never deinterleaved at external AoS input boundaries.

### 2.3 Universal Data-Parallel Combinators

Every pure data-parallel computation lowers to a finite DAG over five core
combinators plus three hierarchical closure nodes — accepting **arbitrary
user-defined expression subgraphs and multi-field product states**:

| Combinator | Formal Signature | Bufferized / SSA IR Anchors | Attached Witness / Metadata |
|---|---|---|---|
| **Map** | `Map[D](f, X̄)` | [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap) / [`Map`](ir-reference.md#parakeet.ssa.ir.Map) / [`par.map`](operators.md#map) | `Extent` / `SegmentedAxis`, `linear_in`, `separable_op` |
| **Reduce** | `Reduce[D → D'](⊕, e, f, X̄)` | [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce) / [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce) / [`par.reduce`](operators.md#reduce) / [`par.fold`](operators.md#fold) | Witness `W(⊕)` via `analyze_combiner_ir` (`CoupledGroupLaw`, `SemiringLaw`, `Exactness`) |
| **Recur** | `Recur[D, C](g, X̄)` | [`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan) / [`IndexWavefront`](ir-reference.md#parakeet.syntax.ir.IndexWavefront) / [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur) / [`par.scan`](operators.md#scan) / [`par.wavefront`](operators.md#wavefront) | Acyclic causal offset cone `C`, associative carry witness |
| **Expand** | `Expand[D → D'](h, X̄)` | [`IndexExpand`](ir-reference.md#parakeet.syntax.ir.IndexExpand) / [`IndexFilter`](ir-reference.md#parakeet.syntax.ir.IndexFilter) / [`Expand`](ir-reference.md#parakeet.ssa.ir.Expand) / [`par.filter`](operators.md#filter) | Output cardinality law (`is_filter` when `K ∈ {0, 1}`) |
| **Scatter** | `Scatter[D → B](⊕, idx, f, X̄)` | [`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter) / [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter) / [`par.scatter_reduce`](operators.md#scatter_reduce) | Bucket domain `B`, witness `W(⊕)` (privatized merge, CAS, or ordered fallback) |
| **Call** | `Call(G_S, X̄)` | [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) | Named subgraph `G_S`, `BoundaryProfile(G_S)`, `AlgebraicSignature(G_S)` |
| **Cond / Fix** | `Cond(p, G_T, G_F)` / `Fix(G_body)` | `If` / [`ForRange`](ir-reference.md#parakeet.syntax.ir.ForRange) / `While` | Explicit control-flow boundary when loop lifting cannot hoist to `Map`/`Reduce`/`Recur` |

### 2.4 Inferred Combiner Witness Lattice

Every reduction, scan, and scatter combiner `⊕` carries an inferred witness
lattice element from `parakeet/transforms/algebraic_properties.py` (never
checked against a hardcoded operator name list):

```text
Seq  <  Assoc  <  CommAssoc  <  CommAssocIdemp
                      |
               RescaledMonoid      (coupled (m, l, o) streaming state)
               Semiring(⊕, ⊗)      (distributive over arbitrary pure ⊗)
               Homomorphism(h, ⊕₁ → ⊕₂)
```

Every witness records its exactness level (`EXACT`, `FP_REASSOC`,
`FP_RESCALED`, `APPROX`) and, when an expected property fails, a concrete
counterexample witness.

---

## 3. Core Rewrite Axioms & Cost-Guided Selection

All middle-end optimizations are local identities over the coarse graph,
preserving semantics under the attached witness exactness:

1. **Functor fusion (`Map ∘ Map`):**
   `Map[D](g, Map[D](f, X))  ≡  Map[D](g ∘ f, X)`
2. **Map-Reduce fusion (`Reduce ∘ Map`):**
   `Reduce[D → D'](⊕, e, g, Map[D](f, X))  ≡  Reduce[D → D'](⊕, e, g ∘ f, X)`
3. **Sibling / horizontal fusion (`SharedInputs`):**
   `(Map[D](f, X), Map[D](g, X))  ≡  Map[D](x ↦ (f(x), g(x)), X)`
4. **Filter-Reduce fusion (`Expand{0,1} → Reduce`):**
   `Reduce(⊕, e, g, Expand[is_filter](p, X))  ≡  Reduce(⊕, e, x ↦ select(p(x), g(x), e), X)`
5. **Distributive factoring (`SemiringLaw` / GVE):**
   `Reduce[j](⊕, f(i) ⊗ g(i, j))  ≡  f(i) ⊗ Reduce[j](⊕, g(i, j))`
   for any symbolically certified semiring `(⊕, ⊗)` (arithmetic, tropical,
   bottleneck, Boolean, log-space `(logaddexp, +)`, or user-defined).
6. **Homomorphism pushdown (`HomomorphismLaw`):**
   `Map(h, Reduce(⊕₁, X))  ≡  Reduce(⊕₂, Map(h, X))`
7. **Rescaled-monoid streaming (`Normalized` + `RescaledMonoid` + `Separable`):**
   Eliminates `O(N²)` score matrices by streaming tile summaries `(m, l, o)`
   on-chip (covering FlashAttention, Cut Cross-Entropy, Sinkhorn, RBF, and
   custom normalized reductions).

Where multiple valid rewrites exist (materialize vs. stream, elimination tree
ordering, Split-K vs. persistent CTA, fuse vs. launch boundary), selection is
delegated to a **`TargetProfile` cost model** scoring DRAM bytes, shared-memory
footprint, occupancy, FLOPs, and launch overhead rather than brittle pass-order
heuristics.

### Persistent Incremental Data-Parallel Graph State

To avoid re-walking thousands of scalar AST expressions across passes:

* Each function or subfunction maintains **one persistent coarse
  `AlgebraicGraphState`** (~30–80 coarse nodes per Transformer block).
* Each rewrite updates only the rewritten 2–3 coarse nodes and their incident
  producer-consumer edges in `O(deg)`, invalidating cached relations
  (`SharedInputs`, `EqualReduction`, `Normalized`, `Separable`) locally.
* Under `PARAKEET_VERIFY_ANALYSIS=1`, CI asserts that the incrementally updated
  graph equals a fresh `lift_algebraic_graph()` rebuild after every pass.

---

## 4. Modular `SubFunction`s, `BoundaryProfile` & Sound Boundary Peeling

Unrolling repeated model structure (such as 6–96 Transformer layers or 76
`par.tree_map` AdamW leaf updates) into a single flat graph causes `O(L)`
compilation overhead across elaboration, AD, and all middle-end passes.
Conversely, outlining a subfunction as an opaque box *before* optimization risks
hiding cross-boundary fusion or algebraic cancellation.

Parakeet resolves this phase-ordering tension by making `Call(G_S, X̄)` a
**transparent node** in the hierarchical graph.

```mermaid
flowchart LR
    P["Caller Producer"] -->|"check laws against EntryFrontier"| E["G_S Entry Frontier"]
    E -->|"peel thin Map skin if law fires"| C["Outlined Heavy Core (O(1) compile)"]
    C --> X["G_S Exit Frontier"]
    X -->|"check laws against Caller Consumer"| Q["Caller Consumer"]
```

### 4.1 Formal Definition of `BoundaryProfile(G_S)`

For any named subgraph `G_S(p₁, ..., pₘ) → (r₁, ..., rₙ)`, its boundary profile
is the triple:

```text
BoundaryProfile(G_S)  =  ( EntryFrontier(G_S),  ExitFrontier(G_S),  AlgebraicSignature(G_S) )
```

* **`EntryFrontier(G_S)[j]`:** the coarse operator(s) in `G_S` directly
  consuming formal parameter `pⱼ`, tagged with whether `pⱼ` enters a pure
  fusible `Map`, a `Reduce`/`Contraction` input, a `Scatter` index/value, or a
  mutated buffer, plus `LiveFields(G_S, pⱼ)` for product/record inputs.
* **`ExitFrontier(G_S)[k]`:** the coarse operator in `G_S` directly producing
  return value `rₖ` (e.g., `Map(exp(...))`, `Normalized`, `Reduce(⊕)`), plus
  whether `rₖ` is single-use inside `G_S` (peelable without recomputation).
* **`AlgebraicSignature(G_S)`:** whole-subgraph purity, linearity, separability,
  homomorphism, and reduction laws inferred once when `G_S` is optimized.

### 4.2 Boundary Peeling & Soundness Theorem

At every `Call(G_S, X̄)` edge in a caller graph `G_caller`, evaluate the finite
set of rewrite rules `R` (Section 3) over the pairs
`(producer(Xⱼ), EntryFrontier(G_S)[j])` and
`(ExitFrontier(G_S)[k], consumers(rₖ))`:

1. **Inert boundary (common case):** No rule in `R` matches any entry or exit
   pair. Then **no local fusion or cross-boundary algebraic rewrite could fire
   even if `G_S` were fully inlined** — keeping `G_S` outlined is provably
   lossless for optimization while preserving `O(1)` compile scaling.
2. **Peelable boundary skin:** A fusion rule (`Map ∘ Map`, `Reduce ∘ Map`, or
   trailing epilogue fusion such as `+ residual` feeding the next layer's
   `LayerNorm`) matches a lightweight frontier `Map` node `m` in `G_S`. Instead
   of inlining all of `G_S`, **peel `m` across the boundary** into `G_caller`
   (replacing `G_S` with `G_S' = G_S \ {m}`), allowing adjacent layers'
   epilogues and prologues to fuse while the heavy interior stays outlined and
   shared across all `L` layers.
3. **Deep algebraic cancellation (rare case):** A non-local law fires across
   `ExitFrontier(G_S)` (e.g., caller applies `log(...)` to a subgraph whose
   exit is `Map(exp)` or `Normalized` softmax). Only that specific call site
   selectively specializes or inlines the cancelling chain.

### 4.3 Outlining vs. Persistent GPU Megakernels

Outlining (`CallSub`) and persistent GPU megakernels (`parakeet/backends/gpu_megakernel.py`)
solve orthogonal problems and compose cleanly:

* **Outlining** shares compiled code across heavy repeated subgraphs (e.g.,
  Transformer layers containing GEMMs + FlashAttention), minimizing compile
  time and instruction-cache footprint.
* **Megakernels** fuse chains of **small, launch-bound kernels** *inside* an
  outlined subfunction (or across batched homogeneous `par.tree_map` leaf
  updates) into one persistent grid-synchronized launch using `EpochBarrier`,
  when `TargetProfile` occupancy and register/SMEM budgets certify simultaneous
  residence.

---

## 5. Transparent `par.RecordArray` Runtime Boundary

To let the `Array[Record] ≅ Record[Array]` isomorphism percolate across the
entire Python and `@par.jit` call graph without AoS↔SoA repacking at every call:

1. **Compiled return container (`par.RecordArray`):**
   - Stores contiguous, device-resident (CPU, CUDA, or Metal) SoA field buffers
     `(f₁_buf, ..., fₖ_buf)` alongside the user's record class `cls` and shared
     `shape`.
   - Exposes standard Python array-of-records semantics: `arr[i]` lazily
     constructs `cls(...)`, `arr.x` / `arr["x"]` returns a zero-copy field array
     view, `arr[a:b]` slices every field zero-copy, and `np.asarray(arr)`
     materializes a NumPy structured AoS array only when external non-Parakeet
     code requests one.
2. **Zero-copy call-graph percolation (`g(f(xs))`):**
   - When `RecordArray` is passed to the next `@par.jit` call `g`, input
     classification unwraps its already-contiguous, device-resident SoA field
     pointers directly — **zero copies, zero AoS↔SoA transposes, zero host
     synchronizations**, and inter-procedural dead-field pruning drops fields
     that `g` never reads.
3. **External AoS ingestion (`np.ndarray` structured dtype or `list[Record]`):**
   - Runs a single vectorized deinterleave kernel over **only the live fields**
     referenced by that specialization (caching a version-checked shadow SoA
     copy when an immutable AoS array is reused, or choosing a single-pass
     strided load when the cost model favors it on 1-pass bandwidth-bound
     kernels).
   - Preserves exact observable Python semantics on in-place mutation (`xs[i].x += ...`)
     via buffer-base alias tracking and selective field writeback (`fixups`) for
     mutated fields only.

---

## 6. Lowering Boundary: Typed `KernelIR`, Next-Gen GPUs & Persistent Megakernels

At the bottom of the data-parallel graph, lowered GPU plans (`SharedTilePlan`,
`MonoidalTilePlan`, `BlockReducePlan`, `BlockFilterPlan`, `ChainedScanPlan`,
`MegakernelPlan`) lower into one typed, structured **`KernelIR`** parameterized
exclusively by [`TargetProfile`](api.md#parakeet.TargetProfile), `StageLayout`,
`SwizzleSpec`, and hardware `Atom` contracts — targeting NVIDIA SM 7.0 Volta
through SM 10.0a/12.1a Blackwell and future generations, Apple Metal, and
future 64-lane wavefront GPUs without raw-string escape hatches:

* **Execution scopes & Blackwell/next-gen hardware constructs:**
  - **`IssueScope`:** explicitly distinguishes `lane`, `elected_leader`
    (`elect.sync` single-thread asynchronous `tcgen05`/TMA issue on SM100a+),
    `subgroup(target.warp_size)` (warp-collective `mma.sync` / Metal SIMD-group
    / 64-lane CDNA wavefront), `warpgroup` (Hopper `wgmma`), `cta`, and
    `cta_pair_2sm` (Blackwell 2-CTA cooperative execution).
  - **Explicit TMEM lifecycle & ping-pong rings:** `TmemAlloc` → `TmemSlice` →
    `TmemLoad` / `TmemStore` / `TmemCopy` (S2T) → mandatory `TmemDealloc` on
    all exit paths, supporting `acc_stages >= 2` ping-pong overlap (concurrent
    MMA accumulation and epilogue/FlashAttention-4 `exp2` rescaling) and
    block-scaled microscaling (`MXFP8` / `NVFP4`) scale-factor slots.
  - **2-CTA cooperative MMA & DSMEM (`ClusterPeerOp`):** models
    `tcgen05.mma.cta_group::2`, `TmaMulticast(cta_mask)`, cluster peer mbarrier
    arrivals, and `DsmemRef(peer_rank, stage)` with mandatory `cta_group == 1`
    non-cluster fallback.
  - **Multi-role warp specialization (`WarpRole` graph):** generalizes
    producer/consumer split to `N` specialized warp roles (e.g., TMA/CLC
    scheduler, 1-thread MMA issuer, epilogue/TMA store, softmax/correction
    warps) with independent `setmaxnreg` budgets connected by typed
    `MbarrierChannel`s; degrades cleanly to uniform CTA execution on GPUs
    without `setmaxnreg`/TMA.
  - **Pipelined SM100 Cluster Launch Control (CLC) & TMA hardware features:**
    asynchronous `ClcTryCancel` → `MbarrierWait` → `ClcQueryCancel`
    (`clc_stages >= 2`), explicit `SwizzleAtom` (`128B_ATOM_32B`, etc.),
    cache-eviction hints, `TmaPrefetch`, and `TmaReduce`.
* **Unified tile pipelines & persistent megakernels:**
  - `RingPipeline` (`mbarrier_tma` → `cp_async` → `bar_sync`), `TileContract`
    (unifying `SharedTilePlan`, `MonoidalTilePlan`, `mma.sync`, `wgmma`,
    `tcgen05`, and Apple Metal `simdgroup_matrix` with arbitrary user payloads),
    and `CollectiveOp` (`WarpReduce`, `BlockReduce`, `WarpBallotCompact`,
    `ChainedScan`, `PrivatizedScatter`).
  - **Bulk-synchronous and fine-grained task-DAG megakernels:** supports both
    `MegakernelStage` + monotonically epoch-tagged `EpochBarrier` AND
    persistent 1-CTA-per-SM **`MegakernelTaskTape`** execution synchronized via
    fine-grained **`PageCounterBarrier`** (`Signal` / `Wait` with explicit
    `cta`/`cluster`/`gpu`/`sys` memory scopes and `acquire`/`release`
    ordering), `ResidentScratch` SMEM/register inter-stage handoff, `L2PinHint`,
    and on-device iterative loops.
* **Verified before emission (`kernel_verify.py`):** Every `KernelFn` derives
  its `LaunchContract` directly from typed `params` (`BufferArg`, `ScalarArg`,
  `TensorMapArg`, `WorkQueueArg`, `EpochBarrierArg`, `PageCounterArg`,
  `ErrorFlagArg`), enforcing SMEM/TMEM/multi-role register/occupancy bounds,
  mandatory `TmemDealloc`, cluster-fallback completeness (`cluster_size % cta_group == 0`),
  async ring-pipeline drain parity, Split-K stride propagation, odd-tail
  vectorization & zero-trip guards, acyclic `Signal`→`Wait` task graphs,
  **simultaneous-residency bounds** (`grid_ctas <= sm_count * min_active_ctas_per_sm`)
  with automatic runtime fallback to separate launches, and deadlock freedom
  *before* printing CUDA C++, Direct PTX, or Metal.
* **Fast compilation & unified 2-namespace cache:** Direct PTX lowers straight
  from verified `KernelIR` ([#763](https://github.com/iskandr/parakeet/issues/763),
  bypassing `NVRTC`), eligible loop-free zero-`ParLoop` CPU specializations run
  automatically in the precompiled C host plan executor (`parakeet_host_plan_exec`,
  bypassing `gcc`/`ld`), standalone `HostPlan` command buffers support custom
  worker/CUDA/BLAS callback dispatch, and heavy cross-backend `@core_op`s
  compile once into a shape-polymorphic cache
  ([#764](https://github.com/iskandr/parakeet/issues/764)). Both the host plan
  executor binary and Tier-1 `@core_op`s live in `PARAKEET_CACHE_DIR/core/`
  (surviving `par.clear_cache()`), cleanly separated from
  `PARAKEET_CACHE_DIR/user/`.

---

## 7. Data-Parallel Out-of-Core Streaming (`StreamedAxis`)

A lazy disk/Arrow/Parquet stream (`par.ArrowStreamSource` / `par.scan_parquet`)
is formally the exact same product type as `par.RecordArray` over a
`StreamedAxis` ([#765](https://github.com/iskandr/parakeet/issues/765), Phase B
of [#291](https://github.com/iskandr/parakeet/issues/291)):

```text
TableStream  ≡  Array[ Record(c₁: T₁, ..., cₖ: Tₖ), StreamedAxis ]
             ≅  Record( c₁: Array[T₁, StreamedAxis], ..., cₖ: Array[Tₖ, StreamedAxis] )
```

This single unification yields four capabilities with zero duplicate analyses:

1. **Automatic monoid/homomorphism decomposition (`StreamPlan`):**
   Using the exact same witness lattice (Section 2.4), any program over
   `StreamedAxis` automatically decomposes into
   `(init, update_chunk, merge_states, finalize)`:
   - Chunk-local [`Map`](ir-reference.md#parakeet.ssa.ir.Map) /
     [`Expand`](ir-reference.md#parakeet.ssa.ir.Expand) streams directly to a
     sink in `O(chunk)` memory.
   - Associative [`Reduce`](ir-reference.md#parakeet.ssa.ir.Reduce) /
     [`Scatter`](ir-reference.md#parakeet.ssa.ir.Scatter) /
     [`par.fold`](operators.md#fold) (scalar reductions, Welford variance,
     rescaled `logsumexp`, global `argmax`, `Top-K`, `groupby().agg(...)`,
     `X.T @ X`) keeps only the compact state `S` GPU-resident across chunks.
   - Associative [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur) propagates a
     device-resident running carry across chunks.
   - Two-pass global-stat queries (`(x - x.mean()) / x.std()`) emit an explicit
     2-pass `StreamPlan` via `rewind()` (or report a clear compile-time error
     on non-rewindable streams), and globally blocking ops (full global sort or
     arbitrary random gather) report statically which op prevented streaming.
2. **Unified `LiveFields` column projection, predicate pushdown & packed nulls:**
   `LiveFields` from Section 2.2 pushes `spec.live_columns` straight into
   Parquet/Arrow scanners (skipping unread columns on disk), entry filter
   predicates prune Parquet row groups via min/max statistics, and 1-bit Arrow
   validity bitmaps + dictionary codes cross PCIe packed and unpack in GPU
   registers inside `KernelIR`.
3. **3-stage async pipeline with zero per-chunk recompilation:**
   `ExecutionOrchestrator` (`parakeet/runtime/engine.py`) overlaps
   `[CPU Disk I/O + Decompress C+2] ‖ [PCIe H2D DMA C+1] ‖ [GPU Update(S, C)]`,
   dispatching variable-length row groups (`n_c`) through one compiled binary
   and `libparakeet_exec.so` host plan into fixed-capacity `StagingDeviceBuffer`
   slots.
4. **Dynamic accumulator spill:** When a dynamic-key `GroupMap` state reaches
   the VRAM watermark, `ExecutionOrchestrator` spills the pre-aggregated GPU
   hash table to host/disk, resets `S = identity`, and merges spilled partials
   at the end using the exact same associative `merge_states` kernel.
