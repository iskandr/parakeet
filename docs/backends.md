# Backends, GPUs & VRAM streaming

Every backend runs the same compiled host C program; backends differ only in
how parallel loops, matrix contractions, and device memory execute.

| `backend` | Parallel loops execute on | Notes |
|---|---|---|
| `"auto"` | Best multi-core CPU strategy | Default (alias `"multicore"`) |
| `"c"` | Calling thread (sequential) | Zero threading overhead |
| `"threads"` | Parakeet's persistent thread pool | POSIX; fork-safe; zero extra runtime dependency |
| `"gcd"` | Grand Central Dispatch | macOS |
| `"openmp"` | Compiler's OpenMP runtime | Requires `libgomp` / `libomp` |
| `"metal"` / `"mps"` | Apple Silicon GPU | [Install the Metal extra](quickstart.md#install) |
| `"cuda"` | NVIDIA GPU | [Install the CUDA 12 extra](quickstart.md#install) for CuPy |
| `"gpu"` | `"metal"` on macOS, `"cuda"` elsewhere | Portable GPU shorthand |
| `"python"` | Uncompiled Python | Runs the original function for debugging |

On macOS with Clang, backend discovery reuses a loaded LLVM OpenMP library,
including one supplied by a Python package. Initializing two copies can
abort the process. If the library cannot be linked, the other CPU backends
remain available.

To inspect the available backends and hardware profile, run

```python
import parakeet as par

print(par.available_backends())
print(par.target_profile())
```

Backend selection follows strict precedence: **per-call `_backend=`** >
**per-function `@par.jit(backend=...)`** > **scoped `par.options(...)` / global
`par.config.backend`**.

---

## Multi-core CPU

* **Outermost parallelism & SIMD:** array expressions, comprehensions,
  [`par.map`](api.md#parakeet.map), [`par.allpairs`](api.md#parakeet.allpairs), [`par.imap`](api.md#parakeet.imap), [`par.parfor`](api.md#parakeet.parfor), and associative
  reductions split across `config.num_threads` threads (default: all cores)
  when loop length reaches `2 * config.parallel_grain` (default `8,192` per
  chunk). Inner loops emit vectorizable SIMD pragmas (`#pragma omp simd`).
* For nested loops over variable-length rows, the CPU scheduler can
  [estimate work from the mean row length](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/transforms/lowering.py#L253)
  when adjacent offsets describe each row. This lets a small batch of long
  rows use multiple cores. Actual row lengths and bounds checks still use
  the offsets for each row, including empty rows.
* **BLAS, parallel SIMD GEMV & cache tiling:** `a @ b` stays as an [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap)
  over an [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce)
  through all middle-end passes (unlocking CPU algebraic pushdown, contraction
  reassociation, and fusion) and lowers dense `(+, *)` contractions (2D,
  transposed, matvec, batched, fused epilogues) plus BLAS-tiled monoidal
  log-sum-exp to NumPy's `cblas_?gemm` (or a parallel SIMD GEMV fast path for
  `M=1` / `N=1` matrix-vector products) in CPU backend lowering when
  `config.blas = True`. Custom semirings, low-precision `float16` GEMM, and
  `blas=False` contractions tile to `config.tile_bytes` (default half of
  per-core L2) with register micro-tiles, while `np.linalg.svd` and
  `np.linalg.eigh` dispatch to outlined Jacobi cores in an incremental `-O3`
  support object.
* Straight-line matrix products can reuse an existing BLAS pool when its
  thread count matches the requested worker count. For a different pool size,
  Parakeet can split the product into panels and run single-threaded BLAS
  calls on its own workers. This avoids nesting two sets of parallel workers.
  See the [CPU scheduling code](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/runtime_c.py#L1745).
* **Restrict aliasing, NUMA-affine static dispatch & row-outer SIMD interchange:**
  An `O(N)` static buffer-distinctness analysis
  ([`_compute_fresh_bufs`](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/c.py#L128))
  marks proven non-overlapping CPU [`ParLoop`](ir-reference.md#parakeet.syntax.ir.ParLoop)
  buffer pointers with `PARAKEET_RESTRICT` (`__restrict__` / `__restrict`) so the
  host C compiler auto-vectorizes and hoists loads across multi-buffer loops.
  When `nchunks <= nthreads`, CPU parallel regions use NUMA-affine static
  chunk-to-worker binding with false-sharing-free thread-pool wakes (falling back
  to dynamic work-stealing when oversubscribed), and large zero-initialized
  buffers (`>= 2 MiB`) zero in parallel across worker threads. For N-D parallel
  [`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap) loops wrapping a 1-D
  [`IndexReduce`](ir-reference.md#parakeet.syntax.ir.IndexReduce) over arbitrary
  user-defined combiners (including exact 1-exp online log-sum-exp and 2-pass
  segmented normalization), CPU lowering can
  [interchange and L1-tile the inner reduction](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/transforms/lowering.py#L621)
  for unit-stride SIMD accumulation while preserving per-lane evaluation order.
* For a nearest-neighbor search with unmodified squared Euclidean distance,
  the CPU can compute differences directly for short vectors. For wide
  vectors it can switch to a tiled product when BLAS is available. A cached
  specialization that spans both regimes checks the feature width at runtime.
  In the [direct CPU path](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/transforms/monoid_tile.py#L8584),
  each block of 128 references serves up to 16 float32 queries or 8 float64
  queries. Both layouts fit within 8 KiB for scores. Wider inputs can limit
  the number of queries even with narrow scores. For example, packed 64-bit
  fingerprints keep eight rows when producing float32 similarity scores.
  When wider strips would leave fewer than four strips per worker, the CPU
  keeps the smaller strips for narrow scores. The reference order stays the same.
* **GIL-free concurrency:** compiled functions release the Python GIL and are
  safe to call concurrently from Python threads. With `multiprocessing`, use
  `"threads"` (fork-safe) or `"spawn"` for `"openmp"` / `"gcd"`.

---

## Apple GPUs (Metal)

```python
@par.jit(backend="metal")
def laplacian_energy(img):
  lap = (
    img[1:-1, 1:-1] * 4
    - img[:-2, 1:-1]
    - img[2:, 1:-1]
    - img[1:-1, :-2]
    - img[1:-1, 2:]
  )
  return lap ** 2
```

Eligible parallel loops compile to Metal Shading Language (MSL) compute kernels
and automatically use Apple Silicon's exact IEEE FP32 `simdgroup_matrix`
hardware units for tiled contractions and monoidal attention/cross-entropy. On
unified memory, Metal shares buffers with zero host-device copies.

!!! warning "Apple GPUs have no hardware `float64`"
    Under explicit `backend="metal"`, loops touching `float64` fail fast at
    compile time with `BackendUnavailable` during target-hull verification. Pass
    `float32` arrays (Python float literals like `x * 2.0` preserve `float32`
    under NEP 50), or opt into CPU fallback via `par.options(device_fallback="warn")`.

---

## NVIDIA GPUs (CUDA)

```python
@par.jit(backend="cuda")
def pairwise_sqdist(X, C):
  return par.allpairs(lambda a, b: np.sum((a - b) ** 2), X, C)
```

All scalar dtypes are supported (`float16`, `bfloat16`, `float32`, `float64`,
complex, and integers).

### Kernel compilers (`config.cuda_compiler`)

Select the CUDA kernel compiler via `par.config.cuda_compiler` or
`PARAKEET_CUDA_COMPILER`:

* **`"nvrtc"` (default):** compiles zero-header CUDA C++ via NVRTC with
  [transitive prelude trimming](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/cuda.py#L1173)
  and caches compiled CUBIN binaries persistently under `config.cache_dir`.
  The compiler [groups compatible kernels](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/cuda.py#L3038)
  (including `PARAKEET_LAUNCH_BOUNDS` entries) using largest-first (LPT)
  scheduling that isolates heavy (`>= 10 KiB`) kernels into dedicated
  single-kernel chunks while batching light kernels, omits dead eager CPU
  fallback loops and unused device-only data pointers from compact GPU host C
  modules (lazily compiling a `-O3` host fallback only if invoked while keeping
  real host CPU loops at `-O3`), keeps `cuBLASLt`-eligible WMMA kernel sources
  lazy without string emission unless a fallback executes, and [predicts and precompiles](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/cuda.py#L3792)
  only the single winning tile variant in parallel for non-`cuBLASLt`
  multi-variant WMMA kernels (leaving other tile variants deferred to on-demand
  hook `-10` with retryable CUDA Graph capture).
* **`"ptx"`:** emits target-appropriate PTX (`7.8`–`9.0`, including arch-accelerated
  `sm_90a` / `sm_100a` / `sm_103a` / `sm_110a` / `sm_120a` / `sm_121a` targets)
  directly from lowered [`ParLoop`](ir-reference.md#parakeet.syntax.ir.ParLoop) IR for
  elementwise, loop, atomic, warp-reduce, column-tiled multi-axis reduction,
  inline `exp`/`log`/`tanh`, `float16`/`bfloat16`, and SIMT [`SharedTilePlan`](ir-reference.md#parakeet.syntax.ir.SharedTilePlan)
  GEMM/contraction kernels (with dynamic SMEM, multi-stage `cp.async`, XOR
  swizzling, and static PTX ISA verification backed by a CI NVRTC + `ptxas`
  `cuda-static` gate across `sm_80`, `sm_90a`, and `sm_100a`), falling back
  cleanly to NVRTC for matrix-unit Tensor Core and
  [`MonoidalTilePlan`](ir-reference.md#parakeet.syntax.ir.MonoidalTilePlan) kernels.
  The [direct PTX emitter](https://github.com/iskandr/parakeet/blob/07336d43/parakeet/backends/kernel_emit_ptx.py)
  keeps block-local declarations private to their scope. A conditional
  assignment to an outer variable preserves its previous value when
  the branch does not run.
* **`"nvcc"`:** compiles via standalone `nvcc --cubin -O3` when installed on
  `PATH`.

[Compilation timing](api.md#parakeet.measure_compilation) includes the time
spent waiting for parallel compiler workers. Loading a cached CUDA binary
still takes time. A kernel that is already loaded can skip that work.
[Cached functions](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/cuda.py#L2315)
retain the launch settings of the compiler that produced them.

### Cooperative slice reductions

For a [split slice](ir-reference.md#parakeet.syntax.ir.IndexMap), a
[CUDA warp](https://github.com/iskandr/parakeet/blob/master/parakeet/backends/kernel_lower_coop.py)
can process 32 columns together. In fused logistic regression, each lane
computes part of a row's dot product and updates its own gradient columns.
The lanes share the row score before computing the gradient. The compiler
checks that the combination is associative and commutative and that
empty lanes contribute the identity. Other cases, including coupled
accumulators, keep the general schedule.

### Capability-parameterized GPU architecture & modern CUDA lowering

Rather than hard-coding per-generation tile formulas, CUDA code generation is
parameterized by [`TargetProfile`](api.md#parakeet.TargetProfile) capabilities
(`SM 7.0` Volta through `SM 12.1` Blackwell, including `matrix_units`,
`optin_shared_mem_bytes`, SMEM bank geometry, per-SM register file capacity,
Blackwell TMEM columns, `async_copy_kind`, `barrier_kind`, `supports_tma_store`,
`supports_stmatrix`, `max_cluster_size`, `has_dsmem`, `supports_setmaxnreg`,
`scheduler_kind` / `scheduler_override`, `ptx_version`, and `ptx_target`):

* **Unified SMEM layouts, XOR swizzle algebra & hardware atoms:**
  `StageLayout`, `SwizzleSpec`, and declarative `LoadAtom` / `MmaAtom` /
  `StoreAtom` contracts (`parakeet/backends/gpu_layout.py`) derive conflict-free
  shared-memory layouts and register-fragment coordinates across SIMT,
  `mma.sync`, `wgmma`, and `tcgen05` kernels.
* **Analytic N-stage SMEM ring-buffer pipelining:**
  [`choose_pipeline_budget`](api.md#parakeet.target.choose_pipeline_budget)
  computes multi-stage (`1`–`4`) input, epilogue, and accumulator ring-buffer
  depths directly from per-SM shared memory, alignment padding, and barrier
  metadata (`bar_sync`, `cp_async_group`, or `mbarrier`), driving a unified
  circular-buffer code generator (`parakeet/backends/gpu_pipeline.py`) across
  both [`SharedTilePlan`](ir-reference.md#parakeet.syntax.ir.SharedTilePlan) and
  [`MonoidalTilePlan`](ir-reference.md#parakeet.syntax.ir.MonoidalTilePlan) kernels.
* **Coalesced SMEM-staged, `stmatrix` & TMA epilogue writeout:**
  [`SharedTilePlan`](ir-reference.md#parakeet.syntax.ir.SharedTilePlan)
  matrix-unit kernels reuse dead input SMEM for coalesced 128-bit vectorized
  output stores (`smem_vec128`) and, on `sm_90+`, emit `stmatrix.sync.aligned`
  with double-buffered TMA bulk shared-to-global epilogue stores
  (`smem_tma_pipelined`).
* **L2/Gilbert CTA swizzling & occupancy-aware persistent scheduling:**
  2D CTA tile grids swizzle via L2-capacity-derived snake grouping or
  generalized 2D Gilbert curves (`parakeet/backends/gpu_schedule.py`), paired
  with occupancy- and L2-aware tile-variant selection, static persistent loops
  for regular contractions, dynamic atomic persistent work queues (with 32-bit
  counter wraparound guards) for mask-pruned irregular workloads, and SM100
  Cluster Launch Control (CLC) helper scaffolding.
* **Warp-specialized TMA & CTA clusters (`sm_90+`):**
  Producer/consumer warp-specialized TMA kernels (`parakeet/backends/gpu_tma.py`)
  wire `cuTensorMapEncodeTiled` descriptor caching (keyed by address, dimensions,
  strides, element strides, dtype, box, and swizzle) and `cuLaunchKernelEx` CTA
  cluster launches into the native C runtime (`parakeet/backends/cuda_rt.py`),
  automatically selecting a dedicated non-cluster / non-TMA fallback kernel
  whenever odd dynamic tile grids or driver support disallow clustered TMA.
* **Automatic Hopper `wgmma` & Blackwell `tcgen05` + TMEM pipelining (`PARAKEET_CUDA_MODERN_MMA=auto`):**
  Default `"auto"` mode ([`select_cuda_matrix_unit_backend`](https://github.com/iskandr/parakeet/blob/master/parakeet/backends/kernel_lower_tiled.py))
  lowers through verified [`KernelIR`](https://github.com/iskandr/parakeet/blob/master/parakeet/backends/kernel_ir.py)
  (`kernel_verify.py`) and automatically promotes pipelined warp-specialized TMA
  with multi-slab 128B swizzled staging (`CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B`
  on `sm_100a`), hardware round-to-nearest-even TF32, overlapped `wgmma` / async
  `tcgen05` mbarrier stages, persistent 2-stage TMEM accumulator ping-pong
  (`acc_stages=2`) across multi-wave tiles, optional 2-SM `cta_group::2`
  cluster execution with verified single-CTA fallback, Lock-Free Split-K,
  vectorized fused epilogues, and monolithic CUDA Graph capture for 1-CTA
  WS-TMA and non-cluster fallback kernels on eligible Blackwell (`sm_100a`) and
  Hopper (`sm_90a`) GEMMs, falling back seamlessly to `TargetProfile`-adapted
  `mma.sync` / WMMA for non-TMA prologues, FlashAttention, and small shapes.
  Override with `PARAKEET_CUDA_MODERN_MMA=1` (force on) or `0` (force off);
  verified statically with `verify_kernel_ir`, NVRTC + `ptxas`, and numerically
  via lane-for-lane `PARAKEET_CUDA_SIMULATE=1` execution.
* **TargetProfile persistent GPU megakernel fusion (`PARAKEET_CUDA_MEGAKERNEL=auto`):**
  [`parakeet/backends/gpu_megakernel.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/backends/gpu_megakernel.py)
  and [`parakeet/backends/kernel_lower_megakernel.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/backends/kernel_lower_megakernel.py)
  plan and lower persistent multi-stage GPU megakernels directly onto verified
  [`KernelIR`](https://github.com/iskandr/parakeet/blob/master/parakeet/backends/kernel_ir.py)
  using per-architecture occupancy limits (`cuda_sm_occupancy_limits`),
  dual-bank sense-reversing global epoch barriers
  (`parakeet_grid_epoch_barrier_dual` for iterative loops), fine-grained
  producer-consumer task-DAG page counters (`MegakernelTaskTape`,
  `parakeet_page_signal`/`parakeet_page_wait`, `ResidentScratch`, `L2PinHint`),
  mandatory runtime separate-launch fallback, and static deadlock/acyclicity
  verification (`verify_kernel_ir` + `audit_megakernel_barriers`).

### Tensor Cores, `cp.async` SIMT tiling & `cublasLt` (`fp16` / `bf16` / TF32)

* **`cublasLt` dense, strided-batch & fused-bias contractions:** when
  `config.blas = True` (default), eligible affine dense and strided-batch
  contractions (including `+ bias` linear epilogues) dispatch to `cublasLt` on
  CUDA, preserving native 2-byte `float16` and `bfloat16` storage with `float32`
  accumulation, exact `CUBLAS_COMPUTE_32F` when `tensor_cores=False`, and
  `CUBLAS_COMPUTE_32F_FAST_TF32` when `tensor_cores=True`. Setting
  `par.options(blas=False)` bypasses `cublasLt` and runs Parakeet's own native
  Tensor Core or SIMT tiled kernels.
* **Native `fp16` / `bf16` Tensor Cores (`sm_80+`):** `float16` and `bfloat16`
  contractions with arbitrary fused prologues/epilogues (`tanh(A @ B + bias)`,
  `gelu(A @ B)`, `relu(A) @ B`) automatically emit inline PTX
  `ldmatrix.sync.aligned.m8n8.x4.shared.b16` +
  `mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}` with XOR-swizzled shared
  memory and 3-stage `cp.async.cg` pipelining (even with `tensor_cores=False`,
  since IEEE `fp16`/`bf16` multiply with `fp32` accumulate is exact).
* **TF32 WMMA Tensor Cores:** enable on `sm_80+` GPUs with
  `par.config.tensor_cores = True` (or `PARAKEET_TENSOR_CORES=1`). Fused FP32
  contractions and monoidal FlashAttention kernels emit inline PTX
  `mma.sync.aligned.m16n8k8` with register-direct epilogues (zero `#include <mma.h>`).
* **Generic `cp.async` SIMT tiling:** all non-MMA tiled contractions (`FP32`
  GEMM, pairwise `sqdist`, tropical `min_plus`, custom semirings) emit
  multi-stage `cp.async` software-pipelined shared memory with `8×8` register
  micro-tiling on `sm_80+`.

### CUDA Graph capture & concurrent DAG scheduling

Repeated calls with resident device buffers automatically capture and replay
CUDA Graphs (`PARAKEET_CUDA_GRAPHS=1`, enabled by default) to eliminate host
launch overhead.

If repeated calls need graph parameter updates, the runtime can time graph
replay and direct launches on the same workload. It keeps direct launches
when they are consistently faster and reuses the device scratch space in
either case. Set `PARAKEET_CUDA_GRAPHS_AUTO=0` to disable this comparison
while keeping graph capture enabled. See the
[dispatch decision](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/cuda_rt.py#L4516).

Within each captured graph segment, Parakeet performs **buffer-level RAW / WAR /
WAW hazard analysis with transitive reduction** to construct a minimal
**concurrent CUDA Graph DAG** rather than a serial launch chain: independent
kernels touching disjoint device buffers execute concurrently on the GPU while
sequential chains keep only minimal direct edges. Control-affecting scalar
parameters (such as `n_heads` or loop bounds) are hashed into the graph cache
key while non-control scalars (such as optimizer step counters) update in place
across replays. Control DAG construction with `PARAKEET_CUDA_GRAPH_DAG` (enabled
by default; set `PARAKEET_CUDA_GRAPH_DAG=0` for strictly linear graph edges).

### Target-hull checks & CI simulator

Before GPU codegen, [`par.verify_target_hull`](api.md#parakeet.verify_target_hull) checks GPU constraints (such as no
dynamic per-thread heap allocation or Metal's 28-buffer limit). Configure
fallback behavior with `config.device_fallback`: `"error"` (default on explicit
GPU backends), `"warn"` (CPU fallback + `FallbackWarning`), or `"silent"`.

??? note "CPU simulator & GPU test validation"
    In CI without NVIDIA hardware, `PARAKEET_CUDA_SIMULATE=1` compiles
    generated CUDA kernels as host C++ and executes their thread grids on CPU.
    To run the full test suite on a local CUDA GPU:

    ```bash
    PARAKEET_TEST_BACKENDS=cuda PARAKEET_DEVICE_THRESHOLD=1 pytest
    ```

*(TPUs are not currently supported.)*

---

## Device residency and data movement {#device-residency-and-data-movement}

Within one `@par.jit` call, arrays remain resident on the GPU across
consecutive kernels; temporary buffers freed before host access are never
downloaded. To avoid re-uploading inputs across repeated calls, stage arrays
once with [`par.to_device`](api.md#parakeet.to_device):

```python
x_dev = par.to_device(x, backend="cuda")
with par.options(backend="cuda"):
  y_dev = my_kernel(x_dev)
y_np = par.to_host(y_dev)
```

For PyTorch CUDA tensors, `par.jit(model)` and `@par.torch_op` borrow CUDA
device pointers zero-copy directly on PyTorch's active stream (see
[PyTorch & autograd](pytorch.md)).

**Dispatch threshold:** parallel loops dispatch to GPU when they have at least
`1,024` elements and `elements × estimated_inner_iters >= config.device_threshold`
(default `32,768`).

---

## VRAM footprint estimation & out-of-core streaming {#vram-budget-streaming}

For the full [`ExecutionEngine`](api.md#parakeet.runtime.ExecutionEngine) architecture (`direct`, `chunked_1stream`, and
`chunked_2stream` dispatch, the live VRAM pressure degradation ladder,
[`VendorLibRegistry`](api.md#parakeet.backends.vendor_libs.VendorLibRegistry) workspace accounting, and the streaming I/O boundary), see
[Execution Engine](execution-engine.md).

Estimate peak live memory (inputs plus sweep-line peak intermediate buffers)
directly on a specialization via `spec.footprint` (or via the standalone helper
[`par.estimate_memory_footprint`](api.md#parakeet.estimate_memory_footprint)):

```python
spec = my_kernel.specialize(x, y, _backend="cuda")
print(spec.footprint.format())
# FootprintReport(peak=512.00 MiB, inputs=256.00 MiB, peak_temps=256.00 MiB)
#   input        x: 128.00 MiB (134,217,728 bytes)
#   ...
```

On CUDA, **live out-of-core memory budgeting is enabled by default** via
`par.config.memory_budget = "auto"` (`PARAKEET_MEMORY_BUDGET`):

- Workloads that fit comfortably in VRAM take a **direct fast path** using
  cached footprint estimation paired with a live `cuMemGetInfo` free-memory
  check (preserving CUDA Graphs and cached device arenas without arena
  eviction or chunking overhead).
- When an operation's estimated working set exceeds 80% of live free VRAM
  (`cuMemGetInfo`), Parakeet first evicts idle cached arenas, re-queries live
  VRAM, and — if still oversized — automatically streams chunks while
  re-checking `cuMemGetInfo` between chunks so external VRAM pressure
  dynamically shrinks remaining chunks instead of OOMing mid-run.
- Set `memory_budget="off"` (or `0`) to disable automatic streaming, or pass an
  explicit ceiling such as `memory_budget="4GiB"` or `vram_budget_bytes=256 * 1024 * 1024`
  (works on both GPU and CPU):

```python
with par.options(backend="cuda", memory_budget="4GiB"):
  out = my_kernel(huge_x)
```

[Streaming an elementwise result](https://github.com/iskandr/parakeet/blob/07336d43/parakeet/transforms/memory_budget.py)
preserves its container structure. A function returning
`{"a": x + 1, "b": (x, x + 2)}` still returns a dictionary with three
array leaves when the input is processed in chunks.

When estimated peak bytes exceed the active memory budget:

1. **Automatic algebraic chunked streaming:** using proven laws from
   [`AlgebraicGraph`](ir-reference.md#parakeet.transforms.algebraic_graph.AlgebraicGraph) and `algebraic_properties`, Parakeet automatically
   strip-mines **elementwise maps**, **associative reductions** (`+`, `*`,
   `min`, `max`, `logaddexp`, bitwise), and **associative prefix scans** along
   axis 0 into chunks that fit within the budget, transferring and combining
   partial states cleanly (while refusing to slice functions whose values depend
   on the full leading extent `len(x)` or global row coordinate `arange(len(x))`).
2. **Diagnostic `MemoryError`:** if a working set is genuinely unstreamable
   within `vram_budget_bytes`, Parakeet raises an informative `MemoryError`
   listing the top offending buffers instead of failing mid-run with an opaque
   driver OOM.

---

**See also:** [Execution Engine](execution-engine.md) · [Performance & tuning](performance.md) · [PyTorch & autograd](pytorch.md) · [Configuration reference](configuration.md) · [GPU benchmarks (NVIDIA A100)](benchmark-results.md#gpu-workloads-nvidia-a100)
