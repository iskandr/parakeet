# Performance and tuning

!!! tip "Cross-library benchmarks"
    For head-to-head comparisons against PyTorch, `torch.compile`, JAX, Numba,
    CuPy, Faiss, PyKeOps, XGBoost, LightGBM, RDKit, Biopython, `parasail`,
    `rapidfuzz`, and `edlib`, see the [release benchmarks](release-benchmarks.md).
    Earlier hardware baselines live in the [benchmark archive](benchmarks-archive.md).

## Where Parakeet excels vs. where to watch out

| Parakeet excels at | Where overhead can dominate |
|---|---|
| Multi-step array expressions (eliminates temporaries, single pass over DRAM) | Tiny inputs (~10–100 elements), where native call marshalling outweighs work |
| Pairwise search, attention, Cut Cross-Entropy, RBF (`O(N²)` buffers tiled away) | Unpinned GPU calls that copy host NumPy arrays on every invocation (use [`par.to_device`](api.md#parakeet.to_device) or zero-copy PyTorch CUDA tensors) |
| Custom loops, stencils, DP wavefronts, bit-parallel bio & tabular pipelines | Single-threaded scalar transcendentals (`np.exp`, `np.tanh`: NumPy uses SIMD; Parakeet wins once multi-core or fusion kicks in) |
| Deep homogeneous models (repeated blocks outline into [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) for `O(1)` compile time) | Unfused Python loops calling `@par.jit` per iteration instead of putting the loop inside `@par.jit` |

## First call and reuse

Measure the first call to a fresh specialization and the median of repeated
calls separately. Synchronize the GPU before ending each measurement.
The first call includes compilation, any deferred CUDA work and execution.
Adding [specialization time](api.md#parakeet.Specialization) again would
count some of that time twice.

[`par.measure_compilation`](api.md#parakeet.measure_compilation) records
the following fields for the calls in a block. The benchmark harness stores
the first call's measurements under `first_call_compilation`.

| Field | What it measures |
|---|---|
| `total_compile_ms` | Time from the start of specialization through the backend build. |
| `deferred_cuda_ms` | Additional time preparing CUDA kernels, including cache lookup, compilation and loading. |
| `combined_compile_ms` | Wall time covered by either phase, counting overlapping work once. |
| `specializations` | Number of new specializations built. |
| `cuda_preparations` | Number of calls to prepare device code. A single call can prepare many kernels in parallel. |
| `cuda_kernel_cache_hits` | Lookups that reuse an already loaded CUDA function. |
| `cuda_binary_cache_hits` and `cuda_binary_cache_misses` | Successful and unsuccessful lookups in Parakeet’s on-disk CUDA binary cache. |
| `core_op_compile_count`, `core_op_cache_hits`, `core_op_cache_misses` | Tier-1 `@core_op` builds and persistent `core/` cache lookups. |
| `spec_disk_cache_hits`, `spec_disk_cache_misses`, `spec_disk_cache_load_ms` | Frontend `@par.jit` specialization disk-cache hits, misses, and reload latency (`512 MiB` bounded LRU under `PARAKEET_CACHE_DIR/user/spec_cache/`). |

For example, 250 ms of specialization followed by 100 ms of CUDA preparation
accounts for 350 ms of a 400 ms first call. The remaining 50 ms includes
execution and other overhead. A disk cache hit can still require loading
the binary. A prepared kernel can run again without a cache lookup.
Measurements cover the current context and the time spent waiting for its
compiler workers. Independent calls on unrelated threads are excluded.

In the [v1.53.36 comparison](https://github.com/iskandr/parakeet/pull/603),
A100 index alignment took 375.5 ms longer on its first call than in v1.53.35.
Each later call saved 16.70 ms, so the extra latency paid back after
`ceil(375.5 / 16.70) = 23` warm calls. With BLAS disabled, the first call
cost an extra 432 ms and each later call saved 17.21 ms, giving 26 warm calls.
Apply the calculation separately whenever a new dtype, rank or other
specialization requires a fresh compilation.

## Choosing a logistic regression implementation

For [50 steps of L2-regularized logistic regression](release-benchmarks.md#l2-regularized-logistic-regression)
(250,000 rows × 256 features in v1.54.2; calibrated to 100,000 × 128 in v1.55.0),
the [fused CUDA implementation](backends.md#cooperative-slice-reductions)
computes each row's score and gradient together. The closed-form
implementation uses separate matrix operations.

In the [v1.54.2 paired A100 runs](https://github.com/iskandr/parakeet/releases/tag/v1.54.2),
the first fused fit took 1.046 s, compared with 0.729 s for the closed-form
fit. Each additional fit using the same specialization took 30.4 ms versus
81.6 ms. At those medians, the closed-form implementation finishes sooner
for up to seven fits. The fused version saves time from the eighth fit
onward. The paired runs alternated versions on a single A100. The release
table reports the independent full-suite run.

## Profiling a nanoGPT step on CUDA

Run the [GPU profiler](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/nanogpt_profile.py#L100)
from a checkout with CUDA builds of JAX, PyTorch and CuPy. PyTorch records
a separate step with CUPTI, which requires GPU profiling access.

```sh
python -m benchmarks.nanogpt_profile --out-dir /tmp/nano --precision fp32
python -m benchmarks.nanogpt_profile --out-dir /tmp/nano --precision tf32
```

Use a fresh output directory for each repeat of the same precision.
Each run compares JAX with Parakeet using default settings and with BLAS
disabled. Each implementation starts in a new process with fresh caches
and the same weights and batch. The comparison checks first-step gradients
and Adam updates. Open the trace files in Perfetto to inspect the streams.
The warm median excludes the traced step. Kernel durations on concurrent
streams overlap, so use the busy time in `comparison.json` to measure their
combined device time.

## CPU microbenchmarks

The v2.3.0 CPU run uses float64 inputs. Native backends report the best of
five warmed calls. The NumPy column reports the best of two calls.
[Benchmark source](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/run.py).

<!-- CPU microbenchmarks -->

| Workload | NumPy (ms) | 1 core (ms) | 32 cores (ms) | Numba (ms) | PyTorch (ms) | JAX (ms) |
|---|---:|---:|---:|---:|---:|---:|
| tanh_rescale | 17.11 | 11.52 | 0.76 | 2.10 | 44.15 | 2.42 |
| euclidean_norm | 11.96 | 4.51 | 0.59 | 0.52 | 5.19 | 0.45 |
| arc_distance | 245.29 | 308.94 | 10.13 | 9.31 | 307.92 | 11.16 |
| rosenbrock_derivative | 43.98 | 4.34 | 0.49 | 4.12 | 21.47 | 0.76 |
| harris | 84.31 | 4.45 | 0.49 | 1.80 | 13.05 | 4.00 |
| diffuse (20 steps) | 90.88 | 30.81 | 1.13 | 162.65 | 4.12 | 16.50 |
| allpairs_distances | 345.20 | 13.40 | 0.76 | 1.94 | 52.66 | 0.65 |
| convolution_3x3 | 81.54 | 7.50 | 0.73 | 2.13 | 35.92 | 9.61 |
| julia set | 733.91 | 64.70 | 2.29 | 4.66 | 76.92 | 64.61 |
| matmult 300x300 | 0.14 | 0.14 | 0.14 | 0.11 | 5.99 | 1.17 |
| sum_loop | — | 2.19 | 0.34 | 5.08 | 0.03 | 0.19 |
| growcut 64x64 | — | 3.14 | 0.13 | 0.06 | — | — |

<!-- end CPU microbenchmarks -->

## Compute-bound and transfer-bound GPU workloads

These float32 workloads compare the same Python source on an A100 and a
separate 32-core CPU worker alongside Numba on CPU and device-agnostic
PyTorch and JAX on both backends. The GPU, multicore, and comparator columns
report the best of two warmed calls. NumPy and single-core C use one timed
call. A100 timings include transfers for host-array arguments.
[Benchmark source](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/gpu_showcase.py).

<!-- GPU showcase -->

| Kernel and size | NumPy (ms) | 1 core (ms) | 32 cores (ms) | Numba 32c (ms) | PyTorch 32c (ms) | JAX 32c (ms) | A100 (ms) | PyTorch A100 (ms) | JAX A100 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Black-Scholes · 20,000,000 options | 367.05 | 169.10 | 11.45 | 38.15 | 370.43 | 131.93 | 67.78 | 115.96 | 97.70 |
| Julia set · 4096 x 4096 | — | 1,109.64 | 37.53 | 83.71 | 12,834.66 | 1,567.11 | 27.94 | 447.71 | 166.39 |
| n-body forces · 16,384 bodies | — | 283.48 | 9.85 | 27.73 | 2,182.92 | 5,932.22 | 5.07 | 32.60 | 7.27 |
| k-means assignment · 2,000,000 x 256 x 16 | 1,709.82 | 2,338.70 | 68.06 | 154.50 | 518.68 | 294.52 | 67.83 | 39.63 | 41.25 |
| heat equation · 2048², 200 steps | 3,688.91 | 528.92 | 21.59 | 14.15 | 177.25 | 477.45 | 32.40 | 64.77 | 49.09 |

<!-- end GPU showcase -->

## Cache and register tiling {#tiling}

Any 2D+ map wrapping a reduction (`a @ b`, `allpairs`, `einsum`, tropical
products) sweeps through the second operand on every row if run naively,
thrashing L1/L2 cache. Parakeet tiles the inner dimension to fit
`config.tile_bytes` (default half of per-core L2) and jams `2×4` register
micro-tiles on CPU (and shared-memory + matrix-unit tiles on GPU).

For a 1,024 × 1,024 float64 matrix product, the 32-core release worker measured the best of five warmed calls. Parakeet used `blas=False` for both schedules.

<!-- CPU tiling -->

| Schedule | 1 core (ms) | 32-core worker (ms) |
|---|---:|---:|
| Untiled | 302.62 | 16.86 |
| Tiled | 95.75 | 4.11 |
| NumPy BLAS | — | 1.53 |

<!-- end CPU tiling -->

Disable tiling with `@par.jit(tiling=False)` or `par.config.tiling = False`. On
CPU, standalone float `a @ b` calls NumPy's BLAS by default (`config.blas = True`).

---

## Tuning checklist

* **Keep GPU arrays resident:** stage repeated inputs with
  [`par.to_device`](backends.md#device-residency-and-data-movement) (or pass
  PyTorch CUDA tensors directly to `par.jit(model)` / `@par.torch_op`).
  Resident calls automatically capture and replay **Concurrent CUDA Graph DAGs**.
* **Leverage repeated-block outlining for deep models:** stacked homogeneous
  layers (such as `L`-layer Transformers or ResNets) outline automatically into
  shared [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) sub-functions before optimization, keeping middle-end passes,
  lowering, and native C/CUDA compile times **$O(1)$ in model depth `L`**.
* **Enable Tensor Cores & half precision on NVIDIA `sm_80+`:** set
  `par.config.tensor_cores = True` (or `PARAKEET_TENSOR_CORES=1`) for TF32 WMMA
  fused contractions, and pass `float16`/`bfloat16` inputs to engage `cublasLt`
  with float32 accumulation.
* **Set a VRAM budget for out-of-core workloads:** configure
  `par.config.vram_budget_bytes` to automatically stream large maps, associative
  reductions, and scans in bounded chunks (see
  [VRAM footprint & streaming](backends.md#vram-budget-streaming)).
* **Keep arrays C-contiguous:** specializations track contiguity; unit-stride
  arrays vectorize cleanly on CPU and coalesce on GPU.
* **Compile the outer workflow:** put helper calls and training steps inside a
  single `@par.jit` function so fusion, algebraic rewrites, and CUDA Graph
  capture span the whole step.
* **Drop runtime checks once verified:** `@par.jit(bounds_check=False)` removes
  bounds checks in tight loops; `par.config.fast_math = True` enables
  `-ffast-math` when exact IEEE rounding is not required.

## Inspecting performance & memory footprint

```python
import parakeet as par

# 1. Inspect hardware profile used by the tile & schedule planner
print(par.target_profile())

# 2. Estimate peak live input + intermediate buffer bytes & inspect inferred algebra
spec = my_fn.specialize(x, y, _backend="cuda")
print(spec.footprint.format())
print(spec.algebra)

# 3. Verify which algebraic rewrites & monoidal tiles triggered
print(par.show_rewrite(my_fn, x, y).summary())

# 4. Inspect lowered loops and generated CUDA/Metal kernels
print(spec.ir)
print(spec.kernels)
```
