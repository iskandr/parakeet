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
| Pairwise search, attention, Cut Cross-Entropy, RBF (`O(N²)` buffers tiled away) | Unpinned GPU calls that copy host NumPy arrays on every invocation (use `par.to_device` or zero-copy PyTorch CUDA tensors) |
| Custom loops, stencils, DP wavefronts, bit-parallel bio & tabular pipelines | Single-threaded scalar transcendentals (`np.exp`, `np.tanh`: NumPy uses SIMD; Parakeet wins once multi-core or fusion kicks in) |
| Deep homogeneous models (repeated blocks outline into `CallSub` for `O(1)` compile time) | Unfused Python loops calling `@par.jit` per iteration instead of putting the loop inside `@par.jit` |

## CPU microbenchmarks

The v1.42.0 CPU run uses float64 inputs. Native backends report the best of
five warmed calls. The NumPy column reports the best of two calls.
[Benchmark source](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/run.py).

<!-- CPU microbenchmarks -->

| Workload | NumPy (ms) | 1 core (ms) | 32 cores (ms) |
|---|---:|---:|---:|
| tanh_rescale | 64.76 | 54.62 | 4.23 |
| euclidean_norm | 5.63 | 1.64 | 1.48 |
| arc_distance | 322.17 | 372.90 | 12.65 |
| rosenbrock_derivative | 30.00 | 10.15 | 2.64 |
| harris | 65.74 | 6.96 | 2.43 |
| diffuse (20 steps) | 63.12 | 52.96 | 28.49 |
| allpairs_distances | 233.31 | 11.27 | 1.23 |
| convolution_3x3 | 34.58 | 19.37 | 3.63 |
| julia set | 397.72 | 59.26 | 2.62 |
| matmult 300x300 | 0.50 | 0.52 | 0.49 |
| sum_loop | — | 1.10 | 0.77 |
| growcut 64x64 | — | 4.36 | 0.68 |

<!-- end CPU microbenchmarks -->

## Compute-bound and transfer-bound GPU workloads

These float32 workloads compare the same Python source on an A100 and a
separate 32-core CPU worker. The GPU and multicore columns report the best
of two warmed calls. NumPy and single-core C use one timed call. A100 timings
include transfers for host-array arguments.
[Benchmark source](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/gpu_showcase.py).

<!-- GPU showcase -->

| Kernel and size | NumPy (ms) | 1 core (ms) | 32 cores (ms) | A100 (ms) |
|---|---:|---:|---:|---:|
| Black-Scholes · 20,000,000 options | 407.75 | 1,248.20 | 45.34 | 39.69 |
| Julia set · 4096 x 4096 | — | 996.95 | 41.03 | 30.34 |
| n-body forces · 16,384 bodies | — | 285.24 | 15.03 | 3.83 |
| k-means assignment · 2,000,000 x 256 x 16 | 987.60 | 2,630.12 | 89.00 | 43.86 |
| heat equation · 2048², 200 steps | 2,216.37 | 2,399.20 | 817.77 | 51.01 |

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
| Untiled | 266.63 | 12.40 |
| Tiled | 120.18 | 5.97 |
| NumPy BLAS | — | 5.35 |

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
  shared `CallSub` sub-functions before optimization, keeping middle-end passes,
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
