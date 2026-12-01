# Performance and tuning

!!! tip "Cross-library benchmarks"
    For head-to-head comparisons against PyTorch, `torch.compile`, JAX, Numba,
    CuPy, Faiss, PyKeOps, XGBoost, LightGBM, RDKit, Biopython, `parasail`,
    `rapidfuzz`, and `edlib`, see the [v1.28.13 A100 and 32-core CPU results](release-benchmarks.md).
    Results from earlier hardware are in the [benchmark archive](benchmarks-archive.md).

## Where Parakeet wins vs. where it doesn't

| Parakeet excels at | Specialist libraries still lead on |
|---|---|
| Multi-step array expressions (eliminates temporaries, single pass over RAM) | Large standalone GPU GEMMs (use cuBLAS; on CPU, Parakeet already calls NumPy's BLAS) |
| Pairwise kernels, attention, cross-entropy, 1-NN (`O(N²)` buffers tiled away) | Single-threaded transcendentals (`np.tanh`, `np.exp`: NumPy uses SIMD; Parakeet wins once multi-core kicks in) |
| Algorithms that would otherwise need a Python loop (stencils, Julia set, DP, bit-parallel bio kernels) | Tiny inputs (~10–100 elements), where native call marshalling outweighs work |
| Multi-core CPU scaling & GIL-free concurrency | Memory-bound GPU loops that copy host arrays back and forth on every call (use `par.to_device`) |

## CPU microbenchmarks

The v1.28.13 CPU run uses float64 inputs. Native backends report the best of
five warmed calls. The NumPy column reports the best of two calls.
[Benchmark source](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/run.py).

<!-- CPU microbenchmarks -->

| Workload | NumPy (ms) | 1 core (ms) | 32 cores (ms) |
|---|---:|---:|---:|
| tanh_rescale | 78.70 | 55.66 | 4.95 |
| euclidean_norm | 18.21 | 2.16 | 1.93 |
| arc_distance | 354.08 | 336.33 | 14.99 |
| rosenbrock_derivative | 42.21 | 17.28 | 1.65 |
| harris | 90.40 | 8.45 | 2.20 |
| diffuse (20 steps) | 79.81 | 35.50 | 29.19 |
| allpairs_distances | 351.62 | 13.22 | 1.64 |
| convolution_3x3 | 77.80 | 23.88 | 2.53 |
| julia set | 485.05 | 62.91 | 2.94 |
| matmult 300x300 | 0.38 | 0.52 | 0.58 |
| sum_loop | — | 1.84 | 1.32 |
| growcut 64x64 | — | 4.93 | 0.85 |

<!-- end CPU microbenchmarks -->

## Compute-bound and transfer-bound GPU workloads

These float32 workloads compare the same Python source on an A100 and a
separate 32-core CPU worker. The GPU and multicore columns report the best
of two warmed calls. NumPy and single-core C use one timed call. A100 timings
include transfers for host-array arguments.
[Benchmark source](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/gpu_showcase.py).

<!-- GPU showcase -->

| Kernel and size | NumPy (ms) | 1 core (ms) | 32 cores (ms) | A100 (ms) |
|---|---:|---:|---:|---:|
| Black-Scholes · 20,000,000 options | 548.65 | 1,151.54 | 46.86 | 49.37 |
| Julia set · 4096 x 4096 | — | 1,004.37 | 45.03 | 37.00 |
| n-body forces · 16,384 bodies | — | 1,018.41 | 31.57 | 5.53 |
| k-means assignment · 2,000,000 x 256 x 16 | 1,165.71 | 5,214.23 | 221.13 | 44.85 |
| heat equation · 2048², 200 steps | 5,161.05 | 1,618.93 | 1,003.01 | 50.87 |

<!-- end GPU showcase -->

## Cache and register tiling {#tiling}

Any 2D+ map wrapping a reduction (`a @ b`, `allpairs`, `einsum`, tropical
products) sweeps through the second operand on every row if run naively,
thrashing L1/L2 cache. Parakeet automatically tiles the inner dimension to fit
`config.tile_bytes` (default half of per-core L2) and jams `2×4` register
micro-tiles on CPU (and shared-memory + matrix-unit tiles on GPU).

For a 1,024 × 1,024 float64 matrix product, the 32-core release worker measured the best of five warmed calls. Parakeet used `blas=False` for both schedules.

<!-- CPU tiling -->

| Schedule | 1 core (ms) | 32-core worker (ms) |
|---|---:|---:|
| Untiled | 276.97 | 16.44 |
| Tiled | 111.71 | 7.59 |
| NumPy BLAS | — | 7.80 |

<!-- end CPU tiling -->

Disable tiling with `@par.jit(tiling=False)` or `par.config.tiling = False`. On
CPU, standalone float `a @ b` calls NumPy's BLAS directly by default
(`config.blas = True`).

## Practical tuning checklist

* **Keep arrays contiguous:** [specializations](internals.md#1-specialization)
  track C-contiguity; unit-stride arrays vectorize cleanly on CPU and coalesce
  on GPU.
* **Keep GPU arrays resident:** wrap repeated GPU inputs with
  [`par.to_device`](backends.md#device-residency-and-data-movement) so you do
  not pay host-to-device transfers on every call.
* **Use `float32` on Apple Metal:** Metal has no hardware `float64` and falls
  back to CPU for double-precision loops.
* **Enable Tensor Cores on NVIDIA `sm_80+`:** set `par.config.tensor_cores = True`
  (or `PARAKEET_TENSOR_CORES=1`) for TF32 WMMA matmuls and training steps.
* **Prefer expressions / operators over raw `for` loops:** NumPy expressions,
  comprehensions, [`par.map`](operators.md#map),
  [`par.fold`](operators.md#fold), and
  [`par.scatter_add`](operators.md#scatter_add) parallelize automatically;
  arbitrary sequential `for` loops do not (except recognized
  [chunkwise affine/bilinear recurrences](algebra.md#chunkwise-state-space-duality)
  and canonical `out[idx[i]] += v` [scatter accumulations](primitives.md#scatter)).
* **Inline across helpers:** put the outer workflow inside one `@par.jit`
  function so fusion crosses helper boundaries automatically.
* **Drop checks when verified:** `@par.jit(bounds_check=False)` eliminates
  bounds checks in tight indexed loops; `par.config.fast_math = True` enables
  `-ffast-math` when exact IEEE rounding is not required.
