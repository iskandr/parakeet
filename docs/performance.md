# Performance and tuning

!!! tip "Cross-library benchmarks"
    For head-to-head comparisons against PyTorch, `torch.compile`, JAX, Numba,
    CuPy, Faiss, PyKeOps, XGBoost, LightGBM, RDKit, Biopython, `parasail`,
    `rapidfuzz`, and `edlib`, see the [v1.30.1 A100 and 32-core CPU results](release-benchmarks.md).
    Results from earlier hardware are in the [benchmark archive](benchmarks-archive.md).

## Where Parakeet wins vs. where it doesn't

| Parakeet excels at | Specialist libraries still lead on |
|---|---|
| Multi-step array expressions (eliminates temporaries, single pass over RAM) | Large standalone GPU GEMMs (use cuBLAS; on CPU, Parakeet already calls NumPy's BLAS) |
| Pairwise kernels, attention, cross-entropy, 1-NN (`O(N²)` buffers tiled away) | Single-threaded transcendentals (`np.tanh`, `np.exp`: NumPy uses SIMD; Parakeet wins once multi-core kicks in) |
| Algorithms that would otherwise need a Python loop (stencils, Julia set, DP, bit-parallel bio kernels) | Tiny inputs (~10–100 elements), where native call marshalling outweighs work |
| Multi-core CPU scaling & GIL-free concurrency | Memory-bound GPU loops that copy host arrays back and forth on every call (use `par.to_device`) |

## CPU microbenchmarks

The v1.30.1 CPU run uses float64 inputs. Native backends report the best of
five warmed calls. The NumPy column reports the best of two calls.
[Benchmark source](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/run.py).

<!-- CPU microbenchmarks -->

| Workload | NumPy (ms) | 1 core (ms) | 32 cores (ms) |
|---|---:|---:|---:|
| tanh_rescale | 65.74 | 53.90 | 4.56 |
| euclidean_norm | 6.98 | 1.73 | 1.71 |
| arc_distance | 319.51 | 310.46 | 12.43 |
| rosenbrock_derivative | 48.16 | 16.04 | 1.99 |
| harris | 85.69 | 7.93 | 2.07 |
| diffuse (20 steps) | 73.03 | 34.15 | 24.93 |
| allpairs_distances | 316.51 | 12.86 | 1.65 |
| convolution_3x3 | 50.65 | 22.42 | 2.41 |
| julia set | 429.27 | 59.77 | 2.92 |
| matmult 300x300 | 0.52 | 0.53 | 0.64 |
| sum_loop | — | 1.44 | 1.34 |
| growcut 64x64 | — | 4.61 | 0.72 |

<!-- end CPU microbenchmarks -->

## Compute-bound and transfer-bound GPU workloads

These float32 workloads compare the same Python source on an A100 and a
separate 32-core CPU worker. The GPU and multicore columns report the best
of two warmed calls. NumPy and single-core C use one timed call. A100 timings
include transfers for host-array arguments.
[Benchmark source](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/gpu_showcase.py).

<!-- GPU showcase -->

| Kernel and size | NumPy (ms) | 1 core (ms) | 32 cores (ms) | A100 (ms) |
|---|---:|---:|---:|---:|
| Black-Scholes · 20,000,000 options | 508.71 | 1,138.44 | 42.22 | 50.60 |
| Julia set · 4096 x 4096 | — | 1,007.68 | 43.69 | 35.15 |
| n-body forces · 16,384 bodies | — | 1,001.16 | 32.67 | 5.65 |
| k-means assignment · 2,000,000 x 256 x 16 | 1,119.01 | 5,217.03 | 206.07 | 46.07 |
| heat equation · 2048², 200 steps | 4,894.82 | 1,542.75 | 651.66 | 51.03 |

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
| Untiled | 264.52 | 13.65 |
| Tiled | 106.50 | 6.41 |
| NumPy BLAS | — | 7.06 |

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
