# Performance and tuning

!!! tip "Cross-library benchmarks"
    For head-to-head comparisons against PyTorch, `torch.compile`, JAX, Numba,
    CuPy, Faiss, PyKeOps, XGBoost, LightGBM, RDKit, Biopython, `parasail`,
    `rapidfuzz`, and `edlib`, see the [v1.28.7 A100 and 32-core CPU results](release-benchmarks.md).
    Results from earlier hardware are in the [benchmark archive](benchmarks-archive.md).

## Where Parakeet wins vs. where it doesn't

| Parakeet excels at | Specialist libraries still lead on |
|---|---|
| Multi-step array expressions (eliminates temporaries, single pass over RAM) | Large standalone GPU GEMMs (use cuBLAS; on CPU, Parakeet already calls NumPy's BLAS) |
| Pairwise kernels, attention, cross-entropy, 1-NN (`O(N²)` buffers tiled away) | Single-threaded transcendentals (`np.tanh`, `np.exp`: NumPy uses SIMD; Parakeet wins once multi-core kicks in) |
| Algorithms that would otherwise need a Python loop (stencils, Julia set, DP, bit-parallel bio kernels) | Tiny inputs (~10–100 elements), where native call marshalling outweighs work |
| Multi-core CPU scaling & GIL-free concurrency | Memory-bound GPU loops that copy host arrays back and forth on every call (use `par.to_device`) |

## CPU microbenchmarks

The v1.28.7 CPU run uses float64 inputs. Native backends report the best of
five warmed calls. The NumPy column reports the best of two calls.
[Benchmark source](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/run.py).

<!-- CPU microbenchmarks -->

| Workload | NumPy (ms) | 1 core (ms) | 32 cores (ms) |
|---|---:|---:|---:|
| tanh_rescale | 16.49 | 43.77 | 3.69 |
| euclidean_norm | 6.18 | 1.57 | 1.26 |
| arc_distance | 238.82 | 266.19 | 12.23 |
| rosenbrock_derivative | 33.25 | 17.15 | 1.49 |
| harris | 72.74 | 6.87 | 1.86 |
| diffuse (20 steps) | 74.64 | 27.36 | 16.04 |
| allpairs_distances | 288.70 | 11.61 | 0.99 |
| convolution_3x3 | 51.05 | 17.61 | 1.76 |
| julia set | 390.68 | 51.11 | 2.32 |
| matmult 300x300 | 0.33 | 0.30 | 0.27 |
| sum_loop | — | 0.55 | 0.72 |
| growcut 64x64 | — | 4.53 | 0.49 |

<!-- end CPU microbenchmarks -->

## Compute-bound and transfer-bound GPU workloads

These float32 workloads compare the same Python source on an A100 and a
separate 32-core CPU worker. The GPU and multicore columns report the best
of two warmed calls. NumPy and single-core C use one timed call. A100 timings
include transfers for host-array arguments.
[Benchmark source](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/gpu_showcase.py).

<!-- GPU showcase -->

| Kernel and size | NumPy (ms) | 1 core (ms) | 32 cores (ms) | A100 (ms) |
|---|---:|---:|---:|---:|
| Black-Scholes · 20,000,000 options | 346.07 | 1,072.14 | 42.79 | 34.72 |
| Julia set · 4096 x 4096 | — | 926.25 | 38.90 | 26.95 |
| n-body forces · 16,384 bodies | — | 811.09 | 28.15 | 6.68 |
| k-means assignment · 2,000,000 x 256 x 16 | 1,119.07 | 5,575.98 | 146.41 | 45.51 |
| heat equation · 2048², 200 steps | 4,401.16 | 1,325.56 | 341.55 | 52.07 |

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
| Untiled | 126.37 | 7.62 |
| Tiled | 94.88 | 5.01 |
| NumPy BLAS | — | 3.02 |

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
