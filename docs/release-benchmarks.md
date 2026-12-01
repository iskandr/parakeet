# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.12 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.12) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.282 | 456.593 | 0.674 | 1.173 |
| Parakeet (comprehension) | 30.284 | 452.057 | 0.585 | 0.948 |
| Parakeet (par.* combinators) | 32.510 | 439.556 | 0.591 | 0.842 |
| Parakeet (par.map) | 30.283 | 448.081 | 0.236 | 0.900 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 41.333 | — | 0.215 | — |
| torch.compile | 19.689 | — | 5.292 | — |
| torch.compile (broadcast) | 79.779 | — | 6.829 | — |
| JAX jit | 130.607 | — | 0.316 | — |
| JAX jit (blocked GEMM) | 24.514 | 978.510 | 1.895 | 1.256 |
| Faiss (IndexFlatL2) | 17.954 | 1,787.705 | 0.091 | 1.774 |
| PyKeOps | 42.724 | 1,209.566 | 0.148 | 6.245 |
| Numba (parallel) | — | 1,617.205 | — | 2.895 |
| SciPy (cKDTree) | — | 2,736.179 | — | 3.263 |
| scikit-learn (brute) | — | 12,627.186 | — | 12.700 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 6.466 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.145 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.477 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.160 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.404 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.210 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.419 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.216 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 101.190 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.458 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 101.216 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.453 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.130 | 1,898.249 | 1.851 | 2.435 |
| Parakeet (par.nn helpers) | 68.394 | 1,924.184 | 0.333 | 2.209 |
| Parakeet (comprehension) | 68.066 | 1,689.341 | 0.990 | 2.061 |
| Parakeet (par.* combinators) | 68.381 | 1,928.421 | 0.328 | 2.240 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 87.200 | — | 0.091 | — |
| torch.compile | 37.322 | — | 3.694 | — |
| torch.compile (broadcast) | 98.328 | — | 2.990 | — |
| JAX jit | 150.123 | — | 7.039 | — |
| JAX jit (blocked GEMM) | 48.839 | 6,471.868 | 1.606 | 6.868 |
| PyKeOps | 46.849 | 2,431.640 | 0.138 | 7.480 |
| Numba (parallel) | — | 2,480.338 | — | 4.450 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.837 | 3,116.960 | 2.285 | 3.453 |
| Parakeet (par.nn helpers) | 27.883 | 3,108.470 | 0.342 | 3.660 |
| Parakeet (par.* combinators) | 46.644 | 6,086.574 | 2.818 | 7.147 |
| CuPy | 126.190 | — | 4.793 | — |
| PyTorch SDPA | 14.035 | 258.549 | 0.060 | 0.264 |
| torch.compile | 14.160 | — | 0.108 | — |
| JAX jit | 24.829 | — | 3.686 | — |
| JAX jit (causal SDPA) | 24.961 | 2,165.746 | 0.498 | 2.197 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.421 | 19.934 | 0.417 | 0.393 |
| Parakeet (comprehension) | 13.427 | 17.386 | 0.372 | 0.394 |
| Parakeet (NumPy broadcast) | 13.416 | 18.367 | 0.269 | 0.371 |
| Parakeet (for loop) | 13.442 | 19.074 | 0.309 | 0.372 |
| CuPy | 26.332 | — | 0.865 | — |
| PyTorch (scatter_add) | 26.336 | 99.682 | 0.065 | 0.103 |
| torch.compile | 13.212 | — | 0.829 | — |
| JAX jit | 12.951 | — | 0.156 | — |
| JAX jit (segment sum) | 25.154 | 123.017 | 0.146 | 0.263 |
| Numba (parallel) | — | 31.367 | — | 3.483 |
| Numba (serial) | — | 57.847 | — | 0.477 |
| NumPy | — | 153.065 | — | 0.167 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 24.742 | 0.941 |
| Parakeet (pure BFS, multicore) | 17.447 | 1.027 |
| Parakeet (BFS->DFS, 1T) | 29.633 | 1.111 |
| Parakeet (BFS->DFS, multicore) | 16.994 | 1.136 |
| scikit-learn (HistGB) | 78.875 | 0.120 |
| LightGBM (1 tree) | 5.457 | 0.047 |
| XGBoost (hist, 1 tree) | 3.798 | 0.017 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.858 | 0.011 |
| Parakeet (pure BFS, multicore) | 8.415 | 0.010 |
| Parakeet (BFS->DFS, 1T) | 11.264 | 0.018 |
| Parakeet (BFS->DFS, multicore) | 8.490 | 0.009 |
| scikit-learn (HistGB) | 59.661 | 0.081 |
| LightGBM (1 tree) | 7.364 | 0.034 |
| XGBoost (hist, 1 tree) | 3.843 | 0.012 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.926 | 10,308.484 | 1.390 | 12.999 |
| Parakeet (par.nn helpers) | 37.974 | 10,697.493 | 0.240 | 12.284 |
| Parakeet (par.* combinators) | 87.504 | 126,793.187 | 1.502 | 127.109 |
| CuPy | 78.159 | — | 0.592 | — |
| PyTorch (cross_entropy) | 20.463 | 1,192.307 | 0.020 | 1.167 |
| torch.compile | 13.901 | — | 1.616 | — |
| JAX jit | 16.140 | — | 4.815 | — |
| JAX jit (blocked logsumexp) | 22.595 | 2,669.531 | 1.120 | 3.536 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.907 | 23.634 | 0.503 | 0.151 | 0 | 0 | — |
| Parakeet functional FP32 | 4.518 | 36.188 | 11.689 | 10.927 | 8.2e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.458 | — | 8.165 | — | 7.6e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.276 | — | 10.586 | — | 7.4e-05 | — | 112 |
| torch.compile FP32 | 2.290 | 18.330 | 12.034 | 25.569 | 7.6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.425 | — | 4.306 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 2.497 | — | 7.619 | — | 7e-05 | — | — |
| JAX jit FP32 | 1.997 | 29.546 | 35.678 | 1.567 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.518 | — | 12.000 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.448 | 28.108 | 8.854 | 0.776 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.071 | — | 4.590 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 44.551 | — | 11.057 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 11.548 | 197.195 | 0.021 | 0.440 | 0 | 0 | — |
| Parakeet functional FP32 | 25.032 | 368.712 | 19.954 | 31.111 | 2.3e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.334 | — | 15.769 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 10.139 | — | 21.269 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.365 | 156.203 | 13.499 | 20.863 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.048 | — | 10.377 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 3.941 | — | 10.251 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.326 | 259.120 | 49.984 | 1.340 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.951 | — | 16.151 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.329 | 262.760 | 14.716 | 1.365 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 3.774 | — | 6.484 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 403.453 | — | 31.426 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.313 | 1,110.991 | 0.059 | 2.047 | 0 | 0 | — |
| Parakeet functional FP32 | 108.655 | 1,643.355 | 40.815 | 56.934 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 31.540 | — | 34.479 | — | 8.1e-05 (6 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 34.872 | — | 45.403 | — | 8.2e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.222 | 931.379 | 21.317 | 38.897 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.327 | — | 18.405 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.953 | — | 0.028 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 44.549 | 1,342.484 | 45.194 | 2.985 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.435 | — | 18.734 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.191 | 1,336.479 | 16.311 | 2.801 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.279 | — | 7.691 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,834.624 | — | 58.336 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.12/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.873 | 0.694 |
| Parakeet TF32 PTX | 12.147 | 30.092 |
| Parakeet TF32 NVRTC | 9.518 | 27.369 |
| Parakeet TF32 nvcc | 9.617 | 28.171 |
| torch.compile FP32 | 8.304 | 14.375 |
| torch.compile TF32 | 4.127 | 8.247 |
| torch.compile SDPA TF32 | 4.537 | 7.881 |
| JAX jit FP32 | 12.515 | 51.666 |
| JAX jit TF32 | 6.551 | 16.613 |
| JAX tuned (QKV + SDPA) FP32 | 10.054 | 15.400 |
| JAX tuned (QKV + SDPA) TF32 | 5.385 | 6.810 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.634 | 1,575.176 | 0.407 | 3.317 |
| Parakeet (2D comprehension) | 24.944 | 1,438.372 | 0.296 | 1.719 |
| PyTorch (CUDA eager) | 305.395 | — | 0.380 | — |
| PyTorch (CUDA torch.compile) | 16.691 | — | 100.740 | — |
| JAX (CUDA jit) | 15.640 | — | 4.675 | — |
| Numba (parallel) | — | 1,056.375 | — | 1.985 |
| PyTorch (shifted stencil) | — | 16,815.686 | — | 15.907 |
| JAX (jit shifted stencil) | — | 2,230.030 | — | 3.163 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 47.120 | 858.291 | 1.837 | 1.334 |
| Parakeet (online parfor, O(N) mem) | 1,169.664 | 1,385.207 | 1.464 | 1.612 |
| PyTorch (CUDA eager) | 47.484 | — | 0.266 | — |
| PyTorch (CUDA torch.compile) | 16.656 | — | 21.799 | — |
| JAX (CUDA jit) | 11.557 | — | 3.794 | — |
| SciPy (cdist + logsumexp) | — | 24,773.180 | — | 25.171 |
| Numba (parallel online) | — | 1,255.915 | — | 3.554 |
| PyTorch (cdist + logsumexp) | — | 2,865.740 | — | 2.905 |
| JAX (jit + logsumexp) | — | 1,663.397 | — | 1.599 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.334 | 651.668 | 0.254 | 0.886 |
| Parakeet (NumPy vectorized) | 9.733 | 640.655 | 0.460 | 1.081 |
| PyTorch (CUDA eager) | 858.432 | — | 0.859 | — |
| JAX (CUDA jit) | 34.438 | — | 0.152 | — |
| NumPy (vectorized RK4) | — | 36,536.779 | — | 33.451 |
| Numba (parallel) | — | 664.429 | — | 1.310 |
| PyTorch (vectorized RK4) | — | 11,748.628 | — | 9.544 |
| JAX (jit + fori_loop) | — | 5,495.657 | — | 5.792 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 872.296 | 1,128.560 | 1.084 | 1.394 |
| Parakeet (par.value_and_grad) | 72.246 | 3,714.772 | 0.699 | 4.495 |
| Parakeet (closed-form grad) | 70.047 | 3,428.301 | 0.699 | 3.684 |
| PyTorch (CUDA autograd) | 35.438 | — | 0.093 | — |
| JAX (CUDA jit + value_and_grad) | 30.505 | — | 0.365 | — |
| NumPy (vectorized GD) | — | 2,871.529 | — | 2.576 |
| Numba (parallel) | — | 1,354.779 | — | 2.805 |
| PyTorch (autograd GD) | — | 6,976.058 | — | 6.133 |
| JAX (jit + value_and_grad) | — | 5,048.303 | — | 5.592 |
| scikit-learn (L-BFGS solver) | — | 679.819 | — | 0.701 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.135 | 21.026 | 0.296 | 0.645 |
| JAX (sorted segment sum) | 6.530 | — | 0.150 | — |
| Parakeet (comprehension) | — | 21.111 | — | 0.338 |
| Parakeet (loop, 1T) | — | 21.474 | — | 0.319 |
| SciPy (scipy.sparse CSR) | — | 57.837 | — | 0.060 |
| Numba (parallel) | — | 36.056 | — | 1.103 |
| PyTorch (sparse CSR mm) | — | 23.765 | — | 0.077 |
| JAX (jit segment_sum) | — | 160.163 | — | 0.382 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.472 | 2.004 | 0.312 | 0.274 |
| JAX (batched anti-diagonals) | 3.856 | — | 0.123 | — |
| Parakeet (loop, 1T) | — | 29.427 | — | 0.262 |
| Numba (parallel) | — | 1.999 | — | 1.192 |
| NumPy (anti-diagonal batched) | — | 1,062.423 | — | 1.104 |
| PyTorch (anti-diagonal batched) | — | 175.993 | — | 0.179 |
| JAX (vmap + lax.scan) | — | 62.089 | — | 0.411 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.196 | 3.182 | 0.357 | 0.294 |
| JAX (jit + lax.scan) | 2.920 | 39.142 | 0.122 | 0.258 |
| NumPy (batched vectorized) | — | 387.725 | — | 0.380 |
| Numba (parallel) | — | 3.413 | — | 2.007 |
| PyTorch (batched vectorized) | — | 81.790 | — | 0.092 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.605 | 21.577 | 0.320 | 2.926 |
| Parakeet (par.map) | 0.553 | — | 0.247 | — |
| Parakeet (comprehension) | 0.613 | 23.173 | 0.236 | 0.255 |
| PyTorch (torch.compile) | 0.114 | — | 2.415 | — |
| PyTorch (eager) | 0.612 | — | 0.049 | — |
| JAX (jit) | 0.244 | — | 0.151 | — |
| Parakeet (par operators) | — | 23.146 | — | 0.260 |
| Parakeet (loop, 1T) | — | 21.410 | — | 0.290 |
| NumPy (broadcast) | — | 176.204 | — | 0.240 |
| Numba (parallel) | — | 6.063 | — | 1.524 |
| Numba (1T) | — | 87.813 | — | 0.381 |
| PyTorch (CPU) | — | 51.036 | — | 0.164 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.188 | — | 0.232 | — |
| Parakeet (comprehension) | 0.190 | 4.040 | 0.242 | 0.248 |
| JAX (jit) | 3.516 | — | 0.100 | — |
| Parakeet (par operators) | — | 4.142 | — | 0.265 |
| Parakeet (loop, 1T) | — | 95.666 | — | 0.322 |
| NumPy (vectorized) | — | 1,659.853 | — | 1.862 |
| Numba (parallel) | — | 7.039 | — | 0.685 |
| Numba (1T) | — | 85.014 | — | 0.327 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.755 | — | 0.233 | — |
| Parakeet (NumPy) | 1.978 | 22.294 | 1.735 | 0.579 |
| Parakeet (comprehension) | 7.197 | 4.456 | 1.778 | 0.381 |
| PyTorch (torch.compile) | 0.430 | — | 1.085 | — |
| JAX (jit) | 0.380 | — | 1.567 | — |
| Parakeet (par operators) | — | 2.857 | — | 0.266 |
| Parakeet (loop, 1T) | — | 60.214 | — | 0.355 |
| NumPy (broadcast) | — | 1,072.098 | — | 1.109 |
| Numba (parallel) | — | 4.052 | — | 0.612 |
| PyTorch (broadcast) | — | 104.875 | — | 0.103 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.792 | 16.165 | 0.441 | 0.424 |
| Parakeet (par.parfor) | 24.182 | — | 0.282 | — |
| Parakeet (comprehension) | 0.741 | 18.904 | 0.298 | 0.349 |
| PyTorch (torch.compile) | 0.236 | — | 3.123 | — |
| JAX (jit) | 1.681 | — | 0.059 | — |
| Parakeet (par operators) | — | 9.680 | — | 0.318 |
| Parakeet (loop, 1T) | — | 60.403 | — | 0.354 |
| NumPy (slicing) | — | 27.448 | — | 0.029 |
| Numba (parallel) | — | 13.019 | — | 0.555 |
| PyTorch (conv2d) | — | 55.141 | — | 0.101 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.378 | — | 0.241 | — |
| JAX (associative_scan) | 0.659 | — | 1.431 | — |
| Parakeet (parallel scan) | — | 20.618 | — | 0.255 |
| Parakeet (SciPy lfilter) | — | 4.651 | — | 0.274 |
| Parakeet (1T) | — | 33.483 | — | 0.227 |
| SciPy (lfilter) | — | 60.036 | — | 0.062 |
| Numba (1T) | — | 19.927 | — | 0.184 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.295 | 17.288 | 0.714 | 0.554 |
| Parakeet (comprehension) | 3.301 | 15.493 | 0.644 | 0.536 |
| PyTorch (torch.compile) | 0.409 | — | 1.587 | — |
| JAX (jit) | 0.933 | — | 0.402 | — |
| Parakeet (loop, 1T) | — | 313.620 | — | 0.757 |
| NumPy (matmul + add.at) | — | 140.454 | — | 0.136 |
| Numba (parallel) | — | 13.366 | — | 3.375 |
| PyTorch (cdist + scatter) | — | 25.070 | — | 0.051 |
| scikit-learn (KMeans, 1 iter) | — | 62.145 | — | 0.118 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.957 | — | 0.432 |
| Parakeet (Myers, 1T) | — | 3.111 | — | 0.154 |
| Parakeet (naive DP, multicore) | — | 5.524 | — | 0.181 |
| edlib (C++ Myers) | — | 4.294 | — | 0.004 |
| rapidfuzz (C++ SIMD) | — | 3.166 | — | 0.003 |
| Numba (parallel) | — | 0.717 | — | 1.605 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 3.986 | — | 1.296 | — |
| PyTorch (torch.compile float32) | 0.633 | — | 2.444 | — |
| Parakeet (tiled, multicore) | — | 6.993 | — | 1.251 |
| Parakeet (tiled, 1T) | — | 22.039 | — | 0.396 |
| Parakeet (naive loop, 1T) | — | 63.855 | — | 0.199 |
| RDKit (C++ BulkTanimoto) | — | 180.108 | — | 0.180 |
| Numba (parallel) | — | 2.032 | — | 0.526 |
| SciPy (cdist jaccard) | — | 6,398.517 | — | 6.372 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.717 | 4.260 | 0.730 | 0.035 |
| Parakeet (par.map, multicore) | — | 1.542 | — | 2.587 |
| Parakeet (comprehension, multicore) | — | 1.863 | — | 2.276 |
| Parakeet (naive loop, 1T) | — | 9.393 | — | 1.375 |
| NumPy (batched SVD) | — | 18.416 | — | 0.020 |
| Biotite (batched f32) | — | 17.628 | — | 0.018 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 18.360 | — | 0.420 | — |
| PyTorch (scatter_add) | 0.756 | — | 0.027 | — |
| Parakeet (scatter, multicore) | — | 25.338 | — | 0.258 |
| Parakeet (scatter, 1T) | — | 26.000 | — | 0.184 |
| Parakeet (naive loop, 1T) | — | 21.426 | — | 0.184 |
| NumPy (6× bincount) | — | 40.326 | — | 0.047 |
| Numba (1T) | — | 21.936 | — | 0.196 |
| Numba (parallel) | — | 11.702 | — | 1.647 |
| PyTorch (scatter) | — | 24.330 | — | 0.019 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.246 | 1.651 | 0.572 | 0.254 |
| Parakeet (par.parfor) | 0.236 | 1.819 | 0.357 | 0.215 |
| Parakeet (NumPy) | 0.406 | 5.496 | 2.719 | 1.774 |
| PyTorch (torch.compile) | 0.081 | — | 1.941 | — |
| JAX (jit) | 0.201 | — | 0.382 | — |
| Parakeet (loop, 1T) | — | 7.392 | — | 0.204 |
| NumPy (broadcast) | — | 31.565 | — | 0.033 |
| Biotite (dihedral) | — | 30.487 | — | 0.031 |
| Numba (parallel) | — | 1.108 | — | 0.619 |
| PyTorch (vectorized) | — | 6.829 | — | 0.014 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.208 | — | 0.413 | — |
| Parakeet (filter_pairs) | 1.665 | — | 0.332 | — |
| PyTorch (cdist + nonzero) | 0.827 | — | 0.033 | — |
| Parakeet (cell list, multicore) | — | 1.691 | — | 0.555 |
| Parakeet (filtered comprehension) | — | 2.227 | — | 0.210 |
| Parakeet (par.filter_pairs) | — | 4.414 | — | 0.199 |
| Parakeet (loop, 1T) | — | 12.726 | — | 0.205 |
| SciPy (cKDTree.query_pairs) | — | 4.221 | — | 0.005 |
| Biotite (CellList) | — | 5.388 | — | 0.007 |
| Numba (parallel O(N^2)) | — | 3.874 | — | 0.847 |
| SciPy (cdist full matrix) | — | 96.844 | — | 0.097 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.550 | 0.245 |
| Parakeet (traceback, multicore) | 2.173 | 0.371 |
| Parakeet (traceback, 1T) | 13.887 | 0.367 |
| Biopython (C PairwiseAligner) | 10.160 | 0.012 |
| Biotite (Cython align_optimal) | 17.318 | 0.018 |
| parasail (C SIMD) | 8.354 | 0.008 |
| Numba (parallel) | 1.229 | 0.931 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.968 | 0.404 |
| Parakeet (c, 1T) | 8.003 | 0.359 |
| minimap2 (mappy, multithreaded) | 76.478 | 0.085 |
| minimap2 (mappy, 1T) | 973.840 | 1.115 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 71.541 | 0.395 |
| Parakeet (read comprehension) | 80.971 | 0.449 |
| Parakeet (rolling loop, 1T) | 283.557 | 0.535 |
| Numba (parallel rolling) | 465.068 | 2.706 |
| Biotite (KmerAlphabet) | 3,527.405 | 4.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 10.503 | 0.565 |
| Parakeet (k-mer + EM, multicore) | 105.351 | 0.494 |
| Parakeet (rolling EC + EM, 1T) | 99.541 | 0.528 |
| salmon quant (C++ CLI, multithreaded) | 1,037.000 | 1.016 |
| minimap2 (mappy, multithreaded) + EM | 2,136.177 | 2.167 |
| Numba (parallel EC + EM) | 69.908 | 3.025 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.328 | 1.205 |
| Parakeet (1T) | 21.185 | 0.021 |
| Numba (parallel, 32T) | 6.293 | 8.048 |
| isovar (openvax Python) | 9,112.368 | 9.213 |
| Python (pure reference) | 1,378.460 | 1.377 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 2.309 | 0.697 |
| Parakeet (pandas, dense keys) | 4.425 | 1.081 |
| Parakeet (SeriesGroupBy .agg) | 3.868 | 0.768 |
| Parakeet (pandas, dynamic keys) | 63.102 | 0.968 |
| Parakeet (direct pd.DataFrame) | 67.555 | 0.072 |
| pandas (eager) | 21.386 | 0.026 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 54.281 | 0.904 |
| Parakeet (direct pd.DataFrame) | 49.402 | 0.046 |
| pandas (eager) | 16.288 | 0.034 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 17.224 | 1.083 |
| Parakeet (direct pd.DataFrame) | 21.694 | 0.030 |
| pandas (eager) | 8.929 | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 3.249 | 0.378 |
| Parakeet (direct pd.DataFrame) | 8.836 | 0.010 |
| pandas (eager) | 5.504 | 0.008 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.857 | 0.614 |
| Parakeet (direct pd.Series) | 5.752 | 0.008 |
| pandas (eager) | 22.201 | 0.044 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 9.279 | 0.639 |
| Parakeet (direct pd.Series) | 12.671 | 0.014 |
| pandas (eager) | 28.931 | 0.037 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.425 | 0.531 |
| pandas (eager, object str) | 18.773 | 0.026 |
| Parakeet (direct pd.Series Arrow) | 2.869 | 0.003 |
| pandas (eager, pyarrow str) | 18.778 | 0.029 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.362 | 0.752 |
| Parakeet (direct pd.Series Float64) | 14.614 | 0.013 |
| pandas (eager) | 29.002 | 0.032 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 5.240 | 0.459 |
| Parakeet (direct pd.DataFrame) | 10.764 | 0.013 |
| pandas (eager) | 28.991 | 0.038 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.787 | 0.254 |
| Python class + NumPy (eager) | 1.891 | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.678 | 0.223 |
| Parakeet (Alphabet LUT) | 1.209 | 0.223 |
| Parakeet (loop, 1T) | 2.818 | 0.184 |
| NumPy (broadcast) | 22.748 | 0.024 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.621 | 0.824 |
| Parakeet (comprehension) | 0.582 | 0.539 |
| Parakeet (par.* combinators) | 0.845 | 0.489 |
| Parakeet (par.map) | 0.834 | 0.473 |
| Parakeet (for loop) | 0.701 | 0.472 |
| Numba (parallel) | 0.497 | 1.419 |
| Faiss (IndexFlatL2) | 0.110 | 0.009 |
| SciPy (cKDTree) | 11.692 | 0.013 |
| scikit-learn (brute) | 1.306 | 0.023 |
| PyKeOps | 0.109 | 6.237 |
| PyTorch (cdist) | 0.637 | 0.019 |
| NumPy | 15.468 | 0.026 |
| JAX jit (blocked GEMM) | 0.884 | 0.303 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.532 | 0.526 |
| Parakeet (par.nn helpers) | 1.643 | 0.421 |
| Parakeet (comprehension) | 1.270 | 0.387 |
| Parakeet (par.* combinators) | 1.629 | 0.418 |
| Parakeet (for loop) | 3.923 | 0.381 |
| Numba (parallel) | 0.830 | 2.331 |
| PyKeOps | 5.983 | 5.965 |
| SciPy (cdist) | 1.788 | 0.012 |
| PyTorch (cdist) | 0.904 | 0.053 |
| NumPy | 19.579 | 0.022 |
| JAX jit (blocked GEMM) | 2.838 | 0.180 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.128 | 0.003 |
| Parakeet (comprehension) | 1.883 | 0.002 |
| Parakeet (par.* combinators) | 1.883 | 0.002 |
| Parakeet (par.map) | 1.925 | 0.002 |
| Parakeet (for loop) | 1.886 | 0.003 |
| Numba (parallel) | 5.112 | 0.004 |
| Faiss (IndexFlatL2) | 1.473 | 0.008 |
| SciPy (cKDTree) | 18.129 | 0.025 |
| scikit-learn (brute) | 30.361 | 0.047 |
| PyKeOps | 2.532 | 0.005 |
| PyTorch (cdist) | 1.849 | 0.018 |
| NumPy | 381.326 | 0.384 |
| JAX jit (blocked GEMM) | 7.162 | 0.131 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.697 | 0.007 |
| Parakeet (par.nn helpers) | 5.064 | 0.005 |
| Parakeet (comprehension) | 4.201 | 0.005 |
| Parakeet (par.* combinators) | 5.117 | 0.005 |
| Parakeet (for loop) | 21.863 | 0.026 |
| Numba (parallel) | 8.975 | 0.008 |
| PyKeOps | 5.245 | 0.008 |
| SciPy (cdist) | 94.113 | 0.092 |
| PyTorch (cdist) | 22.340 | 0.158 |
| NumPy | 385.805 | 0.414 |
| JAX jit (blocked GEMM) | 14.110 | 0.165 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.755 | 0.392 |
| Parakeet (par.nn helpers) | 2.940 | 0.406 |
| Parakeet (par.* combinators) | 16.415 | 1.224 |
| PyTorch SDPA | 0.628 | 0.018 |
| NumPy | 6.829 | 0.039 |
| JAX jit (causal SDPA) | 4.249 | 0.187 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.904 | 0.399 |
| Parakeet (par.nn helpers) | 2.563 | 0.337 |
| Parakeet (par.* combinators) | 49.721 | 0.384 |
| PyTorch (cross_entropy) | 0.661 | 0.023 |
| NumPy | 4.320 | 0.016 |
| JAX jit (blocked logsumexp) | 5.106 | 0.291 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 1.046 | 0.387 |
| Parakeet (comprehension) | 0.828 | 0.366 |
| Parakeet (NumPy broadcast) | 0.843 | 0.404 |
| Parakeet (for loop) | 0.948 | 0.398 |
| Numba (parallel) | 0.684 | 3.894 |
| Numba (serial) | 0.448 | 0.409 |
| PyTorch (scatter_add) | 0.862 | 0.003 |
| NumPy | 0.884 | 0.001 |
| JAX jit (segment sum) | 1.057 | 0.117 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.12 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`46ab6c5eb8b1`](https://github.com/iskandr/parakeet/commit/46ab6c5eb8b1767bcae7c7f19673390094bb94eb).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-NEPFllVsxRTgeOPoZLGkeQ) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-pEUEJr5zDiMl6C61c4FTsa) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-T1x0rciQH22mOVgMuBOS7I) · [index_networks](https://modal.com/apps/iskandr/main/ap-kv5uQkImABpJN8VE07vRAP) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-cpK5Iq2JEWw6Mg9SGawv9a) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-VZToJMpdWskFtRrCNPBF5z) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-MFk9rp2aRk3WANUY6p3IHs) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-BBGMD1bbN7pI6nAlbwIZcf) · [torch_interop](https://modal.com/apps/iskandr/main/ap-CnmX8WqK8yOvprlXRNKDJr) · [nanogpt](https://modal.com/apps/iskandr/main/ap-u46OkZGLJwp03KbfDgiHXy) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-0mBbjg6gUQbmaCGqqIddTG)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-8N0eM9IaiS9CXEARK2CWsX) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-gIxQYeFkQceu2fiREO8dJX) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-1BSHewMdhpZDuwUcrV2OJe) · [index_networks](https://modal.com/apps/iskandr/main/ap-OV7MQm318339c0EYOyMLeN) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-Ix9T9qNi4K1vG03Cct5mTl) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-neQb3JNY92rTEuMR7KPkDk) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-mdcKAyVpXzYHn5SP6y7SvO) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-FgmOzzOB5lZDnbN3Rd0QiF) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-F6RqZcvKWFboPbxGXergOu) · [torch_interop](https://modal.com/apps/iskandr/main/ap-IDuqbV08E1w4vNtIPsRQ7c) · [nanogpt](https://modal.com/apps/iskandr/main/ap-V4iv6kkE5xF9kIaHYjMtrB) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-BB7puzvipc7panFC2t58WN)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.12/benchmarks)

Run the registered suites on the indicated hardware with the following commands.

```bash
python -m benchmarks --device cuda --benchmarks all --scale suite --clean-cache --out-dir results/a100
python -m benchmarks --device cpu --threads 32 --benchmarks all --scale suite --clean-cache --out-dir results/cpu32
python -m benchmarks.gpu_pairwise_fold --output results/a100/pairwise.json
python -m benchmarks.release_comparison cpu results/cpu32/shape_reuse.json --scale release --all-tasks --threads 32 --repeats 11
```

Regenerate the figures and timing tables from the committed bundles with `python -m tools.render_release_benchmarks`.

## 17. Distributive index-network planning

These runs compare the same source program with planning enabled and disabled, alongside explicitly factored JAX programs. The Boolean workload tests whether any two-edge path reaches a terminal node. The integer workload minimizes the largest edge or terminal cost along such a path.

The chain selects four matrix-vector products. The planner minimizes scalar iterations and then the largest temporary. The measured wall time also includes memory access, parallel scheduling and launch overhead.

<!-- measurements index_networks -->

### Four matrix factors and one vector (width 1,024)

![Four matrix factors and one vector (width 1,024)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.197 | 0.540 | 0.617 | 0.513 |
| Parakeet (source order) | 213.730 | 20.124 | 1.045 | 0.221 |
| JAX jit (factored) | 0.208 | 0.609 | 0.192 | 0.207 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.180 | 0.625 | 0.428 | 0.197 |
| Parakeet (source order) | 0.798 | 0.378 | 0.301 | 0.179 |
| JAX jit (factored) | 0.167 | 0.183 | 0.134 | 0.086 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.145 | 0.497 | 0.437 | 0.214 |
| Parakeet (source order) | 1.022 | 0.871 | 0.334 | 0.205 |
| JAX jit (factored) | 0.193 | 0.432 | 0.112 | 0.073 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.506 | 3.429 | 0.865 | 0.680 |
| JAX jit (sorted segment reductions) | 0.627 | 5.529 | 0.482 | 0.496 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.696 | 1.388 | 0.457 | 0.533 |
| JAX jit (rolling hyperplanes) | 3.199 | 3.466 | 0.237 | 0.404 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.801 | 1.330 | 0.401 | 0.519 |
| Parakeet (Arrow input) | 3.879 | 11.418 | 0.275 | 0.224 |
| pandas Categorical | — | 0.060 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.215 | 1.283 | 0.227 | 0.172 |
| JAX jit (static dictionary) | 0.225 | 0.418 | 0.095 | 0.102 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.312 | 1.222 | 0.381 | 0.489 |
| JAX jit (packed gather) | 0.271 | 0.739 | 0.138 | 0.133 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.369 | 14.286 | 0.003 | 0.559 |
| PyTorch eager | 0.208 | 2.119 | 0.001 | 0.004 |
| torch.compile | 0.211 | 0.479 | 0.989 | 2.302 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.620 | 1.398 | 1.430 | 0.535 |
| PyTorch eager | 0.048 | 0.350 | 0.109 | 0.038 |
| torch.compile | 0.057 | 0.466 | 3.511 | 17.026 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.647 | 2.332 | 3.275 | 0.778 |
| xarray with CuPy | 0.610 | — | 0.634 | — |
| xarray with NumPy | — | 3.442 | — | 0.007 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

<!-- end measurements -->
