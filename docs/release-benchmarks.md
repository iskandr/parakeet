# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.10 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.10) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.324 | 428.227 | 0.820 | 1.170 |
| Parakeet (comprehension) | 30.278 | 446.638 | 0.687 | 0.841 |
| Parakeet (par.* combinators) | 32.507 | 454.256 | 0.673 | 0.826 |
| Parakeet (par.map) | 30.300 | 444.562 | 0.294 | 0.866 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.215 | — | 0.293 | — |
| torch.compile | 19.354 | — | 7.844 | — |
| torch.compile (broadcast) | 79.831 | — | 7.189 | — |
| JAX jit | 130.308 | — | 0.372 | — |
| JAX jit (blocked GEMM) | 25.011 | 861.044 | 2.340 | 1.350 |
| Faiss (IndexFlatL2) | 17.682 | 1,347.445 | 0.124 | 1.317 |
| PyKeOps | 43.056 | 1,306.358 | 0.223 | 7.036 |
| Numba (parallel) | — | 1,618.781 | — | 2.819 |
| SciPy (cKDTree) | — | 3,215.904 | — | 3.863 |
| scikit-learn (brute) | — | 11,307.609 | — | 11.018 |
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
| Parakeet (NumPy style) · untiled | 6.460 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.206 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.480 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.218 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.307 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.267 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.283 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.277 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.577 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.493 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.552 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.488 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.291 | 2,178.028 | 2.058 | 2.755 |
| Parakeet (par.nn helpers) | 68.302 | 2,291.127 | 0.388 | 2.490 |
| Parakeet (comprehension) | 67.950 | 2,057.335 | 1.106 | 2.312 |
| Parakeet (par.* combinators) | 68.266 | 2,249.375 | 0.382 | 2.692 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.927 | — | 0.098 | — |
| torch.compile | 37.394 | — | 4.571 | — |
| torch.compile (broadcast) | 98.180 | — | 3.476 | — |
| JAX jit | 149.937 | — | 7.118 | — |
| JAX jit (blocked GEMM) | 50.687 | 5,072.461 | 1.868 | 6.319 |
| PyKeOps | 46.898 | 2,608.924 | 0.160 | 8.659 |
| Numba (parallel) | — | 2,664.232 | — | 4.953 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.952 | 3,414.679 | 2.499 | 3.824 |
| Parakeet (par.nn helpers) | 27.995 | 3,359.760 | 0.432 | 3.749 |
| Parakeet (par.* combinators) | 46.686 | 6,371.645 | 3.152 | 7.553 |
| CuPy | 125.993 | — | 5.797 | — |
| PyTorch SDPA | 14.155 | 265.816 | 0.095 | 0.263 |
| torch.compile | 14.230 | — | 0.166 | — |
| JAX jit | 23.774 | — | 3.795 | — |
| JAX jit (causal SDPA) | 23.878 | 2,528.128 | 0.633 | 2.511 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.500 | 16.167 | 0.504 | 0.378 |
| Parakeet (comprehension) | 13.530 | 17.386 | 0.443 | 0.324 |
| Parakeet (NumPy broadcast) | 13.510 | 19.765 | 0.334 | 0.342 |
| Parakeet (for loop) | 13.513 | 15.919 | 0.392 | 0.358 |
| CuPy | 26.374 | — | 1.052 | — |
| PyTorch (scatter_add) | 26.349 | 66.872 | 0.103 | 0.098 |
| torch.compile | 13.308 | — | 1.135 | — |
| JAX jit | 13.333 | — | 0.216 | — |
| JAX jit (segment sum) | 25.541 | 63.724 | 0.175 | 0.185 |
| Numba (parallel) | — | 17.120 | — | 2.798 |
| Numba (serial) | — | 43.643 | — | 0.413 |
| NumPy | — | 117.781 | — | 0.118 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 23.451 | 0.911 |
| Parakeet (pure BFS, multicore) | 11.025 | 0.983 |
| Parakeet (BFS->DFS, 1T) | 21.128 | 1.082 |
| Parakeet (BFS->DFS, multicore) | 12.260 | 1.195 |
| scikit-learn (HistGB) | 72.786 | 0.115 |
| LightGBM (1 tree) | 5.418 | 0.031 |
| XGBoost (hist, 1 tree) | 3.525 | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.857 | 0.013 |
| Parakeet (pure BFS, multicore) | 6.210 | 0.008 |
| Parakeet (BFS->DFS, 1T) | 9.062 | 0.009 |
| Parakeet (BFS->DFS, multicore) | 6.713 | 0.007 |
| scikit-learn (HistGB) | 55.452 | 0.072 |
| LightGBM (1 tree) | 7.340 | 0.026 |
| XGBoost (hist, 1 tree) | 3.746 | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.102 | 12,347.096 | 2.015 | 14.519 |
| Parakeet (par.nn helpers) | 38.116 | 11,561.615 | 0.293 | 12.525 |
| Parakeet (par.* combinators) | 89.107 | 164,412.215 | 1.828 | 161.731 |
| CuPy | 77.560 | — | 0.749 | — |
| PyTorch (cross_entropy) | 20.846 | 817.254 | 0.035 | 0.982 |
| torch.compile | 13.873 | — | 2.089 | — |
| JAX jit | 16.376 | — | 5.109 | — |
| JAX jit (blocked logsumexp) | 23.195 | 2,147.671 | 1.517 | 2.030 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 10.476 | 28.393 | 0.800 | 0.180 | 0 | 0 | — |
| Parakeet functional FP32 | 5.769 | 38.642 | 18.748 | 10.442 | 6.8e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 4.963 | — | 13.050 | — | 7.8e-05 | — | 96 |
| Parakeet nn.Module TF32 | 6.597 | — | 16.391 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 3.777 | 19.710 | 20.113 | 26.568 | 5.4e-08 | 1e-07 | — |
| torch.compile TF32 | 3.877 | — | 8.839 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 4.005 | — | 12.168 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 3.127 | 34.856 | 53.475 | 1.668 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.997 | — | 17.508 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.153 | 33.203 | 12.944 | 0.770 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.847 | — | 7.139 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 49.303 | — | 10.300 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 19.125 | 223.886 | 0.040 | 0.584 | 0 | 0 | — |
| Parakeet functional FP32 | 28.310 | 366.440 | 34.471 | 26.123 | 2.3e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 10.668 | — | 28.522 | — | 7.9e-05 | — | 178 |
| Parakeet nn.Module TF32 | 14.527 | — | 39.150 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.568 | 131.721 | 24.087 | 16.837 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 6.489 | — | 18.280 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.014 | — | 17.356 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.715 | 251.841 | 75.504 | 1.265 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 7.330 | — | 24.412 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.617 | 271.990 | 22.180 | 1.166 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.255 | — | 9.391 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 338.205 | — | 28.316 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.735 | 1,010.198 | 0.089 | 2.330 | 0 | 0 | — |
| Parakeet functional FP32 | 110.155 | 1,524.504 | 78.964 | 52.966 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 34.687 | — | 62.045 | — | 8.2e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 39.287 | — | 79.028 | — | 8.2e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.458 | 604.949 | 33.947 | 27.751 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.246 | — | 34.565 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 23.758 | — | 0.042 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 48.237 | 1,075.863 | 70.378 | 2.505 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 20.243 | — | 26.418 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 44.639 | 1,153.960 | 23.351 | 2.368 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 17.512 | — | 11.410 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,569.988 | — | 55.347 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.10/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.245 | 0.498 |
| Parakeet TF32 PTX | 11.845 | 23.337 |
| Parakeet TF32 NVRTC | 9.545 | 21.180 |
| Parakeet TF32 nvcc | 9.552 | 21.755 |
| torch.compile FP32 | 8.314 | 11.088 |
| torch.compile TF32 | 3.889 | 6.527 |
| torch.compile SDPA TF32 | 3.984 | 6.131 |
| JAX jit FP32 | 11.332 | 42.113 |
| JAX jit TF32 | 7.031 | 15.376 |
| JAX tuned (QKV + SDPA) FP32 | 10.605 | 12.819 |
| JAX tuned (QKV + SDPA) TF32 | 5.005 | 6.282 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.902 | 1,269.608 | 0.498 | 2.845 |
| Parakeet (2D comprehension) | 24.814 | 1,037.996 | 0.352 | 1.274 |
| PyTorch (CUDA eager) | 301.846 | — | 0.465 | — |
| PyTorch (CUDA torch.compile) | 16.326 | — | 99.475 | — |
| JAX (CUDA jit) | 29.626 | — | 6.186 | — |
| Numba (parallel) | — | 1,071.640 | — | 1.953 |
| PyTorch (shifted stencil) | — | 15,946.934 | — | 15.436 |
| JAX (jit shifted stencil) | — | 2,163.532 | — | 3.127 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 49.861 | 848.946 | 1.920 | 1.432 |
| Parakeet (online parfor, O(N) mem) | 1,173.470 | 1,406.920 | 1.482 | 1.653 |
| PyTorch (CUDA eager) | 46.639 | — | 0.273 | — |
| PyTorch (CUDA torch.compile) | 16.149 | — | 24.697 | — |
| JAX (CUDA jit) | 12.309 | — | 3.256 | — |
| SciPy (cdist + logsumexp) | — | 25,270.796 | — | 25.315 |
| Numba (parallel online) | — | 1,267.201 | — | 3.521 |
| PyTorch (cdist + logsumexp) | — | 3,237.472 | — | 3.049 |
| JAX (jit + logsumexp) | — | 1,357.123 | — | 1.545 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.358 | 632.287 | 0.286 | 0.851 |
| Parakeet (NumPy vectorized) | 11.617 | 689.465 | 0.486 | 1.132 |
| PyTorch (CUDA eager) | 874.033 | — | 0.878 | — |
| JAX (CUDA jit) | 34.557 | — | 0.174 | — |
| NumPy (vectorized RK4) | — | 30,504.151 | — | 30.496 |
| Numba (parallel) | — | 635.985 | — | 1.257 |
| PyTorch (vectorized RK4) | — | 10,617.430 | — | 10.471 |
| JAX (jit + fori_loop) | — | 4,836.855 | — | 4.797 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,008.495 | 975.205 | 1.188 | 1.301 |
| Parakeet (par.value_and_grad) | 73.147 | 3,087.023 | 0.763 | 3.439 |
| Parakeet (closed-form grad) | 70.436 | 3,010.062 | 0.734 | 3.455 |
| PyTorch (CUDA autograd) | 35.226 | — | 0.160 | — |
| JAX (CUDA jit + value_and_grad) | 31.161 | — | 0.408 | — |
| NumPy (vectorized GD) | — | 2,504.311 | — | 2.626 |
| Numba (parallel) | — | 1,006.807 | — | 2.303 |
| PyTorch (autograd GD) | — | 7,359.990 | — | 6.477 |
| JAX (jit + value_and_grad) | — | 4,210.940 | — | 3.647 |
| scikit-learn (L-BFGS solver) | — | 565.443 | — | 0.589 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.317 | 19.412 | 0.325 | 0.591 |
| JAX (sorted segment sum) | 6.661 | — | 0.174 | — |
| Parakeet (comprehension) | — | 17.999 | — | 0.309 |
| Parakeet (loop, 1T) | — | 19.640 | — | 0.307 |
| SciPy (scipy.sparse CSR) | — | 58.621 | — | 0.061 |
| Numba (parallel) | — | 41.357 | — | 1.227 |
| PyTorch (sparse CSR mm) | — | 25.021 | — | 0.062 |
| JAX (jit segment_sum) | — | 157.790 | — | 0.422 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.618 | 1.733 | 0.350 | 0.266 |
| JAX (batched anti-diagonals) | 4.077 | — | 0.128 | — |
| Parakeet (loop, 1T) | — | 28.667 | — | 0.248 |
| Numba (parallel) | — | 2.505 | — | 1.081 |
| NumPy (anti-diagonal batched) | — | 1,075.863 | — | 1.089 |
| PyTorch (anti-diagonal batched) | — | 156.771 | — | 0.160 |
| JAX (vmap + lax.scan) | — | 56.312 | — | 0.410 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.322 | 2.799 | 0.385 | 0.295 |
| JAX (jit + lax.scan) | 3.050 | 31.071 | 0.129 | 0.238 |
| NumPy (batched vectorized) | — | 365.103 | — | 0.383 |
| Numba (parallel) | — | 4.051 | — | 1.676 |
| PyTorch (batched vectorized) | — | 66.444 | — | 0.076 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.448 | 18.390 | 0.383 | 2.659 |
| Parakeet (par.map) | 0.416 | — | 0.270 | — |
| Parakeet (comprehension) | 0.456 | 11.961 | 0.257 | 0.228 |
| PyTorch (torch.compile) | 0.142 | — | 3.138 | — |
| PyTorch (eager) | 0.666 | — | 0.068 | — |
| JAX (jit) | 0.353 | — | 0.175 | — |
| Parakeet (par operators) | — | 12.135 | — | 0.254 |
| Parakeet (loop, 1T) | — | 11.993 | — | 0.218 |
| NumPy (broadcast) | — | 209.079 | — | 0.225 |
| Numba (parallel) | — | 3.919 | — | 1.169 |
| Numba (1T) | — | 103.146 | — | 0.402 |
| PyTorch (CPU) | — | 35.988 | — | 0.127 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.223 | — | 0.259 | — |
| Parakeet (comprehension) | 0.222 | 3.879 | 0.266 | 0.214 |
| JAX (jit) | 4.247 | — | 0.122 | — |
| Parakeet (par operators) | — | 3.884 | — | 0.227 |
| Parakeet (loop, 1T) | — | 93.153 | — | 0.292 |
| NumPy (vectorized) | — | 1,895.501 | — | 1.962 |
| Numba (parallel) | — | 6.851 | — | 0.468 |
| Numba (1T) | — | 81.700 | — | 0.299 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.133 | — | 0.256 | — |
| Parakeet (NumPy) | 2.372 | 19.370 | 1.814 | 0.612 |
| Parakeet (comprehension) | 8.990 | 4.828 | 1.802 | 0.260 |
| PyTorch (torch.compile) | 0.443 | — | 1.259 | — |
| JAX (jit) | 0.543 | — | 1.468 | — |
| Parakeet (par operators) | — | 2.911 | — | 0.205 |
| Parakeet (loop, 1T) | — | 62.022 | — | 0.293 |
| NumPy (broadcast) | — | 897.681 | — | 0.918 |
| Numba (parallel) | — | 3.456 | — | 0.464 |
| PyTorch (broadcast) | — | 74.404 | — | 0.078 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.976 | 17.817 | 0.471 | 0.440 |
| Parakeet (par.parfor) | 24.437 | — | 0.315 | — |
| Parakeet (comprehension) | 0.764 | 17.679 | 0.318 | 0.343 |
| PyTorch (torch.compile) | 0.333 | — | 4.226 | — |
| JAX (jit) | 2.132 | — | 0.066 | — |
| Parakeet (par operators) | — | 11.262 | — | 0.316 |
| Parakeet (loop, 1T) | — | 66.428 | — | 0.360 |
| NumPy (slicing) | — | 40.907 | — | 0.039 |
| Numba (parallel) | — | 10.530 | — | 0.558 |
| PyTorch (conv2d) | — | 45.701 | — | 0.084 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.696 | — | 0.288 | — |
| JAX (associative_scan) | 0.835 | — | 1.574 | — |
| Parakeet (parallel scan) | — | 17.641 | — | 0.238 |
| Parakeet (SciPy lfilter) | — | 5.171 | — | 0.257 |
| Parakeet (1T) | — | 37.992 | — | 0.222 |
| SciPy (lfilter) | — | 53.491 | — | 0.053 |
| Numba (1T) | — | 18.685 | — | 0.153 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.076 | 17.241 | 0.760 | 0.535 |
| Parakeet (comprehension) | 4.092 | 16.915 | 0.681 | 0.558 |
| PyTorch (torch.compile) | 0.444 | — | 1.980 | — |
| JAX (jit) | 0.854 | — | 0.454 | — |
| Parakeet (loop, 1T) | — | 301.248 | — | 0.701 |
| NumPy (matmul + add.at) | — | 151.197 | — | 0.153 |
| Numba (parallel) | — | 12.884 | — | 2.486 |
| PyTorch (cdist + scatter) | — | 21.545 | — | 0.049 |
| scikit-learn (KMeans, 1 iter) | — | 65.076 | — | 0.134 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.881 | — | 0.670 |
| Parakeet (Myers, 1T) | — | 4.580 | — | 0.229 |
| Parakeet (naive DP, multicore) | — | 4.183 | — | 0.255 |
| edlib (C++ Myers) | — | 7.357 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 4.997 | — | 0.005 |
| Numba (parallel) | — | 0.739 | — | 2.747 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.696 | — | 1.390 | — |
| PyTorch (torch.compile float32) | 0.769 | — | 2.799 | — |
| Parakeet (tiled, multicore) | — | 36.821 | — | 2.138 |
| Parakeet (tiled, 1T) | — | 54.999 | — | 0.462 |
| Parakeet (naive loop, 1T) | — | 71.081 | — | 0.269 |
| RDKit (C++ BulkTanimoto) | — | 309.442 | — | 0.311 |
| Numba (parallel) | — | 3.416 | — | 0.886 |
| SciPy (cdist jaccard) | — | 7,745.219 | — | 7.761 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.988 | 8.158 | 0.812 | 0.052 |
| Parakeet (par.map, multicore) | — | 1.328 | — | 4.919 |
| Parakeet (comprehension, multicore) | — | 1.401 | — | 4.185 |
| Parakeet (naive loop, 1T) | — | 16.561 | — | 2.552 |
| NumPy (batched SVD) | — | 28.039 | — | 0.029 |
| Biotite (batched f32) | — | 27.024 | — | 0.032 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 19.838 | — | 0.452 | — |
| PyTorch (scatter_add) | 0.912 | — | 0.047 | — |
| Parakeet (scatter, multicore) | — | 23.061 | — | 0.404 |
| Parakeet (scatter, 1T) | — | 21.534 | — | 0.255 |
| Parakeet (naive loop, 1T) | — | 20.761 | — | 0.252 |
| NumPy (6× bincount) | — | 33.611 | — | 0.035 |
| Numba (1T) | — | 7.554 | — | 0.274 |
| Numba (parallel) | — | 75.743 | — | 3.547 |
| PyTorch (scatter) | — | 29.820 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.283 | 1.342 | 0.630 | 0.388 |
| Parakeet (par.parfor) | 0.273 | 1.324 | 0.386 | 0.309 |
| Parakeet (NumPy) | 0.497 | 6.928 | 2.903 | 2.449 |
| PyTorch (torch.compile) | 0.103 | — | 2.574 | — |
| JAX (jit) | 0.270 | — | 0.414 | — |
| Parakeet (loop, 1T) | — | 10.754 | — | 0.310 |
| NumPy (broadcast) | — | 33.411 | — | 0.037 |
| Biotite (dihedral) | — | 43.674 | — | 0.044 |
| Numba (parallel) | — | 1.435 | — | 0.998 |
| PyTorch (vectorized) | — | 14.478 | — | 0.029 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.721 | — | 0.457 | — |
| Parakeet (filter_pairs) | 2.025 | — | 0.370 | — |
| PyTorch (cdist + nonzero) | 0.886 | — | 0.048 | — |
| Parakeet (cell list, multicore) | — | 1.497 | — | 0.847 |
| Parakeet (filtered comprehension) | — | 2.119 | — | 0.315 |
| Parakeet (par.filter_pairs) | — | 3.029 | — | 0.296 |
| Parakeet (loop, 1T) | — | 15.903 | — | 0.292 |
| SciPy (cKDTree.query_pairs) | — | 5.751 | — | 0.006 |
| Biotite (CellList) | — | 8.253 | — | 0.010 |
| Numba (parallel O(N^2)) | — | 4.831 | — | 1.482 |
| SciPy (cdist full matrix) | — | 119.791 | — | 0.125 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.044 | 0.344 |
| Parakeet (traceback, multicore) | 1.410 | 0.609 |
| Parakeet (traceback, 1T) | 15.431 | 0.564 |
| Biopython (C PairwiseAligner) | 15.536 | 0.017 |
| Biotite (Cython align_optimal) | 23.736 | 0.025 |
| parasail (C SIMD) | 13.367 | 0.014 |
| Numba (parallel) | 1.821 | 1.422 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.629 | 0.612 |
| Parakeet (c, 1T) | 10.075 | 0.568 |
| minimap2 (mappy, multithreaded) | 89.798 | 0.101 |
| minimap2 (mappy, 1T) | 1,318.740 | 1.549 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 182.827 | 0.643 |
| Parakeet (read comprehension) | 175.507 | 0.726 |
| Parakeet (rolling loop, 1T) | 263.958 | 0.649 |
| Numba (parallel rolling) | 566.612 | 4.650 |
| Biotite (KmerAlphabet) | 7,297.744 | 13.023 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 11.211 | 0.868 |
| Parakeet (k-mer + EM, multicore) | 147.520 | 0.782 |
| Parakeet (rolling EC + EM, 1T) | 90.442 | 0.788 |
| salmon quant (C++ CLI, multithreaded) | 1,028.702 | 0.797 |
| minimap2 (mappy, multithreaded) + EM | 3,863.103 | 3.958 |
| Numba (parallel EC + EM) | 77.023 | 5.210 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.056 | 1.838 |
| Parakeet (1T) | 25.572 | 0.030 |
| Numba (parallel, 32T) | 13.709 | 14.083 |
| isovar (openvax Python) | 16,363.420 | 16.552 |
| Python (pure reference) | 2,555.282 | 2.594 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 2.064 | 0.561 |
| Parakeet (pandas, dense keys) | 3.846 | 1.028 |
| Parakeet (SeriesGroupBy .agg) | 3.861 | 0.683 |
| Parakeet (pandas, dynamic keys) | 45.808 | 0.939 |
| Parakeet (direct pd.DataFrame) | 56.007 | 0.065 |
| pandas (eager) | 23.408 | 0.033 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 46.861 | 0.810 |
| Parakeet (direct pd.DataFrame) | 54.994 | 0.046 |
| pandas (eager) | 19.456 | 0.034 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 15.405 | 1.016 |
| Parakeet (direct pd.DataFrame) | 19.675 | 0.020 |
| pandas (eager) | 9.459 | 0.016 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.848 | 0.360 |
| Parakeet (direct pd.DataFrame) | 6.554 | 0.008 |
| pandas (eager) | 4.988 | 0.008 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.285 | 0.549 |
| Parakeet (direct pd.Series) | 5.052 | 0.005 |
| pandas (eager) | 23.988 | 0.036 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 22.767 | 0.542 |
| Parakeet (direct pd.Series) | 8.886 | 0.020 |
| pandas (eager) | 29.649 | 0.035 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.767 | 0.483 |
| pandas (eager, object str) | 17.708 | 0.022 |
| Parakeet (direct pd.Series Arrow) | 2.081 | 0.003 |
| pandas (eager, pyarrow str) | 18.401 | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 12.124 | 0.696 |
| Parakeet (direct pd.Series Float64) | 13.534 | 0.013 |
| pandas (eager) | 25.876 | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.443 | 0.404 |
| Parakeet (direct pd.DataFrame) | 8.246 | 0.010 |
| pandas (eager) | 28.624 | 0.030 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.518 | 0.224 |
| Python class + NumPy (eager) | 4.234 | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.348 | 0.178 |
| Parakeet (Alphabet LUT) | 1.151 | 0.193 |
| Parakeet (loop, 1T) | 2.492 | 0.148 |
| NumPy (broadcast) | 16.476 | 0.017 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.697 | 0.674 |
| Parakeet (comprehension) | 0.650 | 0.462 |
| Parakeet (par.* combinators) | 0.752 | 0.482 |
| Parakeet (par.map) | 0.635 | 0.480 |
| Parakeet (for loop) | 0.641 | 0.494 |
| Numba (parallel) | 0.482 | 1.246 |
| Faiss (IndexFlatL2) | 0.113 | 0.008 |
| SciPy (cKDTree) | 10.949 | 0.011 |
| scikit-learn (brute) | 1.653 | 0.025 |
| PyKeOps | 0.102 | 5.717 |
| PyTorch (cdist) | 0.425 | 0.017 |
| NumPy | 15.343 | 0.019 |
| JAX jit (blocked GEMM) | 0.565 | 0.222 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.176 | 0.463 |
| Parakeet (par.nn helpers) | 1.147 | 0.326 |
| Parakeet (comprehension) | 0.930 | 0.289 |
| Parakeet (par.* combinators) | 1.309 | 0.325 |
| Parakeet (for loop) | 3.694 | 0.334 |
| Numba (parallel) | 0.878 | 1.961 |
| PyKeOps | 0.315 | 5.309 |
| SciPy (cdist) | 1.534 | 0.009 |
| PyTorch (cdist) | 0.894 | 0.005 |
| NumPy | 17.860 | 0.021 |
| JAX jit (blocked GEMM) | 2.693 | 0.132 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.781 | 0.002 |
| Parakeet (comprehension) | 1.807 | 0.002 |
| Parakeet (par.* combinators) | 1.839 | 0.002 |
| Parakeet (par.map) | 1.807 | 0.002 |
| Parakeet (for loop) | 1.759 | 0.002 |
| Numba (parallel) | 4.922 | 0.006 |
| Faiss (IndexFlatL2) | 1.120 | 0.002 |
| SciPy (cKDTree) | 14.061 | 0.020 |
| scikit-learn (brute) | 18.873 | 0.023 |
| PyKeOps | 2.499 | 0.011 |
| PyTorch (cdist) | 1.893 | 0.031 |
| NumPy | 323.842 | 0.336 |
| JAX jit (blocked GEMM) | 4.796 | 0.098 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.488 | 0.006 |
| Parakeet (par.nn helpers) | 4.463 | 0.004 |
| Parakeet (comprehension) | 3.530 | 0.004 |
| Parakeet (par.* combinators) | 4.480 | 0.005 |
| Parakeet (for loop) | 23.400 | 0.018 |
| Numba (parallel) | 6.486 | 0.009 |
| PyKeOps | 4.996 | 0.007 |
| SciPy (cdist) | 87.842 | 0.090 |
| PyTorch (cdist) | 24.237 | 0.087 |
| NumPy | 366.494 | 0.369 |
| JAX jit (blocked GEMM) | 11.205 | 0.150 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.312 | 0.317 |
| Parakeet (par.nn helpers) | 2.561 | 0.313 |
| Parakeet (par.* combinators) | 13.817 | 1.051 |
| PyTorch SDPA | 0.622 | 0.005 |
| NumPy | 6.627 | 0.023 |
| JAX jit (causal SDPA) | 4.133 | 0.113 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.678 | 0.321 |
| Parakeet (par.nn helpers) | 2.760 | 0.329 |
| Parakeet (par.* combinators) | 39.359 | 0.321 |
| PyTorch (cross_entropy) | 0.544 | 0.008 |
| NumPy | 3.384 | 0.019 |
| JAX jit (blocked logsumexp) | 5.317 | 0.163 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.694 | 0.302 |
| Parakeet (comprehension) | 0.816 | 0.308 |
| Parakeet (NumPy broadcast) | 0.686 | 0.297 |
| Parakeet (for loop) | 0.735 | 0.301 |
| Numba (parallel) | 0.749 | 2.995 |
| Numba (serial) | 0.279 | 0.401 |
| PyTorch (scatter_add) | 0.470 | 0.001 |
| NumPy | 0.737 | 0.001 |
| JAX jit (segment sum) | 0.951 | 0.098 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.10 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`c27e809a3146`](https://github.com/iskandr/parakeet/commit/c27e809a3146ad8e00460444014f615601b1e7a4).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-QglsGfYciipWtZYWQjPBGR) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-yGPYjpgCCVxq6RwAU1N5l7) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-KVkxK5hvtEuc27W6Tc6Xwr) · [index_networks](https://modal.com/apps/iskandr/main/ap-Cr5oQZJekWsQcJCrBpwY01) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-9BiTo0dmW9G1CJDU8khzsS) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-tptZosPeNUNmf4Lyv1lids) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-gfyKthC03CbZomQXozU2fO) · [torch_interop](https://modal.com/apps/iskandr/main/ap-1wyLvJpcA2Te5VRTvIdJqe) · [nanogpt](https://modal.com/apps/iskandr/main/ap-JB5jvc0lUDa36MMOiKpo5l) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-J4KpRw0M2qhxHyscgJdMMf)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-oprl4VPVm1pC2HkehzwMnh) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-atDJ7uEJRG4r28oQbxJOax) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-yEXHUzoEQvKleddDTAHhv3) · [index_networks](https://modal.com/apps/iskandr/main/ap-10EBR6ap1HkaxAtNsBmmuO) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-v9yBnuxrx4vYvoFKqZFbcV) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-RrzuKzsATJt6Y1t6bD52rN) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-U6QDf1jJsujSbd09ELBcF9) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-Ivs16hcBpaD0PUGieurp7o) · [torch_interop](https://modal.com/apps/iskandr/main/ap-Jd8cAtgpQ3NMb7rbC2KEzZ) · [nanogpt](https://modal.com/apps/iskandr/main/ap-OmUBeX6eB0jv0Ew6QvGLll) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-Zd9YQXPT3V15ItIMbsZbpX)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.10/benchmarks)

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
| Parakeet (planned) | 0.191 | 0.553 | 0.642 | 0.511 |
| Parakeet (source order) | 214.578 | 19.956 | 1.065 | 0.219 |
| JAX jit (factored) | 0.172 | 0.802 | 0.184 | 0.210 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.190 | 0.659 | 0.451 | 0.254 |
| Parakeet (source order) | 0.813 | 0.541 | 0.315 | 0.202 |
| JAX jit (factored) | 0.149 | 0.212 | 0.173 | 0.110 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.172 | 0.552 | 0.459 | 0.224 |
| Parakeet (source order) | 0.869 | 0.894 | 0.352 | 0.211 |
| JAX jit (factored) | 0.181 | 0.441 | 0.109 | 0.075 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.415 | 3.537 | 0.662 | 0.642 |
| JAX jit (sorted segment reductions) | 0.572 | 6.066 | 0.368 | 0.452 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.706 | 1.450 | 0.466 | 0.495 |
| JAX jit (rolling hyperplanes) | 4.081 | 3.902 | 0.331 | 0.366 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.740 | 1.688 | 0.550 | 0.514 |
| Parakeet (Arrow input) | 6.393 | 5.610 | 0.363 | 0.234 |
| pandas Categorical | — | 0.037 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.322 | 0.889 | 0.287 | 0.165 |
| JAX jit (static dictionary) | 0.303 | 0.506 | 0.160 | 0.108 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.299 | 1.165 | 0.385 | 0.496 |
| JAX jit (packed gather) | 0.238 | 1.082 | 0.163 | 0.145 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.606 | 1.619 | 1.437 | 0.516 |
| PyTorch eager | 0.042 | 0.470 | 0.123 | 0.026 |
| torch.compile | 0.058 | 0.253 | 3.839 | 18.924 |

<!-- end measurements -->
