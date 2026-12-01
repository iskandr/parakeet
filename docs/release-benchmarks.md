# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.15 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.15) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.649 | 530.072 | 0.950 | 1.296 |
| Parakeet (comprehension) | 30.262 | 503.475 | 0.728 | 0.970 |
| Parakeet (par.* combinators) | 32.589 | 471.009 | 0.749 | 0.911 |
| Parakeet (par.map) | 30.403 | 555.824 | 0.292 | 1.038 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.340 | — | 0.304 | — |
| torch.compile | 17.776 | — | 7.469 | — |
| torch.compile (broadcast) | 74.310 | — | 7.085 | — |
| JAX jit | 130.514 | — | 0.428 | — |
| JAX jit (blocked GEMM) | 25.805 | 1,162.397 | 2.509 | 1.905 |
| Faiss (IndexFlatL2) | 16.387 | 1,256.740 | 0.124 | 2.170 |
| PyKeOps | 42.736 | 1,265.552 | 0.189 | 7.081 |
| Numba (parallel) | — | 1,799.170 | — | 3.162 |
| SciPy (cKDTree) | — | 3,404.785 | — | 3.602 |
| scikit-learn (brute) | — | 10,429.565 | — | 10.498 |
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
| Parakeet (NumPy style) · untiled | 7.916 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.184 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.928 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.201 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.352 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.256 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.256 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.265 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.481 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.712 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.497 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.517 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.157 | 2,059.525 | 2.214 | 2.654 |
| Parakeet (par.nn helpers) | 68.229 | 2,127.668 | 0.401 | 2.407 |
| Parakeet (comprehension) | 68.125 | 1,863.711 | 1.159 | 2.107 |
| Parakeet (par.* combinators) | 68.283 | 2,124.909 | 0.406 | 2.543 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.767 | — | 0.094 | — |
| torch.compile | 34.788 | — | 4.738 | — |
| torch.compile (broadcast) | 91.464 | — | 3.672 | — |
| JAX jit | 148.751 | — | 6.967 | — |
| JAX jit (blocked GEMM) | 49.458 | 6,432.774 | 1.805 | 8.768 |
| PyKeOps | 46.544 | 2,521.224 | 0.167 | 7.701 |
| Numba (parallel) | — | 2,432.893 | — | 4.350 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.013 | 3,362.567 | 2.776 | 3.729 |
| Parakeet (par.nn helpers) | 27.867 | 3,347.198 | 0.434 | 3.840 |
| Parakeet (par.* combinators) | 46.596 | 6,481.861 | 3.492 | 7.515 |
| CuPy | 122.894 | — | 6.529 | — |
| PyTorch SDPA | 12.991 | 229.284 | 0.091 | 0.284 |
| torch.compile | 13.009 | — | 0.142 | — |
| JAX jit | 22.629 | — | 4.068 | — |
| JAX jit (causal SDPA) | 22.719 | 2,356.322 | 0.690 | 2.256 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.791 | 18.946 | 0.514 | 0.468 |
| Parakeet (comprehension) | 13.483 | 24.547 | 0.480 | 0.331 |
| Parakeet (NumPy broadcast) | 13.491 | 20.490 | 0.344 | 0.310 |
| Parakeet (for loop) | 13.495 | 22.196 | 0.400 | 0.321 |
| CuPy | 26.362 | — | 1.156 | — |
| PyTorch (scatter_add) | 26.560 | 86.752 | 0.085 | 0.098 |
| torch.compile | 13.266 | — | 1.171 | — |
| JAX jit | 13.262 | — | 0.198 | — |
| JAX jit (segment sum) | 25.399 | 87.290 | 0.188 | 0.231 |
| Numba (parallel) | — | 27.814 | — | 2.929 |
| Numba (serial) | — | 47.562 | — | 0.451 |
| NumPy | — | 118.691 | — | 0.118 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 14.874 | 0.724 |
| Parakeet (pure BFS, multicore) | 9.164 | 0.762 |
| Parakeet (BFS->DFS, 1T) | 14.854 | 0.860 |
| Parakeet (BFS->DFS, multicore) | 9.677 | 0.923 |
| scikit-learn (HistGB) | 57.768 | 0.080 |
| LightGBM (1 tree) | 3.838 | 0.030 |
| XGBoost (hist, 1 tree) | 2.342 | 0.013 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 6.379 | 0.007 |
| Parakeet (pure BFS, multicore) | 4.629 | 0.006 |
| Parakeet (BFS->DFS, 1T) | 6.613 | 0.007 |
| Parakeet (BFS->DFS, multicore) | 4.704 | 0.005 |
| scikit-learn (HistGB) | 56.310 | 0.072 |
| LightGBM (1 tree) | 5.055 | 0.021 |
| XGBoost (hist, 1 tree) | 2.343 | 0.042 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.589 | 13,990.574 | 2.180 | 14.809 |
| Parakeet (par.nn helpers) | 37.720 | 12,469.709 | 0.297 | 14.855 |
| Parakeet (par.* combinators) | 92.721 | 172,333.655 | 2.013 | 170.207 |
| CuPy | 74.829 | — | 0.779 | — |
| PyTorch (cross_entropy) | 20.921 | 937.419 | 0.023 | 1.070 |
| torch.compile | 12.658 | — | 2.302 | — |
| JAX jit | 16.415 | — | 5.358 | — |
| JAX jit (blocked logsumexp) | 21.580 | 2,299.583 | 1.481 | 2.667 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 5.870 | 23.088 | 0.482 | 0.150 | 0 | 0 | — |
| Parakeet functional FP32 | 4.552 | 39.255 | 11.124 | 10.193 | 7.9e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.544 | — | 8.019 | — | 7.6e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.872 | — | 10.541 | — | 7.6e-05 | — | 112 |
| torch.compile FP32 | 2.266 | 13.605 | 11.893 | 25.144 | 7.6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.300 | — | 4.231 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 2.471 | — | 7.533 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 1.687 | 32.305 | 35.408 | 1.710 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.458 | — | 12.065 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.491 | 31.207 | 9.035 | 0.835 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.196 | — | 4.489 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 47.123 | — | 10.512 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 11.499 | 181.849 | 0.021 | 0.573 | 0 | 0 | — |
| Parakeet functional FP32 | 24.840 | 350.862 | 19.089 | 25.744 | 2.3e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.626 | — | 14.521 | — | 7.9e-05 | — | 178 |
| Parakeet nn.Module TF32 | 10.292 | — | 21.023 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.344 | 138.475 | 13.433 | 18.917 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.949 | — | 10.417 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 3.941 | — | 10.383 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.282 | 262.134 | 48.110 | 1.346 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.609 | — | 16.147 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.280 | 245.028 | 14.387 | 1.171 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.022 | — | 6.277 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 375.758 | — | 27.305 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.315 | 924.426 | 0.059 | 1.825 | 0 | 0 | — |
| Parakeet functional FP32 | 108.096 | 1,580.068 | 38.697 | 48.968 | 2.4e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 31.180 | — | 32.080 | — | 8.2e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 35.237 | — | 43.912 | — | 8.1e-05 (6 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.333 | 581.550 | 19.915 | 31.469 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.496 | — | 20.075 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 20.163 | — | 0.028 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 44.433 | 1,127.644 | 45.664 | 2.344 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 17.092 | — | 17.656 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.217 | 1,153.885 | 15.470 | 2.617 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.574 | — | 7.561 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,619.398 | — | 52.657 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.15/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 11.540 | 0.509 |
| Parakeet TF32 PTX | 10.378 | 23.293 |
| Parakeet TF32 NVRTC | 8.344 | 21.577 |
| Parakeet TF32 nvcc | 8.468 | 22.020 |
| torch.compile FP32 | 8.234 | 12.160 |
| torch.compile TF32 | 3.682 | 6.971 |
| torch.compile SDPA TF32 | 3.988 | 6.796 |
| JAX jit FP32 | 9.206 | 48.735 |
| JAX jit TF32 | 5.003 | 16.123 |
| JAX tuned (QKV + SDPA) FP32 | 8.251 | 14.370 |
| JAX tuned (QKV + SDPA) TF32 | 4.112 | 6.565 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.847 | 1,092.403 | 0.489 | 2.298 |
| Parakeet (2D comprehension) | 24.761 | 930.166 | 0.339 | 1.127 |
| PyTorch (CUDA eager) | 301.827 | — | 0.410 | — |
| PyTorch (CUDA torch.compile) | 16.267 | — | 100.632 | — |
| JAX (CUDA jit) | 30.189 | — | 6.121 | — |
| Numba (parallel) | — | 778.912 | — | 1.473 |
| PyTorch (shifted stencil) | — | 11,804.864 | — | 11.273 |
| JAX (jit shifted stencil) | — | 1,527.102 | — | 2.530 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 45.457 | 671.574 | 1.951 | 1.034 |
| Parakeet (online parfor, O(N) mem) | 1,169.889 | 995.697 | 1.477 | 1.183 |
| PyTorch (CUDA eager) | 46.511 | — | 0.307 | — |
| PyTorch (CUDA torch.compile) | 16.073 | — | 25.281 | — |
| JAX (CUDA jit) | 12.471 | — | 3.012 | — |
| SciPy (cdist + logsumexp) | — | 11,246.860 | — | 11.405 |
| Numba (parallel online) | — | 1,035.910 | — | 2.721 |
| PyTorch (cdist + logsumexp) | — | 2,151.273 | — | 2.248 |
| JAX (jit + logsumexp) | — | 958.340 | — | 1.046 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.400 | 526.577 | 0.320 | 0.689 |
| Parakeet (NumPy vectorized) | 9.845 | 543.429 | 0.499 | 0.842 |
| PyTorch (CUDA eager) | 871.690 | — | 0.872 | — |
| JAX (CUDA jit) | 34.560 | — | 0.174 | — |
| NumPy (vectorized RK4) | — | 33,003.914 | — | 30.378 |
| Numba (parallel) | — | 630.612 | — | 1.287 |
| PyTorch (vectorized RK4) | — | 8,099.340 | — | 7.789 |
| JAX (jit + fori_loop) | — | 4,694.778 | — | 4.525 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,417.345 | 156.654 | 1.225 | 0.408 |
| Parakeet (par.value_and_grad) | 75.005 | 1,023.277 | 0.797 | 1.436 |
| Parakeet (closed-form grad) | 72.230 | 943.974 | 0.753 | 1.238 |
| PyTorch (CUDA autograd) | 35.072 | — | 0.124 | — |
| JAX (CUDA jit + value_and_grad) | 31.174 | — | 0.449 | — |
| NumPy (vectorized GD) | — | 697.705 | — | 0.764 |
| Numba (parallel) | — | 226.026 | — | 1.392 |
| PyTorch (autograd GD) | — | 5,528.511 | — | 5.180 |
| JAX (jit + value_and_grad) | — | 3,278.003 | — | 3.737 |
| scikit-learn (L-BFGS solver) | — | 222.311 | — | 0.290 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.416 | 17.872 | 0.320 | 0.451 |
| JAX (sorted segment sum) | 6.658 | — | 0.170 | — |
| Parakeet (comprehension) | — | 15.885 | — | 0.239 |
| Parakeet (loop, 1T) | — | 20.490 | — | 0.250 |
| SciPy (scipy.sparse CSR) | — | 43.763 | — | 0.044 |
| Numba (parallel) | — | 28.982 | — | 1.032 |
| PyTorch (sparse CSR mm) | — | 20.917 | — | 0.047 |
| JAX (jit segment_sum) | — | 132.502 | — | 0.313 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.454 | 1.758 | 0.340 | 0.341 |
| JAX (batched anti-diagonals) | 4.461 | — | 0.131 | — |
| Parakeet (loop, 1T) | — | 29.836 | — | 0.208 |
| Numba (parallel) | — | 2.209 | — | 0.831 |
| NumPy (anti-diagonal batched) | — | 936.832 | — | 0.944 |
| PyTorch (anti-diagonal batched) | — | 158.158 | — | 0.141 |
| JAX (vmap + lax.scan) | — | 42.434 | — | 0.308 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.087 | 2.104 | 0.387 | 0.217 |
| JAX (jit + lax.scan) | 3.587 | 38.065 | 0.133 | 0.195 |
| NumPy (batched vectorized) | — | 364.363 | — | 0.372 |
| Numba (parallel) | — | 2.451 | — | 1.350 |
| PyTorch (batched vectorized) | — | 64.676 | — | 0.069 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.311 | 6.371 | 0.382 | 1.736 |
| Parakeet (par.map) | 0.322 | — | 0.298 | — |
| Parakeet (comprehension) | 0.305 | 5.019 | 0.268 | 0.183 |
| PyTorch (torch.compile) | 0.141 | — | 3.271 | — |
| PyTorch (eager) | 0.664 | — | 0.067 | — |
| JAX (jit) | 0.350 | — | 0.176 | — |
| Parakeet (par operators) | — | 5.107 | — | 0.195 |
| Parakeet (loop, 1T) | — | 5.339 | — | 0.197 |
| NumPy (broadcast) | — | 204.164 | — | 0.216 |
| Numba (parallel) | — | 2.833 | — | 1.025 |
| Numba (1T) | — | 82.446 | — | 0.303 |
| PyTorch (CPU) | — | 7.851 | — | 0.034 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.232 | — | 0.282 | — |
| Parakeet (comprehension) | 0.227 | 3.934 | 0.271 | 0.179 |
| JAX (jit) | 4.263 | — | 0.117 | — |
| Parakeet (par operators) | — | 3.901 | — | 0.184 |
| Parakeet (loop, 1T) | — | 102.958 | — | 0.261 |
| NumPy (vectorized) | — | 2,075.230 | — | 2.019 |
| Numba (parallel) | — | 7.502 | — | 0.498 |
| Numba (1T) | — | 98.230 | — | 0.272 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.125 | — | 0.265 | — |
| Parakeet (NumPy) | 2.359 | 5.082 | 1.824 | 0.480 |
| Parakeet (comprehension) | 8.559 | 5.286 | 1.855 | 0.216 |
| PyTorch (torch.compile) | 0.415 | — | 1.279 | — |
| JAX (jit) | 0.436 | — | 1.515 | — |
| Parakeet (par operators) | — | 1.855 | — | 0.185 |
| Parakeet (loop, 1T) | — | 54.252 | — | 0.259 |
| NumPy (broadcast) | — | 903.564 | — | 0.908 |
| Numba (parallel) | — | 2.919 | — | 0.436 |
| PyTorch (broadcast) | — | 46.642 | — | 0.047 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.965 | 6.774 | 0.479 | 0.332 |
| Parakeet (par.parfor) | 24.472 | — | 0.330 | — |
| Parakeet (comprehension) | 0.771 | 8.405 | 0.341 | 0.282 |
| PyTorch (torch.compile) | 0.323 | — | 4.482 | — |
| JAX (jit) | 2.161 | — | 0.061 | — |
| Parakeet (par operators) | — | 4.644 | — | 0.242 |
| Parakeet (loop, 1T) | — | 58.080 | — | 0.287 |
| NumPy (slicing) | — | 43.027 | — | 0.049 |
| Numba (parallel) | — | 6.392 | — | 0.446 |
| PyTorch (conv2d) | — | 148.550 | — | 0.163 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.423 | — | 0.289 | — |
| JAX (associative_scan) | 0.925 | — | 1.375 | — |
| Parakeet (parallel scan) | — | 3.916 | — | 0.204 |
| Parakeet (SciPy lfilter) | — | 4.324 | — | 0.201 |
| Parakeet (1T) | — | 37.347 | — | 0.195 |
| SciPy (lfilter) | — | 58.320 | — | 0.060 |
| Numba (1T) | — | 31.836 | — | 0.155 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.165 | 9.881 | 0.822 | 0.451 |
| Parakeet (comprehension) | 4.153 | 9.623 | 0.725 | 0.457 |
| PyTorch (torch.compile) | 0.453 | — | 1.989 | — |
| JAX (jit) | 0.982 | — | 0.504 | — |
| Parakeet (loop, 1T) | — | 290.240 | — | 0.723 |
| NumPy (matmul + add.at) | — | 158.239 | — | 0.158 |
| Numba (parallel) | — | 11.687 | — | 2.378 |
| PyTorch (cdist + scatter) | — | 10.465 | — | 0.021 |
| scikit-learn (KMeans, 1 iter) | — | 54.991 | — | 0.089 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.15/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.818 | — | 0.592 |
| Parakeet (Myers, 1T) | — | 4.454 | — | 0.216 |
| Parakeet (naive DP, multicore) | — | 3.945 | — | 0.253 |
| edlib (C++ Myers) | — | 7.403 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.168 | — | 0.005 |
| Numba (parallel) | — | 0.803 | — | 2.399 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.822 | — | 1.423 | — |
| PyTorch (torch.compile float32) | 0.764 | — | 2.929 | — |
| Parakeet (tiled, multicore) | — | 34.759 | — | 2.338 |
| Parakeet (tiled, 1T) | — | 56.304 | — | 0.466 |
| Parakeet (naive loop, 1T) | — | 72.000 | — | 0.264 |
| RDKit (C++ BulkTanimoto) | — | 311.100 | — | 0.309 |
| Numba (parallel) | — | 3.427 | — | 0.884 |
| SciPy (cdist jaccard) | — | 7,816.678 | — | 7.858 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 2.122 | 7.224 | 0.831 | 0.057 |
| Parakeet (par.map, multicore) | — | 1.392 | — | 3.544 |
| Parakeet (comprehension, multicore) | — | 1.355 | — | 3.339 |
| Parakeet (naive loop, 1T) | — | 15.391 | — | 2.093 |
| NumPy (batched SVD) | — | 26.576 | — | 0.029 |
| Biotite (batched f32) | — | 25.924 | — | 0.026 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 20.126 | — | 0.451 | — |
| PyTorch (scatter_add) | 0.903 | — | 0.040 | — |
| Parakeet (scatter, multicore) | — | 17.258 | — | 0.347 |
| Parakeet (scatter, 1T) | — | 20.444 | — | 0.233 |
| Parakeet (naive loop, 1T) | — | 19.898 | — | 0.240 |
| NumPy (6× bincount) | — | 33.064 | — | 0.034 |
| Numba (1T) | — | 7.381 | — | 0.262 |
| Numba (parallel) | — | 70.325 | — | 3.341 |
| PyTorch (scatter) | — | 15.701 | — | 0.022 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.298 | 1.621 | 0.631 | 0.479 |
| Parakeet (par.parfor) | 0.281 | 1.675 | 0.398 | 0.325 |
| Parakeet (NumPy) | 0.494 | 6.233 | 2.882 | 2.816 |
| PyTorch (torch.compile) | 0.102 | — | 2.456 | — |
| JAX (jit) | 0.269 | — | 0.407 | — |
| Parakeet (loop, 1T) | — | 10.517 | — | 0.313 |
| NumPy (broadcast) | — | 37.424 | — | 0.039 |
| Biotite (dihedral) | — | 44.327 | — | 0.048 |
| Numba (parallel) | — | 1.442 | — | 1.075 |
| PyTorch (vectorized) | — | 10.197 | — | 0.016 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.695 | — | 0.448 | — |
| Parakeet (filter_pairs) | 2.023 | — | 0.363 | — |
| PyTorch (cdist + nonzero) | 0.891 | — | 0.034 | — |
| Parakeet (cell list, multicore) | — | 1.603 | — | 0.799 |
| Parakeet (filtered comprehension) | — | 2.579 | — | 0.334 |
| Parakeet (par.filter_pairs) | — | 6.103 | — | 0.312 |
| Parakeet (loop, 1T) | — | 15.417 | — | 0.317 |
| SciPy (cKDTree.query_pairs) | — | 5.656 | — | 0.006 |
| Biotite (CellList) | — | 8.215 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 5.013 | — | 1.472 |
| SciPy (cdist full matrix) | — | 101.818 | — | 0.118 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.096 | 0.365 |
| Parakeet (traceback, multicore) | 1.351 | 0.603 |
| Parakeet (traceback, 1T) | 39.676 | 0.588 |
| Biopython (C PairwiseAligner) | 15.739 | 0.017 |
| Biotite (Cython align_optimal) | 25.076 | 0.027 |
| parasail (C SIMD) | 12.965 | 0.014 |
| Numba (parallel) | 1.374 | 1.441 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.476 | 0.579 |
| Parakeet (c, 1T) | 9.952 | 0.524 |
| minimap2 (mappy, multithreaded) | 89.855 | 0.098 |
| minimap2 (mappy, 1T) | 1,248.267 | 1.418 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 175.015 | 0.622 |
| Parakeet (read comprehension) | 181.630 | 0.696 |
| Parakeet (rolling loop, 1T) | 430.750 | 0.804 |
| Numba (parallel rolling) | 527.262 | 4.263 |
| Biotite (KmerAlphabet) | 6,889.028 | 9.257 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.352 | 0.798 |
| Parakeet (k-mer + EM, multicore) | 133.181 | 0.714 |
| Parakeet (rolling EC + EM, 1T) | 78.216 | 0.707 |
| salmon quant (C++ CLI, multithreaded) | 1,016.618 | 1.015 |
| minimap2 (mappy, multithreaded) + EM | 3,486.530 | 3.376 |
| Numba (parallel EC + EM) | 70.815 | 5.362 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.605 | 1.656 |
| Parakeet (1T) | 23.901 | 0.029 |
| Numba (parallel, 32T) | 9.727 | 12.464 |
| isovar (openvax Python) | 15,906.009 | 15.104 |
| Python (pure reference) | 2,515.158 | 2.543 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.101 | 0.503 |
| Parakeet (pandas, dense keys) | 2.175 | 0.808 |
| Parakeet (SeriesGroupBy .agg) | 2.224 | 0.556 |
| Parakeet (pandas, dynamic keys) | 16.915 | 0.748 |
| Parakeet (direct pd.DataFrame) | 22.152 | 0.024 |
| pandas (eager) | 19.015 | 0.022 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 21.233 | 0.608 |
| Parakeet (direct pd.DataFrame) | 26.724 | 0.032 |
| pandas (eager) | 22.255 | 0.023 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 8.576 | 0.783 |
| Parakeet (direct pd.DataFrame) | 11.574 | 0.015 |
| pandas (eager) | 8.183 | 0.011 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.892 | 0.293 |
| Parakeet (direct pd.DataFrame) | 4.945 | 0.007 |
| pandas (eager) | 4.779 | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.026 | 0.440 |
| Parakeet (direct pd.Series) | 3.591 | 0.004 |
| pandas (eager) | 21.152 | 0.030 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 9.245 | 0.445 |
| Parakeet (direct pd.Series) | 6.766 | 0.011 |
| pandas (eager) | 25.891 | 0.027 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.094 | 0.370 |
| pandas (eager, object str) | 17.291 | 0.021 |
| Parakeet (direct pd.Series Arrow) | 1.273 | 0.042 |
| pandas (eager, pyarrow str) | 17.798 | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 6.126 | 0.499 |
| Parakeet (direct pd.Series Float64) | 6.613 | 0.007 |
| pandas (eager) | 22.178 | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 3.062 | 0.322 |
| Parakeet (direct pd.DataFrame) | 5.806 | 0.007 |
| pandas (eager) | 23.017 | 0.028 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.366 | 0.181 |
| Python class + NumPy (eager) | 3.067 | 0.007 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 1.989 | 0.149 |
| Parakeet (Alphabet LUT) | 0.751 | 0.147 |
| Parakeet (loop, 1T) | 1.953 | 0.119 |
| NumPy (broadcast) | 13.960 | 0.015 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.606 | 0.701 |
| Parakeet (comprehension) | 0.704 | 0.468 |
| Parakeet (par.* combinators) | 0.745 | 0.456 |
| Parakeet (par.map) | 0.631 | 0.528 |
| Parakeet (for loop) | 0.724 | 0.529 |
| Numba (parallel) | 0.376 | 1.289 |
| Faiss (IndexFlatL2) | 0.117 | 0.004 |
| SciPy (cKDTree) | 11.185 | 0.013 |
| scikit-learn (brute) | 1.844 | 0.027 |
| PyKeOps | 0.095 | 5.782 |
| PyTorch (cdist) | 0.614 | 0.030 |
| NumPy | 19.664 | 0.025 |
| JAX jit (blocked GEMM) | 0.867 | 0.324 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.566 | 0.558 |
| Parakeet (par.nn helpers) | 1.694 | 0.403 |
| Parakeet (comprehension) | 1.103 | 0.344 |
| Parakeet (par.* combinators) | 1.430 | 0.407 |
| Parakeet (for loop) | 4.797 | 0.350 |
| Numba (parallel) | 0.848 | 2.171 |
| PyKeOps | 0.226 | 5.753 |
| SciPy (cdist) | 1.787 | 0.010 |
| PyTorch (cdist) | 1.446 | 0.018 |
| NumPy | 19.172 | 0.019 |
| JAX jit (blocked GEMM) | 3.481 | 0.129 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.767 | 0.002 |
| Parakeet (comprehension) | 1.867 | 0.002 |
| Parakeet (par.* combinators) | 1.881 | 0.002 |
| Parakeet (par.map) | 2.022 | 0.002 |
| Parakeet (for loop) | 1.946 | 0.002 |
| Numba (parallel) | 5.475 | 0.004 |
| Faiss (IndexFlatL2) | 1.103 | 0.003 |
| SciPy (cKDTree) | 15.070 | 0.022 |
| scikit-learn (brute) | 25.679 | 0.029 |
| PyKeOps | 2.365 | 0.005 |
| PyTorch (cdist) | 1.847 | 0.021 |
| NumPy | 377.346 | 0.352 |
| JAX jit (blocked GEMM) | 7.303 | 0.120 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.146 | 0.006 |
| Parakeet (par.nn helpers) | 5.133 | 0.005 |
| Parakeet (comprehension) | 3.995 | 0.005 |
| Parakeet (par.* combinators) | 5.056 | 0.005 |
| Parakeet (for loop) | 20.016 | 0.019 |
| Numba (parallel) | 5.665 | 0.007 |
| PyKeOps | 4.544 | 0.007 |
| SciPy (cdist) | 96.474 | 0.099 |
| PyTorch (cdist) | 21.751 | 0.119 |
| NumPy | 393.677 | 0.405 |
| JAX jit (blocked GEMM) | 16.161 | 0.138 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.108 | 0.315 |
| Parakeet (par.nn helpers) | 2.335 | 0.338 |
| Parakeet (par.* combinators) | 13.030 | 1.128 |
| PyTorch SDPA | 0.500 | 0.005 |
| NumPy | 7.169 | 0.024 |
| JAX jit (causal SDPA) | 3.935 | 0.114 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.618 | 0.321 |
| Parakeet (par.nn helpers) | 2.544 | 0.352 |
| Parakeet (par.* combinators) | 39.239 | 0.342 |
| PyTorch (cross_entropy) | 0.574 | 0.006 |
| NumPy | 4.988 | 0.017 |
| JAX jit (blocked logsumexp) | 6.041 | 0.184 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 1.038 | 0.371 |
| Parakeet (comprehension) | 0.853 | 0.350 |
| Parakeet (NumPy broadcast) | 0.887 | 0.329 |
| Parakeet (for loop) | 1.136 | 0.329 |
| Numba (parallel) | 0.753 | 3.425 |
| Numba (serial) | 0.343 | 0.414 |
| PyTorch (scatter_add) | 0.761 | 0.001 |
| NumPy | 0.832 | 0.001 |
| JAX jit (segment sum) | 1.865 | 0.115 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.15 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`db0af8b5d152`](https://github.com/iskandr/parakeet/commit/db0af8b5d1520927fb41585328f31043de845e36).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-Q3QTWJ6Fa9hhospi6AAUXX) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-7jkCJPZYkhuGG20UcsiOF8) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-OzanozjQQM2HhiMpgyXLnu) · [local_containers](https://modal.com/apps/iskandr/main/ap-dgYSJCDDnePdhDzN3SUYsX) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-xa2O23sgH4KDtY0Yfo8iXY) · [index_networks](https://modal.com/apps/iskandr/main/ap-TNtPVBRVHq71thTNgnOJAA) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-YKyyRnLOAJazZUymsHcMPt) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-iSpN3zABpbmn0Moz4Jtpgh) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-PKn5BxdJUGY1peYCmeVNWR) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-R9XhA1ltKdCu24kfmMKdHX) · [torch_interop](https://modal.com/apps/iskandr/main/ap-1fj5uSQIGZ8EUEUkWBNt6L) · [nanogpt](https://modal.com/apps/iskandr/main/ap-8QcddCjODizEqASX78txBf) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-uwxnhF0ZanXLOpIQebNsBY)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-rKuBDtL2sUlHpuGGLZYQIP) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-2v8G30mCWxRzfJuv1erymz) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-lmCsD45RrSrdrtM0Jqkgvo) · [local_containers](https://modal.com/apps/iskandr/main/ap-1bl2j4zSLMoKYiXkHomvuY) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-St9jBYk6zfvagz6NB4NYuN) · [index_networks](https://modal.com/apps/iskandr/main/ap-bal5W7jiPLxvmdSfaKYa66) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-wHbvP1lcMaRJ7KIufzv8xo) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-NebHQ4RUSNSFH3ObPOuhUa) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-amzXe83EJrFOPxUO5sTUb2) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-gjsXpG9smWoX5eLcJFtSCy) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-KmjXOtNEjKaoy7z5bufGAQ) · [torch_interop](https://modal.com/apps/iskandr/main/ap-aTWWyFhped2YHItFOd1qKz) · [nanogpt](https://modal.com/apps/iskandr/main/ap-76vvQmS4YPhEurZuS8Kmev) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-rVlPjNbvz9B4vNEeQnLKKb)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.15/benchmarks)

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
| Parakeet (planned) | 0.239 | 0.627 | 0.861 | 0.437 |
| Parakeet (source order) | 213.716 | 6.478 | 1.363 | 0.175 |
| JAX jit (factored) | 0.325 | 0.940 | 0.282 | 0.124 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.217 | 0.525 | 0.573 | 0.186 |
| Parakeet (source order) | 0.838 | 0.420 | 0.414 | 0.164 |
| JAX jit (factored) | 0.312 | 0.145 | 0.199 | 0.048 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.198 | 0.365 | 0.589 | 0.201 |
| Parakeet (source order) | 1.081 | 0.654 | 0.479 | 0.185 |
| JAX jit (factored) | 0.488 | 0.460 | 0.193 | 0.059 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.321 | 2.567 | 0.577 | 0.493 |
| JAX jit (sorted segment reductions) | 0.408 | 4.191 | 0.276 | 0.355 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.659 | 1.564 | 0.369 | 0.479 |
| JAX jit (rolling hyperplanes) | 2.707 | 3.527 | 0.188 | 0.384 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.723 | 1.575 | 0.525 | 0.558 |
| Parakeet (Arrow input) | 6.498 | 5.131 | 0.363 | 0.236 |
| pandas Categorical | — | 0.044 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.323 | 1.074 | 0.293 | 0.178 |
| JAX jit (static dictionary) | 0.260 | 0.280 | 0.136 | 0.098 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.236 | 0.915 | 0.306 | 0.390 |
| JAX jit (packed gather) | 0.170 | 0.533 | 0.111 | 0.116 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.459 | 17.982 | 0.013 | 0.604 |
| PyTorch eager | 0.328 | 3.626 | 0.001 | 0.005 |
| torch.compile | 0.312 | 0.598 | 1.052 | 2.544 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 7.287 | 2.354 | 1.474 | 0.554 |
| PyTorch eager | 0.048 | 0.487 | 0.114 | 0.032 |
| torch.compile | 0.084 | 0.346 | 3.807 | 16.356 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.512 | 2.348 | 1.615 | 0.986 |
| xarray with CuPy | 0.482 | — | 0.327 | — |
| xarray with NumPy | — | 3.436 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.927 | 2.224 | 0.516 | 1.137 |
| xarray with CuPy | 0.723 | — | 0.116 | — |
| xarray with NumPy | — | 9.899 | — | 0.020 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.376 | 1.792 | 0.515 | 0.288 |
| CuPy sparse | 0.590 | — | 11.254 | — |
| SciPy sparse | — | 5.964 | — | 0.007 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 2.799 | 1.260 | 0.625 | 0.311 |
| CuPy | 1.755 | — | 7.464 | — |
| Parakeet (Arrow batch to result) | 4.250 | 1.968 | 0.005 | 0.004 |
| NumPy | — | 0.603 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.28.15/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 11.288 | 15.946 | 3.589 | 0.717 |
| CuPy | 1.579 | — | 10.574 | — |
| NumPy | — | 3.586 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->
