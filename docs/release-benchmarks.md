# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.1 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.1) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 32.074 | 516.173 | 1.025 | 1.174 |
| Parakeet (comprehension) | 30.903 | 493.522 | 0.854 | 0.864 |
| Parakeet (par.* combinators) | 32.836 | 429.710 | 0.847 | 0.866 |
| Parakeet (par.map) | 31.066 | 446.174 | 0.392 | 0.914 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.865 | — | 0.419 | — |
| torch.compile | 18.154 | — | 9.625 | — |
| torch.compile (broadcast) | 75.200 | — | 7.371 | — |
| JAX jit | 131.136 | — | 0.546 | — |
| JAX jit (blocked GEMM) | 25.378 | 696.130 | 2.692 | 1.017 |
| Faiss (IndexFlatL2) | 18.907 | 1,436.597 | 0.141 | 1.648 |
| PyKeOps | 43.183 | 1,204.041 | 0.267 | 6.362 |
| Numba (parallel) | — | 1,716.754 | — | 3.226 |
| SciPy (cKDTree) | — | 2,728.626 | — | 3.255 |
| scikit-learn (brute) | — | 12,784.899 | — | 13.059 |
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
| Parakeet (NumPy style) · untiled | 7.007 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.486 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.839 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.441 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.694 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.822 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.637 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.522 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.762 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.800 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.783 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.530 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.544 | 1,880.211 | 2.835 | 2.430 |
| Parakeet (par.nn helpers) | 68.862 | 1,888.897 | 0.494 | 2.188 |
| Parakeet (comprehension) | 68.852 | 1,628.723 | 1.368 | 1.943 |
| Parakeet (par.* combinators) | 68.670 | 1,905.521 | 0.507 | 2.234 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 86.002 | — | 0.112 | — |
| torch.compile | 35.212 | — | 5.916 | — |
| torch.compile (broadcast) | 92.743 | — | 4.476 | — |
| JAX jit | 149.332 | — | 8.586 | — |
| JAX jit (blocked GEMM) | 50.080 | 4,212.511 | 2.221 | 6.948 |
| PyKeOps | 48.027 | 2,381.548 | 0.172 | 7.629 |
| Numba (parallel) | — | 2,392.415 | — | 4.320 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.635 | 2,866.591 | 3.537 | 3.253 |
| Parakeet (par.nn helpers) | 28.610 | 2,870.168 | 0.555 | 3.175 |
| Parakeet (par.* combinators) | 47.766 | 5,867.021 | 4.220 | 7.077 |
| CuPy | 123.106 | — | 7.087 | — |
| PyTorch SDPA | 12.951 | 192.019 | 0.172 | 0.217 |
| torch.compile | 13.481 | — | 0.229 | — |
| JAX jit | 22.947 | — | 4.574 | — |
| JAX jit (causal SDPA) | 22.823 | 2,003.404 | 0.809 | 2.150 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 14.679 | 15.384 | 0.576 | 0.356 |
| Parakeet (comprehension) | 13.974 | 22.023 | 0.557 | 0.297 |
| Parakeet (NumPy broadcast) | 14.161 | 23.180 | 0.416 | 0.301 |
| Parakeet (for loop) | 14.357 | 23.344 | 0.516 | 0.305 |
| CuPy | 26.649 | — | 1.234 | — |
| PyTorch (scatter_add) | 26.871 | 69.862 | 0.133 | 0.075 |
| torch.compile | 13.615 | — | 1.715 | — |
| JAX jit | 17.112 | — | 0.306 | — |
| JAX jit (segment sum) | 25.987 | 61.044 | 0.234 | 0.146 |
| Numba (parallel) | — | 17.681 | — | 2.499 |
| Numba (serial) | — | 44.059 | — | 0.422 |
| NumPy | — | 125.011 | — | 0.126 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 26.141 | 0.951 |
| Parakeet (pure BFS, multicore) | 13.952 | 1.009 |
| Parakeet (BFS->DFS, 1T) | 28.384 | 1.184 |
| Parakeet (BFS->DFS, multicore) | 13.049 | 1.196 |
| scikit-learn (HistGB) | 71.225 | 0.138 |
| LightGBM (1 tree) | 4.575 | 0.040 |
| XGBoost (hist, 1 tree) | 3.699 | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 10.795 | 0.012 |
| Parakeet (pure BFS, multicore) | 7.505 | 0.009 |
| Parakeet (BFS->DFS, 1T) | 10.771 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 7.266 | 0.007 |
| scikit-learn (HistGB) | 60.784 | 0.082 |
| LightGBM (1 tree) | 6.651 | 0.026 |
| XGBoost (hist, 1 tree) | 4.864 | 0.033 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.366 | 11,213.639 | 2.867 | 12.332 |
| Parakeet (par.nn helpers) | 38.526 | 11,627.689 | 0.360 | 11.401 |
| Parakeet (par.* combinators) | Unsupported | 169,410.826 | — | 171.276 |
| CuPy | 75.165 | — | 0.884 | — |
| PyTorch (cross_entropy) | 19.864 | 815.834 | 0.063 | 0.943 |
| torch.compile | 12.335 | — | 2.807 | — |
| JAX jit | 15.633 | — | 5.593 | — |
| JAX jit (blocked logsumexp) | 22.365 | 1,793.703 | 2.367 | 1.981 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.612 | 184.389 | 0.620 | 0.554 | 0 | 0 | — |
| Parakeet functional FP32 | 5.136 | 131.983 | 13.532 | 11.802 | 1e-07 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.560 | — | 9.720 | — | 7.6e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.260 | — | 12.553 | — | 7.6e-05 | — | 112 |
| torch.compile FP32 | 2.461 | 98.946 | 14.057 | 28.947 | 7.1e-08 | 1e-07 | — |
| torch.compile TF32 | 2.566 | — | 7.693 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.617 | — | 8.520 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.988 | 41.062 | 37.967 | 1.826 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.282 | — | 12.955 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.103 | 39.462 | 9.125 | 0.851 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.751 | — | 5.068 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 184.407 | — | 10.848 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 14.131 | 1,100.138 | 0.040 | 1.601 | 0 | 0 | — |
| Parakeet functional FP32 | 24.584 | 981.309 | 24.628 | 29.843 | 2e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 9.391 | — | 19.405 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 11.075 | — | 25.224 | — | 7.8e-05 | — | 208 |
| torch.compile FP32 | 8.372 | 801.287 | 16.205 | 21.109 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.154 | — | 12.631 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.295 | — | 12.131 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.637 | 399.190 | 48.885 | 1.541 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.213 | — | 16.738 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.536 | 379.439 | 15.188 | 1.361 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.559 | — | 6.784 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 967.224 | — | 28.142 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.190 | 3,102.413 | 0.085 | 5.002 | 0 | 0 | — |
| Parakeet functional FP32 | 106.244 | 2,948.249 | 50.949 | 61.451 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 30.776 | — | 41.747 | — | 8.2e-05 (4 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 34.492 | — | 51.004 | — | 8.1e-05 (6 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.076 | 2,396.211 | 25.298 | 34.161 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.882 | — | 22.466 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.791 | — | 0.030 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 46.283 | 1,576.583 | 47.767 | 3.229 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 18.115 | — | 19.580 | — | 8.1e-05 (5 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.484 | 1,595.991 | 16.872 | 2.880 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 16.320 | — | 8.076 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 3,002.101 | — | 54.965 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.1/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.683 | 0.664 |
| Parakeet TF32 PTX | 11.691 | 30.233 |
| Parakeet TF32 NVRTC | 9.316 | 27.689 |
| Parakeet TF32 nvcc | 9.435 | 28.458 |
| torch.compile FP32 | 8.254 | 14.281 |
| torch.compile TF32 | 4.126 | 8.006 |
| torch.compile SDPA TF32 | 4.257 | 7.830 |
| JAX jit FP32 | 12.065 | 50.588 |
| JAX jit TF32 | 6.604 | 16.374 |
| JAX tuned (QKV + SDPA) FP32 | 10.733 | 15.304 |
| JAX tuned (QKV + SDPA) TF32 | 5.482 | 6.756 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.515 | 1,305.824 | 0.436 | 3.185 |
| Parakeet (2D comprehension) | 24.861 | 1,051.899 | 0.344 | 1.299 |
| PyTorch (CUDA eager) | 316.410 | — | 0.404 | — |
| PyTorch (CUDA torch.compile) | 16.210 | — | 100.496 | — |
| JAX (CUDA jit) | 26.244 | — | 4.777 | — |
| Numba (parallel) | — | 1,047.787 | — | 1.929 |
| PyTorch (shifted stencil) | — | 16,029.512 | — | 16.058 |
| JAX (jit shifted stencil) | — | 2,240.987 | — | 3.097 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 50.401 | 763.741 | 1.864 | 1.264 |
| Parakeet (online parfor, O(N) mem) | 1,167.417 | 1,198.248 | 1.461 | 1.453 |
| PyTorch (CUDA eager) | 48.126 | — | 0.277 | — |
| PyTorch (CUDA torch.compile) | 16.186 | — | 21.974 | — |
| JAX (CUDA jit) | 12.172 | — | 3.809 | — |
| SciPy (cdist + logsumexp) | — | 25,774.908 | — | 22.965 |
| Numba (parallel online) | — | 1,258.200 | — | 3.473 |
| PyTorch (cdist + logsumexp) | — | 2,840.024 | — | 2.962 |
| JAX (jit + logsumexp) | — | 1,800.851 | — | 1.767 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates an ensemble of Lorenz systems with fourth-order Runge–Kutta.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.397 | 681.783 | 0.252 | 0.911 |
| Parakeet (NumPy vectorized) | 457.249 | 17,527.429 | 1.452 | 19.022 |
| PyTorch (CUDA eager) | 905.611 | — | 0.906 | — |
| JAX (CUDA jit) | 35.773 | — | 0.183 | — |
| NumPy (vectorized RK4) | — | 31,478.381 | — | 31.485 |
| Numba (parallel) | — | 662.245 | — | 1.346 |
| PyTorch (vectorized RK4) | — | 10,470.010 | — | 10.745 |
| JAX (jit + fori_loop) | — | 4,969.446 | — | 5.096 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,142.225 | 1,053.274 | 1.435 | 1.402 |
| Parakeet (par.value_and_grad) | 76.417 | 2,134.428 | 0.766 | 3.509 |
| Parakeet (closed-form grad) | 72.862 | 2,038.265 | 0.731 | 2.957 |
| PyTorch (CUDA autograd) | 36.436 | — | 0.100 | — |
| JAX (CUDA jit + value_and_grad) | 32.627 | — | 0.470 | — |
| NumPy (vectorized GD) | — | 2,004.852 | — | 2.031 |
| Numba (parallel) | — | 999.892 | — | 2.314 |
| PyTorch (autograd GD) | — | 7,144.914 | — | 6.749 |
| JAX (jit + value_and_grad) | — | 4,152.560 | — | 4.770 |
| scikit-learn (L-BFGS solver) | — | 555.489 | — | 0.608 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

The CPU suite measures sparse PageRank and independent dynamic-programming problems for DTW and Viterbi decoding.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/diverse_algorithms.py#L422) · Comparators [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/diverse_suite.py#L138)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)

![Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 21.499 | 0.687 |
| Parakeet (comprehension) | 20.608 | 0.323 |
| Parakeet (loop, 1T) | 21.140 | 0.308 |
| SciPy (scipy.sparse CSR) | 54.429 | 0.060 |
| Numba (parallel) | 36.392 | 1.160 |
| PyTorch (sparse CSR mm) | 22.838 | 0.079 |
| JAX (jit segment_sum) | 162.418 | 0.405 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 1.733 | 0.267 |
| Parakeet (loop, 1T) | 30.410 | 0.274 |
| Numba (parallel) | 3.153 | 1.225 |
| NumPy (anti-diagonal batched) | 1,121.074 | 1.131 |
| PyTorch (anti-diagonal batched) | 186.368 | 0.202 |
| JAX (vmap + lax.scan) | 61.785 | 0.454 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 3.184 | 0.315 |
| NumPy (batched vectorized) | 394.825 | 0.409 |
| Numba (parallel) | 4.027 | 1.867 |
| PyTorch (batched vectorized) | 84.620 | 0.083 |
| JAX (jit + lax.scan) | 37.944 | 0.260 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.628 | 31.331 | 0.330 | 3.395 |
| Parakeet (par.map) | 0.475 | — | 0.263 | — |
| Parakeet (comprehension) | 0.468 | 33.143 | 0.254 | 0.234 |
| PyTorch (torch.compile) | 0.115 | — | 2.544 | — |
| PyTorch (eager) | 0.641 | — | 0.051 | — |
| JAX (jit) | 0.220 | — | 0.160 | — |
| Parakeet (par operators) | — | 34.788 | — | 0.263 |
| Parakeet (loop, 1T) | — | 33.601 | — | 0.245 |
| NumPy (broadcast) | — | 170.558 | — | 0.221 |
| Numba (parallel) | — | 4.337 | — | 1.218 |
| Numba (1T) | — | 89.196 | — | 0.404 |
| PyTorch (CPU) | — | 46.603 | — | 0.162 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.177 | — | 0.244 | — |
| Parakeet (comprehension) | 0.182 | 4.098 | 0.261 | 0.237 |
| JAX (jit) | 3.353 | — | 0.107 | — |
| Parakeet (par operators) | — | 4.736 | — | 0.289 |
| Parakeet (loop, 1T) | — | 91.476 | — | 0.315 |
| NumPy (vectorized) | — | 1,373.964 | — | 1.455 |
| Numba (parallel) | — | 7.651 | — | 0.706 |
| Numba (1T) | — | 88.358 | — | 0.315 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.728 | — | 0.236 | — |
| Parakeet (NumPy) | 1.974 | 22.819 | 1.737 | 0.602 |
| Parakeet (comprehension) | Unsupported | 4.330 | — | 0.301 |
| PyTorch (torch.compile) | 0.423 | — | 1.112 | — |
| JAX (jit) | 0.365 | — | 1.595 | — |
| Parakeet (par operators) | — | 2.773 | — | 0.233 |
| Parakeet (loop, 1T) | — | 61.425 | — | 0.329 |
| NumPy (broadcast) | — | 1,052.670 | — | 1.076 |
| Numba (parallel) | — | 3.822 | — | 0.605 |
| PyTorch (broadcast) | — | 113.142 | — | 0.115 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.785 | 17.278 | 0.471 | 0.430 |
| Parakeet (par.parfor) | 24.204 | — | 0.303 | — |
| Parakeet (comprehension) | 0.728 | 19.292 | 0.311 | 0.393 |
| PyTorch (torch.compile) | 0.237 | — | 3.362 | — |
| JAX (jit) | 1.672 | — | 0.060 | — |
| Parakeet (par operators) | — | 11.229 | — | 0.325 |
| Parakeet (loop, 1T) | — | 61.487 | — | 0.350 |
| NumPy (slicing) | — | 26.985 | — | 0.034 |
| Numba (parallel) | — | 10.535 | — | 0.563 |
| PyTorch (conv2d) | — | 49.610 | — | 0.117 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.243 | — | 0.258 | — |
| JAX (associative_scan) | 0.661 | — | 1.408 | — |
| Parakeet (parallel scan) | — | 15.307 | — | 0.247 |
| Parakeet (SciPy lfilter) | — | 2.806 | — | 0.259 |
| Parakeet (1T) | — | 31.914 | — | 0.225 |
| SciPy (lfilter) | — | 63.437 | — | 0.063 |
| Numba (1T) | — | 21.352 | — | 0.184 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.126 | 17.636 | 0.755 | 0.599 |
| Parakeet (comprehension) | 3.126 | 19.838 | 0.654 | 0.617 |
| PyTorch (torch.compile) | 0.420 | — | 1.692 | — |
| JAX (jit) | 0.726 | — | 0.413 | — |
| Parakeet (loop, 1T) | — | 328.059 | — | 0.615 |
| NumPy (matmul + add.at) | — | 138.000 | — | 0.167 |
| Numba (parallel) | — | 13.721 | — | 3.672 |
| PyTorch (cdist + scatter) | — | 21.834 | — | 0.049 |
| scikit-learn (KMeans, 1 iter) | — | 67.359 | — | 0.117 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.1/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.895 | — | 0.659 |
| Parakeet (Myers, 1T) | — | 4.792 | — | 0.237 |
| Parakeet (naive DP, multicore) | — | 5.048 | — | 0.284 |
| edlib (C++ Myers) | — | 7.593 | — | 0.010 |
| rapidfuzz (C++ SIMD) | — | 4.991 | — | 0.005 |
| Numba (parallel) | — | 0.763 | — | 3.065 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 3.957 | — | 1.346 | — |
| PyTorch (torch.compile float32) | 0.632 | — | 2.427 | — |
| Parakeet (tiled, multicore) | — | 35.221 | — | 2.029 |
| Parakeet (tiled, 1T) | — | 54.812 | — | 0.464 |
| Parakeet (naive loop, 1T) | — | 70.375 | — | 0.259 |
| RDKit (C++ BulkTanimoto) | — | 303.435 | — | 0.313 |
| Numba (parallel) | — | 3.650 | — | 0.849 |
| SciPy (cdist jaccard) | — | 8,371.988 | — | 7.941 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.711 | 8.485 | 0.751 | 0.056 |
| Parakeet (par.map, multicore) | — | 1.491 | — | 5.248 |
| Parakeet (comprehension, multicore) | — | 1.348 | — | 4.300 |
| Parakeet (naive loop, 1T) | — | 16.259 | — | 2.387 |
| NumPy (batched SVD) | — | 28.447 | — | 0.030 |
| Biotite (batched f32) | — | 28.622 | — | 0.030 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 22.401 | — | 0.430 | — |
| PyTorch (scatter_add) | 0.740 | — | 0.030 | — |
| Parakeet (scatter, multicore) | — | 20.316 | — | 0.368 |
| Parakeet (scatter, 1T) | — | 21.166 | — | 0.259 |
| Parakeet (naive loop, 1T) | — | 21.006 | — | 0.247 |
| NumPy (6× bincount) | — | 37.257 | — | 0.038 |
| Numba (1T) | — | 8.022 | — | 0.270 |
| Numba (parallel) | — | 68.225 | — | 3.452 |
| PyTorch (scatter) | — | 17.046 | — | 0.029 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | Unsupported | 1.332 | — | 0.374 |
| Parakeet (par.parfor) | 0.223 | 1.295 | 0.366 | 0.307 |
| Parakeet (NumPy) | 0.394 | 6.372 | 2.639 | 2.382 |
| PyTorch (torch.compile) | 0.076 | — | 2.137 | — |
| JAX (jit) | 0.200 | — | 0.428 | — |
| Parakeet (loop, 1T) | — | 10.429 | — | 0.301 |
| NumPy (broadcast) | — | 32.709 | — | 0.038 |
| Biotite (dihedral) | — | 42.440 | — | 0.044 |
| Numba (parallel) | — | 1.290 | — | 0.979 |
| PyTorch (vectorized) | — | 11.305 | — | 0.015 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.203 | — | 0.421 | — |
| Parakeet (filter_pairs) | 1.627 | — | 0.344 | — |
| PyTorch (cdist + nonzero) | 0.831 | — | 0.033 | — |
| Parakeet (cell list, multicore) | — | 1.521 | — | 0.817 |
| Parakeet (filtered comprehension) | — | 1.892 | — | 0.308 |
| Parakeet (par.filter_pairs) | — | 2.729 | — | 0.280 |
| Parakeet (loop, 1T) | — | 15.233 | — | 0.281 |
| SciPy (cKDTree.query_pairs) | — | 5.587 | — | 0.006 |
| Biotite (CellList) | — | 7.751 | — | 0.013 |
| Numba (parallel O(N^2)) | — | 4.810 | — | 1.422 |
| SciPy (cdist full matrix) | — | 96.651 | — | 0.104 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.044 | 0.340 |
| Parakeet (traceback, multicore) | 1.277 | 0.600 |
| Parakeet (traceback, 1T) | 14.457 | 0.562 |
| Biopython (C PairwiseAligner) | 15.375 | 0.017 |
| Biotite (Cython align_optimal) | 23.744 | 0.025 |
| parasail (C SIMD) | 12.677 | 0.013 |
| Numba (parallel) | 1.494 | 1.593 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.549 | 0.603 |
| Parakeet (c, 1T) | 9.834 | 0.540 |
| minimap2 (mappy, multithreaded) | 95.843 | 0.100 |
| minimap2 (mappy, 1T) | 1,310.324 | 1.447 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 178.507 | 0.611 |
| Parakeet (read comprehension) | 187.119 | 0.716 |
| Parakeet (rolling loop, 1T) | 554.993 | 0.969 |
| Numba (parallel rolling) | 534.683 | 4.032 |
| Biotite (KmerAlphabet) | 5,707.566 | 10.704 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.484 | 0.824 |
| Parakeet (k-mer + EM, multicore) | 135.268 | 0.699 |
| Parakeet (rolling EC + EM, 1T) | 78.993 | 0.709 |
| salmon quant (C++ CLI, multithreaded) | 1,012.618 | 1.031 |
| minimap2 (mappy, multithreaded) + EM | 3,342.115 | 3.168 |
| Numba (parallel EC + EM) | 70.211 | 4.955 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.531 | 1.698 |
| Parakeet (1T) | 24.880 | 0.027 |
| Numba (parallel, 32T) | 10.159 | 12.177 |
| isovar (openvax Python) | 15,220.173 | 15.111 |
| Python (pure reference) | 2,359.837 | 2.434 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.1/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.890 | 0.627 |
| Parakeet (pandas, dense keys) | 3.466 | 1.056 |
| Parakeet (SeriesGroupBy .agg) | 3.390 | 0.751 |
| Parakeet (pandas, dynamic keys) | 61.193 | 0.944 |
| Parakeet (direct pd.DataFrame) | 72.267 | 0.070 |
| pandas (eager) | 26.289 | 0.038 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 61.678 | 0.800 |
| Parakeet (direct pd.DataFrame) | 74.472 | 0.099 |
| pandas (eager) | 15.062 | 0.023 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 14.740 | 1.010 |
| Parakeet (direct pd.DataFrame) | 18.661 | 0.036 |
| pandas (eager) | 8.680 | 0.019 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.633 | 0.373 |
| Parakeet (direct pd.DataFrame) | 6.888 | 0.020 |
| pandas (eager) | 5.003 | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.174 | 0.600 |
| Parakeet (direct pd.Series) | 19.134 | 0.014 |
| pandas (eager) | 32.616 | 0.049 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 26.683 | 0.561 |
| Parakeet (direct pd.Series) | 23.938 | 0.026 |
| pandas (eager) | 36.318 | 0.034 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.577 | 0.495 |
| pandas (eager, object str) | 18.422 | 0.024 |
| Parakeet (direct pd.Series Arrow) | 2.031 | 0.003 |
| pandas (eager, pyarrow str) | 18.422 | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 12.159 | 0.629 |
| Parakeet (direct pd.Series Float64) | 13.479 | 0.014 |
| pandas (eager) | 27.000 | 0.043 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.676 | 0.471 |
| Parakeet (direct pd.DataFrame) | 9.486 | 0.010 |
| pandas (eager) | 25.173 | 0.035 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.512 | 0.234 |
| Python class + NumPy (eager) | 1.675 | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.288 | 0.186 |
| Parakeet (Alphabet LUT) | 1.087 | 0.182 |
| Parakeet (loop, 1T) | 2.822 | 0.163 |
| NumPy (broadcast) | 19.911 | 0.017 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.462 | 0.632 |
| Parakeet (comprehension) | 0.507 | 0.395 |
| Parakeet (par.* combinators) | 0.475 | 0.397 |
| Parakeet (par.map) | 0.441 | 0.385 |
| Parakeet (for loop) | 0.450 | 0.388 |
| Numba (parallel) | 0.400 | 1.222 |
| Faiss (IndexFlatL2) | 0.104 | 0.003 |
| SciPy (cKDTree) | 10.013 | 0.011 |
| scikit-learn (brute) | 1.190 | 0.024 |
| PyKeOps | 0.083 | 4.896 |
| PyTorch (cdist) | 0.365 | 0.014 |
| NumPy | 15.485 | 0.018 |
| JAX jit (blocked GEMM) | 0.545 | 0.220 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.205 | 0.461 |
| Parakeet (par.nn helpers) | 1.141 | 0.320 |
| Parakeet (comprehension) | 0.742 | 0.279 |
| Parakeet (par.* combinators) | 1.118 | 0.318 |
| Parakeet (for loop) | 3.255 | 0.314 |
| Numba (parallel) | 0.656 | 1.857 |
| PyKeOps | 0.181 | 4.939 |
| SciPy (cdist) | 1.468 | 0.007 |
| PyTorch (cdist) | 0.619 | 0.004 |
| NumPy | 17.541 | 0.016 |
| JAX jit (blocked GEMM) | 2.103 | 0.102 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.433 | 0.002 |
| Parakeet (comprehension) | 1.471 | 0.001 |
| Parakeet (par.* combinators) | 1.368 | 0.001 |
| Parakeet (par.map) | 1.416 | 0.001 |
| Parakeet (for loop) | 1.384 | 0.001 |
| Numba (parallel) | 4.211 | 0.004 |
| Faiss (IndexFlatL2) | 0.943 | 0.003 |
| SciPy (cKDTree) | 13.100 | 0.021 |
| scikit-learn (brute) | 18.260 | 0.019 |
| PyKeOps | 2.347 | 0.008 |
| PyTorch (cdist) | 1.507 | 0.038 |
| NumPy | 311.236 | 0.310 |
| JAX jit (blocked GEMM) | 5.412 | 0.089 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.548 | 0.005 |
| Parakeet (par.nn helpers) | 4.387 | 0.004 |
| Parakeet (comprehension) | 3.473 | 0.003 |
| Parakeet (par.* combinators) | 4.209 | 0.004 |
| Parakeet (for loop) | 19.966 | 0.018 |
| Numba (parallel) | 6.199 | 0.008 |
| PyKeOps | 4.281 | 0.007 |
| SciPy (cdist) | 88.749 | 0.089 |
| PyTorch (cdist) | 21.984 | 0.061 |
| NumPy | 362.539 | 0.341 |
| JAX jit (blocked GEMM) | 12.372 | 0.119 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.449 | 0.322 |
| Parakeet (par.nn helpers) | 2.072 | 0.310 |
| Parakeet (par.* combinators) | 13.493 | 1.069 |
| PyTorch SDPA | 0.618 | 0.004 |
| NumPy | 5.969 | 0.034 |
| JAX jit (causal SDPA) | 3.406 | 0.113 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.248 | 0.303 |
| Parakeet (par.nn helpers) | 2.352 | 0.320 |
| Parakeet (par.* combinators) | 35.563 | 0.290 |
| PyTorch (cross_entropy) | 0.379 | 0.004 |
| NumPy | 3.741 | 0.012 |
| JAX jit (blocked logsumexp) | 3.963 | 0.150 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.654 | 0.293 |
| Parakeet (comprehension) | 0.638 | 0.311 |
| Parakeet (NumPy broadcast) | 0.658 | 0.300 |
| Parakeet (for loop) | 0.694 | 0.278 |
| Numba (parallel) | 0.667 | 2.639 |
| Numba (serial) | 0.299 | 0.447 |
| PyTorch (scatter_add) | 0.530 | 0.001 |
| NumPy | 0.791 | 0.001 |
| JAX jit (segment sum) | 0.956 | 0.110 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.1 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`2042b200de6e`](https://github.com/iskandr/parakeet/commit/2042b200de6e82e1fb02a27095b8471c28594067).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-WAiLbsgI8BPbnwpsDCbDP5) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-qZMfg1mlgOhn4y2rCCYZNe) · [index_networks](https://modal.com/apps/iskandr/main/ap-zUpuCXxs3cF7PeN5UzBMyP) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-JjfBDTw4IqykqvEyGFW2Pj) · [nanogpt](https://modal.com/apps/iskandr/main/ap-7NuDlyCqeIAe2JfFWl33sm)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-QBZotskqn5mn9QijrJxlrk) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-8XO7cpwBgoKqrroeeaftIA) · [index_networks](https://modal.com/apps/iskandr/main/ap-GYnN38Y4r7HAGMaXY120ic) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-zVmqsmOt372H8202S9NsLR) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-8yuHJtKMKrkKwhjgZh2yjj) · [nanogpt](https://modal.com/apps/iskandr/main/ap-EYQNSPwvt9Iy488BuZj08l)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.1/benchmarks)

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
| Parakeet (planned) | 0.228 | 0.359 | 0.731 | 0.374 |
| Parakeet (source order) | 213.572 | 3.479 | 1.222 | 0.147 |
| JAX jit (factored) | 0.235 | 0.656 | 0.252 | 0.114 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.200 | 0.531 | 0.545 | 0.153 |
| Parakeet (source order) | 0.822 | 0.534 | 0.352 | 0.139 |
| JAX jit (factored) | 0.153 | 0.127 | 0.180 | 0.049 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.171 | 0.512 | 0.540 | 0.174 |
| Parakeet (source order) | 1.046 | 0.715 | 0.414 | 0.160 |
| JAX jit (factored) | 0.174 | 0.343 | 0.194 | 0.052 |

<!-- end measurements -->
