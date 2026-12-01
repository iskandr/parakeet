# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.2 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.2) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.199 | 422.601 | 0.743 | 1.155 |
| Parakeet (comprehension) | 30.221 | 437.369 | 0.625 | 0.879 |
| Parakeet (par.* combinators) | 32.438 | 426.634 | 0.635 | 0.828 |
| Parakeet (par.map) | 30.208 | 437.284 | 0.258 | 0.823 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.400 | — | 0.255 | — |
| torch.compile | 17.780 | — | 6.434 | — |
| torch.compile (broadcast) | 74.380 | — | 6.973 | — |
| JAX jit | 130.109 | — | 0.377 | — |
| JAX jit (blocked GEMM) | 24.562 | 739.968 | 2.141 | 1.262 |
| Faiss (IndexFlatL2) | 16.382 | 1,242.226 | 0.107 | 1.209 |
| PyKeOps | 42.694 | 1,221.307 | 0.170 | 6.258 |
| Numba (parallel) | — | 1,629.731 | — | 2.909 |
| SciPy (cKDTree) | — | 2,861.017 | — | 3.264 |
| scikit-learn (brute) | — | 10,200.200 | — | 10.327 |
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
| Parakeet (NumPy style) · untiled | 7.806 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.170 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.818 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.183 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.422 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.224 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.432 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.234 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 101.206 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.465 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 101.224 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.471 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.061 | 2,004.285 | 1.880 | 2.477 |
| Parakeet (par.nn helpers) | 68.066 | 1,930.472 | 0.352 | 2.328 |
| Parakeet (comprehension) | 67.882 | 1,473.592 | 0.998 | 1.882 |
| Parakeet (par.* combinators) | 68.075 | 1,901.041 | 0.346 | 2.273 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.759 | — | 0.090 | — |
| torch.compile | 34.788 | — | 4.025 | — |
| torch.compile (broadcast) | 91.685 | — | 3.255 | — |
| JAX jit | 148.379 | — | 6.025 | — |
| JAX jit (blocked GEMM) | 48.956 | 5,052.471 | 1.640 | 5.903 |
| PyKeOps | 46.497 | 2,399.896 | 0.146 | 7.220 |
| Numba (parallel) | — | 2,366.630 | — | 4.171 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.743 | 3,018.289 | 2.311 | 3.349 |
| Parakeet (par.nn helpers) | 27.724 | 3,020.637 | 0.369 | 3.420 |
| Parakeet (par.* combinators) | 46.103 | 5,629.456 | 2.844 | 6.718 |
| CuPy | 122.875 | — | 5.140 | — |
| PyTorch SDPA | 12.877 | 254.499 | 0.070 | 0.239 |
| torch.compile | 12.906 | — | 0.137 | — |
| JAX jit | 22.317 | — | 3.599 | — |
| JAX jit (causal SDPA) | 22.465 | 2,102.889 | 0.523 | 2.183 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.475 | 20.698 | 0.438 | 0.547 |
| Parakeet (comprehension) | 13.466 | 24.542 | 0.392 | 0.301 |
| Parakeet (NumPy broadcast) | 13.476 | 25.001 | 0.294 | 0.299 |
| Parakeet (for loop) | 13.473 | 22.151 | 0.339 | 0.302 |
| CuPy | 26.356 | — | 0.896 | — |
| PyTorch (scatter_add) | 26.330 | 84.200 | 0.073 | 0.101 |
| torch.compile | 13.237 | — | 0.978 | — |
| JAX jit | 13.113 | — | 0.165 | — |
| JAX jit (segment sum) | 25.279 | 64.912 | 0.154 | 0.167 |
| Numba (parallel) | — | 15.633 | — | 2.406 |
| Numba (serial) | — | 42.816 | — | 0.404 |
| NumPy | — | 120.527 | — | 0.120 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 25.808 | 0.915 |
| Parakeet (pure BFS, multicore) | 11.746 | 0.969 |
| Parakeet (BFS->DFS, 1T) | 26.213 | 1.061 |
| Parakeet (BFS->DFS, multicore) | 13.306 | 1.167 |
| scikit-learn (HistGB) | 67.645 | 0.120 |
| LightGBM (1 tree) | 4.246 | 0.035 |
| XGBoost (hist, 1 tree) | 3.565 | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.835 | 0.011 |
| Parakeet (pure BFS, multicore) | 6.914 | 0.007 |
| Parakeet (BFS->DFS, 1T) | 10.514 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 7.054 | 0.008 |
| scikit-learn (HistGB) | 55.963 | 0.072 |
| LightGBM (1 tree) | 8.041 | 0.028 |
| XGBoost (hist, 1 tree) | 3.931 | 0.012 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.537 | 7,796.397 | 1.605 | 8.513 |
| Parakeet (par.nn helpers) | 37.547 | 7,913.899 | 0.257 | 8.242 |
| Parakeet (par.* combinators) | Unsupported | 136,085.172 | — | 153.198 |
| CuPy | 74.802 | — | 0.624 | — |
| PyTorch (cross_entropy) | 19.486 | 776.999 | 0.022 | 0.888 |
| torch.compile | 12.518 | — | 1.823 | — |
| JAX jit | 15.101 | — | 4.869 | — |
| JAX jit (blocked logsumexp) | 21.566 | 1,679.126 | 1.269 | 1.779 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.275 | 28.638 | 0.669 | 0.216 | 0 | 0 | — |
| Parakeet functional FP32 | 5.275 | 43.357 | 14.630 | 11.193 | 1e-07 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 4.405 | — | 11.326 | — | 7.7e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.905 | — | 12.885 | — | 7.6e-05 | — | 112 |
| torch.compile FP32 | 2.870 | 16.236 | 15.752 | 28.827 | 6.3e-08 | 1e-07 | — |
| torch.compile TF32 | 2.680 | — | 5.645 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 3.129 | — | 9.614 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.009 | 35.198 | 39.536 | 1.642 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.750 | — | 13.459 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.630 | 29.797 | 11.154 | 0.835 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.234 | — | 5.015 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 56.376 | — | 10.979 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.494 | 242.904 | 0.246 | 0.556 | 0 | 0 | — |
| Parakeet functional FP32 | 26.238 | 375.173 | 23.798 | 31.189 | 2.6e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 10.385 | — | 17.722 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 12.178 | — | 24.257 | — | 7.8e-05 | — | 208 |
| torch.compile FP32 | 8.513 | 137.862 | 15.572 | 17.716 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.170 | — | 11.593 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.357 | — | 11.475 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.753 | 264.502 | 53.032 | 1.287 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.380 | — | 17.836 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.707 | 259.423 | 15.598 | 1.148 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.758 | — | 7.479 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 332.669 | — | 26.594 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.827 | 936.299 | 0.115 | 1.633 | 0 | 0 | — |
| Parakeet functional FP32 | 108.001 | 1,706.086 | 46.743 | 52.068 | 2.4e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 31.977 | — | 38.035 | — | 8.2e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 34.611 | — | 50.576 | — | 8.2e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 44.777 | 780.442 | 23.861 | 30.447 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.060 | — | 20.948 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.809 | — | 0.030 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 45.140 | 1,105.139 | 50.866 | 2.439 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.027 | — | 20.873 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.850 | 1,204.716 | 18.204 | 2.576 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 17.464 | — | 8.775 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,602.918 | — | 53.451 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.2/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.945 | 0.641 |
| Parakeet TF32 PTX | 11.953 | 29.903 |
| Parakeet TF32 NVRTC | 9.405 | 27.823 |
| Parakeet TF32 nvcc | 9.550 | 27.827 |
| torch.compile FP32 | 8.349 | 14.491 |
| torch.compile TF32 | 4.217 | 8.537 |
| torch.compile SDPA TF32 | 4.450 | 7.964 |
| JAX jit FP32 | 13.271 | 50.914 |
| JAX jit TF32 | 6.592 | 16.852 |
| JAX tuned (QKV + SDPA) FP32 | 10.146 | 14.818 |
| JAX tuned (QKV + SDPA) TF32 | 5.440 | 6.696 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.863 | 1,296.835 | 0.481 | 3.062 |
| Parakeet (2D comprehension) | 24.739 | 1,036.548 | 0.319 | 1.322 |
| PyTorch (CUDA eager) | 301.852 | — | 0.403 | — |
| PyTorch (CUDA torch.compile) | 18.071 | — | 98.115 | — |
| JAX (CUDA jit) | 29.421 | — | 6.286 | — |
| Numba (parallel) | — | 1,034.213 | — | 1.891 |
| PyTorch (shifted stencil) | — | 16,601.092 | — | 17.032 |
| JAX (jit shifted stencil) | — | 2,201.964 | — | 3.349 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 50.869 | 784.866 | 1.931 | 1.269 |
| Parakeet (online parfor, O(N) mem) | 1,169.922 | 1,202.626 | 1.488 | 1.446 |
| PyTorch (CUDA eager) | 46.656 | — | 0.290 | — |
| PyTorch (CUDA torch.compile) | 16.461 | — | 26.251 | — |
| JAX (CUDA jit) | 12.441 | — | 3.189 | — |
| SciPy (cdist + logsumexp) | — | 23,598.297 | — | 23.031 |
| Numba (parallel online) | — | 1,250.056 | — | 3.368 |
| PyTorch (cdist + logsumexp) | — | 2,738.088 | — | 2.761 |
| JAX (jit + logsumexp) | — | 1,345.373 | — | 1.504 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. The NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.505 | 641.597 | 0.296 | 0.875 |
| Parakeet (NumPy vectorized) | 11.582 | 639.093 | 0.490 | 1.071 |
| PyTorch (CUDA eager) | 873.117 | — | 0.878 | — |
| JAX (CUDA jit) | 34.666 | — | 0.193 | — |
| NumPy (vectorized RK4) | — | 33,775.998 | — | 37.617 |
| Numba (parallel) | — | 613.448 | — | 1.242 |
| PyTorch (vectorized RK4) | — | 10,676.097 | — | 10.085 |
| JAX (jit + fori_loop) | — | 4,908.691 | — | 5.094 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,614.922 | 1,077.301 | 1.692 | 1.366 |
| Parakeet (par.value_and_grad) | 75.299 | 3,359.246 | 0.774 | 4.057 |
| Parakeet (closed-form grad) | 72.950 | 3,062.885 | 0.745 | 3.459 |
| PyTorch (CUDA autograd) | 35.241 | — | 0.175 | — |
| JAX (CUDA jit + value_and_grad) | 31.400 | — | 0.428 | — |
| NumPy (vectorized GD) | — | 2,567.622 | — | 2.673 |
| Numba (parallel) | — | 1,112.114 | — | 2.656 |
| PyTorch (autograd GD) | — | 7,210.841 | — | 7.071 |
| JAX (jit + value_and_grad) | — | 5,048.104 | — | 4.801 |
| scikit-learn (L-BFGS solver) | — | 614.255 | — | 0.706 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

The CPU suite measures sparse PageRank and independent dynamic-programming problems for DTW and Viterbi decoding.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/diverse_algorithms.py#L422) · Comparators [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/diverse_suite.py#L138)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)

![Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 25.912 | 0.641 |
| Parakeet (comprehension) | 19.883 | 0.349 |
| Parakeet (loop, 1T) | 19.692 | 0.333 |
| SciPy (scipy.sparse CSR) | 59.381 | 0.058 |
| Numba (parallel) | 38.052 | 1.234 |
| PyTorch (sparse CSR mm) | 22.952 | 0.063 |
| JAX (jit segment_sum) | 158.164 | 0.414 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 1.823 | 0.256 |
| Parakeet (loop, 1T) | 28.456 | 0.254 |
| Numba (parallel) | 2.190 | 1.208 |
| NumPy (anti-diagonal batched) | 1,066.414 | 1.080 |
| PyTorch (anti-diagonal batched) | 169.515 | 0.160 |
| JAX (vmap + lax.scan) | 61.418 | 0.430 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 2.793 | 0.297 |
| NumPy (batched vectorized) | 396.074 | 0.391 |
| Numba (parallel) | 2.858 | 1.684 |
| PyTorch (batched vectorized) | 69.630 | 0.074 |
| JAX (jit + lax.scan) | 35.794 | 0.248 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.296 | 17.957 | 0.362 | 2.452 |
| Parakeet (par.map) | 0.301 | — | 0.270 | — |
| Parakeet (comprehension) | 0.297 | 12.246 | 0.263 | 0.219 |
| PyTorch (torch.compile) | 0.142 | — | 3.104 | — |
| PyTorch (eager) | 0.662 | — | 0.067 | — |
| JAX (jit) | 0.377 | — | 0.182 | — |
| Parakeet (par operators) | — | 16.745 | — | 0.243 |
| Parakeet (loop, 1T) | — | 17.743 | — | 0.219 |
| NumPy (broadcast) | — | 168.094 | — | 0.186 |
| Numba (parallel) | — | 4.654 | — | 1.233 |
| Numba (1T) | — | 89.601 | — | 0.373 |
| PyTorch (CPU) | — | 39.875 | — | 0.125 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.219 | — | 0.274 | — |
| Parakeet (comprehension) | 0.217 | 3.889 | 0.266 | 0.238 |
| JAX (jit) | 4.236 | — | 0.134 | — |
| Parakeet (par operators) | — | 4.012 | — | 0.250 |
| Parakeet (loop, 1T) | — | 95.856 | — | 0.302 |
| NumPy (vectorized) | — | 1,478.598 | — | 1.602 |
| Numba (parallel) | — | 7.236 | — | 0.675 |
| Numba (1T) | — | 88.065 | — | 0.328 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.119 | — | 0.252 | — |
| Parakeet (NumPy) | 2.353 | 24.516 | 1.786 | 0.587 |
| Parakeet (comprehension) | Unsupported | 3.864 | — | 0.270 |
| PyTorch (torch.compile) | 0.493 | — | 1.231 | — |
| JAX (jit) | 0.431 | — | 1.498 | — |
| Parakeet (par operators) | — | 2.889 | — | 0.246 |
| Parakeet (loop, 1T) | — | 63.453 | — | 0.325 |
| NumPy (broadcast) | — | 1,081.409 | — | 1.135 |
| Numba (parallel) | — | 4.295 | — | 0.588 |
| PyTorch (broadcast) | — | 108.136 | — | 0.100 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.959 | 18.661 | 0.466 | 0.426 |
| Parakeet (par.parfor) | 27.743 | — | 0.312 | — |
| Parakeet (comprehension) | 0.760 | 18.799 | 0.324 | 0.364 |
| PyTorch (torch.compile) | 0.326 | — | 4.275 | — |
| JAX (jit) | 2.130 | — | 0.067 | — |
| Parakeet (par operators) | — | 10.695 | — | 0.322 |
| Parakeet (loop, 1T) | — | 60.226 | — | 0.359 |
| NumPy (slicing) | — | 34.230 | — | 0.029 |
| Numba (parallel) | — | 9.639 | — | 0.561 |
| PyTorch (conv2d) | — | 57.177 | — | 0.085 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.380 | — | 0.264 | — |
| JAX (associative_scan) | 0.832 | — | 1.472 | — |
| Parakeet (parallel scan) | — | 16.393 | — | 0.244 |
| Parakeet (SciPy lfilter) | — | 2.511 | — | 0.237 |
| Parakeet (1T) | — | 33.924 | — | 0.215 |
| SciPy (lfilter) | — | 61.849 | — | 0.064 |
| Numba (1T) | — | 20.975 | — | 0.167 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.082 | 12.802 | 0.747 | 0.525 |
| Parakeet (comprehension) | 4.077 | 13.596 | 0.662 | 0.533 |
| PyTorch (torch.compile) | 0.443 | — | 1.918 | — |
| JAX (jit) | 0.858 | — | 0.453 | — |
| Parakeet (loop, 1T) | — | 314.202 | — | 0.561 |
| NumPy (matmul + add.at) | — | 133.828 | — | 0.132 |
| Numba (parallel) | — | 13.515 | — | 3.358 |
| PyTorch (cdist + scatter) | — | 22.052 | — | 0.045 |
| scikit-learn (KMeans, 1 iter) | — | 62.907 | — | 0.107 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.2/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.945 | — | 0.739 |
| Parakeet (Myers, 1T) | — | 4.721 | — | 0.238 |
| Parakeet (naive DP, multicore) | — | 5.337 | — | 0.283 |
| edlib (C++ Myers) | — | 7.785 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.035 | — | 0.005 |
| Numba (parallel) | — | 0.826 | — | 2.903 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.643 | — | 1.380 | — |
| PyTorch (torch.compile float32) | 0.767 | — | 2.624 | — |
| Parakeet (tiled, multicore) | — | 39.364 | — | 1.883 |
| Parakeet (tiled, 1T) | — | 57.085 | — | 0.498 |
| Parakeet (naive loop, 1T) | — | 71.246 | — | 0.282 |
| RDKit (C++ BulkTanimoto) | — | 309.118 | — | 0.307 |
| Numba (parallel) | — | 3.474 | — | 0.963 |
| SciPy (cdist jaccard) | — | 8,034.518 | — | 7.790 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.987 | 9.299 | 0.797 | 0.054 |
| Parakeet (par.map, multicore) | — | 1.487 | — | 5.215 |
| Parakeet (comprehension, multicore) | — | 1.338 | — | 4.134 |
| Parakeet (naive loop, 1T) | — | 15.542 | — | 2.611 |
| NumPy (batched SVD) | — | 28.244 | — | 0.029 |
| Biotite (batched f32) | — | 26.526 | — | 0.028 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 22.159 | — | 0.458 | — |
| PyTorch (scatter_add) | 0.902 | — | 0.029 | — |
| Parakeet (scatter, multicore) | — | 18.361 | — | 0.372 |
| Parakeet (scatter, 1T) | — | 21.894 | — | 0.261 |
| Parakeet (naive loop, 1T) | — | 21.464 | — | 0.307 |
| NumPy (6× bincount) | — | 37.723 | — | 0.040 |
| Numba (1T) | — | 7.265 | — | 0.297 |
| Numba (parallel) | — | 90.359 | — | 3.565 |
| PyTorch (scatter) | — | 18.133 | — | 0.025 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | Unsupported | 1.339 | — | 0.395 |
| Parakeet (par.parfor) | 0.277 | 1.271 | 0.405 | 0.306 |
| Parakeet (NumPy) | 0.481 | 6.682 | 2.811 | 2.606 |
| PyTorch (torch.compile) | 0.097 | — | 2.507 | — |
| JAX (jit) | 0.325 | — | 0.431 | — |
| Parakeet (loop, 1T) | — | 10.526 | — | 0.324 |
| NumPy (broadcast) | — | 32.052 | — | 0.036 |
| Biotite (dihedral) | — | 42.299 | — | 0.048 |
| Numba (parallel) | — | 1.216 | — | 0.975 |
| PyTorch (vectorized) | — | 11.794 | — | 0.018 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.686 | — | 0.449 | — |
| Parakeet (filter_pairs) | 2.015 | — | 0.364 | — |
| PyTorch (cdist + nonzero) | 0.888 | — | 0.036 | — |
| Parakeet (cell list, multicore) | — | 1.702 | — | 0.828 |
| Parakeet (filtered comprehension) | — | 1.947 | — | 0.326 |
| Parakeet (par.filter_pairs) | — | 3.004 | — | 0.288 |
| Parakeet (loop, 1T) | — | 15.408 | — | 0.292 |
| SciPy (cKDTree.query_pairs) | — | 5.596 | — | 0.006 |
| Biotite (CellList) | — | 8.052 | — | 0.013 |
| Numba (parallel O(N^2)) | — | 4.717 | — | 1.415 |
| SciPy (cdist full matrix) | — | 111.850 | — | 0.113 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 2.196 | 0.390 |
| Parakeet (traceback, multicore) | 1.652 | 0.671 |
| Parakeet (traceback, 1T) | 15.085 | 0.608 |
| Biopython (C PairwiseAligner) | 15.407 | 0.017 |
| Biotite (Cython align_optimal) | 23.942 | 0.026 |
| parasail (C SIMD) | 13.359 | 0.014 |
| Numba (parallel) | 1.376 | 1.438 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.552 | 0.586 |
| Parakeet (c, 1T) | 10.275 | 0.547 |
| minimap2 (mappy, multithreaded) | 94.952 | 0.104 |
| minimap2 (mappy, 1T) | 1,263.299 | 1.411 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 197.716 | 0.622 |
| Parakeet (read comprehension) | 201.164 | 0.736 |
| Parakeet (rolling loop, 1T) | 554.181 | 0.949 |
| Numba (parallel rolling) | 527.649 | 4.087 |
| Biotite (KmerAlphabet) | 5,493.633 | 10.294 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 10.666 | 0.775 |
| Parakeet (k-mer + EM, multicore) | 134.328 | 0.739 |
| Parakeet (rolling EC + EM, 1T) | 79.211 | 0.721 |
| salmon quant (C++ CLI, multithreaded) | 1,017.138 | 1.017 |
| minimap2 (mappy, multithreaded) + EM | 3,245.258 | 3.533 |
| Numba (parallel EC + EM) | 67.913 | 4.780 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.767 | 1.743 |
| Parakeet (1T) | 24.894 | 0.029 |
| Numba (parallel, 32T) | 10.718 | 13.217 |
| isovar (openvax Python) | 15,411.062 | 15.640 |
| Python (pure reference) | 2,452.553 | 2.458 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.2/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 2.036 | 0.595 |
| Parakeet (pandas, dense keys) | 4.173 | 1.016 |
| Parakeet (SeriesGroupBy .agg) | 3.446 | 0.718 |
| Parakeet (pandas, dynamic keys) | 49.922 | 0.894 |
| Parakeet (direct pd.DataFrame) | 53.481 | 0.061 |
| pandas (eager) | 13.171 | 0.020 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 49.831 | 0.773 |
| Parakeet (direct pd.DataFrame) | 55.981 | 0.076 |
| pandas (eager) | 15.331 | 0.022 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 14.071 | 0.935 |
| Parakeet (direct pd.DataFrame) | 17.842 | 0.029 |
| pandas (eager) | 8.056 | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.346 | 0.352 |
| Parakeet (direct pd.DataFrame) | 6.498 | 0.007 |
| pandas (eager) | 4.914 | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.156 | 0.557 |
| Parakeet (direct pd.Series) | 4.345 | 0.005 |
| pandas (eager) | 20.953 | 0.034 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 25.130 | 0.625 |
| Parakeet (direct pd.Series) | 9.296 | 0.029 |
| pandas (eager) | 26.130 | 0.032 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.507 | 0.449 |
| pandas (eager, object str) | 17.869 | 0.022 |
| Parakeet (direct pd.Series Arrow) | 1.835 | 0.002 |
| pandas (eager, pyarrow str) | 18.172 | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.540 | 0.671 |
| Parakeet (direct pd.Series Float64) | 11.252 | 0.011 |
| pandas (eager) | 26.794 | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.238 | 0.389 |
| Parakeet (direct pd.DataFrame) | 8.017 | 0.009 |
| pandas (eager) | 23.787 | 0.030 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.437 | 0.215 |
| Python class + NumPy (eager) | 1.433 | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.239 | 0.181 |
| Parakeet (Alphabet LUT) | 1.003 | 0.176 |
| Parakeet (loop, 1T) | 2.705 | 0.153 |
| NumPy (broadcast) | 16.590 | 0.016 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.437 | 0.614 |
| Parakeet (comprehension) | 0.477 | 0.381 |
| Parakeet (par.* combinators) | 0.479 | 0.407 |
| Parakeet (par.map) | 0.444 | 0.378 |
| Parakeet (for loop) | 0.456 | 0.373 |
| Numba (parallel) | 0.288 | 1.085 |
| Faiss (IndexFlatL2) | 0.057 | 0.004 |
| SciPy (cKDTree) | 8.373 | 0.012 |
| scikit-learn (brute) | 1.146 | 0.021 |
| PyKeOps | 0.086 | 4.957 |
| PyTorch (cdist) | 0.340 | 0.014 |
| NumPy | 14.931 | 0.017 |
| JAX jit (blocked GEMM) | 0.615 | 0.215 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.056 | 0.454 |
| Parakeet (par.nn helpers) | 1.242 | 0.324 |
| Parakeet (comprehension) | 0.719 | 0.276 |
| Parakeet (par.* combinators) | 1.067 | 0.310 |
| Parakeet (for loop) | 2.874 | 0.310 |
| Numba (parallel) | 0.645 | 1.785 |
| PyKeOps | 0.187 | 4.759 |
| SciPy (cdist) | 1.391 | 0.007 |
| PyTorch (cdist) | 0.828 | 0.002 |
| NumPy | 15.855 | 0.013 |
| JAX jit (blocked GEMM) | 2.732 | 0.091 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.529 | 0.002 |
| Parakeet (comprehension) | 1.394 | 0.001 |
| Parakeet (par.* combinators) | 1.406 | 0.001 |
| Parakeet (par.map) | 1.400 | 0.001 |
| Parakeet (for loop) | 1.369 | 0.001 |
| Numba (parallel) | 4.172 | 0.003 |
| Faiss (IndexFlatL2) | 0.986 | 0.003 |
| SciPy (cKDTree) | 12.165 | 0.018 |
| scikit-learn (brute) | 18.294 | 0.019 |
| PyKeOps | 2.160 | 0.004 |
| PyTorch (cdist) | 1.383 | 0.016 |
| NumPy | 303.271 | 0.316 |
| JAX jit (blocked GEMM) | 5.004 | 0.096 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.150 | 0.005 |
| Parakeet (par.nn helpers) | 4.355 | 0.004 |
| Parakeet (comprehension) | 3.557 | 0.004 |
| Parakeet (par.* combinators) | 4.187 | 0.004 |
| Parakeet (for loop) | 21.400 | 0.017 |
| Numba (parallel) | 5.929 | 0.009 |
| PyKeOps | 4.294 | 0.007 |
| SciPy (cdist) | 84.434 | 0.084 |
| PyTorch (cdist) | 19.962 | 0.067 |
| NumPy | 330.897 | 0.344 |
| JAX jit (blocked GEMM) | 11.392 | 0.110 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.989 | 0.297 |
| Parakeet (par.nn helpers) | 2.094 | 0.312 |
| Parakeet (par.* combinators) | 11.039 | 0.990 |
| PyTorch SDPA | 0.350 | 0.003 |
| NumPy | 6.663 | 0.012 |
| JAX jit (causal SDPA) | 3.493 | 0.102 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.108 | 0.298 |
| Parakeet (par.nn helpers) | 2.209 | 0.320 |
| Parakeet (par.* combinators) | 45.838 | 0.309 |
| PyTorch (cross_entropy) | 0.435 | 0.004 |
| NumPy | 3.659 | 0.008 |
| JAX jit (blocked logsumexp) | 4.067 | 0.157 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.719 | 0.286 |
| Parakeet (comprehension) | 0.712 | 0.314 |
| Parakeet (NumPy broadcast) | 0.643 | 0.284 |
| Parakeet (for loop) | 0.588 | 0.284 |
| Numba (parallel) | 0.632 | 2.473 |
| Numba (serial) | 0.259 | 0.373 |
| PyTorch (scatter_add) | 0.446 | 0.001 |
| NumPy | 0.708 | 0.001 |
| JAX jit (segment sum) | 0.667 | 0.090 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.2 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`5f8c445b621d`](https://github.com/iskandr/parakeet/commit/5f8c445b621dc31925e6409901164fb5a29dd5e4).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-Uw4GFh9Deq7b6asfgnPAG7) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-zPVSBqI3mbY9Y6j2Pxg6ic) · [index_networks](https://modal.com/apps/iskandr/main/ap-sMgr1v032sEP2LA5x3zONi) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-VloXIs7Gdei4fBWaCC9s0g) · [nanogpt](https://modal.com/apps/iskandr/main/ap-mK2wMWAhJnvmlFNLD89hEZ)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-7v0fAsJcIueM0yY68lJana) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-VrPi7Xk5ly5ZpV9cJPdRKv) · [index_networks](https://modal.com/apps/iskandr/main/ap-h5R3jQX06f8yKyyuDHcyRp) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-LDfw7ViI7FXrGzkxNBQPi8) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-LCTxm4s0zycMkrRrPo76hY) · [nanogpt](https://modal.com/apps/iskandr/main/ap-m9XTKYctsgVG8KP0HAWKRx)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.2/benchmarks)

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
| Parakeet (planned) | 0.227 | 0.596 | 0.704 | 0.533 |
| Parakeet (source order) | 213.565 | 22.877 | 1.158 | 0.225 |
| JAX jit (factored) | 0.271 | 0.549 | 0.224 | 0.222 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.198 | 0.632 | 0.479 | 0.195 |
| Parakeet (source order) | 0.828 | 0.457 | 0.335 | 0.175 |
| JAX jit (factored) | 0.219 | 0.205 | 0.206 | 0.084 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.174 | 0.439 | 0.505 | 0.227 |
| Parakeet (source order) | 1.041 | 0.868 | 0.384 | 0.205 |
| JAX jit (factored) | 0.267 | 0.451 | 0.180 | 0.072 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

<!-- end measurements -->
