# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.9 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.9) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.284 | 417.134 | 0.779 | 1.113 |
| Parakeet (comprehension) | 30.259 | 431.619 | 0.642 | 0.862 |
| Parakeet (par.* combinators) | 32.478 | 417.324 | 0.644 | 0.840 |
| Parakeet (par.map) | 30.285 | 467.265 | 0.271 | 0.837 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.336 | — | 0.267 | — |
| torch.compile | 18.013 | — | 6.888 | — |
| torch.compile (broadcast) | 75.416 | — | 6.961 | — |
| JAX jit | 130.474 | — | 0.398 | — |
| JAX jit (blocked GEMM) | 25.734 | 1,395.844 | 2.179 | 1.977 |
| Faiss (IndexFlatL2) | 16.386 | 1,262.072 | 0.115 | 1.304 |
| PyKeOps | 42.799 | 1,315.966 | 0.174 | 7.483 |
| Numba (parallel) | — | 1,621.033 | — | 2.930 |
| SciPy (cKDTree) | — | 2,952.579 | — | 3.222 |
| scikit-learn (brute) | — | 10,666.897 | — | 10.738 |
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
| Parakeet (NumPy style) · untiled | 7.923 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.188 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.933 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.204 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.225 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.246 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.250 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.255 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.308 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.473 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.342 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.475 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.445 | 2,190.127 | 1.888 | 2.688 |
| Parakeet (par.nn helpers) | 68.271 | 2,266.718 | 0.358 | 2.533 |
| Parakeet (comprehension) | 67.947 | 1,940.588 | 1.009 | 2.370 |
| Parakeet (par.* combinators) | 68.264 | 2,157.511 | 0.364 | 2.556 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.750 | — | 0.091 | — |
| torch.compile | 34.917 | — | 4.110 | — |
| torch.compile (broadcast) | 92.557 | — | 3.255 | — |
| JAX jit | 148.518 | — | 6.219 | — |
| JAX jit (blocked GEMM) | 48.961 | 6,891.084 | 1.691 | 9.128 |
| PyKeOps | 46.577 | 2,615.618 | 0.144 | 8.528 |
| Numba (parallel) | — | 2,516.868 | — | 4.767 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.819 | 3,257.620 | 2.396 | 3.576 |
| Parakeet (par.nn helpers) | 27.795 | 3,364.176 | 0.387 | 3.614 |
| Parakeet (par.* combinators) | 46.345 | 6,933.550 | 2.936 | 8.375 |
| CuPy | 122.915 | — | 5.340 | — |
| PyTorch SDPA | 12.985 | 273.457 | 0.088 | 0.389 |
| torch.compile | 13.163 | — | 0.129 | — |
| JAX jit | 22.335 | — | 3.676 | — |
| JAX jit (causal SDPA) | 22.596 | 2,435.378 | 0.562 | 2.570 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.533 | 17.048 | 0.472 | 0.373 |
| Parakeet (comprehension) | 13.495 | 16.133 | 0.439 | 0.304 |
| Parakeet (NumPy broadcast) | 13.503 | 14.766 | 0.311 | 0.308 |
| Parakeet (for loop) | 13.495 | 16.715 | 0.364 | 0.313 |
| CuPy | 26.355 | — | 1.005 | — |
| PyTorch (scatter_add) | 26.349 | 87.334 | 0.075 | 0.094 |
| torch.compile | 13.231 | — | 1.026 | — |
| JAX jit | 13.216 | — | 0.197 | — |
| JAX jit (segment sum) | 25.439 | 59.838 | 0.169 | 0.160 |
| Numba (parallel) | — | 13.932 | — | 2.658 |
| Numba (serial) | — | 42.744 | — | 0.450 |
| NumPy | — | 141.207 | — | 0.136 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 24.230 | 0.898 |
| Parakeet (pure BFS, multicore) | 12.884 | 0.947 |
| Parakeet (BFS->DFS, 1T) | 27.552 | 1.083 |
| Parakeet (BFS->DFS, multicore) | 13.861 | 1.114 |
| scikit-learn (HistGB) | 70.659 | 0.120 |
| LightGBM (1 tree) | 5.095 | 0.035 |
| XGBoost (hist, 1 tree) | 3.932 | 0.018 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 10.314 | 0.011 |
| Parakeet (pure BFS, multicore) | 8.551 | 0.010 |
| Parakeet (BFS->DFS, 1T) | 11.043 | 0.014 |
| Parakeet (BFS->DFS, multicore) | 7.727 | 0.007 |
| scikit-learn (HistGB) | 59.221 | 0.067 |
| LightGBM (1 tree) | 6.792 | 0.026 |
| XGBoost (hist, 1 tree) | 3.656 | 0.024 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.602 | 9,467.854 | 1.766 | 12.310 |
| Parakeet (par.nn helpers) | 37.645 | 10,990.439 | 0.276 | 11.211 |
| Parakeet (par.* combinators) | 86.744 | 157,344.482 | 1.743 | 159.229 |
| CuPy | 74.875 | — | 0.681 | — |
| PyTorch (cross_entropy) | 19.473 | 858.961 | 0.022 | 0.978 |
| torch.compile | 12.639 | — | 1.899 | — |
| JAX jit | 16.670 | — | 5.126 | — |
| JAX jit (blocked logsumexp) | 21.780 | 1,983.217 | 1.465 | 2.150 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.028 | 34.025 | 0.715 | 0.091 | 0 | 0 | — |
| Parakeet functional FP32 | 5.111 | 41.877 | 14.678 | 8.701 | 6.8e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.749 | — | 10.230 | — | 7.7e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.537 | — | 12.561 | — | 7.6e-05 | — | 112 |
| torch.compile FP32 | 2.582 | 12.166 | 15.211 | 20.219 | 4.3e-08 | 1e-07 | — |
| torch.compile TF32 | 2.599 | — | 5.345 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 2.708 | — | 8.772 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.193 | 25.708 | 39.577 | 1.369 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.346 | — | 13.297 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.057 | 24.623 | 10.177 | 0.644 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.711 | — | 5.370 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 68.063 | — | 9.412 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 14.197 | 149.615 | 0.120 | 0.426 | 0 | 0 | — |
| Parakeet functional FP32 | 24.951 | 297.103 | 25.402 | 22.626 | 2.3e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 9.544 | — | 20.534 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 11.176 | — | 26.065 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.347 | 108.853 | 17.000 | 13.889 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.284 | — | 12.963 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.472 | — | 12.678 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.699 | 198.679 | 51.262 | 1.070 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.571 | — | 17.508 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.726 | 200.326 | 15.450 | 1.010 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.345 | — | 7.216 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 329.705 | — | 23.461 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.193 | 680.573 | 0.108 | 1.678 | 0 | 0 | — |
| Parakeet functional FP32 | 107.322 | 1,475.045 | 51.336 | 44.082 | 2.4e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 30.854 | — | 42.464 | — | 8.2e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 37.446 | — | 54.952 | — | 8.2e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.416 | 479.884 | 27.207 | 22.654 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.539 | — | 29.048 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.896 | — | 0.059 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 47.259 | 828.417 | 52.874 | 1.923 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 21.509 | — | 20.244 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 45.760 | 829.654 | 18.148 | 1.914 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 19.679 | — | 9.733 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,488.678 | — | 46.992 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.9/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 11.255 | 0.515 |
| Parakeet TF32 PTX | 10.541 | 24.339 |
| Parakeet TF32 NVRTC | 8.380 | 22.782 |
| Parakeet TF32 nvcc | 8.382 | 22.761 |
| torch.compile FP32 | 8.227 | 12.108 |
| torch.compile TF32 | 3.877 | 7.562 |
| torch.compile SDPA TF32 | 3.963 | 6.918 |
| JAX jit FP32 | 9.162 | 49.158 |
| JAX jit TF32 | 4.928 | 16.208 |
| JAX tuned (QKV + SDPA) FP32 | 8.178 | 14.511 |
| JAX tuned (QKV + SDPA) TF32 | 3.876 | 6.497 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 37.019 | 1,496.018 | 0.709 | 3.523 |
| Parakeet (2D comprehension) | 26.195 | 1,225.769 | 0.456 | 1.448 |
| PyTorch (CUDA eager) | 302.188 | — | 0.436 | — |
| PyTorch (CUDA torch.compile) | 16.503 | — | 166.507 | — |
| JAX (CUDA jit) | 28.625 | — | 8.555 | — |
| Numba (parallel) | — | 1,237.429 | — | 2.288 |
| PyTorch (shifted stencil) | — | 17,500.964 | — | 16.645 |
| JAX (jit shifted stencil) | — | 2,515.291 | — | 3.264 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 67.558 | 838.121 | 3.337 | 1.474 |
| Parakeet (online parfor, O(N) mem) | 1,174.450 | 1,290.520 | 1.622 | 1.609 |
| PyTorch (CUDA eager) | 46.937 | — | 0.584 | — |
| PyTorch (CUDA torch.compile) | 20.062 | — | 44.115 | — |
| JAX (CUDA jit) | 12.741 | — | 6.788 | — |
| SciPy (cdist + logsumexp) | — | 25,805.662 | — | 26.020 |
| Numba (parallel online) | — | 1,295.386 | — | 3.869 |
| PyTorch (cdist + logsumexp) | — | 2,910.728 | — | 3.021 |
| JAX (jit + logsumexp) | — | 1,458.327 | — | 1.624 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.029 | 708.221 | 0.440 | 0.932 |
| Parakeet (NumPy vectorized) | 10.263 | 687.044 | 0.711 | 1.177 |
| PyTorch (CUDA eager) | 872.433 | — | 0.873 | — |
| JAX (CUDA jit) | 35.448 | — | 0.353 | — |
| NumPy (vectorized RK4) | — | 41,293.466 | — | 50.145 |
| Numba (parallel) | — | 629.277 | — | 1.292 |
| PyTorch (vectorized RK4) | — | 11,923.478 | — | 11.107 |
| JAX (jit + fori_loop) | — | 5,582.431 | — | 5.905 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 2,030.625 | 1,114.235 | 3.314 | 1.449 |
| Parakeet (par.value_and_grad) | 77.329 | 4,065.951 | 1.150 | 4.053 |
| Parakeet (closed-form grad) | 74.758 | 3,932.739 | 1.069 | 4.353 |
| PyTorch (CUDA autograd) | 44.756 | — | 0.247 | — |
| JAX (CUDA jit + value_and_grad) | 31.865 | — | 0.656 | — |
| NumPy (vectorized GD) | — | 3,491.470 | — | 3.763 |
| Numba (parallel) | — | 1,274.115 | — | 2.926 |
| PyTorch (autograd GD) | — | 6,593.924 | — | 6.161 |
| JAX (jit + value_and_grad) | — | 4,378.354 | — | 5.101 |
| scikit-learn (L-BFGS solver) | — | 896.446 | — | 0.888 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.844 | 29.176 | 0.480 | 0.748 |
| JAX (sorted segment sum) | 6.911 | — | 0.247 | — |
| Parakeet (comprehension) | — | 26.177 | — | 0.468 |
| Parakeet (loop, 1T) | — | 24.690 | — | 0.367 |
| SciPy (scipy.sparse CSR) | — | 60.863 | — | 0.063 |
| Numba (parallel) | — | 46.717 | — | 1.350 |
| PyTorch (sparse CSR mm) | — | 28.650 | — | 0.078 |
| JAX (jit segment_sum) | — | 185.627 | — | 0.453 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.204 | 2.842 | 0.490 | 0.310 |
| JAX (batched anti-diagonals) | 4.978 | — | 0.213 | — |
| Parakeet (loop, 1T) | — | 29.382 | — | 0.307 |
| Numba (parallel) | — | 2.780 | — | 1.292 |
| NumPy (anti-diagonal batched) | — | 1,138.421 | — | 1.173 |
| PyTorch (anti-diagonal batched) | — | 221.124 | — | 0.218 |
| JAX (vmap + lax.scan) | — | 68.201 | — | 0.497 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.028 | 4.040 | 0.681 | 0.358 |
| JAX (jit + lax.scan) | 3.898 | 45.726 | 0.245 | 0.277 |
| NumPy (batched vectorized) | — | 415.656 | — | 0.417 |
| Numba (parallel) | — | 4.613 | — | 2.132 |
| PyTorch (batched vectorized) | — | 91.287 | — | 0.119 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.002 | 19.112 | 0.545 | 2.527 |
| Parakeet (par.map) | 1.064 | — | 0.396 | — |
| Parakeet (comprehension) | 0.432 | 21.059 | 0.387 | 0.241 |
| PyTorch (torch.compile) | 0.164 | — | 6.677 | — |
| PyTorch (eager) | 0.672 | — | 0.120 | — |
| JAX (jit) | 0.392 | — | 0.246 | — |
| Parakeet (par operators) | — | 18.290 | — | 0.239 |
| Parakeet (loop, 1T) | — | 16.397 | — | 0.222 |
| NumPy (broadcast) | — | 178.362 | — | 0.206 |
| Numba (parallel) | — | 3.929 | — | 1.319 |
| Numba (1T) | — | 87.751 | — | 0.362 |
| PyTorch (CPU) | — | 7.032 | — | 0.108 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.279 | — | 0.360 | — |
| Parakeet (comprehension) | 0.301 | 3.798 | 0.397 | 0.213 |
| JAX (jit) | 4.627 | — | 0.222 | — |
| Parakeet (par operators) | — | 3.824 | — | 0.219 |
| Parakeet (loop, 1T) | — | 89.702 | — | 0.281 |
| NumPy (vectorized) | — | 484.979 | — | 0.531 |
| Numba (parallel) | — | 7.083 | — | 0.641 |
| Numba (1T) | — | 90.598 | — | 0.312 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.294 | — | 0.402 | — |
| Parakeet (NumPy) | 2.631 | 8.572 | 2.885 | 0.559 |
| Parakeet (comprehension) | 9.985 | 3.842 | 2.713 | 0.267 |
| PyTorch (torch.compile) | 0.536 | — | 1.929 | — |
| JAX (jit) | 0.576 | — | 3.017 | — |
| Parakeet (par operators) | — | 2.812 | — | 0.220 |
| Parakeet (loop, 1T) | — | 61.571 | — | 0.309 |
| NumPy (broadcast) | — | 1,012.195 | — | 1.016 |
| Numba (parallel) | — | 3.566 | — | 0.571 |
| PyTorch (broadcast) | — | 101.009 | — | 0.085 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.049 | 16.035 | 0.712 | 0.424 |
| Parakeet (par.parfor) | 26.523 | — | 0.455 | — |
| Parakeet (comprehension) | 0.917 | 19.782 | 0.487 | 0.371 |
| PyTorch (torch.compile) | 0.308 | — | 7.057 | — |
| JAX (jit) | 2.541 | — | 0.112 | — |
| Parakeet (par operators) | — | 9.205 | — | 0.293 |
| Parakeet (loop, 1T) | — | 61.374 | — | 0.363 |
| NumPy (slicing) | — | 37.474 | — | 0.027 |
| Numba (parallel) | — | 11.149 | — | 0.573 |
| PyTorch (conv2d) | — | 48.548 | — | 0.097 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.144 | — | 0.449 | — |
| JAX (associative_scan) | 1.018 | — | 2.607 | — |
| Parakeet (parallel scan) | — | 4.012 | — | 0.240 |
| Parakeet (SciPy lfilter) | — | 3.504 | — | 0.240 |
| Parakeet (1T) | — | 26.738 | — | 0.217 |
| SciPy (lfilter) | — | 59.701 | — | 0.060 |
| Numba (1T) | — | 19.890 | — | 0.151 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.380 | 14.627 | 1.151 | 0.538 |
| Parakeet (comprehension) | 4.547 | 13.817 | 0.978 | 0.529 |
| PyTorch (torch.compile) | 0.676 | — | 3.144 | — |
| JAX (jit) | 1.040 | — | 0.793 | — |
| Parakeet (loop, 1T) | — | 307.538 | — | 0.666 |
| NumPy (matmul + add.at) | — | 117.064 | — | 0.122 |
| Numba (parallel) | — | 12.925 | — | 3.278 |
| PyTorch (cdist + scatter) | — | 20.115 | — | 0.038 |
| scikit-learn (KMeans, 1 iter) | — | 59.776 | — | 0.111 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.835 | — | 0.555 |
| Parakeet (Myers, 1T) | — | 4.333 | — | 0.217 |
| Parakeet (naive DP, multicore) | — | 3.710 | — | 0.231 |
| edlib (C++ Myers) | — | 6.598 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 5.011 | — | 0.005 |
| Numba (parallel) | — | 0.786 | — | 2.341 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.990 | — | 2.038 | — |
| PyTorch (torch.compile float32) | 0.820 | — | 4.998 | — |
| Parakeet (tiled, multicore) | — | 27.425 | — | 1.715 |
| Parakeet (tiled, 1T) | — | 26.071 | — | 0.541 |
| Parakeet (naive loop, 1T) | — | 63.373 | — | 0.245 |
| RDKit (C++ BulkTanimoto) | — | 285.916 | — | 0.289 |
| Numba (parallel) | — | 1.992 | — | 0.736 |
| SciPy (cdist jaccard) | — | 7,577.666 | — | 7.446 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 2.479 | 6.050 | 1.172 | 0.040 |
| Parakeet (par.map, multicore) | — | 1.148 | — | 4.110 |
| Parakeet (comprehension, multicore) | — | 1.522 | — | 3.397 |
| Parakeet (naive loop, 1T) | — | 10.770 | — | 2.222 |
| NumPy (batched SVD) | — | 21.269 | — | 0.023 |
| Biotite (batched f32) | — | 19.833 | — | 0.021 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 34.490 | — | 0.644 | — |
| PyTorch (scatter_add) | 0.979 | — | 0.047 | — |
| Parakeet (scatter, multicore) | — | 13.216 | — | 0.281 |
| Parakeet (scatter, 1T) | — | 14.405 | — | 0.190 |
| Parakeet (naive loop, 1T) | — | 17.120 | — | 0.206 |
| NumPy (6× bincount) | — | 25.538 | — | 0.026 |
| Numba (1T) | — | 5.890 | — | 0.200 |
| Numba (parallel) | — | 62.698 | — | 2.086 |
| PyTorch (scatter) | — | 11.899 | — | 0.017 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.428 | 1.128 | 0.917 | 0.284 |
| Parakeet (par.parfor) | 0.423 | 1.171 | 0.578 | 0.241 |
| Parakeet (NumPy) | 0.623 | 5.684 | 5.386 | 2.033 |
| PyTorch (torch.compile) | 0.130 | — | 4.132 | — |
| JAX (jit) | 0.267 | — | 0.531 | — |
| Parakeet (loop, 1T) | — | 8.993 | — | 0.237 |
| NumPy (broadcast) | — | 23.269 | — | 0.026 |
| Biotite (dihedral) | — | 28.388 | — | 0.028 |
| Numba (parallel) | — | 1.365 | — | 0.747 |
| PyTorch (vectorized) | — | 13.657 | — | 0.018 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.850 | — | 0.632 | — |
| Parakeet (filter_pairs) | 2.174 | — | 0.517 | — |
| PyTorch (cdist + nonzero) | 0.982 | — | 0.062 | — |
| Parakeet (cell list, multicore) | — | 1.623 | — | 0.655 |
| Parakeet (filtered comprehension) | — | 1.709 | — | 0.266 |
| Parakeet (par.filter_pairs) | — | 2.117 | — | 0.238 |
| Parakeet (loop, 1T) | — | 12.694 | — | 0.228 |
| SciPy (cKDTree.query_pairs) | — | 4.577 | — | 0.005 |
| Biotite (CellList) | — | 6.093 | — | 0.007 |
| Numba (parallel O(N^2)) | — | 4.087 | — | 1.079 |
| SciPy (cdist full matrix) | — | 75.807 | — | 0.081 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.020 | 0.371 |
| Parakeet (traceback, multicore) | 1.292 | 0.494 |
| Parakeet (traceback, 1T) | 12.444 | 0.514 |
| Biopython (C PairwiseAligner) | 15.680 | 0.018 |
| Biotite (Cython align_optimal) | 21.079 | 0.021 |
| parasail (C SIMD) | 10.010 | 0.009 |
| Numba (parallel) | 1.238 | 1.795 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.418 | 0.591 |
| Parakeet (c, 1T) | 8.744 | 0.405 |
| minimap2 (mappy, multithreaded) | 86.288 | 0.088 |
| minimap2 (mappy, 1T) | 1,039.518 | 1.139 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 143.134 | 0.494 |
| Parakeet (read comprehension) | 144.003 | 0.581 |
| Parakeet (rolling loop, 1T) | 507.663 | 0.793 |
| Numba (parallel rolling) | 453.147 | 3.360 |
| Biotite (KmerAlphabet) | 4,919.079 | 8.489 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.282 | 0.602 |
| Parakeet (k-mer + EM, multicore) | 126.967 | 0.566 |
| Parakeet (rolling EC + EM, 1T) | 66.899 | 0.540 |
| salmon quant (C++ CLI, multithreaded) | 987.721 | 1.005 |
| minimap2 (mappy, multithreaded) + EM | 2,687.744 | 2.231 |
| Numba (parallel EC + EM) | 69.799 | 4.091 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 2.827 | 1.469 |
| Parakeet (1T) | 22.354 | 0.024 |
| Numba (parallel, 32T) | 10.831 | 10.271 |
| isovar (openvax Python) | 11,041.143 | 11.158 |
| Python (pure reference) | 1,766.655 | 1.809 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.904 | 0.593 |
| Parakeet (pandas, dense keys) | 3.753 | 0.994 |
| Parakeet (SeriesGroupBy .agg) | 3.812 | 0.701 |
| Parakeet (pandas, dynamic keys) | 52.907 | 0.912 |
| Parakeet (direct pd.DataFrame) | 64.546 | 0.076 |
| pandas (eager) | 24.956 | 0.030 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 60.887 | 0.799 |
| Parakeet (direct pd.DataFrame) | 92.139 | 0.097 |
| pandas (eager) | 14.813 | 0.026 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 14.604 | 0.965 |
| Parakeet (direct pd.DataFrame) | 18.967 | 0.026 |
| pandas (eager) | 8.601 | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.813 | 0.359 |
| Parakeet (direct pd.DataFrame) | 9.121 | 0.010 |
| pandas (eager) | 4.916 | 0.012 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.421 | 0.550 |
| Parakeet (direct pd.Series) | 5.214 | 0.005 |
| pandas (eager) | 21.589 | 0.037 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 7.147 | 0.551 |
| Parakeet (direct pd.Series) | 9.803 | 0.010 |
| pandas (eager) | 26.873 | 0.034 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.968 | 0.492 |
| pandas (eager, object str) | 18.535 | 0.023 |
| Parakeet (direct pd.Series Arrow) | 2.220 | 0.003 |
| pandas (eager, pyarrow str) | 18.732 | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.953 | 0.720 |
| Parakeet (direct pd.Series Float64) | 12.479 | 0.012 |
| pandas (eager) | 27.211 | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.672 | 0.399 |
| Parakeet (direct pd.DataFrame) | 9.465 | 0.011 |
| pandas (eager) | 25.073 | 0.032 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.480 | 0.221 |
| Python class + NumPy (eager) | 1.499 | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.362 | 0.186 |
| Parakeet (Alphabet LUT) | 1.018 | 0.178 |
| Parakeet (loop, 1T) | 2.712 | 0.155 |
| NumPy (broadcast) | 17.470 | 0.019 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.508 | 0.671 |
| Parakeet (comprehension) | 0.529 | 0.413 |
| Parakeet (par.* combinators) | 0.530 | 0.402 |
| Parakeet (par.map) | 0.645 | 0.413 |
| Parakeet (for loop) | 0.573 | 0.417 |
| Numba (parallel) | 0.364 | 1.175 |
| Faiss (IndexFlatL2) | 0.079 | 0.004 |
| SciPy (cKDTree) | 9.246 | 0.012 |
| scikit-learn (brute) | 1.182 | 0.023 |
| PyKeOps | 0.093 | 5.196 |
| PyTorch (cdist) | 0.398 | 0.030 |
| NumPy | 16.408 | 0.018 |
| JAX jit (blocked GEMM) | 0.607 | 0.226 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.207 | 0.482 |
| Parakeet (par.nn helpers) | 1.248 | 0.346 |
| Parakeet (comprehension) | 0.899 | 0.294 |
| Parakeet (par.* combinators) | 1.189 | 0.318 |
| Parakeet (for loop) | 3.557 | 0.327 |
| Numba (parallel) | 0.853 | 1.899 |
| PyKeOps | 0.194 | 4.991 |
| SciPy (cdist) | 1.551 | 0.007 |
| PyTorch (cdist) | 0.676 | 0.002 |
| NumPy | 13.741 | 0.013 |
| JAX jit (blocked GEMM) | 2.603 | 0.113 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.755 | 0.002 |
| Parakeet (comprehension) | 1.787 | 0.002 |
| Parakeet (par.* combinators) | 1.708 | 0.002 |
| Parakeet (par.map) | 1.613 | 0.002 |
| Parakeet (for loop) | 1.578 | 0.002 |
| Numba (parallel) | 4.933 | 0.004 |
| Faiss (IndexFlatL2) | 1.232 | 0.003 |
| SciPy (cKDTree) | 13.930 | 0.020 |
| scikit-learn (brute) | 18.822 | 0.019 |
| PyKeOps | 2.172 | 0.005 |
| PyTorch (cdist) | 1.620 | 0.017 |
| NumPy | 322.698 | 0.336 |
| JAX jit (blocked GEMM) | 5.073 | 0.100 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.364 | 0.005 |
| Parakeet (par.nn helpers) | 4.540 | 0.004 |
| Parakeet (comprehension) | 3.526 | 0.004 |
| Parakeet (par.* combinators) | 4.523 | 0.005 |
| Parakeet (for loop) | 18.916 | 0.018 |
| Numba (parallel) | 6.300 | 0.008 |
| PyKeOps | 4.264 | 0.009 |
| SciPy (cdist) | 97.898 | 0.090 |
| PyTorch (cdist) | 24.072 | 0.050 |
| NumPy | 367.723 | 0.353 |
| JAX jit (blocked GEMM) | 10.745 | 0.116 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.958 | 0.314 |
| Parakeet (par.nn helpers) | 2.372 | 0.339 |
| Parakeet (par.* combinators) | 11.381 | 1.034 |
| PyTorch SDPA | 0.510 | 0.006 |
| NumPy | 6.573 | 0.015 |
| JAX jit (causal SDPA) | 4.294 | 0.114 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.178 | 0.303 |
| Parakeet (par.nn helpers) | 2.235 | 0.307 |
| Parakeet (par.* combinators) | 39.010 | 0.303 |
| PyTorch (cross_entropy) | 0.587 | 0.005 |
| NumPy | 4.565 | 0.013 |
| JAX jit (blocked logsumexp) | 4.680 | 0.176 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.787 | 0.295 |
| Parakeet (comprehension) | 0.703 | 0.291 |
| Parakeet (NumPy broadcast) | 0.735 | 0.289 |
| Parakeet (for loop) | 0.734 | 0.276 |
| Numba (parallel) | 0.623 | 2.585 |
| Numba (serial) | 0.262 | 0.406 |
| PyTorch (scatter_add) | 0.463 | 0.001 |
| NumPy | 0.710 | 0.001 |
| JAX jit (segment sum) | 0.909 | 0.091 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.9 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`f9aa5dd16663`](https://github.com/iskandr/parakeet/commit/f9aa5dd16663dc1f1593370ae786a6e5aec0560b).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-FmpnnUT7v4NzcU5KT4Glrq) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-v35CqMA9k8H78F7E1OQUrh) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-vfQfOVooIeQKRLfJAvMFay) · [index_networks](https://modal.com/apps/iskandr/main/ap-cLWd2C8y8swpdMfG2MWPfD) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-5aP3GjoAHKC3STnAf4RaOo) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-BHpM4qYYJhIp70YpSQ2omG) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-pu8ENQ1okFN8W91OHfW1ci) · [nanogpt](https://modal.com/apps/iskandr/main/ap-vxBhPpo22sZbd3Pv8C9buP) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-0cDmAFGvQ8JsQeuSl5fZPb)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-4kpRM11w8Mndkh77P3b0rq) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-JR0nTo6DNXp0nHNgknfHFe) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-0zX5ZXVqVWQIWCbHKRmA1c) · [index_networks](https://modal.com/apps/iskandr/main/ap-wpg4zrJGycE6Ls4XIY8HP2) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-L6pgPAEO1aNUqZJOPhYz1g) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-yU93mkB5R3HFA5BPxNFukn) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-QjMHPR2qAWyPlaftebUtOB) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-IfodSeh1K2KR5hwCQVyDuO) · [nanogpt](https://modal.com/apps/iskandr/main/ap-yqD3m7TMcrlKeidIZhjM0T) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-4VEXMPNVsRwkvfrer6R7bT)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.9/benchmarks)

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
| Parakeet (planned) | 0.289 | 0.684 | 1.066 | 0.515 |
| Parakeet (source order) | 214.166 | 23.699 | 1.555 | 0.234 |
| JAX jit (factored) | 0.244 | 0.811 | 0.339 | 0.317 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.281 | 0.699 | 0.691 | 0.213 |
| Parakeet (source order) | 0.902 | 0.433 | 0.503 | 0.183 |
| JAX jit (factored) | 0.341 | 0.235 | 0.227 | 0.086 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.259 | 0.604 | 0.712 | 0.226 |
| Parakeet (source order) | 1.143 | 0.856 | 0.543 | 0.223 |
| JAX jit (factored) | 0.315 | 0.504 | 0.212 | 0.067 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.384 | 3.083 | 0.670 | 0.633 |
| JAX jit (sorted segment reductions) | 0.558 | 5.644 | 0.380 | 0.483 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.700 | 1.774 | 0.559 | 0.639 |
| JAX jit (rolling hyperplanes) | 4.154 | 4.203 | 0.300 | 0.607 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.847 | 1.403 | 0.402 | 0.577 |
| Parakeet (Arrow input) | 3.848 | 5.411 | 0.274 | 0.245 |
| pandas Categorical | — | 0.045 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.209 | 0.931 | 0.228 | 0.201 |
| JAX jit (static dictionary) | 0.272 | 0.431 | 0.104 | 0.116 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.329 | 1.245 | 0.376 | 0.519 |
| JAX jit (packed gather) | 0.369 | 0.737 | 0.140 | 0.147 |

<!-- end measurements -->
