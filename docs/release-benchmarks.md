# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.8 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.8) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.275 | 418.485 | 0.760 | 1.118 |
| Parakeet (comprehension) | 30.221 | 450.036 | 0.637 | 0.919 |
| Parakeet (par.* combinators) | 32.453 | 431.947 | 0.631 | 0.843 |
| Parakeet (par.map) | 30.227 | 441.880 | 0.253 | 0.898 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.403 | — | 0.251 | — |
| torch.compile | 17.819 | — | 6.049 | — |
| torch.compile (broadcast) | 75.177 | — | 6.875 | — |
| JAX jit | 130.265 | — | 0.363 | — |
| JAX jit (blocked GEMM) | 27.682 | 694.804 | 2.097 | 1.463 |
| Faiss (IndexFlatL2) | 16.395 | 874.408 | 0.112 | 0.994 |
| PyKeOps | 42.857 | 1,238.283 | 0.211 | 6.892 |
| Numba (parallel) | — | 1,648.975 | — | 2.854 |
| SciPy (cKDTree) | — | 2,782.871 | — | 2.926 |
| scikit-learn (brute) | — | 10,707.798 | — | 10.566 |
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
| Parakeet (NumPy style) · untiled | 7.809 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.171 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.818 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.183 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.236 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.227 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.236 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.236 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.351 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.460 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.385 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.469 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.321 | 1,874.997 | 1.908 | 2.336 |
| Parakeet (par.nn helpers) | 68.241 | 1,917.448 | 0.359 | 2.237 |
| Parakeet (comprehension) | 67.972 | 1,442.735 | 1.023 | 1.737 |
| Parakeet (par.* combinators) | 68.369 | 1,995.935 | 0.357 | 2.247 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.835 | — | 0.090 | — |
| torch.compile | 34.801 | — | 4.000 | — |
| torch.compile (broadcast) | 92.265 | — | 3.145 | — |
| JAX jit | 148.311 | — | 5.922 | — |
| JAX jit (blocked GEMM) | 48.988 | 5,310.899 | 1.624 | 6.003 |
| PyKeOps | 46.524 | 2,377.790 | 0.146 | 7.661 |
| Numba (parallel) | — | 2,469.903 | — | 4.585 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.029 | 3,351.684 | 2.377 | 3.874 |
| Parakeet (par.nn helpers) | 27.881 | 3,445.812 | 0.377 | 3.768 |
| Parakeet (par.* combinators) | 46.536 | 6,098.017 | 2.948 | 7.126 |
| CuPy | 123.345 | — | 5.232 | — |
| PyTorch SDPA | 12.994 | 214.665 | 0.068 | 0.293 |
| torch.compile | 13.098 | — | 0.115 | — |
| JAX jit | 22.452 | — | 3.629 | — |
| JAX jit (causal SDPA) | 22.399 | 2,168.096 | 0.540 | 2.543 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.465 | 17.720 | 0.445 | 0.458 |
| Parakeet (comprehension) | 13.470 | 23.294 | 0.398 | 0.346 |
| Parakeet (NumPy broadcast) | 13.471 | 18.870 | 0.307 | 0.300 |
| Parakeet (for loop) | 13.469 | 21.806 | 0.339 | 0.302 |
| CuPy | 26.354 | — | 0.896 | — |
| PyTorch (scatter_add) | 26.329 | 77.757 | 0.072 | 0.109 |
| torch.compile | 13.224 | — | 0.957 | — |
| JAX jit | 13.117 | — | 0.173 | — |
| JAX jit (segment sum) | 25.272 | 65.815 | 0.148 | 0.163 |
| Numba (parallel) | — | 32.604 | — | 2.937 |
| Numba (serial) | — | 41.270 | — | 0.471 |
| NumPy | — | 140.865 | — | 0.133 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 24.255 | 0.862 |
| Parakeet (pure BFS, multicore) | 11.871 | 0.929 |
| Parakeet (BFS->DFS, 1T) | 26.858 | 1.070 |
| Parakeet (BFS->DFS, multicore) | 12.323 | 1.160 |
| scikit-learn (HistGB) | 64.774 | 0.112 |
| LightGBM (1 tree) | 4.155 | 0.034 |
| XGBoost (hist, 1 tree) | 3.599 | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.697 | 0.010 |
| Parakeet (pure BFS, multicore) | 6.684 | 0.007 |
| Parakeet (BFS->DFS, 1T) | 10.377 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 6.518 | 0.007 |
| scikit-learn (HistGB) | 54.970 | 0.065 |
| LightGBM (1 tree) | 7.038 | 0.029 |
| XGBoost (hist, 1 tree) | 3.577 | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.632 | 10,428.674 | 1.714 | 11.220 |
| Parakeet (par.nn helpers) | 37.584 | 11,090.357 | 0.263 | 10.580 |
| Parakeet (par.* combinators) | 86.986 | 145,567.910 | 1.679 | 148.882 |
| CuPy | 75.031 | — | 0.628 | — |
| PyTorch (cross_entropy) | 19.493 | 813.627 | 0.022 | 0.866 |
| torch.compile | 12.608 | — | 1.801 | — |
| JAX jit | 16.513 | — | 5.137 | — |
| JAX jit (blocked logsumexp) | 21.559 | 1,762.002 | 1.246 | 2.183 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.633 | 41.621 | 0.515 | 0.170 | 0 | 0 | — |
| Parakeet functional FP32 | 5.080 | 38.747 | 10.891 | 11.458 | 6.6e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.186 | — | 7.742 | — | 7.7e-05 | — | 96 |
| Parakeet nn.Module TF32 | 3.769 | — | 10.167 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 2.187 | 14.596 | 11.446 | 24.220 | 3.5e-08 | 1e-07 | — |
| torch.compile TF32 | 2.112 | — | 3.770 | — | 7.4e-05 | — | — |
| torch.compile SDPA TF32 | 2.112 | — | 7.103 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.353 | 33.993 | 33.243 | 1.614 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.036 | — | 11.705 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.957 | 35.357 | 9.088 | 0.737 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.592 | — | 4.567 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 46.229 | — | 10.788 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.276 | 220.594 | 0.027 | 0.538 | 0 | 0 | — |
| Parakeet functional FP32 | 24.812 | 328.035 | 18.578 | 27.215 | 2.3e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 9.646 | — | 15.142 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 11.037 | — | 21.180 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.394 | 147.653 | 12.340 | 19.159 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.053 | — | 9.153 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 3.587 | — | 9.486 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.249 | 251.305 | 43.694 | 1.320 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.113 | — | 15.431 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.855 | 251.146 | 13.108 | 1.179 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.921 | — | 6.390 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 341.921 | — | 27.294 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.941 | 1,009.103 | 0.071 | 1.883 | 0 | 0 | — |
| Parakeet functional FP32 | 107.464 | 1,686.439 | 38.183 | 56.469 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 31.633 | — | 32.695 | — | 8.2e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 34.270 | — | 43.265 | — | 8.2e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 44.780 | 739.142 | 19.613 | 30.076 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.798 | — | 16.938 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.638 | — | 0.030 | — | 8e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 44.774 | 1,099.430 | 42.280 | 2.474 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.992 | — | 18.912 | — | 8.1e-05 (5 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.220 | 1,072.545 | 14.406 | 2.361 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.278 | — | 7.355 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,599.916 | — | 53.837 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.8/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 14.149 | 0.663 |
| Parakeet TF32 PTX | 11.791 | 30.361 |
| Parakeet TF32 NVRTC | 9.359 | 28.427 |
| Parakeet TF32 nvcc | 9.636 | 28.748 |
| torch.compile FP32 | 8.377 | 14.992 |
| torch.compile TF32 | 4.262 | 8.453 |
| torch.compile SDPA TF32 | 4.318 | 8.333 |
| JAX jit FP32 | 12.168 | 51.069 |
| JAX jit TF32 | 6.595 | 17.093 |
| JAX tuned (QKV + SDPA) FP32 | 10.465 | 14.971 |
| JAX tuned (QKV + SDPA) TF32 | 5.481 | 6.964 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 34.381 | 1,596.799 | 0.471 | 3.168 |
| Parakeet (2D comprehension) | 24.743 | 1,125.728 | 0.324 | 1.515 |
| PyTorch (CUDA eager) | 301.942 | — | 0.405 | — |
| PyTorch (CUDA torch.compile) | 16.240 | — | 100.715 | — |
| JAX (CUDA jit) | 27.757 | — | 6.000 | — |
| Numba (parallel) | — | 1,443.030 | — | 2.219 |
| PyTorch (shifted stencil) | — | 13,474.117 | — | 13.623 |
| JAX (jit shifted stencil) | — | 68,335.541 | — | 69.735 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 46.862 | 3,284.615 | 1.925 | 3.308 |
| Parakeet (online parfor, O(N) mem) | 1,175.897 | 1,242.584 | 1.490 | 1.536 |
| PyTorch (CUDA eager) | 46.584 | — | 0.289 | — |
| PyTorch (CUDA torch.compile) | 16.160 | — | 25.759 | — |
| JAX (CUDA jit) | 12.390 | — | 3.256 | — |
| SciPy (cdist + logsumexp) | — | 29,166.052 | — | 29.755 |
| Numba (parallel online) | — | 1,351.838 | — | 4.016 |
| PyTorch (cdist + logsumexp) | — | 2,388.402 | — | 2.415 |
| JAX (jit + logsumexp) | — | 1,218.577 | — | 1.362 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.942 | 611.517 | 0.289 | 0.820 |
| Parakeet (NumPy vectorized) | 11.280 | 622.197 | 0.593 | 1.085 |
| PyTorch (CUDA eager) | 873.687 | — | 0.874 | — |
| JAX (CUDA jit) | 34.602 | — | 0.186 | — |
| NumPy (vectorized RK4) | — | 101,485.974 | — | 103.844 |
| Numba (parallel) | — | 646.264 | — | 1.402 |
| PyTorch (vectorized RK4) | — | 12,754.926 | — | 14.168 |
| JAX (jit + fori_loop) | — | 8,193.963 | — | 9.060 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,656.656 | 726.728 | 1.889 | 1.125 |
| Parakeet (par.value_and_grad) | 74.734 | 2,669.633 | 0.799 | 3.317 |
| Parakeet (closed-form grad) | 72.589 | 2,717.298 | 0.769 | 3.163 |
| PyTorch (CUDA autograd) | 35.400 | — | 0.111 | — |
| JAX (CUDA jit + value_and_grad) | 31.216 | — | 0.434 | — |
| NumPy (vectorized GD) | — | 2,893.284 | — | 2.938 |
| Numba (parallel) | — | 779.717 | — | 2.501 |
| PyTorch (autograd GD) | — | 6,077.755 | — | 6.980 |
| JAX (jit + value_and_grad) | — | 2,609.744 | — | 2.599 |
| scikit-learn (L-BFGS solver) | — | 554.308 | — | 0.596 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.417 | 38.156 | 0.344 | 0.844 |
| JAX (sorted segment sum) | 6.611 | — | 0.180 | — |
| Parakeet (comprehension) | — | 30.415 | — | 0.406 |
| Parakeet (loop, 1T) | — | 33.133 | — | 0.407 |
| SciPy (scipy.sparse CSR) | — | 145.992 | — | 0.181 |
| Numba (parallel) | — | 41.326 | — | 1.087 |
| PyTorch (sparse CSR mm) | — | 29.083 | — | 0.065 |
| JAX (jit segment_sum) | — | 186.689 | — | 0.434 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.648 | 1.754 | 0.356 | 0.248 |
| JAX (batched anti-diagonals) | 4.709 | — | 0.147 | — |
| Parakeet (loop, 1T) | — | 30.516 | — | 0.248 |
| Numba (parallel) | — | 2.781 | — | 1.207 |
| NumPy (anti-diagonal batched) | — | 3,191.707 | — | 3.372 |
| PyTorch (anti-diagonal batched) | — | 220.941 | — | 0.220 |
| JAX (vmap + lax.scan) | — | 52.250 | — | 0.405 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.111 | 3.009 | 0.389 | 0.323 |
| JAX (jit + lax.scan) | 3.697 | 42.510 | 0.137 | 0.265 |
| NumPy (batched vectorized) | — | 434.458 | — | 0.448 |
| Numba (parallel) | — | 3.929 | — | 1.658 |
| PyTorch (batched vectorized) | — | 119.927 | — | 0.114 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.318 | 10.848 | 0.652 | 3.087 |
| Parakeet (par.map) | 0.320 | — | 0.283 | — |
| Parakeet (comprehension) | 0.302 | 11.297 | 0.276 | 0.254 |
| PyTorch (torch.compile) | 0.141 | — | 3.215 | — |
| PyTorch (eager) | 0.664 | — | 0.059 | — |
| JAX (jit) | 0.361 | — | 0.185 | — |
| Parakeet (par operators) | — | 11.163 | — | 0.258 |
| Parakeet (loop, 1T) | — | 10.275 | — | 0.234 |
| NumPy (broadcast) | — | 164.433 | — | 0.198 |
| Numba (parallel) | — | 4.101 | — | 1.208 |
| Numba (1T) | — | 87.567 | — | 0.389 |
| PyTorch (CPU) | — | 21.929 | — | 0.070 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.234 | — | 0.286 | — |
| Parakeet (comprehension) | 0.217 | 3.802 | 0.273 | 0.223 |
| JAX (jit) | 4.387 | — | 0.137 | — |
| Parakeet (par operators) | — | 3.975 | — | 0.235 |
| Parakeet (loop, 1T) | — | 90.942 | — | 0.288 |
| NumPy (vectorized) | — | 1,122.321 | — | 1.216 |
| Numba (parallel) | — | 6.839 | — | 0.658 |
| Numba (1T) | — | 84.701 | — | 0.301 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.163 | — | 0.406 | — |
| Parakeet (NumPy) | 2.387 | 18.622 | 1.782 | 0.551 |
| Parakeet (comprehension) | 8.752 | 3.582 | 1.808 | 0.256 |
| PyTorch (torch.compile) | 0.415 | — | 1.250 | — |
| JAX (jit) | 0.480 | — | 1.492 | — |
| Parakeet (par operators) | — | 2.687 | — | 0.221 |
| Parakeet (loop, 1T) | — | 59.138 | — | 0.301 |
| NumPy (broadcast) | — | 1,026.262 | — | 1.023 |
| Numba (parallel) | — | 3.805 | — | 0.558 |
| PyTorch (broadcast) | — | 105.160 | — | 0.090 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.996 | 19.499 | 0.515 | 0.412 |
| Parakeet (par.parfor) | 24.321 | — | 0.332 | — |
| Parakeet (comprehension) | 0.770 | 16.811 | 0.341 | 0.344 |
| PyTorch (torch.compile) | 0.294 | — | 4.553 | — |
| JAX (jit) | 2.140 | — | 0.067 | — |
| Parakeet (par operators) | — | 11.553 | — | 0.302 |
| Parakeet (loop, 1T) | — | 59.244 | — | 0.342 |
| NumPy (slicing) | — | 25.139 | — | 0.028 |
| Numba (parallel) | — | 8.408 | — | 0.529 |
| PyTorch (conv2d) | — | 54.075 | — | 0.079 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.405 | — | 0.275 | — |
| JAX (associative_scan) | 0.818 | — | 1.610 | — |
| Parakeet (parallel scan) | — | 14.611 | — | 0.230 |
| Parakeet (SciPy lfilter) | — | 2.403 | — | 0.253 |
| Parakeet (1T) | — | 32.788 | — | 0.204 |
| SciPy (lfilter) | — | 59.716 | — | 0.060 |
| Numba (1T) | — | 19.914 | — | 0.165 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.233 | 14.340 | 0.782 | 0.514 |
| Parakeet (comprehension) | 4.245 | 14.836 | 0.708 | 0.571 |
| PyTorch (torch.compile) | 0.472 | — | 2.006 | — |
| JAX (jit) | 0.907 | — | 0.455 | — |
| Parakeet (loop, 1T) | — | 307.552 | — | 0.981 |
| NumPy (matmul + add.at) | — | 136.627 | — | 0.145 |
| Numba (parallel) | — | 12.550 | — | 3.294 |
| PyTorch (cdist + scatter) | — | 19.231 | — | 0.053 |
| scikit-learn (KMeans, 1 iter) | — | 57.062 | — | 0.106 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.799 | — | 0.588 |
| Parakeet (Myers, 1T) | — | 4.324 | — | 0.220 |
| Parakeet (naive DP, multicore) | — | 4.107 | — | 0.245 |
| edlib (C++ Myers) | — | 7.022 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.743 | — | 0.005 |
| Numba (parallel) | — | 0.862 | — | 2.329 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.691 | — | 1.421 | — |
| PyTorch (torch.compile float32) | 0.785 | — | 2.739 | — |
| Parakeet (tiled, multicore) | — | 27.046 | — | 1.643 |
| Parakeet (tiled, 1T) | — | 52.997 | — | 0.437 |
| Parakeet (naive loop, 1T) | — | 66.976 | — | 0.254 |
| RDKit (C++ BulkTanimoto) | — | 293.533 | — | 0.288 |
| Numba (parallel) | — | 3.476 | — | 0.797 |
| SciPy (cdist jaccard) | — | 7,418.059 | — | 7.448 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 2.012 | 7.088 | 0.821 | 0.030 |
| Parakeet (par.map, multicore) | — | 1.256 | — | 3.576 |
| Parakeet (comprehension, multicore) | — | 1.407 | — | 3.216 |
| Parakeet (naive loop, 1T) | — | 15.016 | — | 1.958 |
| NumPy (batched SVD) | — | 26.377 | — | 0.027 |
| Biotite (batched f32) | — | 26.430 | — | 0.027 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 17.982 | — | 0.478 | — |
| PyTorch (scatter_add) | 0.918 | — | 0.032 | — |
| Parakeet (scatter, multicore) | — | 18.305 | — | 0.327 |
| Parakeet (scatter, 1T) | — | 18.835 | — | 0.229 |
| Parakeet (naive loop, 1T) | — | 19.680 | — | 0.241 |
| NumPy (6× bincount) | — | 46.747 | — | 0.046 |
| Numba (1T) | — | 8.740 | — | 0.255 |
| Numba (parallel) | — | 53.709 | — | 3.328 |
| PyTorch (scatter) | — | 29.641 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.286 | 1.466 | 0.651 | 0.480 |
| Parakeet (par.parfor) | 0.270 | 1.573 | 0.397 | 0.295 |
| Parakeet (NumPy) | 0.483 | 7.027 | 2.852 | 3.121 |
| PyTorch (torch.compile) | 0.102 | — | 2.851 | — |
| JAX (jit) | 0.279 | — | 0.435 | — |
| Parakeet (loop, 1T) | — | 10.043 | — | 0.294 |
| NumPy (broadcast) | — | 42.731 | — | 0.045 |
| Biotite (dihedral) | — | 45.702 | — | 0.046 |
| Numba (parallel) | — | 1.367 | — | 0.987 |
| PyTorch (vectorized) | — | 12.567 | — | 0.032 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.741 | — | 0.446 | — |
| Parakeet (filter_pairs) | 2.065 | — | 0.368 | — |
| PyTorch (cdist + nonzero) | 0.900 | — | 0.059 | — |
| Parakeet (cell list, multicore) | — | 1.621 | — | 0.783 |
| Parakeet (filtered comprehension) | — | 2.466 | — | 0.295 |
| Parakeet (par.filter_pairs) | — | 2.914 | — | 0.276 |
| Parakeet (loop, 1T) | — | 14.427 | — | 0.275 |
| SciPy (cKDTree.query_pairs) | — | 5.347 | — | 0.006 |
| Biotite (CellList) | — | 8.895 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 4.594 | — | 1.423 |
| SciPy (cdist full matrix) | — | 107.554 | — | 0.108 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.291 | 0.322 |
| Parakeet (traceback, multicore) | 1.546 | 0.584 |
| Parakeet (traceback, 1T) | 13.798 | 0.534 |
| Biopython (C PairwiseAligner) | 14.479 | 0.016 |
| Biotite (Cython align_optimal) | 23.079 | 0.025 |
| parasail (C SIMD) | 12.043 | 0.012 |
| Numba (parallel) | 1.369 | 1.418 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.582 | 0.552 |
| Parakeet (c, 1T) | 9.471 | 0.507 |
| minimap2 (mappy, multithreaded) | 97.889 | 0.102 |
| minimap2 (mappy, 1T) | 1,225.979 | 1.413 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 133.942 | 0.565 |
| Parakeet (read comprehension) | 137.888 | 0.651 |
| Parakeet (rolling loop, 1T) | 224.063 | 0.599 |
| Numba (parallel rolling) | 602.348 | 4.399 |
| Biotite (KmerAlphabet) | 6,220.905 | 9.230 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 10.775 | 0.763 |
| Parakeet (k-mer + EM, multicore) | 146.643 | 0.711 |
| Parakeet (rolling EC + EM, 1T) | 93.747 | 0.720 |
| salmon quant (C++ CLI, multithreaded) | 1,028.525 | 1.010 |
| minimap2 (mappy, multithreaded) + EM | 3,406.864 | 3.577 |
| Numba (parallel EC + EM) | 77.313 | 4.699 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.162 | 1.692 |
| Parakeet (1T) | 27.416 | 0.029 |
| Numba (parallel, 32T) | 11.957 | 12.842 |
| isovar (openvax Python) | 14,922.949 | 14.962 |
| Python (pure reference) | 2,341.899 | 2.332 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.764 | 0.593 |
| Parakeet (pandas, dense keys) | 3.397 | 0.979 |
| Parakeet (SeriesGroupBy .agg) | 3.361 | 0.671 |
| Parakeet (pandas, dynamic keys) | 49.919 | 0.905 |
| Parakeet (direct pd.DataFrame) | 63.805 | 0.065 |
| pandas (eager) | 21.741 | 0.028 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 48.873 | 0.753 |
| Parakeet (direct pd.DataFrame) | 71.016 | 0.068 |
| pandas (eager) | 15.873 | 0.024 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.642 | 0.971 |
| Parakeet (direct pd.DataFrame) | 18.188 | 0.036 |
| pandas (eager) | 8.185 | 0.014 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.428 | 0.353 |
| Parakeet (direct pd.DataFrame) | 6.962 | 0.017 |
| pandas (eager) | 4.954 | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 11.376 | 0.587 |
| Parakeet (direct pd.Series) | 12.582 | 0.012 |
| pandas (eager) | 30.913 | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 31.619 | 0.568 |
| Parakeet (direct pd.Series) | 21.675 | 0.026 |
| pandas (eager) | 35.234 | 0.032 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.613 | 0.444 |
| pandas (eager, object str) | 17.800 | 0.021 |
| Parakeet (direct pd.Series Arrow) | 1.858 | 0.003 |
| pandas (eager, pyarrow str) | 18.324 | 0.024 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.351 | 0.728 |
| Parakeet (direct pd.Series Float64) | 11.504 | 0.013 |
| pandas (eager) | 27.394 | 0.040 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.432 | 0.394 |
| Parakeet (direct pd.DataFrame) | 8.376 | 0.009 |
| pandas (eager) | 24.825 | 0.035 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.494 | 0.220 |
| Python class + NumPy (eager) | 1.525 | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.325 | 0.183 |
| Parakeet (Alphabet LUT) | 0.909 | 0.186 |
| Parakeet (loop, 1T) | 2.714 | 0.156 |
| NumPy (broadcast) | 17.725 | 0.018 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.444 | 0.637 |
| Parakeet (comprehension) | 0.494 | 0.394 |
| Parakeet (par.* combinators) | 0.596 | 0.395 |
| Parakeet (par.map) | 0.524 | 0.398 |
| Parakeet (for loop) | 0.542 | 0.394 |
| Numba (parallel) | 0.322 | 1.249 |
| Faiss (IndexFlatL2) | 0.067 | 0.003 |
| SciPy (cKDTree) | 8.032 | 0.010 |
| scikit-learn (brute) | 1.170 | 0.023 |
| PyKeOps | 0.091 | 5.287 |
| PyTorch (cdist) | 0.464 | 0.019 |
| NumPy | 15.724 | 0.022 |
| JAX jit (blocked GEMM) | 0.559 | 0.233 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.168 | 0.461 |
| Parakeet (par.nn helpers) | 1.246 | 0.333 |
| Parakeet (comprehension) | 0.777 | 0.290 |
| Parakeet (par.* combinators) | 1.257 | 0.333 |
| Parakeet (for loop) | 3.198 | 0.319 |
| Numba (parallel) | 0.682 | 1.868 |
| PyKeOps | 0.188 | 5.066 |
| SciPy (cdist) | 1.450 | 0.007 |
| PyTorch (cdist) | 0.579 | 0.005 |
| NumPy | 17.027 | 0.013 |
| JAX jit (blocked GEMM) | 2.435 | 0.094 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.732 | 0.002 |
| Parakeet (comprehension) | 1.736 | 0.002 |
| Parakeet (par.* combinators) | 1.538 | 0.002 |
| Parakeet (par.map) | 1.574 | 0.002 |
| Parakeet (for loop) | 1.529 | 0.002 |
| Numba (parallel) | 4.280 | 0.004 |
| Faiss (IndexFlatL2) | 1.178 | 0.004 |
| SciPy (cKDTree) | 13.684 | 0.020 |
| scikit-learn (brute) | 18.276 | 0.020 |
| PyKeOps | 2.254 | 0.005 |
| PyTorch (cdist) | 1.452 | 0.018 |
| NumPy | 310.062 | 0.328 |
| JAX jit (blocked GEMM) | 4.730 | 0.096 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.591 | 0.005 |
| Parakeet (par.nn helpers) | 4.445 | 0.005 |
| Parakeet (comprehension) | 3.289 | 0.003 |
| Parakeet (par.* combinators) | 4.524 | 0.004 |
| Parakeet (for loop) | 20.212 | 0.018 |
| Numba (parallel) | 5.810 | 0.010 |
| PyKeOps | 4.452 | 0.007 |
| SciPy (cdist) | 84.273 | 0.088 |
| PyTorch (cdist) | 24.184 | 0.028 |
| NumPy | 331.637 | 0.356 |
| JAX jit (blocked GEMM) | 11.549 | 0.108 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.894 | 0.296 |
| Parakeet (par.nn helpers) | 2.087 | 0.318 |
| Parakeet (par.* combinators) | 10.495 | 0.999 |
| PyTorch SDPA | 0.413 | 0.003 |
| NumPy | 6.556 | 0.011 |
| JAX jit (causal SDPA) | 3.109 | 0.104 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.893 | 0.298 |
| Parakeet (par.nn helpers) | 2.071 | 0.299 |
| Parakeet (par.* combinators) | 37.308 | 0.296 |
| PyTorch (cross_entropy) | 0.436 | 0.004 |
| NumPy | 4.343 | 0.009 |
| JAX jit (blocked logsumexp) | 3.430 | 0.149 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.694 | 0.292 |
| Parakeet (comprehension) | 0.732 | 0.305 |
| Parakeet (NumPy broadcast) | 0.603 | 0.305 |
| Parakeet (for loop) | 0.653 | 0.276 |
| Numba (parallel) | 0.715 | 2.685 |
| Numba (serial) | 0.264 | 0.391 |
| PyTorch (scatter_add) | 0.451 | 0.001 |
| NumPy | 0.707 | 0.001 |
| JAX jit (segment sum) | 1.019 | 0.094 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.8 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`1d7e3141d110`](https://github.com/iskandr/parakeet/commit/1d7e3141d110a296dce93fe8c5477fd641d98462).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-dygwa45Qjtf8Wm4wtFHOBr) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-hBdXJdxuQQAAHgGDWwrfQX) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-jrBuf8psVHX1N1U1exidMk) · [index_networks](https://modal.com/apps/iskandr/main/ap-8AmHQu85eXyPcQo7lfoQS1) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-GCBG7rFF4vAsg8sa3e0esi) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-6vK8PDCHKLBLnXCeV2b5mV) · [nanogpt](https://modal.com/apps/iskandr/main/ap-HMMzW5QbMUt0nrEYT6iGIc) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-xWxIs98vfqoKlWYSrBFkCg)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-JSN7Po2aqmlSPqTHJQAUOz) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-NOefGBV4xcUU9oDEfpYwKC) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-tZSAsilULZU42XxD1m4tIH) · [index_networks](https://modal.com/apps/iskandr/main/ap-BahCza6Yoktw0ty78YnJVP) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-0DkN1aUWNTiNgovZqozuyb) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-v83XJxUo3p6n23Vf8mlxGO) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-XywOyaytwtjnLcf0oOlJ05) · [nanogpt](https://modal.com/apps/iskandr/main/ap-hSxG6sOJV9rxnWhiAiwoKU) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-mVAWTSjLbn9VrQpQq4YCnD)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.8/benchmarks)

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
| Parakeet (planned) | 0.193 | 1.005 | 0.630 | 0.579 |
| Parakeet (source order) | 213.539 | 52.526 | 1.072 | 0.297 |
| JAX jit (factored) | 0.127 | 1.731 | 0.196 | 0.182 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.163 | 0.524 | 0.437 | 0.205 |
| Parakeet (source order) | 0.792 | 0.658 | 0.305 | 0.180 |
| JAX jit (factored) | 0.095 | 0.290 | 0.154 | 0.083 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.136 | 0.537 | 0.477 | 0.222 |
| Parakeet (source order) | 1.022 | 1.040 | 0.345 | 0.205 |
| JAX jit (factored) | 0.104 | 0.490 | 0.131 | 0.062 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.370 | 2.954 | 0.958 | 0.609 |
| JAX jit (sorted segment reductions) | 0.569 | 5.099 | 0.359 | 0.453 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.691 | 1.356 | 0.545 | 0.457 |
| JAX jit (rolling hyperplanes) | 3.354 | 3.503 | 0.257 | 0.344 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.810 | 1.692 | 0.392 | 0.551 |
| Parakeet (Arrow input) | 3.848 | 5.273 | 0.266 | 0.227 |
| pandas Categorical | — | 0.056 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.194 | 1.136 | 0.224 | 0.185 |
| JAX jit (static dictionary) | 0.274 | 0.290 | 0.091 | 0.103 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

<!-- end measurements -->
