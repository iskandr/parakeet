# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.7 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.7) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.376 | 481.896 | 0.755 | 0.991 |
| Parakeet (comprehension) | 30.373 | 461.483 | 0.624 | 0.864 |
| Parakeet (par.* combinators) | 32.605 | 445.982 | 0.625 | 0.792 |
| Parakeet (par.map) | 30.385 | 441.643 | 0.263 | 0.744 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.402 | — | 0.255 | — |
| torch.compile | 17.867 | — | 6.302 | — |
| torch.compile (broadcast) | 75.221 | — | 6.906 | — |
| JAX jit | 130.932 | — | 0.376 | — |
| JAX jit (blocked GEMM) | 24.599 | 821.545 | 2.046 | 1.141 |
| Faiss (IndexFlatL2) | 18.286 | 85.692 | 0.112 | 0.095 |
| PyKeOps | 42.983 | 1,031.944 | 0.170 | 5.095 |
| Numba (parallel) | — | 1,222.774 | — | 2.149 |
| SciPy (cKDTree) | — | 2,901.638 | — | 2.533 |
| scikit-learn (brute) | — | 7,963.941 | — | 8.379 |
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
| Parakeet (NumPy style) · untiled | 7.805 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.171 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.820 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.184 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.396 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.227 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.356 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.236 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 101.131 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.461 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 101.168 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.468 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.377 | 2,379.069 | 1.870 | 2.645 |
| Parakeet (par.nn helpers) | 68.379 | 2,414.512 | 0.359 | 2.664 |
| Parakeet (comprehension) | 68.156 | 1,526.576 | 1.019 | 1.760 |
| Parakeet (par.* combinators) | 68.383 | 2,521.630 | 0.359 | 2.743 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.799 | — | 0.092 | — |
| torch.compile | 35.084 | — | 4.022 | — |
| torch.compile (broadcast) | 92.138 | — | 3.199 | — |
| JAX jit | 148.962 | — | 6.001 | — |
| JAX jit (blocked GEMM) | 48.941 | 4,140.451 | 1.565 | 5.127 |
| PyKeOps | 46.887 | 2,013.748 | 0.146 | 6.199 |
| Numba (parallel) | — | 2,127.891 | — | 3.616 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.783 | 2,676.564 | 2.310 | 3.000 |
| Parakeet (par.nn helpers) | 27.801 | 2,581.316 | 0.371 | 2.872 |
| Parakeet (par.* combinators) | 46.146 | 5,104.196 | 2.887 | 5.938 |
| CuPy | 123.226 | — | 5.315 | — |
| PyTorch SDPA | 13.004 | 138.463 | 0.077 | 0.194 |
| torch.compile | 13.153 | — | 0.126 | — |
| JAX jit | 22.408 | — | 3.470 | — |
| JAX jit (causal SDPA) | 22.429 | 1,540.914 | 0.530 | 1.623 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.698 | 4.152 | 0.451 | 0.243 |
| Parakeet (comprehension) | 13.466 | 4.175 | 0.412 | 0.220 |
| Parakeet (NumPy broadcast) | 13.469 | 4.018 | 0.300 | 0.222 |
| Parakeet (for loop) | 13.473 | 4.393 | 0.347 | 0.224 |
| CuPy | 26.370 | — | 0.936 | — |
| PyTorch (scatter_add) | 26.339 | 62.668 | 0.076 | 0.070 |
| torch.compile | 13.227 | — | 0.992 | — |
| JAX jit | 13.089 | — | 0.168 | — |
| JAX jit (segment sum) | 25.349 | 55.250 | 0.158 | 0.145 |
| Numba (parallel) | — | 9.846 | — | 2.071 |
| Numba (serial) | — | 31.868 | — | 0.310 |
| NumPy | — | 101.665 | — | 0.105 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 23.951 | 0.875 |
| Parakeet (pure BFS, multicore) | 19.501 | 0.957 |
| Parakeet (BFS->DFS, 1T) | 27.646 | 1.042 |
| Parakeet (BFS->DFS, multicore) | 18.717 | 1.142 |
| scikit-learn (HistGB) | 85.132 | 0.117 |
| LightGBM (1 tree) | 5.721 | 0.042 |
| XGBoost (hist, 1 tree) | 3.976 | 0.017 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.197 | 0.010 |
| Parakeet (pure BFS, multicore) | 9.660 | 0.013 |
| Parakeet (BFS->DFS, 1T) | 10.209 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 9.142 | 0.009 |
| scikit-learn (HistGB) | 64.346 | 0.076 |
| LightGBM (1 tree) | 7.005 | 0.026 |
| XGBoost (hist, 1 tree) | 3.870 | 0.014 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.711 | 3,755.040 | 1.597 | 4.895 |
| Parakeet (par.nn helpers) | 37.768 | 3,874.899 | 0.263 | 3.534 |
| Parakeet (par.* combinators) | 86.782 | 107,708.224 | 1.600 | 111.938 |
| CuPy | 75.075 | — | 0.646 | — |
| PyTorch (cross_entropy) | 21.331 | 717.474 | 0.022 | 0.818 |
| torch.compile | 12.807 | — | 1.810 | — |
| JAX jit | 15.287 | — | 4.811 | — |
| JAX jit (blocked logsumexp) | 21.641 | 993.275 | 1.235 | 1.261 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 5.980 | 29.859 | 0.490 | 0.149 | 0 | 0 | — |
| Parakeet functional FP32 | 4.459 | 29.826 | 11.302 | 7.791 | 6.3e-08 | 1.1e-07 | 82 |
| Parakeet functional TF32 | 3.458 | — | 8.314 | — | 7.7e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.220 | — | 10.498 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 2.378 | 12.921 | 11.825 | 24.406 | 6e-08 | 6.4e-08 | — |
| torch.compile TF32 | 2.396 | — | 4.246 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.314 | — | 7.528 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 1.827 | 29.503 | 35.516 | 1.569 | 1.2e-07 | 1e-07 | — |
| JAX jit TF32 | 1.497 | — | 12.053 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.526 | 26.007 | 8.561 | 0.598 | 1.2e-07 | 9e-08 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.233 | — | 4.702 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 50.471 | — | 7.704 | — | 1.1e-07 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 11.494 | 159.556 | 0.021 | 0.480 | 0 | 0 | — |
| Parakeet functional FP32 | 24.789 | 248.367 | 19.700 | 21.866 | 2.5e-07 | 2.1e-07 | 149 |
| Parakeet functional TF32 | 8.256 | — | 15.522 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 9.758 | — | 21.199 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.389 | 100.526 | 13.407 | 13.786 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.004 | — | 10.430 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.062 | — | 10.156 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.330 | 199.721 | 50.175 | 1.018 | 1.7e-07 | 1.8e-07 | — |
| JAX jit TF32 | 4.888 | — | 16.290 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.280 | 187.420 | 14.105 | 0.916 | 1.7e-07 | 1.9e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.042 | — | 6.464 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 233.450 | — | 20.608 | — | 1.9e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.738 | 745.548 | 0.059 | 1.589 | 0 | 0 | — |
| Parakeet functional FP32 | 107.183 | 1,213.453 | 41.228 | 42.412 | 2.5e-07 | 1.5e-07 | 216 |
| Parakeet functional TF32 | 31.014 | — | 33.953 | — | 8.1e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 34.795 | — | 44.396 | — | 8.2e-05 (6 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.591 | 495.523 | 21.153 | 21.724 | 1.8e-07 | 1e-07 | — |
| torch.compile TF32 | 15.531 | — | 18.685 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 20.256 | — | 0.029 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 44.484 | 1,007.653 | 45.746 | 2.166 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.661 | — | 18.972 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.861 | 1,304.713 | 16.726 | 2.319 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.729 | — | 7.663 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,174.229 | — | 42.253 | — | 1.5e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.7/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 11.402 | 0.523 |
| Parakeet TF32 PTX | 10.560 | 24.511 |
| Parakeet TF32 NVRTC | 8.154 | 22.482 |
| Parakeet TF32 nvcc | 8.328 | 23.188 |
| torch.compile FP32 | 8.255 | 12.016 |
| torch.compile TF32 | 3.679 | 7.489 |
| torch.compile SDPA TF32 | 3.866 | 6.821 |
| JAX jit FP32 | 9.212 | 49.372 |
| JAX jit TF32 | 4.939 | 16.285 |
| JAX tuned (QKV + SDPA) FP32 | 8.257 | 14.508 |
| JAX tuned (QKV + SDPA) TF32 | 4.022 | 6.513 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.108 | 910.516 | 0.474 | 2.433 |
| Parakeet (2D comprehension) | 24.972 | 781.168 | 0.322 | 0.987 |
| PyTorch (CUDA eager) | 301.857 | — | 0.404 | — |
| PyTorch (CUDA torch.compile) | 16.273 | — | 109.041 | — |
| JAX (CUDA jit) | 26.085 | — | 5.468 | — |
| Numba (parallel) | — | 771.410 | — | 1.479 |
| PyTorch (shifted stencil) | — | 11,670.891 | — | 10.779 |
| JAX (jit shifted stencil) | — | 1,524.609 | — | 2.072 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 66.135 | 664.042 | 2.215 | 1.147 |
| Parakeet (online parfor, O(N) mem) | 1,169.156 | 937.322 | 1.495 | 1.149 |
| PyTorch (CUDA eager) | 46.822 | — | 0.292 | — |
| PyTorch (CUDA torch.compile) | 16.113 | — | 24.349 | — |
| JAX (CUDA jit) | 12.403 | — | 4.064 | — |
| SciPy (cdist + logsumexp) | — | 12,170.114 | — | 12.155 |
| Numba (parallel online) | — | 1,054.574 | — | 2.802 |
| PyTorch (cdist + logsumexp) | — | 2,557.252 | — | 2.420 |
| JAX (jit + logsumexp) | — | 918.671 | — | 1.062 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.403 | 556.018 | 0.268 | 0.733 |
| Parakeet (NumPy vectorized) | 10.197 | 561.385 | 0.487 | 0.893 |
| PyTorch (CUDA eager) | 871.487 | — | 0.872 | — |
| JAX (CUDA jit) | 34.826 | — | 0.176 | — |
| NumPy (vectorized RK4) | — | 38,996.407 | — | 54.264 |
| Numba (parallel) | — | 539.360 | — | 0.940 |
| PyTorch (vectorized RK4) | — | 7,709.006 | — | 7.322 |
| JAX (jit + fori_loop) | — | 4,504.779 | — | 4.080 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,003.387 | 166.306 | 1.244 | 0.411 |
| Parakeet (par.value_and_grad) | 74.577 | 811.748 | 0.799 | 1.215 |
| Parakeet (closed-form grad) | 71.865 | 873.580 | 0.746 | 1.333 |
| PyTorch (CUDA autograd) | 35.342 | — | 0.105 | — |
| JAX (CUDA jit + value_and_grad) | 31.898 | — | 0.442 | — |
| NumPy (vectorized GD) | — | 781.724 | — | 0.765 |
| Numba (parallel) | — | 197.531 | — | 1.330 |
| PyTorch (autograd GD) | — | 4,390.292 | — | 4.186 |
| JAX (jit + value_and_grad) | — | 3,082.875 | — | 3.160 |
| scikit-learn (L-BFGS solver) | — | 239.983 | — | 0.287 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.258 | 19.245 | 0.325 | 0.488 |
| JAX (sorted segment sum) | 6.684 | — | 0.171 | — |
| Parakeet (comprehension) | — | 16.777 | — | 0.243 |
| Parakeet (loop, 1T) | — | 18.856 | — | 0.233 |
| SciPy (scipy.sparse CSR) | — | 40.551 | — | 0.042 |
| Numba (parallel) | — | 29.634 | — | 0.830 |
| PyTorch (sparse CSR mm) | — | 20.439 | — | 0.055 |
| JAX (jit segment_sum) | — | 135.943 | — | 0.321 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.566 | 1.651 | 0.341 | 0.212 |
| JAX (batched anti-diagonals) | 4.189 | — | 0.144 | — |
| Parakeet (loop, 1T) | — | 30.351 | — | 0.219 |
| Numba (parallel) | — | 2.457 | — | 0.926 |
| NumPy (anti-diagonal batched) | — | 1,010.132 | — | 1.014 |
| PyTorch (anti-diagonal batched) | — | 168.597 | — | 0.201 |
| JAX (vmap + lax.scan) | — | 43.385 | — | 0.314 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.335 | 2.111 | 0.391 | 0.235 |
| JAX (jit + lax.scan) | 3.623 | 39.975 | 0.139 | 0.196 |
| NumPy (batched vectorized) | — | 369.353 | — | 0.392 |
| Numba (parallel) | — | 2.453 | — | 1.439 |
| PyTorch (batched vectorized) | — | 55.473 | — | 0.066 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.678 | 15.258 | 0.348 | 2.369 |
| Parakeet (par.map) | 0.598 | — | 0.272 | — |
| Parakeet (comprehension) | 0.649 | 13.816 | 0.255 | 0.212 |
| PyTorch (torch.compile) | 0.134 | — | 2.626 | — |
| PyTorch (eager) | 0.661 | — | 0.054 | — |
| JAX (jit) | 0.284 | — | 0.165 | — |
| Parakeet (par operators) | — | 15.920 | — | 0.240 |
| Parakeet (loop, 1T) | — | 16.679 | — | 0.219 |
| NumPy (broadcast) | — | 169.785 | — | 0.198 |
| Numba (parallel) | — | 4.130 | — | 1.101 |
| Numba (1T) | — | 88.611 | — | 0.415 |
| PyTorch (CPU) | — | 54.975 | — | 0.151 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.207 | — | 0.252 | — |
| Parakeet (comprehension) | 0.202 | 3.904 | 0.252 | 0.235 |
| JAX (jit) | 4.216 | — | 0.105 | — |
| Parakeet (par operators) | — | 3.980 | — | 0.229 |
| Parakeet (loop, 1T) | — | 85.648 | — | 0.283 |
| NumPy (vectorized) | — | 1,587.715 | — | 1.434 |
| Numba (parallel) | — | 6.791 | — | 0.645 |
| Numba (1T) | — | 80.313 | — | 0.316 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.104 | — | 0.242 | — |
| Parakeet (NumPy) | 2.354 | 19.971 | 1.810 | 0.553 |
| Parakeet (comprehension) | 9.237 | 3.890 | 1.817 | 0.244 |
| PyTorch (torch.compile) | 0.411 | — | 1.107 | — |
| JAX (jit) | 0.504 | — | 1.677 | — |
| Parakeet (par operators) | — | 2.829 | — | 0.203 |
| Parakeet (loop, 1T) | — | 56.877 | — | 0.286 |
| NumPy (broadcast) | — | 970.568 | — | 0.979 |
| Numba (parallel) | — | 3.790 | — | 0.532 |
| PyTorch (broadcast) | — | 109.068 | — | 0.107 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.951 | 18.407 | 0.467 | 0.401 |
| Parakeet (par.parfor) | 24.400 | — | 0.320 | — |
| Parakeet (comprehension) | 0.761 | 19.271 | 0.325 | 0.343 |
| PyTorch (torch.compile) | 0.288 | — | 3.495 | — |
| JAX (jit) | 2.110 | — | 0.076 | — |
| Parakeet (par operators) | — | 11.122 | — | 0.297 |
| Parakeet (loop, 1T) | — | 57.282 | — | 0.347 |
| NumPy (slicing) | — | 28.267 | — | 0.034 |
| Numba (parallel) | — | 12.688 | — | 0.543 |
| PyTorch (conv2d) | — | 65.976 | — | 0.089 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.502 | — | 0.259 | — |
| JAX (associative_scan) | 0.813 | — | 1.514 | — |
| Parakeet (parallel scan) | — | 16.935 | — | 0.233 |
| Parakeet (SciPy lfilter) | — | 4.046 | — | 0.250 |
| Parakeet (1T) | — | 32.785 | — | 0.201 |
| SciPy (lfilter) | — | 56.688 | — | 0.057 |
| Numba (1T) | — | 18.907 | — | 0.176 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.184 | 23.179 | 0.862 | 0.542 |
| Parakeet (comprehension) | 4.216 | 23.291 | 0.785 | 0.523 |
| PyTorch (torch.compile) | 0.438 | — | 1.922 | — |
| JAX (jit) | 0.865 | — | 0.516 | — |
| Parakeet (loop, 1T) | — | 292.258 | — | 0.708 |
| NumPy (matmul + add.at) | — | 138.736 | — | 0.143 |
| Numba (parallel) | — | 13.146 | — | 3.217 |
| PyTorch (cdist + scatter) | — | 29.029 | — | 0.048 |
| scikit-learn (KMeans, 1 iter) | — | 62.423 | — | 0.109 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.7/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.808 | — | 0.607 |
| Parakeet (Myers, 1T) | — | 4.499 | — | 0.228 |
| Parakeet (naive DP, multicore) | — | 3.801 | — | 0.274 |
| edlib (C++ Myers) | — | 7.531 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.966 | — | 0.005 |
| Numba (parallel) | — | 0.723 | — | 2.558 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.678 | — | 1.393 | — |
| PyTorch (torch.compile float32) | 0.759 | — | 2.495 | — |
| Parakeet (tiled, multicore) | — | 35.945 | — | 1.899 |
| Parakeet (tiled, 1T) | — | 59.465 | — | 0.485 |
| Parakeet (naive loop, 1T) | — | 73.600 | — | 0.278 |
| RDKit (C++ BulkTanimoto) | — | 305.766 | — | 0.313 |
| Numba (parallel) | — | 3.524 | — | 0.863 |
| SciPy (cdist jaccard) | — | 7,877.141 | — | 7.910 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.991 | 8.440 | 0.770 | 0.051 |
| Parakeet (par.map, multicore) | — | 1.423 | — | 4.579 |
| Parakeet (comprehension, multicore) | — | 1.444 | — | 3.939 |
| Parakeet (naive loop, 1T) | — | 16.039 | — | 2.486 |
| NumPy (batched SVD) | — | 27.076 | — | 0.029 |
| Biotite (batched f32) | — | 27.061 | — | 0.028 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 21.173 | — | 0.447 | — |
| PyTorch (scatter_add) | 0.880 | — | 0.029 | — |
| Parakeet (scatter, multicore) | — | 24.046 | — | 0.357 |
| Parakeet (scatter, 1T) | — | 21.235 | — | 0.245 |
| Parakeet (naive loop, 1T) | — | 21.087 | — | 0.259 |
| NumPy (6× bincount) | — | 34.707 | — | 0.035 |
| Numba (1T) | — | 7.542 | — | 0.273 |
| Numba (parallel) | — | 65.591 | — | 3.445 |
| PyTorch (scatter) | — | 16.722 | — | 0.024 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.265 | 1.390 | 0.605 | 0.644 |
| Parakeet (par.parfor) | 0.251 | 1.337 | 0.382 | 0.319 |
| Parakeet (NumPy) | 0.472 | 7.197 | 2.694 | 2.920 |
| PyTorch (torch.compile) | 0.089 | — | 2.140 | — |
| JAX (jit) | 0.229 | — | 0.404 | — |
| Parakeet (loop, 1T) | — | 10.644 | — | 0.333 |
| NumPy (broadcast) | — | 32.643 | — | 0.035 |
| Biotite (dihedral) | — | 42.881 | — | 0.043 |
| Numba (parallel) | — | 1.434 | — | 1.010 |
| PyTorch (vectorized) | — | 10.649 | — | 0.015 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.661 | — | 0.438 | — |
| Parakeet (filter_pairs) | 1.989 | — | 0.364 | — |
| PyTorch (cdist + nonzero) | 0.886 | — | 0.036 | — |
| Parakeet (cell list, multicore) | — | 1.751 | — | 0.825 |
| Parakeet (filtered comprehension) | — | 2.096 | — | 0.353 |
| Parakeet (par.filter_pairs) | — | 3.275 | — | 0.279 |
| Parakeet (loop, 1T) | — | 15.395 | — | 0.719 |
| SciPy (cKDTree.query_pairs) | — | 5.639 | — | 0.007 |
| Biotite (CellList) | — | 7.962 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 4.815 | — | 1.488 |
| SciPy (cdist full matrix) | — | 100.223 | — | 0.115 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.115 | 0.361 |
| Parakeet (traceback, multicore) | 1.413 | 0.642 |
| Parakeet (traceback, 1T) | 42.048 | 0.628 |
| Biopython (C PairwiseAligner) | 16.392 | 0.017 |
| Biotite (Cython align_optimal) | 24.574 | 0.026 |
| parasail (C SIMD) | 13.036 | 0.014 |
| Numba (parallel) | 1.397 | 1.609 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.872 | 0.603 |
| Parakeet (c, 1T) | 9.925 | 0.531 |
| minimap2 (mappy, multithreaded) | 96.078 | 0.099 |
| minimap2 (mappy, 1T) | 1,277.329 | 1.413 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 179.531 | 0.658 |
| Parakeet (read comprehension) | 192.602 | 0.706 |
| Parakeet (rolling loop, 1T) | 564.733 | 1.073 |
| Numba (parallel rolling) | 525.713 | 4.344 |
| Biotite (KmerAlphabet) | 5,778.754 | 10.237 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.228 | 0.804 |
| Parakeet (k-mer + EM, multicore) | 141.165 | 0.732 |
| Parakeet (rolling EC + EM, 1T) | 81.674 | 0.742 |
| salmon quant (C++ CLI, multithreaded) | 1,018.045 | 1.042 |
| minimap2 (mappy, multithreaded) + EM | 3,347.493 | 3.649 |
| Numba (parallel EC + EM) | 72.817 | 5.004 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.402 | 1.893 |
| Parakeet (1T) | 25.700 | 0.029 |
| Numba (parallel, 32T) | 13.383 | 13.385 |
| isovar (openvax Python) | 16,023.085 | 16.203 |
| Python (pure reference) | 2,519.859 | 2.485 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.7/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 2.237 | 0.598 |
| Parakeet (pandas, dense keys) | 4.594 | 1.083 |
| Parakeet (SeriesGroupBy .agg) | 4.394 | 0.660 |
| Parakeet (pandas, dynamic keys) | 49.265 | 0.902 |
| Parakeet (direct pd.DataFrame) | 51.355 | 0.057 |
| pandas (eager) | 20.666 | 0.022 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 60.587 | 0.772 |
| Parakeet (direct pd.DataFrame) | 64.845 | 0.069 |
| pandas (eager) | 17.180 | 0.025 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 17.535 | 0.981 |
| Parakeet (direct pd.DataFrame) | 23.648 | 0.024 |
| pandas (eager) | 9.182 | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.792 | 0.361 |
| Parakeet (direct pd.DataFrame) | 10.078 | 0.011 |
| pandas (eager) | 5.324 | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.634 | 0.561 |
| Parakeet (direct pd.Series) | 5.324 | 0.005 |
| pandas (eager) | 24.441 | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 24.246 | 0.581 |
| Parakeet (direct pd.Series) | 10.298 | 0.025 |
| pandas (eager) | 28.810 | 0.036 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.249 | 0.499 |
| pandas (eager, object str) | 18.183 | 0.022 |
| Parakeet (direct pd.Series Arrow) | 2.874 | 0.003 |
| pandas (eager, pyarrow str) | 18.882 | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 14.294 | 0.793 |
| Parakeet (direct pd.Series Float64) | 15.182 | 0.014 |
| pandas (eager) | 27.173 | 0.034 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 5.513 | 0.387 |
| Parakeet (direct pd.DataFrame) | 10.984 | 0.012 |
| pandas (eager) | 27.182 | 0.029 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.622 | 0.221 |
| Python class + NumPy (eager) | 3.581 | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.599 | 0.192 |
| Parakeet (Alphabet LUT) | 1.330 | 0.186 |
| Parakeet (loop, 1T) | 2.662 | 0.158 |
| NumPy (broadcast) | 20.102 | 0.016 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.464 | 0.571 |
| Parakeet (comprehension) | 0.455 | 0.332 |
| Parakeet (par.* combinators) | 0.443 | 0.313 |
| Parakeet (par.map) | 0.481 | 0.306 |
| Parakeet (for loop) | 0.571 | 0.306 |
| Numba (parallel) | 0.256 | 0.837 |
| Faiss (IndexFlatL2) | 0.066 | 0.003 |
| SciPy (cKDTree) | 6.528 | 0.007 |
| scikit-learn (brute) | 0.784 | 0.020 |
| PyKeOps | 0.084 | 4.526 |
| PyTorch (cdist) | 0.388 | 0.016 |
| NumPy | 12.393 | 0.015 |
| JAX jit (blocked GEMM) | 1.659 | 0.201 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.194 | 0.421 |
| Parakeet (par.nn helpers) | 1.226 | 0.308 |
| Parakeet (comprehension) | 0.816 | 0.269 |
| Parakeet (par.* combinators) | 1.142 | 0.301 |
| Parakeet (for loop) | 2.996 | 0.299 |
| Numba (parallel) | 0.609 | 1.522 |
| PyKeOps | 0.169 | 4.631 |
| SciPy (cdist) | 1.086 | 0.010 |
| PyTorch (cdist) | 0.735 | 0.006 |
| NumPy | 13.671 | 0.015 |
| JAX jit (blocked GEMM) | 2.069 | 0.083 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.549 | 0.002 |
| Parakeet (comprehension) | 1.575 | 0.002 |
| Parakeet (par.* combinators) | 1.615 | 0.002 |
| Parakeet (par.map) | 1.540 | 0.002 |
| Parakeet (for loop) | 1.562 | 0.002 |
| Numba (parallel) | 4.296 | 0.004 |
| Faiss (IndexFlatL2) | 0.733 | 0.002 |
| SciPy (cKDTree) | 11.670 | 0.019 |
| scikit-learn (brute) | 15.444 | 0.015 |
| PyKeOps | 2.269 | 0.004 |
| PyTorch (cdist) | 1.492 | 0.019 |
| NumPy | 289.569 | 0.292 |
| JAX jit (blocked GEMM) | 6.422 | 0.095 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.946 | 0.006 |
| Parakeet (par.nn helpers) | 5.132 | 0.005 |
| Parakeet (comprehension) | 3.652 | 0.004 |
| Parakeet (par.* combinators) | 4.982 | 0.005 |
| Parakeet (for loop) | 22.609 | 0.017 |
| Numba (parallel) | 5.772 | 0.008 |
| PyKeOps | 4.194 | 0.007 |
| SciPy (cdist) | 70.686 | 0.069 |
| PyTorch (cdist) | 4.835 | 0.057 |
| NumPy | 272.380 | 0.308 |
| JAX jit (blocked GEMM) | 9.201 | 0.087 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.535 | 0.235 |
| Parakeet (par.nn helpers) | 1.551 | 0.241 |
| Parakeet (par.* combinators) | 8.967 | 0.799 |
| PyTorch SDPA | 0.284 | 0.003 |
| NumPy | 4.765 | 0.031 |
| JAX jit (causal SDPA) | 2.752 | 0.083 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.602 | 0.274 |
| Parakeet (par.nn helpers) | 1.913 | 0.264 |
| Parakeet (par.* combinators) | 16.319 | 0.242 |
| PyTorch (cross_entropy) | 0.371 | 0.004 |
| NumPy | 1.866 | 0.010 |
| JAX jit (blocked logsumexp) | 3.005 | 0.099 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.617 | 0.235 |
| Parakeet (comprehension) | 0.615 | 0.236 |
| Parakeet (NumPy broadcast) | 0.562 | 0.226 |
| Parakeet (for loop) | 0.587 | 0.223 |
| Numba (parallel) | 0.428 | 2.066 |
| Numba (serial) | 0.207 | 0.361 |
| PyTorch (scatter_add) | 0.387 | 0.001 |
| NumPy | 0.622 | 0.001 |
| JAX jit (segment sum) | 0.576 | 0.123 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.7 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`701558bef283`](https://github.com/iskandr/parakeet/commit/701558bef2838ed266b362b343e4b8b092aa852b).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-H27pQ8tNa5QrGDnCNrOQVP) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-nkgVTS8X8dw7U2wAsB2kcC) · [index_networks](https://modal.com/apps/iskandr/main/ap-eV3Qtn46zQAR8FhSjUg7zW) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-Srwy21rJrnaGHD2D5e36IN) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-FcU84h2scjoVw8h4ntBKIW) · [nanogpt](https://modal.com/apps/iskandr/main/ap-LcqBtgQ1jaCUOWEqCLmXb8) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-KOy07aK82eN8Hq8OC2PWkX)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-xSEMMPKZRQPX5cvznfuzXu) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-K8OQUc4GyM4lUYlMA1qZZQ) · [index_networks](https://modal.com/apps/iskandr/main/ap-8Sgs5BNhrPVHAFT4dtgFx8) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-vi38CsPm1iSdYqXElohnJy) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-bInqn7Levz541BaqIKLsJ3) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-F27kU9B2WRLe4wd92tqGj2) · [nanogpt](https://modal.com/apps/iskandr/main/ap-pJ7eXq4nRrlCEkTQx0qzS6) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-PwS8TbvTPq7rfQPMAkqU1l)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.7/benchmarks)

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
| Parakeet (planned) | 0.221 | 0.688 | 0.711 | 0.527 |
| Parakeet (source order) | 213.884 | 23.820 | 1.158 | 0.223 |
| JAX jit (factored) | 0.264 | 0.669 | 0.227 | 0.160 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.208 | 0.756 | 0.481 | 0.222 |
| Parakeet (source order) | 0.826 | 0.478 | 0.348 | 0.191 |
| JAX jit (factored) | 0.270 | 0.235 | 0.228 | 0.094 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.179 | 0.715 | 0.512 | 0.247 |
| Parakeet (source order) | 1.048 | 1.175 | 0.384 | 0.238 |
| JAX jit (factored) | 0.245 | 0.693 | 0.148 | 0.071 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.316 | 5.772 | 0.586 | 0.736 |
| JAX jit (sorted segment reductions) | 0.517 | 5.767 | 0.319 | 0.480 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.560 | 1.333 | 0.387 | 0.480 |
| JAX jit (rolling hyperplanes) | 2.600 | 3.483 | 0.174 | 0.362 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

<!-- end measurements -->
