# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.13 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.13) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.295 | 418.205 | 0.676 | 1.176 |
| Parakeet (comprehension) | 30.310 | 434.105 | 0.584 | 0.890 |
| Parakeet (par.* combinators) | 32.535 | 420.343 | 0.589 | 0.827 |
| Parakeet (par.map) | 30.309 | 432.865 | 0.234 | 0.824 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.158 | — | 0.218 | — |
| torch.compile | 19.136 | — | 5.306 | — |
| torch.compile (broadcast) | 79.499 | — | 6.822 | — |
| JAX jit | 130.627 | — | 0.310 | — |
| JAX jit (blocked GEMM) | 24.894 | 838.055 | 1.923 | 1.452 |
| Faiss (IndexFlatL2) | 17.716 | 795.908 | 0.090 | 0.965 |
| PyKeOps | 42.835 | 1,357.075 | 0.169 | 7.674 |
| Numba (parallel) | — | 1,717.975 | — | 2.921 |
| SciPy (cKDTree) | — | 2,775.399 | — | 3.104 |
| scikit-learn (brute) | — | 11,875.942 | — | 11.619 |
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
| Parakeet (NumPy style) · untiled | 6.431 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.147 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.443 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.162 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.268 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.208 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.289 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.217 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.657 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.446 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.667 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.451 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.490 | 2,682.620 | 1.864 | 3.271 |
| Parakeet (par.nn helpers) | 68.381 | 2,652.388 | 0.330 | 3.123 |
| Parakeet (comprehension) | 68.310 | 1,811.175 | 0.997 | 2.094 |
| Parakeet (par.* combinators) | 68.438 | 2,650.583 | 0.330 | 2.975 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.681 | — | 0.093 | — |
| torch.compile | 37.291 | — | 3.758 | — |
| torch.compile (broadcast) | 97.557 | — | 3.032 | — |
| JAX jit | 149.932 | — | 7.041 | — |
| JAX jit (blocked GEMM) | 50.323 | 4,772.486 | 1.588 | 7.053 |
| PyKeOps | 46.740 | 2,415.324 | 0.136 | 8.113 |
| Numba (parallel) | — | 2,608.623 | — | 4.580 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.749 | 3,723.536 | 2.295 | 4.042 |
| Parakeet (par.nn helpers) | 27.833 | 3,843.298 | 0.340 | 4.053 |
| Parakeet (par.* combinators) | 46.569 | 6,202.961 | 2.864 | 7.539 |
| CuPy | 125.315 | — | 4.691 | — |
| PyTorch SDPA | 14.148 | 188.890 | 0.061 | 0.224 |
| torch.compile | 14.179 | — | 0.108 | — |
| JAX jit | 23.561 | — | 3.388 | — |
| JAX jit (causal SDPA) | 23.430 | 2,164.466 | 0.490 | 2.120 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.429 | 18.838 | 0.416 | 0.399 |
| Parakeet (comprehension) | 13.431 | 17.330 | 0.368 | 0.320 |
| Parakeet (NumPy broadcast) | 13.428 | 22.951 | 0.273 | 0.333 |
| Parakeet (for loop) | 13.428 | 22.796 | 0.311 | 0.316 |
| CuPy | 26.336 | — | 0.851 | — |
| PyTorch (scatter_add) | 26.340 | 74.294 | 0.063 | 0.096 |
| torch.compile | 13.215 | — | 0.814 | — |
| JAX jit | 12.998 | — | 0.154 | — |
| JAX jit (segment sum) | 16.599 | 83.827 | 0.141 | 0.187 |
| Numba (parallel) | — | 26.393 | — | 2.956 |
| Numba (serial) | — | 54.035 | — | 0.461 |
| NumPy | — | 124.131 | — | 0.124 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 25.594 | 0.973 |
| Parakeet (pure BFS, multicore) | 13.097 | 0.967 |
| Parakeet (BFS->DFS, 1T) | 26.312 | 1.072 |
| Parakeet (BFS->DFS, multicore) | 15.201 | 1.220 |
| scikit-learn (HistGB) | 70.911 | 0.127 |
| LightGBM (1 tree) | 4.728 | 0.037 |
| XGBoost (hist, 1 tree) | 3.398 | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.754 | 0.015 |
| Parakeet (pure BFS, multicore) | 6.687 | 0.007 |
| Parakeet (BFS->DFS, 1T) | 10.304 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 6.701 | 0.007 |
| scikit-learn (HistGB) | 56.645 | 0.070 |
| LightGBM (1 tree) | 6.632 | 0.028 |
| XGBoost (hist, 1 tree) | 3.497 | 0.017 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.951 | 10,866.214 | 1.353 | 13.270 |
| Parakeet (par.nn helpers) | 38.052 | 11,858.244 | 0.237 | 13.495 |
| Parakeet (par.* combinators) | 88.984 | 135,578.226 | 1.553 | 130.449 |
| CuPy | 77.197 | — | 0.605 | — |
| PyTorch (cross_entropy) | 20.698 | 911.906 | 0.021 | 0.931 |
| torch.compile | 13.802 | — | 1.609 | — |
| JAX jit | 16.224 | — | 4.758 | — |
| JAX jit (blocked logsumexp) | 23.191 | 2,310.605 | 1.241 | 2.251 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 5.709 | 43.811 | 0.486 | 0.138 | 0 | 0 | — |
| Parakeet functional FP32 | 4.524 | 35.014 | 11.305 | 10.574 | 9.4e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.478 | — | 8.145 | — | 7.5e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.563 | — | 10.405 | — | 7.6e-05 | — | 112 |
| torch.compile FP32 | 2.267 | 16.090 | 11.851 | 25.089 | 4.7e-08 | 1e-07 | — |
| torch.compile TF32 | 2.321 | — | 4.180 | — | 6.9e-05 | — | — |
| torch.compile SDPA TF32 | 2.436 | — | 7.451 | — | 7e-05 | — | — |
| JAX jit FP32 | 1.906 | 30.646 | 36.104 | 1.721 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.536 | — | 12.037 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.529 | 29.328 | 8.838 | 0.746 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.130 | — | 4.531 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 43.488 | — | 10.621 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 11.395 | 210.240 | 0.020 | 0.487 | 0 | 0 | — |
| Parakeet functional FP32 | 25.054 | 301.976 | 19.386 | 26.356 | 2.2e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.308 | — | 15.562 | — | 7.9e-05 | — | 178 |
| Parakeet nn.Module TF32 | 10.207 | — | 21.085 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.380 | 149.343 | 13.365 | 18.590 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.791 | — | 10.453 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 3.942 | — | 10.056 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.209 | 352.103 | 49.637 | 1.643 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.641 | — | 16.128 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.346 | 278.553 | 14.144 | 1.578 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.045 | — | 6.291 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 329.282 | — | 23.990 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.967 | 1,045.076 | 0.060 | 1.958 | 0 | 0 | — |
| Parakeet functional FP32 | 107.910 | 1,666.818 | 42.219 | 58.595 | 2.4e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 31.599 | — | 35.143 | — | 8.2e-05 (4 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 35.861 | — | 46.967 | — | 8.2e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.345 | 885.871 | 21.680 | 33.526 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.618 | — | 18.868 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.958 | — | 0.029 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 45.017 | 1,343.874 | 46.354 | 2.912 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.941 | — | 18.843 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.500 | 1,403.076 | 15.680 | 2.783 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.724 | — | 7.748 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,633.469 | — | 51.844 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.13/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 14.111 | 0.730 |
| Parakeet TF32 PTX | 12.279 | 31.247 |
| Parakeet TF32 NVRTC | 10.746 | 30.657 |
| Parakeet TF32 nvcc | 10.234 | 29.774 |
| torch.compile FP32 | 8.355 | 15.276 |
| torch.compile TF32 | 4.634 | 8.578 |
| torch.compile SDPA TF32 | 4.833 | 8.404 |
| JAX jit FP32 | 11.852 | 59.485 |
| JAX jit TF32 | 5.163 | 18.649 |
| JAX tuned (QKV + SDPA) FP32 | 10.193 | 16.778 |
| JAX tuned (QKV + SDPA) TF32 | 4.597 | 7.534 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.887 | 1,336.569 | 0.449 | 3.620 |
| Parakeet (2D comprehension) | 25.431 | 1,144.030 | 0.325 | 1.402 |
| PyTorch (CUDA eager) | 316.383 | — | 0.414 | — |
| PyTorch (CUDA torch.compile) | 16.388 | — | 105.611 | — |
| JAX (CUDA jit) | 20.731 | — | 4.827 | — |
| Numba (parallel) | — | 1,027.761 | — | 2.023 |
| PyTorch (shifted stencil) | — | 15,676.798 | — | 18.669 |
| JAX (jit shifted stencil) | — | 2,219.651 | — | 2.931 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 51.315 | 755.994 | 1.960 | 1.241 |
| Parakeet (online parfor, O(N) mem) | 1,169.044 | 1,180.968 | 1.477 | 1.406 |
| PyTorch (CUDA eager) | 48.137 | — | 0.300 | — |
| PyTorch (CUDA torch.compile) | 16.379 | — | 23.432 | — |
| JAX (CUDA jit) | 12.295 | — | 4.174 | — |
| SciPy (cdist + logsumexp) | — | 25,905.535 | — | 22.652 |
| Numba (parallel online) | — | 1,317.925 | — | 3.601 |
| PyTorch (cdist + logsumexp) | — | 3,214.708 | — | 3.260 |
| JAX (jit + logsumexp) | — | 1,799.196 | — | 1.878 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.606 | 628.776 | 0.272 | 0.839 |
| Parakeet (NumPy vectorized) | 9.829 | 630.242 | 0.504 | 1.112 |
| PyTorch (CUDA eager) | 905.654 | — | 0.906 | — |
| JAX (CUDA jit) | 35.959 | — | 0.168 | — |
| NumPy (vectorized RK4) | — | 33,598.500 | — | 35.689 |
| Numba (parallel) | — | 639.076 | — | 1.255 |
| PyTorch (vectorized RK4) | — | 12,037.685 | — | 12.318 |
| JAX (jit + fori_loop) | — | 5,248.200 | — | 5.649 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,033.458 | 1,017.839 | 1.227 | 1.298 |
| Parakeet (par.value_and_grad) | 74.983 | 3,382.047 | 0.770 | 3.695 |
| Parakeet (closed-form grad) | 73.093 | 3,099.160 | 0.751 | 3.757 |
| PyTorch (CUDA autograd) | 36.699 | — | 0.118 | — |
| JAX (CUDA jit + value_and_grad) | 32.715 | — | 0.402 | — |
| NumPy (vectorized GD) | — | 2,745.566 | — | 2.695 |
| Numba (parallel) | — | 1,024.310 | — | 2.573 |
| PyTorch (autograd GD) | — | 7,386.039 | — | 7.051 |
| JAX (jit + value_and_grad) | — | 5,261.335 | — | 5.204 |
| scikit-learn (L-BFGS solver) | — | 498.296 | — | 0.566 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.102 | 26.059 | 0.319 | 0.600 |
| JAX (sorted segment sum) | 6.716 | — | 0.163 | — |
| Parakeet (comprehension) | — | 21.114 | — | 0.349 |
| Parakeet (loop, 1T) | — | 20.370 | — | 0.315 |
| SciPy (scipy.sparse CSR) | — | 56.102 | — | 0.057 |
| Numba (parallel) | — | 37.113 | — | 1.164 |
| PyTorch (sparse CSR mm) | — | 30.449 | — | 0.110 |
| JAX (jit segment_sum) | — | 167.163 | — | 0.448 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.500 | 1.752 | 0.334 | 0.249 |
| JAX (batched anti-diagonals) | 3.744 | — | 0.131 | — |
| Parakeet (loop, 1T) | — | 25.881 | — | 0.372 |
| Numba (parallel) | — | 2.798 | — | 1.017 |
| NumPy (anti-diagonal batched) | — | 1,020.007 | — | 1.044 |
| PyTorch (anti-diagonal batched) | — | 159.588 | — | 0.159 |
| JAX (vmap + lax.scan) | — | 63.257 | — | 0.396 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.654 | 2.634 | 0.383 | 0.286 |
| JAX (jit + lax.scan) | 2.950 | 35.056 | 0.133 | 0.243 |
| NumPy (batched vectorized) | — | 378.180 | — | 0.388 |
| Numba (parallel) | — | 3.849 | — | 1.773 |
| PyTorch (batched vectorized) | — | 70.241 | — | 0.086 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.252 | 19.501 | 0.349 | 2.079 |
| Parakeet (par.map) | 0.266 | — | 0.269 | — |
| Parakeet (comprehension) | 0.248 | 14.995 | 0.253 | 0.303 |
| PyTorch (torch.compile) | 0.116 | — | 2.590 | — |
| PyTorch (eager) | 0.642 | — | 0.062 | — |
| JAX (jit) | 0.216 | — | 0.159 | — |
| Parakeet (par operators) | — | 11.157 | — | 0.231 |
| Parakeet (loop, 1T) | — | 12.177 | — | 0.214 |
| NumPy (broadcast) | — | 156.647 | — | 0.170 |
| Numba (parallel) | — | 3.792 | — | 1.156 |
| Numba (1T) | — | 83.356 | — | 0.352 |
| PyTorch (CPU) | — | 40.215 | — | 0.133 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.189 | — | 0.252 | — |
| Parakeet (comprehension) | 0.192 | 3.761 | 0.254 | 0.203 |
| JAX (jit) | 3.482 | — | 0.093 | — |
| Parakeet (par operators) | — | 3.667 | — | 0.208 |
| Parakeet (loop, 1T) | — | 89.310 | — | 0.279 |
| NumPy (vectorized) | — | 1,234.330 | — | 1.266 |
| Numba (parallel) | — | 7.061 | — | 0.626 |
| Numba (1T) | — | 84.186 | — | 0.300 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.778 | — | 0.246 | — |
| Parakeet (NumPy) | 1.980 | 18.784 | 1.792 | 0.562 |
| Parakeet (comprehension) | 7.287 | 3.602 | 1.829 | 0.271 |
| PyTorch (torch.compile) | 0.438 | — | 1.136 | — |
| JAX (jit) | 0.383 | — | 1.752 | — |
| Parakeet (par operators) | — | 2.672 | — | 0.216 |
| Parakeet (loop, 1T) | — | 60.010 | — | 0.296 |
| NumPy (broadcast) | — | 998.604 | — | 1.024 |
| Numba (parallel) | — | 3.510 | — | 0.577 |
| PyTorch (broadcast) | — | 103.551 | — | 0.088 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.787 | 22.176 | 0.468 | 0.417 |
| Parakeet (par.parfor) | 24.338 | — | 0.315 | — |
| Parakeet (comprehension) | 0.742 | 19.663 | 0.334 | 0.341 |
| PyTorch (torch.compile) | 0.261 | — | 3.393 | — |
| JAX (jit) | 1.702 | — | 0.060 | — |
| Parakeet (par operators) | — | 8.454 | — | 0.300 |
| Parakeet (loop, 1T) | — | 59.511 | — | 0.336 |
| NumPy (slicing) | — | 26.071 | — | 0.029 |
| Numba (parallel) | — | 10.098 | — | 0.541 |
| PyTorch (conv2d) | — | 79.640 | — | 0.091 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.249 | — | 0.261 | — |
| JAX (associative_scan) | 0.663 | — | 1.615 | — |
| Parakeet (parallel scan) | — | 14.092 | — | 0.239 |
| Parakeet (SciPy lfilter) | — | 2.563 | — | 0.241 |
| Parakeet (1T) | — | 31.184 | — | 0.212 |
| SciPy (lfilter) | — | 59.194 | — | 0.061 |
| Numba (1T) | — | 19.722 | — | 0.162 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.190 | 13.060 | 0.754 | 0.509 |
| Parakeet (comprehension) | 3.203 | 13.873 | 0.674 | 0.525 |
| PyTorch (torch.compile) | 0.439 | — | 1.687 | — |
| JAX (jit) | 0.874 | — | 0.417 | — |
| Parakeet (loop, 1T) | — | 310.639 | — | 0.812 |
| NumPy (matmul + add.at) | — | 123.853 | — | 0.127 |
| Numba (parallel) | — | 12.992 | — | 3.236 |
| PyTorch (cdist + scatter) | — | 21.836 | — | 0.042 |
| scikit-learn (KMeans, 1 iter) | — | 58.924 | — | 0.116 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 1.003 | — | 0.645 |
| Parakeet (Myers, 1T) | — | 4.590 | — | 0.247 |
| Parakeet (naive DP, multicore) | — | 5.155 | — | 0.283 |
| edlib (C++ Myers) | — | 7.456 | — | 0.009 |
| rapidfuzz (C++ SIMD) | — | 4.985 | — | 0.006 |
| Numba (parallel) | — | 0.968 | — | 3.178 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 3.998 | — | 1.401 | — |
| PyTorch (torch.compile float32) | 0.640 | — | 2.446 | — |
| Parakeet (tiled, multicore) | — | 36.915 | — | 2.033 |
| Parakeet (tiled, 1T) | — | 57.652 | — | 0.492 |
| Parakeet (naive loop, 1T) | — | 73.584 | — | 0.277 |
| RDKit (C++ BulkTanimoto) | — | 312.550 | — | 0.304 |
| Numba (parallel) | — | 4.054 | — | 0.848 |
| SciPy (cdist jaccard) | — | 8,087.653 | — | 8.129 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.713 | 7.957 | 0.787 | 0.047 |
| Parakeet (par.map, multicore) | — | 1.577 | — | 5.491 |
| Parakeet (comprehension, multicore) | — | 1.474 | — | 4.219 |
| Parakeet (naive loop, 1T) | — | 15.671 | — | 2.350 |
| NumPy (batched SVD) | — | 26.974 | — | 0.027 |
| Biotite (batched f32) | — | 26.425 | — | 0.029 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 23.458 | — | 0.457 | — |
| PyTorch (scatter_add) | 0.754 | — | 0.035 | — |
| Parakeet (scatter, multicore) | — | 21.999 | — | 0.513 |
| Parakeet (scatter, 1T) | — | 22.760 | — | 0.240 |
| Parakeet (naive loop, 1T) | — | 20.213 | — | 0.242 |
| NumPy (6× bincount) | — | 34.499 | — | 0.035 |
| Numba (1T) | — | 7.394 | — | 0.272 |
| Numba (parallel) | — | 69.161 | — | 3.464 |
| PyTorch (scatter) | — | 31.092 | — | 0.025 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.241 | 1.384 | 0.603 | 0.372 |
| Parakeet (par.parfor) | 0.232 | 1.256 | 0.374 | 0.308 |
| Parakeet (NumPy) | 0.410 | 6.721 | 2.810 | 2.744 |
| PyTorch (torch.compile) | 0.079 | — | 2.103 | — |
| JAX (jit) | 0.184 | — | 0.384 | — |
| Parakeet (loop, 1T) | — | 10.484 | — | 0.320 |
| NumPy (broadcast) | — | 36.650 | — | 0.041 |
| Biotite (dihedral) | — | 44.807 | — | 0.048 |
| Numba (parallel) | — | 1.545 | — | 1.039 |
| PyTorch (vectorized) | — | 12.904 | — | 0.037 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.213 | — | 0.439 | — |
| Parakeet (filter_pairs) | 1.655 | — | 0.359 | — |
| PyTorch (cdist + nonzero) | 0.837 | — | 0.041 | — |
| Parakeet (cell list, multicore) | — | 1.758 | — | 0.854 |
| Parakeet (filtered comprehension) | — | 3.079 | — | 0.330 |
| Parakeet (par.filter_pairs) | — | 3.327 | — | 0.305 |
| Parakeet (loop, 1T) | — | 16.373 | — | 0.302 |
| SciPy (cKDTree.query_pairs) | — | 6.016 | — | 0.007 |
| Biotite (CellList) | — | 8.144 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 5.230 | — | 1.528 |
| SciPy (cdist full matrix) | — | 125.629 | — | 0.134 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.417 | 0.358 |
| Parakeet (traceback, multicore) | 1.702 | 0.643 |
| Parakeet (traceback, 1T) | 30.137 | 0.629 |
| Biopython (C PairwiseAligner) | 15.506 | 0.018 |
| Biotite (Cython align_optimal) | 24.925 | 0.028 |
| parasail (C SIMD) | 13.785 | 0.014 |
| Numba (parallel) | 1.631 | 1.620 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.645 | 0.577 |
| Parakeet (c, 1T) | 10.004 | 0.533 |
| minimap2 (mappy, multithreaded) | 95.855 | 0.101 |
| minimap2 (mappy, 1T) | 1,286.079 | 1.532 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 188.417 | 0.657 |
| Parakeet (read comprehension) | 200.548 | 0.734 |
| Parakeet (rolling loop, 1T) | 297.799 | 0.743 |
| Numba (parallel rolling) | 541.415 | 4.447 |
| Biotite (KmerAlphabet) | 5,827.130 | 9.510 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 10.215 | 0.852 |
| Parakeet (k-mer + EM, multicore) | 144.071 | 0.754 |
| Parakeet (rolling EC + EM, 1T) | 79.467 | 0.753 |
| salmon quant (C++ CLI, multithreaded) | 1,013.242 | 1.047 |
| minimap2 (mappy, multithreaded) + EM | 3,345.325 | 3.512 |
| Numba (parallel EC + EM) | 71.482 | 5.154 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.250 | 1.725 |
| Parakeet (1T) | 25.260 | 0.029 |
| Numba (parallel, 32T) | 15.007 | 14.900 |
| isovar (openvax Python) | 15,786.582 | 16.838 |
| Python (pure reference) | 2,445.049 | 2.486 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.787 | 0.629 |
| Parakeet (pandas, dense keys) | 3.829 | 1.002 |
| Parakeet (SeriesGroupBy .agg) | 3.599 | 0.691 |
| Parakeet (pandas, dynamic keys) | 55.687 | 0.911 |
| Parakeet (direct pd.DataFrame) | 62.352 | 0.060 |
| pandas (eager) | 22.975 | 0.031 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 62.636 | 0.769 |
| Parakeet (direct pd.DataFrame) | 76.908 | 0.089 |
| pandas (eager) | 15.824 | 0.036 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 14.024 | 1.001 |
| Parakeet (direct pd.DataFrame) | 18.210 | 0.020 |
| pandas (eager) | 8.203 | 0.017 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.358 | 0.362 |
| Parakeet (direct pd.DataFrame) | 6.884 | 0.008 |
| pandas (eager) | 4.834 | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 14.138 | 0.558 |
| Parakeet (direct pd.Series) | 13.636 | 0.014 |
| pandas (eager) | 30.558 | 0.042 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 22.915 | 0.569 |
| Parakeet (direct pd.Series) | 23.196 | 0.022 |
| pandas (eager) | 38.722 | 0.034 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.868 | 0.454 |
| pandas (eager, object str) | 18.529 | 0.023 |
| Parakeet (direct pd.Series Arrow) | 2.004 | 0.003 |
| pandas (eager, pyarrow str) | 18.015 | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.966 | 0.688 |
| Parakeet (direct pd.Series Float64) | 11.294 | 0.014 |
| pandas (eager) | 23.561 | 0.035 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.220 | 0.366 |
| Parakeet (direct pd.DataFrame) | 7.686 | 0.008 |
| pandas (eager) | 21.103 | 0.037 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.440 | 0.194 |
| Python class + NumPy (eager) | 1.364 | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.224 | 0.174 |
| Parakeet (Alphabet LUT) | 1.010 | 0.167 |
| Parakeet (loop, 1T) | 2.477 | 0.139 |
| NumPy (broadcast) | 12.523 | 0.015 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.554 | 0.672 |
| Parakeet (comprehension) | 0.564 | 0.409 |
| Parakeet (par.* combinators) | 0.650 | 0.418 |
| Parakeet (par.map) | 0.581 | 0.420 |
| Parakeet (for loop) | 0.661 | 0.412 |
| Numba (parallel) | 0.344 | 1.222 |
| Faiss (IndexFlatL2) | 0.072 | 0.003 |
| SciPy (cKDTree) | 10.417 | 0.011 |
| scikit-learn (brute) | 1.201 | 0.022 |
| PyKeOps | 0.092 | 5.469 |
| PyTorch (cdist) | 0.601 | 0.024 |
| NumPy | 16.534 | 0.019 |
| JAX jit (blocked GEMM) | 0.674 | 0.254 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.518 | 0.492 |
| Parakeet (par.nn helpers) | 1.693 | 0.349 |
| Parakeet (comprehension) | 1.500 | 0.316 |
| Parakeet (par.* combinators) | 1.522 | 0.334 |
| Parakeet (for loop) | 3.967 | 0.356 |
| Numba (parallel) | 0.772 | 2.073 |
| PyKeOps | 0.238 | 5.423 |
| SciPy (cdist) | 1.429 | 0.008 |
| PyTorch (cdist) | 0.951 | 0.009 |
| NumPy | 17.609 | 0.019 |
| JAX jit (blocked GEMM) | 3.041 | 0.129 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.753 | 0.002 |
| Parakeet (comprehension) | 1.765 | 0.002 |
| Parakeet (par.* combinators) | 1.809 | 0.002 |
| Parakeet (par.map) | 1.872 | 0.003 |
| Parakeet (for loop) | 1.770 | 0.002 |
| Numba (parallel) | 5.460 | 0.004 |
| Faiss (IndexFlatL2) | 1.191 | 0.002 |
| SciPy (cKDTree) | 15.253 | 0.022 |
| scikit-learn (brute) | 18.989 | 0.020 |
| PyKeOps | 2.541 | 0.005 |
| PyTorch (cdist) | 1.543 | 0.017 |
| NumPy | 349.081 | 0.352 |
| JAX jit (blocked GEMM) | 6.527 | 0.103 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.581 | 0.005 |
| Parakeet (par.nn helpers) | 4.430 | 0.005 |
| Parakeet (comprehension) | 3.580 | 0.004 |
| Parakeet (par.* combinators) | 4.558 | 0.005 |
| Parakeet (for loop) | 26.421 | 0.019 |
| Numba (parallel) | 6.331 | 0.009 |
| PyKeOps | 4.576 | 0.011 |
| SciPy (cdist) | 95.131 | 0.088 |
| PyTorch (cdist) | 30.736 | 0.093 |
| NumPy | 367.972 | 0.400 |
| JAX jit (blocked GEMM) | 12.510 | 0.138 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.439 | 0.333 |
| Parakeet (par.nn helpers) | 2.590 | 0.354 |
| Parakeet (par.* combinators) | 12.374 | 1.060 |
| PyTorch SDPA | 0.439 | 0.005 |
| NumPy | 7.401 | 0.015 |
| JAX jit (causal SDPA) | 5.266 | 0.113 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.603 | 0.333 |
| Parakeet (par.nn helpers) | 2.458 | 0.313 |
| Parakeet (par.* combinators) | 44.163 | 0.311 |
| PyTorch (cross_entropy) | 0.507 | 0.008 |
| NumPy | 4.404 | 0.015 |
| JAX jit (blocked logsumexp) | 5.166 | 0.193 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.805 | 0.322 |
| Parakeet (comprehension) | 0.896 | 0.315 |
| Parakeet (NumPy broadcast) | 0.878 | 0.331 |
| Parakeet (for loop) | 0.837 | 0.292 |
| Numba (parallel) | 0.807 | 3.316 |
| Numba (serial) | 0.262 | 0.392 |
| PyTorch (scatter_add) | 0.445 | 0.001 |
| NumPy | 0.706 | 0.001 |
| JAX jit (segment sum) | 1.170 | 0.098 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.13 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`c72275bddb3b`](https://github.com/iskandr/parakeet/commit/c72275bddb3b2d9f29d88a6b3690e0de6c8d82d9).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-5wUPJe0Gc2TemSQDDYFNgD) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-QAxxDnS8z2EfknNTaJQaJG) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-IC9kToPP3rQRqC4GW0qVyz) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-UN0PwQ7doSrfypLUgDUya4) · [index_networks](https://modal.com/apps/iskandr/main/ap-B7y8zvnSuaULlygqCdQiNd) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-jt3ay4jz2VUWY48MozzKfC) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-GBlC1rhXd8eUio3PDJitbO) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-Ti6FLuwi0zPVNOkXkZWb9i) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-l3SwMEpVDU3NLibRYD0sAw) · [torch_interop](https://modal.com/apps/iskandr/main/ap-aCiGhZjgf0XIANVLTfiT2u) · [nanogpt](https://modal.com/apps/iskandr/main/ap-gHDxyDvyTQZRoExpjMHYji) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-qxkqV5gI7XMhCQe5yE3UcO)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-3NQgaJ2Jw4SWidJ3iRqcCS) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-j65U6B3Ck6B173d9EUsQTE) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-Q6wvhMXKpfBfdGl3eQaurs) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-ZdQ1KNQkvIQ83nTrxn4GDv) · [index_networks](https://modal.com/apps/iskandr/main/ap-Vd6K10fhHKGwxq41xLXkxi) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-BV9OGKxkX7ui0Dgpz7dsOg) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-bXQWkgKrW2D02CrO5dQyRI) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-y0x3DDvf3vzmj8n33dJTpC) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-7TDND42L2EakBOwumxDDnZ) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-AbkcOgXRw92Qnw6MBViaYv) · [torch_interop](https://modal.com/apps/iskandr/main/ap-ONILFqSs2cWt4bqcd7mlMQ) · [nanogpt](https://modal.com/apps/iskandr/main/ap-CdK7rhWB5a3wx2Bpo1vrOH) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-ZRlJ0WI4hatSTt54Wiu1fJ)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.13/benchmarks)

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
| Parakeet (planned) | 0.244 | 0.687 | 0.738 | 0.493 |
| Parakeet (source order) | 213.599 | 8.259 | 1.204 | 0.209 |
| JAX jit (factored) | 0.160 | 0.605 | 0.247 | 0.300 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.208 | 0.601 | 0.498 | 0.205 |
| Parakeet (source order) | 0.834 | 0.362 | 0.359 | 0.173 |
| JAX jit (factored) | 0.178 | 0.145 | 0.178 | 0.081 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.185 | 0.237 | 0.514 | 0.213 |
| Parakeet (source order) | 1.066 | 0.884 | 0.406 | 0.212 |
| JAX jit (factored) | 0.217 | 0.388 | 0.150 | 0.066 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.491 | 3.968 | 0.796 | 0.542 |
| JAX jit (sorted segment reductions) | 0.542 | 5.492 | 0.469 | 0.392 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.706 | 1.695 | 0.457 | 0.644 |
| JAX jit (rolling hyperplanes) | 3.395 | 4.178 | 0.252 | 0.501 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.911 | 1.587 | 0.457 | 0.509 |
| Parakeet (Arrow input) | 4.700 | 5.035 | 0.323 | 0.220 |
| pandas Categorical | — | 0.048 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.244 | 0.964 | 0.256 | 0.173 |
| JAX jit (static dictionary) | 0.284 | 0.393 | 0.157 | 0.099 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.343 | 1.028 | 0.360 | 0.506 |
| JAX jit (packed gather) | 0.341 | 0.956 | 0.130 | 0.163 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.798 | 18.339 | 0.006 | 0.628 |
| PyTorch eager | 0.494 | 1.031 | 0.001 | 0.004 |
| torch.compile | 0.463 | 0.541 | 1.509 | 2.934 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.849 | 1.468 | 1.893 | 0.710 |
| PyTorch eager | 0.070 | 0.410 | 0.167 | 0.041 |
| torch.compile | 0.126 | 0.299 | 5.381 | 18.451 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.898 | 2.426 | 2.411 | 0.661 |
| xarray with CuPy | 0.789 | — | 0.497 | — |
| xarray with NumPy | — | 3.836 | — | 0.006 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.305 | 2.643 | 0.406 | 0.395 |
| CuPy sparse | 0.456 | — | 8.311 | — |
| SciPy sparse | — | 6.709 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 2.591 | 2.402 | 0.494 | 0.383 |
| CuPy | 1.367 | — | 5.657 | — |
| Parakeet (Arrow batch to result) | 3.884 | 3.419 | 0.005 | 0.003 |
| NumPy | — | 0.663 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/local_containers.py)

<!-- measurements local_containers -->
<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

## 27. Irregular event histories and packed tokens

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks every output. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->
