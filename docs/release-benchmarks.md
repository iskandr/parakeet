# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.16 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.16) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.260 | 409.501 | 0.899 | 1.091 |
| Parakeet (comprehension) | 30.619 | 425.011 | 0.765 | 0.815 |
| Parakeet (par.* combinators) | 32.567 | 410.048 | 0.791 | 0.802 |
| Parakeet (par.map) | 30.254 | 422.828 | 0.293 | 0.842 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.416 | — | 0.313 | — |
| torch.compile | 17.654 | — | 7.934 | — |
| torch.compile (broadcast) | 73.510 | — | 7.077 | — |
| JAX jit | 130.645 | — | 0.417 | — |
| JAX jit (blocked GEMM) | 25.594 | 785.493 | 2.526 | 1.839 |
| Faiss (IndexFlatL2) | 18.420 | 1,478.672 | 0.124 | 1.631 |
| PyKeOps | 43.486 | 1,207.547 | 0.216 | 9.466 |
| Numba (parallel) | — | 1,623.648 | — | 2.851 |
| SciPy (cKDTree) | — | 2,641.491 | — | 3.021 |
| scikit-learn (brute) | — | 10,259.935 | — | 10.152 |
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
| Parakeet (NumPy style) · untiled | 7.913 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.183 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.933 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.201 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.340 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.263 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.388 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.281 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.347 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.467 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.388 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.477 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.698 | 1,862.963 | 2.294 | 2.364 |
| Parakeet (par.nn helpers) | 68.698 | 1,871.423 | 0.432 | 2.183 |
| Parakeet (comprehension) | 68.259 | 1,460.333 | 1.217 | 1.812 |
| Parakeet (par.* combinators) | 68.503 | 1,876.174 | 0.422 | 2.192 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.879 | — | 0.093 | — |
| torch.compile | 34.698 | — | 4.700 | — |
| torch.compile (broadcast) | 91.114 | — | 3.707 | — |
| JAX jit | 148.984 | — | 7.037 | — |
| JAX jit (blocked GEMM) | 49.928 | 5,108.912 | 2.002 | 6.718 |
| PyKeOps | 47.315 | 2,333.479 | 0.172 | 7.087 |
| Numba (parallel) | — | 2,361.151 | — | 4.276 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.350 | 2,876.437 | 2.894 | 3.167 |
| Parakeet (par.nn helpers) | 27.866 | 2,860.927 | 0.442 | 3.181 |
| Parakeet (par.* combinators) | 46.297 | 5,587.572 | 3.463 | 6.695 |
| CuPy | 123.281 | — | 6.777 | — |
| PyTorch SDPA | 12.881 | 210.681 | 0.115 | 0.222 |
| torch.compile | 12.866 | — | 0.143 | — |
| JAX jit | 22.434 | — | 3.871 | — |
| JAX jit (causal SDPA) | 22.645 | 1,881.833 | 0.635 | 2.072 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.792 | 16.304 | 0.538 | 0.408 |
| Parakeet (comprehension) | 13.662 | 21.149 | 0.470 | 0.297 |
| Parakeet (NumPy broadcast) | 13.509 | 22.241 | 0.361 | 0.309 |
| Parakeet (for loop) | 13.498 | 17.922 | 0.391 | 0.290 |
| CuPy | 26.369 | — | 1.117 | — |
| PyTorch (scatter_add) | 26.363 | 72.607 | 0.082 | 0.082 |
| torch.compile | 13.517 | — | 1.127 | — |
| JAX jit | 13.199 | — | 0.221 | — |
| JAX jit (segment sum) | 25.681 | 60.000 | 0.176 | 0.151 |
| Numba (parallel) | — | 17.465 | — | 2.543 |
| Numba (serial) | — | 43.346 | — | 0.421 |
| NumPy | — | 127.788 | — | 0.126 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 32.881 | 1.409 |
| Parakeet (pure BFS, multicore) | 23.094 | 1.175 |
| Parakeet (BFS->DFS, 1T) | 33.415 | 1.582 |
| Parakeet (BFS->DFS, multicore) | 22.229 | 1.299 |
| scikit-learn (HistGB) | 138.341 | 0.328 |
| LightGBM (1 tree) | 6.511 | 0.063 |
| XGBoost (hist, 1 tree) | 4.426 | 0.081 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 10.222 | 0.013 |
| Parakeet (pure BFS, multicore) | 9.736 | 0.013 |
| Parakeet (BFS->DFS, 1T) | 11.201 | 0.013 |
| Parakeet (BFS->DFS, multicore) | 9.670 | 0.012 |
| scikit-learn (HistGB) | 85.236 | 0.152 |
| LightGBM (1 tree) | 8.425 | 0.035 |
| XGBoost (hist, 1 tree) | 4.632 | 0.041 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.993 | 6,231.668 | 2.415 | 8.760 |
| Parakeet (par.nn helpers) | 37.793 | 7,854.363 | 0.296 | 5.958 |
| Parakeet (par.* combinators) | 87.298 | 178,804.502 | 2.128 | 182.111 |
| CuPy | 75.234 | — | 0.825 | — |
| PyTorch (cross_entropy) | 19.686 | 759.600 | 0.022 | 0.867 |
| torch.compile | 12.547 | — | 2.233 | — |
| JAX jit | 16.731 | — | 5.354 | — |
| JAX jit (blocked logsumexp) | 21.764 | 1,850.030 | 1.589 | 2.002 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.201 | 13.701 | 0.669 | 0.059 | 0 | 0 | — |
| Parakeet functional FP32 | 4.768 | 30.178 | 13.811 | 6.257 | 1e-07 | 6.2e-08 | 82 |
| Parakeet functional TF32 | 4.104 | — | 10.058 | — | 7.6e-05 | — | 96 |
| Parakeet nn.Module TF32 | 5.043 | — | 12.607 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 2.916 | 8.639 | 16.646 | 16.359 | 6.3e-08 | 5.8e-08 | — |
| torch.compile TF32 | 2.873 | — | 6.231 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 3.050 | — | 9.419 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.643 | 21.636 | 39.128 | 0.856 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 2.624 | — | 13.231 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.778 | 23.819 | 9.892 | 0.504 | 1.2e-07 | 9.2e-08 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.701 | — | 5.342 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 39.983 | — | 6.832 | — | 5.9e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 14.345 | 71.644 | 0.125 | 0.208 | 0 | 0 | — |
| Parakeet functional FP32 | 24.796 | 215.014 | 23.835 | 14.714 | 2.2e-07 | 1.9e-07 | 149 |
| Parakeet functional TF32 | 9.134 | — | 19.437 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 10.451 | — | 25.473 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.457 | 51.384 | 17.880 | 10.139 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 4.272 | — | 14.903 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.709 | — | 13.760 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.709 | 156.778 | 51.565 | 0.824 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 6.520 | — | 16.892 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.527 | 167.385 | 15.512 | 0.799 | 1.7e-07 | 1.9e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.053 | — | 7.061 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 279.088 | — | 17.142 | — | 2.1e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.368 | 466.864 | 0.105 | 0.934 | 0 | 0 | — |
| Parakeet functional FP32 | 106.732 | 1,033.430 | 52.561 | 30.398 | 2.5e-07 | 1.5e-07 | 216 |
| Parakeet functional TF32 | 31.226 | — | 42.177 | — | 8.1e-05 (6 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 35.429 | — | 54.013 | — | 8.2e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.248 | 294.386 | 27.413 | 16.718 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.505 | — | 24.825 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 20.126 | — | 0.048 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 45.528 | 564.052 | 46.495 | 1.468 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 18.417 | — | 20.135 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 44.173 | 648.938 | 16.078 | 1.588 | 2e-07 | 1.6e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 16.777 | — | 8.188 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 995.020 | — | 34.889 | — | 1.4e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.16/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.804 | 0.645 |
| Parakeet TF32 PTX | 12.054 | 28.152 |
| Parakeet TF32 NVRTC | 9.554 | 25.210 |
| Parakeet TF32 nvcc | 9.633 | 26.045 |
| torch.compile FP32 | 8.339 | 14.269 |
| torch.compile TF32 | 4.145 | 8.256 |
| torch.compile SDPA TF32 | 4.202 | 7.715 |
| JAX jit FP32 | 11.256 | 49.472 |
| JAX jit TF32 | 6.783 | 16.356 |
| JAX tuned (QKV + SDPA) FP32 | 10.593 | 15.423 |
| JAX tuned (QKV + SDPA) TF32 | 5.581 | 6.769 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.906 | 1,341.764 | 0.435 | 3.008 |
| Parakeet (2D comprehension) | 25.268 | 1,053.818 | 0.312 | 1.318 |
| PyTorch (CUDA eager) | 316.522 | — | 0.408 | — |
| PyTorch (CUDA torch.compile) | 16.291 | — | 106.686 | — |
| JAX (CUDA jit) | 26.365 | — | 5.049 | — |
| Numba (parallel) | — | 1,051.576 | — | 1.956 |
| PyTorch (shifted stencil) | — | 18,780.108 | — | 17.871 |
| JAX (jit shifted stencil) | — | 2,463.048 | — | 3.111 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 50.125 | 778.130 | 1.907 | 1.297 |
| Parakeet (online parfor, O(N) mem) | 1,173.206 | 1,205.370 | 1.479 | 1.453 |
| PyTorch (CUDA eager) | 48.471 | — | 0.274 | — |
| PyTorch (CUDA torch.compile) | 16.204 | — | 21.892 | — |
| JAX (CUDA jit) | 12.217 | — | 3.864 | — |
| SciPy (cdist + logsumexp) | — | 23,712.121 | — | 23.764 |
| Numba (parallel online) | — | 1,506.497 | — | 3.977 |
| PyTorch (cdist + logsumexp) | — | 2,820.259 | — | 3.445 |
| JAX (jit + logsumexp) | — | 1,428.514 | — | 1.803 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.852 | 634.041 | 0.259 | 0.874 |
| Parakeet (NumPy vectorized) | 9.600 | 646.931 | 0.471 | 1.078 |
| PyTorch (CUDA eager) | 907.653 | — | 0.908 | — |
| JAX (CUDA jit) | 35.923 | — | 0.171 | — |
| NumPy (vectorized RK4) | — | 38,622.607 | — | 38.934 |
| Numba (parallel) | — | 630.984 | — | 1.296 |
| PyTorch (vectorized RK4) | — | 12,484.990 | — | 11.930 |
| JAX (jit + fori_loop) | — | 5,595.776 | — | 5.529 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 924.078 | 1,003.981 | 1.167 | 1.332 |
| Parakeet (par.value_and_grad) | 74.765 | 2,675.970 | 0.749 | 3.103 |
| Parakeet (closed-form grad) | 72.374 | 3,654.703 | 0.733 | 3.454 |
| PyTorch (CUDA autograd) | 36.869 | — | 0.103 | — |
| JAX (CUDA jit + value_and_grad) | 32.742 | — | 0.385 | — |
| NumPy (vectorized GD) | — | 2,355.703 | — | 2.630 |
| Numba (parallel) | — | 991.693 | — | 2.478 |
| PyTorch (autograd GD) | — | 8,070.842 | — | 7.600 |
| JAX (jit + value_and_grad) | — | 5,022.926 | — | 5.403 |
| scikit-learn (L-BFGS solver) | — | 537.729 | — | 0.599 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.891 | 27.170 | 0.305 | 0.696 |
| JAX (sorted segment sum) | 6.707 | — | 0.158 | — |
| Parakeet (comprehension) | — | 26.483 | — | 0.355 |
| Parakeet (loop, 1T) | — | 25.092 | — | 0.339 |
| SciPy (scipy.sparse CSR) | — | 58.696 | — | 0.073 |
| Numba (parallel) | — | 39.669 | — | 1.496 |
| PyTorch (sparse CSR mm) | — | 32.416 | — | 0.077 |
| JAX (jit segment_sum) | — | 160.227 | — | 0.421 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.536 | 1.909 | 0.316 | 0.242 |
| JAX (batched anti-diagonals) | 4.049 | — | 0.136 | — |
| Parakeet (loop, 1T) | — | 28.682 | — | 0.258 |
| Numba (parallel) | — | 2.478 | — | 1.087 |
| NumPy (anti-diagonal batched) | — | 1,084.906 | — | 1.077 |
| PyTorch (anti-diagonal batched) | — | 229.221 | — | 0.209 |
| JAX (vmap + lax.scan) | — | 61.824 | — | 0.413 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.535 | 3.310 | 0.373 | 0.291 |
| JAX (jit + lax.scan) | 3.093 | 45.742 | 0.130 | 0.262 |
| NumPy (batched vectorized) | — | 385.722 | — | 0.400 |
| Numba (parallel) | — | 4.733 | — | 1.807 |
| PyTorch (batched vectorized) | — | 102.759 | — | 0.118 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.255 | 17.235 | 0.316 | 1.975 |
| Parakeet (par.map) | 0.262 | — | 0.256 | — |
| Parakeet (comprehension) | 0.250 | 14.312 | 0.259 | 0.212 |
| PyTorch (torch.compile) | 0.114 | — | 2.802 | — |
| PyTorch (eager) | 0.639 | — | 0.051 | — |
| JAX (jit) | 0.267 | — | 0.154 | — |
| Parakeet (par operators) | — | 12.882 | — | 0.225 |
| Parakeet (loop, 1T) | — | 14.466 | — | 0.216 |
| NumPy (broadcast) | — | 159.819 | — | 0.191 |
| Numba (parallel) | — | 4.245 | — | 0.977 |
| Numba (1T) | — | 86.025 | — | 0.360 |
| PyTorch (CPU) | — | 21.900 | — | 0.077 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.191 | — | 0.232 | — |
| Parakeet (comprehension) | 0.190 | 3.780 | 0.247 | 0.211 |
| JAX (jit) | 3.433 | — | 0.106 | — |
| Parakeet (par operators) | — | 3.803 | — | 0.237 |
| Parakeet (loop, 1T) | — | 89.910 | — | 0.282 |
| NumPy (vectorized) | — | 1,275.697 | — | 1.200 |
| Numba (parallel) | — | 6.923 | — | 0.660 |
| Numba (1T) | — | 84.051 | — | 0.293 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.760 | — | 0.232 | — |
| Parakeet (NumPy) | 1.996 | 25.061 | 1.766 | 0.538 |
| Parakeet (comprehension) | 8.164 | 3.463 | 1.791 | 0.250 |
| PyTorch (torch.compile) | 0.418 | — | 1.087 | — |
| JAX (jit) | 0.369 | — | 1.792 | — |
| Parakeet (par operators) | — | 2.710 | — | 0.234 |
| Parakeet (loop, 1T) | — | 58.516 | — | 0.305 |
| NumPy (broadcast) | — | 1,009.175 | — | 1.014 |
| Numba (parallel) | — | 3.615 | — | 0.570 |
| PyTorch (broadcast) | — | 108.676 | — | 0.101 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.798 | 16.114 | 0.469 | 0.415 |
| Parakeet (par.parfor) | 24.356 | — | 0.304 | — |
| Parakeet (comprehension) | 0.734 | 17.416 | 0.327 | 0.347 |
| PyTorch (torch.compile) | 0.235 | — | 3.341 | — |
| JAX (jit) | 1.689 | — | 0.060 | — |
| Parakeet (par operators) | — | 9.044 | — | 0.291 |
| Parakeet (loop, 1T) | — | 58.595 | — | 0.334 |
| NumPy (slicing) | — | 36.186 | — | 0.044 |
| Numba (parallel) | — | 10.430 | — | 0.524 |
| PyTorch (conv2d) | — | 42.485 | — | 0.075 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.194 | — | 0.245 | — |
| JAX (associative_scan) | 0.669 | — | 1.533 | — |
| Parakeet (parallel scan) | — | 15.658 | — | 0.233 |
| Parakeet (SciPy lfilter) | — | 2.852 | — | 0.262 |
| Parakeet (1T) | — | 30.735 | — | 0.206 |
| SciPy (lfilter) | — | 66.357 | — | 0.060 |
| Numba (1T) | — | 22.932 | — | 0.184 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.226 | 13.902 | 0.747 | 0.536 |
| Parakeet (comprehension) | 3.253 | 15.789 | 0.672 | 0.548 |
| PyTorch (torch.compile) | 0.403 | — | 1.704 | — |
| JAX (jit) | 0.739 | — | 0.472 | — |
| Parakeet (loop, 1T) | — | 313.592 | — | 0.975 |
| NumPy (matmul + add.at) | — | 163.003 | — | 0.135 |
| Numba (parallel) | — | 21.671 | — | 3.852 |
| PyTorch (cdist + scatter) | — | 33.973 | — | 0.151 |
| scikit-learn (KMeans, 1 iter) | — | 98.494 | — | 0.236 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.16/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.828 | — | 0.614 |
| Parakeet (Myers, 1T) | — | 4.539 | — | 0.242 |
| Parakeet (naive DP, multicore) | — | 4.031 | — | 0.256 |
| edlib (C++ Myers) | — | 7.405 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.994 | — | 0.005 |
| Numba (parallel) | — | 0.856 | — | 2.895 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 3.982 | — | 1.358 | — |
| PyTorch (torch.compile float32) | 0.637 | — | 2.369 | — |
| Parakeet (tiled, multicore) | — | 20.640 | — | 2.500 |
| Parakeet (tiled, 1T) | — | 52.068 | — | 0.454 |
| Parakeet (naive loop, 1T) | — | 71.077 | — | 0.272 |
| RDKit (C++ BulkTanimoto) | — | 309.231 | — | 0.306 |
| Numba (parallel) | — | 3.381 | — | 0.846 |
| SciPy (cdist jaccard) | — | 7,744.280 | — | 7.740 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.689 | 7.713 | 0.788 | 0.050 |
| Parakeet (par.map, multicore) | — | 1.498 | — | 3.954 |
| Parakeet (comprehension, multicore) | — | 1.310 | — | 3.312 |
| Parakeet (naive loop, 1T) | — | 16.007 | — | 2.235 |
| NumPy (batched SVD) | — | 26.616 | — | 0.027 |
| Biotite (batched f32) | — | 26.471 | — | 0.031 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 20.848 | — | 0.430 | — |
| PyTorch (scatter_add) | 0.742 | — | 0.029 | — |
| Parakeet (scatter, multicore) | — | 20.504 | — | 0.345 |
| Parakeet (scatter, 1T) | — | 18.299 | — | 0.252 |
| Parakeet (naive loop, 1T) | — | 20.123 | — | 0.257 |
| NumPy (6× bincount) | — | 34.870 | — | 0.038 |
| Numba (1T) | — | 7.830 | — | 0.279 |
| Numba (parallel) | — | 85.393 | — | 3.525 |
| PyTorch (scatter) | — | 28.655 | — | 0.026 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.241 | 1.277 | 0.586 | 0.375 |
| Parakeet (par.parfor) | 0.241 | 1.411 | 0.380 | 0.304 |
| Parakeet (NumPy) | 0.408 | 7.123 | 2.742 | 2.382 |
| PyTorch (torch.compile) | 0.077 | — | 2.184 | — |
| JAX (jit) | 0.178 | — | 0.393 | — |
| Parakeet (loop, 1T) | — | 10.549 | — | 0.300 |
| NumPy (broadcast) | — | 35.262 | — | 0.045 |
| Biotite (dihedral) | — | 42.680 | — | 0.043 |
| Numba (parallel) | — | 1.382 | — | 1.010 |
| PyTorch (vectorized) | — | 12.893 | — | 0.031 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.200 | — | 0.423 | — |
| Parakeet (filter_pairs) | 1.649 | — | 0.351 | — |
| PyTorch (cdist + nonzero) | 0.841 | — | 0.037 | — |
| Parakeet (cell list, multicore) | — | 1.734 | — | 0.833 |
| Parakeet (filtered comprehension) | — | 2.003 | — | 0.301 |
| Parakeet (par.filter_pairs) | — | 3.006 | — | 0.276 |
| Parakeet (loop, 1T) | — | 15.650 | — | 0.284 |
| SciPy (cKDTree.query_pairs) | — | 5.703 | — | 0.006 |
| Biotite (CellList) | — | 7.927 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 4.896 | — | 1.562 |
| SciPy (cdist full matrix) | — | 114.987 | — | 0.140 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.236 | 0.361 |
| Parakeet (traceback, multicore) | 2.215 | 0.653 |
| Parakeet (traceback, 1T) | 15.067 | 0.593 |
| Biopython (C PairwiseAligner) | 15.525 | 0.017 |
| Biotite (Cython align_optimal) | 24.324 | 0.027 |
| parasail (C SIMD) | 12.805 | 0.013 |
| Numba (parallel) | 1.607 | 1.617 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.661 | 0.596 |
| Parakeet (c, 1T) | 10.001 | 0.531 |
| minimap2 (mappy, multithreaded) | 93.623 | 0.099 |
| minimap2 (mappy, 1T) | 1,269.762 | 1.433 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 178.214 | 0.647 |
| Parakeet (read comprehension) | 175.036 | 0.690 |
| Parakeet (rolling loop, 1T) | 282.466 | 0.675 |
| Numba (parallel rolling) | 526.399 | 4.167 |
| Biotite (KmerAlphabet) | 5,402.620 | 9.628 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.603 | 0.793 |
| Parakeet (k-mer + EM, multicore) | 138.840 | 0.728 |
| Parakeet (rolling EC + EM, 1T) | 75.896 | 0.727 |
| salmon quant (C++ CLI, multithreaded) | 1,034.276 | 1.010 |
| minimap2 (mappy, multithreaded) + EM | 3,294.171 | 3.559 |
| Numba (parallel EC + EM) | 70.157 | 5.226 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.321 | 1.811 |
| Parakeet (1T) | 27.912 | 0.030 |
| Numba (parallel, 32T) | 14.848 | 14.210 |
| isovar (openvax Python) | 16,016.987 | 15.940 |
| Python (pure reference) | 2,467.198 | 2.476 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.918 | 0.645 |
| Parakeet (pandas, dense keys) | 4.324 | 1.035 |
| Parakeet (SeriesGroupBy .agg) | 5.348 | 0.762 |
| Parakeet (pandas, dynamic keys) | 68.063 | 0.992 |
| Parakeet (direct pd.DataFrame) | 63.535 | 0.068 |
| pandas (eager) | 23.026 | 0.036 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 69.889 | 0.820 |
| Parakeet (direct pd.DataFrame) | 75.046 | 0.084 |
| pandas (eager) | 16.145 | 0.042 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 16.605 | 1.056 |
| Parakeet (direct pd.DataFrame) | 21.530 | 0.022 |
| pandas (eager) | 10.303 | 0.034 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.698 | 0.406 |
| Parakeet (direct pd.DataFrame) | 8.192 | 0.009 |
| pandas (eager) | 5.027 | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 16.112 | 0.604 |
| Parakeet (direct pd.Series) | 17.117 | 0.016 |
| pandas (eager) | 31.773 | 0.045 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 30.340 | 0.635 |
| Parakeet (direct pd.Series) | 31.100 | 0.030 |
| pandas (eager) | 41.191 | 0.033 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.897 | 0.628 |
| pandas (eager, object str) | 17.889 | 0.021 |
| Parakeet (direct pd.Series Arrow) | 2.580 | 0.002 |
| pandas (eager, pyarrow str) | 18.233 | 0.024 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 11.892 | 0.756 |
| Parakeet (direct pd.Series Float64) | 14.303 | 0.016 |
| pandas (eager) | 27.189 | 0.044 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.793 | 0.420 |
| Parakeet (direct pd.DataFrame) | 9.780 | 0.011 |
| pandas (eager) | 25.764 | 0.034 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.480 | 0.221 |
| Python class + NumPy (eager) | 1.465 | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.510 | 0.511 |
| Parakeet (Alphabet LUT) | 1.047 | 0.303 |
| Parakeet (loop, 1T) | 2.731 | 0.174 |
| NumPy (broadcast) | 19.183 | 0.021 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.553 | 0.619 |
| Parakeet (comprehension) | 0.470 | 0.418 |
| Parakeet (par.* combinators) | 0.537 | 0.395 |
| Parakeet (par.map) | 0.492 | 0.380 |
| Parakeet (for loop) | 0.505 | 0.383 |
| Numba (parallel) | 0.297 | 1.106 |
| Faiss (IndexFlatL2) | 0.059 | 0.003 |
| SciPy (cKDTree) | 8.209 | 0.010 |
| scikit-learn (brute) | 1.184 | 0.021 |
| PyKeOps | 0.085 | 4.849 |
| PyTorch (cdist) | 0.364 | 0.028 |
| NumPy | 14.610 | 0.017 |
| JAX jit (blocked GEMM) | 0.523 | 0.232 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.230 | 0.458 |
| Parakeet (par.nn helpers) | 1.141 | 0.314 |
| Parakeet (comprehension) | 0.759 | 0.283 |
| Parakeet (par.* combinators) | 1.164 | 0.304 |
| Parakeet (for loop) | 2.865 | 0.320 |
| Numba (parallel) | 0.739 | 1.806 |
| PyKeOps | 0.198 | 4.870 |
| SciPy (cdist) | 1.420 | 0.005 |
| PyTorch (cdist) | 0.674 | 0.009 |
| NumPy | 16.154 | 0.015 |
| JAX jit (blocked GEMM) | 2.417 | 0.109 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.474 | 0.002 |
| Parakeet (comprehension) | 1.452 | 0.001 |
| Parakeet (par.* combinators) | 1.439 | 0.002 |
| Parakeet (par.map) | 1.526 | 0.002 |
| Parakeet (for loop) | 1.475 | 0.002 |
| Numba (parallel) | 4.464 | 0.004 |
| Faiss (IndexFlatL2) | 0.902 | 0.004 |
| SciPy (cKDTree) | 12.565 | 0.021 |
| scikit-learn (brute) | 18.240 | 0.026 |
| PyKeOps | 2.170 | 0.006 |
| PyTorch (cdist) | 1.347 | 0.016 |
| NumPy | 309.653 | 0.329 |
| JAX jit (blocked GEMM) | 4.872 | 0.080 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.509 | 0.005 |
| Parakeet (par.nn helpers) | 4.236 | 0.005 |
| Parakeet (comprehension) | 3.406 | 0.003 |
| Parakeet (par.* combinators) | 4.294 | 0.004 |
| Parakeet (for loop) | 21.967 | 0.016 |
| Numba (parallel) | 5.933 | 0.008 |
| PyKeOps | 4.399 | 0.007 |
| SciPy (cdist) | 84.785 | 0.084 |
| PyTorch (cdist) | 17.501 | 0.061 |
| NumPy | 331.351 | 0.341 |
| JAX jit (blocked GEMM) | 11.128 | 0.130 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.934 | 0.310 |
| Parakeet (par.nn helpers) | 1.797 | 0.324 |
| Parakeet (par.* combinators) | 10.205 | 0.998 |
| PyTorch SDPA | 0.353 | 0.004 |
| NumPy | 5.831 | 0.013 |
| JAX jit (causal SDPA) | 4.110 | 0.110 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.118 | 0.297 |
| Parakeet (par.nn helpers) | 2.130 | 0.307 |
| Parakeet (par.* combinators) | 37.056 | 0.305 |
| PyTorch (cross_entropy) | 0.390 | 0.034 |
| NumPy | 3.734 | 0.011 |
| JAX jit (blocked logsumexp) | 3.560 | 0.164 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.691 | 0.285 |
| Parakeet (comprehension) | 0.707 | 0.282 |
| Parakeet (NumPy broadcast) | 0.624 | 0.282 |
| Parakeet (for loop) | 0.611 | 0.282 |
| Numba (parallel) | 0.595 | 2.480 |
| Numba (serial) | 0.291 | 0.366 |
| PyTorch (scatter_add) | 0.484 | 0.016 |
| NumPy | 0.729 | 0.001 |
| JAX jit (segment sum) | 0.742 | 0.102 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.16 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`a73775dcc4b1`](https://github.com/iskandr/parakeet/commit/a73775dcc4b19909cf2639a6d42c8a084e38fc20).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-FZ2ByKhbsDVcv5y8hJ0Hj1) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-9WBQsuSP0DHFswa3lMTfPX) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-iRFPC4nx57hsAHtWMY502d) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-AqMM40HZWOTKtfByLb7rhp) · [local_containers](https://modal.com/apps/iskandr/main/ap-5evtFClyuHj6oPHZ0x2UIM) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-moEeqqIkFomYaPv2BD9JEa) · [index_networks](https://modal.com/apps/iskandr/main/ap-JxZRWkjCNuBRoAwXdI1Z4Y) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-GnEiCIyp4khqfsMXGactrm) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-X8a4Th46J3Ypob12SeTETN) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-4zE06TUnVMSZ1pEGKgMChQ) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-dzbJBT9lE9fajobWq0XAW3) · [torch_interop](https://modal.com/apps/iskandr/main/ap-FszVk4HeuDK6W5gv2pAXkU) · [nanogpt](https://modal.com/apps/iskandr/main/ap-svVvxXcu3ht588AuvWCEKE) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-svHhjHffgIhc6SE3HdbnBV)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-IpBynySKUgvNLUI4lrAiaI) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-vlFytC6FIom35fLIxcbVPM) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-8JXzr47mDKZJ1EeavbCJi9) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-GTPpiol5CBJfYKxH0yqloy) · [local_containers](https://modal.com/apps/iskandr/main/ap-GuSMlxpC05K1kO3dMgqXbQ) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-4jbrAUH6dQS52UGPnIe5ui) · [index_networks](https://modal.com/apps/iskandr/main/ap-EcomyFZt9DcAGk8cfq33bj) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-ZDzGHgKFnyadl5Cd8D1bi6) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-jqfSqUh2yiWKMU2u4T3Veg) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-cviWkO6Wo7GBzfVJKv9EgO) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-rmyQa6r1j84uJp3HpyUYEU) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-0syeQ7K7LyGQH4k7IEg6hZ) · [torch_interop](https://modal.com/apps/iskandr/main/ap-TaPoENyeCNGKFmJgmiK33M) · [nanogpt](https://modal.com/apps/iskandr/main/ap-vh6xfOYzb1YJCdWwYcor2b) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-Qm2394jUJbGAZkMnfgxVA0)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.16/benchmarks)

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
| Parakeet (planned) | 0.252 | 0.579 | 0.881 | 0.487 |
| Parakeet (source order) | 213.776 | 7.590 | 1.297 | 0.233 |
| JAX jit (factored) | 0.443 | 0.703 | 0.289 | 0.147 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.213 | 0.598 | 0.551 | 0.199 |
| Parakeet (source order) | 0.835 | 0.462 | 0.353 | 0.181 |
| JAX jit (factored) | 0.318 | 0.201 | 0.246 | 0.076 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.189 | 0.438 | 0.575 | 0.223 |
| Parakeet (source order) | 1.071 | 1.146 | 0.447 | 0.210 |
| JAX jit (factored) | 0.353 | 0.442 | 0.192 | 0.070 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.320 | 3.676 | 0.589 | 0.758 |
| JAX jit (sorted segment reductions) | 0.436 | 6.343 | 0.307 | 0.585 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.736 | 1.384 | 0.516 | 0.508 |
| JAX jit (rolling hyperplanes) | 3.168 | 4.032 | 0.216 | 0.361 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.819 | 1.790 | 0.331 | 0.536 |
| Parakeet (Arrow input) | 4.746 | 5.918 | 0.242 | 0.224 |
| pandas Categorical | — | 0.050 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.194 | 1.059 | 0.190 | 0.182 |
| JAX jit (static dictionary) | 0.165 | 0.320 | 0.079 | 0.098 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.234 | 1.615 | 0.277 | 0.372 |
| JAX jit (packed gather) | 0.181 | 0.731 | 0.098 | 0.109 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.448 | 14.681 | 0.004 | 0.610 |
| PyTorch eager | 0.265 | 1.145 | 0.001 | 0.005 |
| torch.compile | 0.235 | 0.508 | 0.996 | 2.590 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.700 | 1.926 | 1.269 | 0.537 |
| PyTorch eager | 0.041 | 0.311 | 0.105 | 0.035 |
| torch.compile | 0.060 | 0.272 | 3.355 | 17.145 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.635 | 2.428 | 2.136 | 0.806 |
| xarray with CuPy | 0.567 | — | 0.427 | — |
| xarray with NumPy | — | 3.618 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.066 | 2.620 | 0.662 | 1.179 |
| xarray with CuPy | 0.775 | — | 0.150 | — |
| xarray with NumPy | — | 9.437 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.312 | 2.765 | 0.391 | 0.332 |
| CuPy sparse | 0.422 | — | 7.487 | — |
| SciPy sparse | — | 6.965 | — | 0.011 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 2.674 | 2.217 | 0.475 | 0.360 |
| CuPy | 1.234 | — | 5.048 | — |
| Parakeet (Arrow batch to result) | 3.976 | 2.936 | 0.005 | 0.003 |
| NumPy | — | 0.535 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 3.933 | 7.919 | 2.028 | 0.736 |
| CuPy | 0.788 | — | 5.649 | — |
| NumPy | — | 2.887 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.28.16/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.913 | 1.055 | 1.194 | 1.039 |
| CuPy | 0.561 | — | 5.122 | — |
| NumPy | — | 9.285 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.357 | 1.455 | 0.817 | 0.679 |
| CuPy | 0.299 | — | 0.890 | — |
| NumPy | — | 0.760 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.253 | 0.957 | 1.138 | 0.492 |
| CuPy | 0.193 | — | 0.233 | — |
| NumPy | — | 0.512 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.405 | 1.911 | 0.712 | 0.739 |
| CuPy | 0.519 | — | 0.075 | — |
| NumPy | — | 1.532 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.250 | 1.064 | 0.250 | 0.287 |
| CuPy | 0.071 | — | 0.348 | — |
| NumPy | — | 0.480 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.233 | 0.280 | 0.191 | 0.193 |
| RDKit bulk (CPU) | 0.021 | 0.039 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.378 | 10.413 | 0.008 | 0.011 |
| RDKit parse and bulk (CPU) | 4.021 | 6.395 | 0.004 | 0.006 |

<!-- end measurements -->
