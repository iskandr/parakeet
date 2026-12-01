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
| Parakeet (NumPy broadcast) | 30.182 | 412.658 | 0.688 | 1.245 |
| Parakeet (comprehension) | 30.196 | 433.960 | 0.598 | 0.823 |
| Parakeet (par.* combinators) | 32.404 | 415.260 | 0.597 | 0.818 |
| Parakeet (par.map) | 30.186 | 436.741 | 0.234 | 0.817 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 41.598 | — | 0.208 | — |
| torch.compile | 20.050 | — | 5.111 | — |
| torch.compile (broadcast) | 81.635 | — | 6.829 | — |
| JAX jit | 130.116 | — | 0.313 | — |
| JAX jit (blocked GEMM) | 24.880 | 672.199 | 1.899 | 1.075 |
| Faiss (IndexFlatL2) | 18.307 | 726.137 | 0.092 | 0.825 |
| PyKeOps | 42.766 | 1,272.716 | 0.149 | 6.447 |
| Numba (parallel) | — | 1,603.882 | — | 2.764 |
| SciPy (cKDTree) | — | 2,688.022 | — | 2.926 |
| scikit-learn (brute) | — | 10,383.487 | — | 10.270 |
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
| Parakeet (NumPy style) · untiled | 6.399 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.142 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.408 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.157 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.143 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.206 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.152 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.210 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.179 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.466 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.206 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.451 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.157 | 1,920.694 | 1.871 | 2.532 |
| Parakeet (par.nn helpers) | 68.088 | 1,945.296 | 0.333 | 2.266 |
| Parakeet (comprehension) | 67.932 | 1,425.088 | 0.989 | 1.790 |
| Parakeet (par.* combinators) | 68.109 | 1,908.350 | 0.329 | 2.256 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 87.715 | — | 0.090 | — |
| torch.compile | 37.707 | — | 3.687 | — |
| torch.compile (broadcast) | 100.932 | — | 3.012 | — |
| JAX jit | 150.879 | — | 7.280 | — |
| JAX jit (blocked GEMM) | 49.407 | 4,253.904 | 1.538 | 5.302 |
| PyKeOps | 46.566 | 2,344.835 | 0.137 | 7.233 |
| Numba (parallel) | — | 2,329.602 | — | 4.177 |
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
| Parakeet (NumPy broadcast) | 27.849 | 2,868.895 | 2.291 | 3.194 |
| Parakeet (par.nn helpers) | 27.770 | 2,869.802 | 0.342 | 3.163 |
| Parakeet (par.* combinators) | 46.541 | 5,703.848 | 2.816 | 6.727 |
| CuPy | 127.377 | — | 4.902 | — |
| PyTorch SDPA | 14.434 | 303.054 | 0.058 | 0.264 |
| torch.compile | 14.454 | — | 0.108 | — |
| JAX jit | 24.236 | — | 3.548 | — |
| JAX jit (causal SDPA) | 24.381 | 2,016.533 | 0.500 | 2.031 |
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
| Parakeet (par.* combinators) | 13.424 | 13.810 | 0.419 | 0.418 |
| Parakeet (comprehension) | 13.435 | 17.677 | 0.374 | 0.294 |
| Parakeet (NumPy broadcast) | 13.428 | 21.322 | 0.273 | 0.294 |
| Parakeet (for loop) | 13.415 | 21.363 | 0.311 | 0.291 |
| CuPy | 26.341 | — | 0.863 | — |
| PyTorch (scatter_add) | 26.351 | 69.653 | 0.064 | 0.079 |
| torch.compile | 13.215 | — | 0.828 | — |
| JAX jit | 13.034 | — | 0.154 | — |
| JAX jit (segment sum) | 25.191 | 57.282 | 0.145 | 0.139 |
| Numba (parallel) | — | 18.545 | — | 2.480 |
| Numba (serial) | — | 43.012 | — | 0.403 |
| NumPy | — | 121.918 | — | 0.124 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 13.018 | 0.658 |
| Parakeet (pure BFS, multicore) | 9.114 | 0.723 |
| Parakeet (BFS->DFS, 1T) | 13.861 | 0.783 |
| Parakeet (BFS->DFS, multicore) | 9.968 | 0.838 |
| scikit-learn (HistGB) | 59.729 | 0.103 |
| LightGBM (1 tree) | 3.914 | 0.030 |
| XGBoost (hist, 1 tree) | 3.189 | 0.014 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 5.717 | 0.008 |
| Parakeet (pure BFS, multicore) | 5.455 | 0.006 |
| Parakeet (BFS->DFS, 1T) | 5.734 | 0.006 |
| Parakeet (BFS->DFS, multicore) | 5.086 | 0.006 |
| scikit-learn (HistGB) | 48.101 | 0.052 |
| LightGBM (1 tree) | 6.085 | 0.023 |
| XGBoost (hist, 1 tree) | 2.746 | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.155 | 8,048.623 | 1.331 | 7.920 |
| Parakeet (par.nn helpers) | 38.524 | 8,057.855 | 0.238 | 8.533 |
| Parakeet (par.* combinators) | 89.761 | 220,883.102 | 1.542 | 221.088 |
| CuPy | 78.953 | — | 0.603 | — |
| PyTorch (cross_entropy) | 20.617 | 754.732 | 0.020 | 0.840 |
| torch.compile | 14.226 | — | 1.632 | — |
| JAX jit | 16.541 | — | 4.951 | — |
| JAX jit (blocked logsumexp) | 22.904 | 1,876.907 | 1.154 | 1.850 |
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
| PyTorch eager FP32 | 5.823 | 35.570 | 0.491 | 0.149 | 0 | 0 | — |
| Parakeet functional FP32 | 4.479 | 36.794 | 11.360 | 10.489 | 8.9e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.388 | — | 8.230 | — | 7.7e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.402 | — | 10.860 | — | 7.6e-05 | — | 112 |
| torch.compile FP32 | 2.309 | 19.320 | 12.209 | 26.845 | 3.8e-08 | 1e-07 | — |
| torch.compile TF32 | 2.340 | — | 4.292 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 2.408 | — | 7.505 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.165 | 32.762 | 35.827 | 1.591 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.499 | — | 12.094 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.499 | 30.758 | 8.719 | 0.778 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.162 | — | 4.558 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 43.156 | — | 10.682 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 11.726 | 188.748 | 0.022 | 0.548 | 0 | 0 | — |
| Parakeet functional FP32 | 24.819 | 302.948 | 19.829 | 28.395 | 2.3e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.647 | — | 15.618 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 9.907 | — | 21.410 | — | 7.8e-05 | — | 208 |
| torch.compile FP32 | 8.376 | 136.034 | 13.669 | 18.059 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.820 | — | 10.507 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 3.937 | — | 10.490 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 8.890 | 275.265 | 49.034 | 1.311 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.031 | — | 16.159 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.275 | 256.350 | 14.366 | 1.165 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 3.757 | — | 6.383 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 319.079 | — | 25.817 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.745 | 966.160 | 0.059 | 1.717 | 0 | 0 | — |
| Parakeet functional FP32 | 108.105 | 1,479.403 | 40.834 | 54.087 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 32.380 | — | 34.186 | — | 8.1e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 35.563 | — | 44.863 | — | 8.2e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 46.106 | 741.589 | 21.355 | 34.912 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.735 | — | 18.628 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 20.172 | — | 0.028 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 45.621 | 1,253.194 | 48.636 | 2.686 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.752 | — | 18.703 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 44.343 | 1,320.619 | 16.102 | 2.670 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.964 | — | 7.708 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,748.035 | — | 53.854 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.8/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 21.155 | 0.975 |
| Parakeet TF32 PTX | 18.615 | 50.301 |
| Parakeet TF32 NVRTC | 14.410 | 45.563 |
| Parakeet TF32 nvcc | 12.951 | 43.695 |
| torch.compile FP32 | 8.836 | 23.905 |
| torch.compile TF32 | 7.835 | 13.333 |
| torch.compile SDPA TF32 | 7.716 | 12.919 |
| JAX jit FP32 | 16.407 | 99.438 |
| JAX jit TF32 | 10.928 | 29.701 |
| JAX tuned (QKV + SDPA) FP32 | 11.911 | 28.598 |
| JAX tuned (QKV + SDPA) TF32 | 7.403 | 11.827 |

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
| Parakeet (par.parfor) | 31.305 | 1,468.799 | 0.496 | 3.692 |
| Parakeet (2D comprehension) | 24.716 | 1,178.303 | 0.329 | 1.434 |
| PyTorch (CUDA eager) | 301.821 | — | 0.408 | — |
| PyTorch (CUDA torch.compile) | 16.281 | — | 102.199 | — |
| JAX (CUDA jit) | 27.831 | — | 6.183 | — |
| Numba (parallel) | — | 1,132.265 | — | 2.074 |
| PyTorch (shifted stencil) | — | 17,629.758 | — | 16.958 |
| JAX (jit shifted stencil) | — | 2,428.335 | — | 3.609 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 49.406 | 803.063 | 2.071 | 1.356 |
| Parakeet (online parfor, O(N) mem) | 1,173.705 | 1,399.649 | 1.497 | 1.655 |
| PyTorch (CUDA eager) | 46.588 | — | 0.273 | — |
| PyTorch (CUDA torch.compile) | 16.065 | — | 25.371 | — |
| JAX (CUDA jit) | 12.472 | — | 3.164 | — |
| SciPy (cdist + logsumexp) | — | 27,762.385 | — | 27.816 |
| Numba (parallel online) | — | 1,299.267 | — | 3.952 |
| PyTorch (cdist + logsumexp) | — | 3,252.878 | — | 2.938 |
| JAX (jit + logsumexp) | — | 1,879.369 | — | 2.176 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.378 | 652.419 | 0.279 | 0.906 |
| Parakeet (NumPy vectorized) | 9.667 | 657.184 | 0.489 | 1.147 |
| PyTorch (CUDA eager) | 870.190 | — | 0.871 | — |
| JAX (CUDA jit) | 34.404 | — | 0.164 | — |
| NumPy (vectorized RK4) | — | 47,773.194 | — | 45.152 |
| Numba (parallel) | — | 647.250 | — | 1.399 |
| PyTorch (vectorized RK4) | — | 10,348.931 | — | 11.000 |
| JAX (jit + fori_loop) | — | 5,343.295 | — | 5.640 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 918.219 | 1,025.779 | 1.256 | 1.405 |
| Parakeet (par.value_and_grad) | 73.173 | 4,269.091 | 0.761 | 4.652 |
| Parakeet (closed-form grad) | 70.869 | 4,254.324 | 0.734 | 4.621 |
| PyTorch (CUDA autograd) | 35.067 | — | 0.106 | — |
| JAX (CUDA jit + value_and_grad) | 31.180 | — | 0.391 | — |
| NumPy (vectorized GD) | — | 3,889.317 | — | 3.577 |
| Numba (parallel) | — | 990.252 | — | 2.859 |
| PyTorch (autograd GD) | — | 4,816.607 | — | 4.852 |
| JAX (jit + value_and_grad) | — | 4,147.244 | — | 4.581 |
| scikit-learn (L-BFGS solver) | — | 755.751 | — | 0.778 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.8/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.395 | 21.583 | 0.319 | 0.663 |
| JAX (sorted segment sum) | 6.603 | — | 0.166 | — |
| Parakeet (comprehension) | — | 22.364 | — | 0.345 |
| Parakeet (loop, 1T) | — | 24.627 | — | 0.379 |
| SciPy (scipy.sparse CSR) | — | 62.206 | — | 0.069 |
| Numba (parallel) | — | 43.441 | — | 1.283 |
| PyTorch (sparse CSR mm) | — | 28.146 | — | 0.078 |
| JAX (jit segment_sum) | — | 174.422 | — | 0.445 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.550 | 2.114 | 0.341 | 0.275 |
| JAX (batched anti-diagonals) | 4.011 | — | 0.133 | — |
| Parakeet (loop, 1T) | — | 29.704 | — | 0.322 |
| Numba (parallel) | — | 2.739 | — | 1.323 |
| NumPy (anti-diagonal batched) | — | 1,138.687 | — | 1.197 |
| PyTorch (anti-diagonal batched) | — | 210.359 | — | 0.197 |
| JAX (vmap + lax.scan) | — | 67.834 | — | 0.461 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.951 | 4.391 | 0.383 | 0.327 |
| JAX (jit + lax.scan) | 3.537 | 39.471 | 0.128 | 0.285 |
| NumPy (batched vectorized) | — | 402.788 | — | 0.468 |
| Numba (parallel) | — | 4.959 | — | 2.050 |
| PyTorch (batched vectorized) | — | 98.155 | — | 0.097 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.299 | 8.283 | 0.363 | 1.613 |
| Parakeet (par.map) | 0.295 | — | 0.265 | — |
| Parakeet (comprehension) | 0.285 | 8.282 | 0.258 | 0.163 |
| PyTorch (torch.compile) | 0.142 | — | 2.865 | — |
| PyTorch (eager) | 0.670 | — | 0.065 | — |
| JAX (jit) | 0.318 | — | 0.184 | — |
| Parakeet (par operators) | — | 7.867 | — | 0.174 |
| Parakeet (loop, 1T) | — | 8.614 | — | 0.172 |
| NumPy (broadcast) | — | 97.411 | — | 0.111 |
| Numba (parallel) | — | 3.515 | — | 0.845 |
| Numba (1T) | — | 74.695 | — | 0.299 |
| PyTorch (CPU) | — | 32.943 | — | 0.112 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.216 | — | 0.244 | — |
| Parakeet (comprehension) | 0.213 | 3.145 | 0.269 | 0.162 |
| JAX (jit) | 4.241 | — | 0.115 | — |
| Parakeet (par operators) | — | 3.205 | — | 0.201 |
| Parakeet (loop, 1T) | — | 74.836 | — | 0.221 |
| NumPy (vectorized) | — | 1,058.555 | — | 0.994 |
| Numba (parallel) | — | 5.577 | — | 0.482 |
| Numba (1T) | — | 69.883 | — | 0.216 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.126 | — | 0.253 | — |
| Parakeet (NumPy) | 2.352 | 17.313 | 1.820 | 0.438 |
| Parakeet (comprehension) | 8.841 | 4.097 | 1.796 | 0.202 |
| PyTorch (torch.compile) | 0.415 | — | 1.185 | — |
| JAX (jit) | 0.459 | — | 1.423 | — |
| Parakeet (par operators) | — | 2.257 | — | 0.178 |
| Parakeet (loop, 1T) | — | 47.856 | — | 0.243 |
| NumPy (broadcast) | — | 745.577 | — | 0.761 |
| Numba (parallel) | — | 3.150 | — | 0.396 |
| PyTorch (broadcast) | — | 69.625 | — | 0.072 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.953 | 12.284 | 0.470 | 0.317 |
| Parakeet (par.parfor) | 24.279 | — | 0.323 | — |
| Parakeet (comprehension) | 0.768 | 13.820 | 0.350 | 0.260 |
| PyTorch (torch.compile) | 0.327 | — | 4.647 | — |
| JAX (jit) | 2.111 | — | 0.073 | — |
| Parakeet (par operators) | — | 8.376 | — | 0.230 |
| Parakeet (loop, 1T) | — | 74.712 | — | 0.287 |
| NumPy (slicing) | — | 22.133 | — | 0.023 |
| Numba (parallel) | — | 7.904 | — | 0.359 |
| PyTorch (conv2d) | — | 192.774 | — | 0.210 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.453 | — | 0.275 | — |
| JAX (associative_scan) | 0.906 | — | 1.454 | — |
| Parakeet (parallel scan) | — | 12.621 | — | 0.175 |
| Parakeet (SciPy lfilter) | — | 11.910 | — | 0.189 |
| Parakeet (1T) | — | 28.698 | — | 0.176 |
| SciPy (lfilter) | — | 54.733 | — | 0.055 |
| Numba (1T) | — | 22.533 | — | 0.118 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.072 | 12.300 | 0.772 | 0.423 |
| Parakeet (comprehension) | 4.074 | 12.515 | 0.689 | 0.433 |
| PyTorch (torch.compile) | 0.446 | — | 2.049 | — |
| JAX (jit) | 0.889 | — | 0.430 | — |
| Parakeet (loop, 1T) | — | 246.609 | — | 0.659 |
| NumPy (matmul + add.at) | — | 105.446 | — | 0.117 |
| Numba (parallel) | — | 10.559 | — | 2.341 |
| PyTorch (cdist + scatter) | — | 15.918 | — | 0.037 |
| scikit-learn (KMeans, 1 iter) | — | 44.257 | — | 0.083 |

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
| Parakeet (Myers, multicore) | — | 0.858 | — | 0.629 |
| Parakeet (Myers, 1T) | — | 5.230 | — | 0.274 |
| Parakeet (naive DP, multicore) | — | 4.253 | — | 0.290 |
| edlib (C++ Myers) | — | 8.564 | — | 0.009 |
| rapidfuzz (C++ SIMD) | — | 5.470 | — | 0.006 |
| Numba (parallel) | — | 0.939 | — | 2.646 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.692 | — | 1.401 | — |
| PyTorch (torch.compile float32) | 0.764 | — | 2.539 | — |
| Parakeet (tiled, multicore) | — | 42.568 | — | 2.179 |
| Parakeet (tiled, 1T) | — | 58.065 | — | 0.507 |
| Parakeet (naive loop, 1T) | — | 72.935 | — | 0.283 |
| RDKit (C++ BulkTanimoto) | — | 322.718 | — | 0.321 |
| Numba (parallel) | — | 4.108 | — | 0.935 |
| SciPy (cdist jaccard) | — | 7,817.739 | — | 8.167 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.979 | 9.234 | 0.779 | 0.057 |
| Parakeet (par.map, multicore) | — | 1.378 | — | 4.727 |
| Parakeet (comprehension, multicore) | — | 1.425 | — | 3.962 |
| Parakeet (naive loop, 1T) | — | 16.362 | — | 2.481 |
| NumPy (batched SVD) | — | 26.712 | — | 0.027 |
| Biotite (batched f32) | — | 26.499 | — | 0.028 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 17.817 | — | 0.448 | — |
| PyTorch (scatter_add) | 0.898 | — | 0.029 | — |
| Parakeet (scatter, multicore) | — | 23.604 | — | 0.358 |
| Parakeet (scatter, 1T) | — | 22.638 | — | 0.235 |
| Parakeet (naive loop, 1T) | — | 20.976 | — | 0.259 |
| NumPy (6× bincount) | — | 39.020 | — | 0.039 |
| Numba (1T) | — | 7.900 | — | 0.312 |
| Numba (parallel) | — | 79.658 | — | 3.645 |
| PyTorch (scatter) | — | 17.109 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.270 | 1.357 | 0.612 | 0.392 |
| Parakeet (par.parfor) | 0.271 | 1.325 | 0.381 | 0.312 |
| Parakeet (NumPy) | 0.478 | 7.241 | 2.805 | 2.757 |
| PyTorch (torch.compile) | 0.104 | — | 2.364 | — |
| JAX (jit) | 0.264 | — | 0.406 | — |
| Parakeet (loop, 1T) | — | 10.927 | — | 0.309 |
| NumPy (broadcast) | — | 33.370 | — | 0.038 |
| Biotite (dihedral) | — | 43.235 | — | 0.046 |
| Numba (parallel) | — | 1.464 | — | 1.038 |
| PyTorch (vectorized) | — | 12.682 | — | 0.017 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.704 | — | 0.445 | — |
| Parakeet (filter_pairs) | 2.022 | — | 0.363 | — |
| PyTorch (cdist + nonzero) | 0.885 | — | 0.034 | — |
| Parakeet (cell list, multicore) | — | 1.703 | — | 0.868 |
| Parakeet (filtered comprehension) | — | 2.040 | — | 0.324 |
| Parakeet (par.filter_pairs) | — | 3.277 | — | 0.296 |
| Parakeet (loop, 1T) | — | 15.624 | — | 0.308 |
| SciPy (cKDTree.query_pairs) | — | 5.627 | — | 0.008 |
| Biotite (CellList) | — | 8.337 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 4.929 | — | 1.518 |
| SciPy (cdist full matrix) | — | 109.184 | — | 0.115 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.281 | 0.370 |
| Parakeet (traceback, multicore) | 1.565 | 0.670 |
| Parakeet (traceback, 1T) | 35.530 | 0.604 |
| Biopython (C PairwiseAligner) | 15.522 | 0.017 |
| Biotite (Cython align_optimal) | 24.067 | 0.026 |
| parasail (C SIMD) | 13.259 | 0.013 |
| Numba (parallel) | 1.491 | 1.505 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.669 | 0.593 |
| Parakeet (c, 1T) | 10.521 | 0.533 |
| minimap2 (mappy, multithreaded) | 95.951 | 0.110 |
| minimap2 (mappy, 1T) | 1,291.418 | 1.455 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 191.411 | 0.646 |
| Parakeet (read comprehension) | 197.376 | 0.723 |
| Parakeet (rolling loop, 1T) | 256.807 | 0.672 |
| Numba (parallel rolling) | 528.478 | 4.212 |
| Biotite (KmerAlphabet) | 6,753.549 | 12.108 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.457 | 0.788 |
| Parakeet (k-mer + EM, multicore) | 140.691 | 0.744 |
| Parakeet (rolling EC + EM, 1T) | 78.809 | 0.740 |
| salmon quant (C++ CLI, multithreaded) | 1,035.961 | 1.013 |
| minimap2 (mappy, multithreaded) + EM | 3,662.686 | 3.362 |
| Numba (parallel EC + EM) | 70.589 | 5.040 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.824 | 1.764 |
| Parakeet (1T) | 26.954 | 0.029 |
| Numba (parallel, 32T) | 5.237 | 13.284 |
| isovar (openvax Python) | 16,111.705 | 16.198 |
| Python (pure reference) | 2,640.938 | 2.543 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.8/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.613 | 0.468 |
| Parakeet (pandas, dense keys) | 3.102 | 0.762 |
| Parakeet (SeriesGroupBy .agg) | 3.076 | 0.537 |
| Parakeet (pandas, dynamic keys) | 46.426 | 0.722 |
| Parakeet (direct pd.DataFrame) | 52.689 | 0.057 |
| pandas (eager) | 18.501 | 0.025 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 45.449 | 0.603 |
| Parakeet (direct pd.DataFrame) | 48.235 | 0.059 |
| pandas (eager) | 11.492 | 0.018 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 12.140 | 0.753 |
| Parakeet (direct pd.DataFrame) | 15.341 | 0.015 |
| pandas (eager) | 6.476 | 0.010 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.057 | 0.268 |
| Parakeet (direct pd.DataFrame) | 5.434 | 0.007 |
| pandas (eager) | 3.758 | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.969 | 0.435 |
| Parakeet (direct pd.Series) | 3.429 | 0.003 |
| pandas (eager) | 18.303 | 0.029 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 5.449 | 0.442 |
| Parakeet (direct pd.Series) | 6.842 | 0.007 |
| pandas (eager) | 21.374 | 0.032 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.287 | 0.357 |
| pandas (eager, object str) | 14.463 | 0.021 |
| Parakeet (direct pd.Series Arrow) | 1.690 | 0.002 |
| pandas (eager, pyarrow str) | 14.819 | 0.019 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 9.024 | 0.596 |
| Parakeet (direct pd.Series Float64) | 9.764 | 0.009 |
| pandas (eager) | 22.395 | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 3.541 | 0.299 |
| Parakeet (direct pd.DataFrame) | 6.647 | 0.007 |
| pandas (eager) | 19.793 | 0.025 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.495 | 0.177 |
| Python class + NumPy (eager) | 1.199 | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.010 | 0.148 |
| Parakeet (Alphabet LUT) | 0.963 | 0.150 |
| Parakeet (loop, 1T) | 1.018 | 0.117 |
| NumPy (broadcast) | 12.681 | 0.013 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.508 | 0.617 |
| Parakeet (comprehension) | 0.488 | 0.385 |
| Parakeet (par.* combinators) | 0.520 | 0.385 |
| Parakeet (par.map) | 0.457 | 0.383 |
| Parakeet (for loop) | 0.543 | 0.399 |
| Numba (parallel) | 0.389 | 1.096 |
| Faiss (IndexFlatL2) | 0.067 | 0.004 |
| SciPy (cKDTree) | 7.770 | 0.010 |
| scikit-learn (brute) | 1.122 | 0.022 |
| PyKeOps | 0.103 | 5.352 |
| PyTorch (cdist) | 0.379 | 0.015 |
| NumPy | 16.080 | 0.018 |
| JAX jit (blocked GEMM) | 0.576 | 0.221 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.104 | 0.459 |
| Parakeet (par.nn helpers) | 1.145 | 0.323 |
| Parakeet (comprehension) | 0.836 | 0.280 |
| Parakeet (par.* combinators) | 1.056 | 0.320 |
| Parakeet (for loop) | 2.897 | 0.310 |
| Numba (parallel) | 0.619 | 1.900 |
| PyKeOps | 0.202 | 4.979 |
| SciPy (cdist) | 1.507 | 0.007 |
| PyTorch (cdist) | 0.574 | 0.006 |
| NumPy | 16.293 | 0.016 |
| JAX jit (blocked GEMM) | 2.519 | 0.100 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.475 | 0.002 |
| Parakeet (comprehension) | 1.475 | 0.001 |
| Parakeet (par.* combinators) | 1.520 | 0.001 |
| Parakeet (par.map) | 1.414 | 0.001 |
| Parakeet (for loop) | 1.372 | 0.001 |
| Numba (parallel) | 4.347 | 0.004 |
| Faiss (IndexFlatL2) | 1.148 | 0.002 |
| SciPy (cKDTree) | 12.360 | 0.018 |
| scikit-learn (brute) | 18.873 | 0.020 |
| PyKeOps | 2.300 | 0.004 |
| PyTorch (cdist) | 1.267 | 0.017 |
| NumPy | 316.253 | 0.315 |
| JAX jit (blocked GEMM) | 5.211 | 0.095 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.530 | 0.004 |
| Parakeet (par.nn helpers) | 4.466 | 0.004 |
| Parakeet (comprehension) | 3.295 | 0.003 |
| Parakeet (par.* combinators) | 4.402 | 0.004 |
| Parakeet (for loop) | 18.519 | 0.018 |
| Numba (parallel) | 5.523 | 0.007 |
| PyKeOps | 4.292 | 0.007 |
| SciPy (cdist) | 84.890 | 0.084 |
| PyTorch (cdist) | 22.223 | 0.029 |
| NumPy | 351.981 | 0.346 |
| JAX jit (blocked GEMM) | 8.656 | 0.127 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.109 | 0.294 |
| Parakeet (par.nn helpers) | 2.124 | 0.307 |
| Parakeet (par.* combinators) | 10.580 | 0.955 |
| PyTorch SDPA | 0.442 | 0.004 |
| NumPy | 5.765 | 0.015 |
| JAX jit (causal SDPA) | 2.770 | 0.101 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.991 | 0.289 |
| Parakeet (par.nn helpers) | 1.963 | 0.297 |
| Parakeet (par.* combinators) | 25.585 | 0.270 |
| PyTorch (cross_entropy) | 0.405 | 0.004 |
| NumPy | 3.222 | 0.011 |
| JAX jit (blocked logsumexp) | 3.918 | 0.167 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.564 | 0.289 |
| Parakeet (comprehension) | 0.553 | 0.287 |
| Parakeet (NumPy broadcast) | 0.528 | 0.274 |
| Parakeet (for loop) | 0.520 | 0.275 |
| Numba (parallel) | 0.656 | 2.586 |
| Numba (serial) | 0.265 | 0.372 |
| PyTorch (scatter_add) | 0.458 | 0.001 |
| NumPy | 0.710 | 0.001 |
| JAX jit (segment sum) | 0.793 | 0.084 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.8 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`92da72830a07`](https://github.com/iskandr/parakeet/commit/92da72830a0725892f3dfff0bd75860cdde0ddd9).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-A0dNcF2VTDdjwfFeOb6exc) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-c1Vk9FSfjNLNYOUPpLnpmp) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-rOaRONiKzdCQZHyyITUMt3) · [index_networks](https://modal.com/apps/iskandr/main/ap-RZA7uC38XE8p3yYKDBy4gp) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-dVeNAXQV95QFBJ6sVl6AOn) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-qNFQCioUE8S2YWhd24p5Vg) · [nanogpt](https://modal.com/apps/iskandr/main/ap-zL98FJL8WYgrx2R31phtt2) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-RoFWeYTncRtGnHUCrGuA0G)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-mkMfSwg0no5QEISm5FId81) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-9GOAxw2dNJLrwIBTC2TWBT) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-eOkzgK9SxOvrP5TBsszGiy) · [index_networks](https://modal.com/apps/iskandr/main/ap-j8Y4IkGdSJrcKBrsQlda49) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-lSbJip25XDJRn1POyVx14f) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-mjK1KwO0m9y1m4IzRUrL4t) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-hlpL2AgX1H7NpW1nOxyt28) · [nanogpt](https://modal.com/apps/iskandr/main/ap-0RrNQTyFbNwbYmNXL9uou3) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-DSP65A723jLYaiikTlTuRf)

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
| Parakeet (planned) | 0.182 | 0.520 | 0.637 | 0.501 |
| Parakeet (source order) | 213.887 | 23.674 | 1.064 | 0.255 |
| JAX jit (factored) | 0.165 | 0.613 | 0.216 | 0.213 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.176 | 0.688 | 0.450 | 0.198 |
| Parakeet (source order) | 0.804 | 0.483 | 0.313 | 0.182 |
| JAX jit (factored) | 0.184 | 0.166 | 0.150 | 0.080 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.149 | 0.674 | 0.458 | 0.226 |
| Parakeet (source order) | 0.863 | 0.884 | 0.349 | 0.214 |
| JAX jit (factored) | 0.173 | 0.522 | 0.127 | 0.070 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.314 | 2.802 | 0.567 | 0.665 |
| JAX jit (sorted segment reductions) | 0.513 | 5.603 | 0.290 | 0.522 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.562 | 1.435 | 0.388 | 0.706 |
| JAX jit (rolling hyperplanes) | 2.409 | 3.857 | 0.175 | 0.412 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.739 | 1.483 | 0.414 | 0.516 |
| Parakeet (Arrow input) | 3.769 | 5.340 | 0.276 | 0.218 |
| pandas Categorical | — | 0.044 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.202 | 1.049 | 0.229 | 0.175 |
| JAX jit (static dictionary) | 0.305 | 0.409 | 0.100 | 0.099 |

<!-- end measurements -->
