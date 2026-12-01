# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.4 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.4) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.804 | 419.352 | 0.665 | 1.124 |
| Parakeet (comprehension) | 30.254 | 441.753 | 0.562 | 0.898 |
| Parakeet (par.* combinators) | 32.452 | 427.081 | 0.558 | 0.823 |
| Parakeet (par.map) | 30.224 | 435.270 | 0.227 | 0.836 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.280 | — | 0.243 | — |
| torch.compile | 17.344 | — | 5.261 | — |
| torch.compile (broadcast) | 73.796 | — | 6.721 | — |
| JAX jit | 130.566 | — | 0.338 | — |
| JAX jit (blocked GEMM) | 24.429 | 733.052 | 1.785 | 1.150 |
| Faiss (IndexFlatL2) | 18.356 | 1,046.485 | 0.093 | 1.115 |
| PyKeOps | 42.833 | 1,219.996 | 0.164 | 6.595 |
| Numba (parallel) | — | 1,610.250 | — | 2.847 |
| SciPy (cKDTree) | — | 2,684.002 | — | 2.968 |
| scikit-learn (brute) | — | 10,415.449 | — | 10.359 |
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
| Parakeet (NumPy style) · untiled | 7.869 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.136 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.880 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.149 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.210 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.195 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.220 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.199 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.454 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.424 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.466 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.431 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.260 | 2,541.183 | 1.838 | 3.022 |
| Parakeet (par.nn helpers) | 68.278 | 2,572.843 | 0.332 | 2.935 |
| Parakeet (comprehension) | 67.914 | 1,733.344 | 0.983 | 2.012 |
| Parakeet (par.* combinators) | 68.343 | 2,552.305 | 0.323 | 2.850 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.672 | — | 0.089 | — |
| torch.compile | 34.350 | — | 3.514 | — |
| torch.compile (broadcast) | 91.018 | — | 2.792 | — |
| JAX jit | 148.391 | — | 7.990 | — |
| JAX jit (blocked GEMM) | 48.831 | 6,022.485 | 1.592 | 6.540 |
| PyKeOps | 46.548 | 2,338.165 | 0.135 | 7.303 |
| Numba (parallel) | — | 2,371.154 | — | 4.157 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.222 | 3,526.420 | 2.216 | 3.843 |
| Parakeet (par.nn helpers) | 27.712 | 3,531.838 | 0.332 | 3.826 |
| Parakeet (par.* combinators) | 46.227 | 5,613.451 | 2.766 | 6.675 |
| CuPy | 122.905 | — | 4.389 | — |
| PyTorch SDPA | 12.447 | 238.048 | 0.073 | 0.265 |
| torch.compile | 12.527 | — | 0.107 | — |
| JAX jit | 22.287 | — | 3.611 | — |
| JAX jit (causal SDPA) | 22.295 | 1,970.010 | 0.519 | 2.022 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.726 | 26.156 | 0.420 | 0.286 |
| Parakeet (comprehension) | 13.443 | 28.841 | 0.360 | 0.309 |
| Parakeet (NumPy broadcast) | 13.406 | 28.821 | 0.263 | 0.314 |
| Parakeet (for loop) | 13.406 | 27.124 | 0.302 | 0.296 |
| CuPy | 26.325 | — | 0.777 | — |
| PyTorch (scatter_add) | 26.330 | 96.657 | 0.067 | 0.103 |
| torch.compile | 13.213 | — | 0.816 | — |
| JAX jit | 16.285 | — | 0.167 | — |
| JAX jit (segment sum) | 25.199 | 66.098 | 0.146 | 0.159 |
| Numba (parallel) | — | 29.070 | — | 2.230 |
| Numba (serial) | — | 65.508 | — | 0.430 |
| NumPy | — | 155.237 | — | 0.159 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 23.708 | 0.861 |
| Parakeet (pure BFS, multicore) | 11.646 | 0.909 |
| Parakeet (BFS->DFS, 1T) | 26.114 | 1.042 |
| Parakeet (BFS->DFS, multicore) | 12.716 | 1.104 |
| scikit-learn (HistGB) | 68.200 | 0.121 |
| LightGBM (1 tree) | 5.104 | 0.037 |
| XGBoost (hist, 1 tree) | 3.841 | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.710 | 0.011 |
| Parakeet (pure BFS, multicore) | 6.659 | 0.007 |
| Parakeet (BFS->DFS, 1T) | 10.229 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 6.521 | 0.007 |
| scikit-learn (HistGB) | 55.280 | 0.062 |
| LightGBM (1 tree) | 7.349 | 0.027 |
| XGBoost (hist, 1 tree) | 3.407 | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. On v1.28.4 this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.611 | 7,379.396 | 1.353 | 8.338 |
| Parakeet (par.nn helpers) | 37.598 | 7,948.007 | 0.240 | 8.525 |
| Parakeet (par.* combinators) | 86.641 | 154,803.687 | 1.456 | 155.249 |
| CuPy | 74.928 | — | 0.551 | — |
| PyTorch (cross_entropy) | 21.469 | 715.781 | 0.022 | 0.772 |
| torch.compile | 11.642 | — | 1.619 | — |
| JAX jit | 15.518 | — | 4.949 | — |
| JAX jit (blocked logsumexp) | 21.380 | 1,404.307 | 1.253 | 1.647 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.768 | 47.177 | 0.842 | 0.163 | 0 | 0 | — |
| Parakeet functional FP32 | 5.846 | 39.617 | 18.873 | 10.971 | 7.2e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 5.184 | — | 13.496 | — | 7.7e-05 | — | 96 |
| Parakeet nn.Module TF32 | 6.077 | — | 16.442 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 3.850 | 17.276 | 20.134 | 25.806 | 5.7e-08 | 1e-07 | — |
| torch.compile TF32 | 4.017 | — | 8.805 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.001 | — | 12.080 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.958 | 34.125 | 54.942 | 1.514 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.153 | — | 17.778 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.201 | 34.973 | 13.934 | 0.780 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.746 | — | 6.920 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 41.742 | — | 10.040 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 18.646 | 242.457 | 0.046 | 0.579 | 0 | 0 | — |
| Parakeet functional FP32 | 26.435 | 317.275 | 34.627 | 27.064 | 2.2e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 10.939 | — | 28.079 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 12.571 | — | 36.127 | — | 7.8e-05 | — | 208 |
| torch.compile FP32 | 8.610 | 162.907 | 23.280 | 18.589 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 10.106 | — | 18.876 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 10.306 | — | 18.865 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.691 | 272.304 | 76.659 | 1.328 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 8.248 | — | 24.101 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.240 | 242.077 | 21.920 | 1.153 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.536 | — | 9.286 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 320.635 | — | 26.235 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.409 | 963.698 | 0.092 | 1.894 | 0 | 0 | — |
| Parakeet functional FP32 | 111.104 | 1,502.590 | 77.286 | 52.486 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 33.005 | — | 62.132 | — | 8.2e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 39.496 | — | 78.262 | — | 8.1e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 46.156 | 573.472 | 37.299 | 29.059 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.170 | — | 33.926 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 28.543 | — | 0.043 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 46.450 | 1,100.425 | 70.461 | 2.350 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.428 | — | 28.686 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 45.400 | 1,073.678 | 23.565 | 2.267 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 17.866 | — | 11.795 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,566.403 | — | 50.635 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.4/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 17.998 | 0.964 |
| Parakeet TF32 PTX | 14.632 | 44.017 |
| Parakeet TF32 NVRTC | 9.369 | 42.536 |
| Parakeet TF32 nvcc | 14.176 | 41.908 |
| torch.compile FP32 | 9.116 | 20.873 |
| torch.compile TF32 | 8.602 | 10.611 |
| torch.compile SDPA TF32 | 4.148 | 11.268 |
| JAX jit FP32 | 14.196 | 79.134 |
| JAX jit TF32 | 9.078 | 24.168 |
| JAX tuned (QKV + SDPA) FP32 | 12.223 | 20.842 |
| JAX tuned (QKV + SDPA) TF32 | 7.379 | 10.109 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.982 | 1,132.335 | 0.517 | 2.489 |
| Parakeet (2D comprehension) | 25.213 | 907.913 | 0.355 | 1.123 |
| PyTorch (CUDA eager) | 301.382 | — | 0.406 | — |
| PyTorch (CUDA torch.compile) | 16.358 | — | 119.805 | — |
| JAX (CUDA jit) | 17.725 | — | 5.983 | — |
| Numba (parallel) | — | 902.605 | — | 1.673 |
| PyTorch (shifted stencil) | — | 14,085.856 | — | 13.035 |
| JAX (jit shifted stencil) | — | 1,694.550 | — | 2.451 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 64.409 | 635.542 | 2.255 | 1.074 |
| Parakeet (online parfor, O(N) mem) | 1,175.094 | 1,024.022 | 1.549 | 1.334 |
| PyTorch (CUDA eager) | 46.246 | — | 0.302 | — |
| PyTorch (CUDA torch.compile) | 16.115 | — | 27.556 | — |
| JAX (CUDA jit) | 12.159 | — | 4.393 | — |
| SciPy (cdist + logsumexp) | — | 20,709.990 | — | 20.705 |
| Numba (parallel online) | — | 1,116.783 | — | 2.903 |
| PyTorch (cdist + logsumexp) | — | 2,646.438 | — | 2.793 |
| JAX (jit + logsumexp) | — | 1,362.181 | — | 1.475 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.459 | 561.516 | 0.300 | 0.739 |
| Parakeet (NumPy vectorized) | 10.056 | 562.762 | 0.547 | 0.940 |
| PyTorch (CUDA eager) | 867.384 | — | 0.868 | — |
| JAX (CUDA jit) | 34.362 | — | 0.190 | — |
| NumPy (vectorized RK4) | — | 45,471.102 | — | 38.514 |
| Numba (parallel) | — | 541.458 | — | 1.070 |
| PyTorch (vectorized RK4) | — | 7,776.114 | — | 7.591 |
| JAX (jit + fori_loop) | — | 4,827.683 | — | 4.876 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,329.291 | 891.702 | 1.606 | 1.107 |
| Parakeet (par.value_and_grad) | 76.097 | 2,322.605 | 0.868 | 3.089 |
| Parakeet (closed-form grad) | 72.311 | 2,353.656 | 0.842 | 2.655 |
| PyTorch (CUDA autograd) | 35.135 | — | 0.128 | — |
| JAX (CUDA jit + value_and_grad) | 31.114 | — | 0.488 | — |
| NumPy (vectorized GD) | — | 2,207.936 | — | 2.230 |
| Numba (parallel) | — | 893.533 | — | 2.113 |
| PyTorch (autograd GD) | — | 7,446.587 | — | 6.387 |
| JAX (jit + value_and_grad) | — | 4,738.890 | — | 4.671 |
| scikit-learn (L-BFGS solver) | — | 537.469 | — | 0.592 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

The CPU suite measures sparse PageRank and independent dynamic-programming problems for DTW and Viterbi decoding.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/diverse_algorithms.py#L422) · Comparators [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/diverse_suite.py#L138)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)

![Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 15.945 | 0.532 |
| Parakeet (comprehension) | 14.801 | 0.273 |
| Parakeet (loop, 1T) | 19.024 | 0.289 |
| SciPy (scipy.sparse CSR) | 50.305 | 0.052 |
| Numba (parallel) | 35.501 | 1.002 |
| PyTorch (sparse CSR mm) | 25.013 | 0.066 |
| JAX (jit segment_sum) | 167.797 | 0.364 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 1.422 | 0.232 |
| Parakeet (loop, 1T) | 25.170 | 0.221 |
| Numba (parallel) | 2.987 | 0.893 |
| NumPy (anti-diagonal batched) | 939.034 | 0.984 |
| PyTorch (anti-diagonal batched) | 156.071 | 0.149 |
| JAX (vmap + lax.scan) | 51.741 | 0.357 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 2.240 | 0.262 |
| NumPy (batched vectorized) | 334.742 | 0.345 |
| Numba (parallel) | 3.011 | 1.399 |
| PyTorch (batched vectorized) | 71.656 | 0.072 |
| JAX (jit + lax.scan) | 32.762 | 0.216 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.306 | 13.423 | 0.409 | 2.306 |
| Parakeet (par.map) | 0.322 | — | 0.331 | — |
| Parakeet (comprehension) | 0.285 | 16.639 | 0.317 | 0.214 |
| PyTorch (torch.compile) | 0.141 | — | 3.069 | — |
| PyTorch (eager) | 0.658 | — | 0.077 | — |
| JAX (jit) | 0.294 | — | 0.200 | — |
| Parakeet (par operators) | — | 17.410 | — | 0.219 |
| Parakeet (loop, 1T) | — | 13.751 | — | 0.225 |
| NumPy (broadcast) | — | 156.415 | — | 0.187 |
| Numba (parallel) | — | 3.981 | — | 1.075 |
| Numba (1T) | — | 86.293 | — | 0.359 |
| PyTorch (CPU) | — | 115.601 | — | 0.141 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.219 | — | 0.298 | — |
| Parakeet (comprehension) | 0.226 | 3.772 | 0.317 | 0.213 |
| JAX (jit) | 4.210 | — | 0.126 | — |
| Parakeet (par operators) | — | 3.846 | — | 0.245 |
| Parakeet (loop, 1T) | — | 89.388 | — | 0.277 |
| NumPy (vectorized) | — | 1,361.307 | — | 1.177 |
| Numba (parallel) | — | 6.930 | — | 0.654 |
| Numba (1T) | — | 85.247 | — | 0.299 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.185 | — | 0.285 | — |
| Parakeet (NumPy) | 2.386 | 25.240 | 2.170 | 0.579 |
| Parakeet (comprehension) | 9.128 | 4.163 | 2.212 | 0.254 |
| PyTorch (torch.compile) | 0.443 | — | 1.315 | — |
| JAX (jit) | 0.461 | — | 2.053 | — |
| Parakeet (par operators) | — | 2.632 | — | 0.232 |
| Parakeet (loop, 1T) | — | 58.532 | — | 0.305 |
| NumPy (broadcast) | — | 1,037.011 | — | 1.026 |
| Numba (parallel) | — | 3.426 | — | 0.575 |
| PyTorch (broadcast) | — | 99.739 | — | 0.095 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.977 | 15.364 | 0.571 | 0.399 |
| Parakeet (par.parfor) | 24.440 | — | 0.363 | — |
| Parakeet (comprehension) | 0.788 | 17.508 | 0.359 | 0.371 |
| PyTorch (torch.compile) | 0.331 | — | 4.273 | — |
| JAX (jit) | 2.067 | — | 0.088 | — |
| Parakeet (par operators) | — | 8.716 | — | 0.307 |
| Parakeet (loop, 1T) | — | 62.245 | — | 0.344 |
| NumPy (slicing) | — | 33.218 | — | 0.029 |
| Numba (parallel) | — | 9.230 | — | 0.560 |
| PyTorch (conv2d) | — | 51.033 | — | 0.086 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.592 | — | 0.305 | — |
| JAX (associative_scan) | 0.795 | — | 1.853 | — |
| Parakeet (parallel scan) | — | 13.731 | — | 0.238 |
| Parakeet (SciPy lfilter) | — | 14.940 | — | 0.239 |
| Parakeet (1T) | — | 31.745 | — | 0.216 |
| SciPy (lfilter) | — | 62.937 | — | 0.064 |
| Numba (1T) | — | 23.069 | — | 0.156 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.101 | 13.274 | 0.897 | 0.547 |
| Parakeet (comprehension) | 4.104 | 13.419 | 0.790 | 0.522 |
| PyTorch (torch.compile) | 0.469 | — | 2.292 | — |
| JAX (jit) | 0.958 | — | 0.692 | — |
| Parakeet (loop, 1T) | — | 307.515 | — | 0.544 |
| NumPy (matmul + add.at) | — | 136.633 | — | 0.132 |
| Numba (parallel) | — | 12.811 | — | 3.432 |
| PyTorch (cdist + scatter) | — | 18.960 | — | 0.044 |
| scikit-learn (KMeans, 1 iter) | — | 56.125 | — | 0.105 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.4/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.824 | — | 0.632 |
| Parakeet (Myers, 1T) | — | 4.750 | — | 0.229 |
| Parakeet (naive DP, multicore) | — | 4.043 | — | 0.268 |
| edlib (C++ Myers) | — | 7.428 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 5.037 | — | 0.005 |
| Numba (parallel) | — | 0.763 | — | 2.423 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.652 | — | 1.619 | — |
| PyTorch (torch.compile float32) | 0.780 | — | 3.111 | — |
| Parakeet (tiled, multicore) | — | 33.357 | — | 1.892 |
| Parakeet (tiled, 1T) | — | 55.631 | — | 0.484 |
| Parakeet (naive loop, 1T) | — | 70.842 | — | 0.272 |
| RDKit (C++ BulkTanimoto) | — | 307.529 | — | 0.307 |
| Numba (parallel) | — | 3.335 | — | 0.853 |
| SciPy (cdist jaccard) | — | 7,708.307 | — | 7.879 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 2.245 | 8.802 | 0.963 | 0.049 |
| Parakeet (par.map, multicore) | — | 1.396 | — | 4.195 |
| Parakeet (comprehension, multicore) | — | 1.210 | — | 3.592 |
| Parakeet (naive loop, 1T) | — | 15.698 | — | 2.200 |
| NumPy (batched SVD) | — | 26.998 | — | 0.028 |
| Biotite (batched f32) | — | 26.684 | — | 0.027 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 24.769 | — | 0.543 | — |
| PyTorch (scatter_add) | 0.888 | — | 0.040 | — |
| Parakeet (scatter, multicore) | — | 21.247 | — | 0.347 |
| Parakeet (scatter, 1T) | — | 24.305 | — | 0.235 |
| Parakeet (naive loop, 1T) | — | 19.440 | — | 0.255 |
| NumPy (6× bincount) | — | 33.398 | — | 0.035 |
| Numba (1T) | — | 7.515 | — | 0.276 |
| Numba (parallel) | — | 71.516 | — | 3.411 |
| PyTorch (scatter) | — | 23.132 | — | 0.021 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.294 | 1.315 | 0.731 | 0.373 |
| Parakeet (par.parfor) | 0.283 | 1.255 | 0.446 | 0.294 |
| Parakeet (NumPy) | 0.488 | 5.845 | 3.183 | 2.563 |
| PyTorch (torch.compile) | 0.095 | — | 2.843 | — |
| JAX (jit) | 0.239 | — | 0.501 | — |
| Parakeet (loop, 1T) | — | 10.647 | — | 0.311 |
| NumPy (broadcast) | — | 34.855 | — | 0.036 |
| Biotite (dihedral) | — | 47.645 | — | 0.045 |
| Numba (parallel) | — | 1.394 | — | 1.122 |
| PyTorch (vectorized) | — | 11.503 | — | 0.033 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.706 | — | 0.516 | — |
| Parakeet (filter_pairs) | 2.071 | — | 0.426 | — |
| PyTorch (cdist + nonzero) | 0.905 | — | 0.047 | — |
| Parakeet (cell list, multicore) | — | 1.915 | — | 1.030 |
| Parakeet (filtered comprehension) | — | 2.384 | — | 0.372 |
| Parakeet (par.filter_pairs) | — | 4.303 | — | 0.328 |
| Parakeet (loop, 1T) | — | 18.260 | — | 0.358 |
| SciPy (cKDTree.query_pairs) | — | 6.341 | — | 0.008 |
| Biotite (CellList) | — | 9.142 | — | 0.016 |
| Numba (parallel O(N^2)) | — | 4.873 | — | 1.776 |
| SciPy (cdist full matrix) | — | 126.947 | — | 0.129 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.159 | 0.361 |
| Parakeet (traceback, multicore) | 1.359 | 0.602 |
| Parakeet (traceback, 1T) | 14.667 | 0.556 |
| Biopython (C PairwiseAligner) | 15.469 | 0.017 |
| Biotite (Cython align_optimal) | 24.395 | 0.026 |
| parasail (C SIMD) | 13.686 | 0.013 |
| Numba (parallel) | 1.451 | 1.522 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.475 | 0.574 |
| Parakeet (c, 1T) | 9.851 | 0.533 |
| minimap2 (mappy, multithreaded) | 97.174 | 0.102 |
| minimap2 (mappy, 1T) | 1,272.644 | 1.466 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 188.760 | 0.739 |
| Parakeet (read comprehension) | 205.592 | 0.798 |
| Parakeet (rolling loop, 1T) | 474.887 | 0.916 |
| Numba (parallel rolling) | 655.510 | 4.866 |
| Biotite (KmerAlphabet) | 7,082.773 | 11.098 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 13.711 | 0.991 |
| Parakeet (k-mer + EM, multicore) | 157.670 | 0.872 |
| Parakeet (rolling EC + EM, 1T) | 93.243 | 0.925 |
| salmon quant (C++ CLI, multithreaded) | 798.966 | 1.042 |
| minimap2 (mappy, multithreaded) + EM | 4,661.029 | 4.653 |
| Numba (parallel EC + EM) | 76.961 | 5.992 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.960 | 2.203 |
| Parakeet (1T) | 32.755 | 0.032 |
| Numba (parallel, 32T) | 8.517 | 15.993 |
| isovar (openvax Python) | 16,064.410 | 17.443 |
| Python (pure reference) | 2,462.590 | 2.470 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.4/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.872 | 0.596 |
| Parakeet (pandas, dense keys) | 3.444 | 0.952 |
| Parakeet (SeriesGroupBy .agg) | 3.534 | 0.681 |
| Parakeet (pandas, dynamic keys) | 52.810 | 0.897 |
| Parakeet (direct pd.DataFrame) | 50.261 | 0.059 |
| pandas (eager) | 22.759 | 0.027 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 52.939 | 0.766 |
| Parakeet (direct pd.DataFrame) | 58.916 | 0.054 |
| pandas (eager) | 21.101 | 0.030 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.518 | 0.985 |
| Parakeet (direct pd.DataFrame) | 18.044 | 0.019 |
| pandas (eager) | 8.106 | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.241 | 0.352 |
| Parakeet (direct pd.DataFrame) | 6.346 | 0.007 |
| pandas (eager) | 4.871 | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.151 | 0.535 |
| Parakeet (direct pd.Series) | 4.282 | 0.004 |
| pandas (eager) | 21.326 | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 26.650 | 0.551 |
| Parakeet (direct pd.Series) | 9.576 | 0.025 |
| pandas (eager) | 26.552 | 0.031 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.764 | 0.441 |
| pandas (eager, object str) | 18.026 | 0.023 |
| Parakeet (direct pd.Series Arrow) | 2.075 | 0.003 |
| pandas (eager, pyarrow str) | 18.251 | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.857 | 0.832 |
| Parakeet (direct pd.Series Float64) | 12.083 | 0.011 |
| pandas (eager) | 27.275 | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.501 | 0.394 |
| Parakeet (direct pd.DataFrame) | 8.771 | 0.010 |
| pandas (eager) | 24.503 | 0.034 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.528 | 0.216 |
| Python class + NumPy (eager) | 1.430 | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.322 | 0.179 |
| Parakeet (Alphabet LUT) | 1.193 | 0.172 |
| Parakeet (loop, 1T) | 2.763 | 0.156 |
| NumPy (broadcast) | 14.518 | 0.018 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.500 | 0.617 |
| Parakeet (comprehension) | 0.469 | 0.409 |
| Parakeet (par.* combinators) | 0.554 | 0.389 |
| Parakeet (par.map) | 0.580 | 0.377 |
| Parakeet (for loop) | 0.491 | 0.383 |
| Numba (parallel) | 0.304 | 1.222 |
| Faiss (IndexFlatL2) | 0.051 | 0.003 |
| SciPy (cKDTree) | 8.161 | 0.010 |
| scikit-learn (brute) | 1.143 | 0.021 |
| PyKeOps | 0.077 | 4.659 |
| PyTorch (cdist) | 0.384 | 0.019 |
| NumPy | 14.860 | 0.018 |
| JAX jit (blocked GEMM) | 0.573 | 0.217 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.175 | 0.445 |
| Parakeet (par.nn helpers) | 1.174 | 0.337 |
| Parakeet (comprehension) | 0.712 | 0.287 |
| Parakeet (par.* combinators) | 1.181 | 0.315 |
| Parakeet (for loop) | 2.856 | 0.313 |
| Numba (parallel) | 0.650 | 1.764 |
| PyKeOps | 0.192 | 4.805 |
| SciPy (cdist) | 1.377 | 0.007 |
| PyTorch (cdist) | 0.672 | 0.006 |
| NumPy | 18.708 | 0.013 |
| JAX jit (blocked GEMM) | 2.713 | 0.105 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.515 | 0.003 |
| Parakeet (comprehension) | 1.429 | 0.002 |
| Parakeet (par.* combinators) | 1.454 | 0.002 |
| Parakeet (par.map) | 1.436 | 0.002 |
| Parakeet (for loop) | 1.372 | 0.001 |
| Numba (parallel) | 4.277 | 0.004 |
| Faiss (IndexFlatL2) | 0.828 | 0.002 |
| SciPy (cKDTree) | 12.496 | 0.021 |
| scikit-learn (brute) | 18.274 | 0.018 |
| PyKeOps | 2.157 | 0.005 |
| PyTorch (cdist) | 1.407 | 0.017 |
| NumPy | 302.460 | 0.308 |
| JAX jit (blocked GEMM) | 4.605 | 0.086 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.333 | 0.005 |
| Parakeet (par.nn helpers) | 4.211 | 0.004 |
| Parakeet (comprehension) | 3.183 | 0.003 |
| Parakeet (par.* combinators) | 4.173 | 0.004 |
| Parakeet (for loop) | 20.518 | 0.017 |
| Numba (parallel) | 5.908 | 0.008 |
| PyKeOps | 4.276 | 0.007 |
| SciPy (cdist) | 85.243 | 0.084 |
| PyTorch (cdist) | 22.259 | 0.024 |
| NumPy | 340.630 | 0.354 |
| JAX jit (blocked GEMM) | 11.085 | 0.112 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.014 | 0.295 |
| Parakeet (par.nn helpers) | 2.097 | 0.316 |
| Parakeet (par.* combinators) | 10.356 | 0.956 |
| PyTorch SDPA | 0.364 | 0.003 |
| NumPy | 6.402 | 0.014 |
| JAX jit (causal SDPA) | 3.352 | 0.101 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.974 | 0.286 |
| Parakeet (par.nn helpers) | 1.982 | 0.293 |
| Parakeet (par.* combinators) | 35.550 | 0.282 |
| PyTorch (cross_entropy) | 0.366 | 0.004 |
| NumPy | 3.506 | 0.005 |
| JAX jit (blocked logsumexp) | 3.263 | 0.172 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.605 | 0.288 |
| Parakeet (comprehension) | 0.571 | 0.284 |
| Parakeet (NumPy broadcast) | 0.598 | 0.277 |
| Parakeet (for loop) | 0.604 | 0.266 |
| Numba (parallel) | 0.614 | 2.398 |
| Numba (serial) | 0.260 | 0.367 |
| PyTorch (scatter_add) | 0.455 | 0.001 |
| NumPy | 0.706 | 0.001 |
| JAX jit (segment sum) | 0.736 | 0.094 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.4 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`5d649b75a0ac`](https://github.com/iskandr/parakeet/commit/5d649b75a0ac5ac68847e37cc37222ca65f0daf5).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-2h1FF861G5o9ZU9mI4D74p) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-7trSiPvO1kwuwKQ0XgEX5D) · [index_networks](https://modal.com/apps/iskandr/main/ap-PaFouBs0bEcFWT9Ro1sEk6) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-SotUoGtzYMONp4NWr5fD9t) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-DQyyuD1FsfrVOce4DENrbL) · [nanogpt](https://modal.com/apps/iskandr/main/ap-lIpaKktn1xZvYGnYuPIx44)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-bpbbU5hCpV4zCkOmHFREON) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-u9kZN5V7acgTqzo9bmZOGR) · [index_networks](https://modal.com/apps/iskandr/main/ap-y0IKK3Rp6LKWV7CbwRFGba) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-KAPCzpi7u5oTcolM0jO1yh) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-sVsZMqcYS8GIWD3J3bttGF) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-n1NSvpzBat3avO9tQn4lFM) · [nanogpt](https://modal.com/apps/iskandr/main/ap-lRm9BWuahnlijmCG0FOgBW)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.4/benchmarks)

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
| Parakeet (planned) | 0.208 | 0.531 | 0.727 | 0.408 |
| Parakeet (source order) | 213.536 | 14.117 | 1.180 | 0.175 |
| JAX jit (factored) | 0.232 | 0.738 | 0.214 | 0.127 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.179 | 0.685 | 0.478 | 0.153 |
| Parakeet (source order) | 0.811 | 0.537 | 0.336 | 0.159 |
| JAX jit (factored) | 0.136 | 0.133 | 0.180 | 0.049 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.166 | 0.441 | 0.486 | 0.212 |
| Parakeet (source order) | 1.038 | 0.726 | 0.409 | 0.187 |
| JAX jit (factored) | 0.141 | 0.520 | 0.123 | 0.066 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.396 | 2.311 | 0.754 | 0.606 |
| JAX jit (sorted segment reductions) | 0.495 | 4.252 | 0.455 | 0.364 |

<!-- end measurements -->
