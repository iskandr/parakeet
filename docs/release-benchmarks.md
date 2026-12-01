# Release benchmarks

<a id="overview"></a>

Parakeet v1.27.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.27.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.506 | 464.045 | 0.881 | 1.224 |
| Parakeet (comprehension) | 30.448 | 490.513 | 0.728 | 0.927 |
| Parakeet (par.* combinators) | 32.790 | 449.223 | 0.711 | 0.901 |
| Parakeet (par.map) | 30.470 | 453.418 | 0.279 | 0.862 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.477 | — | 0.295 | — |
| torch.compile | 18.088 | — | 7.444 | — |
| torch.compile (broadcast) | 75.445 | — | 6.983 | — |
| JAX jit | 131.014 | — | 0.383 | — |
| Faiss (IndexFlatL2) | 18.275 | 831.305 | 0.114 | 1.112 |
| PyKeOps | 42.842 | 1,228.125 | 0.194 | 7.130 |
| Numba (parallel) | — | 1,785.004 | — | 2.926 |
| SciPy (cKDTree) | — | 3,086.342 | — | 3.767 |
| scikit-learn (brute) | — | 10,443.148 | — | 10.552 |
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
| Parakeet (NumPy style) · untiled | 7.866 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.180 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.876 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.194 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.263 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.253 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.257 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.269 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.280 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.514 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.285 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.490 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.665 | 2,004.489 | 2.270 | 2.557 |
| Parakeet (par.nn helpers) | 68.542 | 2,004.033 | 0.400 | 2.294 |
| Parakeet (comprehension) | 68.523 | 1,514.306 | 1.194 | 1.914 |
| Parakeet (par.* combinators) | 68.362 | 1,924.052 | 0.388 | 2.289 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.905 | — | 0.092 | — |
| torch.compile | 34.975 | — | 4.344 | — |
| torch.compile (broadcast) | 92.647 | — | 3.474 | — |
| JAX jit | 148.949 | — | 9.060 | — |
| PyKeOps | 46.611 | 2,474.422 | 0.153 | 7.930 |
| Numba (parallel) | — | 2,460.638 | — | 4.335 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.774 | 3,237.723 | 2.806 | 3.688 |
| Parakeet (par.nn helpers) | 27.674 | 3,027.942 | 0.420 | 3.472 |
| Parakeet (par.* combinators) | 46.430 | 6,015.393 | 3.436 | 7.115 |
| CuPy | 123.218 | — | 6.218 | — |
| PyTorch SDPA | 13.224 | 229.065 | 0.086 | 0.247 |
| torch.compile | 13.200 | — | 0.132 | — |
| JAX jit | 22.649 | — | 4.540 | — |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.892 | 19.655 | 0.560 | 0.323 |
| Parakeet (comprehension) | 13.472 | 17.968 | 0.473 | 0.310 |
| Parakeet (NumPy broadcast) | 13.521 | 18.005 | 0.334 | 0.311 |
| Parakeet (for loop) | 13.496 | 18.178 | 0.383 | 0.303 |
| CuPy | 26.399 | — | 1.085 | — |
| PyTorch (scatter_add) | 26.396 | 78.968 | 0.079 | 0.088 |
| torch.compile | 13.282 | — | 1.040 | — |
| JAX jit | 16.204 | — | 0.190 | — |
| Numba (parallel) | — | 17.132 | — | 2.844 |
| Numba (serial) | — | 42.466 | — | 0.449 |
| NumPy | — | 150.881 | — | 0.150 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 24.133 | 0.874 |
| Parakeet (pure BFS, multicore) | 12.022 | 0.912 |
| Parakeet (BFS->DFS, 1T) | 26.301 | 1.042 |
| Parakeet (BFS->DFS, multicore) | 12.531 | 1.107 |
| scikit-learn (HistGB) | 66.707 | 0.117 |
| LightGBM (1 tree) | 5.305 | 0.034 |
| XGBoost (hist, 1 tree) | 3.778 | 0.014 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.684 | 0.010 |
| Parakeet (pure BFS, multicore) | 6.486 | 0.008 |
| Parakeet (BFS->DFS, 1T) | 10.101 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 6.424 | 0.007 |
| scikit-learn (HistGB) | 55.336 | 0.067 |
| LightGBM (1 tree) | 7.160 | 0.029 |
| XGBoost (hist, 1 tree) | 3.917 | 0.012 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.979 | 13,187.421 | 2.094 | 11.313 |
| Parakeet (par.nn helpers) | 37.962 | 11,967.290 | 0.303 | 11.366 |
| Parakeet (par.* combinators) | Unsupported | 163,169.864 | — | 158.156 |
| CuPy | 75.251 | — | 0.750 | — |
| PyTorch (cross_entropy) | 21.418 | 851.370 | 0.022 | 0.788 |
| torch.compile | 12.751 | — | 2.030 | — |
| JAX jit | 15.393 | — | 5.559 | — |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet functional FP32 | 5.094 | 53.632 | 9.682 | 12.138 |
| Parakeet functional TF32 | 3.104 | — | 7.557 | — |
| Parakeet nn.Module TF32 | 3.867 | — | 9.812 | — |
| PyTorch eager FP32 | 4.666 | 27.521 | 0.486 | 0.171 |
| torch.compile FP32 | 2.067 | 16.582 | 11.355 | 29.134 |
| torch.compile TF32 | 2.068 | — | 3.930 | — |
| torch.compile SDPA TF32 | 2.211 | — | 8.156 | — |
| JAX jit FP32 | 2.324 | 36.977 | 34.051 | 1.984 |
| JAX jit TF32 | 1.953 | — | 11.987 | — |
| Parakeet nn.Module FP32 | — | 52.211 | — | 11.008 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet functional FP32 | 26.642 | 330.428 | 20.001 | 32.087 |
| Parakeet functional TF32 | 9.788 | — | 15.326 | — |
| Parakeet nn.Module TF32 | 10.946 | — | 20.373 | — |
| PyTorch eager FP32 | 11.261 | 325.571 | 0.028 | 0.947 |
| torch.compile FP32 | 8.550 | 209.636 | 13.432 | 23.451 |
| torch.compile TF32 | 4.165 | — | 9.790 | — |
| torch.compile SDPA TF32 | 3.845 | — | 9.638 | — |
| JAX jit FP32 | 11.090 | 569.697 | 45.356 | 1.823 |
| JAX jit TF32 | 5.169 | — | 16.303 | — |
| Parakeet nn.Module FP32 | — | 582.913 | — | 36.409 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet functional FP32 | 106.423 | 1,729.238 | 38.361 | 74.137 |
| Parakeet functional TF32 | 31.156 | — | 32.410 | — |
| Parakeet nn.Module TF32 | 34.174 | — | 41.982 | — |
| PyTorch eager FP32 | 52.893 | 1,359.785 | 0.059 | 2.384 |
| torch.compile FP32 | 44.683 | 893.729 | 19.739 | 33.841 |
| torch.compile TF32 | 14.858 | — | 16.867 | — |
| torch.compile SDPA TF32 | 19.653 | — | 0.028 | — |
| JAX jit FP32 | 43.214 | 1,417.687 | 43.523 | 2.848 |
| JAX jit TF32 | 17.691 | — | 19.686 | — |
| Parakeet nn.Module FP32 | — | 2,107.842 | — | 63.608 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.27.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| Parakeet TF32 PTX | 11.674 | 20.522 |
| Parakeet TF32 NVRTC | 9.238 | 19.674 |
| Parakeet TF32 nvcc | 9.533 | 20.241 |
| PyTorch eager FP32 | 13.113 | 0.504 |
| torch.compile FP32 | 8.657 | 10.718 |
| torch.compile TF32 | 3.898 | 6.133 |
| torch.compile SDPA TF32 | 3.996 | 6.940 |
| JAX jit FP32 | 10.696 | 43.116 |
| JAX jit TF32 | 5.433 | 15.029 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.592 | 1,283.342 | 0.412 | 2.951 |
| Parakeet (2D comprehension) | 24.885 | 1,030.458 | 0.292 | 1.287 |
| PyTorch (CUDA eager) | 305.522 | — | 0.390 | — |
| PyTorch (CUDA torch.compile) | 16.557 | — | 103.287 | — |
| JAX (CUDA jit) | 25.716 | — | 4.751 | — |
| Numba (parallel) | — | 1,026.513 | — | 1.970 |
| PyTorch (shifted stencil) | — | 23,922.221 | — | 18.092 |
| JAX (jit shifted stencil) | — | 3,798.331 | — | 5.112 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 45.877 | 870.288 | 1.755 | 1.462 |
| Parakeet (online parfor, O(N) mem) | 1,167.635 | 1,319.879 | 1.453 | 1.659 |
| PyTorch (CUDA eager) | 47.373 | — | 0.253 | — |
| PyTorch (CUDA torch.compile) | 16.304 | — | 21.393 | — |
| JAX (CUDA jit) | 11.475 | — | 3.925 | — |
| SciPy (cdist + logsumexp) | — | 28,905.532 | — | 29.691 |
| Numba (parallel online) | — | 1,219.469 | — | 3.102 |
| PyTorch (cdist + logsumexp) | — | 2,631.947 | — | 2.642 |
| JAX (jit + logsumexp) | — | 1,698.796 | — | 1.830 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates an ensemble of Lorenz systems with fourth-order Runge–Kutta.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.327 | 634.152 | 0.247 | 0.827 |
| Parakeet (NumPy vectorized) | 455.249 | 14,315.979 | 1.385 | 15.584 |
| PyTorch (CUDA eager) | 860.412 | — | 0.861 | — |
| JAX (CUDA jit) | 34.466 | — | 0.157 | — |
| NumPy (vectorized RK4) | — | 42,358.090 | — | 41.988 |
| Numba (parallel) | — | 641.433 | — | 1.230 |
| PyTorch (vectorized RK4) | — | 12,291.567 | — | 12.429 |
| JAX (jit + fori_loop) | — | 5,431.030 | — | 5.335 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 878.662 | 980.325 | 1.094 | 1.381 |
| Parakeet (par.value_and_grad) | 72.109 | 3,172.731 | 0.683 | 3.807 |
| Parakeet (closed-form grad) | 69.839 | 3,070.034 | 0.694 | 3.642 |
| PyTorch (CUDA autograd) | 35.512 | — | 0.096 | — |
| JAX (CUDA jit + value_and_grad) | 30.486 | — | 0.379 | — |
| NumPy (vectorized GD) | — | 2,653.627 | — | 2.604 |
| Numba (parallel) | — | 1,200.581 | — | 2.669 |
| PyTorch (autograd GD) | — | 7,120.096 | — | 7.283 |
| JAX (jit + value_and_grad) | — | 5,306.505 | — | 5.010 |
| scikit-learn (L-BFGS solver) | — | 622.571 | — | 0.687 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

The CPU suite measures sparse PageRank and independent dynamic-programming problems for DTW and Viterbi decoding.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/diverse_algorithms.py#L422) · Comparators [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/diverse_suite.py#L138)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)

![Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 19.586 | 0.600 |
| Parakeet (comprehension) | 18.852 | 0.307 |
| Parakeet (loop, 1T) | 18.739 | 0.303 |
| SciPy (scipy.sparse CSR) | 56.131 | 0.057 |
| Numba (parallel) | 35.809 | 1.107 |
| PyTorch (sparse CSR mm) | 24.644 | 0.063 |
| JAX (jit segment_sum) | 152.215 | 0.404 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 1.842 | 0.252 |
| Parakeet (loop, 1T) | 28.812 | 0.253 |
| Numba (parallel) | 2.370 | 1.231 |
| NumPy (anti-diagonal batched) | 1,043.463 | 1.063 |
| PyTorch (anti-diagonal batched) | 167.367 | 0.155 |
| JAX (vmap + lax.scan) | 56.266 | 0.405 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 2.863 | 0.288 |
| NumPy (batched vectorized) | 375.954 | 0.377 |
| Numba (parallel) | 3.747 | 1.708 |
| PyTorch (batched vectorized) | 62.305 | 0.078 |
| JAX (jit + lax.scan) | 34.973 | 0.239 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.611 | 16.416 | 0.313 | 2.320 |
| Parakeet (par.map) | 0.517 | — | 0.246 | — |
| Parakeet (comprehension) | 0.624 | 12.236 | 0.241 | 0.224 |
| PyTorch (torch.compile) | 0.116 | — | 3.314 | — |
| PyTorch (eager) | 0.613 | — | 0.070 | — |
| JAX (jit) | 0.215 | — | 0.154 | — |
| Parakeet (par operators) | — | 16.585 | — | 0.233 |
| Parakeet (loop, 1T) | — | 18.307 | — | 0.225 |
| NumPy (broadcast) | — | 161.488 | — | 0.197 |
| Numba (parallel) | — | 3.924 | — | 1.078 |
| Numba (1T) | — | 86.526 | — | 0.349 |
| PyTorch (CPU) | — | 13.399 | — | 0.091 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.179 | — | 0.227 | — |
| Parakeet (comprehension) | 0.176 | 3.678 | 0.238 | 0.203 |
| JAX (jit) | 3.415 | — | 0.096 | — |
| Parakeet (par operators) | — | 3.839 | — | 0.239 |
| Parakeet (loop, 1T) | — | 89.636 | — | 0.270 |
| NumPy (vectorized) | — | 583.513 | — | 0.640 |
| Numba (parallel) | — | 6.971 | — | 0.631 |
| Numba (1T) | — | 84.533 | — | 0.288 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.732 | — | 0.222 | — |
| Parakeet (NumPy) | 1.970 | 6.869 | 1.695 | 0.536 |
| Parakeet (comprehension) | Unsupported | 3.832 | — | 0.264 |
| PyTorch (torch.compile) | 0.432 | — | 1.048 | — |
| JAX (jit) | 0.387 | — | 1.552 | — |
| Parakeet (par operators) | — | 2.764 | — | 0.216 |
| Parakeet (loop, 1T) | — | 59.235 | — | 0.295 |
| NumPy (broadcast) | — | 980.542 | — | 0.987 |
| Numba (parallel) | — | 3.606 | — | 0.562 |
| PyTorch (broadcast) | — | 104.957 | — | 0.088 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.785 | 15.587 | 0.436 | 0.397 |
| Parakeet (par.parfor) | 24.249 | — | 0.285 | — |
| Parakeet (comprehension) | 0.730 | 17.590 | 0.299 | 0.344 |
| PyTorch (torch.compile) | 0.261 | — | 3.146 | — |
| JAX (jit) | 1.695 | — | 0.064 | — |
| Parakeet (par operators) | — | 8.735 | — | 0.296 |
| Parakeet (loop, 1T) | — | 58.125 | — | 0.334 |
| NumPy (slicing) | — | 25.278 | — | 0.038 |
| Numba (parallel) | — | 9.048 | — | 0.525 |
| PyTorch (conv2d) | — | 79.262 | — | 0.086 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.389 | — | 0.238 | — |
| JAX (associative_scan) | 0.680 | — | 1.462 | — |
| Parakeet (parallel scan) | — | 13.104 | — | 0.230 |
| Parakeet (SciPy lfilter) | — | 13.022 | — | 0.238 |
| Parakeet (1T) | — | 30.414 | — | 0.218 |
| SciPy (lfilter) | — | 63.320 | — | 0.068 |
| Numba (1T) | — | 22.705 | — | 0.159 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.297 | 13.170 | 0.715 | 0.692 |
| Parakeet (comprehension) | 3.300 | 13.440 | 0.636 | 0.508 |
| PyTorch (torch.compile) | 0.407 | — | 1.603 | — |
| JAX (jit) | 0.817 | — | 0.394 | — |
| Parakeet (loop, 1T) | — | 305.533 | — | 0.554 |
| NumPy (matmul + add.at) | — | 131.753 | — | 0.132 |
| Numba (parallel) | — | 12.705 | — | 3.103 |
| PyTorch (cdist + scatter) | — | 14.825 | — | 0.047 |
| scikit-learn (KMeans, 1 iter) | — | 55.071 | — | 0.097 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.27.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.815 | — | 0.620 |
| Parakeet (Myers, 1T) | — | 4.481 | — | 0.234 |
| Parakeet (naive DP, multicore) | — | 4.100 | — | 0.262 |
| edlib (C++ Myers) | — | 7.483 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.073 | — | 0.005 |
| Numba (parallel) | — | 0.840 | — | 2.497 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 3.974 | — | 1.349 | — |
| PyTorch (torch.compile float32) | 0.634 | — | 2.292 | — |
| Parakeet (tiled, multicore) | — | 12.463 | — | 1.928 |
| Parakeet (tiled, 1T) | — | 55.654 | — | 0.461 |
| Parakeet (naive loop, 1T) | — | 71.147 | — | 0.270 |
| RDKit (C++ BulkTanimoto) | — | 306.603 | — | 0.303 |
| Numba (parallel) | — | 3.607 | — | 0.850 |
| SciPy (cdist jaccard) | — | 7,759.066 | — | 7.829 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.725 | 8.050 | 0.734 | 0.076 |
| Parakeet (par.map, multicore) | — | 1.547 | — | 4.682 |
| Parakeet (comprehension, multicore) | — | 1.408 | — | 3.894 |
| Parakeet (naive loop, 1T) | — | 16.043 | — | 2.841 |
| NumPy (batched SVD) | — | 27.468 | — | 0.029 |
| Biotite (batched f32) | — | 26.990 | — | 0.027 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 21.917 | — | 0.425 | — |
| PyTorch (scatter_add) | 0.760 | — | 0.030 | — |
| Parakeet (scatter, multicore) | — | 23.864 | — | 0.360 |
| Parakeet (scatter, 1T) | — | 22.808 | — | 0.247 |
| Parakeet (naive loop, 1T) | — | 21.457 | — | 0.259 |
| NumPy (6× bincount) | — | 68.817 | — | 0.100 |
| Numba (1T) | — | 8.506 | — | 0.290 |
| Numba (parallel) | — | 85.687 | — | 3.652 |
| PyTorch (scatter) | — | 30.807 | — | 0.034 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | Unsupported | 1.375 | — | 0.372 |
| Parakeet (par.parfor) | 0.224 | 1.340 | 0.369 | 0.305 |
| Parakeet (NumPy) | 0.393 | 7.862 | 2.702 | 2.294 |
| PyTorch (torch.compile) | 0.079 | — | 1.754 | — |
| JAX (jit) | 0.181 | — | 0.641 | — |
| Parakeet (loop, 1T) | — | 10.488 | — | 0.307 |
| NumPy (broadcast) | — | 33.096 | — | 0.037 |
| Biotite (dihedral) | — | 42.768 | — | 0.043 |
| Numba (parallel) | — | 1.434 | — | 0.986 |
| PyTorch (vectorized) | — | 12.143 | — | 0.026 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.194 | — | 0.413 | — |
| Parakeet (filter_pairs) | 1.652 | — | 0.336 | — |
| PyTorch (cdist + nonzero) | 0.833 | — | 0.036 | — |
| Parakeet (cell list, multicore) | — | 1.769 | — | 0.802 |
| Parakeet (filtered comprehension) | — | 2.458 | — | 0.306 |
| Parakeet (par.filter_pairs) | — | 3.444 | — | 0.290 |
| Parakeet (loop, 1T) | — | 15.255 | — | 0.289 |
| SciPy (cKDTree.query_pairs) | — | 5.589 | — | 0.006 |
| Biotite (CellList) | — | 7.789 | — | 0.008 |
| Numba (parallel O(N^2)) | — | 5.447 | — | 1.472 |
| SciPy (cdist full matrix) | — | 117.748 | — | 0.131 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.271 | 0.361 |
| Parakeet (traceback, multicore) | 1.357 | 0.613 |
| Parakeet (traceback, 1T) | 63.690 | 0.609 |
| Biopython (C PairwiseAligner) | 16.024 | 0.017 |
| Biotite (Cython align_optimal) | 24.462 | 0.033 |
| parasail (C SIMD) | 13.140 | 0.013 |
| Numba (parallel) | 1.326 | 1.646 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.692 | 0.606 |
| Parakeet (c, 1T) | 10.035 | 0.546 |
| minimap2 (mappy, multithreaded) | 100.647 | 0.109 |
| minimap2 (mappy, 1T) | 1,282.438 | 1.472 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 182.921 | 0.629 |
| Parakeet (read comprehension) | 188.791 | 0.725 |
| Parakeet (rolling loop, 1T) | 557.305 | 0.936 |
| Numba (parallel rolling) | 524.017 | 4.246 |
| Biotite (KmerAlphabet) | 6,577.388 | 10.508 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.623 | 0.784 |
| Parakeet (k-mer + EM, multicore) | 142.896 | 0.733 |
| Parakeet (rolling EC + EM, 1T) | 78.536 | 0.743 |
| salmon quant (C++ CLI, multithreaded) | 1,034.975 | 1.037 |
| minimap2 (mappy, multithreaded) + EM | 3,824.879 | 4.025 |
| Numba (parallel EC + EM) | 73.273 | 4.858 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.720 | 1.749 |
| Parakeet (1T) | 24.905 | 0.028 |
| Numba (parallel, 32T) | 12.683 | 13.259 |
| isovar (openvax Python) | 15,641.841 | 15.591 |
| Python (pure reference) | 2,444.796 | 2.448 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.27.0/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.827 | 0.568 |
| Parakeet (pandas, dense keys) | 3.354 | 0.958 |
| Parakeet (SeriesGroupBy .agg) | 3.361 | 0.668 |
| Parakeet (pandas, dynamic keys) | 32.861 | 0.884 |
| Parakeet (direct pd.DataFrame) | 57.319 | 0.053 |
| pandas (eager) | 22.418 | 0.030 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 51.761 | 0.781 |
| Parakeet (direct pd.DataFrame) | 73.357 | 0.049 |
| pandas (eager) | 20.853 | 0.029 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.505 | 0.933 |
| Parakeet (direct pd.DataFrame) | 18.398 | 0.017 |
| pandas (eager) | 8.244 | 0.014 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.321 | 0.354 |
| Parakeet (direct pd.DataFrame) | 6.582 | 0.008 |
| pandas (eager) | 4.926 | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.233 | 0.540 |
| Parakeet (direct pd.Series) | 4.343 | 0.004 |
| pandas (eager) | 21.288 | 0.035 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 22.900 | 0.551 |
| Parakeet (direct pd.Series) | 9.318 | 0.022 |
| pandas (eager) | 26.387 | 0.033 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.637 | 0.436 |
| pandas (eager, object str) | 18.059 | 0.022 |
| Parakeet (direct pd.Series Arrow) | 2.149 | 0.002 |
| pandas (eager, pyarrow str) | 18.251 | 0.026 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.412 | 0.742 |
| Parakeet (direct pd.Series Float64) | 11.720 | 0.012 |
| pandas (eager) | 27.188 | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.257 | 0.405 |
| Parakeet (direct pd.DataFrame) | 8.119 | 0.009 |
| pandas (eager) | 24.228 | 0.028 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.388 | 0.221 |
| Python class + NumPy (eager) | 1.528 | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.254 | 0.186 |
| Parakeet (Alphabet LUT) | 1.075 | 0.182 |
| Parakeet (loop, 1T) | 2.764 | 0.156 |
| NumPy (broadcast) | 13.572 | 0.017 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.582 | 0.680 |
| Parakeet (comprehension) | 0.599 | 0.437 |
| Parakeet (par.* combinators) | 0.608 | 0.401 |
| Parakeet (par.map) | 0.668 | 0.407 |
| Parakeet (for loop) | 0.537 | 0.411 |
| Numba (parallel) | 0.319 | 1.164 |
| Faiss (IndexFlatL2) | 0.066 | 0.006 |
| SciPy (cKDTree) | 9.222 | 0.010 |
| scikit-learn (brute) | 1.177 | 0.024 |
| PyKeOps | 0.086 | 6.459 |
| PyTorch (cdist) | 0.424 | 0.019 |
| NumPy | 16.350 | 0.018 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.298 | 0.477 |
| Parakeet (par.nn helpers) | 1.235 | 0.326 |
| Parakeet (comprehension) | 0.917 | 0.292 |
| Parakeet (par.* combinators) | 1.289 | 0.330 |
| Parakeet (for loop) | 3.109 | 0.335 |
| Numba (parallel) | 0.700 | 1.903 |
| PyKeOps | 0.226 | 5.194 |
| SciPy (cdist) | 1.602 | 0.009 |
| PyTorch (cdist) | 0.774 | 0.008 |
| NumPy | 17.525 | 0.017 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.640 | 0.002 |
| Parakeet (comprehension) | 1.763 | 0.002 |
| Parakeet (par.* combinators) | 1.682 | 0.002 |
| Parakeet (par.map) | 1.805 | 0.002 |
| Parakeet (for loop) | 1.599 | 0.002 |
| Numba (parallel) | 5.101 | 0.005 |
| Faiss (IndexFlatL2) | 0.979 | 0.002 |
| SciPy (cKDTree) | 14.507 | 0.023 |
| scikit-learn (brute) | 19.000 | 0.023 |
| PyKeOps | 2.321 | 0.005 |
| PyTorch (cdist) | 1.642 | 0.021 |
| NumPy | 356.770 | 0.342 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.960 | 0.005 |
| Parakeet (par.nn helpers) | 4.582 | 0.005 |
| Parakeet (comprehension) | 3.570 | 0.004 |
| Parakeet (par.* combinators) | 4.614 | 0.005 |
| Parakeet (for loop) | 23.212 | 0.018 |
| Numba (parallel) | 5.902 | 0.008 |
| PyKeOps | 4.762 | 0.008 |
| SciPy (cdist) | 100.195 | 0.096 |
| PyTorch (cdist) | 36.245 | 0.130 |
| NumPy | 367.273 | 0.393 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.762 | 0.339 |
| Parakeet (par.nn helpers) | 2.141 | 0.352 |
| Parakeet (par.* combinators) | 11.554 | 0.998 |
| PyTorch SDPA | 0.396 | 0.006 |
| NumPy | 7.342 | 0.024 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.369 | 0.324 |
| Parakeet (par.nn helpers) | 2.329 | 0.316 |
| Parakeet (par.* combinators) | 45.780 | 0.312 |
| PyTorch (cross_entropy) | 0.514 | 0.004 |
| NumPy | 4.002 | 0.013 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.683 | 0.294 |
| Parakeet (comprehension) | 0.690 | 0.301 |
| Parakeet (NumPy broadcast) | 0.691 | 0.300 |
| Parakeet (for loop) | 0.729 | 0.287 |
| Numba (parallel) | 0.682 | 2.681 |
| Numba (serial) | 0.318 | 0.381 |
| PyTorch (scatter_add) | 0.488 | 0.001 |
| NumPy | 0.775 | 0.001 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the release commit. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. The A100 scientific and bio runs used a benchmark-only update that records unsuccessful rows and compares directed CSR contact edges with the upper-triangle reference. [Validation change](https://github.com/iskandr/parakeet/commit/d87648d6aa3258b162c92a9aff484b4abe56f3fc). A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`f151197d39da`](https://github.com/iskandr/parakeet/commit/f151197d39da52bdecb61d3597bb0f4b8cca4be5).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-uNbjXpCeWh8s8eFnrIVY5p) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-yP9h6gSjtykaTxeLAlI7HA) · [diverse](https://modal.com/apps/iskandr/main/ap-OjJq8ACf4mrwuzW6DgINet) · [nanogpt](https://modal.com/apps/iskandr/main/ap-I600dPh22q7neK7rUIbYYL) · [scientific, bio](https://modal.com/apps/iskandr/main/ap-Ru3qxK1L7oQqfIyfO95rpD)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-8etB0VzR2u3nJV9fXo0SNa) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-QUF9VQLNVdbi9rhuFPX2jd) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-htK0puJteOuuOSKrG3j8ZL) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-VcTmf2YKDRHvEMIG6iBt4h) · [nanogpt](https://modal.com/apps/iskandr/main/ap-dhnSnYFYfZgqKIs8N2YlaG)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.27.0/benchmarks)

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

<!-- measurements index_networks -->

<!-- end measurements -->
