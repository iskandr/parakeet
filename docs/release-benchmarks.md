# Release benchmarks

<a id="overview"></a>

Parakeet v1.27.1 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.27.1) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.364 | 447.400 | 0.745 | 1.044 |
| Parakeet (comprehension) | 30.197 | 452.388 | 0.551 | 0.849 |
| Parakeet (par.* combinators) | 32.507 | 452.964 | 0.575 | 0.793 |
| Parakeet (par.map) | 30.268 | 448.194 | 0.250 | 0.743 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.348 | — | 0.208 | — |
| torch.compile | 17.309 | — | 4.641 | — |
| torch.compile (broadcast) | 73.636 | — | 6.687 | — |
| JAX jit | 130.750 | — | 0.349 | — |
| JAX jit (blocked GEMM) | 26.876 | 936.421 | 1.926 | 1.208 |
| Faiss (IndexFlatL2) | 18.373 | 90.404 | 0.092 | 0.101 |
| PyKeOps | 42.930 | 1,096.447 | 0.156 | 5.009 |
| Numba (parallel) | — | 1,267.932 | — | 2.156 |
| SciPy (cKDTree) | — | 2,468.886 | — | 2.741 |
| scikit-learn (brute) | — | 7,714.416 | — | 7.611 |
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
| Parakeet (NumPy style) · untiled | 7.886 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.132 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.898 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.144 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.282 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.187 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.294 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.196 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.810 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.417 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.812 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.424 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.137 | 2,354.860 | 1.828 | 2.808 |
| Parakeet (par.nn helpers) | 68.178 | 2,474.928 | 0.320 | 2.602 |
| Parakeet (comprehension) | 67.842 | 1,526.893 | 0.978 | 1.759 |
| Parakeet (par.* combinators) | 68.161 | 2,532.172 | 0.321 | 2.831 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.722 | — | 0.089 | — |
| torch.compile | 34.360 | — | 3.417 | — |
| torch.compile (broadcast) | 90.912 | — | 2.760 | — |
| JAX jit | 148.634 | — | 8.556 | — |
| JAX jit (blocked GEMM) | 49.350 | 3,496.194 | 1.631 | 4.335 |
| PyKeOps | 46.746 | 2,111.396 | 0.134 | 6.485 |
| Numba (parallel) | — | 2,213.777 | — | 3.983 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.742 | 2,870.414 | 2.215 | 3.258 |
| Parakeet (par.nn helpers) | 27.680 | 2,849.117 | 0.331 | 3.247 |
| Parakeet (par.* combinators) | 46.387 | 5,238.080 | 2.736 | 6.313 |
| CuPy | 122.956 | — | 4.189 | — |
| PyTorch SDPA | 12.503 | 136.312 | 0.054 | 0.250 |
| torch.compile | 12.497 | — | 0.102 | — |
| JAX jit | 22.547 | — | 3.745 | — |
| JAX jit (causal SDPA) | 22.528 | 1,374.865 | 0.560 | 1.713 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.404 | 2.776 | 0.395 | 0.259 |
| Parakeet (comprehension) | 13.410 | 2.863 | 0.345 | 0.230 |
| Parakeet (NumPy broadcast) | 13.406 | 2.970 | 0.254 | 0.234 |
| Parakeet (for loop) | 13.406 | 2.862 | 0.291 | 0.211 |
| CuPy | 26.339 | — | 0.757 | — |
| PyTorch (scatter_add) | 26.332 | 68.272 | 0.067 | 0.065 |
| torch.compile | 13.194 | — | 0.761 | — |
| JAX jit | 16.175 | — | 0.150 | — |
| JAX jit (segment sum) | 25.301 | 56.024 | 0.136 | 0.122 |
| Numba (parallel) | — | 6.192 | — | 1.745 |
| Numba (serial) | — | 35.088 | — | 0.313 |
| NumPy | — | 91.695 | — | 0.094 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 20.998 | 0.777 |
| Parakeet (pure BFS, multicore) | 11.104 | 0.802 |
| Parakeet (BFS->DFS, 1T) | 23.421 | 0.893 |
| Parakeet (BFS->DFS, multicore) | 11.478 | 0.945 |
| scikit-learn (HistGB) | 63.017 | 0.104 |
| LightGBM (1 tree) | 4.719 | 0.035 |
| XGBoost (hist, 1 tree) | 3.172 | 0.013 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.874 | 0.011 |
| Parakeet (pure BFS, multicore) | 6.323 | 0.007 |
| Parakeet (BFS->DFS, 1T) | 10.286 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 6.036 | 0.006 |
| scikit-learn (HistGB) | 52.953 | 0.067 |
| LightGBM (1 tree) | 7.047 | 0.033 |
| XGBoost (hist, 1 tree) | 3.669 | 0.012 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.548 | 3,469.592 | 1.256 | 3.486 |
| Parakeet (par.nn helpers) | 37.552 | 3,337.896 | 0.226 | 3.284 |
| Parakeet (par.* combinators) | Unsupported | 84,954.427 | — | 80.588 |
| CuPy | 74.886 | — | 0.535 | — |
| PyTorch (cross_entropy) | 21.469 | 662.225 | 0.022 | 0.751 |
| torch.compile | 11.684 | — | 1.483 | — |
| JAX jit | 15.419 | — | 4.904 | — |
| JAX jit (blocked logsumexp) | 21.353 | 963.386 | 1.231 | 1.197 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet functional FP32 | 5.122 | 33.261 | 11.749 | 9.844 |
| Parakeet functional TF32 | 3.510 | — | 9.703 | — |
| Parakeet nn.Module TF32 | 4.321 | — | 11.701 | — |
| PyTorch eager FP32 | 7.697 | 36.400 | 0.634 | 0.142 |
| torch.compile FP32 | 2.499 | 11.965 | 13.677 | 20.511 |
| torch.compile TF32 | 2.639 | — | 5.137 | — |
| torch.compile SDPA TF32 | 2.699 | — | 8.789 | — |
| JAX jit FP32 | 2.522 | 26.982 | 38.521 | 1.635 |
| JAX jit TF32 | 2.242 | — | 13.109 | — |
| Parakeet nn.Module FP32 | — | 47.276 | — | 8.855 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet functional FP32 | 24.882 | 297.350 | 27.687 | 25.510 |
| Parakeet functional TF32 | 10.155 | — | 21.662 | — |
| Parakeet nn.Module TF32 | 11.622 | — | 26.193 | — |
| PyTorch eager FP32 | 14.614 | 162.430 | 0.074 | 0.446 |
| torch.compile FP32 | 8.467 | 128.868 | 15.618 | 16.111 |
| torch.compile TF32 | 4.273 | — | 12.474 | — |
| torch.compile SDPA TF32 | 4.395 | — | 12.515 | — |
| JAX jit FP32 | 12.675 | 242.413 | 50.813 | 1.226 |
| JAX jit TF32 | 6.111 | — | 17.016 | — |
| Parakeet nn.Module FP32 | — | 327.418 | — | 24.315 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet functional FP32 | 108.273 | 1,483.629 | 54.148 | 49.361 |
| Parakeet functional TF32 | 30.954 | — | 45.303 | — |
| Parakeet nn.Module TF32 | 35.481 | — | 53.653 | — |
| PyTorch eager FP32 | 53.440 | 811.799 | 0.066 | 1.639 |
| torch.compile FP32 | 44.946 | 549.430 | 26.205 | 24.874 |
| torch.compile TF32 | 15.482 | — | 21.395 | — |
| torch.compile SDPA TF32 | 20.168 | — | 0.043 | — |
| JAX jit FP32 | 47.543 | 981.466 | 47.332 | 2.156 |
| JAX jit TF32 | 17.464 | — | 20.275 | — |
| Parakeet nn.Module FP32 | — | 1,357.750 | — | 46.622 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.27.1/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| Parakeet TF32 PTX | 10.192 | 22.411 |
| Parakeet TF32 NVRTC | 8.179 | 21.529 |
| Parakeet TF32 nvcc | 8.472 | 21.822 |
| PyTorch eager FP32 | 11.556 | 0.488 |
| torch.compile FP32 | 8.286 | 11.981 |
| torch.compile TF32 | 3.843 | 6.922 |
| torch.compile SDPA TF32 | 3.853 | 7.387 |
| JAX jit FP32 | 9.338 | 50.363 |
| JAX jit TF32 | 4.566 | 16.390 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.704 | 1,230.947 | 0.416 | 2.916 |
| Parakeet (2D comprehension) | 24.863 | 983.826 | 0.289 | 1.212 |
| PyTorch (CUDA eager) | 305.554 | — | 0.379 | — |
| PyTorch (CUDA torch.compile) | 16.674 | — | 100.979 | — |
| JAX (CUDA jit) | 25.669 | — | 4.461 | — |
| Numba (parallel) | — | 975.767 | — | 1.815 |
| PyTorch (shifted stencil) | — | 15,521.138 | — | 14.539 |
| JAX (jit shifted stencil) | — | 2,171.067 | — | 3.145 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 44.730 | 750.500 | 1.661 | 1.222 |
| Parakeet (online parfor, O(N) mem) | 1,167.598 | 1,167.902 | 1.448 | 1.417 |
| PyTorch (CUDA eager) | 47.373 | — | 0.261 | — |
| PyTorch (CUDA torch.compile) | 16.568 | — | 21.258 | — |
| JAX (CUDA jit) | 11.544 | — | 3.770 | — |
| SciPy (cdist + logsumexp) | — | 21,861.482 | — | 22.281 |
| Numba (parallel online) | — | 1,170.079 | — | 2.919 |
| PyTorch (cdist + logsumexp) | — | 2,930.837 | — | 2.999 |
| JAX (jit + logsumexp) | — | 1,162.978 | — | 1.340 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates an ensemble of Lorenz systems with fourth-order Runge–Kutta.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.406 | 601.169 | 0.252 | 0.792 |
| Parakeet (NumPy vectorized) | 455.485 | 11,527.266 | 1.395 | 11.971 |
| PyTorch (CUDA eager) | 860.221 | — | 0.860 | — |
| JAX (CUDA jit) | 34.456 | — | 0.155 | — |
| NumPy (vectorized RK4) | — | 41,745.708 | — | 42.136 |
| Numba (parallel) | — | 585.851 | — | 1.136 |
| PyTorch (vectorized RK4) | — | 9,904.326 | — | 10.009 |
| JAX (jit + fori_loop) | — | 5,189.071 | — | 5.661 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 878.355 | 799.232 | 1.088 | 1.017 |
| Parakeet (par.value_and_grad) | 72.039 | 2,391.689 | 0.683 | 2.754 |
| Parakeet (closed-form grad) | 69.764 | 2,245.931 | 0.694 | 2.599 |
| PyTorch (CUDA autograd) | 35.539 | — | 0.132 | — |
| JAX (CUDA jit + value_and_grad) | 30.435 | — | 0.375 | — |
| NumPy (vectorized GD) | — | 2,498.734 | — | 2.390 |
| Numba (parallel) | — | 869.756 | — | 2.289 |
| PyTorch (autograd GD) | — | 5,209.357 | — | 4.449 |
| JAX (jit + value_and_grad) | — | 4,205.417 | — | 4.357 |
| scikit-learn (L-BFGS solver) | — | 636.443 | — | 0.561 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

The CPU suite measures sparse PageRank and independent dynamic-programming problems for DTW and Viterbi decoding.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/diverse_algorithms.py#L422) · Comparators [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/diverse_suite.py#L138)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)

![Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 25.228 | 0.591 |
| Parakeet (comprehension) | 24.003 | 0.302 |
| Parakeet (loop, 1T) | 27.293 | 0.302 |
| SciPy (scipy.sparse CSR) | 56.544 | 0.060 |
| Numba (parallel) | 39.247 | 1.150 |
| PyTorch (sparse CSR mm) | 24.257 | 0.053 |
| JAX (jit segment_sum) | 200.067 | 0.417 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 2.016 | 0.229 |
| Parakeet (loop, 1T) | 26.876 | 0.228 |
| Numba (parallel) | 2.416 | 1.124 |
| NumPy (anti-diagonal batched) | 1,000.844 | 0.991 |
| PyTorch (anti-diagonal batched) | 170.402 | 0.163 |
| JAX (vmap + lax.scan) | 63.773 | 0.385 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 2.838 | 0.272 |
| NumPy (batched vectorized) | 359.540 | 0.365 |
| Numba (parallel) | 4.423 | 1.475 |
| PyTorch (batched vectorized) | 85.471 | 0.070 |
| JAX (jit + lax.scan) | 36.687 | 0.223 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.244 | 7.420 | 0.307 | 2.297 |
| Parakeet (par.map) | 0.244 | — | 0.244 | — |
| Parakeet (comprehension) | 0.248 | 6.856 | 0.233 | 0.220 |
| PyTorch (torch.compile) | 0.114 | — | 2.603 | — |
| PyTorch (eager) | 0.615 | — | 0.048 | — |
| JAX (jit) | 0.246 | — | 0.146 | — |
| Parakeet (par operators) | — | 6.515 | — | 0.225 |
| Parakeet (loop, 1T) | — | 7.063 | — | 0.225 |
| NumPy (broadcast) | — | 156.997 | — | 0.176 |
| Numba (parallel) | — | 3.780 | — | 0.993 |
| Numba (1T) | — | 83.280 | — | 0.362 |
| PyTorch (CPU) | — | 18.793 | — | 0.100 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.180 | — | 0.219 | — |
| Parakeet (comprehension) | 0.179 | 3.764 | 0.232 | 0.217 |
| JAX (jit) | 3.390 | — | 0.100 | — |
| Parakeet (par operators) | — | 3.858 | — | 0.228 |
| Parakeet (loop, 1T) | — | 89.609 | — | 0.286 |
| NumPy (vectorized) | — | 530.130 | — | 0.602 |
| Numba (parallel) | — | 6.925 | — | 0.676 |
| Numba (1T) | — | 84.124 | — | 0.304 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.728 | — | 0.220 | — |
| Parakeet (NumPy) | 1.971 | 6.568 | 1.682 | 0.534 |
| Parakeet (comprehension) | Unsupported | 3.551 | — | 0.247 |
| PyTorch (torch.compile) | 0.433 | — | 1.026 | — |
| JAX (jit) | 0.382 | — | 1.511 | — |
| Parakeet (par operators) | — | 2.641 | — | 0.229 |
| Parakeet (loop, 1T) | — | 58.324 | — | 0.297 |
| NumPy (broadcast) | — | 928.782 | — | 0.955 |
| Numba (parallel) | — | 3.808 | — | 0.478 |
| PyTorch (broadcast) | — | 99.017 | — | 0.081 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.786 | 14.587 | 0.431 | 0.392 |
| Parakeet (par.parfor) | 24.215 | — | 0.278 | — |
| Parakeet (comprehension) | 0.732 | 16.021 | 0.290 | 0.330 |
| PyTorch (torch.compile) | 0.240 | — | 3.056 | — |
| JAX (jit) | 1.665 | — | 0.057 | — |
| Parakeet (par operators) | — | 8.589 | — | 0.288 |
| Parakeet (loop, 1T) | — | 52.811 | — | 0.331 |
| NumPy (slicing) | — | 24.923 | — | 0.028 |
| Numba (parallel) | — | 8.129 | — | 0.511 |
| PyTorch (conv2d) | — | 44.287 | — | 0.093 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.383 | — | 0.236 | — |
| JAX (associative_scan) | 0.711 | — | 1.434 | — |
| Parakeet (parallel scan) | — | 14.682 | — | 0.221 |
| Parakeet (SciPy lfilter) | — | 12.038 | — | 0.219 |
| Parakeet (1T) | — | 25.975 | — | 0.205 |
| SciPy (lfilter) | — | 54.607 | — | 0.058 |
| Numba (1T) | — | 19.922 | — | 0.141 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.346 | 12.671 | 0.709 | 0.731 |
| Parakeet (comprehension) | 3.353 | 13.243 | 0.626 | 0.514 |
| PyTorch (torch.compile) | 0.417 | — | 1.565 | — |
| JAX (jit) | 0.818 | — | 0.387 | — |
| Parakeet (loop, 1T) | — | 304.725 | — | 0.533 |
| NumPy (matmul + add.at) | — | 129.786 | — | 0.130 |
| Numba (parallel) | — | 12.997 | — | 2.861 |
| PyTorch (cdist + scatter) | — | 18.136 | — | 0.046 |
| scikit-learn (KMeans, 1 iter) | — | 54.170 | — | 0.097 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.27.1/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.884 | — | 0.564 |
| Parakeet (Myers, 1T) | — | 4.205 | — | 0.181 |
| Parakeet (naive DP, multicore) | — | 3.544 | — | 0.215 |
| edlib (C++ Myers) | — | 5.771 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.453 | — | 0.004 |
| Numba (parallel) | — | 0.801 | — | 2.031 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.002 | — | 1.304 | — |
| PyTorch (torch.compile float32) | 0.630 | — | 2.236 | — |
| Parakeet (tiled, multicore) | — | 31.361 | — | 1.646 |
| Parakeet (tiled, 1T) | — | 22.439 | — | 0.515 |
| Parakeet (naive loop, 1T) | — | 59.461 | — | 0.227 |
| RDKit (C++ BulkTanimoto) | — | 268.197 | — | 0.263 |
| Numba (parallel) | — | 2.183 | — | 0.716 |
| SciPy (cdist jaccard) | — | 7,621.362 | — | 7.800 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.656 | 8.800 | 0.716 | 0.090 |
| Parakeet (par.map, multicore) | — | 1.313 | — | 3.974 |
| Parakeet (comprehension, multicore) | — | 1.142 | — | 3.565 |
| Parakeet (naive loop, 1T) | — | 11.308 | — | 2.126 |
| NumPy (batched SVD) | — | 23.430 | — | 0.024 |
| Biotite (batched f32) | — | 22.776 | — | 0.029 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 21.765 | — | 0.420 | — |
| PyTorch (scatter_add) | 0.760 | — | 0.028 | — |
| Parakeet (scatter, multicore) | — | 13.526 | — | 0.347 |
| Parakeet (scatter, 1T) | — | 13.727 | — | 0.192 |
| Parakeet (naive loop, 1T) | — | 19.187 | — | 0.214 |
| NumPy (6× bincount) | — | 28.878 | — | 0.029 |
| Numba (1T) | — | 9.563 | — | 0.255 |
| Numba (parallel) | — | 62.985 | — | 2.354 |
| PyTorch (scatter) | — | 11.950 | — | 0.024 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | Unsupported | 1.231 | — | 0.309 |
| Parakeet (par.parfor) | 0.223 | 1.214 | 0.367 | 0.255 |
| Parakeet (NumPy) | 0.396 | 5.096 | 2.546 | 2.459 |
| PyTorch (torch.compile) | 0.076 | — | 1.720 | — |
| JAX (jit) | 0.196 | — | 0.617 | — |
| Parakeet (loop, 1T) | — | 9.415 | — | 0.239 |
| NumPy (broadcast) | — | 23.890 | — | 0.024 |
| Biotite (dihedral) | — | 29.969 | — | 0.030 |
| Numba (parallel) | — | 1.334 | — | 0.845 |
| PyTorch (vectorized) | — | 9.740 | — | 0.018 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.200 | — | 0.411 | — |
| Parakeet (filter_pairs) | 1.646 | — | 0.333 | — |
| PyTorch (cdist + nonzero) | 0.824 | — | 0.034 | — |
| Parakeet (cell list, multicore) | — | 1.442 | — | 0.651 |
| Parakeet (filtered comprehension) | — | 1.813 | — | 0.280 |
| Parakeet (par.filter_pairs) | — | 2.198 | — | 0.230 |
| Parakeet (loop, 1T) | — | 13.007 | — | 0.223 |
| SciPy (cKDTree.query_pairs) | — | 4.839 | — | 0.005 |
| Biotite (CellList) | — | 6.311 | — | 0.007 |
| Numba (parallel O(N^2)) | — | 4.207 | — | 1.198 |
| SciPy (cdist full matrix) | — | 89.149 | — | 0.081 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 0.997 | 0.313 |
| Parakeet (traceback, multicore) | 1.210 | 0.516 |
| Parakeet (traceback, 1T) | 11.477 | 0.424 |
| Biopython (C PairwiseAligner) | 15.168 | 0.016 |
| Biotite (Cython align_optimal) | 21.057 | 0.022 |
| parasail (C SIMD) | 9.107 | 0.009 |
| Numba (parallel) | 1.253 | 1.609 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.497 | 0.556 |
| Parakeet (c, 1T) | 9.689 | 0.477 |
| minimap2 (mappy, multithreaded) | 94.436 | 0.093 |
| minimap2 (mappy, 1T) | 1,135.997 | 1.416 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 146.854 | 0.512 |
| Parakeet (read comprehension) | 133.036 | 0.560 |
| Parakeet (rolling loop, 1T) | 199.432 | 0.535 |
| Numba (parallel rolling) | 497.912 | 3.663 |
| Biotite (KmerAlphabet) | 7,652.439 | 11.511 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.855 | 0.752 |
| Parakeet (k-mer + EM, multicore) | 135.653 | 0.575 |
| Parakeet (rolling EC + EM, 1T) | 76.953 | 0.565 |
| salmon quant (C++ CLI, multithreaded) | 1,008.030 | 0.988 |
| minimap2 (mappy, multithreaded) + EM | 2,707.607 | 3.033 |
| Numba (parallel EC + EM) | 75.291 | 3.828 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.343 | 1.407 |
| Parakeet (1T) | 24.321 | 0.030 |
| Numba (parallel, 32T) | 12.559 | 11.235 |
| isovar (openvax Python) | 11,485.509 | 11.709 |
| Python (pure reference) | 1,847.926 | 1.855 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.27.1/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.732 | 0.543 |
| Parakeet (pandas, dense keys) | 3.227 | 0.827 |
| Parakeet (SeriesGroupBy .agg) | 3.358 | 0.633 |
| Parakeet (pandas, dynamic keys) | 45.421 | 0.812 |
| Parakeet (direct pd.DataFrame) | 39.827 | 0.059 |
| pandas (eager) | 12.283 | 0.018 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 46.145 | 0.676 |
| Parakeet (direct pd.DataFrame) | 56.756 | 0.039 |
| pandas (eager) | 13.445 | 0.022 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.086 | 0.795 |
| Parakeet (direct pd.DataFrame) | 16.698 | 0.018 |
| pandas (eager) | 8.090 | 0.011 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.203 | 0.322 |
| Parakeet (direct pd.DataFrame) | 6.053 | 0.006 |
| pandas (eager) | 4.811 | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.586 | 0.475 |
| Parakeet (direct pd.Series) | 12.553 | 0.012 |
| pandas (eager) | 27.279 | 0.034 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 21.845 | 0.480 |
| Parakeet (direct pd.Series) | 22.174 | 0.023 |
| pandas (eager) | 29.160 | 0.047 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.603 | 0.408 |
| pandas (eager, object str) | 16.544 | 0.023 |
| Parakeet (direct pd.Series Arrow) | 1.715 | 0.003 |
| pandas (eager, pyarrow str) | 16.523 | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.297 | 0.585 |
| Parakeet (direct pd.Series Float64) | 11.125 | 0.016 |
| pandas (eager) | 23.697 | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.182 | 0.360 |
| Parakeet (direct pd.DataFrame) | 7.807 | 0.008 |
| pandas (eager) | 23.220 | 0.030 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.470 | 0.199 |
| Python class + NumPy (eager) | 1.299 | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.241 | 0.160 |
| Parakeet (Alphabet LUT) | 0.973 | 0.169 |
| Parakeet (loop, 1T) | 2.365 | 0.140 |
| NumPy (broadcast) | 12.063 | 0.013 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.429 | 0.515 |
| Parakeet (comprehension) | 0.485 | 0.294 |
| Parakeet (par.* combinators) | 0.476 | 0.297 |
| Parakeet (par.map) | 0.484 | 0.313 |
| Parakeet (for loop) | 0.440 | 0.298 |
| Numba (parallel) | 0.263 | 0.860 |
| Faiss (IndexFlatL2) | 0.060 | 0.004 |
| SciPy (cKDTree) | 6.315 | 0.007 |
| scikit-learn (brute) | 0.806 | 0.016 |
| PyKeOps | 0.048 | 3.701 |
| PyTorch (cdist) | 0.317 | 0.017 |
| NumPy | 10.793 | 0.014 |
| JAX jit (blocked GEMM) | 1.294 | 0.166 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.046 | 0.347 |
| Parakeet (par.nn helpers) | 1.041 | 0.247 |
| Parakeet (comprehension) | 0.666 | 0.231 |
| Parakeet (par.* combinators) | 1.040 | 0.249 |
| Parakeet (for loop) | 2.672 | 0.259 |
| Numba (parallel) | 0.572 | 1.187 |
| PyKeOps | 0.136 | 3.571 |
| SciPy (cdist) | 1.005 | 0.006 |
| PyTorch (cdist) | 0.543 | 0.002 |
| NumPy | 11.628 | 0.009 |
| JAX jit (blocked GEMM) | 2.428 | 0.085 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.337 | 0.002 |
| Parakeet (comprehension) | 1.281 | 0.001 |
| Parakeet (par.* combinators) | 1.301 | 0.001 |
| Parakeet (par.map) | 1.288 | 0.001 |
| Parakeet (for loop) | 1.288 | 0.001 |
| Numba (parallel) | 4.081 | 0.003 |
| Faiss (IndexFlatL2) | 0.507 | 0.001 |
| SciPy (cKDTree) | 10.473 | 0.016 |
| scikit-learn (brute) | 13.661 | 0.014 |
| PyKeOps | 1.716 | 0.005 |
| PyTorch (cdist) | 1.132 | 0.015 |
| NumPy | 233.167 | 0.233 |
| JAX jit (blocked GEMM) | 5.702 | 0.070 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.238 | 0.005 |
| Parakeet (par.nn helpers) | 4.228 | 0.004 |
| Parakeet (comprehension) | 3.092 | 0.003 |
| Parakeet (par.* combinators) | 4.223 | 0.004 |
| Parakeet (for loop) | 18.404 | 0.014 |
| Numba (parallel) | 5.337 | 0.006 |
| PyKeOps | 3.390 | 0.006 |
| SciPy (cdist) | 59.757 | 0.056 |
| PyTorch (cdist) | 14.032 | 0.044 |
| NumPy | 250.406 | 0.265 |
| JAX jit (blocked GEMM) | 9.009 | 0.081 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.817 | 0.242 |
| Parakeet (par.nn helpers) | 1.809 | 0.242 |
| Parakeet (par.* combinators) | 9.513 | 0.805 |
| PyTorch SDPA | 0.277 | 0.003 |
| NumPy | 4.978 | 0.006 |
| JAX jit (causal SDPA) | 2.445 | 0.086 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.737 | 0.234 |
| Parakeet (par.nn helpers) | 1.701 | 0.233 |
| Parakeet (par.* combinators) | 13.334 | 0.221 |
| PyTorch (cross_entropy) | 0.311 | 0.004 |
| NumPy | 1.748 | 0.006 |
| JAX jit (blocked logsumexp) | 2.609 | 0.098 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.598 | 0.263 |
| Parakeet (comprehension) | 0.502 | 0.219 |
| Parakeet (NumPy broadcast) | 0.506 | 0.212 |
| Parakeet (for loop) | 0.558 | 0.207 |
| Numba (parallel) | 0.567 | 1.814 |
| Numba (serial) | 0.206 | 0.266 |
| PyTorch (scatter_add) | 0.357 | 0.001 |
| NumPy | 0.621 | 0.001 |
| JAX jit (segment sum) | 0.579 | 0.061 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.27.1 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`89b1d9abdd99`](https://github.com/iskandr/parakeet/commit/89b1d9abdd99027a09c5954297b94e6389833931).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-9vlZtzbVHMF6JejU4WKVwC) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-TSfhGuAVAWwONarImELYcN) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-nNBTXglSE4aELshBaK4LKd) · [nanogpt](https://modal.com/apps/iskandr/main/ap-XcfZQu06c25UWAQNAZLN3Y)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-Vsoz4qp3Ike3oXybXeBd6V) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-MsBZLT1fTaLUHW0Viqenkv) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-ozgwatLkTFqJuNxkbA15lD) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-nmrvdNSHrnU5lXvI2sqLIl) · [nanogpt](https://modal.com/apps/iskandr/main/ap-slMRRkMkWkDWCReIENtAMO)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.27.1/benchmarks)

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
