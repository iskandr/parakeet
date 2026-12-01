# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.677 | 422.286 | 0.876 | 1.129 |
| Parakeet (comprehension) | 30.587 | 445.665 | 0.706 | 0.849 |
| Parakeet (par.* combinators) | 32.688 | 411.286 | 0.722 | 0.838 |
| Parakeet (par.map) | 30.216 | 425.011 | 0.291 | 0.827 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.348 | — | 0.293 | — |
| torch.compile | 17.846 | — | 6.187 | — |
| torch.compile (broadcast) | 74.654 | — | 6.934 | — |
| JAX jit | 130.293 | — | 0.376 | — |
| JAX jit (blocked GEMM) | 24.669 | 762.001 | 2.138 | 1.027 |
| Faiss (IndexFlatL2) | 18.149 | 1,345.667 | 0.106 | 1.768 |
| PyKeOps | 43.684 | 1,200.767 | 0.202 | 6.499 |
| Numba (parallel) | — | 1,593.186 | — | 2.797 |
| SciPy (cKDTree) | — | 2,571.831 | — | 2.863 |
| scikit-learn (brute) | — | 10,070.044 | — | 10.086 |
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
| Parakeet (NumPy style) · untiled | 6.462 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.169 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.476 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.184 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.191 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.225 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.195 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.233 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.228 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.462 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.248 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.465 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.159 | 2,513.511 | 1.998 | 3.027 |
| Parakeet (par.nn helpers) | 68.465 | 2,536.649 | 0.362 | 2.827 |
| Parakeet (comprehension) | 67.940 | 1,686.590 | 1.034 | 1.989 |
| Parakeet (par.* combinators) | 68.516 | 2,509.617 | 0.427 | 2.839 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.789 | — | 0.092 | — |
| torch.compile | 34.754 | — | 4.040 | — |
| torch.compile (broadcast) | 92.449 | — | 3.408 | — |
| JAX jit | 148.360 | — | 6.276 | — |
| JAX jit (blocked GEMM) | 49.097 | 3,987.561 | 1.705 | 6.744 |
| PyKeOps | 47.152 | 2,321.173 | 0.150 | 7.105 |
| Numba (parallel) | — | 2,305.392 | — | 4.224 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.685 | 3,483.807 | 2.554 | 3.777 |
| Parakeet (par.nn helpers) | 27.595 | 3,482.512 | 0.391 | 3.788 |
| Parakeet (par.* combinators) | 46.600 | 5,632.954 | 3.026 | 6.697 |
| CuPy | 123.247 | — | 5.924 | — |
| PyTorch SDPA | 13.016 | 168.868 | 0.089 | 0.260 |
| torch.compile | 13.069 | — | 0.118 | — |
| JAX jit | 22.335 | — | 3.492 | — |
| JAX jit (causal SDPA) | 22.384 | 2,038.285 | 0.533 | 1.971 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.556 | 17.394 | 0.483 | 0.399 |
| Parakeet (comprehension) | 13.723 | 25.067 | 0.467 | 0.330 |
| Parakeet (NumPy broadcast) | 13.484 | 25.362 | 0.337 | 0.327 |
| Parakeet (for loop) | 14.093 | 28.524 | 0.394 | 0.334 |
| CuPy | 26.356 | — | 0.997 | — |
| PyTorch (scatter_add) | 26.370 | 94.877 | 0.076 | 0.131 |
| torch.compile | 13.332 | — | 0.949 | — |
| JAX jit | 16.218 | — | 0.172 | — |
| JAX jit (segment sum) | 25.551 | 59.132 | 0.154 | 0.174 |
| Numba (parallel) | — | 26.017 | — | 2.771 |
| Numba (serial) | — | 67.262 | — | 0.495 |
| NumPy | — | 159.934 | — | 0.162 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 23.957 | 0.866 |
| Parakeet (pure BFS, multicore) | 12.726 | 0.917 |
| Parakeet (BFS->DFS, 1T) | 26.079 | 1.042 |
| Parakeet (BFS->DFS, multicore) | 13.020 | 1.110 |
| scikit-learn (HistGB) | 69.722 | 0.123 |
| LightGBM (1 tree) | 4.545 | 0.039 |
| XGBoost (hist, 1 tree) | 3.731 | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.793 | 0.012 |
| Parakeet (pure BFS, multicore) | 7.153 | 0.010 |
| Parakeet (BFS->DFS, 1T) | 10.296 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 6.993 | 0.007 |
| scikit-learn (HistGB) | 55.661 | 0.074 |
| LightGBM (1 tree) | 6.783 | 0.028 |
| XGBoost (hist, 1 tree) | 3.635 | 0.012 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.251 | 7,438.999 | 1.914 | 7.511 |
| Parakeet (par.nn helpers) | 38.191 | 9,051.214 | 0.286 | 8.486 |
| Parakeet (par.* combinators) | Unsupported | 136,220.463 | — | 136.391 |
| CuPy | 74.860 | — | 0.651 | — |
| PyTorch (cross_entropy) | 21.348 | 815.106 | 0.033 | 0.922 |
| torch.compile | 12.422 | — | 1.868 | — |
| JAX jit | 16.922 | — | 5.378 | — |
| JAX jit (blocked logsumexp) | 22.325 | 1,838.571 | 1.623 | 1.972 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet functional FP32 | 4.516 | 44.465 | 10.099 | 13.000 |
| Parakeet functional TF32 | 3.408 | — | 7.958 | — |
| Parakeet nn.Module TF32 | 4.234 | — | 10.151 | — |
| PyTorch eager FP32 | 5.963 | 48.685 | 0.471 | 0.238 |
| torch.compile FP32 | 2.411 | 21.436 | 11.948 | 31.266 |
| torch.compile TF32 | 2.472 | — | 4.204 | — |
| torch.compile SDPA TF32 | 2.514 | — | 7.590 | — |
| JAX jit FP32 | 1.657 | 51.553 | 35.094 | 1.789 |
| JAX jit TF32 | 1.554 | — | 12.300 | — |
| Parakeet nn.Module FP32 | — | 45.637 | — | 11.427 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet functional FP32 | 25.503 | 442.365 | 20.865 | 34.964 |
| Parakeet functional TF32 | 8.440 | — | 16.326 | — |
| Parakeet nn.Module TF32 | 9.872 | — | 20.929 | — |
| PyTorch eager FP32 | 11.918 | 211.828 | 0.022 | 0.520 |
| torch.compile FP32 | 8.394 | 142.632 | 12.586 | 20.483 |
| torch.compile TF32 | 4.014 | — | 10.304 | — |
| torch.compile SDPA TF32 | 4.157 | — | 10.344 | — |
| JAX jit FP32 | 9.033 | 258.377 | 51.049 | 1.600 |
| JAX jit TF32 | 4.301 | — | 16.226 | — |
| Parakeet nn.Module FP32 | — | 489.319 | — | 30.532 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet functional FP32 | 107.475 | 1,706.383 | 40.798 | 64.547 |
| Parakeet functional TF32 | 31.109 | — | 34.508 | — |
| Parakeet nn.Module TF32 | 35.815 | — | 45.747 | — |
| PyTorch eager FP32 | 53.788 | 1,070.647 | 0.060 | 2.055 |
| torch.compile FP32 | 45.689 | 911.518 | 21.009 | 36.129 |
| torch.compile TF32 | 15.679 | — | 18.168 | — |
| torch.compile SDPA TF32 | 20.208 | — | 0.028 | — |
| JAX jit FP32 | 44.977 | 1,331.816 | 48.132 | 3.134 |
| JAX jit TF32 | 16.142 | — | 18.778 | — |
| Parakeet nn.Module FP32 | — | 1,926.978 | — | 61.272 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| Parakeet TF32 PTX | 10.403 | 31.474 |
| Parakeet TF32 NVRTC | 8.440 | 29.490 |
| Parakeet TF32 nvcc | 8.745 | 30.491 |
| PyTorch eager FP32 | 13.523 | 0.606 |
| torch.compile FP32 | 8.302 | 15.978 |
| torch.compile TF32 | 4.669 | 9.282 |
| torch.compile SDPA TF32 | 4.914 | 9.509 |
| JAX jit FP32 | 10.382 | 54.919 |
| JAX jit TF32 | 6.156 | 17.965 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.734 | 1,245.303 | 0.511 | 3.203 |
| Parakeet (2D comprehension) | 24.843 | 982.692 | 0.357 | 1.251 |
| PyTorch (CUDA eager) | 316.452 | — | 0.436 | — |
| PyTorch (CUDA torch.compile) | 16.300 | — | 108.461 | — |
| JAX (CUDA jit) | 26.572 | — | 6.239 | — |
| Numba (parallel) | — | 979.382 | — | 1.846 |
| PyTorch (shifted stencil) | — | 15,453.267 | — | 14.451 |
| JAX (jit shifted stencil) | — | 1,883.961 | — | 2.954 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 49.257 | 745.802 | 2.214 | 1.239 |
| Parakeet (online parfor, O(N) mem) | 1,171.531 | 1,161.659 | 1.486 | 1.403 |
| PyTorch (CUDA eager) | 48.222 | — | 0.295 | — |
| PyTorch (CUDA torch.compile) | 16.262 | — | 30.035 | — |
| JAX (CUDA jit) | 12.443 | — | 3.607 | — |
| SciPy (cdist + logsumexp) | — | 22,098.786 | — | 22.209 |
| Numba (parallel online) | — | 1,166.721 | — | 3.136 |
| PyTorch (cdist + logsumexp) | — | 2,903.932 | — | 2.946 |
| JAX (jit + logsumexp) | — | 1,233.991 | — | 1.327 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates an ensemble of Lorenz systems with fourth-order Runge–Kutta.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.407 | 603.108 | 0.302 | 0.804 |
| Parakeet (NumPy vectorized) | 459.201 | 11,328.469 | 1.543 | 11.293 |
| PyTorch (CUDA eager) | 906.104 | — | 0.906 | — |
| JAX (CUDA jit) | 36.235 | — | 0.198 | — |
| NumPy (vectorized RK4) | — | 50,258.944 | — | 47.241 |
| Numba (parallel) | — | 586.418 | — | 1.307 |
| PyTorch (vectorized RK4) | — | 8,978.756 | — | 8.563 |
| JAX (jit + fori_loop) | — | 5,152.658 | — | 5.225 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,157.904 | 712.545 | 1.370 | 1.089 |
| Parakeet (par.value_and_grad) | 75.510 | 2,507.896 | 0.778 | 2.376 |
| Parakeet (closed-form grad) | 73.292 | 2,418.000 | 0.747 | 2.525 |
| PyTorch (CUDA autograd) | 36.661 | — | 0.121 | — |
| JAX (CUDA jit + value_and_grad) | 32.889 | — | 0.439 | — |
| NumPy (vectorized GD) | — | 2,445.458 | — | 2.389 |
| Numba (parallel) | — | 607.976 | — | 1.981 |
| PyTorch (autograd GD) | — | 5,514.525 | — | 4.779 |
| JAX (jit + value_and_grad) | — | 4,282.598 | — | 3.989 |
| scikit-learn (L-BFGS solver) | — | 593.082 | — | 0.570 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

The CPU suite measures sparse PageRank and independent dynamic-programming problems for DTW and Viterbi decoding.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/diverse_algorithms.py#L422) · Comparators [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/diverse_suite.py#L138)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)

![Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 34.148 | 0.634 |
| Parakeet (comprehension) | 33.156 | 0.341 |
| Parakeet (loop, 1T) | 32.948 | 0.339 |
| SciPy (scipy.sparse CSR) | 118.177 | 0.153 |
| Numba (parallel) | 53.510 | 1.196 |
| PyTorch (sparse CSR mm) | 27.601 | 0.059 |
| JAX (jit segment_sum) | 869.001 | 0.932 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 2.085 | 0.236 |
| Parakeet (loop, 1T) | 27.081 | 0.248 |
| Numba (parallel) | 2.966 | 0.957 |
| NumPy (anti-diagonal batched) | 1,061.750 | 1.051 |
| PyTorch (anti-diagonal batched) | 170.241 | 0.205 |
| JAX (vmap + lax.scan) | 60.604 | 0.377 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 6.764 | 0.332 |
| NumPy (batched vectorized) | 368.964 | 0.405 |
| Numba (parallel) | 3.517 | 1.499 |
| PyTorch (batched vectorized) | 78.122 | 0.080 |
| JAX (jit + lax.scan) | 35.014 | 0.236 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.457 | 13.364 | 0.383 | 2.226 |
| Parakeet (par.map) | 0.429 | — | 0.289 | — |
| Parakeet (comprehension) | 0.440 | 17.988 | 0.279 | 0.215 |
| PyTorch (torch.compile) | 0.134 | — | 3.216 | — |
| PyTorch (eager) | 0.643 | — | 0.071 | — |
| JAX (jit) | 0.410 | — | 0.183 | — |
| Parakeet (par operators) | — | 15.043 | — | 0.227 |
| Parakeet (loop, 1T) | — | 18.048 | — | 0.227 |
| NumPy (broadcast) | — | 153.896 | — | 0.181 |
| Numba (parallel) | — | 4.355 | — | 1.048 |
| Numba (1T) | — | 86.739 | — | 0.393 |
| PyTorch (CPU) | — | 23.174 | — | 0.072 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.216 | — | 0.287 | — |
| Parakeet (comprehension) | 0.212 | 3.705 | 0.293 | 0.203 |
| JAX (jit) | 3.627 | — | 0.162 | — |
| Parakeet (par operators) | — | 3.728 | — | 0.215 |
| Parakeet (loop, 1T) | — | 90.209 | — | 0.280 |
| NumPy (vectorized) | — | 1,265.515 | — | 1.159 |
| Numba (parallel) | — | 6.988 | — | 0.702 |
| Numba (1T) | — | 84.353 | — | 0.299 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.796 | — | 0.258 | — |
| Parakeet (NumPy) | 2.032 | 21.455 | 1.801 | 0.547 |
| Parakeet (comprehension) | Unsupported | 3.711 | — | 0.259 |
| PyTorch (torch.compile) | 0.450 | — | 1.299 | — |
| JAX (jit) | 0.599 | — | 1.702 | — |
| Parakeet (par operators) | — | 2.648 | — | 0.238 |
| Parakeet (loop, 1T) | — | 58.616 | — | 0.302 |
| NumPy (broadcast) | — | 1,000.480 | — | 1.001 |
| Numba (parallel) | — | 3.498 | — | 0.548 |
| PyTorch (broadcast) | — | 103.910 | — | 0.097 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.833 | 16.676 | 0.506 | 0.405 |
| Parakeet (par.parfor) | 24.447 | — | 0.340 | — |
| Parakeet (comprehension) | 0.789 | 17.334 | 0.350 | 0.340 |
| PyTorch (torch.compile) | 0.280 | — | 5.455 | — |
| JAX (jit) | 1.800 | — | 0.074 | — |
| Parakeet (par operators) | — | 8.730 | — | 0.288 |
| Parakeet (loop, 1T) | — | 58.837 | — | 0.333 |
| NumPy (slicing) | — | 25.779 | — | 0.029 |
| Numba (parallel) | — | 9.316 | — | 0.525 |
| PyTorch (conv2d) | — | 52.286 | — | 0.075 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.398 | — | 0.279 | — |
| JAX (associative_scan) | 0.899 | — | 1.502 | — |
| Parakeet (parallel scan) | — | 13.009 | — | 0.224 |
| Parakeet (SciPy lfilter) | — | 2.669 | — | 0.252 |
| Parakeet (1T) | — | 29.788 | — | 0.204 |
| SciPy (lfilter) | — | 59.389 | — | 0.060 |
| Numba (1T) | — | 19.771 | — | 0.165 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.365 | 12.800 | 0.749 | 0.511 |
| Parakeet (comprehension) | 3.359 | 13.343 | 0.708 | 0.520 |
| PyTorch (torch.compile) | 0.508 | — | 2.106 | — |
| JAX (jit) | 0.993 | — | 0.496 | — |
| Parakeet (loop, 1T) | — | 305.833 | — | 0.546 |
| NumPy (matmul + add.at) | — | 127.143 | — | 0.127 |
| Numba (parallel) | — | 12.820 | — | 3.392 |
| PyTorch (cdist + scatter) | — | 20.883 | — | 0.047 |
| scikit-learn (KMeans, 1 iter) | — | 58.019 | — | 0.107 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.925 | — | 0.636 |
| Parakeet (Myers, 1T) | — | 4.299 | — | 0.225 |
| Parakeet (naive DP, multicore) | — | 4.218 | — | 0.246 |
| edlib (C++ Myers) | — | 6.967 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.741 | — | 0.005 |
| Numba (parallel) | — | 0.862 | — | 2.437 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 3.982 | — | 1.397 | — |
| PyTorch (torch.compile float32) | 0.663 | — | 2.905 | — |
| Parakeet (tiled, multicore) | — | 24.682 | — | 1.831 |
| Parakeet (tiled, 1T) | — | 52.444 | — | 0.439 |
| Parakeet (naive loop, 1T) | — | 66.813 | — | 0.254 |
| RDKit (C++ BulkTanimoto) | — | 291.878 | — | 0.288 |
| Numba (parallel) | — | 3.375 | — | 0.801 |
| SciPy (cdist jaccard) | — | 7,482.694 | — | 7.471 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.744 | 7.116 | 0.914 | 0.037 |
| Parakeet (par.map, multicore) | — | 1.418 | — | 3.749 |
| Parakeet (comprehension, multicore) | — | 1.459 | — | 3.186 |
| Parakeet (naive loop, 1T) | — | 14.954 | — | 1.988 |
| NumPy (batched SVD) | — | 25.702 | — | 0.026 |
| Biotite (batched f32) | — | 25.610 | — | 0.026 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 20.607 | — | 0.482 | — |
| PyTorch (scatter_add) | 0.777 | — | 0.032 | — |
| Parakeet (scatter, multicore) | — | 22.699 | — | 0.338 |
| Parakeet (scatter, 1T) | — | 27.125 | — | 0.263 |
| Parakeet (naive loop, 1T) | — | 19.535 | — | 0.290 |
| NumPy (6× bincount) | — | 90.348 | — | 0.089 |
| Numba (1T) | — | 8.624 | — | 0.286 |
| Numba (parallel) | — | 50.740 | — | 3.549 |
| PyTorch (scatter) | — | 30.105 | — | 0.030 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | Unsupported | 1.669 | — | 0.366 |
| Parakeet (par.parfor) | 0.302 | 1.512 | 0.417 | 0.305 |
| Parakeet (NumPy) | 0.449 | 7.337 | 3.086 | 2.921 |
| PyTorch (torch.compile) | 0.113 | — | 2.985 | — |
| JAX (jit) | 0.349 | — | 0.548 | — |
| Parakeet (loop, 1T) | — | 9.997 | — | 0.300 |
| NumPy (broadcast) | — | 39.280 | — | 0.041 |
| Biotite (dihedral) | — | 43.672 | — | 0.043 |
| Numba (parallel) | — | 1.325 | — | 0.986 |
| PyTorch (vectorized) | — | 13.345 | — | 0.036 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.280 | — | 0.484 | — |
| Parakeet (filter_pairs) | 1.706 | — | 0.390 | — |
| PyTorch (cdist + nonzero) | 0.872 | — | 0.040 | — |
| Parakeet (cell list, multicore) | — | 1.707 | — | 0.755 |
| Parakeet (filtered comprehension) | — | 2.563 | — | 0.312 |
| Parakeet (par.filter_pairs) | — | 3.431 | — | 0.283 |
| Parakeet (loop, 1T) | — | 14.786 | — | 0.294 |
| SciPy (cKDTree.query_pairs) | — | 5.418 | — | 0.006 |
| Biotite (CellList) | — | 8.283 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 5.117 | — | 1.527 |
| SciPy (cdist full matrix) | — | 111.475 | — | 0.111 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.296 | 0.333 |
| Parakeet (traceback, multicore) | 1.618 | 0.590 |
| Parakeet (traceback, 1T) | 14.114 | 0.581 |
| Biopython (C PairwiseAligner) | 14.516 | 0.017 |
| Biotite (Cython align_optimal) | 22.873 | 0.025 |
| parasail (C SIMD) | 12.421 | 0.012 |
| Numba (parallel) | 1.210 | 1.450 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.707 | 0.569 |
| Parakeet (c, 1T) | 9.404 | 0.507 |
| minimap2 (mappy, multithreaded) | 98.137 | 0.102 |
| minimap2 (mappy, 1T) | 1,265.867 | 1.662 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 178.579 | 0.635 |
| Parakeet (read comprehension) | 169.273 | 0.697 |
| Parakeet (rolling loop, 1T) | 845.798 | 1.283 |
| Numba (parallel rolling) | 538.099 | 5.571 |
| Biotite (KmerAlphabet) | 8,262.301 | 12.918 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 13.539 | 0.770 |
| Parakeet (k-mer + EM, multicore) | 187.683 | 0.791 |
| Parakeet (rolling EC + EM, 1T) | 77.943 | 0.724 |
| salmon quant (C++ CLI, multithreaded) | 814.756 | 0.812 |
| minimap2 (mappy, multithreaded) + EM | 4,877.946 | 4.834 |
| Numba (parallel EC + EM) | 103.001 | 6.218 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 5.417 | 1.854 |
| Parakeet (1T) | 24.766 | 0.030 |
| Numba (parallel, 32T) | 12.431 | 13.860 |
| isovar (openvax Python) | 15,502.574 | 15.464 |
| Python (pure reference) | 2,437.604 | 2.381 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.0/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.821 | 0.585 |
| Parakeet (pandas, dense keys) | 3.440 | 1.018 |
| Parakeet (SeriesGroupBy .agg) | 3.503 | 0.664 |
| Parakeet (pandas, dynamic keys) | 58.763 | 0.907 |
| Parakeet (direct pd.DataFrame) | 54.576 | 0.066 |
| pandas (eager) | 23.840 | 0.037 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 57.137 | 0.797 |
| Parakeet (direct pd.DataFrame) | 71.527 | 0.097 |
| pandas (eager) | 25.078 | 0.029 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 14.530 | 0.967 |
| Parakeet (direct pd.DataFrame) | 19.585 | 0.025 |
| pandas (eager) | 8.232 | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.402 | 0.342 |
| Parakeet (direct pd.DataFrame) | 6.609 | 0.009 |
| pandas (eager) | 4.898 | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.262 | 0.531 |
| Parakeet (direct pd.Series) | 4.640 | 0.005 |
| pandas (eager) | 21.088 | 0.035 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 26.593 | 0.531 |
| Parakeet (direct pd.Series) | 9.067 | 0.028 |
| pandas (eager) | 26.160 | 0.032 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.706 | 0.441 |
| pandas (eager, object str) | 17.813 | 0.021 |
| Parakeet (direct pd.Series Arrow) | 2.131 | 0.003 |
| pandas (eager, pyarrow str) | 18.086 | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.694 | 0.594 |
| Parakeet (direct pd.Series Float64) | 11.668 | 0.012 |
| pandas (eager) | 27.961 | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.363 | 0.467 |
| Parakeet (direct pd.DataFrame) | 8.482 | 0.009 |
| pandas (eager) | 24.459 | 0.034 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.461 | 0.225 |
| Python class + NumPy (eager) | 1.461 | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.298 | 0.182 |
| Parakeet (Alphabet LUT) | 0.974 | 0.179 |
| Parakeet (loop, 1T) | 2.703 | 0.150 |
| NumPy (broadcast) | 14.635 | 0.016 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.448 | 0.676 |
| Parakeet (comprehension) | 0.537 | 0.423 |
| Parakeet (par.* combinators) | 0.561 | 0.428 |
| Parakeet (par.map) | 0.580 | 0.424 |
| Parakeet (for loop) | 0.611 | 0.396 |
| Numba (parallel) | 0.329 | 1.209 |
| Faiss (IndexFlatL2) | 0.065 | 0.004 |
| SciPy (cKDTree) | 8.230 | 0.011 |
| scikit-learn (brute) | 1.255 | 0.025 |
| PyKeOps | 0.094 | 5.332 |
| PyTorch (cdist) | 0.367 | 0.017 |
| NumPy | 15.150 | 0.018 |
| JAX jit (blocked GEMM) | 0.596 | 0.240 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.164 | 0.485 |
| Parakeet (par.nn helpers) | 1.158 | 0.343 |
| Parakeet (comprehension) | 0.792 | 0.298 |
| Parakeet (par.* combinators) | 1.184 | 0.326 |
| Parakeet (for loop) | 3.270 | 0.331 |
| Numba (parallel) | 0.756 | 1.929 |
| PyKeOps | 0.189 | 5.223 |
| SciPy (cdist) | 1.405 | 0.008 |
| PyTorch (cdist) | 0.637 | 0.003 |
| NumPy | 17.087 | 0.013 |
| JAX jit (blocked GEMM) | 2.458 | 0.107 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.556 | 0.003 |
| Parakeet (comprehension) | 1.566 | 0.002 |
| Parakeet (par.* combinators) | 1.465 | 0.002 |
| Parakeet (par.map) | 1.451 | 0.002 |
| Parakeet (for loop) | 1.424 | 0.002 |
| Numba (parallel) | 4.841 | 0.005 |
| Faiss (IndexFlatL2) | 1.071 | 0.003 |
| SciPy (cKDTree) | 13.493 | 0.022 |
| scikit-learn (brute) | 18.610 | 0.023 |
| PyKeOps | 2.340 | 0.007 |
| PyTorch (cdist) | 1.488 | 0.018 |
| NumPy | 329.663 | 0.338 |
| JAX jit (blocked GEMM) | 5.968 | 0.158 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.943 | 0.006 |
| Parakeet (par.nn helpers) | 4.906 | 0.006 |
| Parakeet (comprehension) | 4.038 | 0.005 |
| Parakeet (par.* combinators) | 4.855 | 0.005 |
| Parakeet (for loop) | 24.465 | 0.018 |
| Numba (parallel) | 5.778 | 0.006 |
| PyKeOps | 4.649 | 0.008 |
| SciPy (cdist) | 89.117 | 0.099 |
| PyTorch (cdist) | 23.359 | 0.027 |
| NumPy | 377.149 | 0.377 |
| JAX jit (blocked GEMM) | 11.561 | 0.147 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.165 | 0.364 |
| Parakeet (par.nn helpers) | 2.259 | 0.336 |
| Parakeet (par.* combinators) | 11.639 | 1.048 |
| PyTorch SDPA | 0.369 | 0.005 |
| NumPy | 6.897 | 0.009 |
| JAX jit (causal SDPA) | 3.710 | 0.131 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.204 | 0.328 |
| Parakeet (par.nn helpers) | 2.295 | 0.330 |
| Parakeet (par.* combinators) | 38.147 | 0.321 |
| PyTorch (cross_entropy) | 0.518 | 0.005 |
| NumPy | 4.503 | 0.006 |
| JAX jit (blocked logsumexp) | 3.899 | 0.153 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.754 | 0.322 |
| Parakeet (comprehension) | 0.559 | 0.310 |
| Parakeet (NumPy broadcast) | 0.628 | 0.318 |
| Parakeet (for loop) | 0.669 | 0.306 |
| Numba (parallel) | 0.594 | 3.182 |
| Numba (serial) | 0.289 | 0.398 |
| PyTorch (scatter_add) | 0.488 | 0.002 |
| NumPy | 0.739 | 0.001 |
| JAX jit (segment sum) | 0.939 | 0.116 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.0 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`dcb94670291b`](https://github.com/iskandr/parakeet/commit/dcb94670291b9cbda2b8c5358cf7f0254c639ba6).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-WGq7z2y2ZS46W89qSnVEhM) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-LwDtjECfnQpoGFvV79XvAt) · [index_networks](https://modal.com/apps/iskandr/main/ap-LYib9g0aKpDnhzwrOOHLm2) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-vRnjQfvgIoHJ9tGr2X0awL) · [nanogpt](https://modal.com/apps/iskandr/main/ap-9dGLeTahQ0Lj8lrA4oHoNU)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-47pGSrsT4T2FGXEjsWBCKn) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-MZ3N4Asw2Q63bZz92Q6Fff) · [index_networks](https://modal.com/apps/iskandr/main/ap-0u7kmucdOiOJWx9TA5nJlc) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-Si1V72M7zkova4BrdDnUo1) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-Tc1817QBK5iKpJxiyPl9uz) · [nanogpt](https://modal.com/apps/iskandr/main/ap-vHcrcSdhwYP6Z9cGk0rn2s)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.0/benchmarks)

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

With four 1,024-square factors and a vector, the planner selects four matrix-vector products. On the A100 the source order took 213.456 ms, the planned order took 0.188 ms and hand-factored JAX took 0.155 ms. Boolean reachability improved on the A100 but regressed on the 32-core CPU (0.573 ms to 0.723 ms). The planner minimizes scalar iterations and then the largest temporary. The CPU result shows the cost of extra passes at this problem size.

<!-- measurements index_networks -->

### Four matrix factors and one vector (width 1,024)

![Four matrix factors and one vector (width 1,024)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.188 | 0.649 | 0.639 | 0.520 |
| Parakeet (source order) | 213.456 | 30.987 | 1.065 | 0.250 |
| JAX jit (factored) | 0.155 | 0.792 | 0.179 | 0.163 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.173 | 0.723 | 0.445 | 0.214 |
| Parakeet (source order) | 0.811 | 0.573 | 0.318 | 0.191 |
| JAX jit (factored) | 0.131 | 0.231 | 0.139 | 0.076 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.179 | 0.501 | 0.455 | 0.224 |
| Parakeet (source order) | 0.859 | 1.207 | 0.349 | 0.227 |
| JAX jit (factored) | 0.172 | 0.525 | 0.127 | 0.073 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

<!-- end measurements -->
