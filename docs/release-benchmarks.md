# Release benchmarks

<a id="overview"></a>

Parakeet v2.2.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v2.2.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## Contents

| Category | Benchmarks |
|---|---|
| **Core array, ML &amp; attention** | [1. Exact 1-NN](#exact-1-nn-search) · [2. Gaussian / RBF](#gaussian-rbf-kernel-regression) · [3. Causal attention](#causal-self-attention) · [4. GBDT &amp; trees](#gbdt-histogram-split-and-decision-tree-training) · [5. Linear cross-entropy](#linear-cross-entropy) · [6. nanoGPT &amp; CUDA compilers](#end-to-end-nanogpt-training-nvidia-a100) · [22. PyTorch across compilers](#22-one-pytorch-function-across-compilers) |
| **Scientific, numerical &amp; graph** | [7. 2D bilateral filter](#2d-bilateral-image-filter) · [8. Sinkhorn OT](#sinkhorn-optimal-transport) · [9. Lorenz-63 RK4](#lorenz-63-rk4-chaotic-ode-ensemble) · [10. L2 logistic regression](#l2-regularized-logistic-regression) · [11. Sparse graph &amp; sequence DP](#sparse-graph-and-sequence-dynamic-programming) · [12. Scientific computing (Numba suite)](#scientific-computing-numba-benchmark-suite-32-core-cpu) · [19. N-D causal wavefronts](#19-n-dimensional-causal-wavefronts) |
| **Data-parallel, ragged &amp; irregular** | [17. Distributive index-network planning](#17-distributive-index-network-planning) · [18. Nested CSR log pooling](#18-nested-csr-log-pooling-and-gradient) · [25. Typed posting indexes](#25-typed-posting-indexes) · [27. Irregular histories, tokens &amp; grouped products](#27-irregular-histories-token-counts-and-grouped-products) |
| **Bioinformatics &amp; atomistic** | [13. Bioinformatics &amp; structural biology](#bioinformatics-and-structural-biology-32-core-cpu) · [21. Sub-byte sequence indexing](#21-sub-byte-sequence-indexing) · [24. Sparse products &amp; alignment coverage](#24-sparse-products-and-alignment-coverage) · [26. Periodic atomistic &amp; molecular](#26-periodic-atomistic-and-molecular-workloads) |
| **Tabular, pandas &amp; labeled arrays** | [14. Tabular / pandas &amp; idiomatic Python](#tabular-pandas-and-idiomatic-python-styles) · [20. Dictionary label comparisons](#20-dictionary-label-comparisons) · [23. Labeled climate arrays](#23-labeled-climate-arrays) · [28. JSON &amp; NDJSON parsing](#28-data-parallel-json-and-ndjson-parsing) |
| **Compile times &amp; methodology** | [15. Cold compile times](#cold-compile-times-first-call-vs-warmed-runtime) · [16. Unified suite, methodology &amp; raw data](#hardware-methodology-and-raw-data) · [Multi-GPU scaling (A100–B200)](#multi-gpu-architecture-scaling-a100-h100-h200-b200) |

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 77.3 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 9.989 | 109.931 | 1.619 | 1.339 |
| Parakeet (comprehension) | 9.952 | 110.006 | 0.144 | 0.381 |
| Parakeet (parallel primitives) | 9.978 | 108.578 | 0.592 | 0.375 |
| Parakeet (mapped kernel) | 9.938 | 113.371 | 0.136 | 0.369 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.026 | 428.707 | 0.191 | 0.356 |
| torch.compile | 5.112 | 217.336 | 9.067 | 15.125 |
| PyTorch (blocked GEMM) | 14.545 | 4,578.623 | 0.015 | 4.646 |
| torch.compile (broadcast) | 18.699 | — | 4.521 | — |
| JAX jit | 32.968 | — | 4.874 | — |
| JAX jit (blocked GEMM) | 8.735 | 161.520 | 2.253 | 0.351 |
| Faiss (IndexFlatL2) | 4.921 | 100.035 | 0.079 | 0.187 |
| PyKeOps | 14.584 | 489.965 | 0.154 | 7.635 |
| Numba (parallel) | — | 476.934 | — | 1.878 |
| SciPy (cKDTree) | — | 847.813 | — | 0.857 |
| scikit-learn (brute) | — | 1,817.176 | — | 1.814 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 378.773 | — | 1.403 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,122.262 | 462.578 | 1,584.840 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 126.154 | 1.814 | 127.967 | 4 | 0 |
    | Parakeet (parallel primitives) | A100 | 127.445 | 448.348 | 575.794 | 0 | 0 |
    | Parakeet (mapped kernel) | A100 | 118.139 | 1.772 | 119.911 | 4 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,093.972 | 0.000 | 1,093.972 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 267.855 | 0.000 | 267.855 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 263.374 | 0.000 | 263.374 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 255.505 | 0.000 | 255.505 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count (pairwise fold tiling ablation) {#scaling-exact-1-nn-with-reference-count}

This GPU-only compiler-pass ablation sweeps reference counts with queries (`1,024`) and feature width (`32`) fixed, toggling Parakeet's `pairwise fold tiling` pass on vs. off (`par.options(skip_transforms=("pairwise fold tiling",), blas=False, tensor_cores=False)`) while verifying exact neighbor indices. Even when untiled, vertical fusion eliminates the `O(Q × R)` distance matrix (`0–12 KiB` global scratch) but iterates serially per query; enabling `pairwise fold tiling` adds a `16 KiB/block` shared-memory score tile and compact per-tile summary buffers for a 10–100× speedup. For head-to-head external comparators (`Faiss`, `PyKeOps`, `torch.compile`, `JAX`, `CuPy`, `Numba`, `SciPy`, `scikit-learn`), see [Section 1](#exact-1-nn-search) above.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.578 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.698 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.692 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.781 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.473 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.875 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.551 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.949 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.025 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.196 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.864 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.028 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 12.440 | 48.670 | 0.892 | 1.344 |
| Parakeet (nn helpers) | 11.646 | 48.656 | 0.141 | 0.137 |
| Parakeet (comprehension) | 11.604 | 107.776 | 0.847 | 0.440 |
| Parakeet (parallel primitives) | 11.591 | 48.551 | 0.133 | 0.133 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.537 | 430.632 | 0.033 | 0.447 |
| torch.compile | 3.817 | 180.266 | 4.753 | 1.286 |
| PyTorch (blocked GEMM) | 13.106 | 3,163.240 | 0.024 | 3.000 |
| torch.compile (broadcast) | 9.850 | — | 5.345 | — |
| JAX jit | 20.807 | — | 1.905 | — |
| JAX jit (blocked GEMM) | 6.197 | 249.689 | 2.794 | 0.338 |
| PyKeOps | 12.210 | 283.620 | 0.118 | 5.784 |
| Numba (parallel) | — | 328.245 | — | 1.625 |
| SciPy (cdist) | — | 4,522.788 | — | 4.663 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 322.098 | — | 2.277 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 113.904 | 760.935 | 874.839 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 122.222 | 1.413 | 123.635 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 121.488 | 710.004 | 831.493 | 0 | 0 |
    | Parakeet (parallel primitives) | A100 | 113.704 | 1.416 | 115.120 | 3 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,290.066 | 0.000 | 1,290.066 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 85.750 | 0.000 | 85.750 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 329.474 | 0.000 | 329.474 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 82.203 | 0.000 | 82.203 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 4.974 | 68.996 | 0.256 | 0.377 |
| Parakeet (nn helpers) | 4.997 | 69.094 | 0.154 | 0.169 |
| Parakeet (parallel primitives) | 4.120 | 69.808 | 2.375 | 0.419 |
| CuPy | 37.967 | — | 1.122 | — |
| PyTorch SDPA | 3.370 | 7,622.778 | 0.016 | 8.919 |
| torch.compile | 3.448 | 7,492.814 | 0.137 | 7.627 |
| JAX jit | 6.672 | — | 2.726 | — |
| JAX jit (causal SDPA) | 6.616 | 587.492 | 0.688 | 0.500 |
| Numba (parallel) | — | 544.947 | — | 1.801 |
| NumPy | — | 3,776.978 | — | 4.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 140.780 | 103.482 | 244.262 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 139.328 | 3.878 | 143.207 | 3 | 0 |
    | Parakeet (parallel primitives) | A100 | 226.645 | 2,137.903 | 2,364.548 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 298.696 | 0.000 | 298.696 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 96.076 | 0.000 | 96.076 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 342.364 | 0.000 | 342.364 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel primitives) | 0.814 | 2.923 | 0.489 | 0.178 |
| Parakeet (comprehension) | 0.823 | 1.955 | 0.367 | 0.167 |
| Parakeet (array expressions) | 0.822 | 1.939 | 0.151 | 0.172 |
| Parakeet (for loop) | 0.823 | 1.921 | 0.260 | 0.170 |
| CuPy | 6.735 | — | 1.125 | — |
| PyTorch (scatter_add) | 10.634 | 36.832 | 0.068 | 0.037 |
| torch.compile | 5.378 | 37.144 | 0.822 | 0.939 |
| JAX jit | 7.108 | — | 0.526 | — |
| JAX jit (segment sum) | 8.810 | 42.413 | 0.444 | 0.094 |
| Numba (parallel) | — | 5.484 | — | 1.362 |
| Numba (serial) | — | 19.945 | — | 0.323 |
| NumPy | — | 57.182 | — | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | A100 | 148.179 | 333.921 | 482.100 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 142.680 | 217.122 | 359.802 | 1 | 0 |
    | Parakeet (array expressions) | A100 | 142.220 | 1.620 | 143.840 | 4 | 0 |
    | Parakeet (for loop) | A100 | 142.647 | 110.321 | 252.968 | 2 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 171.530 | 0.000 | 171.530 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 161.679 | 0.000 | 161.679 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 167.197 | 0.000 | 167.197 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 165.173 | 0.000 | 165.173 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 633.199 | 35.840 | 3.727 | 1.582 |
| Parakeet (BFS->DFS) | 633.787 | 39.688 | 2.835 | 0.927 |
| XGBoost (CUDA hist, 1 tree) | 8.650 | — | 0.056 | — |
| CatBoost (CUDA, 1 tree) | 1,218.236 | — | 0.358 | — |
| CatBoost (CPU, 1 tree) | — | 138.039 | — | 0.194 |
| scikit-learn (HistGB) | — | 383.762 | — | 0.457 |
| LightGBM (1 tree) | — | 9.758 | — | 0.642 |
| XGBoost (hist, 1 tree) | — | 2.979 | — | 0.384 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 2,180.643 | 219.065 | 2,399.708 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,399.486 | 359.302 | 1,758.789 | 7 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 1,416.022 | 0.000 | 1,416.022 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 880.187 | 0.000 | 880.187 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 358.903 | 16.556 | 0.423 | 0.024 |
| Parakeet (BFS->DFS) | 357.888 | 19.107 | 0.383 | 0.020 |
| XGBoost (CUDA hist, 1 tree) | 8.510 | — | 0.010 | — |
| CatBoost (CUDA, 1 tree) | 1,213.890 | — | 0.296 | — |
| CatBoost (CPU, 1 tree) | — | 137.069 | — | 0.152 |
| scikit-learn (HistGB) | — | 379.060 | — | 0.392 |
| LightGBM (1 tree) | — | 21.538 | — | 0.130 |
| XGBoost (hist, 1 tree) | — | 2.546 | — | 0.034 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 1.07 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 16.120 | 140.052 | 2.716 | 0.342 |
| Parakeet (nn helpers) | 14.125 | 140.470 | 0.122 | 0.215 |
| Parakeet (parallel primitives) | 12.927 | 139.879 | 0.609 | 0.368 |
| CuPy | 19.367 | — | 0.938 | — |
| PyTorch (cross_entropy) | 6.046 | 211.709 | 0.008 | 0.217 |
| torch.compile | 3.240 | 144.671 | 2.102 | 1.282 |
| JAX jit | 4.477 | — | 2.438 | — |
| JAX jit (blocked logsumexp) | 7.832 | 126.451 | 2.356 | 0.201 |
| Numba (parallel) | — | 840.026 | — | 1.688 |
| NumPy | — | 899.341 | — | 0.849 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,244.750 | 449.741 | 2,694.490 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 100.897 | 1.309 | 102.206 | 2 | 0 |
    | Parakeet (parallel primitives) | A100 | 134.006 | 457.701 | 591.707 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 199.615 | 0.000 | 199.615 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 72.083 | 0.000 | 72.083 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 225.716 | 0.000 | 225.716 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.822 | 15.936 | 0.535 | 0.622 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.490 | 7.744 | 8.673 | 3.423 | 7.2e-08 | 9.2e-08 | 162 |
| Parakeet par.nn.Module FP32 | 2.702 | 9.540 | 6.253 | 2.144 | 5.8e-08 | 7.6e-08 | 166 |
| Parakeet NumPy functional TF32 | 2.900 | Not run on this backend | 5.851 | — | 7.5e-05 | — | 164 |
| Parakeet par.nn.Module TF32 | 3.546 | Not run on this backend | 5.378 | — | 7.6e-05 | — | 168 |
| torch.compile FP32 | 4.485 | 10.395 | 17.253 | 20.679 | 3.8e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.444 | — | 6.288 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 4.656 | — | 10.765 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.414 | 16.371 | 59.704 | 0.560 | 9.7e-08 | 1e-07 | — |
| JAX jit TF32 | 1.794 | — | 18.544 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,454.405 | 2,828.375 | 8,282.780 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 3,213.109 | 2,840.210 | 6,053.319 | 17 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,731.162 | 2,886.298 | 5,617.460 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,605.505 | 2,575.171 | 5,180.676 | 21 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,360.633 | 0.000 | 3,360.633 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,095.626 | 0.000 | 2,095.626 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.987 | 84.113 | 0.035 | 0.118 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 10.266 | 95.293 | 4.952 | 2.940 | 1.5e-07 | 1.7e-07 | 285 |
| Parakeet par.nn.Module FP32 | 12.896 | 74.165 | 4.628 | 2.904 | 1.5e-07 | 2e-07 | 294 |
| Parakeet NumPy functional TF32 | 5.999 | Not run on this backend | 4.682 | — | 7.8e-05 | — | 293 |
| Parakeet par.nn.Module TF32 | 6.144 | Not run on this backend | 4.378 | — | 7.8e-05 | — | 302 |
| torch.compile FP32 | 8.736 | 53.990 | 13.289 | 8.470 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.222 | — | 10.883 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.805 | — | 10.738 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.751 | 129.112 | 89.000 | 0.846 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.733 | — | 27.320 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,317.824 | 256.800 | 4,574.623 | 36 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,230.404 | 64.049 | 4,294.453 | 39 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,532.936 | 804.734 | 4,337.670 | 37 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,462.172 | 587.409 | 4,049.582 | 43 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,796.546 | 0.000 | 2,796.546 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,724.617 | 0.000 | 2,724.617 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.362 | 450.642 | 0.070 | 0.700 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 47.433 | 421.908 | 6.104 | 3.805 | 1.7e-07 | 1.5e-07 | 395 |
| Parakeet par.nn.Module FP32 | 47.617 | 361.314 | 5.860 | 3.675 | 1.7e-07 | 1.4e-07 | 408 |
| Parakeet NumPy functional TF32 | 17.868 | Not run on this backend | 5.805 | — | 8.2e-05 (4 outlier leaves) | — | 413 |
| Parakeet par.nn.Module TF32 | 19.865 | Not run on this backend | 4.827 | — | 8.2e-05 (6 outlier leaves) | — | 426 |
| torch.compile FP32 | 45.604 | 279.600 | 17.795 | 10.816 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.916 | — | 15.914 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.241 | — | 12.523 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.786 | 526.429 | 81.159 | 1.447 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 20.355 | — | 29.219 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,362.065 | 64.843 | 5,426.908 | 39 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 5,273.437 | 64.656 | 5,338.093 | 39 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,317.177 | 964.936 | 5,282.114 | 41 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,472.140 | 890.316 | 4,362.456 | 44 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,270.288 | 0.000 | 3,270.288 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 3,164.734 | 0.000 | 3,164.734 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/kernel_emit_ptx.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/parakeet/backends/kernel_emit_ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v2.2.0/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pixel loop) | 5.157 | 70.133 | 1.385 | 1.902 |
| Parakeet (2D comprehension) | 5.314 | 71.475 | 0.358 | 0.313 |
| PyTorch (CUDA eager) | 98.908 | — | 0.152 | — |
| PyTorch (CUDA torch.compile) | 28.540 | — | 3.644 | — |
| JAX (CUDA jit) | 13.332 | — | 12.377 | — |
| Numba (parallel) | — | 299.373 | — | 1.310 |
| PyTorch (shifted stencil) | — | 4,270.299 | — | 4.227 |
| PyTorch (torch.compile) | — | 1,324.982 | — | 15.825 |
| JAX (jit shifted stencil) | — | 917.373 | — | 1.301 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pixel loop) | A100 | 1,190.499 | 165.619 | 1,356.118 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 188.684 | 160.770 | 349.454 | 0 | 0 |
    | Parakeet (per-pixel loop) | 32-core CPU | 1,831.947 | 0.000 | 1,831.947 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 240.315 | 0.000 | 240.315 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (materialized cost matrix) | 3.479 | 17.942 | 2.556 | 0.471 |
| Parakeet (streaming O(N) memory) | 42.630 | 89.190 | 0.616 | 0.593 |
| PyTorch (CUDA eager) | 15.648 | — | 0.229 | — |
| PyTorch (CUDA torch.compile) | 3.331 | — | 0.715 | — |
| JAX (CUDA jit) | 5.123 | — | 0.451 | — |
| Numba (parallel online) | — | 305.402 | — | 1.958 |
| PyTorch (cdist + logsumexp) | — | 150.927 | — | 0.148 |
| PyTorch (torch.compile) | — | 55.163 | — | 1.071 |
| JAX (jit + logsumexp) | — | 76.465 | — | 0.206 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (materialized cost matrix) | A100 | 1,655.686 | 878.467 | 2,534.153 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | A100 | 284.674 | 273.976 | 558.650 | 0 | 0 |
    | Parakeet (materialized cost matrix) | 32-core CPU | 449.525 | 0.000 | 449.525 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | 32-core CPU | 499.420 | 0.000 | 499.420 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-trajectory loop) | 5.292 | 76.056 | 0.192 | 0.224 |
| Parakeet (array expressions) | 6.775 | 75.840 | 0.340 | 0.323 |
| PyTorch (CUDA eager) | 454.368 | — | 0.471 | — |
| PyTorch (CUDA torch.compile) | 20.521 | — | 1.556 | — |
| JAX (CUDA jit) | 10.972 | — | 0.232 | — |
| Numba (parallel) | — | 366.191 | — | 0.812 |
| PyTorch (vectorized RK4) | — | 4,568.365 | — | 5.618 |
| PyTorch (torch.compile) | — | 68.718 | — | 1.614 |
| JAX (jit + fori_loop) | — | 436.117 | — | 0.501 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-trajectory loop) | A100 | 93.119 | 89.637 | 182.756 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 168.752 | 159.068 | 327.819 | 0 | 0 |
    | Parakeet (per-trajectory loop) | 32-core CPU | 146.788 | 0.000 | 146.788 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 243.816 | 0.000 | 243.816 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused single-pass) | 7.911 | 36.152 | 0.651 | 0.287 |
| Parakeet (autodiff) | 31.739 | 37.740 | 0.589 | 1.115 |
| Parakeet (closed-form grad) | 27.516 | 38.456 | 0.448 | 0.372 |
| PyTorch (CUDA autograd) | 38.920 | — | 0.108 | — |
| PyTorch (CUDA torch.compile) | 13.308 | — | 3.496 | — |
| JAX (CUDA jit + value_and_grad) | 8.348 | — | 1.112 | — |
| NumPy (vectorized GD) | — | 183.468 | — | 0.224 |
| Numba (parallel) | — | 36.886 | — | 1.075 |
| PyTorch (autograd GD) | — | 98.210 | — | 0.201 |
| PyTorch (torch.compile) | — | 66.996 | — | 1.536 |
| JAX (jit + value_and_grad) | — | 353.248 | — | 0.466 |
| scikit-learn (L-BFGS solver) | — | 112.006 | — | 0.102 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused single-pass) | A100 | 240.346 | 383.522 | 623.868 | 0 | 0 |
    | Parakeet (autodiff) | A100 | 256.656 | 288.258 | 544.914 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 206.990 | 203.762 | 410.752 | 2 | 0 |
    | Parakeet (fused single-pass) | 32-core CPU | 244.915 | 0.000 | 244.915 | 0 | 0 |
    | Parakeet (autodiff) | 32-core CPU | 1,075.384 | 0.000 | 1,075.384 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 323.812 | 0.000 | 323.812 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-node loop) | 3.845 | 8.601 | 0.335 | 1.195 |
| Parakeet (comprehension) | 4.119 | 6.884 | 0.312 | 0.146 |
| JAX (sorted segment sum) | 7.905 | — | 0.206 | — |
| CuPy (CSR SpMV) | 6.469 | — | 9.755 | — |
| PyTorch (CUDA sparse CSR mm) | 3.208 | — | 0.011 | — |
| SciPy (scipy.sparse CSR) | — | 55.197 | — | 0.062 |
| Numba (parallel) | — | 6.180 | — | 1.250 |
| PyTorch (sparse CSR mm) | — | 11.323 | — | 0.083 |
| JAX (jit segment_sum) | — | 83.426 | — | 0.148 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-node loop) | A100 | 213.455 | 106.899 | 320.354 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 199.585 | 98.262 | 297.848 | 1 | 0 |
    | Parakeet (per-node loop) | 32-core CPU | 1,064.045 | 0.000 | 1,064.045 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 136.551 | 0.000 | 136.551 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pair DP) | 0.661 | 2.186 | 0.391 | 0.167 |
| JAX (batched anti-diagonals) | 4.642 | 61.257 | 0.141 | 0.455 |
| PyTorch (CUDA anti-diagonals) | 78.190 | — | 0.103 | — |
| PyTorch (CUDA torch.compile) | 10.028 | — | 1.849 | — |
| Numba (parallel) | — | 1.739 | — | 0.717 |
| NumPy (anti-diagonal batched) | — | 535.541 | — | 0.534 |
| PyTorch (anti-diagonal batched) | — | 117.115 | — | 0.120 |
| PyTorch (torch.compile) | — | 12.917 | — | 2.445 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pair DP) | A100 | 180.624 | 204.031 | 384.655 | 0 | 0 |
    | Parakeet (per-pair DP) | 32-core CPU | 162.763 | 0.000 | 162.763 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-sequence DP) | 1.204 | 0.545 | 0.491 | 0.203 |
| JAX (jit + lax.scan) | 3.671 | 27.714 | 0.360 | 0.111 |
| PyTorch (CUDA batched vectorized) | 15.049 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.177 | — | 1.314 | — |
| NumPy (batched vectorized) | — | 472.455 | — | 0.480 |
| Numba (parallel) | — | 1.618 | — | 1.075 |
| PyTorch (batched vectorized) | — | 38.376 | — | 0.039 |
| PyTorch (torch.compile) | — | 22.723 | — | 0.836 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-sequence DP) | A100 | 206.765 | 275.928 | 482.693 | 0 | 0 |
    | Parakeet (per-sequence DP) | 32-core CPU | 200.084 | 0.000 | 200.084 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 0.951 | 46.221 | 2.045 | 1.822 |
| Parakeet (comprehension) | 0.953 | 51.462 | 0.183 | 0.168 |
| Parakeet (elementwise map) | 0.945 | 46.270 | 0.187 | 0.158 |
| PyTorch (eager) | 7.543 | 584.693 | 0.082 | 0.610 |
| PyTorch (torch.compile) | 1.010 | 25.942 | 3.432 | 2.192 |
| JAX (jit) | 1.162 | 46.778 | 0.231 | 0.102 |
| NumPy (broadcast) | — | 1,781.413 | — | 1.839 |
| Numba (parallel) | — | 52.162 | — | 0.831 |
| Numba (1T) | — | 906.477 | — | 1.105 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,912.780 | 108.270 | 2,021.050 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 80.522 | 97.663 | 178.185 | 0 | 0 |
    | Parakeet (elementwise map) | A100 | 82.418 | 100.017 | 182.435 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,658.598 | 0.000 | 1,658.598 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 122.043 | 0.000 | 122.043 | 0 | 0 |
    | Parakeet (elementwise map) | 32-core CPU | 117.119 | 0.000 | 117.119 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (2D grid map) | 1.249 | 54.929 | 0.168 | 0.056 |
| Parakeet (comprehension) | 1.391 | 54.376 | 0.213 | 0.141 |
| PyTorch (eager) | 345.185 | 14,781.091 | 0.379 | 15.010 |
| PyTorch (torch.compile) | 58.998 | 3,779.957 | 0.773 | 4.566 |
| JAX (jit) | 62.021 | 1,589.849 | 0.164 | 1.613 |
| NumPy (vectorized) | — | 30,004.700 | — | 29.795 |
| Numba (parallel) | — | 128.874 | — | 0.867 |
| Numba (1T) | — | 1,658.606 | — | 1.823 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (2D grid map) | A100 | 76.792 | 86.233 | 163.025 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 124.424 | 83.579 | 208.003 | 0 | 0 |
    | Parakeet (2D grid map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 83.642 | 0.000 | 83.642 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-body loop) | 0.376 | 2.207 | 0.343 | 0.003 |
| Parakeet (array expressions) | 0.388 | 5.715 | 0.339 | 0.128 |
| Parakeet (comprehension) | 0.436 | 5.459 | 0.336 | 0.138 |
| PyTorch (eager) | 16.969 | 2,333.609 | 0.033 | 2.248 |
| PyTorch (torch.compile) | 1.895 | 42.557 | 7.760 | 3.769 |
| JAX (jit) | 2.087 | 4,084.254 | 0.233 | 4.124 |
| NumPy (broadcast) | — | 7,558.619 | — | 7.577 |
| Numba (parallel) | — | 16.363 | — | 0.430 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-body loop) | A100 | 119.011 | 218.291 | 337.302 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 119.847 | 213.444 | 333.291 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 134.904 | 196.121 | 331.026 | 0 | 0 |
    | Parakeet (per-body loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 120.887 | 0.000 | 120.887 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 130.744 | 0.000 | 130.744 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array slicing) | 1.963 | 2.527 | 0.347 | 0.199 |
| Parakeet (per-cell loop) | 2.126 | 2.564 | 0.301 | 0.185 |
| Parakeet (comprehension) | 2.173 | 2.460 | 0.324 | 0.189 |
| PyTorch (eager) | 8.291 | 251.735 | 0.009 | 0.259 |
| PyTorch (torch.compile) | 1.662 | 3.528 | 0.722 | 0.760 |
| JAX (jit) | 8.892 | 322.541 | 0.098 | 0.364 |
| NumPy (slicing) | — | 566.126 | — | 0.528 |
| Numba (parallel) | — | 6.056 | — | 0.430 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array slicing) | A100 | 145.339 | 194.636 | 339.975 | 0 | 0 |
    | Parakeet (per-cell loop) | A100 | 138.805 | 154.911 | 293.716 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 151.146 | 165.805 | 316.951 | 1 | 0 |
    | Parakeet (array slicing) | 32-core CPU | 193.025 | 0.000 | 193.025 | 0 | 0 |
    | Parakeet (per-cell loop) | 32-core CPU | 179.798 | 0.000 | 179.798 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 182.429 | 0.000 | 182.429 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (prefix scan) | 2.171 | 15.412 | 0.290 | 0.007 |
| Parakeet (SciPy lfilter) | 2.173 | 17.096 | 0.300 | 0.120 |
| PyTorch (parallel scan) | 2.110 | 45.641 | 0.080 | 0.043 |
| PyTorch (torch.compile) | 1.782 | 20.359 | 1.589 | 1.488 |
| JAX (associative_scan) | 3.795 | 88.917 | 1.846 | 0.622 |
| SciPy (lfilter) | — | 222.086 | — | 0.221 |
| Numba (1T) | — | 154.988 | — | 0.263 |
| Numba (parallel) | — | 103.737 | — | 1.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (prefix scan) | A100 | 81.735 | 202.208 | 283.943 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 92.226 | 201.482 | 293.708 | 0 | 0 |
    | Parakeet (prefix scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 106.157 | 0.000 | 106.157 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 2.916 | 26.363 | 0.714 | 0.283 |
| Parakeet (comprehension) | 2.876 | 27.099 | 0.776 | 0.279 |
| PyTorch (cdist + scatter) | 4.960 | 185.056 | 0.028 | 0.202 |
| PyTorch (torch.compile) | 2.071 | 132.359 | 1.943 | 1.722 |
| JAX (jit) | 4.958 | 42.170 | 0.642 | 0.089 |
| NumPy (matmul + add.at) | — | 691.661 | — | 0.683 |
| Numba (parallel) | — | 50.803 | — | 2.292 |
| scikit-learn (KMeans, 1 iter) | — | 152.602 | — | 0.205 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 284.351 | 417.597 | 701.948 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 287.513 | 476.294 | 763.807 | 7 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 253.413 | 0.000 | 253.413 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 245.248 | 0.000 | 245.248 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v2.2.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.832 | 0.371 | 0.454 | 0.245 |
| Parakeet (full traceback) | 36.438 | 0.759 | 0.590 | 0.372 |
| Parakeet (Biotite sequences to score) | 12.211 | 2.354 | 0.534 | 0.331 |
| CuPy RawKernel (Gotoh affine DP) | 4.953 | — | 0.113 | — |
| Biopython (C PairwiseAligner) | — | 13.161 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.366 | — | 0.023 |
| parasail (C SIMD) | — | 9.853 | — | 0.010 |
| Numba (parallel) | — | 0.330 | — | 1.132 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 250.330 | 187.717 | 438.048 | 0 | 0 |
    | Parakeet (full traceback) | A100 | 353.878 | 190.941 | 544.819 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 326.987 | 188.273 | 515.260 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 242.184 | 0.000 | 242.184 | 0 | 0 |
    | Parakeet (full traceback) | 32-core CPU | 368.314 | 0.000 | 368.314 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 326.625 | 0.000 | 326.625 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.581 | 0.275 | 0.404 | 1.105 |
| Parakeet (naive DP) | 22.699 | 3.254 | 0.320 | 0.132 |
| Parakeet (list[str] to result) | 2.215 | 0.669 | 0.486 | 0.176 |
| Parakeet (pandas Arrow strings to result) | 2.299 | 0.666 | 0.262 | 0.173 |
| CuPy RawKernel (Myers 64-bit) | 0.261 | — | 0.163 | — |
| edlib (C++ Myers) | — | 6.234 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.799 | — | 0.005 |
| Numba (parallel) | — | 0.346 | — | 1.555 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 194.446 | 185.389 | 379.835 | 0 | 0 |
    | Parakeet (naive DP) | A100 | 155.493 | 134.185 | 289.679 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 265.173 | 210.892 | 476.065 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 250.764 | 1.441 | 252.206 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 985.455 | 0.000 | 985.455 | 0 | 0 |
    | Parakeet (naive DP) | 32-core CPU | 127.130 | 0.000 | 127.130 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 173.301 | 0.000 | 173.301 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 170.580 | 0.000 | 170.580 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.226 | 0.950 | 0.720 | 0.814 |
| PyTorch (float32) | 0.889 | 8.146 | 0.145 | 0.053 |
| PyTorch (torch.compile float32) | 0.838 | 3.440 | 3.422 | 2.067 |
| JAX (jit float32) | 0.398 | 11.104 | 1.612 | 0.075 |
| RDKit (C++ BulkTanimoto) | — | 287.247 | — | 0.291 |
| Numba (parallel) | — | 6.004 | — | 0.681 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 159.612 | 552.476 | 712.088 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 810.526 | 0.000 | 810.526 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-structure map) | 0.637 | 0.313 | 3.179 | 1.685 |
| Parakeet (comprehension) | 0.789 | 0.341 | 3.404 | 0.679 |
| Parakeet (Biotite atoms to result) | 2.583 | 1.166 | 3.179 | 0.641 |
| PyTorch (batched SVD) | 2.385 | 7.737 | 0.921 | 0.011 |
| JAX (jit batched SVD) | 1.441 | 3.430 | 0.886 | 0.133 |
| NumPy (batched SVD) | — | 24.952 | — | 0.027 |
| Biotite (batched f32) | — | 22.869 | — | 0.025 |
| Numba (parallel) | — | 12.009 | — | 2.998 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-structure map) | A100 | 394.119 | 2,772.853 | 3,166.972 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 408.813 | 2,983.751 | 3,392.564 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 433.513 | 2,726.015 | 3,159.528 | 0 | 0 |
    | Parakeet (per-structure map) | 32-core CPU | 1,681.626 | 0.000 | 1,681.626 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 676.674 | 0.000 | 676.674 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 635.136 | 0.000 | 635.136 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel pileup) | 0.452 | 3.899 | 0.345 | 0.152 |
| PyTorch (scatter_add) | 0.289 | 34.791 | 0.006 | 0.035 |
| JAX (jit scatter) | 0.428 | 30.901 | 0.075 | 0.067 |
| NumPy (6× bincount) | — | 46.710 | — | 0.050 |
| Numba (1T) | — | 18.717 | — | 0.221 |
| Numba (parallel) | — | 30.881 | — | 2.106 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel pileup) | A100 | 138.441 | 200.170 | 338.611 | 0 | 0 |
    | Parakeet (parallel pileup) | 32-core CPU | 142.265 | 0.000 | 142.265 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-chain loop) | 0.140 | 0.329 | 0.284 | 0.144 |
| Parakeet (comprehension) | 0.145 | 0.406 | 0.416 | 0.170 |
| Parakeet (array expressions) | 0.336 | 0.585 | 1.083 | 0.708 |
| Parakeet (Biotite atoms to result) | 2.934 | 2.021 | 1.874 | 0.978 |
| PyTorch (vectorized) | 0.474 | 208.977 | 0.007 | 0.194 |
| PyTorch (torch.compile) | 0.110 | 0.408 | 1.962 | 1.606 |
| JAX (jit) | 0.196 | 2.629 | 0.445 | 0.099 |
| NumPy (broadcast) | — | 36.306 | — | 0.048 |
| Biotite (dihedral) | — | 37.675 | — | 0.038 |
| Numba (parallel) | — | 0.363 | — | 1.168 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-chain loop) | A100 | 149.239 | 127.912 | 277.150 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 247.350 | 160.862 | 408.212 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 693.438 | 372.212 | 1,065.650 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,325.975 | 525.252 | 1,851.227 | 0 | 0 |
    | Parakeet (per-chain loop) | 32-core CPU | 141.547 | 0.000 | 141.547 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 166.750 | 0.000 | 166.750 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 703.208 | 0.000 | 703.208 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 970.103 | 0.000 | 970.103 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (cell list) | 2.366 | 0.421 | 1.456 | 0.355 |
| Parakeet (comprehension) | 2.021 | 0.685 | 0.310 | 0.108 |
| Parakeet (pair filter) | 1.930 | 1.580 | 0.412 | 0.096 |
| Parakeet (Biotite atoms to result) | 4.158 | 2.083 | 0.332 | 0.115 |
| PyTorch (cdist + nonzero) | 1.092 | 101.106 | 0.044 | 0.095 |
| JAX (jit pairwise + nonzero) | 7.788 | 223.467 | 1.315 | 0.568 |
| SciPy (cKDTree.query_pairs) | — | 5.370 | — | 0.006 |
| Biotite (CellList) | — | 6.676 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.150 | — | 0.978 |
| SciPy (cdist full matrix) | — | 105.874 | — | 0.109 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (cell list) | A100 | 445.570 | 995.405 | 1,440.975 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 140.046 | 163.273 | 303.318 | 1 | 0 |
    | Parakeet (pair filter) | A100 | 148.256 | 256.078 | 404.334 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 156.142 | 165.425 | 321.568 | 2 | 0 |
    | Parakeet (cell list) | 32-core CPU | 352.183 | 0.000 | 352.183 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 105.474 | 0.000 | 105.474 | 0 | 0 |
    | Parakeet (pair filter) | 32-core CPU | 92.625 | 0.000 | 92.625 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 109.493 | 0.000 | 109.493 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling hash) | 2.118 | 3.002 | 0.346 | 0.136 |
| Parakeet (read comprehension) | 3.247 | 3.706 | 0.502 | 0.157 |
| Parakeet (FASTQ text pairs to result) | 8.589 | 7.564 | 0.335 | 0.138 |
| CuPy RawKernel (rolling 21-mer) | 0.678 | — | 1.228 | — |
| Numba (parallel rolling) | — | 90.929 | — | 2.734 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling hash) | A100 | 168.541 | 170.190 | 338.731 | 2 | 0 |
    | Parakeet (read comprehension) | A100 | 217.780 | 274.001 | 491.781 | 3 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 186.716 | 132.688 | 319.405 | 3 | 0 |
    | Parakeet (rolling hash) | 32-core CPU | 129.828 | 0.000 | 129.828 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 149.972 | 0.000 | 149.972 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 126.894 | 0.000 | 126.894 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.652 | 0.434 | 0.807 | 0.334 |
| Parakeet (list[str] to result) | 8.649 | 1.482 | 0.231 | 0.153 |
| CuPy RawKernel (unitig scoring) | 3.295 | — | 0.227 | — |
| Numba (same unitig scoring, parallel) | — | 0.587 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 440.368 | 344.249 | 784.617 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 90.190 | 126.135 | 216.324 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 328.456 | 0.000 | 328.456 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 148.608 | 0.000 | 148.608 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 9.841 | 3.295 | 0.849 | 0.396 |
| Parakeet (k-mer + EM) | 13.934 | 20.231 | 0.681 | 0.377 |
| Parakeet (list[str] to abundance) | 29.600 | 15.093 | 0.856 | 0.474 |
| CuPy RawKernel (rolling EC + EM) | 5.898 | — | 1.173 | — |
| Numba (parallel EC + EM) | — | 9.692 | — | 3.834 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 593.622 | 227.165 | 820.788 | 2 | 0 |
    | Parakeet (k-mer + EM) | A100 | 429.007 | 173.233 | 602.240 | 3 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 642.135 | 160.592 | 802.726 | 10 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 387.237 | 0.000 | 387.237 | 0 | 0 |
    | Parakeet (k-mer + EM) | 32-core CPU | 352.961 | 0.000 | 352.961 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 451.273 | 0.000 | 451.273 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (staged pipeline) | 30.532 | 1.248 | 3.346 | 1.897 |
| Parakeet (joint pipeline) | 23.825 | 1.242 | 1.602 | 0.726 |
| CuPy RawKernel (partition + assemble + translate) | 9.445 | — | 0.434 | — |
| Numba (parallel, 32T) | — | 41.986 | — | 10.168 |
| isovar (openvax Python) | — | 8,402.212 | — | 8.484 |
| Python (pure reference) | — | 1,866.511 | — | 1.876 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (staged pipeline) | A100 | 2,073.391 | 821.884 | 2,895.275 | 0 | 0 |
    | Parakeet (joint pipeline) | A100 | 1,026.952 | 517.540 | 1,544.491 | 3 | 0 |
    | Parakeet (staged pipeline) | 32-core CPU | 1,765.240 | 0.000 | 1,765.240 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 716.321 | 0.000 | 716.321 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array scatter) | 0.494 | 2.007 | 0.468 | 0.968 |
| Parakeet (pandas, dense keys) | 0.658 | 1.829 | 0.428 | 0.323 |
| Parakeet (SeriesGroupBy .agg) | 0.676 | 1.980 | 0.165 | 0.199 |
| Parakeet (pandas, dynamic keys) | 2.288 | 3.712 | 0.792 | 0.389 |
| Parakeet (direct pd.DataFrame) | 22.051 | 4.306 | 0.402 | 0.263 |
| cuDF (GPU) | 11.201 | — | 0.124 | — |
| pandas (eager) | — | 145.150 | — | 0.155 |
| Polars | — | 18.741 | — | 0.036 |
| DuckDB | — | 6.318 | — | 0.014 |
| Numba (parallel) | — | 17.992 | — | 1.864 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array scatter) | A100 | 189.698 | 252.701 | 442.399 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 163.488 | 256.813 | 420.300 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 155.843 | 1.662 | 157.505 | 6 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 357.043 | 415.971 | 773.014 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 358.914 | 5.481 | 364.395 | 22 | 0 |
    | Parakeet (array scatter) | 32-core CPU | 845.047 | 0.000 | 845.047 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 317.542 | 0.000 | 317.542 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 193.061 | 0.000 | 193.061 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 379.918 | 0.000 | 379.918 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 251.122 | 0.000 | 251.122 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.721 | 6.183 | 1.948 | 1.511 |
| Parakeet (direct pd.DataFrame) | 30.687 | 7.059 | 1.385 | 0.832 |
| cuDF (GPU) | 8.089 | — | 0.017 | — |
| pandas (eager) | — | 204.623 | — | 0.210 |
| Polars | — | 22.047 | — | 0.025 |
| DuckDB | — | 6.969 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,549.441 | 365.394 | 1,914.835 | 13 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,318.773 | 7.554 | 1,326.328 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,490.812 | 0.000 | 1,490.812 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 815.562 | 0.000 | 815.562 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.601 | 2.797 | 0.751 | 0.317 |
| Parakeet (direct pd.DataFrame) | 14.010 | 4.683 | 0.477 | 0.288 |
| cuDF (GPU) | 18.217 | — | 0.057 | — |
| pandas (eager) | — | 60.915 | — | 0.069 |
| Polars | — | 22.573 | — | 0.047 |
| DuckDB | — | 4.762 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 447.781 | 281.191 | 728.972 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 439.728 | 5.319 | 445.047 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 307.377 | 0.000 | 307.377 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 274.569 | 0.000 | 274.569 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.350 | 3.914 | 0.186 | 0.128 |
| Parakeet (direct pd.DataFrame) | 22.457 | 4.802 | 0.150 | 0.125 |
| pandas (eager) | — | 40.145 | — | 0.048 |
| Polars | — | 20.105 | — | 0.029 |
| DuckDB | — | 34.336 | — | 0.063 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 97.160 | 81.959 | 179.119 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 100.156 | 0.522 | 100.678 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 118.945 | 0.000 | 118.945 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 116.767 | 0.000 | 116.767 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.923 | 3.332 | 0.927 | 0.533 |
| Parakeet (direct pd.Series) | 34.901 | 3.575 | 0.663 | 0.523 |
| cuDF (GPU) | 10.536 | — | 0.079 | — |
| pandas (eager) | — | 206.302 | — | 0.205 |
| Polars | — | 97.789 | — | 0.145 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 540.444 | 372.004 | 912.448 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 544.683 | 4.644 | 549.327 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 522.725 | 0.000 | 522.725 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 514.240 | 0.000 | 514.240 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.026 | 8.407 | 1.116 | 0.494 |
| Parakeet (direct pd.Series) | 44.231 | 8.258 | 0.708 | 0.672 |
| cuDF (GPU) | 18.429 | — | 4.492 | — |
| pandas (eager) | — | 344.138 | — | 0.340 |
| Polars | — | 68.188 | — | 0.078 |
| Numba (1T) | — | 80.597 | — | 0.277 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 544.895 | 550.178 | 1,095.072 | 5 | 0 |
    | Parakeet (direct pd.Series) | A100 | 547.746 | 6.087 | 553.833 | 12 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 472.202 | 0.000 | 472.202 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 655.386 | 0.000 | 655.386 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.468 | 1.147 | 0.240 | 0.125 |
| Parakeet (direct pd.Series Arrow) | 10.961 | 1.344 | 0.138 | 0.086 |
| cuDF (GPU) | 2.408 | — | 0.008 | — |
| pandas (eager, object str) | — | 87.838 | — | 0.097 |
| pandas (eager, pyarrow str) | — | 90.535 | — | 0.097 |
| Polars | — | 102.421 | — | 0.113 |
| PyArrow (compute) | — | 83.577 | — | 0.087 |
| DuckDB | — | 83.115 | — | 0.081 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 116.903 | 116.471 | 233.375 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 118.748 | 0.851 | 119.599 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 119.940 | 0.000 | 119.940 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 80.678 | 0.000 | 80.678 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.747 | 7.928 | 0.557 | 0.164 |
| Parakeet (direct pd.Series Float64) | 20.790 | 14.934 | 0.236 | 0.133 |
| cuDF (GPU) | 9.167 | — | 0.021 | — |
| pandas (eager) | — | 302.309 | — | 0.305 |
| Polars | — | 65.579 | — | 0.090 |
| DuckDB | — | 109.758 | — | 0.135 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 189.335 | 357.131 | 546.466 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 188.443 | 2.518 | 190.961 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 152.288 | 0.000 | 152.288 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 115.461 | 0.000 | 115.461 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.607 | 7.327 | 0.350 | 0.145 |
| Parakeet (direct pd.DataFrame) | 18.933 | 8.004 | 0.214 | 0.140 |
| cuDF (GPU) | 12.265 | — | 0.610 | — |
| pandas (eager) | — | 224.745 | — | 0.229 |
| Polars | — | 319.282 | — | 0.325 |
| DuckDB | — | 10.371 | — | 0.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 182.257 | 158.662 | 340.919 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 186.080 | 0.910 | 186.990 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 134.032 | 0.000 | 134.032 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 129.186 | 0.000 | 129.186 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.222 | 0.782 | 0.178 | 0.118 |
| PyTorch (eager) | 0.753 | 28.975 | 0.047 | 0.084 |
| PyTorch (torch.compile) | 0.139 | 0.523 | 3.572 | 2.029 |
| JAX (jit) | 0.289 | 1.710 | 0.327 | 0.037 |
| Python class + NumPy (eager) | — | 85.286 | — | 0.082 |
| Numba (parallel) | — | 6.017 | — | 0.387 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 79.055 | 95.148 | 174.203 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 114.069 | 0.000 | 114.069 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.409 | 1.984 | 0.164 | 0.083 |
| Parakeet (Alphabet LUT) | 0.446 | 0.907 | 0.154 | 0.119 |
| Parakeet (loop) | 0.198 | 0.340 | 0.176 | 0.106 |
| PyTorch (eager) | 0.995 | 45.899 | 0.059 | 0.046 |
| PyTorch (torch.compile) | 0.187 | 9.589 | 0.437 | 0.744 |
| JAX (jit) | 0.231 | 48.608 | 0.169 | 0.062 |
| NumPy (broadcast) | — | 54.526 | — | 0.054 |
| Numba (parallel) | — | 0.179 | — | 0.342 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 74.033 | 86.049 | 160.082 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 73.912 | 77.092 | 151.004 | 0 | 0 |
    | Parakeet (loop) | A100 | 81.491 | 91.442 | 172.933 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 80.033 | 0.000 | 80.033 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 117.133 | 0.000 | 117.133 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 103.744 | 0.000 | 103.744 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.438 | 0.998 | 1.744 | 0.809 |
| Parakeet (native pandas inputs) | 5.092 | 1.187 | 0.007 | 0.001 |
| cuDF (GPU) | 24.823 | — | 0.027 | — |
| pandas (eager) | — | 3.062 | — | 0.004 |
| Polars | — | 6.465 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,343.322 | 366.371 | 1,709.693 | 14 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 802.613 | 0.000 | 802.613 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.050 | 0.082 | 0.235 | 0.124 |
| Parakeet (native pandas inputs) | 9.293 | 0.240 | 0.012 | 0.001 |
| cuDF (GPU) | 26.300 | — | 0.026 | — |
| pandas (eager) | — | 9.215 | — | 0.012 |
| Polars | — | 1.337 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 148.332 | 74.064 | 222.395 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 121.549 | 0.000 | 121.549 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.359 | 1.653 | 0.288 | 0.141 |
| Parakeet (native pandas input) | 22.806 | 2.510 | 0.026 | 0.003 |
| cuDF (GPU) | 4.167 | — | 0.006 | — |
| pandas (eager) | — | 60.704 | — | 0.091 |
| Polars | — | 3.577 | — | 0.005 |
| DuckDB | — | 12.595 | — | 0.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 96.253 | 184.552 | 280.805 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 136.635 | 0.000 | 136.635 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.637 | 0.150 | 0.605 | 0.308 |
| Parakeet (native categorical input) | 5.558 | 0.354 | 0.019 | 0.001 |
| cuDF (GPU) | 5.738 | — | 0.010 | — |
| pandas (eager) | — | 34.458 | — | 0.037 |
| Polars | — | 0.881 | — | 0.002 |
| DuckDB | — | 22.276 | — | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 451.077 | 132.666 | 583.743 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 304.043 | 0.000 | 304.043 | 0 | 0 |
    | Parakeet (native categorical input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

Open **Compilation during the first call** below a timing table to see
specialization, additional CUDA preparation and cache hits when recorded.
The combined value counts overlapping work once. Both phases are already
included in first-call time. A zero means the call did no measured work
in that phase. See [first-call timing](performance.md#first-call-and-reuse)
for definitions and [the timing API](api.md#parakeet.measure_compilation)
to measure your own workload.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.160 | 1.092 |
| Parakeet (comprehension) | 0.159 | 0.261 |
| Parakeet (parallel primitives) | 0.166 | 0.267 |
| Parakeet (mapped kernel) | 0.171 | 0.256 |
| Parakeet (for loop) | 0.165 | 0.259 |
| Numba (parallel) | 0.076 | 0.731 |
| Faiss (IndexFlatL2) | 0.047 | 0.001 |
| SciPy (cKDTree) | 2.105 | 0.003 |
| scikit-learn (brute) | 3.640 | 0.012 |
| PyKeOps | 0.070 | 5.393 |
| NumPy | 7.215 | 0.009 |
| PyTorch (cdist) | 58.090 | 0.055 |
| torch.compile | 0.135 | 3.101 |
| PyTorch (blocked GEMM) | 60.144 | 0.053 |
| torch.compile (blocked GEMM) | 14.989 | 0.124 |
| JAX jit (blocked GEMM) | 0.378 | 0.075 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 972.565 | 0.000 | 972.565 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 259.059 | 0.000 | 259.059 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 264.175 | 0.000 | 264.175 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 253.790 | 0.000 | 253.790 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 256.821 | 0.000 | 256.821 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.321 | 1.266 |
| Parakeet (nn helpers) | 0.317 | 0.088 |
| Parakeet (comprehension) | 0.096 | 0.330 |
| Parakeet (parallel primitives) | 0.329 | 0.083 |
| Parakeet (for loop) | 0.332 | 0.177 |
| Numba (parallel) | 5.993 | 1.153 |
| PyKeOps | 6.003 | 5.412 |
| SciPy (cdist) | 1.330 | 0.005 |
| NumPy | 7.787 | 0.008 |
| PyTorch (cdist) | 74.999 | 0.091 |
| torch.compile | 20.996 | 1.007 |
| PyTorch (blocked GEMM) | 80.993 | 0.079 |
| torch.compile (blocked GEMM) | 0.141 | 0.129 |
| JAX jit (blocked GEMM) | 0.741 | 0.051 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 1,262.836 | 0.000 | 1,262.836 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 84.661 | 0.000 | 84.661 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 327.525 | 0.000 | 327.525 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 80.500 | 0.000 | 80.500 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 174.255 | 0.000 | 174.255 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.840 | 0.036 |
| Parakeet (comprehension) | 0.876 | 0.002 |
| Parakeet (parallel primitives) | 1.014 | 0.002 |
| Parakeet (mapped kernel) | 0.769 | 0.002 |
| Parakeet (for loop) | 0.897 | 0.002 |
| Numba (parallel) | 3.457 | 0.010 |
| Faiss (IndexFlatL2) | 0.631 | 0.004 |
| SciPy (cKDTree) | 9.169 | 0.010 |
| scikit-learn (brute) | 114.046 | 0.126 |
| PyKeOps | 2.400 | 5.406 |
| NumPy | 314.040 | 0.313 |
| PyTorch (cdist) | 54.023 | 0.052 |
| torch.compile | 0.664 | 0.854 |
| PyTorch (blocked GEMM) | 311.542 | 0.276 |
| torch.compile (blocked GEMM) | 119.981 | 0.956 |
| JAX jit (blocked GEMM) | 3.190 | 0.057 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 32.823 | 0.000 | 32.823 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 1.599 | 0.003 |
| Parakeet (nn helpers) | 1.634 | 0.002 |
| Parakeet (comprehension) | 1.651 | 0.002 |
| Parakeet (parallel primitives) | 1.638 | 0.002 |
| Parakeet (for loop) | 3.509 | 0.005 |
| Numba (parallel) | 13.986 | 0.010 |
| PyKeOps | 4.938 | 5.482 |
| SciPy (cdist) | 76.960 | 0.074 |
| NumPy | 328.188 | 0.331 |
| PyTorch (cdist) | 81.961 | 0.146 |
| torch.compile | 44.957 | 1.023 |
| PyTorch (blocked GEMM) | 354.996 | 0.365 |
| torch.compile (blocked GEMM) | 143.999 | 1.127 |
| JAX jit (blocked GEMM) | 4.159 | 0.385 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.335 | 0.270 |
| Parakeet (nn helpers) | 0.374 | 0.095 |
| Parakeet (parallel primitives) | 0.387 | 0.333 |
| Numba (parallel) | 5.949 | 0.929 |
| NumPy | 5.336 | 0.017 |
| PyTorch SDPA | 169.338 | 0.263 |
| torch.compile | 169.293 | 0.233 |
| JAX jit (causal SDPA) | 1.055 | 0.070 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 266.735 | 0.000 | 266.735 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 92.417 | 0.000 | 92.417 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 330.150 | 0.000 | 330.150 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.688 | 0.231 |
| Parakeet (nn helpers) | 0.690 | 0.074 |
| Parakeet (parallel primitives) | 0.703 | 0.227 |
| Numba (parallel) | 50.099 | 0.597 |
| NumPy | 2.173 | 0.008 |
| PyTorch (cross_entropy) | 11.999 | 0.035 |
| torch.compile | 23.943 | 1.052 |
| JAX jit (blocked logsumexp) | 1.705 | 0.076 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 227.808 | 0.000 | 227.808 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 70.814 | 0.000 | 70.814 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 224.366 | 0.000 | 224.366 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parallel primitives) | 0.117 | 0.171 |
| Parakeet (comprehension) | 0.109 | 0.163 |
| Parakeet (array expressions) | 0.051 | 0.167 |
| Parakeet (for loop) | 0.054 | 0.165 |
| Numba (parallel) | 17.999 | 1.300 |
| Numba (serial) | 0.273 | 0.297 |
| NumPy | 0.716 | 0.001 |
| PyTorch (scatter_add) | 0.634 | 0.001 |
| torch.compile | 0.617 | 0.884 |
| JAX jit (segment sum) | 0.430 | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | 32-core CPU | 167.540 | 0.000 | 167.540 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 160.214 | 0.000 | 160.214 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 164.326 | 0.000 | 164.326 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 162.209 | 0.000 | 162.209 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v2.2.0 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine (sharded across three workers
on CPU and one worker on A100). Both hardware tiers run identical workload
shapes across all 85 registered workloads with symmetric device-agnostic
PyTorch (`eager` and `torch.compile`) and JAX (`jit`) comparators, alongside
Numba, Polars, DuckDB, PyArrow, CuPy RawKernels, cuDF, orjson, isovar, and
domain-specific libraries. Each arm runs five timed calls (with automatic
repeat capping when a single call exceeds 2 s), and pathological >50–100× slow
non-Parakeet stragglers are skipped at `suite` scale. A paired `PARAKEET_BLAS=0`
verification pass re-measures every Parakeet arm on the same machines.

In v1.55.0, oversized array, diverse, and FASTQ `suite` shapes were calibrated
toward ~5 ms best A100 latency while scientific, tree, tabular, and domain
suites were scaled up to `--scale suite` so both devices run realistic shapes.
All A100 stages run in a single unified CUDA 13 environment (`torch 2.16.0+cu132`,
`jax 0.12.2`, `cupy 14.3.0`, `cudf 26.12.00`).
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`0ae6fca74903`](https://github.com/iskandr/parakeet/commit/0ae6fca74903792f9bdbf8824cf38b94ad195d18).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-40GB · GCP `a2-highgpu-1g` in `us-central1-a` | 3.12.3 | 2.4.6 | 2.16.0+cu132 | 0.12.2 |
| 32-core CPU | 32 physical cores · GCP `n2-standard-64` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.16.0+cu132 | 0.12.2 |



### Backend failure & cross-backend parity audit

Parakeet and comparator arm failures (excluding expected baseline OOMs): **0**.

Cross-backend Parakeet parity gaps (succeeded on one backend, failed/missing on another): **0**.

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v2.2.0/benchmarks)

Run the registered suites on the indicated hardware with the following commands.

```bash
python -m benchmarks --device cuda --benchmarks all --scale suite --clean-cache --out-dir results/a100
python -m benchmarks --device cpu --threads 32 --benchmarks all --scale suite --clean-cache --out-dir results/cpu32
python -m benchmarks.gpu_pairwise_fold --output results/a100/pairwise.json
python -m benchmarks.release_comparison cpu results/cpu32/shape_reuse.json --scale release --all-tasks --threads 32 --repeats 11
```

Regenerate the figures and timing tables from the committed bundles with `python -m tools.render_release_benchmarks`.

### Multi-GPU architecture scaling (A100, H100, H200, B200) {#multi-gpu-architecture-scaling-a100-h100-h200-b200}

Identical unmodified Parakeet Python source was also measured on NVIDIA Hopper (`H100 80GB HBM3`, `H200 141GB HBM3e`, `sm_90a`) and Blackwell (`B200 180GB`, `sm_100a`) GPUs via Modal (`CUDA 12.9`, default `PARAKEET_BLAS=1` and pure-compiled `PARAKEET_BLAS=0`, `tests/test_cuda_hardware_agnostic.py` passing on all four GPUs) with zero architecture flags or user-code changes. On `sm_100a`, [`select_cuda_matrix_unit_backend`](https://github.com/iskandr/parakeet/blob/v2.2.0/parakeet/backends/kernel_lower_tiled.py) automatically promotes pipelined warp-specialized TMA + Lock-Free Split-K + hardware RTNE TF32 `tcgen05` + TMEM GEMMs and captures monolithic CUDA graphs for 1-CTA WS-TMA and non-cluster fallback kernels.

#### End-to-end nanoGPT training across GPU generations (TF32, median ms and first-call latency)

| Config &amp; GPU | Parakeet | Parakeet (`BLAS=0`) | Parakeet (`par.nn.Module`) | `torch.compile` | `torch.compile` SDPA | JAX `jit` |
|---|---:|---:|---:|---:|---:|---:|
| `small` · A100 (`sm_80`) | 2.50 (`4.74s`) | 2.25 (`4.38s`) | 2.89 (`4.90s`) | 4.37 (`6.19s`) | 4.62 (`10.63s`) | 1.88 (`18.44s`) |
| `small` · H100 (`sm_90a`) | 1.42 (`2.93s`) | 1.21 (`4.26s`) | 1.64 (`2.90s`) | 2.38 (`3.51s`) | 2.41 (`5.06s`) | 1.32 (`2.87s`) |
| `small` · H200 (`sm_90a`) | 1.93 (`3.56s`) | 1.57 (`5.07s`) | 2.15 (`3.58s`) | 3.29 (`4.44s`) | 3.23 (`6.38s`) | 2.19 (`3.54s`) |
| `small` · B200 (`sm_100a`) | 0.88 (`3.12s`) | 0.93 (`4.43s`) | 1.07 (`2.11s`) | 1.44 (`2.83s`) | 1.51 (`3.55s`) | 1.46 (`3.43s`) |
| `med` · A100 (`sm_80`) | 5.47 (`6.12s`) | 7.19 (`5.22s`) | 5.86 (`4.12s`) | 7.08 (`10.11s`) | 7.62 (`10.65s`) | 5.74 (`27.28s`) |
| `med` · H100 (`sm_90a`) | 2.77 (`3.75s`) | 3.54 (`3.85s`) | 3.10 (`2.86s`) | 3.81 (`5.38s`) | 3.83 (`5.69s`) | 3.48 (`4.55s`) |
| `med` · H200 (`sm_90a`) | 3.96 (`4.47s`) | 4.22 (`4.62s`) | 4.13 (`3.53s`) | 5.57 (`7.40s`) | 5.57 (`7.32s`) | 4.38 (`6.19s`) |
| `med` · B200 (`sm_100a`) | 2.13 (`2.95s`) | 2.71 (`2.67s`) | 2.28 (`2.19s`) | 2.38 (`3.97s`) | 3.11 (`4.73s`) | 4.18 (`6.26s`) |
| `large` · A100 (`sm_80`) | 17.47 (`5.50s`) | 25.69 (`5.04s`) | 19.43 (`5.47s`) | 16.29 (`17.18s`) | 17.36 (`12.67s`) | 20.75 (`30.81s`) |
| `large` · H100 (`sm_90a`) | 8.92 (`3.66s`) | 14.33 (`3.62s`) | 9.10 (`3.64s`) | 7.99 (`7.62s`) | 7.93 (`7.51s`) | 9.64 (`5.43s`) |
| `large` · H200 (`sm_90a`) | 8.80 (`4.16s`) | 14.29 (`4.26s`) | 8.96 (`4.14s`) | 7.86 (`9.99s`) | 7.93 (`9.43s`) | 8.47 (`6.58s`) |
| `large` · B200 (`sm_100a`) | 6.30 (`2.75s`) | 9.45 (`2.65s`) | 6.70 (`2.85s`) | 4.42 (`7.14s`) | 4.98 (`4.73s`) | 7.49 (`6.30s`) |

#### Cross-architecture Parakeet scaling (identical Python source, median ms)

| Workload | 32-core CPU | A100 (`sm_80`) | H100 (`sm_90a`) | H200 (`sm_90a`) | B200 (`sm_100a`) | B200 vs A100 |
|---|---:|---:|---:|---:|---:|---:|
| Exact 1-NN (`12k × 49k × 32`) | 111.70 | 9.59 | 4.63 | 4.49 | 3.35 | 2.87× |
| Gaussian RBF (`12k × 49k × 32`) | 49.11 | 12.36 | 6.12 | 6.16 | 7.12 | 1.73× |
| Causal Attention (`B8 H8 T1024 D64`) | 71.22 | 4.11 | 3.67 | 3.68 | 2.73 | 1.51× |
| Linear Cross-Entropy (`4096 × 256 × 8192`) | 138.76 | 13.65 | 6.93 | 7.10 | 7.28 | 1.87× |
| 2D Bilateral Filter (`3072², 13×13`) | 68.38 | 4.51 | 2.27 | 2.32 | 1.98 | 2.28× |
| Sinkhorn OT (`2048², 60 iters`) | 17.21 | 3.45 | 1.37 | 1.44 | 2.30 | 1.50× |
| Lorenz-63 RK4 (`1M × 500`) | 62.06 | 6.66 | 1.60 | 1.64 | 1.38 | 4.84× |
| L2 Logistic Regression (`100k × 128`, fused) | 39.71 | 7.85 | 5.75 | 5.69 | 5.88 | 1.34× |
| Ragged Grouped Products (`64 groups`) | 1.53 | 0.26 | 0.16 | 0.17 | 0.16 | 1.62× |
| JSON Structural Index (`~23 MB`) | 62.08 | 5.56 | 3.21 | 3.09 | 3.80 | 1.46× |
| NDJSON Columns (`~28 MB`) | 2.93 | 0.69 | 0.32 | 0.34 | 0.25 | 2.71× |
| Nested JSON Extract (`~23 MB`) | 64.85 | 7.29 | 4.74 | 5.48 | 4.77 | 1.53× |
| Isovar Assembly (`2k loci, 100k reads`) | 1.34 | 30.13 | 15.85 | 16.64 | 14.52 | 2.07× |

*Note on Modal H100/H200/B200 environment:* Modal containers used CUDA 12.9 (`torch 2.11.0+cu128`, `cupy 14.3.0`, `jax 0.12.2`); non-Parakeet `faiss-gpu-cu12` (`SIGABRT` on Hopper/Blackwell gVisor) and `torch-cdist` on `nn` (pre-2.15 TF32 `cdist` tolerance) failed inside that container while passing cleanly on GCP A100 (`torch 2.16.0+cu132`, 0 failures across all 85 workloads). All Parakeet arms passed with 0 failures on all five tiers. Full H100/H200/B200 bundles are included in `parakeet-v2.1.0-benchmarks.tar.gz` on the GitHub release.

## 17. Distributive index-network planning

These runs compare the same source program with planning enabled and disabled, alongside explicitly factored JAX programs. The Boolean workload tests whether any two-edge path reaches a terminal node. The integer workload minimizes the largest edge or terminal cost along such a path.

The chain selects four matrix-vector products. The planner minimizes scalar iterations and then the largest temporary. The measured wall time also includes memory access, parallel scheduling and launch overhead.

The projected-moments workload compares direct PTX and NVRTC on the same column-reduction schedule. It checks both outputs against float64 references, records synchronized first calls and warmed samples, and verifies the selected compiler for each kernel. An earlier candidate reused a PTX specialization for the NVRTC call. Its timings were discarded. The CPU tensor stage of that candidate also reported an eager PyTorch projection mismatch in 11 of 1,024 rows. [CPU projection investigation](https://github.com/iskandr/parakeet/issues/194)

The typed recurrent projection runs one shape-checked graph through native Parakeet and through StableHLO on JAX PJRT. Its six iterations use float32 operands. The first A100 candidate accepted the default backend contraction precision, and 14,498 of 16,384 results exceeded the reference tolerance. The published run requests the highest operand precision, verifies the exported loop and contraction, and checks both implementations against the same float64 recurrence.

<!-- measurements index_networks -->

### Four matrix factors and one vector (width 2,048)

![Four matrix factors and one vector (width 2,048)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.167 | 0.761 | 1.516 | 1.052 |
| Parakeet (source order) | 0.172 | 0.525 | 0.150 | 0.068 |
| JAX jit (factored) | 0.216 | 1.547 | 0.179 | 0.047 |
| PyTorch (factored) | 0.103 | 0.200 | 0.071 | 0.024 |
| PyTorch (torch.compile) | 0.109 | 0.207 | 3.030 | 2.114 |
| Numba (factored) | — | 0.195 | — | 0.631 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,174.799 | 315.444 | 1,490.243 | 0 | 0 |
    | Parakeet (source order) | A100 | 142.155 | 0.947 | 143.102 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 925.280 | 0.000 | 925.280 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 64.862 | 0.000 | 64.862 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.113 | 0.028 | 0.463 | 0.170 |
| Parakeet (source order) | 3.454 | 0.096 | 0.366 | 0.098 |
| JAX jit (factored) | 0.122 | 0.216 | 0.153 | 0.037 |
| PyTorch (factored) | 0.070 | 0.092 | 0.029 | 0.002 |
| PyTorch (torch.compile) | 0.070 | 0.100 | 0.543 | 0.852 |
| Numba (parallel) | — | 0.039 | — | 0.607 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 107.875 | 348.903 | 456.777 | 0 | 0 |
    | Parakeet (source order) | A100 | 89.030 | 269.921 | 358.950 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 167.519 | 0.000 | 167.519 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 95.989 | 0.000 | 95.989 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.116 | 0.042 | 1.372 | 0.653 |
| Parakeet (source order) | 6.081 | 1.823 | 0.417 | 0.101 |
| JAX jit (factored) | 0.124 | 0.689 | 0.136 | 0.040 |
| PyTorch (factored) | 0.065 | 0.098 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.071 | 0.036 | 0.420 | 0.705 |
| Numba (parallel) | — | 0.030 | — | 0.794 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 989.991 | 376.033 | 1,366.024 | 0 | 0 |
    | Parakeet (source order) | A100 | 90.772 | 315.582 | 406.354 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 650.929 | 0.000 | 650.929 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 96.780 | 0.000 | 96.780 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.578 | 6.002 | 0.272 | 0.080 |
| Parakeet (separate projections) | 1.579 | 6.393 | 0.157 | 0.076 |
| JAX jit (factored) | 1.778 | 21.496 | 7.432 | 0.090 |
| PyTorch (factored) | 1.518 | 12.465 | 0.004 | 0.009 |
| PyTorch (torch.compile) | 1.550 | 11.708 | 0.678 | 0.736 |
| Numba (factored) | — | 12.499 | — | 0.690 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 116.526 | 3.819 | 120.346 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 132.957 | 10.067 | 143.024 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 69.069 | 0.000 | 69.069 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 64.611 | 0.000 | 64.611 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.164 | 0.407 | 0.145 | 0.126 |
| Parakeet (NVRTC) | 0.164 | Not run on this backend | 0.115 | — |
| JAX jit | 0.180 | 0.487 | 0.142 | 0.015 |
| PyTorch (eager) | 0.294 | 6.742 | 0.014 | 0.007 |
| PyTorch (torch.compile) | 0.108 | 0.510 | 0.566 | 0.773 |
| Numba (parallel) | — | 5.875 | — | 0.605 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 82.478 | 58.663 | 141.141 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 19.804 | 91.772 | 111.576 | 0 | 0 |
    | Parakeet | 32-core CPU | 122.567 | 0.000 | 122.567 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.631 | 1.640 | 1.451 | 1.186 |
| JAX jit (sorted segment reductions) | 1.219 | 33.082 | 0.397 | 0.264 |
| PyTorch (scatter_reduce + autograd) | 1.681 | 36.276 | 0.140 | 0.127 |
| Numba (parallel) | — | 7.403 | — | 1.561 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,150.968 | 274.894 | 1,425.861 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,061.964 | 0.000 | 1,061.964 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.112 | 3.794 | 0.321 | 0.005 |
| JAX jit (rolling hyperplane JVP) | 4.996 | 36.303 | 0.163 | 0.129 |
| PyTorch (rolling hyperplane JVP) | 244.585 | 185.715 | 0.244 | 0.181 |
| Numba (parallel wavefront JVP) | — | 7.007 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 153.796 | 154.060 | 307.856 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.966 | 2.496 | 0.351 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.751 | 11.077 | 0.178 | 0.125 |
| PyTorch (rolling hyperplanes) | 122.357 | 90.946 | 0.221 | 0.093 |
| Numba (parallel wavefront) | — | 3.534 | — | 0.997 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 128.359 | 195.805 | 324.164 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.708 | 0.253 | 1.416 | 0.974 |
| Parakeet (Arrow input) | 21.921 | 7.771 | 0.377 | 0.159 |
| cuDF (GPU Categorical) | 4.109 | — | 0.037 | — |
| pandas Categorical | — | 1.125 | — | 0.002 |
| PyArrow (compute) | — | 373.821 | — | 0.391 |
| Polars (Categorical) | — | 6.058 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,245.014 | 124.818 | 1,369.831 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 216.987 | 122.357 | 339.345 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 853.134 | 0.000 | 853.134 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 145.159 | 0.000 | 145.159 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.143 | 0.092 | 0.220 | 0.120 |
| JAX jit (static dictionary) | 0.163 | 0.491 | 0.080 | 0.047 |
| PyTorch (static dictionary) | 0.085 | 2.990 | 0.037 | 0.011 |
| PyTorch (torch.compile) | 0.086 | 5.601 | 3.072 | 2.147 |
| Numba (parallel) | — | 0.073 | — | 0.505 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 152.979 | 63.089 | 216.068 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 117.972 | 0.000 | 117.972 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.400 | 3.446 | 1.199 | 0.921 |
| JAX jit (packed gather) | 0.402 | 9.242 | 0.105 | 0.066 |
| PyTorch (packed gather) | 1.637 | 85.101 | 0.093 | 0.081 |
| PyTorch (torch.compile) | 0.283 | 2.325 | 3.260 | 2.032 |
| Numba (parallel) | — | 1.938 | — | 0.513 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,112.893 | 60.347 | 1,173.239 | 0 | 0 |
    | Parakeet | 32-core CPU | 792.424 | 0.000 | 792.424 | 0 | 0 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

The A100 module comparison checks every parameter gradient with zero host uploads and zero host downloads. Split reductions and their scalar cotangents stay on the device rather than copying through host memory.

<!-- measurements torch_interop -->

### float16 dense product (1024 × 1024 × 1024)

![float16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.323 | 1.922 | 0.284 | 0.131 |
| PyTorch matmul | 0.057 | 3,006.282 | 0.160 | 3.012 |
| torch.compile | 0.127 | 2,972.412 | 0.136 | 3.139 |
| JAX (jit) | 0.139 | 1.879 | 1.357 | 0.029 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 86.670 | 0.121 | 86.791 | 0 | 0 |
    | Parakeet | 32-core CPU | 126.120 | 0.000 | 126.120 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.335 | 0.593 | 0.108 | 0.108 |
| PyTorch matmul | 0.096 | 112.742 | 0.001 | 0.114 |
| torch.compile | 0.113 | 111.598 | 0.167 | 0.217 |
| JAX (jit) | 0.116 | 0.861 | 1.248 | 0.026 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 90.210 | 0.113 | 90.323 | 0 | 0 |
    | Parakeet | 32-core CPU | 103.919 | 0.000 | 103.919 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.340 | 1.913 | 0.169 | 0.104 |
| PyTorch matmul | 0.051 | 3.112 | 0.133 | 0.013 |
| torch.compile | 0.104 | 3.492 | 0.132 | 0.088 |
| JAX (jit) | 0.156 | 1.120 | 1.361 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 19.860 | 0.102 | 19.962 | 0 | 0 |
    | Parakeet | 32-core CPU | 98.797 | 0.000 | 98.797 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.333 | 0.327 | 0.033 | 0.109 |
| PyTorch matmul | 0.092 | 0.321 | 0.001 | 0.002 |
| torch.compile | 0.107 | 0.359 | 0.159 | 0.105 |
| JAX (jit) | 0.153 | 0.501 | 1.221 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 23.131 | 0.102 | 23.233 | 0 | 0 |
    | Parakeet | 32-core CPU | 106.003 | 0.000 | 106.003 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.676 | 2.849 | 0.003 | 0.265 |
| PyTorch eager | 0.501 | 5.706 | 0.001 | 0.004 |
| torch.compile | 0.478 | 1.424 | 1.379 | 1.641 |
| JAX (jit value_and_grad) | 0.270 | 2.736 | 0.206 | 0.070 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (compiled VJP) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (compiled VJP) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.164 | 10.367 | 7.769 | 3.353 |
| PyTorch eager | 6.924 | 10.153 | 0.008 | 0.011 |
| torch.compile | 2.931 | 4.532 | 5.514 | 4.745 |
| JAX (jit value_and_grad) | 1.264 | 19.043 | 61.723 | 0.722 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 897.312 | 897.312 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.504 | 2.024 | 2.739 | 1.279 |
| PyTorch eager | 0.252 | 0.738 | 0.091 | 0.005 |
| torch.compile | 0.276 | 0.849 | 4.171 | 3.111 |
| JAX (jit) | 0.383 | 1.258 | 8.738 | 0.037 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,127.902 | 461.428 | 2,589.330 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,150.971 | 0.000 | 1,150.971 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.701 | 1.498 | 1.512 | 1.008 |
| Parakeet (resident arrays) | 0.292 | 1.063 | 0.102 | 0.139 |
| xarray with CuPy | 0.769 | — | 0.303 | — |
| JAX (jit) | 0.234 | 34.389 | 0.438 | 0.084 |
| PyTorch (eager) | 0.490 | 13.931 | 0.043 | 0.018 |
| PyTorch (torch.compile) | 0.129 | 0.962 | 3.970 | 2.301 |
| xarray with NumPy | — | 69.564 | — | 0.070 |
| Numba (parallel) | — | 4.172 | — | 0.867 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,143.595 | 327.392 | 1,470.987 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 96.869 | 0.792 | 97.660 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 875.911 | 0.000 | 875.911 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 136.091 | 0.000 | 136.091 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.861 | 0.663 | 0.768 | 0.275 |
| Parakeet (resident arrays) | 0.110 | 0.031 | 0.271 | 0.168 |
| xarray with CuPy | 1.339 | — | 0.161 | — |
| JAX (jit) | 0.123 | 1.263 | 0.282 | 0.037 |
| PyTorch (eager) | 0.137 | 0.696 | 0.080 | 0.002 |
| PyTorch (torch.compile) | 0.058 | 0.858 | 1.252 | 0.825 |
| xarray with NumPy | — | 28.481 | — | 0.042 |
| Numba (parallel) | — | 0.022 | — | 0.568 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 413.028 | 344.129 | 757.157 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 103.821 | 162.940 | 266.761 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 271.720 | 0.000 | 271.720 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 165.965 | 0.000 | 165.965 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.473 | 0.374 | 0.434 | 0.166 |
| CuPy sparse | 1.121 | — | 0.933 | — |
| PyTorch (sparse CSR) | 0.324 | 0.513 | 0.082 | 0.005 |
| JAX (jit segment_sum) | 1.081 | 29.677 | 0.131 | 0.091 |
| SciPy sparse | — | 44.692 | — | 0.046 |
| Numba (parallel) | — | 0.340 | — | 1.103 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 256.040 | 170.001 | 426.041 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 162.564 | 0.000 | 162.564 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.590 | 1.237 | 0.413 | 0.209 |
| CuPy | 2.283 | — | 1.900 | — |
| Parakeet (Arrow batch to result) | 7.444 | 4.410 | 0.010 | 0.008 |
| PyTorch (eager) | 1.153 | 2.123 | 0.128 | 0.005 |
| JAX (jit) | 0.297 | 2.260 | 0.389 | 0.167 |
| NumPy | — | 4.543 | — | 0.008 |
| Numba (parallel) | — | 3.272 | — | 1.383 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 167.075 | 234.500 | 401.575 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 201.805 | 0.000 | 201.805 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.427 | 0.505 | 7.017 | 1.430 |
| CuPy | 1.912 | — | 0.928 | — |
| PyTorch (unique + bincount) | 2.332 | 4.196 | 0.142 | 0.010 |
| JAX (jit sort + segment_sum) | 1.643 | 7.936 | 0.143 | 0.176 |
| NumPy | — | 37.825 | — | 0.041 |
| Numba (parallel) | — | 0.288 | — | 2.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,946.563 | 468.911 | 2,415.475 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 1,306.558 | 0.000 | 1,306.558 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.403 | 0.761 | 2.169 | 1.317 |
| CuPy | 1.068 | — | 1.766 | — |
| PyTorch (eager) | 0.725 | 19.122 | 0.189 | 0.018 |
| JAX (jit) | 7.720 | 13.476 | 1.849 | 0.666 |
| NumPy | — | 60.630 | — | 0.065 |
| Numba (parallel) | — | 0.370 | — | 1.737 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,661.147 | 470.980 | 2,132.127 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,190.398 | 0.000 | 1,190.398 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.394 | 0.443 | 0.608 | 0.231 |
| CuPy | 0.563 | — | 1.086 | — |
| PyTorch (autograd) | 1.067 | 1.075 | 0.109 | 0.003 |
| JAX (jit value_and_grad) | 0.199 | 0.481 | 0.232 | 0.072 |
| NumPy | — | 2.973 | — | 0.003 |
| Numba (parallel) | — | 0.056 | — | 1.363 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 248.136 | 351.929 | 600.065 | 0 | 0 |
    | Parakeet | 32-core CPU | 226.191 | 0.000 | 226.191 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.227 | 0.339 | 1.470 | 0.183 |
| CuPy | 0.335 | — | 0.344 | — |
| PyTorch (eager) | 0.246 | 0.547 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.074 | 11.988 | 4.014 | 2.332 |
| JAX (jit) | 0.143 | 0.442 | 0.102 | 0.045 |
| NumPy | — | 1.939 | — | 0.002 |
| Numba (parallel) | — | 0.042 | — | 0.633 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,305.731 | 157.586 | 1,463.317 | 2 | 0 |
    | Parakeet | 32-core CPU | 180.347 | 0.000 | 180.347 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.422 | 0.639 | 0.539 | 0.380 |
| CuPy | 0.976 | — | 0.002 | — |
| PyTorch (autograd) | 1.312 | 1.754 | 0.003 | 0.120 |
| JAX (jit value_and_grad) | 0.214 | 1.031 | 0.167 | 0.091 |
| NumPy | — | 5.646 | — | 0.006 |
| Numba (parallel) | — | 0.077 | — | 1.120 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 271.016 | 258.922 | 529.939 | 2 | 0 |
    | Parakeet | 32-core CPU | 376.597 | 0.000 | 376.597 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.223 | 0.229 | 0.361 | 0.127 |
| CuPy | 0.131 | — | 0.358 | — |
| PyTorch (eager) | 0.105 | 0.281 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.104 | 0.076 | 0.725 | 0.726 |
| JAX (jit) | 0.127 | 0.132 | 0.415 | 0.036 |
| NumPy | — | 1.595 | — | 0.002 |
| Numba (parallel) | — | 23.991 | — | 2.616 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 126.861 | 137.770 | 264.631 | 0 | 0 |
    | Parakeet | 32-core CPU | 124.003 | 0.000 | 124.003 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.108 | 0.029 | 0.203 | 0.107 |
| RDKit bulk (CPU) | 0.142 | 0.093 | 0.000 | 0.001 |
| PyTorch (LUT popcount) | 0.296 | 0.417 | 0.034 | 0.001 |
| PyTorch (torch.compile) | 0.057 | 0.077 | 0.824 | 0.959 |
| JAX (jit popcount) | 0.121 | 0.033 | 0.074 | 0.051 |
| Numba (parallel) | — | 0.014 | — | 0.523 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 95.256 | 104.296 | 199.552 | 0 | 0 |
    | Parakeet | 32-core CPU | 104.220 | 0.000 | 104.220 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 49.961 | 30.307 | 0.051 | 0.032 |
| RDKit parse and bulk (CPU) | 31.156 | 19.290 | 0.032 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.259 | 1.489 | 1.320 | 1.053 |
| JAX ragged_dot | 1.086 | 35.154 | 7.219 | 0.086 |
| PyTorch (grouped matmul) | 1.921 | 2.405 | 0.033 | 0.012 |
| Numba (parallel) | — | 2.856 | — | 0.700 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,145.416 | 150.909 | 1,296.326 | 0 | 0 |
    | Parakeet | 32-core CPU | 920.591 | 0.000 | 920.591 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.222 | 0.236 | 0.166 | 0.110 |
| CuPy | 0.585 | — | 0.652 | — |
| PyTorch (eager) | 0.454 | 8.789 | 0.111 | 0.009 |
| PyTorch (torch.compile) | 0.332 | 5.767 | 3.438 | 2.473 |
| JAX (jit) | 0.307 | 4.906 | 0.125 | 0.061 |
| NumPy | — | 14.239 | — | 0.016 |
| Numba (parallel) | — | 0.125 | — | 0.595 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 101.191 | 59.542 | 160.733 | 0 | 0 |
    | Parakeet | 32-core CPU | 107.001 | 0.000 | 107.001 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.203 | 0.066 | 0.148 | 0.085 |
| CuPy | 0.395 | — | 0.218 | — |
| PyTorch (eager) | 0.288 | 5.327 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.321 | 5.373 | 0.301 | 0.677 |
| JAX (jit) | 0.268 | 3.863 | 0.054 | 0.044 |
| NumPy | — | 6.243 | — | 0.007 |
| Numba (parallel) | — | 0.155 | — | 0.340 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 79.643 | 64.793 | 144.436 | 0 | 0 |
    | Parakeet | 32-core CPU | 83.323 | 0.000 | 83.323 | 0 | 0 |

<!-- end measurements -->

## 28. Data-parallel JSON and NDJSON parsing

Three byte-level parsing workloads express `simdjson` / `gpJSON`-style parallel parsing purely in Parakeet's general data-parallel operators with zero parser-specific intrinsics: associative [`par.scan`](operators.md#scan) ([`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan)) for backslash-escape runs, XOR quote parity, and `{}`/`[]` nesting depth, [`IndexFilter`](ir-reference.md#parakeet.syntax.ir.IndexFilter) compaction for structural token indexes, and [`par.parfor`](operators.md#parfor) ([`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap)) over line/record spans for parallel columnar NDJSON and nested JSON field extraction. Every arm is verified element-for-element against Python's `json.loads` (and `structural_index_numpy` on Stage 1), running the exact same Parakeet Python functions on both 32-core CPU and NVIDIA CUDA. [Workloads and references](https://github.com/iskandr/parakeet/blob/v2.2.0/benchmarks/json_parsing.py)

<!-- measurements json_parsing -->

### JSON structural indexing (22.6 MB, 300,000 nested objects)

![JSON structural indexing (22.6 MB, 300,000 nested objects)](assets/release/json_parsing-structural_index.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural scan) | 5.561 | 57.153 | 1.743 | 1.111 |
| CuPy (vectorized) | 10.812 | — | 1.193 | — |
| PyTorch (CUDA vectorized) | 114.093 | — | 0.253 | — |
| JAX (jit associative_scan) | 8.167 | 229.505 | 5.180 | 0.511 |
| NumPy (vectorized) | — | 589.400 | — | 0.586 |
| PyTorch (vectorized) | — | 475.269 | — | 0.462 |
| Numba (serial scan) | — | 87.031 | — | 0.515 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural scan) | A100 | 1,183.433 | 528.177 | 1,711.610 | 0 | 0 |
    | Parakeet (structural scan) | 32-core CPU | 938.620 | 0.000 | 938.620 | 0 | 0 |

### NDJSON log to typed columns (27.7 MB, 500,000 records)

![NDJSON log to typed columns (27.7 MB, 500,000 records)](assets/release/json_parsing-ndjson_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel line parse) | 0.676 | 2.849 | 0.380 | 0.193 |
| CuPy RawKernel (parallel line parse) | 0.813 | — | 0.083 | — |
| cuDF (GPU read_json) | 31.957 | — | 0.114 | — |
| Python (json.loads) | — | 1,492.207 | — | 1.493 |
| orjson (loads) | — | 427.048 | — | 0.430 |
| pandas (read_json) | — | 759.105 | — | 0.781 |
| PyArrow (read_json) | — | 24.878 | — | 0.035 |
| Polars (read_ndjson) | — | 15.753 | — | 0.031 |
| Numba (parallel) | — | 18.309 | — | 2.753 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel line parse) | A100 | 208.125 | 161.693 | 369.818 | 0 | 0 |
    | Parakeet (parallel line parse) | 32-core CPU | 186.668 | 0.000 | 186.668 | 0 | 0 |

### Nested JSON array extraction (22.6 MB, 300,000 records)

![Nested JSON array extraction (22.6 MB, 300,000 records)](assets/release/json_parsing-nested_json.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural index + parse) | 7.316 | 61.444 | 0.707 | 0.438 |
| Python (json.loads + extract) | 882.681 | 620.959 | 0.879 | 0.622 |
| orjson (loads + extract) | 654.373 | 445.941 | 0.655 | 0.447 |
| pandas (json_normalize) | — | 2,334.955 | — | 2.200 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural index + parse) | A100 | 437.668 | 243.179 | 680.847 | 6 | 0 |
    | Parakeet (structural index + parse) | 32-core CPU | 371.217 | 0.000 | 371.217 | 0 | 0 |

<!-- end measurements -->
