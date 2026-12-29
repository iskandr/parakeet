# Release benchmarks

<a id="overview"></a>

Parakeet v2.1.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v2.1.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 9.591 | 111.696 | 1.556 | 1.301 |
| Parakeet (comprehension) | 9.929 | 111.692 | 0.129 | 0.375 |
| Parakeet (parallel primitives) | 9.911 | 113.023 | 0.590 | 0.381 |
| Parakeet (mapped kernel) | 9.901 | 112.517 | 0.125 | 0.373 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.996 | 394.482 | 0.192 | 0.402 |
| torch.compile | 4.880 | 217.845 | 9.057 | 15.463 |
| PyTorch (blocked GEMM) | 14.524 | 4,792.987 | 0.015 | 4.720 |
| torch.compile (broadcast) | 18.575 | — | 4.503 | — |
| JAX jit | 32.814 | — | 4.844 | — |
| JAX jit (blocked GEMM) | 8.219 | 169.978 | 2.308 | 0.348 |
| Faiss (IndexFlatL2) | 5.056 | 104.206 | 0.079 | 0.184 |
| PyKeOps | 16.796 | 329.033 | 0.142 | 7.355 |
| Numba (parallel) | — | 477.428 | — | 1.910 |
| SciPy (cKDTree) | — | 971.895 | — | 0.967 |
| scikit-learn (brute) | — | 1,814.056 | — | 1.810 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 431.236 | — | 1.324 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,067.970 | 459.077 | 1,527.048 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 111.739 | 1.774 | 113.512 | 4 | 0 |
    | Parakeet (parallel primitives) | A100 | 121.565 | 453.360 | 574.925 | 0 | 0 |
    | Parakeet (mapped kernel) | A100 | 108.826 | 1.784 | 110.610 | 4 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,052.281 | 0.000 | 1,052.281 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 256.540 | 0.000 | 256.540 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 266.266 | 0.000 | 266.266 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 258.961 | 0.000 | 258.961 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.527 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.665 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.630 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.724 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.208 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.777 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.459 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.790 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.104 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.162 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.687 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.036 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 12.356 | 49.111 | 0.880 | 1.361 |
| Parakeet (nn helpers) | 12.362 | 49.589 | 0.132 | 0.140 |
| Parakeet (comprehension) | 12.373 | 113.024 | 0.842 | 0.445 |
| Parakeet (parallel primitives) | 11.581 | 49.055 | 0.126 | 0.131 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.468 | 417.161 | 0.032 | 0.496 |
| torch.compile | 3.929 | 179.593 | 4.742 | 1.311 |
| PyTorch (blocked GEMM) | 13.092 | 3,250.389 | 0.025 | 3.205 |
| torch.compile (broadcast) | 9.835 | — | 5.327 | — |
| JAX jit | 20.807 | — | 1.809 | — |
| JAX jit (blocked GEMM) | 6.143 | 255.561 | 2.564 | 0.355 |
| PyKeOps | 11.121 | 283.290 | 0.116 | 6.009 |
| Numba (parallel) | — | 321.265 | — | 1.510 |
| SciPy (cdist) | — | 4,746.813 | — | 4.963 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 333.594 | — | 1.471 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 106.880 | 756.601 | 863.481 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 114.030 | 1.411 | 115.441 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 115.929 | 710.231 | 826.160 | 0 | 0 |
    | Parakeet (parallel primitives) | A100 | 108.377 | 1.422 | 109.799 | 3 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,305.995 | 0.000 | 1,305.995 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 85.533 | 0.000 | 85.533 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 332.517 | 0.000 | 332.517 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 80.416 | 0.000 | 80.416 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 5.005 | 69.572 | 0.249 | 0.386 |
| Parakeet (nn helpers) | 4.982 | 69.754 | 0.147 | 0.172 |
| Parakeet (parallel primitives) | 4.113 | 71.222 | 2.347 | 0.419 |
| CuPy | 33.330 | — | 1.114 | — |
| PyTorch SDPA | 3.361 | 8,285.011 | 0.017 | 8.998 |
| torch.compile | 3.474 | 7,733.330 | 0.134 | 8.045 |
| JAX jit | 6.664 | — | 2.761 | — |
| JAX jit (causal SDPA) | 6.694 | 598.866 | 0.676 | 0.510 |
| Numba (parallel) | — | 549.789 | — | 1.964 |
| NumPy | — | 3,780.429 | — | 4.199 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 133.903 | 104.843 | 238.746 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 133.561 | 3.882 | 137.443 | 3 | 0 |
    | Parakeet (parallel primitives) | A100 | 219.539 | 2,118.466 | 2,338.005 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 305.271 | 0.000 | 305.271 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 98.274 | 0.000 | 98.274 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 345.150 | 0.000 | 345.150 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel primitives) | 0.851 | 2.140 | 0.471 | 0.172 |
| Parakeet (comprehension) | 0.786 | 2.199 | 0.346 | 0.166 |
| Parakeet (array expressions) | 0.807 | 4.639 | 0.132 | 0.170 |
| Parakeet (for loop) | 0.880 | 2.139 | 0.240 | 0.169 |
| CuPy | 6.743 | — | 1.114 | — |
| PyTorch (scatter_add) | 10.665 | 38.739 | 0.069 | 0.039 |
| torch.compile | 5.370 | 38.218 | 0.812 | 0.990 |
| JAX jit | 6.874 | — | 0.507 | — |
| JAX jit (segment sum) | 8.645 | 41.602 | 0.489 | 0.093 |
| Numba (parallel) | — | 5.719 | — | 1.366 |
| Numba (serial) | — | 20.899 | — | 0.327 |
| NumPy | — | 60.874 | — | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | A100 | 130.811 | 333.203 | 464.013 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 124.018 | 216.076 | 340.094 | 1 | 0 |
    | Parakeet (array expressions) | A100 | 124.523 | 1.643 | 126.167 | 4 | 0 |
    | Parakeet (for loop) | A100 | 123.934 | 109.521 | 233.455 | 2 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 167.521 | 0.000 | 167.521 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 161.189 | 0.000 | 161.189 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 165.076 | 0.000 | 165.076 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 164.622 | 0.000 | 164.622 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 630.862 | 45.953 | 3.532 | 1.565 |
| Parakeet (BFS->DFS) | 634.886 | 49.153 | 2.747 | 0.917 |
| XGBoost (CUDA hist, 1 tree) | 8.940 | — | 0.058 | — |
| CatBoost (CUDA, 1 tree) | 1,217.636 | — | 0.357 | — |
| CatBoost (CPU, 1 tree) | — | 146.932 | — | 0.205 |
| scikit-learn (HistGB) | — | 389.899 | — | 0.456 |
| LightGBM (1 tree) | — | 11.370 | — | 0.866 |
| XGBoost (hist, 1 tree) | — | 3.945 | — | 0.377 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 2,044.089 | 210.122 | 2,254.212 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,360.030 | 362.297 | 1,722.326 | 7 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 1,388.086 | 0.000 | 1,388.086 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 865.633 | 0.000 | 865.633 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 358.875 | 20.632 | 0.418 | 0.026 |
| Parakeet (BFS->DFS) | 355.231 | 21.094 | 0.376 | 0.023 |
| XGBoost (CUDA hist, 1 tree) | 8.759 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,212.048 | — | 0.288 | — |
| CatBoost (CPU, 1 tree) | — | 141.602 | — | 0.152 |
| scikit-learn (HistGB) | — | 386.092 | — | 0.387 |
| LightGBM (1 tree) | — | 27.309 | — | 0.141 |
| XGBoost (hist, 1 tree) | — | 3.319 | — | 0.050 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 16.018 | 135.264 | 2.737 | 0.342 |
| Parakeet (nn helpers) | 13.654 | 138.761 | 0.115 | 0.250 |
| Parakeet (parallel primitives) | 12.467 | 135.821 | 0.594 | 0.361 |
| CuPy | 19.262 | — | 0.930 | — |
| PyTorch (cross_entropy) | 6.050 | 215.206 | 0.007 | 0.247 |
| torch.compile | 3.898 | 141.719 | 2.081 | 1.355 |
| JAX jit | 4.391 | — | 2.348 | — |
| JAX jit (blocked logsumexp) | 7.519 | 134.024 | 1.635 | 0.209 |
| Numba (parallel) | — | 962.149 | — | 1.599 |
| NumPy | — | 888.862 | — | 0.969 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,267.004 | 449.429 | 2,716.433 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 96.464 | 1.313 | 97.777 | 2 | 0 |
    | Parakeet (parallel primitives) | A100 | 128.838 | 448.703 | 577.541 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 205.373 | 0.000 | 205.373 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 72.630 | 0.000 | 72.630 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 227.634 | 0.000 | 227.634 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.681 | 15.029 | 0.527 | 0.087 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.273 | 12.930 | 7.628 | 3.268 | 7.2e-08 | 9.6e-08 | 108 |
| Parakeet par.nn.Module FP32 | 2.855 | 8.705 | 4.590 | 2.287 | 5.8e-08 | 7.6e-08 | 139 |
| Parakeet NumPy functional TF32 | 2.502 | Not run on this backend | 4.742 | — | 7.6e-05 | — | 108 |
| Parakeet par.nn.Module TF32 | 2.888 | Not run on this backend | 4.896 | — | 7.7e-05 | — | 139 |
| torch.compile FP32 | 4.329 | 11.494 | 16.989 | 21.434 | 7.6e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.368 | — | 6.187 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 4.616 | — | 10.633 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.333 | 21.611 | 58.526 | 0.578 | 1e-07 | 1e-07 | — |
| JAX jit TF32 | 1.878 | — | 18.438 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,551.259 | 2,717.181 | 7,268.440 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 3,167.981 | 1,239.698 | 4,407.679 | 14 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,069.602 | 2,469.120 | 4,538.722 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,353.048 | 2,365.414 | 4,718.462 | 16 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,219.308 | 0.000 | 3,219.308 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,244.228 | 0.000 | 2,244.228 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 22.347 | 70.586 | 0.037 | 0.114 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.619 | 73.386 | 5.487 | 3.168 | 1.5e-07 | 1.7e-07 | 186 |
| Parakeet par.nn.Module FP32 | 12.952 | 115.500 | 4.561 | 2.929 | 1.5e-07 | 1.9e-07 | 211 |
| Parakeet NumPy functional TF32 | 5.473 | Not run on this backend | 6.118 | — | 7.8e-05 | — | 194 |
| Parakeet par.nn.Module TF32 | 5.856 | Not run on this backend | 4.123 | — | 7.8e-05 | — | 219 |
| torch.compile FP32 | 8.525 | 51.472 | 13.026 | 8.323 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.076 | — | 10.107 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.623 | — | 10.647 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.667 | 142.924 | 86.655 | 0.890 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.738 | — | 27.284 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 3,921.861 | 1,221.207 | 5,143.068 | 28 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 3,965.101 | 284.452 | 4,249.552 | 35 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,233.162 | 2,571.346 | 5,804.508 | 29 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,233.795 | 591.855 | 3,825.650 | 39 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,002.202 | 0.000 | 3,002.202 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,777.064 | 0.000 | 2,777.064 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.157 | 405.556 | 0.070 | 0.552 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 45.998 | 360.710 | 5.697 | 3.719 | 1.8e-07 | 1.5e-07 | 250 |
| Parakeet par.nn.Module FP32 | 46.509 | 357.939 | 5.555 | 3.664 | 1.8e-07 | 1.5e-07 | 279 |
| Parakeet NumPy functional TF32 | 17.471 | Not run on this backend | 5.498 | — | 8.2e-05 (4 outlier leaves) | — | 268 |
| Parakeet par.nn.Module TF32 | 19.433 | Not run on this backend | 5.468 | — | 8.2e-05 (6 outlier leaves) | — | 297 |
| torch.compile FP32 | 45.900 | 281.510 | 16.978 | 10.936 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 16.290 | — | 17.177 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.355 | — | 12.673 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.104 | 581.476 | 85.768 | 1.538 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 20.745 | — | 30.808 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,995.672 | 79.484 | 5,075.156 | 35 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,987.934 | 79.569 | 5,067.503 | 38 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,105.055 | 902.848 | 5,007.903 | 39 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,117.176 | 906.910 | 5,024.086 | 43 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,293.380 | 0.000 | 3,293.380 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 3,214.873 | 0.000 | 3,214.873 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v2.1.0/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pixel loop) | 4.511 | 68.381 | 1.308 | 1.723 |
| Parakeet (2D comprehension) | 4.608 | 72.040 | 0.353 | 0.266 |
| PyTorch (CUDA eager) | 98.860 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.675 | — | 3.813 | — |
| JAX (CUDA jit) | 13.270 | — | 11.865 | — |
| Numba (parallel) | — | 310.363 | — | 1.169 |
| PyTorch (shifted stencil) | — | 4,220.108 | — | 4.239 |
| PyTorch (torch.compile) | — | 1,249.478 | — | 15.889 |
| JAX (jit shifted stencil) | — | 923.816 | — | 1.234 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pixel loop) | A100 | 1,116.671 | 167.203 | 1,283.875 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 186.068 | 159.501 | 345.569 | 0 | 0 |
    | Parakeet (per-pixel loop) | 32-core CPU | 1,655.725 | 0.000 | 1,655.725 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 196.402 | 0.000 | 196.402 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (materialized cost matrix) | 3.453 | 17.209 | 2.270 | 0.467 |
| Parakeet (streaming O(N) memory) | 42.714 | 86.674 | 0.593 | 0.580 |
| PyTorch (CUDA eager) | 15.398 | — | 0.225 | — |
| PyTorch (CUDA torch.compile) | 3.278 | — | 0.683 | — |
| JAX (CUDA jit) | 5.107 | — | 0.699 | — |
| Numba (parallel online) | — | 306.726 | — | 1.695 |
| PyTorch (cdist + logsumexp) | — | 146.628 | — | 0.149 |
| PyTorch (torch.compile) | — | 55.551 | — | 1.058 |
| JAX (jit + logsumexp) | — | 79.352 | — | 0.215 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (materialized cost matrix) | A100 | 1,377.020 | 873.044 | 2,250.063 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | A100 | 263.353 | 272.640 | 535.993 | 0 | 0 |
    | Parakeet (materialized cost matrix) | 32-core CPU | 448.034 | 0.000 | 448.034 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | 32-core CPU | 494.435 | 0.000 | 494.435 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-trajectory loop) | 6.656 | 62.062 | 0.190 | 0.211 |
| Parakeet (array expressions) | 6.728 | 61.771 | 0.336 | 0.308 |
| PyTorch (CUDA eager) | 452.237 | — | 0.467 | — |
| PyTorch (CUDA torch.compile) | 20.231 | — | 1.233 | — |
| JAX (CUDA jit) | 10.915 | — | 0.242 | — |
| Numba (parallel) | — | 365.350 | — | 0.812 |
| PyTorch (vectorized RK4) | — | 4,590.926 | — | 4.676 |
| PyTorch (torch.compile) | — | 72.617 | — | 1.598 |
| JAX (jit + fori_loop) | — | 459.987 | — | 0.536 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-trajectory loop) | A100 | 91.573 | 88.852 | 180.425 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 167.187 | 156.668 | 323.855 | 0 | 0 |
    | Parakeet (per-trajectory loop) | 32-core CPU | 145.727 | 0.000 | 145.727 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 241.648 | 0.000 | 241.648 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused single-pass) | 7.853 | 39.708 | 0.634 | 0.286 |
| Parakeet (autodiff) | 30.674 | 38.588 | 0.586 | 1.113 |
| Parakeet (closed-form grad) | 27.396 | 37.845 | 0.422 | 0.308 |
| PyTorch (CUDA autograd) | 38.124 | — | 0.097 | — |
| PyTorch (CUDA torch.compile) | 13.216 | — | 3.366 | — |
| JAX (CUDA jit + value_and_grad) | 8.341 | — | 1.060 | — |
| NumPy (vectorized GD) | — | 171.333 | — | 0.238 |
| Numba (parallel) | — | 36.772 | — | 1.069 |
| PyTorch (autograd GD) | — | 96.240 | — | 0.102 |
| PyTorch (torch.compile) | — | 65.892 | — | 1.565 |
| JAX (jit + value_and_grad) | — | 356.459 | — | 0.452 |
| scikit-learn (L-BFGS solver) | — | 95.912 | — | 0.098 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused single-pass) | A100 | 224.293 | 382.942 | 607.235 | 0 | 0 |
    | Parakeet (autodiff) | A100 | 251.421 | 291.622 | 543.042 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 203.832 | 181.901 | 385.734 | 2 | 0 |
    | Parakeet (fused single-pass) | 32-core CPU | 243.154 | 0.000 | 243.154 | 0 | 0 |
    | Parakeet (autodiff) | 32-core CPU | 1,072.820 | 0.000 | 1,072.820 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 270.667 | 0.000 | 270.667 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-node loop) | 3.771 | 6.330 | 0.320 | 1.089 |
| Parakeet (comprehension) | 4.030 | 6.537 | 0.304 | 0.143 |
| JAX (sorted segment sum) | 7.900 | — | 0.204 | — |
| CuPy (CSR SpMV) | 6.617 | — | 9.697 | — |
| PyTorch (CUDA sparse CSR mm) | 3.215 | — | 0.011 | — |
| SciPy (scipy.sparse CSR) | — | 59.194 | — | 0.064 |
| Numba (parallel) | — | 67.854 | — | 1.234 |
| PyTorch (sparse CSR mm) | — | 9.310 | — | 0.049 |
| JAX (jit segment_sum) | — | 84.331 | — | 0.146 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-node loop) | A100 | 201.724 | 104.961 | 306.685 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 193.671 | 96.985 | 290.656 | 1 | 0 |
    | Parakeet (per-node loop) | 32-core CPU | 948.754 | 0.000 | 948.754 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 135.046 | 0.000 | 135.046 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pair DP) | 0.648 | 2.121 | 0.395 | 0.145 |
| JAX (batched anti-diagonals) | 4.611 | 60.471 | 0.133 | 0.134 |
| PyTorch (CUDA anti-diagonals) | 78.466 | — | 0.105 | — |
| PyTorch (CUDA torch.compile) | 10.089 | — | 1.818 | — |
| Numba (parallel) | — | 1.716 | — | 1.030 |
| NumPy (anti-diagonal batched) | — | 529.123 | — | 0.526 |
| PyTorch (anti-diagonal batched) | — | 122.482 | — | 0.121 |
| PyTorch (torch.compile) | — | 14.874 | — | 2.453 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pair DP) | A100 | 187.188 | 202.227 | 389.415 | 0 | 0 |
    | Parakeet (per-pair DP) | 32-core CPU | 141.307 | 0.000 | 141.307 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-sequence DP) | 1.198 | 0.559 | 0.472 | 0.202 |
| JAX (jit + lax.scan) | 3.667 | 26.969 | 0.314 | 0.110 |
| PyTorch (CUDA batched vectorized) | 15.218 | — | 0.019 | — |
| PyTorch (CUDA torch.compile) | 16.343 | — | 1.310 | — |
| NumPy (batched vectorized) | — | 469.889 | — | 0.491 |
| Numba (parallel) | — | 1.552 | — | 1.069 |
| PyTorch (batched vectorized) | — | 40.990 | — | 0.043 |
| PyTorch (torch.compile) | — | 24.222 | — | 0.829 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-sequence DP) | A100 | 196.817 | 268.109 | 464.926 | 0 | 0 |
    | Parakeet (per-sequence DP) | 32-core CPU | 199.159 | 0.000 | 199.159 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 0.958 | 46.256 | 2.091 | 1.679 |
| Parakeet (comprehension) | 0.942 | 51.703 | 0.180 | 0.166 |
| Parakeet (elementwise map) | 0.942 | 46.910 | 0.184 | 0.156 |
| PyTorch (eager) | 7.522 | 582.826 | 0.081 | 0.651 |
| PyTorch (torch.compile) | 1.005 | 23.196 | 3.661 | 2.189 |
| JAX (jit) | 1.172 | 45.670 | 0.228 | 0.100 |
| NumPy (broadcast) | — | 1,813.263 | — | 1.823 |
| Numba (parallel) | — | 53.206 | — | 0.839 |
| Numba (1T) | — | 909.799 | — | 1.109 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,847.412 | 106.102 | 1,953.515 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 77.883 | 97.618 | 175.501 | 0 | 0 |
    | Parakeet (elementwise map) | A100 | 80.677 | 99.378 | 180.055 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,500.027 | 0.000 | 1,500.027 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 120.821 | 0.000 | 120.821 | 0 | 0 |
    | Parakeet (elementwise map) | 32-core CPU | 116.628 | 0.000 | 116.628 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (2D grid map) | 1.251 | 54.463 | 0.162 | 0.056 |
| Parakeet (comprehension) | 1.383 | 54.369 | 0.217 | 0.139 |
| PyTorch (eager) | 345.045 | 14,257.912 | 0.378 | 14.561 |
| PyTorch (torch.compile) | 59.063 | 3,735.240 | 0.747 | 4.472 |
| JAX (jit) | 61.947 | 1,589.543 | 0.168 | 1.613 |
| NumPy (vectorized) | — | 29,370.900 | — | 29.385 |
| Numba (parallel) | — | 128.410 | — | 0.591 |
| Numba (1T) | — | 1,659.194 | — | 2.095 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (2D grid map) | A100 | 73.886 | 83.451 | 157.337 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 124.488 | 87.518 | 212.006 | 0 | 0 |
    | Parakeet (2D grid map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 82.207 | 0.000 | 82.207 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-body loop) | 0.374 | 2.221 | 0.345 | 0.003 |
| Parakeet (array expressions) | 0.390 | 6.071 | 0.329 | 0.126 |
| Parakeet (comprehension) | 0.434 | 6.019 | 0.331 | 0.138 |
| PyTorch (eager) | 16.964 | 2,319.407 | 0.032 | 2.375 |
| PyTorch (torch.compile) | 1.794 | 41.377 | 7.389 | 3.757 |
| JAX (jit) | 2.088 | 4,037.944 | 0.240 | 4.095 |
| NumPy (broadcast) | — | 7,537.098 | — | 7.506 |
| Numba (parallel) | — | 16.355 | — | 0.432 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-body loop) | A100 | 115.781 | 223.953 | 339.734 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 109.842 | 213.957 | 323.799 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 130.604 | 195.915 | 326.519 | 0 | 0 |
    | Parakeet (per-body loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 118.181 | 0.000 | 118.181 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 131.077 | 0.000 | 131.077 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array slicing) | 1.962 | 2.469 | 0.347 | 0.195 |
| Parakeet (per-cell loop) | 2.123 | 2.530 | 0.300 | 0.183 |
| Parakeet (comprehension) | 2.171 | 2.455 | 0.311 | 0.184 |
| PyTorch (eager) | 8.278 | 256.725 | 0.009 | 0.258 |
| PyTorch (torch.compile) | 1.658 | 3.499 | 0.713 | 0.761 |
| JAX (jit) | 9.113 | 326.536 | 0.103 | 0.369 |
| NumPy (slicing) | — | 507.184 | — | 0.560 |
| Numba (parallel) | — | 4.912 | — | 0.427 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array slicing) | A100 | 143.714 | 195.314 | 339.028 | 0 | 0 |
    | Parakeet (per-cell loop) | A100 | 137.485 | 155.949 | 293.434 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 142.220 | 162.551 | 304.771 | 1 | 0 |
    | Parakeet (array slicing) | 32-core CPU | 190.410 | 0.000 | 190.410 | 0 | 0 |
    | Parakeet (per-cell loop) | 32-core CPU | 178.107 | 0.000 | 178.107 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 180.382 | 0.000 | 180.382 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (prefix scan) | 2.175 | 16.102 | 0.280 | 0.008 |
| Parakeet (SciPy lfilter) | 64.357 | 17.440 | 0.368 | 0.122 |
| PyTorch (parallel scan) | 2.103 | 45.972 | 0.081 | 0.038 |
| PyTorch (torch.compile) | 1.493 | 21.875 | 1.562 | 1.490 |
| JAX (associative_scan) | 3.822 | 88.685 | 2.126 | 0.645 |
| SciPy (lfilter) | — | 222.143 | — | 0.222 |
| Numba (1T) | — | 153.537 | — | 0.270 |
| Numba (parallel) | — | 102.751 | — | 1.003 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (prefix scan) | A100 | 72.958 | 201.470 | 274.428 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 87.166 | 201.320 | 288.486 | 0 | 0 |
    | Parakeet (prefix scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 111.134 | 0.000 | 111.134 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 2.877 | 26.105 | 0.717 | 0.281 |
| Parakeet (comprehension) | 2.895 | 30.185 | 0.732 | 0.271 |
| PyTorch (cdist + scatter) | 4.900 | 199.647 | 0.029 | 0.189 |
| PyTorch (torch.compile) | 2.070 | 132.895 | 1.996 | 1.731 |
| JAX (jit) | 4.969 | 43.207 | 0.598 | 0.094 |
| NumPy (matmul + add.at) | — | 689.269 | — | 0.695 |
| Numba (parallel) | — | 50.989 | — | 2.292 |
| scikit-learn (KMeans, 1 iter) | — | 161.946 | — | 0.192 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 274.224 | 432.188 | 706.411 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 266.427 | 455.453 | 721.880 | 7 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 250.276 | 0.000 | 250.276 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 242.403 | 0.000 | 242.403 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v2.1.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.786 | 0.375 | 0.438 | 0.239 |
| Parakeet (full traceback) | 36.427 | 0.740 | 0.560 | 0.375 |
| Parakeet (Biotite sequences to score) | 12.101 | 2.393 | 0.549 | 0.339 |
| CuPy RawKernel (Gotoh affine DP) | 4.991 | — | 0.111 | — |
| Biopython (C PairwiseAligner) | — | 13.270 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.527 | — | 0.023 |
| parasail (C SIMD) | — | 9.705 | — | 0.010 |
| Numba (parallel) | — | 0.330 | — | 1.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 241.425 | 181.664 | 423.089 | 0 | 0 |
    | Parakeet (full traceback) | A100 | 345.565 | 171.274 | 516.839 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 343.066 | 187.999 | 531.064 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 236.385 | 0.000 | 236.385 | 0 | 0 |
    | Parakeet (full traceback) | 32-core CPU | 372.174 | 0.000 | 372.174 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 334.343 | 0.000 | 334.343 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.592 | 0.332 | 0.399 | 1.015 |
| Parakeet (naive DP) | 25.715 | 3.365 | 0.326 | 0.132 |
| Parakeet (list[str] to result) | 2.167 | 0.826 | 0.476 | 0.180 |
| Parakeet (pandas Arrow strings to result) | 2.323 | 0.613 | 0.432 | 0.177 |
| CuPy RawKernel (Myers 64-bit) | 0.257 | — | 0.163 | — |
| edlib (C++ Myers) | — | 6.241 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.791 | — | 0.005 |
| Numba (parallel) | — | 0.144 | — | 1.624 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 188.842 | 188.280 | 377.122 | 0 | 0 |
    | Parakeet (naive DP) | A100 | 159.814 | 135.595 | 295.409 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 258.846 | 208.446 | 467.293 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 422.452 | 1.399 | 423.851 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 888.128 | 0.000 | 888.128 | 0 | 0 |
    | Parakeet (naive DP) | 32-core CPU | 127.437 | 0.000 | 127.437 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 177.593 | 0.000 | 177.593 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 174.762 | 0.000 | 174.762 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.219 | 1.619 | 0.695 | 0.994 |
| PyTorch (float32) | 0.899 | 52.968 | 0.146 | 0.056 |
| PyTorch (torch.compile float32) | 0.828 | 24.982 | 3.135 | 2.158 |
| JAX (jit float32) | 0.392 | 11.694 | 1.629 | 0.349 |
| RDKit (C++ BulkTanimoto) | — | 294.519 | — | 0.297 |
| Numba (parallel) | — | 5.996 | — | 0.701 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 148.321 | 540.695 | 689.016 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 990.990 | 0.000 | 990.990 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-structure map) | 0.603 | 0.248 | 3.036 | 1.710 |
| Parakeet (comprehension) | 0.738 | 0.331 | 3.356 | 0.682 |
| Parakeet (Biotite atoms to result) | 2.516 | 1.162 | 3.189 | 0.647 |
| PyTorch (batched SVD) | 2.385 | 8.447 | 0.910 | 0.077 |
| JAX (jit batched SVD) | 1.470 | 4.578 | 0.844 | 0.138 |
| NumPy (batched SVD) | — | 27.003 | — | 0.028 |
| Biotite (batched f32) | — | 25.433 | — | 0.027 |
| Numba (parallel) | — | 0.546 | — | 3.117 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-structure map) | A100 | 365.013 | 2,661.245 | 3,026.257 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 381.442 | 2,964.288 | 3,345.730 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 424.960 | 2,746.712 | 3,171.671 | 0 | 0 |
    | Parakeet (per-structure map) | 32-core CPU | 1,707.677 | 0.000 | 1,707.677 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 680.066 | 0.000 | 680.066 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 642.192 | 0.000 | 642.192 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel pileup) | 0.445 | 5.061 | 0.342 | 0.153 |
| PyTorch (scatter_add) | 0.286 | 21.200 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.447 | 28.230 | 0.072 | 0.072 |
| NumPy (6× bincount) | — | 54.665 | — | 0.058 |
| Numba (1T) | — | 21.468 | — | 0.227 |
| Numba (parallel) | — | 14.418 | — | 1.817 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel pileup) | A100 | 129.293 | 207.098 | 336.391 | 0 | 0 |
    | Parakeet (parallel pileup) | 32-core CPU | 143.652 | 0.000 | 143.652 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-chain loop) | 0.153 | 0.324 | 0.275 | 0.144 |
| Parakeet (comprehension) | 0.176 | 0.856 | 0.409 | 0.169 |
| Parakeet (array expressions) | 0.330 | 0.730 | 0.959 | 0.680 |
| Parakeet (Biotite atoms to result) | 2.769 | 2.012 | 1.461 | 0.952 |
| PyTorch (vectorized) | 0.477 | 212.009 | 0.007 | 0.266 |
| PyTorch (torch.compile) | 0.135 | 17.987 | 1.941 | 1.717 |
| JAX (jit) | 0.242 | 2.738 | 0.422 | 0.595 |
| NumPy (broadcast) | — | 39.941 | — | 0.049 |
| Biotite (dihedral) | — | 40.685 | — | 0.041 |
| Numba (parallel) | — | 0.386 | — | 0.803 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-chain loop) | A100 | 144.590 | 124.893 | 269.482 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 239.748 | 162.690 | 402.438 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 578.987 | 366.562 | 945.549 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 915.235 | 527.916 | 1,443.151 | 0 | 0 |
    | Parakeet (per-chain loop) | 32-core CPU | 141.590 | 0.000 | 141.590 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 165.968 | 0.000 | 165.968 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 677.064 | 0.000 | 677.064 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 947.043 | 0.000 | 947.043 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (cell list) | 2.245 | 0.539 | 1.391 | 0.340 |
| Parakeet (comprehension) | 2.072 | 0.773 | 0.293 | 0.105 |
| Parakeet (pair filter) | 1.912 | 1.665 | 0.401 | 0.094 |
| Parakeet (Biotite atoms to result) | 4.088 | 2.161 | 0.710 | 0.118 |
| PyTorch (cdist + nonzero) | 1.090 | 111.058 | 0.043 | 0.114 |
| JAX (jit pairwise + nonzero) | 6.862 | 228.055 | 1.323 | 0.622 |
| SciPy (cKDTree.query_pairs) | — | 5.399 | — | 0.006 |
| Biotite (CellList) | — | 7.079 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 23.922 | — | 1.038 |
| SciPy (cdist full matrix) | — | 112.547 | — | 0.113 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (cell list) | A100 | 383.540 | 994.444 | 1,377.984 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 123.324 | 163.715 | 287.039 | 1 | 0 |
    | Parakeet (pair filter) | A100 | 138.476 | 255.406 | 393.882 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 535.836 | 163.906 | 699.743 | 2 | 0 |
    | Parakeet (cell list) | 32-core CPU | 337.672 | 0.000 | 337.672 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 102.563 | 0.000 | 102.563 | 0 | 0 |
    | Parakeet (pair filter) | 32-core CPU | 90.445 | 0.000 | 90.445 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 112.399 | 0.000 | 112.399 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling hash) | 2.093 | 3.054 | 0.337 | 0.135 |
| Parakeet (read comprehension) | 3.247 | 3.919 | 0.483 | 0.154 |
| Parakeet (FASTQ text pairs to result) | 9.030 | 8.280 | 0.320 | 0.137 |
| CuPy RawKernel (rolling 21-mer) | 0.675 | — | 1.233 | — |
| Numba (parallel rolling) | — | 91.960 | — | 2.863 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling hash) | A100 | 158.463 | 170.104 | 328.566 | 2 | 0 |
    | Parakeet (read comprehension) | A100 | 199.688 | 274.020 | 473.708 | 3 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 170.006 | 131.916 | 301.922 | 3 | 0 |
    | Parakeet (rolling hash) | 32-core CPU | 128.987 | 0.000 | 128.987 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 147.397 | 0.000 | 147.397 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 125.706 | 0.000 | 125.706 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.460 | 0.434 | 0.779 | 0.329 |
| Parakeet (list[str] to result) | 8.488 | 1.415 | 0.224 | 0.156 |
| CuPy RawKernel (unitig scoring) | 3.324 | — | 0.225 | — |
| Numba (same unitig scoring, parallel) | — | 0.592 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 417.305 | 341.278 | 758.584 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 86.017 | 123.753 | 209.770 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 324.053 | 0.000 | 324.053 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 152.406 | 0.000 | 152.406 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 9.688 | 3.397 | 0.815 | 0.389 |
| Parakeet (k-mer + EM) | 13.839 | 20.641 | 0.653 | 0.374 |
| Parakeet (list[str] to abundance) | 28.855 | 16.866 | 0.804 | 0.463 |
| CuPy RawKernel (rolling EC + EM) | 5.379 | — | 1.161 | — |
| Numba (parallel EC + EM) | — | 10.054 | — | 4.236 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 562.713 | 226.414 | 789.126 | 2 | 0 |
    | Parakeet (k-mer + EM) | A100 | 402.185 | 174.862 | 577.046 | 3 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 594.284 | 159.801 | 754.085 | 10 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 382.447 | 0.000 | 382.447 | 0 | 0 |
    | Parakeet (k-mer + EM) | 32-core CPU | 351.027 | 0.000 | 351.027 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 439.706 | 0.000 | 439.706 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (staged pipeline) | 30.125 | 1.337 | 3.226 | 1.899 |
| Parakeet (joint pipeline) | 23.044 | 1.257 | 1.547 | 0.723 |
| CuPy RawKernel (partition + assemble + translate) | 10.029 | — | 0.428 | — |
| Numba (parallel, 32T) | — | 41.994 | — | 10.471 |
| isovar (openvax Python) | — | 8,332.472 | — | 8.310 |
| Python (pure reference) | — | 1,887.475 | — | 1.885 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (staged pipeline) | A100 | 1,977.731 | 814.685 | 2,792.417 | 0 | 0 |
    | Parakeet (joint pipeline) | A100 | 985.912 | 508.081 | 1,493.992 | 3 | 0 |
    | Parakeet (staged pipeline) | 32-core CPU | 1,759.427 | 0.000 | 1,759.427 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 717.647 | 0.000 | 717.647 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array scatter) | 0.489 | 2.073 | 0.448 | 0.940 |
| Parakeet (pandas, dense keys) | 0.682 | 1.986 | 0.407 | 0.306 |
| Parakeet (SeriesGroupBy .agg) | 0.675 | 1.864 | 0.147 | 0.187 |
| Parakeet (pandas, dynamic keys) | 2.315 | 3.831 | 0.768 | 0.353 |
| Parakeet (direct pd.DataFrame) | 21.899 | 4.058 | 0.341 | 0.247 |
| cuDF (GPU) | 12.128 | — | 0.125 | — |
| pandas (eager) | — | 145.850 | — | 0.151 |
| Polars | — | 19.719 | — | 0.040 |
| DuckDB | — | 6.520 | — | 0.011 |
| Numba (parallel) | — | 18.988 | — | 1.886 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array scatter) | A100 | 174.292 | 252.352 | 426.643 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 140.176 | 259.426 | 399.602 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 138.825 | 1.589 | 140.414 | 6 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 296.073 | 455.336 | 751.409 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 300.773 | 5.369 | 306.142 | 22 | 0 |
    | Parakeet (array scatter) | 32-core CPU | 816.677 | 0.000 | 816.677 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 299.919 | 0.000 | 299.919 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 181.860 | 0.000 | 181.860 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 344.823 | 0.000 | 344.823 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 239.776 | 0.000 | 239.776 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.695 | 7.119 | 1.713 | 1.479 |
| Parakeet (direct pd.DataFrame) | 30.603 | 6.863 | 1.218 | 0.814 |
| cuDF (GPU) | 7.994 | — | 0.017 | — |
| pandas (eager) | — | 200.182 | — | 0.208 |
| Polars | — | 23.435 | — | 0.022 |
| DuckDB | — | 7.062 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,194.021 | 490.570 | 1,684.591 | 13 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,155.848 | 7.400 | 1,163.247 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,460.685 | 0.000 | 1,460.685 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 800.022 | 0.000 | 800.022 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.531 | 3.554 | 0.667 | 0.292 |
| Parakeet (direct pd.DataFrame) | 13.071 | 4.625 | 0.425 | 0.266 |
| cuDF (GPU) | 18.084 | — | 0.054 | — |
| pandas (eager) | — | 60.736 | — | 0.068 |
| Polars | — | 20.772 | — | 0.046 |
| DuckDB | — | 5.005 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 392.818 | 253.993 | 646.811 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 391.073 | 5.158 | 396.231 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 283.541 | 0.000 | 283.541 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 256.192 | 0.000 | 256.192 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.331 | 3.897 | 0.184 | 0.124 |
| Parakeet (direct pd.DataFrame) | 22.529 | 4.724 | 0.391 | 0.126 |
| pandas (eager) | — | 40.584 | — | 0.047 |
| Polars | — | 20.376 | — | 0.029 |
| DuckDB | — | 33.346 | — | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 95.389 | 82.255 | 177.644 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 341.822 | 0.506 | 342.329 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 117.011 | 0.000 | 117.011 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 117.178 | 0.000 | 117.178 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.928 | 3.284 | 0.828 | 0.516 |
| Parakeet (direct pd.Series) | 35.280 | 3.535 | 0.571 | 0.509 |
| cuDF (GPU) | 10.224 | — | 0.077 | — |
| pandas (eager) | — | 206.132 | — | 0.201 |
| Polars | — | 101.344 | — | 0.137 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 448.163 | 367.618 | 815.781 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 451.238 | 4.420 | 455.658 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 506.487 | 0.000 | 506.487 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 500.963 | 0.000 | 500.963 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.162 | 8.858 | 0.918 | 0.485 |
| Parakeet (direct pd.Series) | 44.090 | 9.692 | 0.617 | 0.479 |
| cuDF (GPU) | 22.162 | — | 4.487 | — |
| pandas (eager) | — | 342.856 | — | 0.344 |
| Polars | — | 67.712 | — | 0.078 |
| Numba (1T) | — | 79.696 | — | 0.266 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 455.128 | 442.350 | 897.478 | 5 | 0 |
    | Parakeet (direct pd.Series) | A100 | 459.425 | 5.388 | 464.813 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 468.848 | 0.000 | 468.848 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 461.907 | 0.000 | 461.907 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.442 | 1.141 | 0.242 | 0.103 |
| Parakeet (direct pd.Series Arrow) | 11.081 | 1.312 | 0.145 | 0.091 |
| cuDF (GPU) | 2.394 | — | 0.008 | — |
| pandas (eager, object str) | — | 90.308 | — | 0.092 |
| pandas (eager, pyarrow str) | — | 90.469 | — | 0.098 |
| Polars | — | 102.079 | — | 0.112 |
| PyArrow (compute) | — | 83.378 | — | 0.086 |
| DuckDB | — | 81.213 | — | 0.082 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 116.614 | 118.758 | 235.372 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 125.909 | 0.839 | 126.749 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 99.332 | 0.000 | 99.332 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 86.808 | 0.000 | 86.808 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.730 | 7.731 | 0.538 | 0.151 |
| Parakeet (direct pd.Series Float64) | 20.681 | 12.598 | 0.217 | 0.126 |
| cuDF (GPU) | 9.020 | — | 0.021 | — |
| pandas (eager) | — | 307.547 | — | 0.304 |
| Polars | — | 66.847 | — | 0.095 |
| DuckDB | — | 109.353 | — | 0.167 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 166.947 | 360.231 | 527.178 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 168.205 | 2.619 | 170.824 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 138.280 | 0.000 | 138.280 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 111.759 | 0.000 | 111.759 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.622 | 7.451 | 0.346 | 0.281 |
| Parakeet (direct pd.DataFrame) | 19.139 | 8.140 | 0.207 | 0.136 |
| cuDF (GPU) | 15.809 | — | 0.626 | — |
| pandas (eager) | — | 223.570 | — | 0.227 |
| Polars | — | 258.943 | — | 0.289 |
| DuckDB | — | 10.559 | — | 0.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 176.924 | 162.026 | 338.950 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 178.919 | 0.893 | 179.811 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 270.285 | 0.000 | 270.285 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 125.536 | 0.000 | 125.536 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.225 | 0.678 | 0.179 | 0.111 |
| PyTorch (eager) | 0.754 | 27.585 | 0.051 | 0.047 |
| PyTorch (torch.compile) | 0.144 | 0.546 | 3.612 | 2.001 |
| JAX (jit) | 0.234 | 1.692 | 0.285 | 0.040 |
| Python class + NumPy (eager) | — | 86.358 | — | 0.085 |
| Numba (parallel) | — | 5.995 | — | 0.384 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 77.828 | 96.835 | 174.664 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 108.502 | 0.000 | 108.502 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.394 | 1.956 | 0.159 | 0.084 |
| Parakeet (Alphabet LUT) | 0.431 | 0.903 | 0.152 | 0.120 |
| Parakeet (loop) | 0.194 | 0.334 | 0.176 | 0.105 |
| PyTorch (eager) | 0.992 | 47.625 | 0.060 | 0.062 |
| PyTorch (torch.compile) | 0.187 | 9.175 | 0.448 | 0.736 |
| JAX (jit) | 0.178 | 48.448 | 0.172 | 0.061 |
| NumPy (broadcast) | — | 55.386 | — | 0.054 |
| Numba (parallel) | — | 5.995 | — | 0.350 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 72.001 | 83.507 | 155.508 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 71.782 | 77.099 | 148.882 | 0 | 0 |
    | Parakeet (loop) | A100 | 79.408 | 93.320 | 172.728 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 78.745 | 0.000 | 78.745 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 117.648 | 0.000 | 117.648 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 103.763 | 0.000 | 103.763 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.611 | 0.998 | 1.632 | 0.777 |
| Parakeet (native pandas inputs) | 5.158 | 1.163 | 0.007 | 0.001 |
| cuDF (GPU) | 26.210 | — | 0.028 | — |
| pandas (eager) | — | 3.158 | — | 0.005 |
| Polars | — | 6.823 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,279.252 | 320.345 | 1,599.597 | 14 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 773.455 | 0.000 | 773.455 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.396 | 0.083 | 0.231 | 0.121 |
| Parakeet (native pandas inputs) | 9.653 | 0.222 | 0.012 | 0.000 |
| cuDF (GPU) | 27.304 | — | 0.028 | — |
| pandas (eager) | — | 8.777 | — | 0.012 |
| Polars | — | 1.218 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 142.474 | 75.568 | 218.042 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 119.191 | 0.000 | 119.191 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.366 | 1.674 | 0.288 | 0.138 |
| Parakeet (native pandas input) | 23.213 | 2.563 | 0.026 | 0.003 |
| cuDF (GPU) | 4.393 | — | 0.007 | — |
| pandas (eager) | — | 60.206 | — | 0.090 |
| Polars | — | 3.554 | — | 0.006 |
| DuckDB | — | 11.852 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 94.688 | 187.206 | 281.894 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 133.603 | 0.000 | 133.603 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.632 | 0.141 | 0.630 | 0.304 |
| Parakeet (native categorical input) | 5.894 | 0.355 | 0.021 | 0.001 |
| cuDF (GPU) | 5.833 | — | 0.010 | — |
| pandas (eager) | — | 34.532 | — | 0.040 |
| Polars | — | 0.873 | — | 0.002 |
| DuckDB | — | 20.275 | — | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 473.915 | 135.187 | 609.101 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 301.208 | 0.000 | 301.208 | 0 | 0 |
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
| Parakeet (array expressions) | 0.251 | 1.089 |
| Parakeet (comprehension) | 0.159 | 0.257 |
| Parakeet (parallel primitives) | 0.260 | 0.287 |
| Parakeet (mapped kernel) | 0.155 | 0.259 |
| Parakeet (for loop) | 0.157 | 0.263 |
| Numba (parallel) | 0.083 | 0.759 |
| Faiss (IndexFlatL2) | 0.054 | 0.002 |
| SciPy (cKDTree) | 2.396 | 0.004 |
| scikit-learn (brute) | 3.533 | 0.012 |
| PyKeOps | 0.073 | 5.581 |
| NumPy | 7.211 | 0.009 |
| PyTorch (cdist) | 70.924 | 0.062 |
| torch.compile | 0.127 | 3.169 |
| PyTorch (blocked GEMM) | 68.371 | 0.055 |
| torch.compile (blocked GEMM) | 15.002 | 0.129 |
| JAX jit (blocked GEMM) | 0.355 | 0.079 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 961.929 | 0.000 | 961.929 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 255.541 | 0.000 | 255.541 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 285.428 | 0.000 | 285.428 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 256.930 | 0.000 | 256.930 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 261.455 | 0.000 | 261.455 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.921 | 1.303 |
| Parakeet (nn helpers) | 0.381 | 0.087 |
| Parakeet (comprehension) | 0.168 | 0.331 |
| Parakeet (parallel primitives) | 0.324 | 0.082 |
| Parakeet (for loop) | 0.454 | 0.175 |
| Numba (parallel) | 5.989 | 1.192 |
| PyKeOps | 5.993 | 5.630 |
| SciPy (cdist) | 1.408 | 0.004 |
| NumPy | 7.875 | 0.008 |
| PyTorch (cdist) | 93.011 | 0.094 |
| torch.compile | 0.118 | 1.050 |
| PyTorch (blocked GEMM) | 78.307 | 0.074 |
| torch.compile (blocked GEMM) | 20.994 | 0.152 |
| JAX jit (blocked GEMM) | 0.743 | 0.054 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 1,299.963 | 0.000 | 1,299.963 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 85.239 | 0.000 | 85.239 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 329.295 | 0.000 | 329.295 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 79.779 | 0.000 | 79.779 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 173.210 | 0.000 | 173.210 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.742 | 0.035 |
| Parakeet (comprehension) | 1.420 | 0.002 |
| Parakeet (parallel primitives) | 1.417 | 0.002 |
| Parakeet (mapped kernel) | 0.757 | 0.002 |
| Parakeet (for loop) | 0.764 | 0.002 |
| Numba (parallel) | 3.434 | 0.004 |
| Faiss (IndexFlatL2) | 0.666 | 0.010 |
| SciPy (cKDTree) | 10.582 | 0.011 |
| scikit-learn (brute) | 126.931 | 0.114 |
| PyKeOps | 2.432 | 5.557 |
| NumPy | 312.791 | 0.321 |
| PyTorch (cdist) | 92.450 | 0.059 |
| torch.compile | 38.985 | 0.919 |
| PyTorch (blocked GEMM) | 336.055 | 0.367 |
| torch.compile (blocked GEMM) | 1.087 | 0.881 |
| JAX jit (blocked GEMM) | 3.422 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 32.611 | 0.000 | 32.611 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 1.634 | 0.003 |
| Parakeet (nn helpers) | 1.608 | 0.004 |
| Parakeet (comprehension) | 2.073 | 0.003 |
| Parakeet (parallel primitives) | 1.563 | 0.002 |
| Parakeet (for loop) | 3.110 | 0.004 |
| Numba (parallel) | 13.714 | 0.011 |
| PyKeOps | 4.727 | 5.607 |
| SciPy (cdist) | 76.336 | 0.078 |
| NumPy | 333.573 | 0.335 |
| PyTorch (cdist) | 112.234 | 0.146 |
| torch.compile | 4.221 | 1.032 |
| PyTorch (blocked GEMM) | 355.218 | 0.302 |
| torch.compile (blocked GEMM) | 1.424 | 1.198 |
| JAX jit (blocked GEMM) | 4.884 | 0.066 |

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
| Parakeet (array expressions) | 0.405 | 0.304 |
| Parakeet (nn helpers) | 0.431 | 0.408 |
| Parakeet (parallel primitives) | 0.456 | 0.335 |
| Numba (parallel) | 2.049 | 0.957 |
| NumPy | 6.502 | 0.009 |
| PyTorch SDPA | 210.597 | 0.351 |
| torch.compile | 144.256 | 0.225 |
| JAX jit (causal SDPA) | 1.179 | 0.075 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 300.581 | 0.000 | 300.581 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 405.269 | 0.000 | 405.269 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 332.951 | 0.000 | 332.951 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.742 | 0.197 |
| Parakeet (nn helpers) | 0.740 | 0.072 |
| Parakeet (parallel primitives) | 0.750 | 0.228 |
| Numba (parallel) | 25.104 | 0.597 |
| NumPy | 3.296 | 0.006 |
| PyTorch (cross_entropy) | 17.989 | 0.019 |
| torch.compile | 21.000 | 1.085 |
| JAX jit (blocked logsumexp) | 2.118 | 0.079 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 194.341 | 0.000 | 194.341 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 69.653 | 0.000 | 69.653 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 226.015 | 0.000 | 226.015 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parallel primitives) | 0.131 | 0.170 |
| Parakeet (comprehension) | 0.118 | 0.165 |
| Parakeet (array expressions) | 0.072 | 0.166 |
| Parakeet (for loop) | 0.057 | 0.166 |
| Numba (parallel) | 11.267 | 1.372 |
| Numba (serial) | 0.285 | 0.315 |
| NumPy | 0.747 | 0.001 |
| PyTorch (scatter_add) | 0.632 | 0.001 |
| torch.compile | 0.631 | 0.933 |
| JAX jit (segment sum) | 0.536 | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | 32-core CPU | 167.447 | 0.000 | 167.447 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 163.076 | 0.000 | 163.076 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 164.363 | 0.000 | 164.363 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 163.921 | 0.000 | 163.921 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v2.1.0 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`857e64ca7b14`](https://github.com/iskandr/parakeet/commit/857e64ca7b14a9f296427f0c210bb816eeacb69d).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v2.1.0/benchmarks)

Run the registered suites on the indicated hardware with the following commands.

```bash
python -m benchmarks --device cuda --benchmarks all --scale suite --clean-cache --out-dir results/a100
python -m benchmarks --device cpu --threads 32 --benchmarks all --scale suite --clean-cache --out-dir results/cpu32
python -m benchmarks.gpu_pairwise_fold --output results/a100/pairwise.json
python -m benchmarks.release_comparison cpu results/cpu32/shape_reuse.json --scale release --all-tasks --threads 32 --repeats 11
```

Regenerate the figures and timing tables from the committed bundles with `python -m tools.render_release_benchmarks`.

### Multi-GPU architecture scaling (A100, H100, H200, B200) {#multi-gpu-architecture-scaling-a100-h100-h200-b200}

Identical unmodified Parakeet Python source was also measured on NVIDIA Hopper (`H100 80GB HBM3`, `H200 141GB HBM3e`, `sm_90a`) and Blackwell (`B200 180GB`, `sm_100a`) GPUs via Modal (`CUDA 12.9`, default `PARAKEET_BLAS=1` and pure-compiled `PARAKEET_BLAS=0`, `tests/test_cuda_hardware_agnostic.py` passing on all four GPUs) with zero architecture flags or user-code changes. On `sm_100a`, [`select_cuda_matrix_unit_backend`](https://github.com/iskandr/parakeet/blob/v2.1.0/parakeet/backends/gpu_modern_mma.py) automatically promotes pipelined warp-specialized TMA + Lock-Free Split-K + hardware RTNE TF32 `tcgen05` + TMEM GEMMs and captures monolithic CUDA graphs for 1-CTA WS-TMA and non-cluster fallback kernels.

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
| Parakeet (planned) | 0.168 | 0.840 | 1.428 | 1.092 |
| Parakeet (source order) | 0.172 | 0.548 | 0.136 | 0.064 |
| JAX jit (factored) | 0.175 | 1.563 | 0.177 | 0.049 |
| PyTorch (factored) | 0.102 | 0.187 | 0.070 | 0.002 |
| PyTorch (torch.compile) | 0.110 | 0.203 | 2.996 | 2.226 |
| Numba (factored) | — | 0.171 | — | 0.657 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,093.906 | 312.943 | 1,406.850 | 0 | 0 |
    | Parakeet (source order) | A100 | 128.531 | 0.909 | 129.440 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 954.298 | 0.000 | 954.298 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 61.217 | 0.000 | 61.217 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.120 | 0.030 | 0.458 | 0.174 |
| Parakeet (source order) | 3.449 | 0.098 | 0.363 | 0.101 |
| JAX jit (factored) | 0.127 | 0.217 | 0.153 | 0.040 |
| PyTorch (factored) | 0.069 | 0.093 | 0.029 | 0.002 |
| PyTorch (torch.compile) | 0.072 | 0.099 | 0.538 | 0.892 |
| Numba (parallel) | — | 0.040 | — | 0.636 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 103.074 | 349.328 | 452.401 | 0 | 0 |
    | Parakeet (source order) | A100 | 84.790 | 270.908 | 355.698 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 172.511 | 0.000 | 172.511 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 99.305 | 0.000 | 99.305 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.119 | 0.043 | 1.418 | 0.691 |
| Parakeet (source order) | 5.714 | 2.175 | 0.413 | 0.105 |
| JAX jit (factored) | 0.103 | 0.747 | 0.151 | 0.044 |
| PyTorch (factored) | 0.067 | 0.099 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.073 | 0.036 | 0.417 | 0.721 |
| Numba (parallel) | — | 0.029 | — | 0.825 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,062.383 | 349.659 | 1,412.041 | 0 | 0 |
    | Parakeet (source order) | A100 | 88.089 | 315.717 | 403.806 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 688.992 | 0.000 | 688.992 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 101.166 | 0.000 | 101.166 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.567 | 6.417 | 0.262 | 0.083 |
| Parakeet (separate projections) | 1.571 | 6.311 | 0.152 | 0.078 |
| JAX jit (factored) | 1.637 | 22.623 | 7.018 | 0.090 |
| PyTorch (factored) | 1.358 | 12.679 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.247 | 12.520 | 0.802 | 0.776 |
| Numba (factored) | — | 12.475 | — | 0.732 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 110.017 | 3.825 | 113.841 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 130.179 | 9.725 | 139.904 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 71.367 | 0.000 | 71.367 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 64.993 | 0.000 | 64.993 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.155 | 0.439 | 0.139 | 0.126 |
| Parakeet (NVRTC) | 0.156 | Not run on this backend | 0.108 | — |
| JAX jit | 0.195 | 0.562 | 0.155 | 0.015 |
| PyTorch (eager) | 0.291 | 7.849 | 0.013 | 0.008 |
| PyTorch (torch.compile) | 0.109 | 0.554 | 0.572 | 0.817 |
| Numba (parallel) | — | 6.814 | — | 0.634 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 77.844 | 57.903 | 135.747 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 14.650 | 90.832 | 105.482 | 0 | 0 |
    | Parakeet | 32-core CPU | 123.296 | 0.000 | 123.296 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.619 | 1.360 | 1.371 | 1.170 |
| JAX jit (sorted segment reductions) | 1.230 | 46.355 | 0.393 | 0.286 |
| PyTorch (scatter_reduce + autograd) | 1.663 | 40.381 | 0.136 | 0.051 |
| Numba (parallel) | — | 8.315 | — | 1.627 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,078.623 | 272.272 | 1,350.894 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,038.883 | 0.000 | 1,038.883 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.458 | 3.763 | 0.315 | 0.004 |
| JAX jit (rolling hyperplane JVP) | 4.588 | 35.342 | 0.166 | 0.132 |
| PyTorch (rolling hyperplane JVP) | 249.646 | 181.837 | 0.247 | 0.189 |
| Numba (parallel wavefront JVP) | — | 7.547 | — | 0.007 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 147.177 | 154.938 | 302.115 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.615 | 2.612 | 0.347 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.753 | 10.915 | 0.183 | 0.121 |
| PyTorch (rolling hyperplanes) | 122.908 | 91.467 | 0.221 | 0.093 |
| Numba (parallel wavefront) | — | 3.842 | — | 0.992 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 127.340 | 196.268 | 323.608 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.346 | 0.243 | 1.321 | 0.949 |
| Parakeet (Arrow input) | 19.979 | 8.720 | 0.363 | 0.163 |
| cuDF (GPU Categorical) | 4.179 | — | 0.037 | — |
| pandas Categorical | — | 1.185 | — | 0.002 |
| PyArrow (compute) | — | 375.368 | — | 0.392 |
| Polars (Categorical) | — | 7.268 | — | 0.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,155.138 | 123.990 | 1,279.128 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 207.868 | 120.407 | 328.274 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 819.297 | 0.000 | 819.297 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 147.824 | 0.000 | 147.824 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.141 | 0.078 | 0.203 | 0.083 |
| JAX jit (static dictionary) | 0.155 | 0.671 | 0.264 | 0.047 |
| PyTorch (static dictionary) | 0.085 | 3.145 | 0.036 | 0.007 |
| PyTorch (torch.compile) | 0.079 | 5.088 | 2.994 | 2.207 |
| Numba (parallel) | — | 0.063 | — | 0.525 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 137.862 | 61.683 | 199.545 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 80.870 | 0.000 | 80.870 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.394 | 3.751 | 1.105 | 0.895 |
| JAX jit (packed gather) | 0.396 | 9.384 | 0.105 | 0.066 |
| PyTorch (packed gather) | 1.634 | 89.467 | 0.090 | 0.088 |
| PyTorch (torch.compile) | 0.278 | 2.525 | 3.224 | 2.084 |
| Numba (parallel) | — | 2.113 | — | 0.519 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,026.122 | 60.091 | 1,086.213 | 0 | 0 |
    | Parakeet | 32-core CPU | 759.382 | 0.000 | 759.382 | 0 | 0 |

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
| Parakeet | 0.326 | 2.580 | 0.277 | 0.133 |
| PyTorch matmul | 0.055 | 3,107.679 | 0.157 | 3.229 |
| torch.compile | 0.129 | 3,297.297 | 0.135 | 3.154 |
| JAX (jit) | 0.133 | 1.908 | 1.321 | 0.034 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 83.203 | 0.116 | 83.319 | 0 | 0 |
    | Parakeet | 32-core CPU | 128.949 | 0.000 | 128.949 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.336 | 0.585 | 0.103 | 0.110 |
| PyTorch matmul | 0.096 | 111.140 | 0.001 | 0.112 |
| torch.compile | 0.114 | 112.809 | 0.163 | 0.234 |
| JAX (jit) | 0.117 | 0.879 | 1.251 | 0.029 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 86.850 | 0.114 | 86.964 | 0 | 0 |
    | Parakeet | 32-core CPU | 105.925 | 0.000 | 105.925 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.344 | 2.115 | 0.166 | 0.105 |
| PyTorch matmul | 0.050 | 3.859 | 0.132 | 0.015 |
| torch.compile | 0.107 | 2.819 | 0.127 | 0.094 |
| JAX (jit) | 0.148 | 1.189 | 1.373 | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 18.042 | 0.099 | 18.141 | 0 | 0 |
    | Parakeet | 32-core CPU | 100.540 | 0.000 | 100.540 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.341 | 0.337 | 0.030 | 0.110 |
| PyTorch matmul | 0.098 | 0.325 | 0.001 | 0.001 |
| torch.compile | 0.111 | 0.363 | 0.153 | 0.110 |
| JAX (jit) | 0.115 | 0.531 | 1.294 | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 21.471 | 0.103 | 21.574 | 0 | 0 |
    | Parakeet | 32-core CPU | 106.974 | 0.000 | 106.974 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.653 | 3.386 | 0.003 | 0.270 |
| PyTorch eager | 0.495 | 6.160 | 0.001 | 0.004 |
| torch.compile | 0.437 | 1.460 | 1.358 | 1.739 |
| JAX (jit value_and_grad) | 0.264 | 3.044 | 0.204 | 0.073 |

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
| Parakeet (native module) | 6.954 | 10.110 | 6.335 | 2.651 |
| PyTorch eager | 6.847 | 10.733 | 0.008 | 0.059 |
| torch.compile | 2.935 | 4.709 | 5.436 | 4.848 |
| JAX (jit value_and_grad) | 1.211 | 19.859 | 63.083 | 0.668 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 903.216 | 903.216 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.504 | 2.082 | 2.868 | 1.289 |
| PyTorch eager | 0.252 | 0.746 | 0.090 | 0.005 |
| torch.compile | 0.276 | 0.890 | 4.170 | 3.069 |
| JAX (jit) | 0.377 | 1.028 | 8.800 | 0.038 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,250.773 | 485.647 | 2,736.420 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,154.867 | 0.000 | 1,154.867 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.697 | 1.365 | 1.463 | 0.986 |
| Parakeet (resident arrays) | 0.292 | 1.139 | 0.100 | 0.138 |
| xarray with CuPy | 0.773 | — | 0.302 | — |
| JAX (jit) | 0.220 | 34.809 | 0.441 | 0.084 |
| PyTorch (eager) | 0.485 | 15.152 | 0.042 | 0.018 |
| PyTorch (torch.compile) | 0.141 | 8.988 | 3.969 | 2.299 |
| xarray with NumPy | — | 71.901 | — | 0.071 |
| Numba (parallel) | — | 6.007 | — | 0.863 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,099.015 | 328.865 | 1,427.879 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 95.509 | 0.793 | 96.302 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 853.142 | 0.000 | 853.142 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 135.538 | 0.000 | 135.538 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.842 | 0.622 | 0.751 | 0.269 |
| Parakeet (resident arrays) | 0.112 | 0.031 | 0.263 | 0.166 |
| xarray with CuPy | 1.367 | — | 0.163 | — |
| JAX (jit) | 0.123 | 1.268 | 0.278 | 0.038 |
| PyTorch (eager) | 0.139 | 53.990 | 0.079 | 0.054 |
| PyTorch (torch.compile) | 0.061 | 11.996 | 1.238 | 0.828 |
| xarray with NumPy | — | 28.569 | — | 0.042 |
| Numba (parallel) | — | 0.021 | — | 0.570 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 395.217 | 345.693 | 740.911 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 98.707 | 161.028 | 259.735 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 265.860 | 0.000 | 265.860 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 164.677 | 0.000 | 164.677 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.470 | 0.364 | 0.349 | 0.159 |
| CuPy sparse | 1.157 | — | 0.940 | — |
| PyTorch (sparse CSR) | 0.326 | 0.469 | 0.080 | 0.004 |
| JAX (jit segment_sum) | 1.093 | 27.953 | 0.130 | 0.093 |
| SciPy sparse | — | 44.242 | — | 0.045 |
| Numba (parallel) | — | 0.327 | — | 1.115 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 183.949 | 157.421 | 341.370 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 155.826 | 0.000 | 155.826 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.605 | 1.186 | 0.390 | 0.205 |
| CuPy | 2.369 | — | 1.925 | — |
| Parakeet (Arrow batch to result) | 6.996 | 4.475 | 0.012 | 0.005 |
| PyTorch (eager) | 1.298 | 2.078 | 0.120 | 0.005 |
| JAX (jit) | 0.264 | 2.217 | 0.417 | 0.169 |
| NumPy | — | 4.312 | — | 0.008 |
| Numba (parallel) | — | 4.116 | — | 1.393 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 149.860 | 230.193 | 380.053 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 198.940 | 0.000 | 198.940 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.434 | 0.937 | 6.966 | 1.391 |
| CuPy | 2.001 | — | 0.944 | — |
| PyTorch (unique + bincount) | 2.340 | 3.742 | 0.144 | 0.009 |
| JAX (jit sort + segment_sum) | 1.673 | 8.502 | 0.153 | 0.090 |
| NumPy | — | 37.703 | — | 0.045 |
| Numba (parallel) | — | 0.301 | — | 2.107 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,883.924 | 463.959 | 2,347.883 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 1,260.916 | 0.000 | 1,260.916 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.397 | 0.992 | 2.106 | 1.342 |
| CuPy | 1.057 | — | 1.792 | — |
| PyTorch (eager) | 0.690 | 18.726 | 0.192 | 0.018 |
| JAX (jit) | 7.968 | 15.748 | 1.861 | 0.680 |
| NumPy | — | 64.338 | — | 0.070 |
| Numba (parallel) | — | 0.378 | — | 1.745 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,598.929 | 477.729 | 2,076.658 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,208.616 | 0.000 | 1,208.616 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.389 | 0.400 | 0.627 | 0.221 |
| CuPy | 0.563 | — | 1.097 | — |
| PyTorch (autograd) | 1.123 | 1.098 | 0.111 | 0.003 |
| JAX (jit value_and_grad) | 0.159 | 0.512 | 0.255 | 0.072 |
| NumPy | — | 2.978 | — | 0.003 |
| Numba (parallel) | — | 0.059 | — | 1.407 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 265.192 | 355.021 | 620.212 | 0 | 0 |
    | Parakeet | 32-core CPU | 217.163 | 0.000 | 217.163 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.234 | 0.314 | 1.558 | 0.182 |
| CuPy | 0.339 | — | 0.345 | — |
| PyTorch (eager) | 0.252 | 0.557 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.077 | 11.997 | 3.804 | 2.352 |
| JAX (jit) | 0.122 | 0.443 | 0.098 | 0.046 |
| NumPy | — | 1.933 | — | 0.002 |
| Numba (parallel) | — | 0.044 | — | 0.645 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,390.839 | 161.069 | 1,551.908 | 2 | 0 |
    | Parakeet | 32-core CPU | 179.631 | 0.000 | 179.631 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.475 | 0.654 | 0.511 | 0.345 |
| CuPy | 0.975 | — | 0.002 | — |
| PyTorch (autograd) | 1.382 | 1.954 | 0.002 | 0.120 |
| JAX (jit value_and_grad) | 0.172 | 1.099 | 0.168 | 0.088 |
| NumPy | — | 5.553 | — | 0.006 |
| Numba (parallel) | — | 0.082 | — | 1.130 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 245.548 | 258.145 | 503.693 | 2 | 0 |
    | Parakeet | 32-core CPU | 342.562 | 0.000 | 342.562 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.242 | 0.223 | 0.412 | 0.126 |
| CuPy | 0.134 | — | 0.422 | — |
| PyTorch (eager) | 0.113 | 0.284 | 0.002 | 0.033 |
| PyTorch (torch.compile) | 0.110 | 0.081 | 0.744 | 0.714 |
| JAX (jit) | 0.128 | 0.131 | 0.412 | 0.036 |
| NumPy | — | 1.605 | — | 0.002 |
| Numba (parallel) | — | 23.993 | — | 2.634 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 150.017 | 156.060 | 306.077 | 0 | 0 |
    | Parakeet | 32-core CPU | 123.457 | 0.000 | 123.457 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.109 | 0.027 | 0.199 | 0.104 |
| RDKit bulk (CPU) | 0.139 | 0.092 | 0.000 | 0.001 |
| PyTorch (LUT popcount) | 0.320 | 0.430 | 0.035 | 0.001 |
| PyTorch (torch.compile) | 0.059 | 0.079 | 0.817 | 0.967 |
| JAX (jit popcount) | 0.122 | 0.032 | 0.077 | 0.052 |
| Numba (parallel) | — | 0.014 | — | 0.536 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 92.316 | 103.610 | 195.926 | 0 | 0 |
    | Parakeet | 32-core CPU | 102.175 | 0.000 | 102.175 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.621 | 30.200 | 0.052 | 0.032 |
| RDKit parse and bulk (CPU) | 30.725 | 19.373 | 0.034 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.258 | 1.532 | 1.284 | 1.040 |
| JAX ragged_dot | 1.086 | 33.878 | 7.707 | 0.085 |
| PyTorch (grouped matmul) | 2.692 | 2.288 | 0.032 | 0.072 |
| Numba (parallel) | — | 2.849 | — | 0.695 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,114.141 | 150.920 | 1,265.061 | 0 | 0 |
    | Parakeet | 32-core CPU | 907.803 | 0.000 | 907.803 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.227 | 0.272 | 0.168 | 0.107 |
| CuPy | 0.595 | — | 0.656 | — |
| PyTorch (eager) | 0.462 | 8.985 | 0.114 | 0.010 |
| PyTorch (torch.compile) | 0.337 | 5.689 | 3.441 | 2.462 |
| JAX (jit) | 0.323 | 4.924 | 0.140 | 0.060 |
| NumPy | — | 15.274 | — | 0.020 |
| Numba (parallel) | — | 0.129 | — | 0.598 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 103.374 | 59.635 | 163.008 | 0 | 0 |
    | Parakeet | 32-core CPU | 104.238 | 0.000 | 104.238 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.216 | 0.066 | 0.144 | 0.084 |
| CuPy | 0.401 | — | 0.224 | — |
| PyTorch (eager) | 0.292 | 5.261 | 0.015 | 0.005 |
| PyTorch (torch.compile) | 0.328 | 5.327 | 0.304 | 0.677 |
| JAX (jit) | 0.275 | 3.769 | 0.048 | 0.043 |
| NumPy | — | 6.847 | — | 0.007 |
| Numba (parallel) | — | 0.157 | — | 0.341 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 75.781 | 64.932 | 140.713 | 0 | 0 |
    | Parakeet | 32-core CPU | 82.469 | 0.000 | 82.469 | 0 | 0 |

<!-- end measurements -->

## 28. Data-parallel JSON and NDJSON parsing

Three byte-level parsing workloads express `simdjson` / `gpJSON`-style parallel parsing purely in Parakeet's general data-parallel operators with zero parser-specific intrinsics: associative [`par.scan`](operators.md#scan) ([`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan)) for backslash-escape runs, XOR quote parity, and `{}`/`[]` nesting depth, [`IndexFilter`](ir-reference.md#parakeet.syntax.ir.IndexFilter) compaction for structural token indexes, and [`par.parfor`](operators.md#parfor) ([`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap)) over line/record spans for parallel columnar NDJSON and nested JSON field extraction. Every arm is verified element-for-element against Python's `json.loads` (and `structural_index_numpy` on Stage 1), running the exact same Parakeet Python functions on both 32-core CPU and NVIDIA CUDA. [Workloads and references](https://github.com/iskandr/parakeet/blob/v2.1.0/benchmarks/json_parsing.py)

<!-- measurements json_parsing -->

### JSON structural indexing (22.6 MB, 300,000 nested objects)

![JSON structural indexing (22.6 MB, 300,000 nested objects)](assets/release/json_parsing-structural_index.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural scan) | 5.562 | 62.083 | 1.667 | 1.083 |
| CuPy (vectorized) | 10.791 | — | 1.212 | — |
| PyTorch (CUDA vectorized) | 114.113 | — | 0.253 | — |
| JAX (jit associative_scan) | 8.030 | 233.909 | 4.879 | 0.500 |
| NumPy (vectorized) | — | 625.740 | — | 0.623 |
| PyTorch (vectorized) | — | 493.402 | — | 0.472 |
| Numba (serial scan) | — | 92.113 | — | 0.529 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural scan) | A100 | 1,108.184 | 530.016 | 1,638.199 | 0 | 0 |
    | Parakeet (structural scan) | 32-core CPU | 901.227 | 0.000 | 901.227 | 0 | 0 |

### NDJSON log to typed columns (27.7 MB, 500,000 records)

![NDJSON log to typed columns (27.7 MB, 500,000 records)](assets/release/json_parsing-ndjson_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel line parse) | 0.690 | 2.929 | 0.484 | 0.195 |
| CuPy RawKernel (parallel line parse) | 0.814 | — | 0.082 | — |
| cuDF (GPU read_json) | 32.096 | — | 0.114 | — |
| Python (json.loads) | — | 1,519.988 | — | 1.511 |
| orjson (loads) | — | 435.542 | — | 0.442 |
| pandas (read_json) | — | 771.524 | — | 0.797 |
| PyArrow (read_json) | — | 27.895 | — | 0.036 |
| Polars (read_ndjson) | — | 19.798 | — | 0.035 |
| Numba (parallel) | — | 19.111 | — | 2.833 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel line parse) | A100 | 319.236 | 155.858 | 475.094 | 0 | 0 |
    | Parakeet (parallel line parse) | 32-core CPU | 189.408 | 0.000 | 189.408 | 0 | 0 |

### Nested JSON array extraction (22.6 MB, 300,000 records)

![Nested JSON array extraction (22.6 MB, 300,000 records)](assets/release/json_parsing-nested_json.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural index + parse) | 7.291 | 64.845 | 0.660 | 0.432 |
| Python (json.loads + extract) | 885.623 | 636.961 | 0.873 | 0.648 |
| orjson (loads + extract) | 633.474 | 469.176 | 0.639 | 0.463 |
| pandas (json_normalize) | — | 2,446.048 | — | 2.486 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural index + parse) | A100 | 396.295 | 241.188 | 637.483 | 6 | 0 |
    | Parakeet (structural index + parse) | 32-core CPU | 369.058 | 0.000 | 369.058 | 0 | 0 |

<!-- end measurements -->
