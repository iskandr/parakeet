# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.2 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.2) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## Contents

| Category | Benchmarks |
|---|---|
| **Core array, ML &amp; attention** | [1. Exact 1-NN](#exact-1-nn-search) · [2. Gaussian / RBF](#gaussian-rbf-kernel-regression) · [3. Causal attention](#causal-self-attention) · [4. GBDT &amp; trees](#gbdt-histogram-split-and-decision-tree-training) · [5. Linear cross-entropy](#linear-cross-entropy) · [6. nanoGPT &amp; CUDA compilers](#end-to-end-nanogpt-training-nvidia-a100) · [22. PyTorch across compilers](#22-one-pytorch-function-across-compilers) |
| **Scientific, numerical &amp; graph** | [7. 2D bilateral filter](#2d-bilateral-image-filter) · [8. Sinkhorn OT](#sinkhorn-optimal-transport) · [9. Lorenz-63 RK4](#lorenz-63-rk4-chaotic-ode-ensemble) · [10. L2 logistic regression](#l2-regularized-logistic-regression) · [11. Sparse graph &amp; sequence DP](#sparse-graph-and-sequence-dynamic-programming) · [12. Scientific computing (Numba suite)](#scientific-computing-numba-benchmark-suite-32-core-cpu) · [19. N-D causal wavefronts](#19-n-dimensional-causal-wavefronts) |
| **Data-parallel, ragged &amp; irregular** | [17. Distributive index-network planning](#17-distributive-index-network-planning) · [18. Nested CSR log pooling](#18-nested-csr-log-pooling-and-gradient) · [25. Typed posting indexes](#25-typed-posting-indexes) · [27. Irregular histories, tokens &amp; grouped products](#27-irregular-histories-token-counts-and-grouped-products) |
| **Bioinformatics &amp; atomistic** | [13. Bioinformatics &amp; structural biology](#bioinformatics-and-structural-biology-32-core-cpu) · [21. Sub-byte sequence indexing](#21-sub-byte-sequence-indexing) · [24. Sparse products &amp; alignment coverage](#24-sparse-products-and-alignment-coverage) · [26. Periodic atomistic &amp; molecular](#26-periodic-atomistic-and-molecular-workloads) |
| **Tabular, pandas &amp; labeled arrays** | [14. Tabular / pandas &amp; idiomatic Python](#tabular-pandas-and-idiomatic-python-styles) · [20. Dictionary label comparisons](#20-dictionary-label-comparisons) · [23. Labeled climate arrays](#23-labeled-climate-arrays) |
| **Compile times &amp; methodology** | [15. Cold compile times](#cold-compile-times-first-call-vs-warmed-runtime) · [16. Unified suite, methodology &amp; raw data](#hardware-methodology-and-raw-data) |

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 77.3 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 8.645 | 112.722 | 1.344 | 1.003 |
| Parakeet (comprehension) | 9.992 | 112.900 | 0.337 | 0.538 |
| Parakeet (par.* combinators) | 10.189 | 112.431 | 0.980 | 0.598 |
| Parakeet (par.map) | 10.043 | 111.582 | 0.336 | 0.606 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.005 | 416.929 | 0.191 | 0.372 |
| torch.compile | 4.898 | 197.959 | 8.907 | 15.809 |
| PyTorch (blocked GEMM) | 14.537 | 4,368.566 | 0.015 | 4.300 |
| torch.compile (broadcast) | 18.721 | — | 4.503 | — |
| JAX jit | 32.850 | — | 4.809 | — |
| JAX jit (blocked GEMM) | 8.250 | 151.716 | 2.179 | 0.316 |
| Faiss (IndexFlatL2) | 5.014 | 86.997 | 0.079 | 0.131 |
| PyKeOps | 16.123 | 330.266 | 0.145 | 7.245 |
| Numba (parallel) | — | 481.153 | — | 1.904 |
| SciPy (cKDTree) | — | 1,011.579 | — | 1.068 |
| scikit-learn (brute) | — | 1,615.012 | — | 1.613 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 305.124 | — | 1.301 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 644.179 | 663.613 | 1,307.792 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 320.687 | 1.324 | 322.011 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 316.828 | 648.423 | 965.251 | 0 | 0 |
    | Parakeet (par.map) | A100 | 319.907 | 1.312 | 321.219 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 697.062 | 0.000 | 697.062 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 425.605 | 0.000 | 425.605 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 485.776 | 0.000 | 485.776 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 495.655 | 0.000 | 495.655 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.578 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.646 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.630 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.709 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.386 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.700 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.415 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.764 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.370 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.102 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.818 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.983 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.382 | 92.686 | 1.929 | 0.882 |
| Parakeet (par.nn helpers) | 12.401 | 92.573 | 0.382 | 0.719 |
| Parakeet (comprehension) | 11.601 | 92.409 | 0.970 | 0.823 |
| Parakeet (par.* combinators) | 11.584 | 91.870 | 0.378 | 0.787 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.443 | 394.247 | 0.033 | 0.447 |
| torch.compile | 3.831 | 164.825 | 4.667 | 1.215 |
| PyTorch (blocked GEMM) | 13.104 | 2,859.801 | 0.024 | 2.936 |
| torch.compile (broadcast) | 9.882 | — | 5.274 | — |
| JAX jit | 20.076 | — | 1.581 | — |
| JAX jit (blocked GEMM) | 6.146 | 187.829 | 2.583 | 0.272 |
| PyKeOps | 13.589 | 286.892 | 0.120 | 5.685 |
| Numba (parallel) | — | 329.214 | — | 1.456 |
| SciPy (cdist) | — | 4,375.776 | — | 4.628 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 264.320 | — | 1.338 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 357.931 | 1,554.266 | 1,912.197 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 363.672 | 1.109 | 364.781 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 245.400 | 708.943 | 954.344 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 360.458 | 1.085 | 361.543 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 787.149 | 0.000 | 787.149 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 622.958 | 0.000 | 622.958 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 728.662 | 0.000 | 728.662 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 693.475 | 0.000 | 693.475 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.487 | 105.045 | 4.225 | 0.725 |
| Parakeet (par.nn helpers) | 5.491 | 104.726 | 0.287 | 0.720 |
| Parakeet (par.* combinators) | 5.456 | 105.024 | 4.166 | 0.873 |
| CuPy | 40.381 | — | 1.115 | — |
| PyTorch SDPA | 3.360 | 7,291.337 | 0.017 | 7.815 |
| torch.compile | 3.460 | 6,941.474 | 0.132 | 7.537 |
| JAX jit | 6.612 | — | 2.542 | — |
| JAX jit (causal SDPA) | 6.671 | 540.956 | 0.686 | 0.468 |
| Numba (parallel) | — | 549.517 | — | 1.760 |
| NumPy | — | 3,539.321 | — | 3.848 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 271.893 | 3,942.220 | 4,214.113 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 273.383 | 3.494 | 276.878 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 357.879 | 3,797.689 | 4,155.568 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 616.510 | 0.000 | 616.510 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 611.887 | 0.000 | 611.887 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 763.964 | 0.000 | 763.964 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 5.539 | 2.044 | 0.541 | 0.254 |
| Parakeet (comprehension) | 5.519 | 1.987 | 0.364 | 0.240 |
| Parakeet (NumPy broadcast) | 7.071 | 2.004 | 0.322 | 0.250 |
| Parakeet (for loop) | 7.054 | 2.003 | 0.375 | 0.243 |
| CuPy | 13.680 | — | 1.108 | — |
| PyTorch (scatter_add) | 10.650 | 36.218 | 0.069 | 0.036 |
| torch.compile | 5.369 | 36.427 | 0.808 | 0.905 |
| JAX jit | 6.841 | — | 0.488 | — |
| JAX jit (segment sum) | 8.695 | 39.443 | 0.494 | 0.088 |
| Numba (parallel) | — | 3.070 | — | 1.286 |
| Numba (serial) | — | 20.996 | — | 0.312 |
| NumPy | — | 55.368 | — | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 294.008 | 236.472 | 530.480 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 273.975 | 80.167 | 354.142 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 281.503 | 29.040 | 310.543 | 3 | 0 |
    | Parakeet (for loop) | A100 | 276.321 | 87.078 | 363.399 | 1 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 249.668 | 0.000 | 249.668 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 236.063 | 0.000 | 236.063 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 245.534 | 0.000 | 245.534 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 238.703 | 0.000 | 238.703 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 680.519 | 38.361 | 2.429 | 0.971 |
| Parakeet (BFS->DFS) | 681.021 | 38.512 | 2.460 | 1.157 |
| XGBoost (CUDA hist, 1 tree) | 7.915 | — | 0.054 | — |
| CatBoost (CUDA, 1 tree) | 1,214.862 | — | 0.353 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 167.092 | — | 0.893 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 180.604 | — | 0.980 |
| CatBoost (CPU, 1 tree) | — | 138.526 | — | 0.201 |
| scikit-learn (HistGB) | — | 383.651 | — | 0.459 |
| LightGBM (1 tree) | — | 8.890 | — | 0.874 |
| XGBoost (hist, 1 tree) | — | 3.304 | — | 0.379 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 868.169 | 267.753 | 1,135.922 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,004.889 | 363.421 | 1,368.310 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 718.100 | 0.000 | 718.100 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 858.499 | 0.000 | 858.499 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 792.461 | 0.000 | 792.461 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,112.806 | 0.000 | 1,112.806 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 380.743 | 17.872 | 0.443 | 0.023 |
| Parakeet (BFS->DFS) | 378.617 | 17.912 | 0.397 | 0.021 |
| XGBoost (CUDA hist, 1 tree) | 8.052 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,209.923 | — | 0.288 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 84.087 | — | 0.089 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 87.391 | — | 0.089 |
| CatBoost (CPU, 1 tree) | — | 135.308 | — | 0.149 |
| scikit-learn (HistGB) | — | 260.414 | — | 0.333 |
| LightGBM (1 tree) | — | 19.603 | — | 0.126 |
| XGBoost (hist, 1 tree) | — | 2.967 | — | 0.035 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 1.07 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.628 | 176.303 | 2.963 | 0.572 |
| Parakeet (par.nn helpers) | 15.535 | 188.502 | 0.247 | 0.595 |
| Parakeet (par.* combinators) | 12.127 | 176.084 | 0.695 | 0.689 |
| CuPy | 19.280 | — | 0.922 | — |
| PyTorch (cross_entropy) | 6.019 | 210.259 | 0.007 | 0.290 |
| torch.compile | 3.226 | 148.980 | 2.070 | 1.262 |
| JAX jit | 4.392 | — | 2.224 | — |
| JAX jit (blocked logsumexp) | 7.707 | 125.820 | 2.119 | 0.197 |
| Numba (parallel) | — | 903.990 | — | 1.588 |
| NumPy | — | 909.410 | — | 0.890 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,521.350 | 422.264 | 2,943.614 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 226.977 | 0.803 | 227.780 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 267.784 | 411.116 | 678.900 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 395.311 | 0.000 | 395.311 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 397.768 | 0.000 | 397.768 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 510.304 | 0.000 | 510.304 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.451 | 15.001 | 0.523 | 0.045 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.176 | 17.495 | 10.241 | 7.100 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.760 | 18.267 | 6.681 | 7.137 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.324 | Not run on this backend | 9.930 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.441 | Not run on this backend | 7.977 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.418 | 8.566 | 20.063 | 20.896 | 6.4e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.344 | — | 6.171 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.496 | — | 10.548 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.384 | 16.138 | 58.573 | 0.551 | 9.6e-08 | 9.9e-08 | — |
| JAX jit TF32 | 1.972 | — | 18.475 | — | 7.2e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,755.386 | 3,139.920 | 9,895.306 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,519.163 | 1,987.025 | 6,506.188 | 20 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,323.858 | 7,412.811 | 9,736.669 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,869.302 | 4,933.306 | 7,802.608 | 50 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 7,048.294 | 0.000 | 7,048.294 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,090.050 | 0.000 | 7,090.050 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 22.040 | 62.209 | 0.036 | 0.089 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.804 | 88.128 | 9.442 | 10.098 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 14.059 | 91.348 | 7.465 | 10.851 | 1.5e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 6.776 | Not run on this backend | 7.917 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 7.075 | Not run on this backend | 5.801 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 8.551 | 45.129 | 12.966 | 7.793 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.040 | — | 10.076 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.386 | — | 10.560 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.813 | 116.782 | 87.684 | 0.815 | 1.8e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.870 | — | 27.041 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,247.295 | 2,848.028 | 9,095.323 | 38 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,167.238 | 997.754 | 7,164.991 | 48 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,871.389 | 3,732.902 | 7,604.290 | 103 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,773.502 | 1,734.793 | 5,508.295 | 128 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 9,956.073 | 0.000 | 9,956.073 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 10,698.828 | 0.000 | 10,698.828 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.198 | 409.118 | 0.069 | 0.519 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 47.982 | 372.231 | 8.832 | 13.791 | 1.9e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 48.878 | 375.604 | 8.719 | 15.314 | 1.8e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 18.730 | Not run on this backend | 5.578 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 21.135 | Not run on this backend | 5.516 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.597 | 248.879 | 17.727 | 10.335 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.804 | — | 15.621 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 16.064 | — | 12.393 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.215 | 505.484 | 79.596 | 1.465 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.671 | — | 28.919 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,843.913 | 376.623 | 8,220.536 | 50 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,797.934 | 452.654 | 8,250.588 | 51 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,845.884 | 256.218 | 5,102.102 | 135 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,816.131 | 270.312 | 5,086.444 | 136 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,319.911 | 0.000 | 13,319.911 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 14,825.263 | 0.000 | 14,825.263 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.2/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.196 | 387.503 | 0.661 | 2.216 |
| Parakeet (2D comprehension) | 4.298 | 386.716 | 0.423 | 0.678 |
| PyTorch (CUDA eager) | 98.942 | — | 0.149 | — |
| PyTorch (CUDA torch.compile) | 28.511 | — | 3.813 | — |
| JAX (CUDA jit) | 13.217 | — | 11.854 | — |
| Numba (parallel) | — | 289.750 | — | 1.211 |
| PyTorch (shifted stencil) | — | 4,764.588 | — | 4.405 |
| PyTorch (torch.compile) | — | 1,528.140 | — | 16.987 |
| JAX (jit shifted stencil) | — | 1,040.988 | — | 1.389 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 468.311 | 170.032 | 638.343 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 251.135 | 164.949 | 416.085 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,803.734 | 0.000 | 1,803.734 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 302.933 | 0.000 | 302.933 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.627 | 125.143 | 2.742 | 0.996 |
| Parakeet (online parfor, O(N) mem) | 423.868 | 184.603 | 1.320 | 0.994 |
| PyTorch (CUDA eager) | 16.306 | — | 0.226 | — |
| PyTorch (CUDA torch.compile) | 3.413 | — | 0.689 | — |
| JAX (CUDA jit) | 5.093 | — | 0.406 | — |
| Numba (parallel online) | — | 300.187 | — | 1.703 |
| PyTorch (cdist + logsumexp) | — | 144.915 | — | 0.149 |
| PyTorch (torch.compile) | — | 65.836 | — | 1.136 |
| JAX (jit + logsumexp) | — | 120.520 | — | 0.255 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,575.972 | 1,148.855 | 2,724.827 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 619.473 | 210.024 | 829.498 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 867.360 | 0.000 | 867.360 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 807.642 | 0.000 | 807.642 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.249 | 61.519 | 0.292 | 0.244 |
| Parakeet (NumPy vectorized) | 6.738 | 62.218 | 0.503 | 0.366 |
| PyTorch (CUDA eager) | 450.376 | — | 0.463 | — |
| PyTorch (CUDA torch.compile) | 20.806 | — | 1.254 | — |
| JAX (CUDA jit) | 13.686 | — | 0.262 | — |
| Numba (parallel) | — | 365.900 | — | 0.839 |
| PyTorch (vectorized RK4) | — | 3,876.681 | — | 4.043 |
| PyTorch (torch.compile) | — | 55.198 | — | 1.628 |
| JAX (jit + fori_loop) | — | 949.004 | — | 1.036 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 185.356 | 98.117 | 283.473 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 329.152 | 161.943 | 491.095 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 180.288 | 0.000 | 180.288 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 301.720 | 0.000 | 301.720 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.994 | 65.009 | 0.798 | 0.422 |
| Parakeet (par.value_and_grad) | 31.155 | 64.349 | 0.734 | 0.511 |
| Parakeet (closed-form grad) | 27.981 | 62.374 | 0.565 | 0.447 |
| PyTorch (CUDA autograd) | 37.935 | — | 0.109 | — |
| PyTorch (CUDA torch.compile) | 13.235 | — | 3.351 | — |
| JAX (CUDA jit + value_and_grad) | 8.339 | — | 1.040 | — |
| NumPy (vectorized GD) | — | 195.105 | — | 0.191 |
| Numba (parallel) | — | 33.834 | — | 1.112 |
| PyTorch (autograd GD) | — | 81.187 | — | 0.084 |
| PyTorch (torch.compile) | — | 45.093 | — | 1.598 |
| JAX (jit + value_and_grad) | — | 493.435 | — | 0.601 |
| scikit-learn (L-BFGS solver) | — | 101.859 | — | 0.096 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 401.005 | 374.263 | 775.268 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 398.205 | 295.780 | 693.986 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 340.577 | 188.641 | 529.217 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 354.659 | 0.000 | 354.659 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 444.493 | 0.000 | 444.493 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 381.792 | 0.000 | 381.792 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.971 | 8.420 | 0.361 | 0.946 |
| Parakeet (comprehension) | 4.239 | 9.122 | 0.339 | 0.236 |
| JAX (sorted segment sum) | 7.875 | — | 0.204 | — |
| CuPy (CSR SpMV) | 6.523 | — | 9.764 | — |
| PyTorch (CUDA sparse CSR mm) | 3.343 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 8.457 | — | 0.356 |
| SciPy (scipy.sparse CSR) | — | 54.885 | — | 0.060 |
| Numba (parallel) | — | 4.384 | — | 1.248 |
| PyTorch (sparse CSR mm) | — | 9.760 | — | 0.073 |
| JAX (jit segment_sum) | — | 95.896 | — | 0.153 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 252.660 | 95.522 | 348.182 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 252.562 | 73.153 | 325.715 | 2 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 493.824 | 0.000 | 493.824 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 225.335 | 0.000 | 225.335 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 345.340 | 0.000 | 345.340 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.646 | 2.259 | 0.611 | 0.188 |
| JAX (batched anti-diagonals) | 4.589 | 95.737 | 0.137 | 0.174 |
| PyTorch (CUDA anti-diagonals) | 78.943 | — | 0.104 | — |
| PyTorch (CUDA torch.compile) | 10.490 | — | 1.812 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.620 | — | 0.232 |
| Numba (parallel) | — | 1.797 | — | 1.048 |
| NumPy (anti-diagonal batched) | — | 572.701 | — | 0.599 |
| PyTorch (anti-diagonal batched) | — | 141.305 | — | 0.146 |
| PyTorch (torch.compile) | — | 13.835 | — | 2.574 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 317.346 | 288.291 | 605.637 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 184.136 | 0.000 | 184.136 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 176.851 | 0.000 | 176.851 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.193 | 0.683 | 0.771 | 0.256 |
| JAX (jit + lax.scan) | 3.599 | 34.072 | 0.336 | 0.120 |
| PyTorch (CUDA batched vectorized) | 15.444 | — | 0.017 | — |
| PyTorch (CUDA torch.compile) | 16.709 | — | 1.307 | — |
| NumPy (batched vectorized) | — | 477.328 | — | 0.489 |
| Numba (parallel) | — | 1.595 | — | 1.110 |
| PyTorch (batched vectorized) | — | 50.680 | — | 0.048 |
| PyTorch (torch.compile) | — | 28.064 | — | 0.858 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 362.069 | 401.791 | 763.860 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 253.087 | 0.000 | 253.087 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.945 | 42.895 | 1.425 | 1.150 |
| Parakeet (comprehension) | 0.937 | 41.897 | 0.274 | 0.163 |
| Parakeet (par.map) | 0.941 | 42.309 | 0.276 | 0.164 |
| PyTorch (eager) | 7.556 | 686.865 | 0.079 | 0.709 |
| PyTorch (torch.compile) | 1.008 | 23.969 | 3.620 | 3.179 |
| JAX (jit) | 1.171 | 47.707 | 0.218 | 0.120 |
| Parakeet (loop, 1T) | Not run on this backend | 42.470 | — | 0.165 |
| NumPy (broadcast) | — | 1,905.739 | — | 1.911 |
| Numba (parallel) | — | 51.332 | — | 0.876 |
| Numba (1T) | — | 911.809 | — | 1.118 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,300.899 | 111.687 | 1,412.585 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 164.362 | 105.218 | 269.580 | 0 | 0 |
    | Parakeet (par.map) | A100 | 165.974 | 105.988 | 271.963 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 991.619 | 0.000 | 991.619 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 127.869 | 0.000 | 127.869 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 129.132 | 0.000 | 129.132 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 130.137 | 0.000 | 130.137 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.251 | 54.459 | 0.252 | 0.056 |
| Parakeet (comprehension) | 1.394 | 54.422 | 0.285 | 0.179 |
| PyTorch (eager) | 345.224 | 15,626.164 | 0.378 | 15.905 |
| PyTorch (torch.compile) | 59.017 | 4,356.150 | 0.742 | 5.288 |
| JAX (jit) | 61.915 | 1,754.572 | 0.151 | 1.806 |
| Parakeet (loop, 1T) | Not run on this backend | 1,703.639 | — | 1.831 |
| NumPy (vectorized) | — | 30,626.081 | — | 30.622 |
| Numba (parallel) | — | 129.420 | — | 0.912 |
| Numba (1T) | — | 1,659.533 | — | 1.830 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 157.427 | 90.003 | 247.430 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 190.229 | 90.163 | 280.391 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 122.416 | 0.000 | 122.416 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 97.828 | 0.000 | 97.828 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.371 | 2.367 | 0.450 | 0.003 |
| Parakeet (NumPy) | 0.428 | 5.169 | 0.404 | 0.162 |
| Parakeet (comprehension) | 0.429 | 5.574 | 0.516 | 0.175 |
| PyTorch (eager) | 16.945 | 2,594.069 | 0.032 | 2.594 |
| PyTorch (torch.compile) | 1.785 | 42.352 | 7.389 | 3.839 |
| JAX (jit) | 2.091 | 3,958.182 | 0.218 | 3.995 |
| Parakeet (loop, 1T) | Not run on this backend | 160.607 | — | 0.373 |
| NumPy (broadcast) | — | 7,613.640 | — | 7.584 |
| Numba (parallel) | — | 16.194 | — | 0.441 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 223.758 | 221.365 | 445.123 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 201.071 | 198.118 | 399.189 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 313.041 | 198.333 | 511.373 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 155.103 | 0.000 | 155.103 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 168.303 | 0.000 | 168.303 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 210.555 | 0.000 | 210.555 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.964 | 18.597 | 0.410 | 0.249 |
| Parakeet (par.parfor) | 2.120 | 18.666 | 0.362 | 0.233 |
| Parakeet (comprehension) | 2.171 | 19.590 | 0.373 | 0.245 |
| PyTorch (eager) | 8.298 | 282.227 | 0.009 | 0.276 |
| PyTorch (torch.compile) | 1.682 | 3.744 | 0.712 | 0.782 |
| JAX (jit) | 8.741 | 453.609 | 0.097 | 0.494 |
| Parakeet (loop, 1T) | Not run on this backend | 97.221 | — | 0.304 |
| NumPy (slicing) | — | 630.529 | — | 0.688 |
| Numba (parallel) | — | 6.945 | — | 0.450 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 205.317 | 198.045 | 403.362 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 197.053 | 159.060 | 356.114 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 202.951 | 164.141 | 367.091 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 228.010 | 0.000 | 228.010 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 213.712 | 0.000 | 213.712 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 224.205 | 0.000 | 224.205 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 205.368 | 0.000 | 205.368 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.172 | 17.306 | 0.362 | 0.009 |
| Parakeet (SciPy lfilter) | 67.075 | 19.062 | 0.376 | 0.160 |
| PyTorch (parallel scan) | 2.106 | 47.948 | 0.080 | 0.041 |
| PyTorch (torch.compile) | 1.503 | 20.479 | 1.562 | 1.546 |
| JAX (associative_scan) | 3.775 | 95.577 | 2.048 | 0.664 |
| Parakeet (1T) | Not run on this backend | 170.743 | — | 0.285 |
| SciPy (lfilter) | — | 222.691 | — | 0.223 |
| Numba (1T) | — | 154.238 | — | 0.268 |
| Numba (parallel) | — | 103.314 | — | 1.037 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 152.907 | 203.672 | 356.579 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 193.612 | 98.980 | 292.592 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 148.517 | 0.000 | 148.517 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 116.957 | 0.000 | 116.957 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 22.646 | 46.289 | 1.084 | 0.498 |
| Parakeet (comprehension) | 17.710 | 47.346 | 0.919 | 0.490 |
| PyTorch (cdist + scatter) | 4.229 | 194.738 | 0.028 | 0.229 |
| PyTorch (torch.compile) | 2.059 | 151.093 | 1.933 | 1.784 |
| JAX (jit) | 4.948 | 50.410 | 0.610 | 0.097 |
| Parakeet (loop, 1T) | Not run on this backend | 408.798 | — | 0.666 |
| NumPy (matmul + add.at) | — | 719.650 | — | 0.725 |
| Numba (parallel) | — | 49.649 | — | 2.355 |
| scikit-learn (KMeans, 1 iter) | — | 173.015 | — | 0.191 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 454.235 | 601.386 | 1,055.621 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 442.223 | 452.959 | 895.182 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 446.871 | 0.000 | 446.871 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 441.397 | 0.000 | 441.397 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 252.749 | 0.000 | 252.749 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.2/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.781 | 0.451 | 0.552 | 0.271 |
| Parakeet (Biotite sequences to score) | 14.327 | 2.374 | 0.765 | 0.378 |
| CuPy RawKernel (Gotoh affine DP) | 6.385 | — | 0.108 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.931 | — | 0.584 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.586 | — | 0.709 |
| Biopython (C PairwiseAligner) | — | 13.178 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.500 | — | 0.023 |
| parasail (C SIMD) | — | 9.699 | — | 0.010 |
| Numba (parallel) | — | 0.334 | — | 1.162 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 349.530 | 187.594 | 537.124 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 505.678 | 239.127 | 744.804 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 268.572 | 0.000 | 268.572 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 581.217 | 0.000 | 581.217 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 689.427 | 0.000 | 689.427 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 373.794 | 0.000 | 373.794 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.602 | 0.283 | 0.684 | 0.433 |
| Parakeet (list[str] to result) | 2.213 | 0.675 | 0.708 | 0.216 |
| Parakeet (pandas Arrow strings to result) | 2.292 | 0.695 | 0.535 | 0.215 |
| CuPy RawKernel (Myers 64-bit) | 0.264 | — | 0.176 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.679 | — | 0.174 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.725 | — | 0.164 |
| edlib (C++ Myers) | — | 6.386 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.782 | — | 0.005 |
| Numba (parallel) | — | 6.000 | — | 1.530 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 464.694 | 191.385 | 656.078 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 440.616 | 258.959 | 699.575 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 525.521 | 1.007 | 526.528 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 332.639 | 0.000 | 332.639 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 167.746 | 0.000 | 167.746 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 159.623 | 0.000 | 159.623 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 214.218 | 0.000 | 214.218 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 212.178 | 0.000 | 212.178 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.218 | 1.468 | 1.101 | 0.891 |
| PyTorch (float32) | 0.887 | 7.018 | 0.140 | 0.007 |
| PyTorch (torch.compile float32) | 0.828 | 3.205 | 4.779 | 2.970 |
| JAX (jit float32) | 0.383 | 11.218 | 1.504 | 0.073 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.645 | — | 0.317 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.521 | — | 0.173 |
| RDKit (C++ BulkTanimoto) | — | 285.623 | — | 0.285 |
| Numba (parallel) | — | 1.801 | — | 0.687 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 384.139 | 711.260 | 1,095.400 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 887.948 | 0.000 | 887.948 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 281.546 | 0.000 | 281.546 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 112.780 | 0.000 | 112.780 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.602 | 0.534 | 5.039 | 2.301 |
| Parakeet (comprehension) | 0.671 | 0.596 | 5.139 | 2.250 |
| Parakeet (Biotite atoms to result) | 2.311 | 1.296 | 5.512 | 2.334 |
| PyTorch (batched SVD) | 2.358 | 7.517 | 0.892 | 0.010 |
| JAX (jit batched SVD) | 1.434 | 3.497 | 0.851 | 0.136 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.122 | — | 1.603 |
| NumPy (batched SVD) | — | 25.325 | — | 0.028 |
| Biotite (batched f32) | — | 22.880 | — | 0.025 |
| Numba (parallel) | — | 0.537 | — | 3.271 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,757.480 | 3,259.629 | 5,017.108 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,830.909 | 3,286.092 | 5,117.001 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,199.918 | 3,282.717 | 5,482.636 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,299.108 | 0.000 | 2,299.108 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,248.194 | 0.000 | 2,248.194 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,588.688 | 0.000 | 1,588.688 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,328.854 | 0.000 | 2,328.854 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.455 | 3.834 | 0.313 | 0.213 |
| PyTorch (scatter_add) | 0.284 | 18.052 | 0.006 | 0.017 |
| JAX (jit scatter) | 0.423 | 25.171 | 0.071 | 0.061 |
| Parakeet (scatter, 1T) | Not run on this backend | 39.529 | — | 0.175 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.618 | — | 0.159 |
| NumPy (6× bincount) | — | 47.947 | — | 0.052 |
| Numba (1T) | — | 20.132 | — | 0.217 |
| Numba (parallel) | — | 11.699 | — | 1.750 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 235.426 | 72.238 | 307.664 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 204.679 | 0.000 | 204.679 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 132.408 | 0.000 | 132.408 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 130.444 | 0.000 | 130.444 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.143 | 0.655 | 0.532 | 0.270 |
| Parakeet (par.parfor) | 0.168 | 0.509 | 0.392 | 0.208 |
| Parakeet (NumPy) | 0.335 | 1.150 | 1.661 | 0.847 |
| Parakeet (Biotite atoms to result) | 2.799 | 1.595 | 2.330 | 1.212 |
| PyTorch (vectorized) | 0.483 | 170.664 | 0.006 | 0.215 |
| PyTorch (torch.compile) | 0.150 | 0.444 | 2.338 | 1.572 |
| JAX (jit) | 0.235 | 2.031 | 0.421 | 0.505 |
| Parakeet (loop, 1T) | Not run on this backend | 11.158 | — | 0.207 |
| NumPy (broadcast) | — | 36.414 | — | 0.045 |
| Biotite (dihedral) | — | 38.311 | — | 0.039 |
| Numba (parallel) | — | 0.371 | — | 0.789 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 362.642 | 162.153 | 524.795 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 255.792 | 129.524 | 385.316 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,108.928 | 538.400 | 1,647.328 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,600.981 | 710.172 | 2,311.154 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 205.793 | 0.000 | 205.793 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 267.388 | 0.000 | 267.388 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 843.947 | 0.000 | 843.947 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 194.685 | 0.000 | 194.685 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,207.093 | 0.000 | 1,207.093 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.994 | 1.011 | 0.592 | 0.220 |
| Parakeet (filter_pairs) | 1.937 | 1.926 | 0.616 | 0.207 |
| Parakeet (Biotite atoms to result) | 4.103 | 2.155 | 0.512 | 0.267 |
| PyTorch (cdist + nonzero) | 1.082 | 95.884 | 0.044 | 0.086 |
| JAX (jit pairwise + nonzero) | 6.604 | 193.168 | 1.260 | 0.532 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.634 | — | 0.969 |
| Parakeet (loop, 1T) | Not run on this backend | 18.331 | — | 0.209 |
| SciPy (cKDTree.query_pairs) | — | 5.372 | — | 0.006 |
| Biotite (CellList) | — | 6.613 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.348 | — | 0.977 |
| SciPy (cdist full matrix) | — | 106.412 | — | 0.109 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 269.808 | 316.314 | 586.122 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 321.429 | 287.730 | 609.158 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 313.696 | 188.507 | 502.203 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 967.319 | 0.000 | 967.319 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 217.684 | 0.000 | 217.684 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 203.560 | 0.000 | 203.560 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 189.139 | 0.000 | 189.139 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 262.231 | 0.000 | 262.231 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 14.390 | 4.359 | 0.773 | 0.569 |
| Parakeet (FASTQ text pairs to result) | 21.403 | 9.154 | 0.731 | 0.572 |
| CuPy RawKernel (rolling 21-mer) | 0.679 | — | 1.333 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 5.369 | — | 0.648 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 42.764 | — | 0.566 |
| Numba (parallel rolling) | — | 92.167 | — | 2.741 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 509.924 | 240.201 | 750.126 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 517.741 | 183.654 | 701.395 | 4 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 562.925 | 0.000 | 562.925 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 640.696 | 0.000 | 640.696 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 510.888 | 0.000 | 510.888 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 558.850 | 0.000 | 558.850 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.514 | 0.551 | 1.050 | 0.488 |
| Parakeet (list[str] to result) | 8.341 | 1.448 | 0.306 | 0.133 |
| CuPy RawKernel (unitig scoring) | 3.286 | — | 0.223 | — |
| Parakeet (packed, 1T) | Not run on this backend | 9.952 | — | 0.409 |
| Numba (same unitig scoring, parallel) | — | 0.444 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 657.116 | 371.764 | 1,028.881 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 184.992 | 108.684 | 293.676 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 483.778 | 0.000 | 483.778 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 395.371 | 0.000 | 395.371 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 129.313 | 0.000 | 129.313 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 11.065 | 5.220 | 1.117 | 0.835 |
| Parakeet (list[str] to abundance) | 29.522 | 18.301 | 1.111 | 0.873 |
| CuPy RawKernel (rolling EC + EM) | 4.704 | — | 1.268 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 98.572 | — | 0.626 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 77.215 | — | 0.762 |
| Numba (parallel EC + EM) | — | 12.387 | — | 3.831 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 852.822 | 235.266 | 1,088.087 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 851.252 | 207.850 | 1,059.102 | 11 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 827.339 | 0.000 | 827.339 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 524.424 | 0.000 | 524.424 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 677.540 | 0.000 | 677.540 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 847.855 | 0.000 | 847.855 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.703 | 1.740 | 2.794 | 1.049 |
| CuPy RawKernel (partition + assemble + translate) | 8.911 | — | 0.421 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.774 | — | 1.464 |
| Parakeet (1T) | Not run on this backend | 22.122 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.986 | — | 9.843 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,892.393 | — | 1.907 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,725.669 | 664.576 | 2,390.245 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,349.735 | 0.000 | 1,349.735 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,042.247 | 0.000 | 1,042.247 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 4.908 | 4.106 | 0.692 | 0.534 |
| Parakeet (pandas, dense keys) | 5.823 | 4.701 | 0.561 | 0.496 |
| Parakeet (SeriesGroupBy .agg) | 5.821 | 4.816 | 0.375 | 0.382 |
| Parakeet (pandas, dynamic keys) | 11.040 | 7.611 | 1.268 | 0.757 |
| Parakeet (direct pd.DataFrame) | 29.747 | 8.117 | 0.798 | 0.700 |
| cuDF (GPU) | 9.700 | — | 0.230 | — |
| pandas (eager) | — | 149.178 | — | 0.156 |
| Polars | — | 20.389 | — | 0.040 |
| DuckDB | — | 6.881 | — | 0.011 |
| Numba (parallel) | — | 17.981 | — | 1.966 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 471.366 | 202.497 | 673.863 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 357.890 | 191.340 | 549.230 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 362.483 | 0.932 | 363.415 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 685.603 | 559.206 | 1,244.810 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 688.717 | 67.790 | 756.507 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 422.196 | 0.000 | 422.196 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 487.224 | 0.000 | 487.224 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 374.299 | 0.000 | 374.299 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 744.323 | 0.000 | 744.323 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 687.877 | 0.000 | 687.877 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.211 | 10.355 | 1.734 | 1.885 |
| Parakeet (direct pd.DataFrame) | 36.997 | 11.436 | 1.047 | 1.159 |
| cuDF (GPU) | 7.704 | — | 0.015 | — |
| pandas (eager) | — | 207.385 | — | 0.215 |
| Polars | — | 20.969 | — | 0.024 |
| DuckDB | — | 6.824 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,109.703 | 591.676 | 1,701.380 | 10 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 875.080 | 113.300 | 988.380 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,863.699 | 0.000 | 1,863.699 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,140.005 | 0.000 | 1,140.005 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 34.869 | 7.187 | 1.137 | 0.739 |
| Parakeet (direct pd.DataFrame) | 50.844 | 9.193 | 0.935 | 0.740 |
| cuDF (GPU) | 17.599 | — | 0.053 | — |
| pandas (eager) | — | 66.657 | — | 0.071 |
| Polars | — | 22.543 | — | 0.051 |
| DuckDB | — | 5.089 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 810.331 | 220.303 | 1,030.633 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 810.254 | 2.609 | 812.863 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 721.015 | 0.000 | 721.015 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 720.167 | 0.000 | 720.167 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.502 | 10.611 | 0.306 | 0.182 |
| Parakeet (direct pd.DataFrame) | 22.238 | 11.488 | 0.254 | 0.177 |
| pandas (eager) | — | 42.793 | — | 0.050 |
| Polars | — | 21.802 | — | 0.029 |
| DuckDB | — | 35.931 | — | 0.054 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 204.889 | 94.056 | 298.946 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 205.180 | 0.356 | 205.536 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 168.185 | 0.000 | 168.185 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 163.265 | 0.000 | 163.265 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.701 | 15.293 | 1.032 | 0.488 |
| Parakeet (direct pd.Series) | 40.621 | 15.498 | 0.585 | 0.478 |
| cuDF (GPU) | 10.212 | — | 0.074 | — |
| pandas (eager) | — | 211.511 | — | 0.214 |
| Polars | — | 99.213 | — | 0.144 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 410.051 | 581.874 | 991.925 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 415.295 | 59.852 | 475.147 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 455.322 | 0.000 | 455.322 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 445.828 | 0.000 | 445.828 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 46.107 | 37.827 | 1.180 | 0.338 |
| Parakeet (direct pd.Series) | 78.297 | 37.788 | 0.620 | 0.331 |
| cuDF (GPU) | 18.896 | — | 8.284 | — |
| pandas (eager) | — | 353.360 | — | 0.359 |
| Polars | — | 69.918 | — | 0.081 |
| Numba (1T) | — | 81.837 | — | 0.266 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 570.454 | 513.847 | 1,084.301 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 339.275 | 83.684 | 422.959 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 267.008 | 0.000 | 267.008 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 262.668 | 0.000 | 262.668 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.548 | 1.989 | 0.371 | 0.210 |
| Parakeet (direct pd.Series Arrow) | 10.785 | 2.167 | 0.259 | 0.210 |
| cuDF (GPU) | 2.385 | — | 0.008 | — |
| pandas (eager, object str) | — | 89.194 | — | 0.093 |
| pandas (eager, pyarrow str) | — | 92.760 | — | 0.103 |
| Polars | — | 103.327 | — | 0.114 |
| PyArrow (compute) | — | 84.760 | — | 0.087 |
| DuckDB | — | 83.105 | — | 0.085 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 236.589 | 128.697 | 365.286 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 241.034 | 0.441 | 241.475 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 205.061 | 0.000 | 205.061 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 204.843 | 0.000 | 204.843 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 51.242 | 41.709 | 0.794 | 0.679 |
| Parakeet (direct pd.Series Float64) | 65.016 | 48.573 | 0.652 | 0.663 |
| cuDF (GPU) | 8.521 | — | 0.020 | — |
| pandas (eager) | — | 312.564 | — | 0.324 |
| Polars | — | 73.002 | — | 0.091 |
| DuckDB | — | 117.749 | — | 0.158 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 522.892 | 189.767 | 712.658 | 2 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 520.435 | 28.993 | 549.428 | 7 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 621.574 | 0.000 | 621.574 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 609.716 | 0.000 | 609.716 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.917 | 9.333 | 0.338 | 0.226 |
| Parakeet (direct pd.DataFrame) | 24.411 | 9.778 | 0.256 | 0.222 |
| cuDF (GPU) | 11.680 | — | 0.604 | — |
| pandas (eager) | — | 230.095 | — | 0.234 |
| Polars | — | 283.613 | — | 0.291 |
| DuckDB | — | 10.847 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 223.607 | 105.457 | 329.064 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 223.992 | 0.399 | 224.391 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 213.656 | 0.000 | 213.656 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 209.957 | 0.000 | 209.957 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.155 | 0.818 | 0.228 | 0.142 |
| PyTorch (eager) | 0.754 | 32.319 | 0.048 | 0.071 |
| PyTorch (torch.compile) | 0.141 | 0.386 | 3.477 | 3.006 |
| JAX (jit) | 0.276 | 1.780 | 0.267 | 0.040 |
| Python class + NumPy (eager) | — | 86.326 | — | 0.088 |
| Numba (parallel) | — | 5.980 | — | 0.532 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 151.243 | 72.191 | 223.435 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 138.235 | 0.000 | 138.235 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 4.179 | 8.591 | 0.201 | 0.120 |
| Parakeet (Alphabet LUT) | 4.414 | 2.107 | 0.195 | 0.112 |
| Parakeet (loop) | 2.199 | 0.503 | 0.202 | 0.152 |
| PyTorch (eager) | 0.984 | 51.078 | 0.060 | 0.051 |
| PyTorch (torch.compile) | 0.165 | 8.992 | 0.422 | 0.790 |
| JAX (jit) | 0.182 | 56.249 | 0.166 | 0.064 |
| NumPy (broadcast) | — | 56.275 | — | 0.056 |
| Numba (parallel) | — | 0.183 | — | 0.358 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 131.002 | 63.000 | 194.002 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 129.310 | 57.697 | 187.007 | 0 | 0 |
    | Parakeet (loop) | A100 | 127.770 | 69.209 | 196.979 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 110.162 | 0.000 | 110.162 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 109.228 | 0.000 | 109.228 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 150.213 | 0.000 | 150.213 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.126 | 4.689 | 1.493 | 1.124 |
| Parakeet (native pandas inputs) | 6.654 | 4.885 | 0.008 | 0.005 |
| cuDF (GPU) | 26.355 | — | 0.030 | — |
| pandas (eager) | — | 3.079 | — | 0.005 |
| Polars | — | 8.679 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,039.695 | 422.266 | 1,461.960 | 13 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,116.596 | 0.000 | 1,116.596 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.422 | 0.621 | 0.276 | 0.159 |
| Parakeet (native pandas inputs) | 9.268 | 0.864 | 0.012 | 0.001 |
| cuDF (GPU) | 26.187 | — | 0.026 | — |
| pandas (eager) | — | 9.411 | — | 0.013 |
| Polars | — | 1.317 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 203.972 | 59.970 | 263.942 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 156.746 | 0.000 | 156.746 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.890 | 2.350 | 0.327 | 0.163 |
| Parakeet (native pandas input) | 23.929 | 3.001 | 0.027 | 0.004 |
| cuDF (GPU) | 4.151 | — | 0.006 | — |
| pandas (eager) | — | 61.884 | — | 0.100 |
| Polars | — | 3.136 | — | 0.006 |
| DuckDB | — | 12.707 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 215.185 | 104.337 | 319.522 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 157.123 | 0.000 | 157.123 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.568 | 0.659 | 0.535 | 0.392 |
| Parakeet (native categorical input) | 5.285 | 0.863 | 0.021 | 0.001 |
| cuDF (GPU) | 5.623 | — | 0.010 | — |
| pandas (eager) | — | 35.434 | — | 0.040 |
| Polars | — | 0.795 | — | 0.002 |
| DuckDB | — | 25.014 | — | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 397.526 | 115.667 | 513.193 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 387.820 | 0.000 | 387.820 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.222 | 0.504 |
| Parakeet (comprehension) | 0.190 | 0.291 |
| Parakeet (par.* combinators) | 0.184 | 0.295 |
| Parakeet (par.map) | 0.194 | 0.288 |
| Parakeet (for loop) | 0.241 | 0.297 |
| Numba (parallel) | 0.094 | 0.719 |
| Faiss (IndexFlatL2) | 0.046 | 0.001 |
| SciPy (cKDTree) | 2.257 | 0.003 |
| scikit-learn (brute) | 2.865 | 0.011 |
| PyKeOps | 0.073 | 5.307 |
| NumPy | 7.185 | 0.009 |
| PyTorch (cdist) | 65.024 | 0.055 |
| torch.compile | 14.995 | 3.991 |
| PyTorch (blocked GEMM) | 61.028 | 0.062 |
| torch.compile (blocked GEMM) | 14.999 | 0.120 |
| JAX jit (blocked GEMM) | 0.339 | 0.074 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 403.139 | 0.000 | 403.139 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 289.025 | 0.000 | 289.025 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 293.843 | 0.000 | 293.843 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 286.552 | 0.000 | 286.552 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 295.795 | 0.000 | 295.795 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.004 | 0.705 |
| Parakeet (par.nn helpers) | 0.955 | 0.626 |
| Parakeet (comprehension) | 0.958 | 0.725 |
| Parakeet (par.* combinators) | 1.013 | 0.693 |
| Parakeet (for loop) | 0.477 | 0.207 |
| Numba (parallel) | 0.086 | 1.138 |
| PyKeOps | 5.990 | 5.345 |
| SciPy (cdist) | 1.281 | 0.003 |
| NumPy | 7.811 | 0.008 |
| PyTorch (cdist) | 76.993 | 0.089 |
| torch.compile | 0.095 | 0.969 |
| PyTorch (blocked GEMM) | 73.018 | 0.064 |
| torch.compile (blocked GEMM) | 20.998 | 0.149 |
| JAX jit (blocked GEMM) | 0.520 | 0.053 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 701.983 | 0.000 | 701.983 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 623.391 | 0.000 | 623.391 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 722.190 | 0.000 | 722.190 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 690.255 | 0.000 | 690.255 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 204.808 | 0.000 | 204.808 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.887 | 0.033 |
| Parakeet (comprehension) | 0.866 | 0.002 |
| Parakeet (par.* combinators) | 0.864 | 0.002 |
| Parakeet (par.map) | 0.871 | 0.001 |
| Parakeet (for loop) | 0.859 | 0.002 |
| Numba (parallel) | 11.713 | 0.007 |
| Faiss (IndexFlatL2) | 8.987 | 0.012 |
| SciPy (cKDTree) | 9.141 | 0.009 |
| scikit-learn (brute) | 107.831 | 0.117 |
| PyKeOps | 5.993 | 5.356 |
| NumPy | 299.985 | 0.301 |
| PyTorch (cdist) | 79.001 | 0.080 |
| torch.compile | 0.537 | 0.840 |
| PyTorch (blocked GEMM) | 300.511 | 0.228 |
| torch.compile (blocked GEMM) | 119.999 | 0.950 |
| JAX jit (blocked GEMM) | 3.242 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.431 | 0.000 | 30.431 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.158 | 0.004 |
| Parakeet (par.nn helpers) | 3.127 | 0.004 |
| Parakeet (comprehension) | 3.160 | 0.004 |
| Parakeet (par.* combinators) | 3.179 | 0.004 |
| Parakeet (for loop) | 3.390 | 0.004 |
| Numba (parallel) | 11.382 | 0.011 |
| PyKeOps | 12.964 | 5.359 |
| SciPy (cdist) | 69.196 | 0.070 |
| NumPy | 320.559 | 0.320 |
| PyTorch (cdist) | 93.584 | 0.145 |
| torch.compile | 45.013 | 1.001 |
| PyTorch (blocked GEMM) | 346.012 | 0.335 |
| torch.compile (blocked GEMM) | 1.194 | 1.100 |
| JAX jit (blocked GEMM) | 3.980 | 0.067 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.007 | 0.600 |
| Parakeet (par.nn helpers) | 0.948 | 0.900 |
| Parakeet (par.* combinators) | 0.960 | 0.740 |
| Numba (parallel) | 2.020 | 0.922 |
| NumPy | 5.377 | 0.008 |
| PyTorch SDPA | 152.904 | 0.274 |
| torch.compile | 169.313 | 0.236 |
| JAX jit (causal SDPA) | 1.078 | 0.069 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 597.303 | 0.000 | 597.303 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 896.915 | 0.000 | 896.915 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 737.844 | 0.000 | 737.844 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.919 | 0.395 |
| Parakeet (par.nn helpers) | 1.592 | 0.398 |
| Parakeet (par.* combinators) | 1.581 | 0.512 |
| Numba (parallel) | 32.096 | 0.575 |
| NumPy | 9.007 | 0.011 |
| PyTorch (cross_entropy) | 12.001 | 0.029 |
| torch.compile | 20.997 | 1.041 |
| JAX jit (blocked logsumexp) | 1.854 | 0.073 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 391.966 | 0.000 | 391.966 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 394.640 | 0.000 | 394.640 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 508.592 | 0.000 | 508.592 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.368 | 0.251 |
| Parakeet (comprehension) | 0.360 | 0.243 |
| Parakeet (NumPy broadcast) | 0.369 | 0.244 |
| Parakeet (for loop) | 0.373 | 0.240 |
| Numba (parallel) | 17.994 | 1.290 |
| Numba (serial) | 0.316 | 0.293 |
| NumPy | 0.750 | 0.001 |
| PyTorch (scatter_add) | 0.634 | 0.001 |
| torch.compile | 0.642 | 0.870 |
| JAX jit (segment sum) | 0.435 | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 249.038 | 0.000 | 249.038 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 240.608 | 0.000 | 240.608 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 242.502 | 0.000 | 242.502 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 238.167 | 0.000 | 238.167 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.2 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine, sharded across three workers
per tier. Both hardware tiers run identical workload shapes across all 82
registered workloads with symmetric device-agnostic PyTorch (`eager` and
`torch.compile`) and JAX (`jit`) comparators, alongside Numba, Polars, DuckDB,
PyArrow, CuPy RawKernels, cuDF, and domain-specific libraries. Each arm runs
five timed calls (with automatic repeat capping when a single call exceeds 2 s),
and pathological >50–100× slow non-Parakeet stragglers are skipped at `suite`
scale. A paired `PARAKEET_BLAS=0` verification pass re-measures every Parakeet
arm on the same machines.

In v1.55.0, oversized array, diverse, and FASTQ `suite` shapes were calibrated
toward ~5 ms best A100 latency while scientific, tree, tabular, and domain
suites were scaled up to `--scale suite` so both devices run realistic shapes.
All A100 stages run in a single unified CUDA 13 environment (`torch 2.16.0+cu132`,
`jax 0.12.2`, `cupy 14.3.0`, `cudf 26.12.00`).
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`d4712bc67625`](https://github.com/iskandr/parakeet/commit/d4712bc67625b0712b3ea45081153d06538b70ec).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-40GB · GCP `a2-highgpu-1g` in `us-central1-f` | 3.12.3 | 2.4.6 | 2.16.0+cu132 | 0.12.2 |
| 32-core CPU | 32 physical cores · GCP `n2-standard-64` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.16.0+cu132 | 0.12.2 |



### Backend failure & cross-backend parity audit

Parakeet and comparator arm failures (excluding expected baseline OOMs): **0**.

Cross-backend Parakeet parity gaps (succeeded on one backend, failed/missing on another): **0**.

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.2/benchmarks)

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

The projected-moments workload compares direct PTX and NVRTC on the same column-reduction schedule. It checks both outputs against float64 references, records synchronized first calls and warmed samples, and verifies the selected compiler for each kernel. An earlier candidate reused a PTX specialization for the NVRTC call. Its timings were discarded. The CPU tensor stage of that candidate also reported an eager PyTorch projection mismatch in 11 of 1,024 rows. [CPU projection investigation](https://github.com/iskandr/parakeet/issues/194)

The typed recurrent projection runs one shape-checked graph through native Parakeet and through StableHLO on JAX PJRT. Its six iterations use float32 operands. The first A100 candidate accepted the default backend contraction precision, and 14,498 of 16,384 results exceeded the reference tolerance. The published run requests the highest operand precision, verifies the exported loop and contraction, and checks both implementations against the same float64 recurrence.

<!-- measurements index_networks -->

### Four matrix factors and one vector (width 2,048)

![Four matrix factors and one vector (width 2,048)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.169 | 0.565 | 0.879 | 0.316 |
| Parakeet (source order) | 0.167 | 0.625 | 0.361 | 0.127 |
| JAX jit (factored) | 0.175 | 1.523 | 0.286 | 0.049 |
| PyTorch (factored) | 0.102 | 0.214 | 0.069 | 0.002 |
| PyTorch (torch.compile) | 0.107 | 0.231 | 2.984 | 3.078 |
| Numba (factored) | — | 23.990 | — | 1.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 550.418 | 314.571 | 864.990 | 0 | 0 |
    | Parakeet (source order) | A100 | 354.507 | 0.471 | 354.978 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 207.132 | 0.000 | 207.132 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 124.420 | 0.000 | 124.420 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.113 | 0.264 | 0.651 | 0.213 |
| Parakeet (source order) | 3.446 | 0.179 | 0.502 | 0.112 |
| JAX jit (factored) | 0.100 | 0.198 | 0.163 | 0.036 |
| PyTorch (factored) | 0.068 | 0.058 | 0.028 | 0.001 |
| PyTorch (torch.compile) | 0.069 | 0.091 | 0.538 | 0.823 |
| Numba (parallel) | — | 0.031 | — | 0.595 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 294.821 | 350.766 | 645.587 | 0 | 0 |
    | Parakeet (source order) | A100 | 222.410 | 272.084 | 494.495 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 210.612 | 0.000 | 210.612 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 109.989 | 0.000 | 109.989 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.119 | 0.251 | 1.660 | 1.557 |
| Parakeet (source order) | 5.736 | 2.202 | 0.560 | 0.134 |
| JAX jit (factored) | 0.147 | 0.582 | 0.153 | 0.039 |
| PyTorch (factored) | 0.065 | 0.061 | 0.036 | 0.000 |
| PyTorch (torch.compile) | 0.069 | 0.032 | 0.412 | 0.682 |
| Numba (parallel) | — | 0.022 | — | 0.786 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,307.200 | 347.185 | 1,654.385 | 0 | 0 |
    | Parakeet (source order) | A100 | 233.481 | 316.750 | 550.231 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,555.251 | 0.000 | 1,555.251 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 130.761 | 0.000 | 130.761 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.573 | 6.538 | 1.321 | 0.371 |
| Parakeet (separate projections) | 1.575 | 6.508 | 1.864 | 0.133 |
| JAX jit (factored) | 1.640 | 20.793 | 7.307 | 0.083 |
| PyTorch (factored) | 1.354 | 11.562 | 0.004 | 0.007 |
| PyTorch (torch.compile) | 1.252 | 12.329 | 0.769 | 0.714 |
| Numba (factored) | — | 20.182 | — | 0.458 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 375.253 | 804.738 | 1,179.991 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 428.165 | 1,424.020 | 1,852.185 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 360.695 | 0.000 | 360.695 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 122.819 | 0.000 | 122.819 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.189 | Not run on this backend | 0.331 | — |
| Parakeet (NVRTC) | 0.192 | Not run on this backend | 0.116 | — |
| JAX jit | 0.180 | 0.472 | 0.139 | 0.018 |
| PyTorch (eager) | 0.293 | 6.317 | 0.013 | 0.006 |
| PyTorch (torch.compile) | 0.106 | 0.524 | 0.555 | 0.752 |
| Parakeet (CPU) | Not run on this backend | 0.460 | — | 0.253 |
| Numba (parallel) | — | 3.198 | — | 0.597 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 190.353 | 137.487 | 327.840 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.522 | 97.673 | 113.195 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 251.044 | 0.000 | 251.044 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.005 | 21.126 | 0.929 | 0.622 |
| JAX jit (sorted segment reductions) | 1.237 | 47.228 | 0.397 | 0.283 |
| PyTorch (scatter_reduce + autograd) | 1.664 | 39.190 | 0.135 | 0.053 |
| Numba (parallel) | — | 7.921 | — | 1.618 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 581.357 | 332.646 | 914.003 | 0 | 0 |
    | Parakeet | 32-core CPU | 455.530 | 0.000 | 455.530 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.417 | 3.087 | 0.390 | 0.004 |
| JAX jit (rolling hyperplane JVP) | 4.999 | 35.667 | 0.158 | 0.140 |
| PyTorch (rolling hyperplane JVP) | 242.818 | 181.612 | 0.266 | 0.178 |
| Numba (parallel wavefront JVP) | — | 7.372 | — | 0.007 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 216.584 | 159.993 | 376.577 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.097 | 2.968 | 0.583 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.846 | 11.081 | 0.173 | 0.117 |
| PyTorch (rolling hyperplanes) | 121.850 | 88.181 | 0.221 | 0.094 |
| Numba (parallel wavefront) | — | 3.571 | — | 0.973 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 362.747 | 204.138 | 566.885 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.240 | 0.399 | 0.621 | 0.423 |
| Parakeet (Arrow input) | 20.670 | 7.093 | 0.459 | 0.270 |
| cuDF (GPU Categorical) | 4.132 | — | 0.036 | — |
| pandas Categorical | — | 1.131 | — | 0.004 |
| PyArrow (compute) | — | 373.300 | — | 0.388 |
| Polars (Categorical) | — | 6.350 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 457.879 | 125.734 | 583.614 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 300.643 | 122.803 | 423.446 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 317.218 | 0.000 | 317.218 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 257.398 | 0.000 | 257.398 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.137 | 0.497 | 0.207 | 0.106 |
| JAX jit (static dictionary) | 0.166 | 0.557 | 0.083 | 0.044 |
| PyTorch (static dictionary) | 0.086 | 3.128 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.079 | 5.052 | 2.953 | 3.140 |
| Numba (parallel) | — | 0.075 | — | 0.504 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 133.952 | 69.789 | 203.741 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 103.438 | 0.000 | 103.438 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.374 | 6.821 | 0.429 | 0.316 |
| JAX jit (packed gather) | 0.370 | 6.722 | 0.105 | 0.061 |
| PyTorch (packed gather) | 1.638 | 74.696 | 0.089 | 0.098 |
| PyTorch (torch.compile) | 0.281 | 2.321 | 3.152 | 2.947 |
| Numba (parallel) | — | 1.954 | — | 0.682 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 346.444 | 70.327 | 416.771 | 0 | 0 |
    | Parakeet | 32-core CPU | 207.306 | 0.000 | 207.306 | 0 | 0 |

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
| Parakeet | 0.517 | 2.140 | 2.532 | 0.294 |
| PyTorch matmul | 0.056 | 3,034.115 | 0.159 | 2.960 |
| torch.compile | 0.130 | 3,049.828 | 0.129 | 3.157 |
| JAX (jit) | 0.131 | 1.294 | 1.328 | 0.027 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 589.335 | 1,752.061 | 2,341.396 | 0 | 0 |
    | Parakeet | 32-core CPU | 290.462 | 0.000 | 290.462 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.493 | 0.874 | 2.393 | 0.561 |
| PyTorch matmul | 0.096 | 111.074 | 0.001 | 0.111 |
| torch.compile | 0.114 | 111.225 | 0.158 | 0.222 |
| JAX (jit) | 0.140 | 0.592 | 0.987 | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 617.606 | 1,760.644 | 2,378.250 | 0 | 0 |
    | Parakeet | 32-core CPU | 558.380 | 0.000 | 558.380 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.496 | 2.023 | 2.443 | 0.211 |
| PyTorch matmul | 0.051 | 2.623 | 0.130 | 0.010 |
| torch.compile | 0.107 | 2.707 | 0.125 | 0.088 |
| JAX (jit) | 0.174 | 0.962 | 1.258 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 308.291 | 1,989.222 | 2,297.513 | 0 | 0 |
    | Parakeet | 32-core CPU | 207.545 | 0.000 | 207.545 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.506 | 0.724 | 2.344 | 0.404 |
| PyTorch matmul | 0.097 | 0.310 | 0.001 | 0.001 |
| torch.compile | 0.110 | 0.345 | 0.153 | 0.104 |
| JAX (jit) | 0.142 | 0.259 | 1.187 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 335.831 | 1,999.797 | 2,335.628 | 0 | 0 |
    | Parakeet | 32-core CPU | 402.091 | 0.000 | 402.091 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 17.991 | 3.251 | 0.025 | 0.366 |
| PyTorch eager | 0.486 | 4.678 | 0.001 | 0.003 |
| torch.compile | 0.445 | 1.298 | 1.363 | 1.577 |
| JAX (jit value_and_grad) | 0.262 | 1.875 | 0.221 | 0.068 |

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
| Parakeet (native module) | 10.004 | 17.270 | 9.854 | 5.061 |
| PyTorch eager | 6.954 | 7.416 | 0.008 | 0.008 |
| torch.compile | 2.877 | 3.468 | 11.671 | 3.541 |
| JAX (jit value_and_grad) | 1.237 | 14.565 | 60.251 | 0.622 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 1,571.690 | 1,571.690 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.669 | 2.284 | 2.409 | 0.723 |
| PyTorch eager | 0.252 | 0.666 | 0.082 | 0.004 |
| torch.compile | 0.281 | 0.792 | 4.110 | 3.918 |
| JAX (jit) | 0.378 | 0.914 | 9.129 | 0.034 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,684.417 | 629.068 | 2,313.485 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 619.075 | 0.000 | 619.075 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.668 | 6.430 | 0.828 | 0.613 |
| Parakeet (resident arrays) | 0.294 | 6.183 | 0.255 | 0.358 |
| xarray with CuPy | 0.782 | — | 0.429 | — |
| JAX (jit) | 0.199 | 34.073 | 0.432 | 0.083 |
| PyTorch (eager) | 0.486 | 13.371 | 0.042 | 0.020 |
| PyTorch (torch.compile) | 0.166 | 0.900 | 3.970 | 3.228 |
| xarray with NumPy | — | 69.414 | — | 0.070 |
| Numba (parallel) | — | 3.835 | — | 0.861 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 469.752 | 328.761 | 798.513 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 251.189 | 0.416 | 251.605 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 492.406 | 0.000 | 492.406 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 350.005 | 0.000 | 350.005 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 2.108 | 2.149 | 0.697 | 0.454 |
| Parakeet (resident arrays) | 0.202 | 0.179 | 0.337 | 0.206 |
| xarray with CuPy | 1.368 | — | 0.161 | — |
| JAX (jit) | 0.099 | 1.262 | 0.272 | 0.038 |
| PyTorch (eager) | 0.161 | 0.700 | 0.078 | 0.002 |
| PyTorch (torch.compile) | 0.062 | 0.854 | 1.236 | 0.812 |
| xarray with NumPy | — | 28.374 | — | 0.042 |
| Numba (parallel) | — | 0.022 | — | 0.577 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 386.051 | 301.395 | 687.446 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 185.153 | 147.905 | 333.058 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 449.201 | 0.000 | 449.201 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 205.040 | 0.000 | 205.040 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.534 | 3.501 | 0.500 | 0.279 |
| CuPy sparse | 1.113 | — | 9.972 | — |
| PyTorch (sparse CSR) | 0.329 | 0.429 | 0.067 | 0.008 |
| JAX (jit segment_sum) | 1.042 | 29.899 | 0.118 | 0.091 |
| SciPy sparse | — | 43.897 | — | 0.045 |
| Numba (parallel) | — | 0.345 | — | 1.100 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 326.092 | 167.473 | 493.566 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 272.257 | 0.000 | 272.257 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.488 | 1.416 | 0.564 | 0.324 |
| CuPy | 2.237 | — | 6.753 | — |
| Parakeet (Arrow batch to result) | 6.560 | 4.318 | 0.010 | 0.008 |
| PyTorch (eager) | 1.138 | 1.994 | 0.117 | 0.005 |
| JAX (jit) | 0.254 | 2.155 | 0.389 | 0.161 |
| NumPy | — | 4.371 | — | 0.008 |
| Numba (parallel) | — | 3.205 | — | 1.389 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 323.693 | 231.042 | 554.735 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 317.748 | 0.000 | 317.748 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.312 | 5.168 | 4.276 | 1.027 |
| CuPy | 1.979 | — | 5.694 | — |
| PyTorch (unique + bincount) | 2.318 | 3.830 | 0.142 | 0.037 |
| JAX (jit sort + segment_sum) | 1.644 | 8.128 | 0.145 | 0.091 |
| NumPy | — | 36.288 | — | 0.039 |
| Numba (parallel) | — | 0.299 | — | 2.215 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 775.177 | 216.490 | 991.667 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 899.110 | 0.000 | 899.110 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.303 | 1.294 | 2.261 | 0.736 |
| CuPy | 1.064 | — | 2.187 | — |
| PyTorch (eager) | 0.670 | 14.676 | 0.186 | 0.015 |
| JAX (jit) | 7.166 | 14.459 | 1.791 | 0.627 |
| NumPy | — | 59.147 | — | 0.058 |
| Numba (parallel) | — | 0.361 | — | 1.615 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,121.735 | 1,115.140 | 2,236.876 | 0 | 0 |
    | Parakeet | 32-core CPU | 634.901 | 0.000 | 634.901 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.381 | 1.069 | 0.781 | 0.679 |
| CuPy | 0.542 | — | 1.184 | — |
| PyTorch (autograd) | 1.081 | 1.032 | 0.109 | 0.003 |
| JAX (jit value_and_grad) | 0.160 | 0.489 | 0.266 | 0.072 |
| NumPy | — | 3.025 | — | 0.003 |
| Numba (parallel) | — | 0.047 | — | 1.319 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 446.280 | 328.106 | 774.386 | 0 | 0 |
    | Parakeet | 32-core CPU | 675.442 | 0.000 | 675.442 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.223 | 0.750 | 1.507 | 0.474 |
| CuPy | 0.335 | — | 0.339 | — |
| PyTorch (eager) | 0.246 | 0.491 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.074 | 11.989 | 3.980 | 3.180 |
| JAX (jit) | 0.120 | 0.429 | 0.090 | 0.043 |
| NumPy | — | 1.902 | — | 0.002 |
| Numba (parallel) | — | 0.034 | — | 0.618 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,379.829 | 121.448 | 1,501.278 | 3 | 0 |
    | Parakeet | 32-core CPU | 471.459 | 0.000 | 471.459 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.412 | 2.228 | 1.001 | 0.804 |
| CuPy | 0.969 | — | 0.002 | — |
| PyTorch (autograd) | 1.304 | 1.594 | 0.003 | 0.120 |
| JAX (jit value_and_grad) | 0.152 | 1.013 | 0.165 | 0.079 |
| NumPy | — | 5.503 | — | 0.006 |
| Numba (parallel) | — | 0.069 | — | 1.082 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 580.108 | 413.905 | 994.013 | 5 | 0 |
    | Parakeet | 32-core CPU | 800.060 | 0.000 | 800.060 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.222 | 0.633 | 1.159 | 0.251 |
| CuPy | 0.133 | — | 0.357 | — |
| PyTorch (eager) | 0.106 | 0.214 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.106 | 0.070 | 0.712 | 0.696 |
| JAX (jit) | 0.105 | 0.132 | 0.444 | 0.034 |
| NumPy | — | 1.553 | — | 0.002 |
| Numba (parallel) | — | 23.990 | — | 2.536 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 329.009 | 687.470 | 1,016.479 | 0 | 0 |
    | Parakeet | 32-core CPU | 247.724 | 0.000 | 247.724 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.363 | 0.046 | 0.248 | 0.125 |
| RDKit bulk (CPU) | 0.134 | 0.092 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.306 | 0.294 | 0.033 | 0.001 |
| PyTorch (torch.compile) | 0.058 | 0.071 | 0.801 | 0.937 |
| JAX (jit popcount) | 0.121 | 0.043 | 0.086 | 0.065 |
| Numba (parallel) | — | 0.012 | — | 0.521 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 166.396 | 78.281 | 244.677 | 0 | 0 |
    | Parakeet | 32-core CPU | 123.618 | 0.000 | 123.618 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.945 | 30.045 | 0.050 | 0.031 |
| RDKit parse and bulk (CPU) | 30.463 | 19.235 | 0.031 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.2/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.242 | 2.032 | 0.599 | 0.407 |
| JAX ragged_dot | 1.070 | 33.017 | 7.242 | 0.082 |
| PyTorch (grouped matmul) | 1.854 | 2.335 | 0.033 | 0.012 |
| Numba (parallel) | — | 2.881 | — | 0.776 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 434.673 | 151.848 | 586.521 | 0 | 0 |
    | Parakeet | 32-core CPU | 288.491 | 0.000 | 288.491 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.218 | 0.294 | 0.376 | 0.157 |
| CuPy | 0.600 | — | 0.649 | — |
| PyTorch (eager) | 0.460 | 8.569 | 0.110 | 0.010 |
| PyTorch (torch.compile) | 0.337 | 5.732 | 3.429 | 3.368 |
| JAX (jit) | 0.311 | 4.772 | 0.122 | 0.060 |
| NumPy | — | 13.834 | — | 0.016 |
| Numba (parallel) | — | 0.128 | — | 0.593 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 304.974 | 66.921 | 371.894 | 0 | 0 |
    | Parakeet | 32-core CPU | 153.904 | 0.000 | 153.904 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.207 | 0.177 | 0.224 | 0.123 |
| CuPy | 0.396 | — | 0.216 | — |
| PyTorch (eager) | 0.290 | 5.314 | 0.015 | 0.005 |
| PyTorch (torch.compile) | 0.326 | 5.366 | 0.300 | 0.671 |
| JAX (jit) | 0.270 | 3.700 | 0.046 | 0.043 |
| NumPy | — | 6.164 | — | 0.007 |
| Numba (parallel) | — | 0.154 | — | 0.335 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 149.919 | 70.162 | 220.081 | 0 | 0 |
    | Parakeet | 32-core CPU | 120.804 | 0.000 | 120.804 | 0 | 0 |

<!-- end measurements -->
