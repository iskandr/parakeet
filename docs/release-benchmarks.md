# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.1 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.1) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 10.012 | 112.161 | 1.840 | 0.687 |
| Parakeet (comprehension) | 10.005 | 110.026 | 0.465 | 0.402 |
| Parakeet (par.* combinators) | 10.159 | 109.837 | 1.000 | 0.407 |
| Parakeet (par.map) | 9.990 | 109.341 | 0.560 | 0.450 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.970 | 377.851 | 0.189 | 0.401 |
| torch.compile | 5.808 | 199.847 | 8.836 | 15.442 |
| PyTorch (blocked GEMM) | 14.561 | 4,277.539 | 0.016 | 4.087 |
| torch.compile (broadcast) | 18.715 | — | 4.495 | — |
| JAX jit | 32.661 | — | 4.774 | — |
| JAX jit (blocked GEMM) | 8.207 | 149.556 | 2.295 | 0.327 |
| Faiss (IndexFlatL2) | 4.987 | 67.195 | 0.078 | 0.116 |
| PyKeOps | 14.414 | 328.314 | 0.142 | 7.162 |
| Numba (parallel) | — | 479.716 | — | 1.891 |
| SciPy (cKDTree) | — | 964.169 | — | 0.857 |
| scikit-learn (brute) | — | 1,621.113 | — | 1.679 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 304.044 | — | 2.270 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 1,138.417 | 662.910 | 1,801.327 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 449.408 | 1.322 | 450.729 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 331.824 | 652.950 | 984.775 | 0 | 0 |
    | Parakeet (par.map) | A100 | 543.517 | 1.289 | 544.806 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 473.307 | 0.000 | 473.307 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 289.698 | 0.000 | 289.698 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 295.313 | 0.000 | 295.313 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 340.180 | 0.000 | 340.180 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.568 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.658 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.586 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.708 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.306 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.684 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.390 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.745 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.739 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.971 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.533 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.941 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.360 | 93.374 | 1.931 | 0.928 |
| Parakeet (par.nn helpers) | 11.583 | 92.996 | 0.381 | 0.717 |
| Parakeet (comprehension) | 11.560 | 92.136 | 0.957 | 0.819 |
| Parakeet (par.* combinators) | 11.624 | 91.610 | 0.375 | 0.790 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.446 | 392.605 | 0.032 | 0.455 |
| torch.compile | 3.820 | 163.004 | 4.644 | 1.220 |
| PyTorch (blocked GEMM) | 13.109 | 2,852.636 | 0.024 | 2.830 |
| torch.compile (broadcast) | 9.867 | — | 5.287 | — |
| JAX jit | 19.634 | — | 1.793 | — |
| JAX jit (blocked GEMM) | 6.083 | 182.038 | 2.568 | 0.267 |
| PyKeOps | 11.073 | 282.842 | 0.116 | 5.629 |
| Numba (parallel) | — | 322.660 | — | 1.462 |
| SciPy (cdist) | — | 4,691.079 | — | 4.889 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 259.161 | — | 2.222 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 359.270 | 1,554.384 | 1,913.654 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 363.474 | 1.086 | 364.560 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 240.662 | 701.557 | 942.218 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 357.543 | 1.138 | 358.682 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 789.554 | 0.000 | 789.554 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 623.336 | 0.000 | 623.336 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 725.705 | 0.000 | 725.705 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 693.579 | 0.000 | 693.579 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.476 | 104.508 | 4.121 | 0.726 |
| Parakeet (par.nn helpers) | 5.470 | 105.690 | 0.283 | 0.719 |
| Parakeet (par.* combinators) | 5.452 | 104.778 | 4.132 | 0.868 |
| CuPy | 39.572 | — | 1.102 | — |
| PyTorch SDPA | 3.380 | 6,813.825 | 0.013 | 8.031 |
| torch.compile | 3.426 | 6,794.255 | 0.130 | 7.026 |
| JAX jit | 6.598 | — | 2.625 | — |
| JAX jit (causal SDPA) | 6.560 | 537.856 | 0.662 | 0.447 |
| Numba (parallel) | — | 548.914 | — | 1.771 |
| NumPy | — | 3,736.144 | — | 4.253 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 268.574 | 3,841.721 | 4,110.295 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 269.356 | 3.472 | 272.828 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 353.721 | 3,767.678 | 4,121.399 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 615.182 | 0.000 | 615.182 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 609.924 | 0.000 | 609.924 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 760.686 | 0.000 | 760.686 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 5.526 | 2.156 | 0.540 | 0.255 |
| Parakeet (comprehension) | 5.508 | 2.190 | 0.364 | 0.239 |
| Parakeet (NumPy broadcast) | 7.039 | 1.951 | 0.322 | 0.249 |
| Parakeet (for loop) | 7.050 | 1.961 | 0.369 | 0.242 |
| CuPy | 13.663 | — | 1.088 | — |
| PyTorch (scatter_add) | 10.637 | 35.989 | 0.066 | 0.037 |
| torch.compile | 5.368 | 36.176 | 0.799 | 0.909 |
| JAX jit | 6.842 | — | 0.480 | — |
| JAX jit (segment sum) | 8.617 | 37.373 | 0.488 | 0.088 |
| Numba (parallel) | — | 3.067 | — | 1.298 |
| Numba (serial) | — | 21.017 | — | 0.316 |
| NumPy | — | 55.805 | — | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 294.479 | 235.560 | 530.039 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 274.048 | 80.145 | 354.193 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 281.542 | 28.909 | 310.451 | 3 | 0 |
    | Parakeet (for loop) | A100 | 271.730 | 86.038 | 357.769 | 1 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 251.131 | 0.000 | 251.131 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 235.454 | 0.000 | 235.454 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 245.147 | 0.000 | 245.147 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 237.485 | 0.000 | 237.485 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 684.840 | 39.967 | 2.452 | 0.964 |
| Parakeet (BFS->DFS) | 684.223 | 37.719 | 2.447 | 1.149 |
| XGBoost (CUDA hist, 1 tree) | 8.601 | — | 0.055 | — |
| CatBoost (CUDA, 1 tree) | 1,215.342 | — | 0.356 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 180.420 | — | 0.904 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 177.139 | — | 0.969 |
| CatBoost (CPU, 1 tree) | — | 138.639 | — | 0.201 |
| scikit-learn (HistGB) | — | 378.732 | — | 0.432 |
| LightGBM (1 tree) | — | 8.041 | — | 0.872 |
| XGBoost (hist, 1 tree) | — | 2.825 | — | 0.385 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 880.954 | 269.110 | 1,150.064 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,020.982 | 366.356 | 1,387.338 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 713.493 | 0.000 | 713.493 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 854.260 | 0.000 | 854.260 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 785.938 | 0.000 | 785.938 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,106.586 | 0.000 | 1,106.586 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 382.932 | 18.989 | 0.442 | 0.025 |
| Parakeet (BFS->DFS) | 380.014 | 18.034 | 0.402 | 0.021 |
| XGBoost (CUDA hist, 1 tree) | 7.551 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,209.747 | — | 0.291 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 85.584 | — | 0.097 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 89.449 | — | 0.092 |
| CatBoost (CPU, 1 tree) | — | 133.571 | — | 0.153 |
| scikit-learn (HistGB) | — | 363.749 | — | 0.379 |
| LightGBM (1 tree) | — | 20.991 | — | 0.120 |
| XGBoost (hist, 1 tree) | — | 2.973 | — | 0.061 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.527 | 174.450 | 2.928 | 0.573 |
| Parakeet (par.nn helpers) | 15.516 | 175.269 | 0.244 | 0.569 |
| Parakeet (par.* combinators) | 12.066 | 175.766 | 0.694 | 0.688 |
| CuPy | 19.256 | — | 0.906 | — |
| PyTorch (cross_entropy) | 6.017 | 202.703 | 0.007 | 0.202 |
| torch.compile | 3.897 | 142.331 | 2.050 | 1.232 |
| JAX jit | 4.396 | — | 2.225 | — |
| JAX jit (blocked logsumexp) | 7.522 | 119.663 | 1.652 | 0.196 |
| Numba (parallel) | — | 809.949 | — | 1.258 |
| NumPy | — | 883.774 | — | 0.983 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,488.194 | 420.932 | 2,909.126 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 223.979 | 0.827 | 224.807 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 266.173 | 411.251 | 677.424 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 396.018 | 0.000 | 396.018 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 392.796 | 0.000 | 392.796 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 508.519 | 0.000 | 508.519 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.551 | 17.112 | 0.522 | 0.078 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.392 | 24.486 | 9.089 | 7.313 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.609 | 20.330 | 6.786 | 7.298 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.272 | Not run on this backend | 10.778 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.375 | Not run on this backend | 7.436 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.309 | 10.118 | 16.759 | 21.580 | 5.6e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.389 | — | 6.079 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 4.444 | — | 10.491 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.358 | 15.607 | 58.628 | 0.562 | 1e-07 | 9.9e-08 | — |
| JAX jit TF32 | 1.927 | — | 18.413 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,243.066 | 3,498.405 | 8,741.471 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,596.097 | 2,015.687 | 6,611.784 | 20 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,299.743 | 8,284.835 | 10,584.578 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,547.081 | 4,717.980 | 7,265.061 | 50 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 7,262.111 | 0.000 | 7,262.111 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,242.534 | 0.000 | 7,242.534 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 22.029 | 78.745 | 0.036 | 0.104 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.519 | 107.499 | 9.356 | 10.343 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 13.895 | 131.958 | 7.837 | 11.347 | 1.5e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 6.695 | Not run on this backend | 8.261 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 6.926 | Not run on this backend | 5.723 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 10.637 | 55.151 | 12.849 | 7.742 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.040 | — | 9.955 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.428 | — | 10.426 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.581 | 124.142 | 88.019 | 0.852 | 1.8e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.841 | — | 27.070 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,148.685 | 2,868.142 | 9,016.827 | 38 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,544.699 | 991.694 | 7,536.393 | 48 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,806.478 | 4,145.670 | 7,952.149 | 103 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,120.634 | 1,711.858 | 4,832.492 | 128 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,180.316 | 0.000 | 10,180.316 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 11,145.378 | 0.000 | 11,145.378 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.021 | 475.450 | 0.070 | 0.578 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.940 | 438.213 | 8.657 | 14.255 | 1.8e-07 | 1.4e-07 | 272 |
| Parakeet par.nn.Module FP32 | 47.730 | 438.817 | 8.582 | 15.758 | 1.8e-07 | 1.4e-07 | 286 |
| Parakeet NumPy functional TF32 | 18.847 | Not run on this backend | 5.478 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 20.825 | Not run on this backend | 5.356 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.523 | 282.132 | 17.559 | 10.645 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.959 | — | 15.654 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.305 | — | 12.421 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.163 | 537.929 | 80.979 | 1.470 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.697 | — | 28.747 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,653.227 | 374.276 | 8,027.503 | 50 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,672.618 | 446.116 | 8,118.734 | 51 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,753.843 | 252.278 | 5,006.121 | 135 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,674.092 | 265.543 | 4,939.635 | 136 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,707.128 | 0.000 | 13,707.128 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 15,198.511 | 0.000 | 15,198.511 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.1/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.124 | 385.432 | 0.652 | 2.151 |
| Parakeet (2D comprehension) | 5.239 | 362.188 | 0.430 | 0.599 |
| PyTorch (CUDA eager) | 98.870 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.584 | — | 3.787 | — |
| JAX (CUDA jit) | 13.300 | — | 11.811 | — |
| Numba (parallel) | — | 303.541 | — | 1.208 |
| PyTorch (shifted stencil) | — | 4,207.714 | — | 3.901 |
| PyTorch (torch.compile) | — | 1,249.219 | — | 16.082 |
| JAX (jit shifted stencil) | — | 897.637 | — | 1.219 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 463.350 | 169.796 | 633.146 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 253.817 | 167.750 | 421.567 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,690.998 | 0.000 | 1,690.998 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 221.942 | 0.000 | 221.942 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.661 | 123.592 | 2.725 | 0.982 |
| Parakeet (online parfor, O(N) mem) | 423.743 | 185.660 | 1.281 | 0.975 |
| PyTorch (CUDA eager) | 15.743 | — | 0.221 | — |
| PyTorch (CUDA torch.compile) | 3.323 | — | 0.702 | — |
| JAX (CUDA jit) | 5.125 | — | 0.409 | — |
| Numba (parallel online) | — | 302.478 | — | 1.733 |
| PyTorch (cdist + logsumexp) | — | 146.564 | — | 0.148 |
| PyTorch (torch.compile) | — | 54.250 | — | 1.063 |
| JAX (jit + logsumexp) | — | 74.814 | — | 0.205 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,563.434 | 1,144.483 | 2,707.917 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 611.766 | 210.485 | 822.251 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 854.372 | 0.000 | 854.372 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 789.304 | 0.000 | 789.304 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.195 | 61.791 | 0.292 | 0.239 |
| Parakeet (NumPy vectorized) | 6.679 | 62.514 | 0.498 | 0.358 |
| PyTorch (CUDA eager) | 456.620 | — | 0.478 | — |
| PyTorch (CUDA torch.compile) | 20.526 | — | 1.244 | — |
| JAX (CUDA jit) | 10.932 | — | 0.231 | — |
| Numba (parallel) | — | 364.823 | — | 0.807 |
| PyTorch (vectorized RK4) | — | 4,230.845 | — | 4.370 |
| PyTorch (torch.compile) | — | 65.544 | — | 1.587 |
| JAX (jit + fori_loop) | — | 478.333 | — | 0.586 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 185.663 | 97.807 | 283.471 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 326.698 | 159.518 | 486.216 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 176.312 | 0.000 | 176.312 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 293.458 | 0.000 | 293.458 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.930 | 40.062 | 0.787 | 0.389 |
| Parakeet (par.value_and_grad) | 30.820 | 40.982 | 0.729 | 0.473 |
| Parakeet (closed-form grad) | 27.868 | 41.281 | 0.559 | 0.414 |
| PyTorch (CUDA autograd) | 38.392 | — | 0.107 | — |
| PyTorch (CUDA torch.compile) | 13.213 | — | 3.363 | — |
| JAX (CUDA jit + value_and_grad) | 8.378 | — | 1.021 | — |
| NumPy (vectorized GD) | — | 192.671 | — | 0.163 |
| Numba (parallel) | — | 35.869 | — | 1.065 |
| PyTorch (autograd GD) | — | 93.847 | — | 0.100 |
| PyTorch (torch.compile) | — | 61.015 | — | 1.598 |
| JAX (jit + value_and_grad) | — | 341.836 | — | 0.439 |
| scikit-learn (L-BFGS solver) | — | 98.640 | — | 0.096 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 398.340 | 366.141 | 764.481 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 395.674 | 293.748 | 689.422 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 337.890 | 185.159 | 523.048 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 347.957 | 0.000 | 347.957 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 430.405 | 0.000 | 430.405 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 372.443 | 0.000 | 372.443 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.950 | 7.548 | 0.366 | 0.528 |
| Parakeet (comprehension) | 4.247 | 8.277 | 0.338 | 0.216 |
| JAX (sorted segment sum) | 7.935 | — | 0.211 | — |
| CuPy (CSR SpMV) | 6.588 | — | 9.618 | — |
| PyTorch (CUDA sparse CSR mm) | 3.222 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 7.446 | — | 0.230 |
| SciPy (scipy.sparse CSR) | — | 53.235 | — | 0.057 |
| Numba (parallel) | — | 4.199 | — | 1.226 |
| PyTorch (sparse CSR mm) | — | 8.802 | — | 0.297 |
| JAX (jit segment_sum) | — | 82.401 | — | 0.146 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 253.408 | 100.152 | 353.560 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 251.880 | 72.555 | 324.435 | 2 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 411.080 | 0.000 | 411.080 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 206.215 | 0.000 | 206.215 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 220.437 | 0.000 | 220.437 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.645 | 1.865 | 0.605 | 0.201 |
| JAX (batched anti-diagonals) | 4.759 | 63.334 | 0.136 | 0.134 |
| PyTorch (CUDA anti-diagonals) | 77.367 | — | 0.106 | — |
| PyTorch (CUDA torch.compile) | 10.103 | — | 1.808 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.576 | — | 0.228 |
| Numba (parallel) | — | 1.717 | — | 1.008 |
| NumPy (anti-diagonal batched) | — | 519.913 | — | 0.552 |
| PyTorch (anti-diagonal batched) | — | 123.316 | — | 0.187 |
| PyTorch (torch.compile) | — | 12.902 | — | 2.475 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 315.509 | 284.300 | 599.809 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 197.629 | 0.000 | 197.629 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 173.355 | 0.000 | 173.355 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.189 | 0.596 | 0.768 | 0.253 |
| JAX (jit + lax.scan) | 3.721 | 26.142 | 0.325 | 0.108 |
| PyTorch (CUDA batched vectorized) | 15.093 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.278 | — | 1.296 | — |
| NumPy (batched vectorized) | — | 461.724 | — | 0.483 |
| Numba (parallel) | — | 1.574 | — | 1.056 |
| PyTorch (batched vectorized) | — | 36.334 | — | 0.036 |
| PyTorch (torch.compile) | — | 20.813 | — | 0.825 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 361.719 | 399.409 | 761.129 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 249.725 | 0.000 | 249.725 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.944 | 56.978 | 1.407 | 1.062 |
| Parakeet (comprehension) | 0.940 | 41.000 | 0.273 | 0.159 |
| Parakeet (par.map) | 0.938 | 41.064 | 0.276 | 0.159 |
| PyTorch (eager) | 7.547 | 583.673 | 0.080 | 0.633 |
| PyTorch (torch.compile) | 1.005 | 22.589 | 3.599 | 3.077 |
| JAX (jit) | 1.135 | 46.151 | 0.214 | 0.115 |
| Parakeet (loop, 1T) | Not run on this backend | 41.318 | — | 0.160 |
| NumPy (broadcast) | — | 1,736.496 | — | 1.759 |
| Numba (parallel) | — | 49.382 | — | 0.811 |
| Numba (1T) | — | 906.083 | — | 1.108 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,282.034 | 111.881 | 1,393.915 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 163.907 | 104.613 | 268.520 | 0 | 0 |
    | Parakeet (par.map) | A100 | 165.667 | 106.085 | 271.752 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 900.352 | 0.000 | 900.352 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 123.692 | 0.000 | 123.692 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 124.401 | 0.000 | 124.401 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 125.544 | 0.000 | 125.544 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.244 | 54.260 | 0.242 | 0.056 |
| Parakeet (comprehension) | 1.384 | 54.244 | 0.274 | 0.177 |
| PyTorch (eager) | 345.201 | 13,950.151 | 0.378 | 13.999 |
| PyTorch (torch.compile) | 58.914 | 3,336.491 | 0.734 | 4.087 |
| JAX (jit) | 61.800 | 1,559.081 | 0.166 | 1.593 |
| Parakeet (loop, 1T) | Not run on this backend | 1,712.317 | — | 1.827 |
| NumPy (vectorized) | — | 27,830.330 | — | 28.000 |
| Numba (parallel) | — | 127.121 | — | 0.830 |
| Numba (1T) | — | 1,658.072 | — | 1.825 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 149.034 | 88.800 | 237.834 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 181.257 | 88.491 | 269.749 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 120.331 | 0.000 | 120.331 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 95.178 | 0.000 | 95.178 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.371 | 2.323 | 0.449 | 0.003 |
| Parakeet (NumPy) | 0.430 | 5.577 | 0.404 | 0.159 |
| Parakeet (comprehension) | 0.532 | 5.592 | 0.516 | 0.172 |
| PyTorch (eager) | 18.415 | 2,207.761 | 0.033 | 2.245 |
| PyTorch (torch.compile) | 2.143 | 67.845 | 7.333 | 3.743 |
| JAX (jit) | 2.112 | 3,951.887 | 0.227 | 3.986 |
| Parakeet (loop, 1T) | Not run on this backend | 176.379 | — | 0.387 |
| NumPy (broadcast) | — | 7,457.502 | — | 7.469 |
| Numba (parallel) | — | 16.291 | — | 0.423 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 222.458 | 222.215 | 444.673 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 200.792 | 198.402 | 399.194 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 312.154 | 198.868 | 511.022 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 152.025 | 0.000 | 152.025 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 164.658 | 0.000 | 164.658 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 208.103 | 0.000 | 208.103 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.964 | 10.570 | 0.411 | 0.235 |
| Parakeet (par.parfor) | 2.120 | 9.883 | 0.361 | 0.221 |
| Parakeet (comprehension) | 2.170 | 9.911 | 0.373 | 0.228 |
| PyTorch (eager) | 8.280 | 243.526 | 0.009 | 0.243 |
| PyTorch (torch.compile) | 1.729 | 4.943 | 0.704 | 0.753 |
| JAX (jit) | 9.000 | 316.508 | 0.104 | 0.357 |
| Parakeet (loop, 1T) | Not run on this backend | 60.789 | — | 0.267 |
| NumPy (slicing) | — | 470.199 | — | 0.495 |
| Numba (parallel) | — | 5.159 | — | 0.426 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 206.126 | 198.699 | 404.826 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 195.883 | 158.831 | 354.715 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 202.486 | 164.229 | 366.715 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 222.419 | 0.000 | 222.419 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 208.819 | 0.000 | 208.819 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 216.331 | 0.000 | 216.331 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 200.485 | 0.000 | 200.485 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.172 | 14.821 | 0.362 | 0.008 |
| Parakeet (SciPy lfilter) | 67.663 | 16.337 | 0.379 | 0.153 |
| PyTorch (parallel scan) | 2.105 | 42.432 | 0.080 | 0.043 |
| PyTorch (torch.compile) | 1.499 | 18.241 | 1.563 | 1.472 |
| JAX (associative_scan) | 3.779 | 84.657 | 2.104 | 0.641 |
| Parakeet (1T) | Not run on this backend | 167.567 | — | 0.286 |
| SciPy (lfilter) | — | 218.828 | — | 0.222 |
| Numba (1T) | — | 151.338 | — | 0.262 |
| Numba (parallel) | — | 101.979 | — | 1.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 152.991 | 203.976 | 356.967 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 193.508 | 100.487 | 293.995 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 142.624 | 0.000 | 142.624 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 115.928 | 0.000 | 115.928 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 22.605 | 32.430 | 1.089 | 0.470 |
| Parakeet (comprehension) | 17.701 | 33.270 | 0.915 | 0.466 |
| PyTorch (cdist + scatter) | 4.237 | 137.079 | 0.028 | 0.163 |
| PyTorch (torch.compile) | 2.071 | 128.500 | 1.971 | 1.692 |
| JAX (jit) | 4.958 | 43.035 | 0.640 | 0.092 |
| Parakeet (loop, 1T) | Not run on this backend | 389.603 | — | 0.638 |
| NumPy (matmul + add.at) | — | 676.864 | — | 0.684 |
| Numba (parallel) | — | 51.442 | — | 2.310 |
| scikit-learn (KMeans, 1 iter) | — | 158.673 | — | 0.175 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 453.160 | 607.352 | 1,060.512 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 442.949 | 448.900 | 891.849 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 435.576 | 0.000 | 435.576 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 432.502 | 0.000 | 432.502 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 246.904 | 0.000 | 246.904 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.1/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.679 | 0.471 | 0.549 | 0.268 |
| Parakeet (Biotite sequences to score) | 14.170 | 2.469 | 0.762 | 0.376 |
| CuPy RawKernel (Gotoh affine DP) | 6.311 | — | 0.106 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.918 | — | 0.576 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.157 | — | 0.687 |
| Biopython (C PairwiseAligner) | — | 13.185 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.300 | — | 0.022 |
| parasail (C SIMD) | — | 9.756 | — | 0.010 |
| Numba (parallel) | — | 0.343 | — | 1.126 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 348.286 | 186.263 | 534.549 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 507.287 | 234.472 | 741.758 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 265.556 | 0.000 | 265.556 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 573.546 | 0.000 | 573.546 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 667.717 | 0.000 | 667.717 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 371.845 | 0.000 | 371.845 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.583 | 0.311 | 0.779 | 0.433 |
| Parakeet (list[str] to result) | 2.234 | 0.690 | 0.648 | 0.216 |
| Parakeet (pandas Arrow strings to result) | 2.248 | 0.715 | 0.373 | 0.215 |
| CuPy RawKernel (Myers 64-bit) | 0.259 | — | 0.159 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.831 | — | 0.172 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.760 | — | 0.163 |
| edlib (C++ Myers) | — | 6.220 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.774 | — | 0.005 |
| Numba (parallel) | — | 0.135 | — | 1.532 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 576.151 | 190.647 | 766.798 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 379.684 | 260.025 | 639.709 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 363.430 | 0.989 | 364.419 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 333.050 | 0.000 | 333.050 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 165.629 | 0.000 | 165.629 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 158.473 | 0.000 | 158.473 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 213.768 | 0.000 | 213.768 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 212.519 | 0.000 | 212.519 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.214 | 2.284 | 1.089 | 0.881 |
| PyTorch (float32) | 0.885 | 6.682 | 0.137 | 0.007 |
| PyTorch (torch.compile float32) | 0.821 | 3.069 | 3.140 | 2.939 |
| JAX (jit float32) | 0.410 | 10.124 | 1.612 | 0.073 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.754 | — | 0.313 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.396 | — | 0.171 |
| RDKit (C++ BulkTanimoto) | — | 283.196 | — | 0.287 |
| Numba (parallel) | — | 1.402 | — | 0.682 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 373.400 | 709.612 | 1,083.012 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 878.862 | 0.000 | 878.862 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 278.892 | 0.000 | 278.892 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 111.422 | 0.000 | 111.422 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.612 | 0.438 | 5.131 | 2.311 |
| Parakeet (comprehension) | 0.684 | 0.484 | 5.258 | 2.247 |
| Parakeet (Biotite atoms to result) | 2.350 | 1.208 | 5.577 | 2.318 |
| PyTorch (batched SVD) | 2.401 | 7.517 | 0.897 | 0.010 |
| JAX (jit batched SVD) | 1.441 | 3.267 | 0.876 | 0.133 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.223 | — | 1.571 |
| NumPy (batched SVD) | — | 24.483 | — | 0.027 |
| Biotite (batched f32) | — | 22.547 | — | 0.024 |
| Numba (parallel) | — | 11.999 | — | 3.259 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,771.372 | 3,336.874 | 5,108.246 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,853.150 | 3,382.244 | 5,235.394 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,215.744 | 3,331.474 | 5,547.218 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,308.872 | 0.000 | 2,308.872 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,245.013 | 0.000 | 2,245.013 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,557.131 | 0.000 | 1,557.131 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,312.211 | 0.000 | 2,312.211 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.463 | 3.626 | 0.313 | 0.215 |
| PyTorch (scatter_add) | 0.285 | 18.484 | 0.006 | 0.017 |
| JAX (jit scatter) | 0.451 | 24.509 | 0.073 | 0.061 |
| Parakeet (scatter, 1T) | Not run on this backend | 37.960 | — | 0.173 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.196 | — | 0.157 |
| NumPy (6× bincount) | — | 44.026 | — | 0.049 |
| Numba (1T) | — | 19.050 | — | 0.216 |
| Numba (parallel) | — | 11.560 | — | 1.741 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 234.277 | 73.175 | 307.451 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 206.273 | 0.000 | 206.273 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 130.885 | 0.000 | 130.885 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 129.227 | 0.000 | 129.227 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.156 | 0.668 | 0.535 | 0.270 |
| Parakeet (par.parfor) | 0.141 | 0.467 | 0.393 | 0.208 |
| Parakeet (NumPy) | 0.326 | 1.157 | 1.678 | 0.843 |
| Parakeet (Biotite atoms to result) | 2.825 | 1.562 | 2.356 | 1.215 |
| PyTorch (vectorized) | 0.476 | 217.510 | 0.007 | 0.241 |
| PyTorch (torch.compile) | 0.124 | 0.390 | 1.917 | 1.566 |
| JAX (jit) | 0.245 | 2.200 | 0.442 | 0.483 |
| Parakeet (loop, 1T) | Not run on this backend | 11.180 | — | 0.207 |
| NumPy (broadcast) | — | 38.134 | — | 0.047 |
| Biotite (dihedral) | — | 38.633 | — | 0.039 |
| Numba (parallel) | — | 0.359 | — | 0.785 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 364.549 | 163.481 | 528.030 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 256.588 | 130.674 | 387.262 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,124.702 | 539.007 | 1,663.708 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,606.305 | 730.220 | 2,336.525 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 206.116 | 0.000 | 206.116 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 267.501 | 0.000 | 267.501 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 839.919 | 0.000 | 839.919 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 194.196 | 0.000 | 194.196 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,209.726 | 0.000 | 1,209.726 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.995 | 1.008 | 0.597 | 0.226 |
| Parakeet (filter_pairs) | 1.955 | 1.798 | 0.616 | 0.207 |
| Parakeet (Biotite atoms to result) | 4.120 | 2.154 | 0.515 | 0.265 |
| PyTorch (cdist + nonzero) | 1.081 | 82.206 | 0.045 | 0.087 |
| JAX (jit pairwise + nonzero) | 6.851 | 201.399 | 1.275 | 0.540 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.699 | — | 0.764 |
| Parakeet (loop, 1T) | Not run on this backend | 18.334 | — | 0.205 |
| SciPy (cKDTree.query_pairs) | — | 5.358 | — | 0.006 |
| Biotite (CellList) | — | 6.748 | — | 0.010 |
| Numba (parallel O(N^2)) | — | 4.171 | — | 0.970 |
| SciPy (cdist full matrix) | — | 104.394 | — | 0.107 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 273.132 | 317.560 | 590.692 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 321.740 | 287.446 | 609.186 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 314.960 | 190.336 | 505.296 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 761.905 | 0.000 | 761.905 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 222.531 | 0.000 | 222.531 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 204.001 | 0.000 | 204.001 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 184.853 | 0.000 | 184.853 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 259.837 | 0.000 | 259.837 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 23.756 | 8.203 | 0.750 | 0.384 |
| Parakeet (FASTQ text pairs to result) | 30.494 | 13.552 | 0.698 | 0.376 |
| CuPy RawKernel (rolling 21-mer) | 0.688 | — | 1.214 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 9.145 | — | 0.451 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 58.309 | — | 0.371 |
| Numba (parallel rolling) | — | 91.385 | — | 2.739 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 467.832 | 235.916 | 703.748 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 477.237 | 178.313 | 655.550 | 4 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 370.742 | 0.000 | 370.742 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 438.123 | 0.000 | 438.123 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 310.604 | 0.000 | 310.604 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 358.130 | 0.000 | 358.130 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.482 | 0.566 | 1.060 | 0.488 |
| Parakeet (list[str] to result) | 8.531 | 1.484 | 0.307 | 0.133 |
| CuPy RawKernel (unitig scoring) | 3.364 | — | 0.224 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.248 | — | 0.410 |
| Numba (same unitig scoring, parallel) | — | 0.255 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 666.604 | 372.814 | 1,039.418 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 184.805 | 109.174 | 293.980 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 483.786 | 0.000 | 483.786 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 395.497 | 0.000 | 395.497 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 128.993 | 0.000 | 128.993 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 11.559 | 5.804 | 1.062 | 0.640 |
| Parakeet (list[str] to abundance) | 30.316 | 16.674 | 1.097 | 0.680 |
| CuPy RawKernel (rolling EC + EM) | 5.070 | — | 1.175 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 97.192 | — | 0.625 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 79.399 | — | 0.575 |
| Numba (parallel EC + EM) | — | 9.284 | — | 3.877 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 788.842 | 234.109 | 1,022.951 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 824.993 | 211.455 | 1,036.448 | 11 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 631.692 | 0.000 | 631.692 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 520.686 | 0.000 | 520.686 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 486.338 | 0.000 | 486.338 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 654.761 | 0.000 | 654.761 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.310 | 1.607 | 2.784 | 1.038 |
| CuPy RawKernel (partition + assemble + translate) | 9.966 | — | 0.426 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.790 | — | 1.445 |
| Parakeet (1T) | Not run on this backend | 21.985 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.986 | — | 9.763 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,919.825 | — | 1.936 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,702.170 | 669.047 | 2,371.216 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,331.297 | 0.000 | 1,331.297 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,031.216 | 0.000 | 1,031.216 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 5.746 | 2.785 | 0.687 | 0.513 |
| Parakeet (pandas, dense keys) | 5.788 | 3.434 | 0.561 | 0.484 |
| Parakeet (SeriesGroupBy .agg) | 5.790 | 3.364 | 0.371 | 0.375 |
| Parakeet (pandas, dynamic keys) | 10.952 | 5.774 | 1.208 | 0.602 |
| Parakeet (direct pd.DataFrame) | 29.558 | 6.269 | 0.754 | 0.559 |
| cuDF (GPU) | 10.854 | — | 0.120 | — |
| pandas (eager) | — | 142.258 | — | 0.147 |
| Polars | — | 18.913 | — | 0.037 |
| DuckDB | — | 6.329 | — | 0.011 |
| Numba (parallel) | — | 17.976 | — | 1.857 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 467.504 | 200.752 | 668.256 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 358.340 | 191.295 | 549.635 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 358.516 | 0.892 | 359.409 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 635.148 | 549.106 | 1,184.254 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 640.697 | 66.756 | 707.453 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 406.633 | 0.000 | 406.633 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 477.022 | 0.000 | 477.022 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 368.992 | 0.000 | 368.992 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 592.190 | 0.000 | 592.190 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 548.271 | 0.000 | 548.271 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.205 | 8.273 | 1.614 | 1.600 |
| Parakeet (direct pd.DataFrame) | 36.444 | 8.913 | 1.152 | 0.932 |
| cuDF (GPU) | 7.693 | — | 0.013 | — |
| pandas (eager) | — | 194.905 | — | 0.199 |
| Polars | — | 21.945 | — | 0.022 |
| DuckDB | — | 7.084 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 991.767 | 587.771 | 1,579.538 | 10 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 969.139 | 114.138 | 1,083.277 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,583.116 | 0.000 | 1,583.116 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 916.611 | 0.000 | 916.611 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 34.759 | 6.199 | 1.021 | 0.607 |
| Parakeet (direct pd.DataFrame) | 50.433 | 7.998 | 0.818 | 0.603 |
| cuDF (GPU) | 17.539 | — | 0.053 | — |
| pandas (eager) | — | 57.532 | — | 0.064 |
| Polars | — | 20.691 | — | 0.049 |
| DuckDB | — | 6.458 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 768.317 | 216.769 | 985.086 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 769.827 | 2.472 | 772.299 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 590.798 | 0.000 | 590.798 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 585.243 | 0.000 | 585.243 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.520 | 10.302 | 0.306 | 0.176 |
| Parakeet (direct pd.DataFrame) | 21.935 | 11.012 | 0.253 | 0.174 |
| pandas (eager) | — | 39.721 | — | 0.047 |
| Polars | — | 20.013 | — | 0.029 |
| DuckDB | — | 32.691 | — | 0.063 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 205.703 | 93.428 | 299.131 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 204.972 | 0.356 | 205.328 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 162.769 | 0.000 | 162.769 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 160.767 | 0.000 | 160.767 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.794 | 14.614 | 1.032 | 0.475 |
| Parakeet (direct pd.Series) | 40.501 | 14.885 | 0.580 | 0.470 |
| cuDF (GPU) | 10.100 | — | 0.076 | — |
| pandas (eager) | — | 197.098 | — | 0.200 |
| Polars | — | 98.358 | — | 0.135 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 413.131 | 578.146 | 991.277 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 411.588 | 58.940 | 470.527 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 443.614 | 0.000 | 443.614 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 438.724 | 0.000 | 438.724 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 46.064 | 36.858 | 1.174 | 0.330 |
| Parakeet (direct pd.Series) | 78.996 | 37.939 | 0.615 | 0.325 |
| cuDF (GPU) | 18.895 | — | 4.410 | — |
| pandas (eager) | — | 332.763 | — | 0.331 |
| Polars | — | 68.511 | — | 0.078 |
| Numba (1T) | — | 77.908 | — | 0.260 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 566.330 | 512.220 | 1,078.549 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 336.090 | 84.067 | 420.158 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 262.978 | 0.000 | 262.978 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 258.610 | 0.000 | 258.610 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.546 | 1.863 | 0.368 | 0.203 |
| Parakeet (direct pd.Series Arrow) | 10.886 | 2.057 | 0.258 | 0.205 |
| cuDF (GPU) | 2.428 | — | 0.008 | — |
| pandas (eager, object str) | — | 86.967 | — | 0.091 |
| pandas (eager, pyarrow str) | — | 89.745 | — | 0.097 |
| Polars | — | 102.711 | — | 0.117 |
| PyArrow (compute) | — | 83.466 | — | 0.087 |
| DuckDB | — | 80.065 | — | 0.081 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 233.772 | 127.933 | 361.705 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 239.411 | 0.461 | 239.872 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 199.040 | 0.000 | 199.040 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 200.754 | 0.000 | 200.754 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 122.067 | 45.133 | 0.688 | 0.361 |
| Parakeet (direct pd.Series Float64) | 133.629 | 49.615 | 0.575 | 0.364 |
| cuDF (GPU) | 8.491 | — | 0.020 | — |
| pandas (eager) | — | 296.937 | — | 0.297 |
| Polars | — | 64.213 | — | 0.088 |
| DuckDB | — | 111.848 | — | 0.164 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 374.566 | 146.221 | 520.787 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 372.287 | 0.358 | 372.646 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 302.016 | 0.000 | 302.016 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 298.509 | 0.000 | 298.509 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.901 | 7.697 | 0.343 | 0.221 |
| Parakeet (direct pd.DataFrame) | 21.605 | 8.322 | 0.254 | 0.215 |
| cuDF (GPU) | 11.959 | — | 0.601 | — |
| pandas (eager) | — | 220.512 | — | 0.223 |
| Polars | — | 275.157 | — | 0.292 |
| DuckDB | — | 10.536 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 223.155 | 110.920 | 334.074 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 224.071 | 0.390 | 224.461 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 210.700 | 0.000 | 210.700 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 205.118 | 0.000 | 205.118 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.161 | 0.726 | 0.228 | 0.137 |
| PyTorch (eager) | 0.753 | 26.712 | 0.047 | 0.067 |
| PyTorch (torch.compile) | 0.140 | 8.988 | 3.499 | 2.957 |
| JAX (jit) | 0.280 | 1.720 | 0.270 | 0.037 |
| Python class + NumPy (eager) | — | 80.342 | — | 0.086 |
| Numba (parallel) | — | 6.006 | — | 0.536 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 152.036 | 71.187 | 223.223 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 134.512 | 0.000 | 134.512 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 4.188 | 8.662 | 0.202 | 0.121 |
| Parakeet (Alphabet LUT) | 4.436 | 2.304 | 0.195 | 0.112 |
| Parakeet (loop) | 2.163 | 0.481 | 0.200 | 0.148 |
| PyTorch (eager) | 0.985 | 44.907 | 0.059 | 0.045 |
| PyTorch (torch.compile) | 0.187 | 9.444 | 0.420 | 0.762 |
| JAX (jit) | 0.162 | 47.185 | 0.170 | 0.063 |
| NumPy (broadcast) | — | 55.566 | — | 0.055 |
| Numba (parallel) | — | 0.182 | — | 0.357 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 131.525 | 63.038 | 194.563 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 129.906 | 57.925 | 187.831 | 0 | 0 |
    | Parakeet (loop) | A100 | 127.327 | 67.877 | 195.204 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 108.165 | 0.000 | 108.165 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 108.792 | 0.000 | 108.792 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 146.345 | 0.000 | 146.345 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.858 | 4.019 | 1.457 | 0.905 |
| Parakeet (native pandas inputs) | 7.133 | 4.508 | 0.009 | 0.004 |
| cuDF (GPU) | 23.056 | — | 0.027 | — |
| pandas (eager) | — | 3.011 | — | 0.004 |
| Polars | — | 6.782 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,002.744 | 417.734 | 1,420.478 | 13 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 898.415 | 0.000 | 898.415 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.006 | 0.465 | 0.273 | 0.158 |
| Parakeet (native pandas inputs) | 9.015 | 0.687 | 0.011 | 0.001 |
| cuDF (GPU) | 25.767 | — | 0.026 | — |
| pandas (eager) | — | 8.800 | — | 0.012 |
| Polars | — | 1.213 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 201.798 | 59.256 | 261.054 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 155.323 | 0.000 | 155.323 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.874 | 3.278 | 0.323 | 0.158 |
| Parakeet (native pandas input) | 23.828 | 2.804 | 0.027 | 0.004 |
| cuDF (GPU) | 4.004 | — | 0.006 | — |
| pandas (eager) | — | 61.609 | — | 0.091 |
| Polars | — | 3.099 | — | 0.004 |
| DuckDB | — | 12.722 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 212.026 | 103.355 | 315.381 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 152.409 | 0.000 | 152.409 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.571 | 0.521 | 0.530 | 0.385 |
| Parakeet (native categorical input) | 5.247 | 0.734 | 0.021 | 0.001 |
| cuDF (GPU) | 5.388 | — | 0.010 | — |
| pandas (eager) | — | 33.187 | — | 0.037 |
| Polars | — | 0.829 | — | 0.002 |
| DuckDB | — | 21.199 | — | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 394.029 | 114.583 | 508.612 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 381.078 | 0.000 | 381.078 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.275 | 0.518 |
| Parakeet (comprehension) | 0.300 | 0.295 |
| Parakeet (par.* combinators) | 0.339 | 0.304 |
| Parakeet (par.map) | 0.341 | 0.299 |
| Parakeet (for loop) | 0.306 | 0.304 |
| Numba (parallel) | 0.039 | 0.749 |
| Faiss (IndexFlatL2) | 0.051 | 0.001 |
| SciPy (cKDTree) | 2.141 | 0.004 |
| scikit-learn (brute) | 3.363 | 0.011 |
| PyKeOps | 0.068 | 5.520 |
| NumPy | 7.148 | 0.009 |
| PyTorch (cdist) | 67.949 | 0.062 |
| torch.compile | 14.983 | 4.069 |
| PyTorch (blocked GEMM) | 64.011 | 0.071 |
| torch.compile (blocked GEMM) | 14.981 | 0.124 |
| JAX jit (blocked GEMM) | 0.370 | 0.078 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 413.514 | 0.000 | 413.514 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 293.066 | 0.000 | 293.066 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 302.615 | 0.000 | 302.615 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 297.326 | 0.000 | 297.326 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 302.487 | 0.000 | 302.487 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.044 | 0.717 |
| Parakeet (par.nn helpers) | 0.990 | 0.634 |
| Parakeet (comprehension) | 0.971 | 0.744 |
| Parakeet (par.* combinators) | 0.917 | 0.714 |
| Parakeet (for loop) | 0.497 | 0.210 |
| Numba (parallel) | 5.990 | 1.195 |
| PyKeOps | 6.016 | 5.548 |
| SciPy (cdist) | 1.378 | 0.004 |
| NumPy | 7.854 | 0.008 |
| PyTorch (cdist) | 77.013 | 0.102 |
| torch.compile | 20.997 | 1.034 |
| PyTorch (blocked GEMM) | 78.592 | 0.083 |
| torch.compile (blocked GEMM) | 0.144 | 0.126 |
| JAX jit (blocked GEMM) | 0.458 | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 713.715 | 0.000 | 713.715 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 631.615 | 0.000 | 631.615 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 741.678 | 0.000 | 741.678 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 711.522 | 0.000 | 711.522 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 207.339 | 0.000 | 207.339 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.030 | 0.034 |
| Parakeet (comprehension) | 1.035 | 0.002 |
| Parakeet (par.* combinators) | 0.994 | 0.002 |
| Parakeet (par.map) | 1.100 | 0.002 |
| Parakeet (for loop) | 1.030 | 0.002 |
| Numba (parallel) | 3.479 | 0.004 |
| Faiss (IndexFlatL2) | 1.015 | 0.004 |
| SciPy (cKDTree) | 9.400 | 0.009 |
| scikit-learn (brute) | 95.037 | 0.138 |
| PyKeOps | 2.502 | 5.500 |
| NumPy | 312.889 | 0.315 |
| PyTorch (cdist) | 90.947 | 0.060 |
| torch.compile | 0.597 | 0.885 |
| PyTorch (blocked GEMM) | 291.292 | 0.272 |
| torch.compile (blocked GEMM) | 119.989 | 0.968 |
| JAX jit (blocked GEMM) | 3.039 | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 31.206 | 0.000 | 31.206 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.181 | 0.004 |
| Parakeet (par.nn helpers) | 3.463 | 0.004 |
| Parakeet (comprehension) | 3.207 | 0.004 |
| Parakeet (par.* combinators) | 3.247 | 0.004 |
| Parakeet (for loop) | 4.164 | 0.005 |
| Numba (parallel) | 13.748 | 0.010 |
| PyKeOps | 4.711 | 5.544 |
| SciPy (cdist) | 75.778 | 0.076 |
| NumPy | 338.632 | 0.335 |
| PyTorch (cdist) | 104.755 | 0.152 |
| torch.compile | 45.384 | 1.054 |
| PyTorch (blocked GEMM) | 325.159 | 0.376 |
| torch.compile (blocked GEMM) | 1.661 | 1.023 |
| JAX jit (blocked GEMM) | 4.176 | 0.068 |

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
| Parakeet (NumPy broadcast) | 0.910 | 0.610 |
| Parakeet (par.nn helpers) | 1.103 | 0.913 |
| Parakeet (par.* combinators) | 0.685 | 0.757 |
| Numba (parallel) | 2.050 | 0.953 |
| NumPy | 5.524 | 0.015 |
| PyTorch SDPA | 161.068 | 0.249 |
| torch.compile | 217.923 | 0.245 |
| JAX jit (causal SDPA) | 1.129 | 0.078 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 606.769 | 0.000 | 606.769 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 910.312 | 0.000 | 910.312 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 753.760 | 0.000 | 753.760 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.622 | 0.404 |
| Parakeet (par.nn helpers) | 1.682 | 0.400 |
| Parakeet (par.* combinators) | 1.629 | 0.518 |
| Numba (parallel) | 32.875 | 0.595 |
| NumPy | 3.071 | 0.007 |
| PyTorch (cross_entropy) | 13.454 | 0.025 |
| torch.compile | 20.981 | 1.081 |
| JAX jit (blocked logsumexp) | 1.317 | 0.075 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 400.816 | 0.000 | 400.816 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 396.859 | 0.000 | 396.859 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 515.291 | 0.000 | 515.291 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.423 | 0.254 |
| Parakeet (comprehension) | 0.382 | 0.241 |
| Parakeet (NumPy broadcast) | 0.368 | 0.248 |
| Parakeet (for loop) | 0.408 | 0.244 |
| Numba (parallel) | 17.992 | 1.349 |
| Numba (serial) | 0.308 | 0.306 |
| NumPy | 0.755 | 0.001 |
| PyTorch (scatter_add) | 0.640 | 0.001 |
| torch.compile | 0.630 | 0.906 |
| JAX jit (segment sum) | 0.643 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 251.746 | 0.000 | 251.746 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 238.975 | 0.000 | 238.975 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 245.827 | 0.000 | 245.827 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 242.304 | 0.000 | 242.304 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.1 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`6ac86d4e3c69`](https://github.com/iskandr/parakeet/commit/6ac86d4e3c69a37c9e848a0d53097f9ad9c0b326).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-40GB · GCP `a2-highgpu-1g` in `us-east1-b` | 3.12.3 | 2.4.6 | 2.16.0+cu132 | 0.12.2 |
| 32-core CPU | 32 physical cores · GCP `n2-standard-64` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.16.0+cu132 | 0.12.2 |



### Backend failure & cross-backend parity audit

Parakeet and comparator arm failures (excluding expected baseline OOMs): **0**.

Cross-backend Parakeet parity gaps (succeeded on one backend, failed/missing on another): **0**.

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.1/benchmarks)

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
| Parakeet (planned) | 0.165 | 0.600 | 0.874 | 0.325 |
| Parakeet (source order) | 0.166 | 0.611 | 0.351 | 0.129 |
| JAX jit (factored) | 0.177 | 1.614 | 0.286 | 0.051 |
| PyTorch (factored) | 0.102 | 0.231 | 0.069 | 0.019 |
| PyTorch (torch.compile) | 0.109 | 0.220 | 2.972 | 3.084 |
| Numba (factored) | — | 0.208 | — | 1.036 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 546.183 | 313.395 | 859.578 | 0 | 0 |
    | Parakeet (source order) | A100 | 345.103 | 0.486 | 345.590 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 209.586 | 0.000 | 209.586 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 125.731 | 0.000 | 125.731 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.113 | 0.338 | 0.647 | 0.257 |
| Parakeet (source order) | 3.443 | 0.302 | 0.502 | 0.114 |
| JAX jit (factored) | 0.103 | 0.197 | 0.176 | 0.037 |
| PyTorch (factored) | 0.069 | 0.120 | 0.029 | 0.002 |
| PyTorch (torch.compile) | 0.070 | 0.113 | 0.533 | 0.863 |
| Numba (parallel) | — | 0.033 | — | 0.627 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 293.436 | 348.546 | 641.982 | 0 | 0 |
    | Parakeet (source order) | A100 | 222.624 | 272.311 | 494.935 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 254.043 | 0.000 | 254.043 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 112.608 | 0.000 | 112.608 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.119 | 0.268 | 1.639 | 1.628 |
| Parakeet (source order) | 5.714 | 2.197 | 0.557 | 0.136 |
| JAX jit (factored) | 0.106 | 0.591 | 0.140 | 0.044 |
| PyTorch (factored) | 0.066 | 0.067 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.032 | 0.410 | 0.718 |
| Numba (parallel) | — | 0.025 | — | 0.809 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,287.109 | 347.086 | 1,634.195 | 0 | 0 |
    | Parakeet (source order) | A100 | 231.304 | 315.961 | 547.265 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,626.367 | 0.000 | 1,626.367 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 132.252 | 0.000 | 132.252 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.566 | 8.745 | 1.314 | 0.396 |
| Parakeet (separate projections) | 1.563 | 9.644 | 1.858 | 0.141 |
| JAX jit (factored) | 1.649 | 20.582 | 6.776 | 0.087 |
| PyTorch (factored) | 1.350 | 12.859 | 0.004 | 0.009 |
| PyTorch (torch.compile) | 1.244 | 13.155 | 0.770 | 0.730 |
| Numba (factored) | — | 12.793 | — | 0.469 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 375.201 | 799.451 | 1,174.652 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 423.137 | 1,422.348 | 1,845.485 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 385.101 | 0.000 | 385.101 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 129.113 | 0.000 | 129.113 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.186 | Not run on this backend | 0.354 | — |
| Parakeet (NVRTC) | 0.191 | Not run on this backend | 0.120 | — |
| JAX jit | 0.179 | 0.695 | 0.139 | 0.014 |
| PyTorch (eager) | 0.293 | 7.500 | 0.013 | 0.008 |
| PyTorch (torch.compile) | 0.109 | 0.592 | 0.554 | 0.772 |
| Parakeet (CPU) | Not run on this backend | 0.601 | — | 0.258 |
| Numba (parallel) | — | 3.314 | — | 0.615 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 191.101 | 159.983 | 351.084 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.483 | 102.279 | 117.762 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 256.027 | 0.000 | 256.027 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.002 | 18.483 | 0.924 | 0.607 |
| JAX jit (sorted segment reductions) | 1.256 | 33.782 | 0.407 | 0.261 |
| PyTorch (scatter_reduce + autograd) | 1.673 | 34.971 | 0.136 | 0.048 |
| Numba (parallel) | — | 7.127 | — | 1.526 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 574.075 | 334.883 | 908.958 | 0 | 0 |
    | Parakeet | 32-core CPU | 446.580 | 0.000 | 446.580 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.732 | 3.118 | 0.389 | 0.004 |
| JAX jit (rolling hyperplane JVP) | 4.519 | 36.494 | 0.149 | 0.140 |
| PyTorch (rolling hyperplane JVP) | 245.866 | 180.768 | 0.246 | 0.186 |
| Numba (parallel wavefront JVP) | — | 7.053 | — | 0.007 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 216.728 | 159.415 | 376.142 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.726 | 2.925 | 0.579 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.695 | 10.897 | 0.171 | 0.116 |
| PyTorch (rolling hyperplanes) | 123.456 | 88.499 | 0.220 | 0.095 |
| Numba (parallel wavefront) | — | 3.480 | — | 1.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 364.392 | 198.789 | 563.181 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.182 | 0.333 | 0.530 | 0.420 |
| Parakeet (Arrow input) | 19.706 | 6.740 | 0.470 | 0.266 |
| cuDF (GPU Categorical) | 4.169 | — | 0.037 | — |
| pandas Categorical | — | 1.274 | — | 0.002 |
| PyArrow (compute) | — | 373.777 | — | 0.389 |
| Polars (Categorical) | — | 5.742 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 457.636 | 35.386 | 493.022 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 301.007 | 124.410 | 425.417 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 316.287 | 0.000 | 316.287 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 253.114 | 0.000 | 253.114 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.135 | 0.493 | 0.206 | 0.104 |
| JAX jit (static dictionary) | 0.163 | 0.455 | 0.080 | 0.043 |
| PyTorch (static dictionary) | 0.086 | 2.645 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.079 | 5.038 | 2.982 | 3.045 |
| Numba (parallel) | — | 0.081 | — | 0.492 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 134.088 | 69.001 | 203.089 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 101.872 | 0.000 | 101.872 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.388 | 4.131 | 0.421 | 0.323 |
| JAX jit (packed gather) | 0.385 | 6.982 | 0.105 | 0.061 |
| PyTorch (packed gather) | 1.634 | 83.731 | 0.090 | 0.076 |
| PyTorch (torch.compile) | 0.282 | 2.943 | 3.163 | 2.972 |
| Numba (parallel) | — | 2.371 | — | 0.682 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 340.055 | 68.705 | 408.761 | 0 | 0 |
    | Parakeet | 32-core CPU | 210.645 | 0.000 | 210.645 | 0 | 0 |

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
| Parakeet | 0.496 | 2.252 | 2.546 | 0.298 |
| PyTorch matmul | 0.055 | 3,269.602 | 0.156 | 3.184 |
| torch.compile | 0.124 | 3,206.588 | 0.127 | 3.315 |
| JAX (jit) | 0.156 | 1.581 | 1.319 | 0.027 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 597.180 | 1,757.759 | 2,354.939 | 0 | 0 |
    | Parakeet | 32-core CPU | 294.643 | 0.000 | 294.643 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.502 | 0.922 | 2.398 | 0.565 |
| PyTorch matmul | 0.096 | 111.944 | 0.001 | 0.111 |
| torch.compile | 0.112 | 111.886 | 0.159 | 0.223 |
| JAX (jit) | 0.153 | 0.751 | 0.976 | 0.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 616.374 | 1,766.255 | 2,382.629 | 0 | 0 |
    | Parakeet | 32-core CPU | 562.782 | 0.000 | 562.782 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.504 | 2.768 | 2.458 | 0.214 |
| PyTorch matmul | 0.051 | 3.007 | 0.131 | 0.010 |
| torch.compile | 0.107 | 3.074 | 0.125 | 0.091 |
| JAX (jit) | 0.180 | 1.081 | 1.314 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 310.523 | 2,003.241 | 2,313.763 | 0 | 0 |
    | Parakeet | 32-core CPU | 210.630 | 0.000 | 210.630 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.498 | 0.817 | 2.333 | 0.411 |
| PyTorch matmul | 0.093 | 0.327 | 0.001 | 0.001 |
| torch.compile | 0.107 | 0.360 | 0.150 | 0.106 |
| JAX (jit) | 0.163 | 0.463 | 1.302 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 335.760 | 1,988.486 | 2,324.246 | 0 | 0 |
    | Parakeet | 32-core CPU | 408.960 | 0.000 | 408.960 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 17.984 | 3.623 | 0.025 | 0.371 |
| PyTorch eager | 0.496 | 5.627 | 0.001 | 0.035 |
| torch.compile | 0.470 | 1.349 | 1.370 | 1.642 |
| JAX (jit value_and_grad) | 0.244 | 2.014 | 0.207 | 0.070 |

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
| Parakeet (native module) | 9.980 | 19.456 | 9.952 | 5.125 |
| PyTorch eager | 6.730 | 8.349 | 0.008 | 0.010 |
| torch.compile | 2.837 | 4.471 | 5.345 | 3.639 |
| JAX (jit value_and_grad) | 1.208 | 16.311 | 61.449 | 0.659 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 1,610.227 | 1,610.227 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.662 | 2.712 | 2.390 | 0.753 |
| PyTorch eager | 0.250 | 0.932 | 0.081 | 0.006 |
| torch.compile | 0.275 | 11.322 | 4.080 | 3.949 |
| JAX (jit) | 0.412 | 1.256 | 9.027 | 0.035 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,667.745 | 626.480 | 2,294.225 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 644.972 | 0.000 | 644.972 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.678 | 5.793 | 0.828 | 0.599 |
| Parakeet (resident arrays) | 0.289 | 5.498 | 0.254 | 0.354 |
| xarray with CuPy | 0.771 | — | 0.297 | — |
| JAX (jit) | 0.259 | 34.843 | 0.447 | 0.084 |
| PyTorch (eager) | 0.488 | 13.200 | 0.041 | 0.035 |
| PyTorch (torch.compile) | 0.141 | 1.038 | 3.868 | 3.252 |
| xarray with NumPy | — | 66.843 | — | 0.068 |
| Numba (parallel) | — | 5.729 | — | 0.863 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 467.779 | 330.584 | 798.363 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 250.241 | 0.441 | 250.682 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 483.095 | 0.000 | 483.095 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 347.124 | 0.000 | 347.124 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.880 | 2.040 | 0.685 | 0.450 |
| Parakeet (resident arrays) | 0.201 | 0.177 | 0.335 | 0.205 |
| xarray with CuPy | 1.357 | — | 0.158 | — |
| JAX (jit) | 0.165 | 1.249 | 0.296 | 0.037 |
| PyTorch (eager) | 0.138 | 0.657 | 0.078 | 0.002 |
| PyTorch (torch.compile) | 0.059 | 0.853 | 1.224 | 0.809 |
| xarray with NumPy | — | 28.281 | — | 0.041 |
| Numba (parallel) | — | 0.021 | — | 0.567 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 379.247 | 295.979 | 675.225 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 185.074 | 146.158 | 331.232 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 445.111 | 0.000 | 445.111 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 203.855 | 0.000 | 203.855 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.535 | 3.448 | 0.499 | 0.277 |
| CuPy sparse | 1.128 | — | 0.902 | — |
| PyTorch (sparse CSR) | 0.325 | 0.560 | 0.079 | 0.024 |
| JAX (jit segment_sum) | 1.073 | 27.049 | 0.120 | 0.094 |
| SciPy sparse | — | 44.045 | — | 0.045 |
| Numba (parallel) | — | 0.330 | — | 1.114 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 325.576 | 167.105 | 492.681 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 270.372 | 0.000 | 270.372 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.496 | 1.431 | 0.566 | 0.323 |
| CuPy | 2.265 | — | 1.837 | — |
| Parakeet (Arrow batch to result) | 6.614 | 4.424 | 0.010 | 0.006 |
| PyTorch (eager) | 1.129 | 1.974 | 0.121 | 0.005 |
| JAX (jit) | 0.304 | 2.176 | 0.375 | 0.160 |
| NumPy | — | 4.501 | — | 0.008 |
| Numba (parallel) | — | 2.997 | — | 1.370 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 322.229 | 234.869 | 557.098 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 316.500 | 0.000 | 316.500 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 33.229 | 15.648 | 4.172 | 0.743 |
| CuPy | 1.915 | — | 0.919 | — |
| PyTorch (unique + bincount) | 2.360 | 3.349 | 0.142 | 0.009 |
| JAX (jit sort + segment_sum) | 1.651 | 7.663 | 0.153 | 0.090 |
| NumPy | — | 34.069 | — | 0.038 |
| Numba (parallel) | — | 0.244 | — | 2.086 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 735.724 | 224.072 | 959.795 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 608.949 | 0.000 | 608.949 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.290 | 1.332 | 2.196 | 0.747 |
| CuPy | 1.073 | — | 1.744 | — |
| PyTorch (eager) | 0.678 | 17.122 | 0.186 | 0.017 |
| JAX (jit) | 7.308 | 14.412 | 1.808 | 0.666 |
| NumPy | — | 63.231 | — | 0.062 |
| Numba (parallel) | — | 0.384 | — | 1.673 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,115.220 | 1,056.788 | 2,172.008 | 0 | 0 |
    | Parakeet | 32-core CPU | 640.330 | 0.000 | 640.330 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.379 | 1.105 | 0.774 | 0.691 |
| CuPy | 0.551 | — | 1.075 | — |
| PyTorch (autograd) | 1.082 | 1.096 | 0.108 | 0.005 |
| JAX (jit value_and_grad) | 0.144 | 0.486 | 0.258 | 0.072 |
| NumPy | — | 2.968 | — | 0.003 |
| Numba (parallel) | — | 0.059 | — | 1.371 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 442.353 | 325.163 | 767.516 | 0 | 0 |
    | Parakeet | 32-core CPU | 687.441 | 0.000 | 687.441 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.221 | 0.705 | 1.496 | 0.478 |
| CuPy | 0.327 | — | 0.336 | — |
| PyTorch (eager) | 0.251 | 0.534 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.076 | 11.996 | 3.978 | 3.224 |
| JAX (jit) | 0.102 | 0.451 | 0.090 | 0.044 |
| NumPy | — | 1.911 | — | 0.002 |
| Numba (parallel) | — | 0.038 | — | 0.632 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,368.991 | 121.077 | 1,490.068 | 3 | 0 |
    | Parakeet | 32-core CPU | 475.540 | 0.000 | 475.540 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.411 | 2.414 | 0.992 | 0.812 |
| CuPy | 0.957 | — | 0.002 | — |
| PyTorch (autograd) | 1.324 | 1.648 | 0.002 | 0.121 |
| JAX (jit value_and_grad) | 0.166 | 1.019 | 0.159 | 0.080 |
| NumPy | — | 5.448 | — | 0.006 |
| Numba (parallel) | — | 0.086 | — | 1.137 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 573.404 | 411.158 | 984.561 | 5 | 0 |
    | Parakeet | 32-core CPU | 808.383 | 0.000 | 808.383 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.224 | 0.638 | 1.107 | 0.253 |
| CuPy | 0.131 | — | 0.351 | — |
| PyTorch (eager) | 0.109 | 0.251 | 0.002 | 0.065 |
| PyTorch (torch.compile) | 0.111 | 0.073 | 0.719 | 0.710 |
| JAX (jit) | 0.132 | 0.134 | 0.416 | 0.035 |
| NumPy | — | 1.585 | — | 0.002 |
| Numba (parallel) | — | 23.969 | — | 2.619 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 325.682 | 691.862 | 1,017.544 | 0 | 0 |
    | Parakeet | 32-core CPU | 250.220 | 0.000 | 250.220 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.354 | 0.047 | 0.249 | 0.128 |
| RDKit bulk (CPU) | 0.140 | 0.092 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.319 | 0.302 | 0.034 | 0.002 |
| PyTorch (torch.compile) | 0.060 | 0.075 | 0.812 | 0.963 |
| JAX (jit popcount) | 0.125 | 0.044 | 0.071 | 0.067 |
| Numba (parallel) | — | 0.016 | — | 0.538 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 167.883 | 78.204 | 246.087 | 0 | 0 |
    | Parakeet | 32-core CPU | 126.963 | 0.000 | 126.963 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.083 | 30.285 | 0.050 | 0.033 |
| RDKit parse and bulk (CPU) | 30.212 | 19.320 | 0.031 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.1/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.247 | 2.008 | 0.592 | 0.402 |
| JAX ragged_dot | 1.075 | 31.854 | 7.117 | 0.083 |
| PyTorch (grouped matmul) | 1.891 | 2.215 | 0.032 | 0.013 |
| Numba (parallel) | — | 2.839 | — | 0.761 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 429.858 | 149.944 | 579.802 | 0 | 0 |
    | Parakeet | 32-core CPU | 281.142 | 0.000 | 281.142 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.215 | 0.310 | 0.371 | 0.158 |
| CuPy | 0.587 | — | 0.650 | — |
| PyTorch (eager) | 0.454 | 8.607 | 0.112 | 0.009 |
| PyTorch (torch.compile) | 0.331 | 5.732 | 3.384 | 3.331 |
| JAX (jit) | 0.343 | 4.713 | 0.128 | 0.060 |
| NumPy | — | 13.866 | — | 0.016 |
| Numba (parallel) | — | 0.126 | — | 0.585 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 300.763 | 66.323 | 367.086 | 0 | 0 |
    | Parakeet | 32-core CPU | 154.552 | 0.000 | 154.552 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.199 | 0.177 | 0.223 | 0.122 |
| CuPy | 0.395 | — | 0.213 | — |
| PyTorch (eager) | 0.287 | 5.254 | 0.014 | 0.005 |
| PyTorch (torch.compile) | 0.310 | 5.321 | 0.293 | 0.665 |
| JAX (jit) | 0.308 | 3.655 | 0.046 | 0.043 |
| NumPy | — | 5.888 | — | 0.007 |
| Numba (parallel) | — | 0.155 | — | 0.335 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 149.690 | 69.611 | 219.301 | 0 | 0 |
    | Parakeet | 32-core CPU | 120.063 | 0.000 | 120.063 | 0 | 0 |

<!-- end measurements -->
