# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.15 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.15) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 10.049 | 115.928 | 1.712 | 1.311 |
| Parakeet (comprehension) | 9.995 | 117.023 | 0.131 | 0.367 |
| Parakeet (par.* combinators) | 10.001 | 114.838 | 0.589 | 0.384 |
| Parakeet (par.map) | 10.005 | 115.589 | 0.127 | 0.370 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.473 | 331.081 | 0.193 | 0.404 |
| torch.compile | 5.129 | 201.186 | 9.135 | 14.931 |
| PyTorch (blocked GEMM) | 14.604 | 4,388.509 | 0.015 | 4.333 |
| torch.compile (broadcast) | 18.592 | — | 4.515 | — |
| JAX jit | 32.855 | — | 4.798 | — |
| JAX jit (blocked GEMM) | 8.320 | 167.469 | 2.212 | 0.338 |
| Faiss (IndexFlatL2) | 5.221 | 88.252 | 0.079 | 0.178 |
| PyKeOps | 13.737 | 329.423 | 0.143 | 7.454 |
| Numba (parallel) | — | 475.196 | — | 1.894 |
| SciPy (cKDTree) | — | 936.883 | — | 0.971 |
| scikit-learn (brute) | — | 1,658.012 | — | 1.692 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 363.012 | — | 1.294 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 1,214.078 | 458.412 | 1,672.490 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 113.744 | 1.651 | 115.395 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 121.363 | 452.533 | 573.896 | 0 | 0 |
    | Parakeet (par.map) | A100 | 110.227 | 1.626 | 111.853 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 1,046.484 | 0.000 | 1,046.484 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 251.004 | 0.000 | 251.004 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 267.788 | 0.000 | 267.788 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 250.868 | 0.000 | 250.868 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.498 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.654 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.671 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.720 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.169 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.786 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.473 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.798 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.376 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.131 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.864 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.976 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.396 | 50.145 | 0.868 | 1.328 |
| Parakeet (par.nn helpers) | 12.366 | 49.886 | 0.131 | 0.133 |
| Parakeet (comprehension) | 12.355 | 124.941 | 0.839 | 0.450 |
| Parakeet (par.* combinators) | 11.561 | 49.098 | 0.126 | 0.130 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.470 | 415.912 | 0.032 | 0.454 |
| torch.compile | 3.817 | 172.617 | 4.726 | 1.339 |
| PyTorch (blocked GEMM) | 13.066 | 2,876.878 | 0.024 | 2.903 |
| torch.compile (broadcast) | 9.878 | — | 5.357 | — |
| JAX jit | 20.343 | — | 1.635 | — |
| JAX jit (blocked GEMM) | 6.094 | 201.443 | 2.664 | 0.295 |
| PyKeOps | 11.159 | 281.923 | 0.118 | 5.872 |
| Numba (parallel) | — | 313.981 | — | 1.607 |
| SciPy (cdist) | — | 4,934.109 | — | 5.042 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 306.987 | — | 1.375 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 108.881 | 742.594 | 851.474 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 113.579 | 1.319 | 114.899 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 116.896 | 705.617 | 822.513 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 107.950 | 1.307 | 109.257 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 1,269.588 | 0.000 | 1,269.588 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 82.271 | 0.000 | 82.271 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 325.142 | 0.000 | 325.142 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 78.343 | 0.000 | 78.343 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.551 | 71.579 | 2.171 | 0.366 |
| Parakeet (par.nn helpers) | 5.463 | 71.430 | 0.148 | 0.168 |
| Parakeet (par.* combinators) | 5.432 | 72.801 | 2.224 | 0.410 |
| CuPy | 40.377 | — | 1.125 | — |
| PyTorch SDPA | 3.375 | 7,621.995 | 0.014 | 7.945 |
| torch.compile | 3.461 | 7,309.733 | 0.133 | 7.420 |
| JAX jit | 6.603 | — | 2.559 | — |
| JAX jit (causal SDPA) | 6.588 | 562.083 | 0.690 | 0.494 |
| Numba (parallel) | — | 800.549 | — | 2.047 |
| NumPy | — | 3,776.907 | — | 4.230 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 132.866 | 2,027.295 | 2,160.160 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 134.049 | 3.868 | 137.917 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 220.260 | 1,993.562 | 2,213.822 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 277.711 | 0.000 | 277.711 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 92.966 | 0.000 | 92.966 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 335.382 | 0.000 | 335.382 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 0.807 | 1.828 | 0.473 | 0.169 |
| Parakeet (comprehension) | 0.808 | 2.003 | 0.347 | 0.162 |
| Parakeet (NumPy broadcast) | 0.816 | 2.060 | 0.133 | 0.165 |
| Parakeet (for loop) | 0.913 | 1.925 | 0.241 | 0.164 |
| CuPy | 13.689 | — | 1.130 | — |
| PyTorch (scatter_add) | 10.656 | 37.339 | 0.069 | 0.037 |
| torch.compile | 5.374 | 36.891 | 0.813 | 0.937 |
| JAX jit | 6.849 | — | 0.497 | — |
| JAX jit (segment sum) | 8.660 | 37.772 | 0.502 | 0.091 |
| Numba (parallel) | — | 17.987 | — | 1.349 |
| Numba (serial) | — | 20.191 | — | 0.320 |
| NumPy | — | 58.360 | — | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 131.060 | 335.287 | 466.348 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 123.533 | 217.696 | 341.230 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 125.483 | 1.522 | 127.004 | 4 | 0 |
    | Parakeet (for loop) | A100 | 124.043 | 110.237 | 234.280 | 2 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 165.515 | 0.000 | 165.515 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 158.619 | 0.000 | 158.619 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 161.680 | 0.000 | 161.680 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 160.616 | 0.000 | 160.616 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 633.341 | 42.939 | 3.451 | 0.823 |
| Parakeet (BFS->DFS) | 634.376 | 46.611 | 2.720 | 0.918 |
| XGBoost (CUDA hist, 1 tree) | 8.441 | — | 0.057 | — |
| CatBoost (CUDA, 1 tree) | 1,215.033 | — | 0.354 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 189.029 | — | 1.476 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 199.809 | — | 0.975 |
| CatBoost (CPU, 1 tree) | — | 139.485 | — | 0.207 |
| scikit-learn (HistGB) | — | 388.092 | — | 0.429 |
| LightGBM (1 tree) | — | 10.096 | — | 0.888 |
| XGBoost (hist, 1 tree) | — | 4.180 | — | 0.385 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 1,992.855 | 205.649 | 2,198.503 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,343.436 | 358.431 | 1,701.867 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 1,275.584 | 0.000 | 1,275.584 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 677.795 | 0.000 | 677.795 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 779.367 | 0.000 | 779.367 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 866.116 | 0.000 | 866.116 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 358.436 | 17.913 | 0.421 | 0.022 |
| Parakeet (BFS->DFS) | 356.994 | 21.305 | 0.376 | 0.025 |
| XGBoost (CUDA hist, 1 tree) | 8.502 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,210.002 | — | 0.286 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 96.368 | — | 0.097 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 105.330 | — | 0.102 |
| CatBoost (CPU, 1 tree) | — | 138.254 | — | 0.151 |
| scikit-learn (HistGB) | — | 381.836 | — | 0.386 |
| LightGBM (1 tree) | — | 25.863 | — | 0.139 |
| XGBoost (hist, 1 tree) | — | 3.272 | — | 0.036 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.581 | 134.846 | 2.711 | 0.339 |
| Parakeet (par.nn helpers) | 13.529 | 133.602 | 0.115 | 0.206 |
| Parakeet (par.* combinators) | 12.126 | 134.629 | 0.541 | 0.369 |
| CuPy | 19.328 | — | 0.936 | — |
| PyTorch (cross_entropy) | 6.022 | 214.525 | 0.008 | 0.230 |
| torch.compile | 3.241 | 151.880 | 2.092 | 1.281 |
| JAX jit | 4.421 | — | 2.300 | — |
| JAX jit (blocked logsumexp) | 7.619 | 134.906 | 1.697 | 0.211 |
| Numba (parallel) | — | 870.697 | — | 1.529 |
| NumPy | — | 902.414 | — | 0.906 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,294.346 | 396.458 | 2,690.804 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 96.656 | 1.104 | 97.760 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 127.810 | 396.510 | 524.321 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 199.894 | 0.000 | 199.894 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 69.348 | 0.000 | 69.348 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 220.388 | 0.000 | 220.388 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.628 | 14.070 | 0.536 | 0.024 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.258 | 15.748 | 7.597 | 2.912 | 7.2e-08 | 9.6e-08 | 108 |
| Parakeet par.nn.Module FP32 | 2.827 | 8.580 | 4.568 | 2.128 | 5.8e-08 | 7.6e-08 | 139 |
| Parakeet NumPy functional TF32 | 2.594 | Not run on this backend | 4.571 | — | 7.6e-05 | — | 108 |
| Parakeet par.nn.Module TF32 | 2.866 | Not run on this backend | 4.780 | — | 7.7e-05 | — | 139 |
| torch.compile FP32 | 4.384 | 8.925 | 17.119 | 20.089 | 4.1e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.389 | — | 6.254 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 4.529 | — | 10.623 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.355 | 15.438 | 59.855 | 0.582 | 1e-07 | 1e-07 | — |
| JAX jit TF32 | 1.918 | — | 18.598 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,533.837 | 2,704.910 | 7,238.747 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 3,169.943 | 1,215.926 | 4,385.869 | 14 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,060.693 | 2,305.943 | 4,366.636 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,345.415 | 2,253.940 | 4,599.355 | 16 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,857.931 | 0.000 | 2,857.931 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,082.399 | 0.000 | 2,082.399 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 22.179 | 63.956 | 0.036 | 0.101 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.552 | 68.047 | 5.470 | 2.715 | 1.5e-07 | 1.7e-07 | 186 |
| Parakeet par.nn.Module FP32 | 12.024 | 56.158 | 4.593 | 2.861 | 1.5e-07 | 1.9e-07 | 211 |
| Parakeet NumPy functional TF32 | 5.607 | Not run on this backend | 5.932 | — | 7.8e-05 | — | 194 |
| Parakeet par.nn.Module TF32 | 5.858 | Not run on this backend | 3.986 | — | 7.8e-05 | — | 219 |
| torch.compile FP32 | 8.566 | 47.506 | 13.906 | 7.998 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.365 | — | 10.199 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.612 | — | 10.575 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.898 | 116.740 | 89.001 | 0.814 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.869 | — | 27.464 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 3,955.811 | 1,166.272 | 5,122.084 | 28 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,002.435 | 276.934 | 4,279.369 | 35 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,241.800 | 2,370.676 | 5,612.477 | 30 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,230.165 | 453.453 | 3,683.619 | 40 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,605.504 | 0.000 | 2,605.504 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,741.257 | 0.000 | 2,741.257 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.554 | 408.462 | 0.070 | 0.522 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.434 | 296.700 | 5.696 | 3.484 | 1.8e-07 | 1.5e-07 | 274 |
| Parakeet par.nn.Module FP32 | 46.997 | 299.454 | 5.606 | 3.512 | 1.9e-07 | 1.5e-07 | 303 |
| Parakeet NumPy functional TF32 | 16.054 | Not run on this backend | 5.332 | — | 8.2e-05 (4 outlier leaves) | — | 268 |
| Parakeet par.nn.Module TF32 | 19.893 | Not run on this backend | 5.312 | — | 8.2e-05 (6 outlier leaves) | — | 297 |
| torch.compile FP32 | 45.848 | 253.072 | 16.842 | 10.311 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.958 | — | 16.968 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.153 | — | 12.515 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.734 | 500.735 | 80.840 | 1.425 | 2e-07 | 1.5e-07 | — |
| JAX jit TF32 | 20.361 | — | 29.899 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,000.231 | 72.746 | 5,072.978 | 35 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 5,040.933 | 73.058 | 5,113.991 | 38 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,116.192 | 725.175 | 4,841.367 | 38 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,139.680 | 726.416 | 4,866.096 | 42 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,111.342 | 0.000 | 3,111.342 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 3,114.198 | 0.000 | 3,114.198 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.15/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.143 | 69.131 | 1.306 | 1.825 |
| Parakeet (2D comprehension) | 5.262 | 71.685 | 0.356 | 0.537 |
| PyTorch (CUDA eager) | 98.952 | — | 0.151 | — |
| PyTorch (CUDA torch.compile) | 28.537 | — | 3.839 | — |
| JAX (CUDA jit) | 13.261 | — | 12.016 | — |
| Numba (parallel) | — | 302.507 | — | 1.177 |
| PyTorch (shifted stencil) | — | 4,107.499 | — | 3.866 |
| PyTorch (torch.compile) | — | 1,238.343 | — | 15.709 |
| JAX (jit shifted stencil) | — | 896.257 | — | 1.253 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 1,123.076 | 164.349 | 1,287.425 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 184.473 | 162.869 | 347.342 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,742.812 | 0.000 | 1,742.812 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 466.716 | 0.000 | 466.716 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 3.435 | 16.693 | 2.097 | 0.460 |
| Parakeet (online parfor, O(N) mem) | 50.698 | 88.379 | 0.868 | 0.577 |
| PyTorch (CUDA eager) | 16.507 | — | 0.226 | — |
| PyTorch (CUDA torch.compile) | 3.420 | — | 0.698 | — |
| JAX (CUDA jit) | 5.175 | — | 0.442 | — |
| Numba (parallel online) | — | 301.282 | — | 1.627 |
| PyTorch (cdist + logsumexp) | — | 143.896 | — | 0.145 |
| PyTorch (torch.compile) | — | 54.593 | — | 1.064 |
| JAX (jit + logsumexp) | — | 76.074 | — | 0.198 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,379.494 | 698.948 | 2,078.442 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 532.949 | 278.390 | 811.339 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 441.478 | 0.000 | 441.478 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 488.357 | 0.000 | 488.357 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.221 | 61.624 | 0.191 | 0.208 |
| Parakeet (NumPy vectorized) | 6.671 | 61.201 | 0.338 | 0.302 |
| PyTorch (CUDA eager) | 448.689 | — | 0.467 | — |
| PyTorch (CUDA torch.compile) | 20.794 | — | 1.258 | — |
| JAX (CUDA jit) | 10.904 | — | 0.248 | — |
| Numba (parallel) | — | 363.879 | — | 0.806 |
| PyTorch (vectorized RK4) | — | 4,366.396 | — | 4.426 |
| PyTorch (torch.compile) | — | 69.704 | — | 1.568 |
| JAX (jit + fori_loop) | — | 436.901 | — | 0.538 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 92.432 | 89.874 | 182.307 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 166.633 | 159.740 | 326.374 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 144.563 | 0.000 | 144.563 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 238.345 | 0.000 | 238.345 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.957 | 31.810 | 0.632 | 0.275 |
| Parakeet (par.value_and_grad) | 31.785 | 32.501 | 0.576 | 1.091 |
| Parakeet (closed-form grad) | 27.371 | 31.439 | 0.415 | 0.298 |
| PyTorch (CUDA autograd) | 38.500 | — | 0.099 | — |
| PyTorch (CUDA torch.compile) | 13.128 | — | 3.425 | — |
| JAX (CUDA jit + value_and_grad) | 8.446 | — | 1.048 | — |
| NumPy (vectorized GD) | — | 177.007 | — | 0.230 |
| Numba (parallel) | — | 35.022 | — | 1.050 |
| PyTorch (autograd GD) | — | 91.578 | — | 0.096 |
| PyTorch (torch.compile) | — | 59.361 | — | 1.521 |
| JAX (jit + value_and_grad) | — | 346.955 | — | 0.435 |
| scikit-learn (L-BFGS solver) | — | 96.054 | — | 0.106 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 224.070 | 383.528 | 607.598 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 246.723 | 288.537 | 535.260 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 197.576 | 181.967 | 379.543 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 241.590 | 0.000 | 241.590 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 1,056.972 | 0.000 | 1,056.972 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 264.785 | 0.000 | 264.785 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.791 | 8.084 | 0.331 | 1.124 |
| Parakeet (comprehension) | 4.070 | 7.183 | 0.306 | 0.234 |
| JAX (sorted segment sum) | 7.873 | — | 0.207 | — |
| CuPy (CSR SpMV) | 6.427 | — | 9.795 | — |
| PyTorch (CUDA sparse CSR mm) | 3.306 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 7.224 | — | 0.201 |
| SciPy (scipy.sparse CSR) | — | 53.831 | — | 0.057 |
| Numba (parallel) | — | 4.737 | — | 1.215 |
| PyTorch (sparse CSR mm) | — | 9.757 | — | 0.037 |
| JAX (jit segment_sum) | — | 85.916 | — | 0.153 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 206.328 | 110.599 | 316.927 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 196.201 | 97.327 | 293.528 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 983.653 | 0.000 | 983.653 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 225.266 | 0.000 | 225.266 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 191.902 | 0.000 | 191.902 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.654 | 2.119 | 0.400 | 0.165 |
| JAX (batched anti-diagonals) | 4.662 | 64.294 | 0.137 | 0.136 |
| PyTorch (CUDA anti-diagonals) | 82.293 | — | 0.107 | — |
| PyTorch (CUDA torch.compile) | 10.344 | — | 1.825 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.475 | — | 0.190 |
| Numba (parallel) | — | 1.686 | — | 1.002 |
| NumPy (anti-diagonal batched) | — | 529.128 | — | 0.522 |
| PyTorch (anti-diagonal batched) | — | 118.783 | — | 0.121 |
| PyTorch (torch.compile) | — | 12.405 | — | 2.447 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 189.808 | 203.837 | 393.646 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 161.230 | 0.000 | 161.230 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 134.728 | 0.000 | 134.728 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.188 | 0.469 | 0.477 | 0.199 |
| JAX (jit + lax.scan) | 3.643 | 26.224 | 0.325 | 0.108 |
| PyTorch (CUDA batched vectorized) | 15.887 | — | 0.017 | — |
| PyTorch (CUDA torch.compile) | 16.991 | — | 1.324 | — |
| NumPy (batched vectorized) | — | 465.990 | — | 0.485 |
| Numba (parallel) | — | 1.552 | — | 1.054 |
| PyTorch (batched vectorized) | — | 36.533 | — | 0.035 |
| PyTorch (torch.compile) | — | 22.238 | — | 0.818 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 197.464 | 272.537 | 470.002 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 196.682 | 0.000 | 196.682 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.943 | 45.264 | 2.080 | 1.656 |
| Parakeet (comprehension) | 0.934 | 50.999 | 0.178 | 0.166 |
| Parakeet (par.map) | 0.936 | 45.919 | 0.183 | 0.156 |
| PyTorch (eager) | 7.532 | 557.952 | 0.080 | 0.600 |
| PyTorch (torch.compile) | 0.979 | 21.814 | 3.587 | 2.152 |
| JAX (jit) | 1.160 | 45.338 | 0.233 | 0.108 |
| Parakeet (loop, 1T) | Not run on this backend | 46.643 | — | 0.157 |
| NumPy (broadcast) | — | 1,786.735 | — | 1.839 |
| Numba (parallel) | — | 49.086 | — | 0.833 |
| Numba (1T) | — | 903.730 | — | 1.100 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,963.571 | 103.875 | 2,067.446 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 77.780 | 95.656 | 173.437 | 0 | 0 |
    | Parakeet (par.map) | A100 | 80.544 | 97.807 | 178.351 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,497.717 | 0.000 | 1,497.717 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 120.781 | 0.000 | 120.781 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 116.072 | 0.000 | 116.072 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 116.458 | 0.000 | 116.458 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.254 | 54.280 | 0.165 | 0.056 |
| Parakeet (comprehension) | 1.399 | 54.332 | 0.210 | 0.139 |
| PyTorch (eager) | 345.158 | 14,425.440 | 0.379 | 14.477 |
| PyTorch (torch.compile) | 59.037 | 3,632.576 | 0.743 | 4.450 |
| JAX (jit) | 61.949 | 1,608.484 | 0.164 | 1.624 |
| Parakeet (loop, 1T) | Not run on this backend | 1,707.223 | — | 1.796 |
| NumPy (vectorized) | — | 29,348.485 | — | 29.554 |
| Numba (parallel) | — | 127.987 | — | 0.855 |
| Numba (1T) | — | 1,657.032 | — | 1.821 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 74.640 | 85.600 | 160.240 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 123.011 | 82.826 | 205.837 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 82.182 | 0.000 | 82.182 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 67.186 | 0.000 | 67.186 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.369 | 2.202 | 0.335 | 0.003 |
| Parakeet (NumPy) | 0.383 | 4.986 | 0.327 | 0.125 |
| Parakeet (comprehension) | 0.428 | 4.983 | 0.331 | 0.136 |
| PyTorch (eager) | 16.909 | 2,259.012 | 0.032 | 2.290 |
| PyTorch (torch.compile) | 2.144 | 41.544 | 7.339 | 3.738 |
| JAX (jit) | 2.069 | 4,040.126 | 0.225 | 4.087 |
| Parakeet (loop, 1T) | Not run on this backend | 163.930 | — | 0.332 |
| NumPy (broadcast) | — | 7,592.319 | — | 7.599 |
| Numba (parallel) | — | 15.700 | — | 0.443 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 112.689 | 217.782 | 330.471 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 110.415 | 212.572 | 322.987 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 131.544 | 194.685 | 326.228 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 117.225 | 0.000 | 117.225 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 129.352 | 0.000 | 129.352 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 169.553 | 0.000 | 169.553 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.956 | 2.602 | 0.344 | 0.196 |
| Parakeet (par.parfor) | 2.115 | 2.638 | 0.295 | 0.183 |
| Parakeet (comprehension) | 2.159 | 2.471 | 0.312 | 0.183 |
| PyTorch (eager) | 8.249 | 249.333 | 0.008 | 0.252 |
| PyTorch (torch.compile) | 1.664 | 4.816 | 0.717 | 0.757 |
| JAX (jit) | 8.945 | 315.369 | 0.097 | 0.368 |
| Parakeet (loop, 1T) | Not run on this backend | 66.631 | — | 0.238 |
| NumPy (slicing) | — | 500.886 | — | 0.510 |
| Numba (parallel) | — | 5.280 | — | 0.423 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 143.290 | 193.144 | 336.435 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 135.414 | 153.468 | 288.882 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 146.772 | 158.841 | 305.613 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 190.825 | 0.000 | 190.825 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 177.718 | 0.000 | 177.718 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 179.393 | 0.000 | 179.393 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 165.859 | 0.000 | 165.859 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.170 | 15.173 | 0.279 | 0.007 |
| Parakeet (SciPy lfilter) | 63.532 | 17.025 | 0.366 | 0.121 |
| PyTorch (parallel scan) | 2.103 | 44.442 | 0.081 | 0.037 |
| PyTorch (torch.compile) | 1.496 | 20.473 | 1.592 | 1.475 |
| JAX (associative_scan) | 3.828 | 88.169 | 2.139 | 0.616 |
| Parakeet (1T) | Not run on this backend | 169.196 | — | 0.274 |
| SciPy (lfilter) | — | 220.255 | — | 0.221 |
| Numba (1T) | — | 152.434 | — | 0.264 |
| Numba (parallel) | — | 102.071 | — | 0.987 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 72.506 | 200.760 | 273.265 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 87.293 | 198.759 | 286.052 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 110.679 | 0.000 | 110.679 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 105.252 | 0.000 | 105.252 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.919 | 26.552 | 0.609 | 0.278 |
| Parakeet (comprehension) | 2.899 | 26.177 | 0.726 | 0.268 |
| PyTorch (cdist + scatter) | 4.907 | 174.351 | 0.028 | 0.185 |
| PyTorch (torch.compile) | 2.070 | 132.069 | 1.941 | 1.714 |
| JAX (jit) | 4.978 | 44.914 | 0.595 | 0.087 |
| Parakeet (loop, 1T) | Not run on this backend | 412.074 | — | 0.568 |
| NumPy (matmul + add.at) | — | 696.867 | — | 0.697 |
| Numba (parallel) | — | 49.218 | — | 2.276 |
| scikit-learn (KMeans, 1 iter) | — | 152.417 | — | 0.167 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 271.605 | 327.904 | 599.509 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 264.799 | 451.435 | 716.234 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 249.922 | 0.000 | 249.922 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 240.774 | 0.000 | 240.774 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 153.964 | 0.000 | 153.964 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.15/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.771 | 0.368 | 0.444 | 0.234 |
| Parakeet (Biotite sequences to score) | 14.327 | 2.530 | 0.560 | 0.334 |
| CuPy RawKernel (Gotoh affine DP) | 6.386 | — | 0.113 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.846 | — | 0.540 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.684 | — | 0.535 |
| Biopython (C PairwiseAligner) | — | 13.165 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.335 | — | 0.023 |
| parasail (C SIMD) | — | 9.569 | — | 0.010 |
| Numba (parallel) | — | 0.340 | — | 1.016 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 243.307 | 185.224 | 428.530 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 350.629 | 188.619 | 539.248 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 231.877 | 0.000 | 231.877 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 537.581 | 0.000 | 537.581 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 516.427 | 0.000 | 516.427 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 329.455 | 0.000 | 329.455 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.579 | 0.235 | 0.520 | 0.996 |
| Parakeet (list[str] to result) | 2.263 | 0.625 | 0.474 | 0.175 |
| Parakeet (pandas Arrow strings to result) | 2.236 | 0.556 | 0.256 | 0.174 |
| CuPy RawKernel (Myers 64-bit) | 0.260 | — | 0.163 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.671 | — | 0.138 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.343 | — | 0.200 |
| edlib (C++ Myers) | — | 6.221 | — | 0.010 |
| rapidfuzz (C++ SIMD) | — | 4.790 | — | 0.005 |
| Numba (parallel) | — | 0.140 | — | 1.578 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 320.146 | 186.537 | 506.683 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 257.847 | 207.605 | 465.452 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 245.028 | 1.367 | 246.395 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 875.135 | 0.000 | 875.135 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 132.363 | 0.000 | 132.363 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 194.819 | 0.000 | 194.819 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 172.955 | 0.000 | 172.955 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 171.217 | 0.000 | 171.217 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.221 | 0.637 | 0.760 | 0.868 |
| PyTorch (float32) | 0.889 | 8.150 | 0.140 | 0.009 |
| PyTorch (torch.compile float32) | 0.819 | 4.282 | 3.100 | 2.044 |
| JAX (jit float32) | 0.432 | 11.041 | 1.693 | 0.074 |
| Parakeet (tiled, 1T) | Not run on this backend | 13.331 | — | 0.303 |
| Parakeet (naive loop, 1T) | Not run on this backend | 26.829 | — | 0.118 |
| RDKit (C++ BulkTanimoto) | — | 283.855 | — | 0.291 |
| Numba (parallel) | — | 1.123 | — | 0.683 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 145.825 | 608.213 | 754.038 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 865.590 | 0.000 | 865.590 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 287.179 | 0.000 | 287.179 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 93.215 | 0.000 | 93.215 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.602 | 0.346 | 3.109 | 1.686 |
| Parakeet (comprehension) | 0.740 | 0.331 | 3.339 | 0.675 |
| Parakeet (Biotite atoms to result) | 2.546 | 1.132 | 3.196 | 0.635 |
| PyTorch (batched SVD) | 2.413 | 8.139 | 0.901 | 0.011 |
| JAX (jit batched SVD) | 1.435 | 3.438 | 0.865 | 0.134 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.795 | — | 1.342 |
| NumPy (batched SVD) | — | 26.264 | — | 0.028 |
| Biotite (batched f32) | — | 24.136 | — | 0.025 |
| Numba (parallel) | — | 0.582 | — | 3.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 366.138 | 2,733.054 | 3,099.191 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 383.740 | 2,945.405 | 3,329.145 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 422.453 | 2,755.763 | 3,178.217 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 1,684.450 | 0.000 | 1,684.450 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 673.127 | 0.000 | 673.127 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,327.795 | 0.000 | 1,327.795 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 629.831 | 0.000 | 629.831 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.428 | 4.536 | 0.329 | 0.147 |
| PyTorch (scatter_add) | 0.293 | 20.534 | 0.006 | 0.017 |
| JAX (jit scatter) | 0.426 | 25.715 | 0.069 | 0.062 |
| Parakeet (scatter, 1T) | Not run on this backend | 38.853 | — | 0.144 |
| Parakeet (naive loop, 1T) | Not run on this backend | 25.203 | — | 0.129 |
| NumPy (6× bincount) | — | 51.705 | — | 0.054 |
| Numba (1T) | — | 20.790 | — | 0.224 |
| Numba (parallel) | — | 13.029 | — | 2.146 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 125.306 | 197.702 | 323.008 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 138.395 | 0.000 | 138.395 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 102.686 | 0.000 | 102.686 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 100.457 | 0.000 | 100.457 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.159 | 0.396 | 0.402 | 0.165 |
| Parakeet (par.parfor) | 0.152 | 0.732 | 0.275 | 0.145 |
| Parakeet (NumPy) | 0.321 | 0.709 | 0.955 | 0.673 |
| Parakeet (Biotite atoms to result) | 2.761 | 1.679 | 1.447 | 0.940 |
| PyTorch (vectorized) | 0.491 | 201.172 | 0.007 | 0.188 |
| PyTorch (torch.compile) | 0.124 | 0.518 | 1.936 | 1.600 |
| JAX (jit) | 0.290 | 2.526 | 0.410 | 0.094 |
| Parakeet (loop, 1T) | Not run on this backend | 11.116 | — | 0.179 |
| NumPy (broadcast) | — | 38.468 | — | 0.047 |
| Biotite (dihedral) | — | 39.337 | — | 0.041 |
| Numba (parallel) | — | 0.402 | — | 1.190 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 235.589 | 159.734 | 395.323 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 145.477 | 123.938 | 269.415 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 574.906 | 367.517 | 942.423 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 904.660 | 521.295 | 1,425.956 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 142.237 | 0.000 | 142.237 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 162.314 | 0.000 | 162.314 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 670.436 | 0.000 | 670.436 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 166.001 | 0.000 | 166.001 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 934.822 | 0.000 | 934.822 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.993 | 0.711 | 0.405 | 0.102 |
| Parakeet (filter_pairs) | 1.890 | 1.677 | 0.392 | 0.092 |
| Parakeet (Biotite atoms to result) | 4.059 | 2.291 | 0.312 | 0.115 |
| PyTorch (cdist + nonzero) | 1.082 | 100.728 | 0.045 | 0.095 |
| JAX (jit pairwise + nonzero) | 6.929 | 201.311 | 1.259 | 0.556 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.405 | — | 0.336 |
| Parakeet (loop, 1T) | Not run on this backend | 18.396 | — | 0.206 |
| SciPy (cKDTree.query_pairs) | — | 5.379 | — | 0.006 |
| Biotite (CellList) | — | 6.808 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 24.001 | — | 1.008 |
| SciPy (cdist full matrix) | — | 109.022 | — | 0.111 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 123.808 | 275.588 | 399.396 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 132.622 | 252.836 | 385.458 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 140.794 | 161.191 | 301.985 | 2 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 333.856 | 0.000 | 333.856 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 99.775 | 0.000 | 99.775 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 89.043 | 0.000 | 89.043 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 186.018 | 0.000 | 186.018 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 110.014 | 0.000 | 110.014 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 2.070 | 4.724 | 1.234 | 0.133 |
| Parakeet (FASTQ text pairs to result) | 8.454 | 8.711 | 0.314 | 0.132 |
| CuPy RawKernel (rolling 21-mer) | 0.671 | — | 1.225 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 4.183 | — | 0.152 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 58.578 | — | 0.278 |
| Numba (parallel rolling) | — | 113.479 | — | 3.297 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 545.601 | 680.818 | 1,226.420 | 1 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 168.873 | 129.968 | 298.841 | 3 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 125.657 | 0.000 | 125.657 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 144.079 | 0.000 | 144.079 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 217.047 | 0.000 | 217.047 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 120.463 | 0.000 | 120.463 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.448 | 0.555 | 0.778 | 0.322 |
| Parakeet (list[str] to result) | 8.449 | 1.874 | 0.221 | 0.153 |
| CuPy RawKernel (unitig scoring) | 3.346 | — | 0.226 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.697 | — | 0.354 |
| Numba (same unitig scoring, parallel) | — | 0.577 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 416.379 | 341.624 | 758.002 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 84.162 | 123.013 | 207.175 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 316.940 | 0.000 | 316.940 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 339.696 | 0.000 | 339.696 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 148.240 | 0.000 | 148.240 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 9.626 | 3.488 | 0.881 | 0.383 |
| Parakeet (list[str] to abundance) | 28.561 | 15.422 | 0.803 | 0.455 |
| CuPy RawKernel (rolling EC + EM) | 5.157 | — | 1.154 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 22.571 | — | 0.373 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 73.705 | — | 0.481 |
| Numba (parallel EC + EM) | — | 10.894 | — | 3.844 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 555.022 | 299.654 | 854.676 | 0 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 594.562 | 158.365 | 752.928 | 10 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 376.311 | 0.000 | 376.311 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 348.578 | 0.000 | 348.578 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 400.201 | 0.000 | 400.201 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 431.861 | 0.000 | 431.861 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.613 | 1.144 | 2.917 | 0.722 |
| CuPy RawKernel (partition + assemble + translate) | 9.722 | — | 0.429 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.182 | — | 1.865 |
| Parakeet (1T) | Not run on this backend | 24.213 | — | 0.027 |
| Numba (parallel, 32T) | — | 41.978 | — | 9.761 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,897.956 | — | 1.888 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,936.340 | 573.885 | 2,510.225 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,734.866 | 0.000 | 1,734.866 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 715.951 | 0.000 | 715.951 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 0.460 | 2.009 | 0.442 | 0.936 |
| Parakeet (pandas, dense keys) | 0.659 | 1.835 | 0.406 | 0.301 |
| Parakeet (SeriesGroupBy .agg) | 0.664 | 1.847 | 0.146 | 0.186 |
| Parakeet (pandas, dynamic keys) | 2.288 | 3.491 | 0.694 | 0.348 |
| Parakeet (direct pd.DataFrame) | 21.654 | 4.173 | 0.334 | 0.246 |
| cuDF (GPU) | 11.764 | — | 0.125 | — |
| pandas (eager) | — | 141.971 | — | 0.149 |
| Polars | — | 18.847 | — | 0.039 |
| DuckDB | — | 6.287 | — | 0.011 |
| Numba (parallel) | — | 18.991 | — | 1.865 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 171.262 | 251.326 | 422.588 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 143.573 | 254.813 | 398.386 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 137.766 | 1.389 | 139.155 | 6 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 298.988 | 378.806 | 677.794 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 294.536 | 4.655 | 299.191 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 813.508 | 0.000 | 813.508 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 296.212 | 0.000 | 296.212 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 180.694 | 0.000 | 180.694 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 340.713 | 0.000 | 340.713 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 238.389 | 0.000 | 238.389 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.580 | 6.164 | 1.581 | 1.473 |
| Parakeet (direct pd.DataFrame) | 30.345 | 6.961 | 1.205 | 0.798 |
| cuDF (GPU) | 7.808 | — | 0.017 | — |
| pandas (eager) | — | 197.369 | — | 0.201 |
| Polars | — | 21.884 | — | 0.022 |
| DuckDB | — | 6.897 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,131.336 | 421.230 | 1,552.566 | 13 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,143.754 | 6.443 | 1,150.197 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,455.546 | 0.000 | 1,455.546 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 783.778 | 0.000 | 783.778 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.530 | 3.532 | 0.679 | 0.289 |
| Parakeet (direct pd.DataFrame) | 12.906 | 4.573 | 0.426 | 0.264 |
| cuDF (GPU) | 18.149 | — | 0.054 | — |
| pandas (eager) | — | 58.521 | — | 0.068 |
| Polars | — | 20.401 | — | 0.044 |
| DuckDB | — | 4.784 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 390.312 | 266.679 | 656.991 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 392.400 | 4.249 | 396.649 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 280.967 | 0.000 | 280.967 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 255.156 | 0.000 | 255.156 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.333 | 3.849 | 0.184 | 0.125 |
| Parakeet (direct pd.DataFrame) | 22.607 | 4.724 | 0.145 | 0.122 |
| pandas (eager) | — | 39.755 | — | 0.047 |
| Polars | — | 20.543 | — | 0.025 |
| DuckDB | — | 33.242 | — | 0.062 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 95.521 | 82.144 | 177.665 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 95.701 | 0.462 | 96.162 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 116.932 | 0.000 | 116.932 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 114.467 | 0.000 | 114.467 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.928 | 4.014 | 1.063 | 0.514 |
| Parakeet (direct pd.Series) | 34.900 | 4.253 | 0.564 | 0.500 |
| cuDF (GPU) | 10.100 | — | 0.076 | — |
| pandas (eager) | — | 200.750 | — | 0.201 |
| Polars | — | 103.109 | — | 0.135 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 693.770 | 356.903 | 1,050.673 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 445.841 | 4.163 | 450.004 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 505.898 | 0.000 | 505.898 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 491.421 | 0.000 | 491.421 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.077 | 9.508 | 0.910 | 0.484 |
| Parakeet (direct pd.Series) | 43.667 | 9.242 | 0.605 | 0.475 |
| cuDF (GPU) | 18.102 | — | 4.442 | — |
| pandas (eager) | — | 336.968 | — | 0.334 |
| Polars | — | 68.582 | — | 0.077 |
| Numba (1T) | — | 79.191 | — | 0.258 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 449.998 | 439.366 | 889.364 | 5 | 0 |
    | Parakeet (direct pd.Series) | A100 | 451.903 | 5.043 | 456.946 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 466.338 | 0.000 | 466.338 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 458.708 | 0.000 | 458.708 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.422 | 1.129 | 0.235 | 0.099 |
| Parakeet (direct pd.Series Arrow) | 10.509 | 1.377 | 0.132 | 0.095 |
| cuDF (GPU) | 2.417 | — | 0.008 | — |
| pandas (eager, object str) | — | 87.641 | — | 0.092 |
| pandas (eager, pyarrow str) | — | 90.168 | — | 0.098 |
| Polars | — | 102.598 | — | 0.114 |
| PyArrow (compute) | — | 83.223 | — | 0.086 |
| DuckDB | — | 80.821 | — | 0.081 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 113.782 | 115.833 | 229.615 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 114.253 | 0.713 | 114.966 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 95.544 | 0.000 | 95.544 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 90.185 | 0.000 | 90.185 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.725 | 7.461 | 0.512 | 0.149 |
| Parakeet (direct pd.Series Float64) | 20.195 | 11.572 | 0.209 | 0.125 |
| cuDF (GPU) | 8.628 | — | 0.020 | — |
| pandas (eager) | — | 300.464 | — | 0.313 |
| Polars | — | 63.230 | — | 0.084 |
| DuckDB | — | 108.912 | — | 0.135 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 161.473 | 340.585 | 502.057 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 162.983 | 2.225 | 165.208 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 137.421 | 0.000 | 137.421 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 110.797 | 0.000 | 110.797 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.592 | 7.313 | 0.338 | 0.285 |
| Parakeet (direct pd.DataFrame) | 18.439 | 7.812 | 0.200 | 0.136 |
| cuDF (GPU) | 11.894 | — | 0.608 | — |
| pandas (eager) | — | 223.850 | — | 0.224 |
| Polars | — | 268.398 | — | 0.282 |
| DuckDB | — | 10.232 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 173.159 | 156.543 | 329.702 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 173.288 | 0.781 | 174.069 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 274.087 | 0.000 | 274.087 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 126.133 | 0.000 | 126.133 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.219 | 0.493 | 0.174 | 0.113 |
| PyTorch (eager) | 0.755 | 26.428 | 0.048 | 0.073 |
| PyTorch (torch.compile) | 0.142 | 8.984 | 3.478 | 2.009 |
| JAX (jit) | 0.282 | 1.747 | 0.267 | 0.037 |
| Python class + NumPy (eager) | — | 80.518 | — | 0.078 |
| Numba (parallel) | — | 5.988 | — | 0.370 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 75.488 | 95.163 | 170.651 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 109.899 | 0.000 | 109.899 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.379 | 1.930 | 0.155 | 0.082 |
| Parakeet (Alphabet LUT) | 0.410 | 0.899 | 0.149 | 0.118 |
| Parakeet (loop) | 0.187 | 0.333 | 0.165 | 0.104 |
| PyTorch (eager) | 0.987 | 43.241 | 0.059 | 0.044 |
| PyTorch (torch.compile) | 0.187 | 8.947 | 0.426 | 0.731 |
| JAX (jit) | 0.172 | 48.458 | 0.159 | 0.061 |
| NumPy (broadcast) | — | 56.202 | — | 0.055 |
| Numba (parallel) | — | 0.183 | — | 0.342 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 69.379 | 81.912 | 151.291 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 69.731 | 75.922 | 145.653 | 0 | 0 |
    | Parakeet (loop) | A100 | 73.803 | 88.794 | 162.597 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 78.586 | 0.000 | 78.586 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 115.747 | 0.000 | 115.747 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 102.443 | 0.000 | 102.443 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.385 | 0.976 | 1.538 | 0.774 |
| Parakeet (native pandas inputs) | 4.774 | 1.145 | 0.006 | 0.001 |
| cuDF (GPU) | 24.895 | — | 0.027 | — |
| pandas (eager) | — | 3.046 | — | 0.004 |
| Polars | — | 6.587 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,185.579 | 321.625 | 1,507.204 | 14 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 770.089 | 0.000 | 770.089 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.968 | 0.310 | 0.225 | 0.122 |
| Parakeet (native pandas inputs) | 9.259 | 0.451 | 0.011 | 0.001 |
| cuDF (GPU) | 26.249 | — | 0.027 | — |
| pandas (eager) | — | 9.252 | — | 0.012 |
| Polars | — | 1.317 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 138.623 | 74.558 | 213.181 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 118.421 | 0.000 | 118.421 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.355 | 1.664 | 0.280 | 0.140 |
| Parakeet (native pandas input) | 22.445 | 2.505 | 0.025 | 0.003 |
| cuDF (GPU) | 4.124 | — | 0.006 | — |
| pandas (eager) | — | 62.200 | — | 0.091 |
| Polars | — | 3.294 | — | 0.006 |
| DuckDB | — | 11.922 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 92.045 | 182.314 | 274.359 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 134.821 | 0.000 | 134.821 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.590 | 0.140 | 0.612 | 0.303 |
| Parakeet (native categorical input) | 5.306 | 0.338 | 0.019 | 0.001 |
| cuDF (GPU) | 5.383 | — | 0.009 | — |
| pandas (eager) | — | 34.530 | — | 0.039 |
| Polars | — | 0.825 | — | 0.002 |
| DuckDB | — | 20.416 | — | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 461.893 | 130.019 | 591.911 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 300.408 | 0.000 | 300.408 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.155 | 1.064 |
| Parakeet (comprehension) | 0.154 | 0.251 |
| Parakeet (par.* combinators) | 0.151 | 0.261 |
| Parakeet (par.map) | 0.158 | 0.250 |
| Parakeet (for loop) | 0.154 | 0.255 |
| Numba (parallel) | 5.999 | 0.726 |
| Faiss (IndexFlatL2) | 0.056 | 0.001 |
| SciPy (cKDTree) | 2.182 | 0.003 |
| scikit-learn (brute) | 2.792 | 0.011 |
| PyKeOps | 0.066 | 5.328 |
| NumPy | 7.131 | 0.009 |
| PyTorch (cdist) | 60.005 | 0.048 |
| torch.compile | 14.998 | 3.013 |
| PyTorch (blocked GEMM) | 57.238 | 0.052 |
| torch.compile (blocked GEMM) | 0.100 | 0.106 |
| JAX jit (blocked GEMM) | 0.356 | 0.073 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 944.153 | 0.000 | 944.153 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 249.733 | 0.000 | 249.733 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 259.331 | 0.000 | 259.331 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 248.299 | 0.000 | 248.299 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 253.673 | 0.000 | 253.673 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.319 | 1.171 |
| Parakeet (par.nn helpers) | 0.313 | 0.083 |
| Parakeet (comprehension) | 0.098 | 0.323 |
| Parakeet (par.* combinators) | 0.337 | 0.078 |
| Parakeet (for loop) | 0.375 | 0.170 |
| Numba (parallel) | 0.087 | 1.140 |
| PyKeOps | 0.181 | 5.379 |
| SciPy (cdist) | 1.225 | 0.004 |
| NumPy | 7.734 | 0.008 |
| PyTorch (cdist) | 59.862 | 0.091 |
| torch.compile | 20.998 | 0.977 |
| PyTorch (blocked GEMM) | 77.006 | 0.071 |
| torch.compile (blocked GEMM) | 0.118 | 0.153 |
| JAX jit (blocked GEMM) | 0.733 | 0.050 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 1,169.176 | 0.000 | 1,169.176 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 80.960 | 0.000 | 80.960 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 321.273 | 0.000 | 321.273 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 75.744 | 0.000 | 75.744 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 167.550 | 0.000 | 167.550 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.785 | 0.034 |
| Parakeet (comprehension) | 0.779 | 0.001 |
| Parakeet (par.* combinators) | 0.806 | 0.001 |
| Parakeet (par.map) | 0.774 | 0.001 |
| Parakeet (for loop) | 0.785 | 0.001 |
| Numba (parallel) | 11.028 | 0.010 |
| Faiss (IndexFlatL2) | 8.998 | 0.007 |
| SciPy (cKDTree) | 9.898 | 0.009 |
| scikit-learn (brute) | 124.937 | 0.122 |
| PyKeOps | 5.994 | 5.348 |
| NumPy | 309.219 | 0.313 |
| PyTorch (cdist) | 79.659 | 0.082 |
| torch.compile | 39.000 | 0.880 |
| PyTorch (blocked GEMM) | 277.083 | 0.284 |
| torch.compile (blocked GEMM) | 0.938 | 0.832 |
| JAX jit (blocked GEMM) | 2.819 | 0.057 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 32.019 | 0.000 | 32.019 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.527 | 0.003 |
| Parakeet (par.nn helpers) | 1.521 | 0.003 |
| Parakeet (comprehension) | 1.520 | 0.003 |
| Parakeet (par.* combinators) | 1.495 | 0.002 |
| Parakeet (for loop) | 3.418 | 0.004 |
| Numba (parallel) | 4.836 | 0.005 |
| PyKeOps | 4.607 | 5.383 |
| SciPy (cdist) | 74.217 | 0.073 |
| NumPy | 330.666 | 0.334 |
| PyTorch (cdist) | 88.315 | 0.147 |
| torch.compile | 3.063 | 0.954 |
| PyTorch (blocked GEMM) | 337.957 | 0.311 |
| torch.compile (blocked GEMM) | 144.013 | 1.102 |
| JAX jit (blocked GEMM) | 3.980 | 0.320 |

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
| Parakeet (NumPy broadcast) | 0.325 | 0.294 |
| Parakeet (par.nn helpers) | 0.322 | 0.091 |
| Parakeet (par.* combinators) | 0.328 | 0.327 |
| Numba (parallel) | 5.994 | 0.933 |
| NumPy | 5.125 | 0.039 |
| PyTorch SDPA | 150.118 | 0.361 |
| torch.compile | 155.465 | 0.230 |
| JAX jit (causal SDPA) | 1.056 | 0.068 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 291.004 | 0.000 | 291.004 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 88.325 | 0.000 | 88.325 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 325.033 | 0.000 | 325.033 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.698 | 0.217 |
| Parakeet (par.nn helpers) | 0.698 | 0.069 |
| Parakeet (par.* combinators) | 0.709 | 0.221 |
| Numba (parallel) | 32.995 | 0.585 |
| NumPy | 2.166 | 0.012 |
| PyTorch (cross_entropy) | 14.052 | 0.025 |
| torch.compile | 20.995 | 1.021 |
| JAX jit (blocked logsumexp) | 1.953 | 0.073 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 214.812 | 0.000 | 214.812 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 66.670 | 0.000 | 66.670 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 218.685 | 0.000 | 218.685 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.053 | 0.164 |
| Parakeet (comprehension) | 0.048 | 0.158 |
| Parakeet (NumPy broadcast) | 0.055 | 0.159 |
| Parakeet (for loop) | 0.054 | 0.159 |
| Numba (parallel) | 17.999 | 1.303 |
| Numba (serial) | 0.272 | 0.297 |
| NumPy | 0.746 | 0.001 |
| PyTorch (scatter_add) | 0.629 | 0.001 |
| torch.compile | 0.618 | 0.879 |
| JAX jit (segment sum) | 0.440 | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 161.950 | 0.000 | 161.950 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 156.167 | 0.000 | 156.167 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 157.150 | 0.000 | 157.150 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 157.723 | 0.000 | 157.723 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.15 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`444f896909c4`](https://github.com/iskandr/parakeet/commit/444f896909c4dfc0ef98cc37753134e838cbf192).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.15/benchmarks)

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
| Parakeet (planned) | 0.164 | 0.502 | 1.426 | 0.971 |
| Parakeet (source order) | 0.163 | 0.498 | 0.254 | 0.063 |
| JAX jit (factored) | 0.194 | 1.536 | 0.207 | 0.046 |
| PyTorch (factored) | 0.102 | 0.228 | 0.070 | 0.002 |
| PyTorch (torch.compile) | 0.107 | 0.261 | 3.010 | 2.133 |
| Numba (factored) | — | 0.220 | — | 1.031 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,096.261 | 314.643 | 1,410.904 | 0 | 0 |
    | Parakeet (source order) | A100 | 247.032 | 0.774 | 247.806 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 844.862 | 0.000 | 844.862 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 60.311 | 0.000 | 60.311 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.112 | 0.028 | 0.454 | 0.174 |
| Parakeet (source order) | 3.446 | 0.095 | 0.361 | 0.096 |
| JAX jit (factored) | 0.120 | 0.195 | 0.151 | 0.041 |
| PyTorch (factored) | 0.068 | 0.058 | 0.028 | 0.006 |
| PyTorch (torch.compile) | 0.071 | 0.093 | 0.542 | 0.850 |
| Numba (parallel) | — | 0.034 | — | 0.604 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 101.948 | 347.421 | 449.368 | 0 | 0 |
    | Parakeet (source order) | A100 | 84.146 | 269.998 | 354.144 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 172.041 | 0.000 | 172.041 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 94.187 | 0.000 | 94.187 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.113 | 0.041 | 1.428 | 1.568 |
| Parakeet (source order) | 5.741 | 2.470 | 0.412 | 0.098 |
| JAX jit (factored) | 0.103 | 0.568 | 0.138 | 0.042 |
| PyTorch (factored) | 0.065 | 0.062 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.069 | 0.030 | 0.415 | 0.701 |
| Numba (parallel) | — | 0.022 | — | 0.796 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,075.951 | 346.067 | 1,422.018 | 0 | 0 |
    | Parakeet (source order) | A100 | 86.748 | 315.879 | 402.627 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,565.608 | 0.000 | 1,565.608 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 94.138 | 0.000 | 94.138 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.570 | 6.585 | 0.261 | 0.350 |
| Parakeet (separate projections) | 1.564 | 6.658 | 0.150 | 0.075 |
| JAX jit (factored) | 1.643 | 19.609 | 6.906 | 0.081 |
| PyTorch (factored) | 1.358 | 11.777 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.251 | 11.928 | 0.780 | 0.719 |
| Numba (factored) | — | 15.233 | — | 0.454 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 108.963 | 3.603 | 112.566 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 128.354 | 9.528 | 137.882 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 339.582 | 0.000 | 339.582 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 64.584 | 0.000 | 64.584 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.149 | Not run on this backend | 0.239 | — |
| Parakeet (NVRTC) | 0.155 | Not run on this backend | 0.107 | — |
| JAX jit | 0.177 | 0.484 | 0.145 | 0.014 |
| PyTorch (eager) | 0.292 | 6.221 | 0.014 | 0.024 |
| PyTorch (torch.compile) | 0.106 | 0.560 | 0.563 | 0.751 |
| Parakeet (CPU) | Not run on this backend | 0.367 | — | 0.122 |
| Numba (parallel) | — | 3.082 | — | 0.604 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 78.283 | 156.747 | 235.030 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 14.567 | 89.755 | 104.322 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 120.341 | 0.000 | 120.341 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.608 | 1.265 | 1.372 | 1.138 |
| JAX jit (sorted segment reductions) | 1.232 | 33.627 | 0.399 | 0.263 |
| PyTorch (scatter_reduce + autograd) | 1.659 | 37.469 | 0.137 | 0.050 |
| Numba (parallel) | — | 7.201 | — | 1.528 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,084.649 | 273.307 | 1,357.956 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,014.111 | 0.000 | 1,014.111 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.062 | 3.733 | 0.320 | 0.005 |
| JAX jit (rolling hyperplane JVP) | 4.997 | 36.593 | 0.161 | 0.134 |
| PyTorch (rolling hyperplane JVP) | 237.902 | 193.292 | 0.239 | 0.192 |
| Numba (parallel wavefront JVP) | — | 12.600 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 151.840 | 154.793 | 306.633 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.920 | 2.512 | 0.336 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.734 | 11.057 | 0.176 | 0.122 |
| PyTorch (rolling hyperplanes) | 119.195 | 96.629 | 0.217 | 0.104 |
| Numba (parallel wavefront) | — | 6.136 | — | 0.937 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 124.957 | 194.439 | 319.396 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.240 | 0.233 | 1.306 | 0.925 |
| Parakeet (Arrow input) | 21.694 | 5.878 | 0.367 | 0.157 |
| cuDF (GPU Categorical) | 4.093 | — | 0.037 | — |
| pandas Categorical | — | 0.995 | — | 0.004 |
| PyArrow (compute) | — | 372.537 | — | 0.388 |
| Polars (Categorical) | — | 5.725 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,152.023 | 119.917 | 1,271.940 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 211.213 | 119.856 | 331.069 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 804.408 | 0.000 | 804.408 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 143.130 | 0.000 | 143.130 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.135 | 0.097 | 0.206 | 0.080 |
| JAX jit (static dictionary) | 0.161 | 0.473 | 0.082 | 0.043 |
| PyTorch (static dictionary) | 0.086 | 2.428 | 0.037 | 0.004 |
| PyTorch (torch.compile) | 0.080 | 5.045 | 2.960 | 2.107 |
| Numba (parallel) | — | 0.086 | — | 0.493 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 140.151 | 62.375 | 202.526 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 77.449 | 0.000 | 77.449 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.389 | 3.560 | 1.108 | 0.874 |
| JAX jit (packed gather) | 0.399 | 6.726 | 0.103 | 0.060 |
| PyTorch (packed gather) | 1.645 | 74.806 | 0.093 | 0.110 |
| PyTorch (torch.compile) | 0.282 | 2.375 | 3.169 | 2.015 |
| Numba (parallel) | — | 1.951 | — | 0.678 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,036.133 | 59.353 | 1,095.486 | 0 | 0 |
    | Parakeet | 32-core CPU | 749.537 | 0.000 | 749.537 | 0 | 0 |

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
| Parakeet | 0.320 | 1.584 | 0.276 | 0.127 |
| PyTorch matmul | 0.056 | 3,050.737 | 0.157 | 3.051 |
| torch.compile | 0.125 | 3,094.087 | 0.134 | 3.116 |
| JAX (jit) | 0.144 | 1.370 | 1.232 | 0.028 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 82.056 | 0.113 | 82.169 | 0 | 0 |
    | Parakeet | 32-core CPU | 123.360 | 0.000 | 123.360 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.322 | 0.671 | 0.104 | 0.105 |
| PyTorch matmul | 0.093 | 111.769 | 0.001 | 0.111 |
| torch.compile | 0.108 | 111.273 | 0.163 | 0.219 |
| JAX (jit) | 0.096 | 0.616 | 1.193 | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 86.610 | 0.119 | 86.729 | 0 | 0 |
    | Parakeet | 32-core CPU | 101.890 | 0.000 | 101.890 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.322 | 1.545 | 0.163 | 0.101 |
| PyTorch matmul | 0.050 | 2.696 | 0.133 | 0.010 |
| torch.compile | 0.106 | 2.707 | 0.125 | 0.088 |
| JAX (jit) | 0.132 | 0.973 | 1.335 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 17.533 | 0.095 | 17.629 | 0 | 0 |
    | Parakeet | 32-core CPU | 97.259 | 0.000 | 97.259 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.335 | 0.277 | 0.030 | 0.117 |
| PyTorch matmul | 0.092 | 0.308 | 0.001 | 0.001 |
| torch.compile | 0.109 | 0.345 | 0.155 | 0.104 |
| JAX (jit) | 0.126 | 0.256 | 1.257 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 20.961 | 0.124 | 21.085 | 0 | 0 |
    | Parakeet | 32-core CPU | 114.846 | 0.000 | 114.846 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.620 | 2.512 | 0.003 | 0.260 |
| PyTorch eager | 0.491 | 4.670 | 0.001 | 0.003 |
| torch.compile | 0.448 | 1.297 | 1.400 | 1.589 |
| JAX (jit value_and_grad) | 0.225 | 1.920 | 0.205 | 0.068 |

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
| Parakeet (native module) | 6.812 | 7.898 | 6.266 | 2.559 |
| PyTorch eager | 6.941 | 7.516 | 0.008 | 0.009 |
| torch.compile | 2.869 | 3.562 | 5.418 | 3.542 |
| JAX (jit value_and_grad) | 1.247 | 15.474 | 64.293 | 0.630 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 851.463 | 851.463 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.504 | 1.465 | 2.652 | 1.234 |
| PyTorch eager | 0.246 | 0.685 | 0.091 | 0.005 |
| torch.compile | 0.271 | 0.802 | 4.116 | 2.908 |
| JAX (jit) | 0.371 | 0.961 | 9.182 | 0.035 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,065.749 | 459.606 | 2,525.355 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,110.527 | 0.000 | 1,110.527 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.693 | 1.656 | 1.474 | 0.994 |
| Parakeet (resident arrays) | 0.290 | 1.328 | 0.103 | 0.138 |
| xarray with CuPy | 0.777 | — | 0.305 | — |
| JAX (jit) | 0.243 | 35.299 | 0.449 | 0.084 |
| PyTorch (eager) | 0.492 | 14.409 | 0.043 | 0.019 |
| PyTorch (torch.compile) | 0.124 | 8.984 | 4.318 | 2.328 |
| xarray with NumPy | — | 70.996 | — | 0.072 |
| Numba (parallel) | — | 9.110 | — | 0.887 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,093.615 | 343.830 | 1,437.445 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 98.255 | 0.680 | 98.936 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 859.714 | 0.000 | 859.714 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 135.424 | 0.000 | 135.424 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.816 | 0.718 | 0.761 | 0.269 |
| Parakeet (resident arrays) | 0.105 | 0.035 | 0.260 | 0.166 |
| xarray with CuPy | 1.345 | — | 0.162 | — |
| JAX (jit) | 0.120 | 1.318 | 0.287 | 0.039 |
| PyTorch (eager) | 0.140 | 53.979 | 0.080 | 0.053 |
| PyTorch (torch.compile) | 0.063 | 12.000 | 1.251 | 0.838 |
| xarray with NumPy | — | 29.235 | — | 0.042 |
| Numba (parallel) | — | 5.996 | — | 0.581 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 408.616 | 343.081 | 751.697 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 97.822 | 158.431 | 256.253 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 266.499 | 0.000 | 266.499 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 164.377 | 0.000 | 164.377 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.466 | 0.424 | 0.342 | 0.160 |
| CuPy sparse | 1.134 | — | 0.923 | — |
| PyTorch (sparse CSR) | 0.323 | 0.477 | 0.081 | 0.004 |
| JAX (jit segment_sum) | 1.104 | 29.276 | 0.135 | 0.094 |
| SciPy sparse | — | 45.162 | — | 0.047 |
| Numba (parallel) | — | 11.982 | — | 0.999 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 181.371 | 153.508 | 334.879 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 156.859 | 0.000 | 156.859 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.555 | 1.313 | 0.390 | 0.205 |
| CuPy | 2.265 | — | 1.876 | — |
| Parakeet (Arrow batch to result) | 6.947 | 4.525 | 0.010 | 0.005 |
| PyTorch (eager) | 1.175 | 2.636 | 0.120 | 0.005 |
| JAX (jit) | 0.279 | 2.287 | 0.398 | 0.168 |
| NumPy | — | 4.362 | — | 0.008 |
| Numba (parallel) | — | 18.229 | — | 1.561 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 149.464 | 229.991 | 379.455 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 198.377 | 0.000 | 198.377 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.500 | 1.161 | 6.425 | 1.357 |
| CuPy | 1.962 | — | 0.946 | — |
| PyTorch (unique + bincount) | 2.331 | 4.015 | 0.143 | 0.067 |
| JAX (jit sort + segment_sum) | 1.825 | 8.017 | 0.154 | 0.086 |
| NumPy | — | 36.161 | — | 0.039 |
| Numba (parallel) | — | 2.361 | — | 2.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,883.600 | 558.933 | 2,442.533 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 1,234.519 | 0.000 | 1,234.519 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.372 | 0.765 | 2.128 | 1.309 |
| CuPy | 1.076 | — | 1.792 | — |
| PyTorch (eager) | 0.667 | 16.910 | 0.193 | 0.015 |
| JAX (jit) | 9.376 | 15.769 | 1.857 | 0.641 |
| NumPy | — | 62.697 | — | 0.061 |
| Numba (parallel) | — | 2.277 | — | 1.679 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,617.194 | 487.943 | 2,105.137 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,187.587 | 0.000 | 1,187.587 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.359 | 0.389 | 0.623 | 0.220 |
| CuPy | 0.565 | — | 1.105 | — |
| PyTorch (autograd) | 1.068 | 1.025 | 0.110 | 0.004 |
| JAX (jit value_and_grad) | 0.147 | 0.480 | 0.234 | 0.071 |
| NumPy | — | 2.975 | — | 0.003 |
| Numba (parallel) | — | 0.048 | — | 1.367 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 262.806 | 353.860 | 616.666 | 0 | 0 |
    | Parakeet | 32-core CPU | 216.057 | 0.000 | 216.057 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.221 | 0.296 | 1.619 | 0.177 |
| CuPy | 0.338 | — | 0.346 | — |
| PyTorch (eager) | 0.247 | 0.506 | 0.015 | 0.001 |
| PyTorch (torch.compile) | 0.075 | 11.998 | 4.040 | 2.285 |
| JAX (jit) | 0.126 | 0.455 | 0.091 | 0.044 |
| NumPy | — | 1.905 | — | 0.002 |
| Numba (parallel) | — | 0.034 | — | 0.629 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,455.004 | 157.820 | 1,612.824 | 2 | 0 |
    | Parakeet | 32-core CPU | 174.641 | 0.000 | 174.641 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.396 | 0.518 | 0.540 | 0.338 |
| CuPy | 0.963 | — | 0.002 | — |
| PyTorch (autograd) | 1.334 | 1.851 | 0.002 | 0.120 |
| JAX (jit value_and_grad) | 0.153 | 1.025 | 0.161 | 0.079 |
| NumPy | — | 5.618 | — | 0.006 |
| Numba (parallel) | — | 0.068 | — | 1.115 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 249.117 | 282.507 | 531.623 | 2 | 0 |
    | Parakeet | 32-core CPU | 335.354 | 0.000 | 335.354 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.215 | 0.226 | 0.356 | 0.122 |
| CuPy | 0.128 | — | 0.362 | — |
| PyTorch (eager) | 0.106 | 0.220 | 0.002 | 0.077 |
| PyTorch (torch.compile) | 0.110 | 0.069 | 0.734 | 0.700 |
| JAX (jit) | 0.106 | 0.132 | 0.450 | 0.035 |
| NumPy | — | 1.584 | — | 0.002 |
| Numba (parallel) | — | 23.993 | — | 2.555 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 120.611 | 138.821 | 259.432 | 0 | 0 |
    | Parakeet | 32-core CPU | 119.861 | 0.000 | 119.861 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.104 | 0.026 | 0.216 | 0.094 |
| RDKit bulk (CPU) | 0.139 | 0.093 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.310 | 0.293 | 0.034 | 0.053 |
| PyTorch (torch.compile) | 0.059 | 0.071 | 0.821 | 0.941 |
| JAX (jit popcount) | 0.102 | 0.032 | 0.074 | 0.051 |
| Numba (parallel) | — | 5.997 | — | 0.520 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 92.199 | 120.994 | 213.194 | 0 | 0 |
    | Parakeet | 32-core CPU | 92.518 | 0.000 | 92.518 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 49.379 | 29.982 | 0.050 | 0.034 |
| RDKit parse and bulk (CPU) | 30.646 | 19.269 | 0.031 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.15/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.251 | 1.282 | 1.256 | 1.058 |
| JAX ragged_dot | 1.088 | 33.546 | 7.493 | 0.084 |
| PyTorch (grouped matmul) | 1.916 | 2.575 | 0.032 | 0.014 |
| Numba (parallel) | — | 2.892 | — | 0.797 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,091.528 | 151.214 | 1,242.742 | 0 | 0 |
    | Parakeet | 32-core CPU | 918.682 | 0.000 | 918.682 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.203 | 0.197 | 0.165 | 0.110 |
| CuPy | 0.582 | — | 0.658 | — |
| PyTorch (eager) | 0.454 | 9.231 | 0.113 | 0.009 |
| PyTorch (torch.compile) | 0.337 | 6.073 | 3.201 | 2.461 |
| JAX (jit) | 0.299 | 5.008 | 0.127 | 0.061 |
| NumPy | — | 15.563 | — | 0.018 |
| Numba (parallel) | — | 0.136 | — | 0.606 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 101.238 | 59.097 | 160.335 | 0 | 0 |
    | Parakeet | 32-core CPU | 106.483 | 0.000 | 106.483 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.194 | 0.066 | 0.270 | 0.084 |
| CuPy | 0.394 | — | 0.217 | — |
| PyTorch (eager) | 0.287 | 5.519 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.328 | 5.605 | 0.303 | 0.677 |
| JAX (jit) | 0.258 | 3.888 | 0.057 | 0.045 |
| NumPy | — | 6.880 | — | 0.007 |
| Numba (parallel) | — | 0.189 | — | 0.341 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 201.611 | 64.774 | 266.385 | 0 | 0 |
    | Parakeet | 32-core CPU | 81.974 | 0.000 | 81.974 | 0 | 0 |

<!-- end measurements -->
