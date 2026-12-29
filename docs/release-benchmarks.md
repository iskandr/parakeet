# Release benchmarks

<a id="overview"></a>

Parakeet v2.0.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v2.0.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 9.827 | 110.512 | 1.693 | 1.304 |
| Parakeet (comprehension) | 9.935 | 112.915 | 0.131 | 0.370 |
| Parakeet (parallel primitives) | 9.931 | 109.863 | 0.584 | 0.378 |
| Parakeet (mapped kernel) | 9.953 | 111.107 | 0.126 | 0.373 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.322 | 390.601 | 0.192 | 0.410 |
| torch.compile | 5.006 | 215.846 | 9.002 | 15.545 |
| PyTorch (blocked GEMM) | 14.550 | 4,984.228 | 0.015 | 4.901 |
| torch.compile (broadcast) | 18.699 | — | 4.504 | — |
| JAX jit | 32.829 | — | 4.876 | — |
| JAX jit (blocked GEMM) | 8.320 | 167.646 | 2.205 | 0.345 |
| Faiss (IndexFlatL2) | 4.789 | 85.944 | 0.078 | 0.167 |
| PyKeOps | 15.976 | 328.363 | 0.151 | 7.398 |
| Numba (parallel) | — | 497.084 | — | 1.963 |
| SciPy (cKDTree) | — | 989.597 | — | 0.822 |
| scikit-learn (brute) | — | 1,802.012 | — | 1.864 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 411.992 | — | 1.400 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,199.076 | 455.334 | 1,654.410 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 114.092 | 1.867 | 115.959 | 4 | 0 |
    | Parakeet (parallel primitives) | A100 | 121.091 | 447.618 | 568.709 | 0 | 0 |
    | Parakeet (mapped kernel) | A100 | 108.995 | 1.799 | 110.794 | 4 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,048.667 | 0.000 | 1,048.667 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 255.630 | 0.000 | 255.630 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 267.380 | 0.000 | 267.380 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 257.769 | 0.000 | 257.769 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 9.435 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.638 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 9.560 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.704 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.343 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.724 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.557 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.746 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.206 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.104 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.876 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.000 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 12.391 | 48.878 | 0.872 | 1.363 |
| Parakeet (nn helpers) | 11.589 | 49.181 | 0.131 | 0.135 |
| Parakeet (comprehension) | 11.660 | 110.846 | 0.829 | 0.439 |
| Parakeet (parallel primitives) | 11.629 | 48.880 | 0.126 | 0.132 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.455 | 405.288 | 0.032 | 0.467 |
| torch.compile | 3.827 | 174.101 | 4.691 | 1.344 |
| PyTorch (blocked GEMM) | 13.097 | 3,119.669 | 0.024 | 3.187 |
| torch.compile (broadcast) | 9.885 | — | 5.297 | — |
| JAX jit | 20.193 | — | 1.750 | — |
| JAX jit (blocked GEMM) | 6.183 | 256.408 | 2.581 | 0.357 |
| PyKeOps | 13.476 | 282.989 | 0.121 | 5.819 |
| Numba (parallel) | — | 321.607 | — | 1.657 |
| SciPy (cdist) | — | 4,941.730 | — | 5.167 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 331.502 | — | 1.449 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 107.781 | 747.628 | 855.409 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 113.688 | 1.441 | 115.129 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 115.461 | 697.876 | 813.337 | 0 | 0 |
    | Parakeet (parallel primitives) | A100 | 107.875 | 1.399 | 109.273 | 3 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,291.621 | 0.000 | 1,291.621 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 83.874 | 0.000 | 83.874 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 328.599 | 0.000 | 328.599 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 79.671 | 0.000 | 79.671 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 5.400 | 70.641 | 2.273 | 0.381 |
| Parakeet (nn helpers) | 5.389 | 69.815 | 0.149 | 0.168 |
| Parakeet (parallel primitives) | 4.110 | 69.979 | 2.329 | 0.434 |
| CuPy | 40.146 | — | 1.112 | — |
| PyTorch SDPA | 3.378 | 7,891.314 | 0.013 | 9.492 |
| torch.compile | 3.462 | 7,657.224 | 0.133 | 7.932 |
| JAX jit | 6.593 | — | 2.614 | — |
| JAX jit (causal SDPA) | 6.591 | 591.619 | 0.665 | 0.516 |
| Numba (parallel) | — | 549.353 | — | 1.828 |
| NumPy | — | 3,694.455 | — | 4.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 134.440 | 2,127.110 | 2,261.550 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 134.525 | 4.095 | 138.620 | 3 | 0 |
    | Parakeet (parallel primitives) | A100 | 221.811 | 2,097.890 | 2,319.701 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 306.286 | 0.000 | 306.286 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 95.817 | 0.000 | 95.817 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 345.551 | 0.000 | 345.551 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel primitives) | 0.723 | 2.308 | 0.472 | 0.174 |
| Parakeet (comprehension) | 0.718 | 2.186 | 0.349 | 0.166 |
| Parakeet (array expressions) | 0.718 | 2.274 | 0.133 | 0.168 |
| Parakeet (for loop) | 0.809 | 2.348 | 0.241 | 0.168 |
| CuPy | 6.634 | — | 1.125 | — |
| PyTorch (scatter_add) | 10.636 | 37.654 | 0.068 | 0.038 |
| torch.compile | 5.372 | 37.600 | 0.815 | 0.952 |
| JAX jit | 6.824 | — | 0.483 | — |
| JAX jit (segment sum) | 8.647 | 43.291 | 0.496 | 0.097 |
| Numba (parallel) | — | 6.856 | — | 1.371 |
| Numba (serial) | — | 20.021 | — | 0.335 |
| NumPy | — | 60.007 | — | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | A100 | 132.191 | 333.021 | 465.212 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 125.308 | 217.125 | 342.433 | 1 | 0 |
    | Parakeet (array expressions) | A100 | 125.253 | 1.652 | 126.904 | 4 | 0 |
    | Parakeet (for loop) | A100 | 123.807 | 110.225 | 234.032 | 2 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 169.095 | 0.000 | 169.095 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 161.341 | 0.000 | 161.341 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 163.324 | 0.000 | 163.324 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 163.513 | 0.000 | 163.513 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 627.660 | 48.906 | 3.404 | 0.825 |
| Parakeet (BFS->DFS) | 629.826 | 47.303 | 2.697 | 0.939 |
| XGBoost (CUDA hist, 1 tree) | 8.200 | — | 0.055 | — |
| CatBoost (CUDA, 1 tree) | 1,215.480 | — | 0.356 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 207.747 | — | 1.522 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 216.751 | — | 1.020 |
| CatBoost (CPU, 1 tree) | — | 146.467 | — | 0.212 |
| scikit-learn (HistGB) | — | 386.295 | — | 0.438 |
| LightGBM (1 tree) | — | 13.160 | — | 0.579 |
| XGBoost (hist, 1 tree) | — | 3.880 | — | 0.389 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 1,993.980 | 185.561 | 2,179.541 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,324.100 | 356.669 | 1,680.769 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 1,294.270 | 0.000 | 1,294.270 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 682.455 | 0.000 | 682.455 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 786.550 | 0.000 | 786.550 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 885.828 | 0.000 | 885.828 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 354.371 | 22.135 | 0.418 | 0.031 |
| Parakeet (BFS->DFS) | 353.883 | 19.852 | 0.374 | 0.023 |
| XGBoost (CUDA hist, 1 tree) | 7.167 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,211.303 | — | 0.291 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 117.879 | — | 0.132 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 117.821 | — | 0.125 |
| CatBoost (CPU, 1 tree) | — | 139.742 | — | 0.157 |
| scikit-learn (HistGB) | — | 364.321 | — | 0.330 |
| LightGBM (1 tree) | — | 26.627 | — | 0.137 |
| XGBoost (hist, 1 tree) | — | 3.340 | — | 0.048 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 15.865 | 132.081 | 2.728 | 0.347 |
| Parakeet (nn helpers) | 13.334 | 130.040 | 0.118 | 0.222 |
| Parakeet (parallel primitives) | 13.234 | 131.075 | 0.591 | 0.358 |
| CuPy | 19.357 | — | 0.927 | — |
| PyTorch (cross_entropy) | 6.036 | 212.039 | 0.008 | 0.211 |
| torch.compile | 3.232 | 142.523 | 2.098 | 1.316 |
| JAX jit | 4.388 | — | 2.294 | — |
| JAX jit (blocked logsumexp) | 7.752 | 129.255 | 2.081 | 0.205 |
| Numba (parallel) | — | 555.048 | — | 1.562 |
| NumPy | — | 891.119 | — | 0.892 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,259.960 | 448.144 | 2,708.104 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 96.803 | 1.302 | 98.105 | 2 | 0 |
    | Parakeet (parallel primitives) | A100 | 127.269 | 446.666 | 573.935 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 202.467 | 0.000 | 202.467 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 71.707 | 0.000 | 71.707 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 225.475 | 0.000 | 225.475 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.212 | 17.275 | 0.524 | 0.777 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.282 | 14.341 | 7.637 | 3.015 | 4.7e-08 | 9.6e-08 | 108 |
| Parakeet par.nn.Module FP32 | 2.854 | 8.388 | 4.497 | 2.203 | 4.5e-08 | 7.6e-08 | 139 |
| Parakeet NumPy functional TF32 | 2.607 | Not run on this backend | 5.097 | — | 7.6e-05 | — | 108 |
| Parakeet par.nn.Module TF32 | 2.909 | Not run on this backend | 5.018 | — | 7.7e-05 | — | 139 |
| torch.compile FP32 | 4.308 | 11.614 | 16.928 | 19.896 | 5.4e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.323 | — | 6.130 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 4.427 | — | 10.607 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.385 | 15.543 | 64.107 | 0.564 | 1e-07 | 1e-07 | — |
| JAX jit TF32 | 1.855 | — | 19.791 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,508.007 | 2,779.778 | 7,287.785 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 3,138.442 | 1,177.180 | 4,315.621 | 14 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,051.797 | 2,840.545 | 4,892.342 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,331.564 | 2,509.985 | 4,841.550 | 16 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,965.635 | 0.000 | 2,965.635 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,150.595 | 0.000 | 2,150.595 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 22.091 | 83.582 | 0.035 | 0.118 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.021 | 69.874 | 5.568 | 2.721 | 1.4e-07 | 1.7e-07 | 186 |
| Parakeet par.nn.Module FP32 | 12.242 | 73.983 | 4.679 | 2.764 | 1.7e-07 | 1.9e-07 | 211 |
| Parakeet NumPy functional TF32 | 5.840 | Not run on this backend | 6.240 | — | 7.8e-05 | — | 194 |
| Parakeet par.nn.Module TF32 | 6.143 | Not run on this backend | 4.148 | — | 7.8e-05 | — | 219 |
| torch.compile FP32 | 10.642 | 51.051 | 13.409 | 7.805 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.228 | — | 10.194 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.541 | — | 10.715 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.676 | 146.066 | 86.368 | 0.870 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.738 | — | 27.262 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,015.325 | 1,208.860 | 5,224.185 | 28 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,072.314 | 286.577 | 4,358.892 | 35 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,418.050 | 2,506.964 | 5,925.014 | 29 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,251.537 | 577.420 | 3,828.957 | 39 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,582.257 | 0.000 | 2,582.257 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,615.848 | 0.000 | 2,615.848 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.238 | 463.986 | 0.073 | 0.560 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.176 | 370.395 | 5.728 | 3.712 | 1.7e-07 | 1.5e-07 | 250 |
| Parakeet par.nn.Module FP32 | 46.541 | 369.334 | 5.536 | 3.702 | 1.7e-07 | 1.5e-07 | 279 |
| Parakeet NumPy functional TF32 | 15.768 | Not run on this backend | 5.515 | — | 8.2e-05 (4 outlier leaves) | — | 268 |
| Parakeet par.nn.Module TF32 | 19.599 | Not run on this backend | 5.451 | — | 8.2e-05 (6 outlier leaves) | — | 297 |
| torch.compile FP32 | 45.604 | 297.251 | 16.901 | 10.785 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.926 | — | 16.727 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.936 | — | 12.390 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.088 | 578.515 | 83.804 | 1.553 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.744 | — | 29.932 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,997.396 | 78.377 | 5,075.773 | 35 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,977.314 | 78.168 | 5,055.481 | 38 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,111.073 | 912.479 | 5,023.552 | 37 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,103.914 | 907.609 | 5,011.523 | 42 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,228.451 | 0.000 | 3,228.451 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 3,221.787 | 0.000 | 3,221.787 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v2.0.0/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.152 | 68.917 | 1.309 | 1.750 |
| Parakeet (2D comprehension) | 5.297 | 72.419 | 0.357 | 0.309 |
| PyTorch (CUDA eager) | 98.893 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.477 | — | 3.843 | — |
| JAX (CUDA jit) | 13.173 | — | 11.896 | — |
| Numba (parallel) | — | 309.091 | — | 1.166 |
| PyTorch (shifted stencil) | — | 4,302.988 | — | 4.073 |
| PyTorch (torch.compile) | — | 1,326.594 | — | 16.218 |
| JAX (jit shifted stencil) | — | 937.591 | — | 1.237 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 1,125.664 | 165.180 | 1,290.844 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 189.939 | 159.170 | 349.110 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,671.843 | 0.000 | 1,671.843 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 238.199 | 0.000 | 238.199 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 3.428 | 17.158 | 2.261 | 0.469 |
| Parakeet (online parfor, O(N) mem) | 47.913 | 87.143 | 0.857 | 0.582 |
| PyTorch (CUDA eager) | 16.067 | — | 0.225 | — |
| PyTorch (CUDA torch.compile) | 3.281 | — | 0.694 | — |
| JAX (CUDA jit) | 5.079 | — | 0.434 | — |
| Numba (parallel online) | — | 305.767 | — | 1.655 |
| PyTorch (cdist + logsumexp) | — | 150.528 | — | 0.146 |
| PyTorch (torch.compile) | — | 57.147 | — | 1.071 |
| JAX (jit + logsumexp) | — | 76.712 | — | 0.212 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,369.732 | 870.964 | 2,240.696 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 524.548 | 275.568 | 800.116 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 443.720 | 0.000 | 443.720 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 492.916 | 0.000 | 492.916 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.226 | 62.052 | 0.191 | 0.209 |
| Parakeet (NumPy vectorized) | 5.428 | 61.823 | 0.333 | 0.304 |
| PyTorch (CUDA eager) | 448.463 | — | 0.459 | — |
| PyTorch (CUDA torch.compile) | 20.648 | — | 1.248 | — |
| JAX (CUDA jit) | 12.091 | — | 0.239 | — |
| Numba (parallel) | — | 364.879 | — | 0.810 |
| PyTorch (vectorized RK4) | — | 4,517.665 | — | 4.549 |
| PyTorch (torch.compile) | — | 74.439 | — | 1.596 |
| JAX (jit + fori_loop) | — | 465.605 | — | 0.543 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 93.078 | 89.478 | 182.557 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 163.776 | 158.798 | 322.573 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 145.847 | 0.000 | 145.847 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 239.787 | 0.000 | 239.787 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 8.019 | 39.368 | 0.631 | 0.291 |
| Parakeet (par.value_and_grad) | 27.809 | 37.631 | 0.570 | 1.106 |
| Parakeet (closed-form grad) | 27.197 | 37.959 | 0.418 | 0.310 |
| PyTorch (CUDA autograd) | 37.778 | — | 0.098 | — |
| PyTorch (CUDA torch.compile) | 13.129 | — | 3.357 | — |
| JAX (CUDA jit + value_and_grad) | 8.571 | — | 1.006 | — |
| NumPy (vectorized GD) | — | 174.377 | — | 0.172 |
| Numba (parallel) | — | 39.162 | — | 1.331 |
| PyTorch (autograd GD) | — | 91.171 | — | 0.100 |
| PyTorch (torch.compile) | — | 63.324 | — | 1.549 |
| JAX (jit + value_and_grad) | — | 359.247 | — | 0.452 |
| scikit-learn (L-BFGS solver) | — | 160.022 | — | 0.103 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 221.913 | 382.476 | 604.389 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 243.345 | 287.547 | 530.892 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 198.680 | 183.848 | 382.528 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 249.251 | 0.000 | 249.251 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 1,067.874 | 0.000 | 1,067.874 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 264.710 | 0.000 | 264.710 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.454 | 8.197 | 0.324 | 1.092 |
| Parakeet (comprehension) | 3.716 | 7.426 | 0.307 | 0.144 |
| JAX (sorted segment sum) | 7.158 | — | 0.201 | — |
| CuPy (CSR SpMV) | 6.574 | — | 9.846 | — |
| PyTorch (CUDA sparse CSR mm) | 3.218 | — | 0.012 | — |
| Parakeet (loop, 1T) | Not run on this backend | 6.297 | — | 0.166 |
| SciPy (scipy.sparse CSR) | — | 54.832 | — | 0.059 |
| Numba (parallel) | — | 149.976 | — | 1.228 |
| PyTorch (sparse CSR mm) | — | 11.238 | — | 0.033 |
| JAX (jit segment_sum) | — | 83.927 | — | 0.148 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 201.317 | 109.404 | 310.721 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 195.224 | 98.113 | 293.337 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 949.421 | 0.000 | 949.421 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 134.715 | 0.000 | 134.715 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 157.123 | 0.000 | 157.123 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.652 | 1.736 | 0.400 | 0.162 |
| JAX (batched anti-diagonals) | 4.668 | 62.179 | 0.129 | 0.137 |
| PyTorch (CUDA anti-diagonals) | 78.596 | — | 0.131 | — |
| PyTorch (CUDA torch.compile) | 10.230 | — | 1.802 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.540 | — | 0.190 |
| Numba (parallel) | — | 1.721 | — | 1.029 |
| NumPy (anti-diagonal batched) | — | 540.083 | — | 0.549 |
| PyTorch (anti-diagonal batched) | — | 121.657 | — | 0.125 |
| PyTorch (torch.compile) | — | 15.280 | — | 2.522 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 186.991 | 206.645 | 393.636 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 158.162 | 0.000 | 158.162 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 134.777 | 0.000 | 134.777 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.190 | 0.527 | 0.476 | 0.198 |
| JAX (jit + lax.scan) | 3.655 | 27.536 | 0.305 | 0.111 |
| PyTorch (CUDA batched vectorized) | 15.359 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.428 | — | 1.311 | — |
| NumPy (batched vectorized) | — | 470.452 | — | 0.494 |
| Numba (parallel) | — | 1.618 | — | 1.076 |
| PyTorch (batched vectorized) | — | 40.696 | — | 0.039 |
| PyTorch (torch.compile) | — | 27.206 | — | 0.833 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 197.404 | 271.779 | 469.184 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 195.877 | 0.000 | 195.877 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.950 | 45.980 | 2.093 | 1.703 |
| Parakeet (comprehension) | 0.939 | 51.338 | 0.180 | 0.168 |
| Parakeet (par.map) | 0.941 | 46.300 | 0.181 | 0.156 |
| PyTorch (eager) | 7.532 | 584.121 | 0.080 | 0.593 |
| PyTorch (torch.compile) | 1.008 | 22.094 | 3.571 | 2.186 |
| JAX (jit) | 1.141 | 46.183 | 0.220 | 0.121 |
| Parakeet (loop, 1T) | Not run on this backend | 46.321 | — | 0.156 |
| NumPy (broadcast) | — | 1,820.997 | — | 1.850 |
| Numba (parallel) | — | 52.764 | — | 0.842 |
| Numba (1T) | — | 905.888 | — | 1.106 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,968.011 | 112.057 | 2,080.068 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 78.561 | 96.722 | 175.283 | 0 | 0 |
    | Parakeet (par.map) | A100 | 79.132 | 97.417 | 176.549 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,524.038 | 0.000 | 1,524.038 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 122.047 | 0.000 | 122.047 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 116.623 | 0.000 | 116.623 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 116.096 | 0.000 | 116.096 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.256 | 54.505 | 0.162 | 0.056 |
| Parakeet (comprehension) | 1.394 | 54.364 | 0.215 | 0.140 |
| PyTorch (eager) | 345.201 | 14,542.923 | 0.379 | 14.847 |
| PyTorch (torch.compile) | 58.979 | 3,536.373 | 0.739 | 4.161 |
| JAX (jit) | 61.843 | 1,580.289 | 0.157 | 1.612 |
| Parakeet (loop, 1T) | Not run on this backend | 1,709.822 | — | 1.796 |
| NumPy (vectorized) | — | 29,449.825 | — | 29.615 |
| Numba (parallel) | — | 127.957 | — | 0.849 |
| Numba (1T) | — | 1,657.589 | — | 1.821 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 73.943 | 83.613 | 157.556 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 123.995 | 86.119 | 210.114 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 82.610 | 0.000 | 82.610 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 66.921 | 0.000 | 66.921 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.376 | 2.621 | 0.337 | 0.003 |
| Parakeet (NumPy) | 0.388 | 5.516 | 0.326 | 0.125 |
| Parakeet (comprehension) | 0.434 | 5.552 | 0.330 | 0.138 |
| PyTorch (eager) | 16.913 | 2,230.693 | 0.032 | 2.308 |
| PyTorch (torch.compile) | 2.144 | 72.719 | 7.313 | 3.798 |
| JAX (jit) | 2.106 | 3,906.852 | 0.234 | 3.943 |
| Parakeet (loop, 1T) | Not run on this backend | 161.726 | — | 0.335 |
| NumPy (broadcast) | — | 7,563.384 | — | 7.545 |
| Numba (parallel) | — | 16.344 | — | 0.448 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 112.598 | 219.392 | 331.990 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 109.163 | 212.643 | 321.806 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 129.875 | 195.282 | 325.157 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 116.605 | 0.000 | 116.605 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 131.109 | 0.000 | 131.109 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 171.587 | 0.000 | 171.587 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.973 | 3.024 | 0.345 | 0.197 |
| Parakeet (par.parfor) | 2.112 | 2.614 | 0.296 | 0.182 |
| Parakeet (comprehension) | 2.171 | 2.694 | 0.311 | 0.185 |
| PyTorch (eager) | 8.247 | 255.813 | 0.009 | 0.256 |
| PyTorch (torch.compile) | 1.658 | 5.757 | 0.703 | 0.755 |
| JAX (jit) | 8.917 | 321.738 | 0.105 | 0.362 |
| Parakeet (loop, 1T) | Not run on this backend | 70.483 | — | 0.244 |
| NumPy (slicing) | — | 518.317 | — | 0.552 |
| Numba (parallel) | — | 5.671 | — | 0.426 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 142.068 | 194.570 | 336.637 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 135.523 | 154.528 | 290.051 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 141.994 | 162.297 | 304.291 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 191.648 | 0.000 | 191.648 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 178.051 | 0.000 | 178.051 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 180.724 | 0.000 | 180.724 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 167.136 | 0.000 | 167.136 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.151 | 15.487 | 0.278 | 0.007 |
| Parakeet (SciPy lfilter) | 63.502 | 17.249 | 0.368 | 0.120 |
| PyTorch (parallel scan) | 2.106 | 45.273 | 0.080 | 0.038 |
| PyTorch (torch.compile) | 1.505 | 20.554 | 1.559 | 1.465 |
| JAX (associative_scan) | 3.779 | 85.857 | 2.144 | 0.623 |
| Parakeet (1T) | Not run on this backend | 169.920 | — | 0.273 |
| SciPy (lfilter) | — | 221.785 | — | 0.222 |
| Numba (1T) | — | 152.489 | — | 0.266 |
| Numba (parallel) | — | 103.261 | — | 0.994 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 72.015 | 200.925 | 272.939 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 87.729 | 200.277 | 288.006 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 109.414 | 0.000 | 109.414 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 105.961 | 0.000 | 105.961 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.891 | 26.591 | 0.666 | 0.279 |
| Parakeet (comprehension) | 2.883 | 28.095 | 0.727 | 0.272 |
| PyTorch (cdist + scatter) | 4.897 | 154.622 | 0.029 | 0.134 |
| PyTorch (torch.compile) | 2.071 | 135.917 | 1.915 | 1.707 |
| JAX (jit) | 4.930 | 46.236 | 0.606 | 0.089 |
| Parakeet (loop, 1T) | Not run on this backend | 403.376 | — | 0.561 |
| NumPy (matmul + add.at) | — | 691.233 | — | 0.689 |
| Numba (parallel) | — | 50.832 | — | 2.267 |
| scikit-learn (KMeans, 1 iter) | — | 152.167 | — | 0.173 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 267.097 | 388.495 | 655.591 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 264.391 | 452.316 | 716.706 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 252.162 | 0.000 | 252.162 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 241.897 | 0.000 | 241.897 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 155.423 | 0.000 | 155.423 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v2.0.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.720 | 0.370 | 0.435 | 0.240 |
| Parakeet (Biotite sequences to score) | 14.088 | 2.361 | 0.552 | 0.339 |
| CuPy RawKernel (Gotoh affine DP) | 6.306 | — | 0.113 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.839 | — | 0.545 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.821 | — | 0.546 |
| Biopython (C PairwiseAligner) | — | 13.191 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.500 | — | 0.023 |
| parasail (C SIMD) | — | 9.632 | — | 0.011 |
| Numba (parallel) | — | 0.335 | — | 1.031 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 237.708 | 182.735 | 420.442 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 342.618 | 188.678 | 531.297 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 237.512 | 0.000 | 237.512 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 542.148 | 0.000 | 542.148 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 527.162 | 0.000 | 527.162 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 334.478 | 0.000 | 334.478 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.594 | 0.252 | 0.389 | 1.025 |
| Parakeet (list[str] to result) | 2.215 | 0.757 | 0.471 | 0.180 |
| Parakeet (pandas Arrow strings to result) | 2.193 | 0.619 | 0.252 | 0.178 |
| CuPy RawKernel (Myers 64-bit) | 0.259 | — | 0.163 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.817 | — | 0.143 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.625 | — | 0.213 |
| edlib (C++ Myers) | — | 6.234 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.801 | — | 0.005 |
| Numba (parallel) | — | 0.139 | — | 1.644 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 190.372 | 184.810 | 375.182 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 253.612 | 209.165 | 462.776 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 240.866 | 1.415 | 242.280 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 899.009 | 0.000 | 899.009 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 136.615 | 0.000 | 136.615 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 208.618 | 0.000 | 208.618 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 177.356 | 0.000 | 177.356 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 174.936 | 0.000 | 174.936 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.235 | 0.488 | 0.685 | 1.024 |
| PyTorch (float32) | 0.886 | 7.631 | 0.141 | 0.010 |
| PyTorch (torch.compile float32) | 0.838 | 3.230 | 3.101 | 2.119 |
| JAX (jit float32) | 0.391 | 11.881 | 1.636 | 0.077 |
| Parakeet (tiled, 1T) | Not run on this backend | 13.076 | — | 0.309 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.784 | — | 0.123 |
| RDKit (C++ BulkTanimoto) | — | 291.812 | — | 0.294 |
| Numba (parallel) | — | 6.013 | — | 0.709 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 143.816 | 535.088 | 678.904 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 1,021.686 | 0.000 | 1,021.686 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 294.528 | 0.000 | 294.528 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 96.146 | 0.000 | 96.146 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.635 | 0.282 | 3.015 | 1.709 |
| Parakeet (comprehension) | 0.765 | 0.348 | 3.253 | 0.677 |
| Parakeet (Biotite atoms to result) | 2.431 | 1.096 | 3.069 | 0.642 |
| PyTorch (batched SVD) | 2.683 | 8.114 | 0.896 | 0.010 |
| JAX (jit batched SVD) | 1.413 | 3.575 | 0.916 | 0.136 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.000 | — | 1.377 |
| NumPy (batched SVD) | — | 26.660 | — | 0.027 |
| Biotite (batched f32) | — | 25.211 | — | 0.026 |
| Numba (parallel) | — | 0.314 | — | 3.160 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 363.373 | 2,641.535 | 3,004.908 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 381.600 | 2,861.608 | 3,243.207 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 418.407 | 2,633.089 | 3,051.496 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 1,707.075 | 0.000 | 1,707.075 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 675.395 | 0.000 | 675.395 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,362.123 | 0.000 | 1,362.123 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 636.754 | 0.000 | 636.754 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.446 | 4.731 | 0.328 | 0.154 |
| PyTorch (scatter_add) | 0.313 | 21.023 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.429 | 30.518 | 0.070 | 0.067 |
| Parakeet (scatter, 1T) | Not run on this backend | 39.747 | — | 0.149 |
| Parakeet (naive loop, 1T) | Not run on this backend | 26.346 | — | 0.131 |
| NumPy (6× bincount) | — | 53.261 | — | 0.059 |
| Numba (1T) | — | 21.140 | — | 0.229 |
| Numba (parallel) | — | 13.642 | — | 2.208 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 124.025 | 198.007 | 322.032 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 145.125 | 0.000 | 145.125 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 105.390 | 0.000 | 105.390 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 102.838 | 0.000 | 102.838 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.145 | 0.851 | 0.399 | 0.166 |
| Parakeet (par.parfor) | 0.149 | 0.325 | 0.274 | 0.147 |
| Parakeet (NumPy) | 0.344 | 0.697 | 0.949 | 0.679 |
| Parakeet (Biotite atoms to result) | 2.741 | 1.420 | 1.445 | 0.955 |
| PyTorch (vectorized) | 0.496 | 254.183 | 0.007 | 0.220 |
| PyTorch (torch.compile) | 0.121 | 0.423 | 1.917 | 1.665 |
| JAX (jit) | 0.219 | 2.531 | 0.437 | 0.098 |
| Parakeet (loop, 1T) | Not run on this backend | 11.215 | — | 0.182 |
| NumPy (broadcast) | — | 41.893 | — | 0.050 |
| Biotite (dihedral) | — | 41.545 | — | 0.043 |
| Numba (parallel) | — | 0.371 | — | 1.235 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 235.156 | 157.783 | 392.939 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 143.806 | 124.060 | 267.866 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 576.630 | 359.639 | 936.270 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 911.838 | 514.660 | 1,426.498 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 144.973 | 0.000 | 144.973 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 163.370 | 0.000 | 163.370 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 676.012 | 0.000 | 676.012 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 169.128 | 0.000 | 169.128 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 949.627 | 0.000 | 949.627 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.957 | 0.641 | 0.779 | 0.104 |
| Parakeet (filter_pairs) | 1.889 | 1.607 | 0.393 | 0.095 |
| Parakeet (Biotite atoms to result) | 4.040 | 2.223 | 0.312 | 0.118 |
| PyTorch (cdist + nonzero) | 1.069 | 110.279 | 0.044 | 0.100 |
| JAX (jit pairwise + nonzero) | 6.637 | 225.158 | 1.285 | 0.606 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.416 | — | 0.341 |
| Parakeet (loop, 1T) | Not run on this backend | 18.465 | — | 0.210 |
| SciPy (cKDTree.query_pairs) | — | 5.377 | — | 0.006 |
| Biotite (CellList) | — | 6.928 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.215 | — | 1.048 |
| SciPy (cdist full matrix) | — | 112.097 | — | 0.111 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 498.754 | 274.831 | 773.585 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 132.523 | 253.260 | 385.783 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 141.137 | 160.924 | 302.061 | 2 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 338.373 | 0.000 | 338.373 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 102.167 | 0.000 | 102.167 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 92.315 | 0.000 | 92.315 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 190.142 | 0.000 | 190.142 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 112.485 | 0.000 | 112.485 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 2.088 | 3.072 | 0.839 | 0.133 |
| Parakeet (FASTQ text pairs to result) | 8.490 | 8.635 | 0.314 | 0.136 |
| CuPy RawKernel (rolling 21-mer) | 0.701 | — | 1.224 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 3.816 | — | 0.205 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 65.645 | — | 0.292 |
| Numba (parallel rolling) | — | 113.660 | — | 2.878 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 154.488 | 676.918 | 831.406 | 1 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 167.691 | 130.133 | 297.824 | 3 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 127.306 | 0.000 | 127.306 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 198.068 | 0.000 | 198.068 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 220.139 | 0.000 | 220.139 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 124.671 | 0.000 | 124.671 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.423 | 0.451 | 0.775 | 0.326 |
| Parakeet (list[str] to result) | 8.246 | 1.481 | 0.219 | 0.156 |
| CuPy RawKernel (unitig scoring) | 3.312 | — | 0.224 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.793 | — | 0.357 |
| Numba (same unitig scoring, parallel) | — | 0.583 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 411.882 | 342.421 | 754.303 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 83.352 | 122.126 | 205.478 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 321.789 | 0.000 | 321.789 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 342.493 | 0.000 | 342.493 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 152.139 | 0.000 | 152.139 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 9.317 | 3.328 | 0.891 | 0.390 |
| Parakeet (list[str] to abundance) | 27.614 | 16.733 | 0.799 | 0.459 |
| CuPy RawKernel (rolling EC + EM) | 4.791 | — | 1.145 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 19.914 | — | 0.373 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 81.245 | — | 0.492 |
| Numba (parallel EC + EM) | — | 10.143 | — | 4.077 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 548.100 | 317.331 | 865.432 | 0 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 591.786 | 157.768 | 749.554 | 10 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 382.355 | 0.000 | 382.355 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 349.049 | 0.000 | 349.049 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 405.671 | 0.000 | 405.671 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 435.339 | 0.000 | 435.339 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 25.847 | 1.375 | 2.864 | 0.717 |
| CuPy RawKernel (partition + assemble + translate) | 10.462 | — | 0.430 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.195 | — | 1.880 |
| Parakeet (1T) | Not run on this backend | 24.855 | — | 0.028 |
| Numba (parallel, 32T) | — | 42.002 | — | 9.817 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,882.941 | — | 1.903 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,931.693 | 522.080 | 2,453.773 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,747.483 | 0.000 | 1,747.483 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 710.429 | 0.000 | 710.429 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 0.494 | 2.257 | 0.432 | 0.940 |
| Parakeet (pandas, dense keys) | 0.651 | 3.107 | 0.400 | 0.306 |
| Parakeet (SeriesGroupBy .agg) | 0.677 | 3.173 | 0.148 | 0.188 |
| Parakeet (pandas, dynamic keys) | 2.292 | 4.156 | 0.702 | 0.350 |
| Parakeet (direct pd.DataFrame) | 21.763 | 4.109 | 0.339 | 0.248 |
| cuDF (GPU) | 9.944 | — | 0.120 | — |
| pandas (eager) | — | 143.040 | — | 0.152 |
| Polars | — | 19.041 | — | 0.036 |
| DuckDB | — | 6.353 | — | 0.011 |
| Numba (parallel) | — | 17.989 | — | 1.927 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 167.950 | 249.890 | 417.840 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 138.009 | 254.973 | 392.982 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 139.538 | 1.629 | 141.167 | 6 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 291.749 | 394.186 | 685.935 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 298.902 | 5.376 | 304.278 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 816.067 | 0.000 | 816.067 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 299.295 | 0.000 | 299.295 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 181.380 | 0.000 | 181.380 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 341.532 | 0.000 | 341.532 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 239.333 | 0.000 | 239.333 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.615 | 8.756 | 1.600 | 1.476 |
| Parakeet (direct pd.DataFrame) | 30.247 | 6.912 | 1.181 | 0.816 |
| cuDF (GPU) | 7.908 | — | 0.017 | — |
| pandas (eager) | — | 206.417 | — | 0.208 |
| Polars | — | 21.838 | — | 0.030 |
| DuckDB | — | 6.898 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,117.424 | 454.348 | 1,571.772 | 13 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,119.251 | 7.218 | 1,126.469 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,457.303 | 0.000 | 1,457.303 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 797.555 | 0.000 | 797.555 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.522 | 3.531 | 0.666 | 0.295 |
| Parakeet (direct pd.DataFrame) | 12.778 | 5.897 | 0.429 | 0.270 |
| cuDF (GPU) | 18.156 | — | 0.054 | — |
| pandas (eager) | — | 61.849 | — | 0.071 |
| Polars | — | 21.260 | — | 0.046 |
| DuckDB | — | 4.821 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 388.218 | 257.970 | 646.188 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 395.943 | 5.085 | 401.028 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 285.509 | 0.000 | 285.509 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 258.613 | 0.000 | 258.613 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.335 | 3.894 | 0.185 | 0.126 |
| Parakeet (direct pd.DataFrame) | 22.215 | 4.753 | 0.145 | 0.122 |
| pandas (eager) | — | 40.034 | — | 0.047 |
| Polars | — | 20.389 | — | 0.025 |
| DuckDB | — | 33.001 | — | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 96.226 | 81.920 | 178.146 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 95.819 | 0.541 | 96.360 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 118.020 | 0.000 | 118.020 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 114.879 | 0.000 | 114.879 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.931 | 3.284 | 0.809 | 0.512 |
| Parakeet (direct pd.Series) | 34.737 | 3.532 | 0.565 | 0.503 |
| cuDF (GPU) | 10.122 | — | 0.078 | — |
| pandas (eager) | — | 200.247 | — | 0.201 |
| Polars | — | 98.126 | — | 0.136 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 449.522 | 346.469 | 795.991 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 446.059 | 4.530 | 450.588 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 503.146 | 0.000 | 503.146 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 495.007 | 0.000 | 495.007 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.070 | 8.851 | 0.916 | 0.487 |
| Parakeet (direct pd.Series) | 44.048 | 8.961 | 0.604 | 0.481 |
| cuDF (GPU) | 18.516 | — | 4.446 | — |
| pandas (eager) | — | 347.933 | — | 0.341 |
| Polars | — | 67.870 | — | 0.079 |
| Numba (1T) | — | 80.388 | — | 0.269 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 453.384 | 441.807 | 895.191 | 5 | 0 |
    | Parakeet (direct pd.Series) | A100 | 449.623 | 5.332 | 454.955 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 470.182 | 0.000 | 470.182 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 462.100 | 0.000 | 462.100 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.444 | 1.155 | 0.236 | 0.102 |
| Parakeet (direct pd.Series Arrow) | 10.636 | 1.324 | 0.141 | 0.091 |
| cuDF (GPU) | 2.451 | — | 0.008 | — |
| pandas (eager, object str) | — | 88.180 | — | 0.092 |
| pandas (eager, pyarrow str) | — | 91.575 | — | 0.098 |
| Polars | — | 103.702 | — | 0.113 |
| PyArrow (compute) | — | 83.868 | — | 0.088 |
| DuckDB | — | 81.438 | — | 0.086 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 114.886 | 115.467 | 230.353 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 122.364 | 0.873 | 123.237 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 98.160 | 0.000 | 98.160 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 86.648 | 0.000 | 86.648 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.705 | 12.295 | 0.629 | 0.154 |
| Parakeet (direct pd.Series Float64) | 20.013 | 14.172 | 0.209 | 0.133 |
| cuDF (GPU) | 8.611 | — | 0.020 | — |
| pandas (eager) | — | 308.231 | — | 0.316 |
| Polars | — | 66.364 | — | 0.087 |
| DuckDB | — | 115.007 | — | 0.154 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 161.647 | 458.049 | 619.696 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 162.630 | 2.625 | 165.255 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 137.425 | 0.000 | 137.425 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 116.514 | 0.000 | 116.514 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.607 | 7.504 | 0.330 | 0.300 |
| Parakeet (direct pd.DataFrame) | 18.398 | 7.945 | 0.201 | 0.136 |
| cuDF (GPU) | 11.896 | — | 0.605 | — |
| pandas (eager) | — | 222.234 | — | 0.226 |
| Polars | — | 259.597 | — | 0.284 |
| DuckDB | — | 10.494 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 171.507 | 151.563 | 323.070 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 173.272 | 0.884 | 174.156 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 289.658 | 0.000 | 289.658 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 125.366 | 0.000 | 125.366 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.224 | 0.511 | 0.171 | 0.113 |
| PyTorch (eager) | 0.754 | 28.199 | 0.047 | 0.049 |
| PyTorch (torch.compile) | 0.139 | 0.606 | 3.498 | 1.995 |
| JAX (jit) | 0.245 | 1.664 | 0.269 | 0.036 |
| Python class + NumPy (eager) | — | 80.727 | — | 0.080 |
| Numba (parallel) | — | 5.951 | — | 0.375 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 73.541 | 93.240 | 166.780 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 110.105 | 0.000 | 110.105 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.394 | 1.949 | 0.151 | 0.082 |
| Parakeet (Alphabet LUT) | 0.424 | 0.907 | 0.148 | 0.118 |
| Parakeet (loop) | 0.196 | 0.347 | 0.163 | 0.104 |
| PyTorch (eager) | 0.984 | 44.437 | 0.058 | 0.043 |
| PyTorch (torch.compile) | 0.185 | 9.086 | 0.426 | 0.737 |
| JAX (jit) | 0.182 | 49.014 | 0.178 | 0.062 |
| NumPy (broadcast) | — | 57.448 | — | 0.057 |
| Numba (parallel) | — | 0.180 | — | 0.345 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 67.534 | 80.647 | 148.181 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 69.535 | 75.120 | 144.655 | 0 | 0 |
    | Parakeet (loop) | A100 | 71.402 | 88.146 | 159.548 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 79.355 | 0.000 | 79.355 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 116.316 | 0.000 | 116.316 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 102.503 | 0.000 | 102.503 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.397 | 0.954 | 1.515 | 0.771 |
| Parakeet (native pandas inputs) | 4.669 | 1.131 | 0.006 | 0.001 |
| cuDF (GPU) | 25.233 | — | 0.027 | — |
| pandas (eager) | — | 3.100 | — | 0.004 |
| Polars | — | 6.533 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,157.795 | 325.960 | 1,483.755 | 14 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 767.549 | 0.000 | 767.549 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.182 | 0.086 | 0.225 | 0.121 |
| Parakeet (native pandas inputs) | 9.137 | 0.235 | 0.012 | 0.000 |
| cuDF (GPU) | 26.256 | — | 0.027 | — |
| pandas (eager) | — | 8.758 | — | 0.013 |
| Polars | — | 1.279 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 138.922 | 73.875 | 212.797 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 118.926 | 0.000 | 118.926 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.362 | 1.675 | 0.277 | 0.138 |
| Parakeet (native pandas input) | 22.466 | 2.453 | 0.025 | 0.003 |
| cuDF (GPU) | 4.220 | — | 0.006 | — |
| pandas (eager) | — | 62.502 | — | 0.092 |
| Polars | — | 3.128 | — | 0.004 |
| DuckDB | — | 11.250 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 90.724 | 180.364 | 271.088 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 134.237 | 0.000 | 134.237 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.616 | 0.144 | 0.612 | 0.305 |
| Parakeet (native categorical input) | 5.381 | 0.349 | 0.019 | 0.001 |
| cuDF (GPU) | 5.613 | — | 0.010 | — |
| pandas (eager) | — | 33.971 | — | 0.038 |
| Polars | — | 1.016 | — | 0.002 |
| DuckDB | — | 21.161 | — | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 462.116 | 129.963 | 592.078 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 302.430 | 0.000 | 302.430 | 0 | 0 |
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
| Parakeet (array expressions) | 0.254 | 1.095 |
| Parakeet (comprehension) | 0.269 | 0.257 |
| Parakeet (parallel primitives) | 0.233 | 0.269 |
| Parakeet (mapped kernel) | 0.177 | 0.257 |
| Parakeet (for loop) | 0.250 | 0.261 |
| Numba (parallel) | 0.087 | 0.750 |
| Faiss (IndexFlatL2) | 0.055 | 0.001 |
| SciPy (cKDTree) | 2.249 | 0.004 |
| scikit-learn (brute) | 3.555 | 0.011 |
| PyKeOps | 0.075 | 5.537 |
| NumPy | 7.235 | 0.009 |
| PyTorch (cdist) | 72.775 | 0.060 |
| torch.compile | 0.133 | 3.145 |
| PyTorch (blocked GEMM) | 72.064 | 0.055 |
| torch.compile (blocked GEMM) | 14.993 | 0.124 |
| JAX jit (blocked GEMM) | 0.418 | 0.075 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 965.124 | 0.000 | 965.124 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 255.197 | 0.000 | 255.197 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 267.372 | 0.000 | 267.372 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 254.974 | 0.000 | 254.974 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 259.359 | 0.000 | 259.359 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.470 | 1.196 |
| Parakeet (nn helpers) | 1.013 | 0.086 |
| Parakeet (comprehension) | 0.120 | 0.330 |
| Parakeet (parallel primitives) | 0.504 | 0.081 |
| Parakeet (for loop) | 0.461 | 0.176 |
| Numba (parallel) | 5.992 | 1.174 |
| PyKeOps | 5.994 | 5.573 |
| SciPy (cdist) | 1.427 | 0.003 |
| NumPy | 8.032 | 0.008 |
| PyTorch (cdist) | 83.153 | 0.096 |
| torch.compile | 0.115 | 1.019 |
| PyTorch (blocked GEMM) | 80.871 | 0.075 |
| torch.compile (blocked GEMM) | 0.158 | 0.151 |
| JAX jit (blocked GEMM) | 0.609 | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 1,193.831 | 0.000 | 1,193.831 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 83.625 | 0.000 | 83.625 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 328.329 | 0.000 | 328.329 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 79.198 | 0.000 | 79.198 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 173.233 | 0.000 | 173.233 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.750 | 0.036 |
| Parakeet (comprehension) | 0.793 | 0.002 |
| Parakeet (parallel primitives) | 0.778 | 0.002 |
| Parakeet (mapped kernel) | 1.097 | 0.002 |
| Parakeet (for loop) | 0.900 | 0.002 |
| Numba (parallel) | 3.525 | 0.004 |
| Faiss (IndexFlatL2) | 1.219 | 0.007 |
| SciPy (cKDTree) | 10.636 | 0.010 |
| scikit-learn (brute) | 108.116 | 0.124 |
| PyKeOps | 2.513 | 5.593 |
| NumPy | 309.271 | 0.317 |
| PyTorch (cdist) | 91.468 | 0.067 |
| torch.compile | 38.998 | 0.920 |
| PyTorch (blocked GEMM) | 317.582 | 0.319 |
| torch.compile (blocked GEMM) | 1.097 | 0.936 |
| JAX jit (blocked GEMM) | 3.150 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 33.252 | 0.000 | 33.252 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 1.657 | 0.003 |
| Parakeet (nn helpers) | 1.664 | 0.005 |
| Parakeet (comprehension) | 2.138 | 0.003 |
| Parakeet (parallel primitives) | 1.896 | 0.002 |
| Parakeet (for loop) | 3.867 | 0.005 |
| Numba (parallel) | 13.979 | 0.011 |
| PyKeOps | 4.773 | 5.629 |
| SciPy (cdist) | 78.521 | 0.077 |
| NumPy | 339.508 | 0.340 |
| PyTorch (cdist) | 92.684 | 0.143 |
| torch.compile | 45.025 | 1.080 |
| PyTorch (blocked GEMM) | 384.457 | 0.408 |
| torch.compile (blocked GEMM) | 1.375 | 1.155 |
| JAX jit (blocked GEMM) | 5.505 | 0.566 |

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
| Parakeet (array expressions) | 0.472 | 0.305 |
| Parakeet (nn helpers) | 0.405 | 0.093 |
| Parakeet (parallel primitives) | 0.424 | 0.331 |
| Numba (parallel) | 6.032 | 0.957 |
| NumPy | 6.305 | 0.019 |
| PyTorch SDPA | 148.414 | 0.347 |
| torch.compile | 180.748 | 0.341 |
| JAX jit (causal SDPA) | 1.248 | 0.080 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 301.916 | 0.000 | 301.916 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 90.945 | 0.000 | 90.945 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 328.490 | 0.000 | 328.490 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.732 | 0.213 |
| Parakeet (nn helpers) | 0.752 | 0.072 |
| Parakeet (parallel primitives) | 0.750 | 0.226 |
| Numba (parallel) | 46.031 | 0.620 |
| NumPy | 3.846 | 0.011 |
| PyTorch (cross_entropy) | 13.588 | 0.028 |
| torch.compile | 20.996 | 1.107 |
| JAX jit (blocked logsumexp) | 2.024 | 0.080 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 209.982 | 0.000 | 209.982 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 69.529 | 0.000 | 69.529 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 223.372 | 0.000 | 223.372 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parallel primitives) | 0.059 | 0.167 |
| Parakeet (comprehension) | 0.054 | 0.162 |
| Parakeet (array expressions) | 0.060 | 0.164 |
| Parakeet (for loop) | 0.057 | 0.163 |
| Numba (parallel) | 17.997 | 1.362 |
| Numba (serial) | 0.281 | 0.309 |
| NumPy | 0.751 | 0.001 |
| PyTorch (scatter_add) | 0.628 | 0.001 |
| torch.compile | 0.652 | 0.930 |
| JAX jit (segment sum) | 0.496 | 0.063 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | 32-core CPU | 165.038 | 0.000 | 165.038 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 160.186 | 0.000 | 160.186 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 162.444 | 0.000 | 162.444 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 160.943 | 0.000 | 160.943 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v2.0.0 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`51b1b195e4eb`](https://github.com/iskandr/parakeet/commit/51b1b195e4eb6aea15741969e63b18e051dfeb06).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v2.0.0/benchmarks)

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
| Parakeet (planned) | 0.169 | 0.536 | 1.417 | 0.988 |
| Parakeet (source order) | 0.170 | 0.534 | 0.245 | 0.165 |
| JAX jit (factored) | 0.173 | 1.595 | 0.181 | 0.049 |
| PyTorch (factored) | 0.102 | 0.196 | 0.071 | 0.002 |
| PyTorch (torch.compile) | 0.107 | 0.196 | 3.023 | 2.189 |
| Numba (factored) | — | 0.174 | — | 1.036 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,090.888 | 311.824 | 1,402.712 | 0 | 0 |
    | Parakeet (source order) | A100 | 238.222 | 0.917 | 239.139 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 851.596 | 0.000 | 851.596 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 162.221 | 0.000 | 162.221 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.121 | 0.031 | 0.456 | 0.170 |
| Parakeet (source order) | 3.461 | 0.098 | 0.363 | 0.098 |
| JAX jit (factored) | 0.100 | 0.203 | 0.166 | 0.039 |
| PyTorch (factored) | 0.068 | 0.099 | 0.028 | 0.002 |
| PyTorch (torch.compile) | 0.070 | 0.104 | 0.547 | 0.877 |
| Numba (parallel) | — | 0.039 | — | 0.630 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 100.613 | 350.097 | 450.710 | 0 | 0 |
    | Parakeet (source order) | A100 | 87.147 | 268.380 | 355.527 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 168.569 | 0.000 | 168.569 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 96.648 | 0.000 | 96.648 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.119 | 0.045 | 1.434 | 1.585 |
| Parakeet (source order) | 5.747 | 2.050 | 0.411 | 0.101 |
| JAX jit (factored) | 0.105 | 0.707 | 0.141 | 0.042 |
| PyTorch (factored) | 0.065 | 0.114 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.035 | 0.416 | 0.714 |
| Numba (parallel) | — | 0.030 | — | 0.822 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,079.477 | 348.393 | 1,427.870 | 0 | 0 |
    | Parakeet (source order) | A100 | 86.549 | 315.299 | 401.848 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,583.603 | 0.000 | 1,583.603 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 97.085 | 0.000 | 97.085 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.572 | 8.469 | 0.260 | 0.331 |
| Parakeet (separate projections) | 1.573 | 7.577 | 0.150 | 0.075 |
| JAX jit (factored) | 1.626 | 22.645 | 7.094 | 0.088 |
| PyTorch (factored) | 1.357 | 13.036 | 0.004 | 0.009 |
| PyTorch (torch.compile) | 1.402 | 12.502 | 0.666 | 0.752 |
| Numba (factored) | — | 13.453 | — | 0.475 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 108.812 | 3.823 | 112.634 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 128.789 | 9.695 | 138.484 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 318.629 | 0.000 | 318.629 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 62.981 | 0.000 | 62.981 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.163 | Not run on this backend | 0.231 | — |
| Parakeet (NVRTC) | 0.166 | Not run on this backend | 0.108 | — |
| JAX jit | 0.202 | 0.497 | 0.138 | 0.015 |
| PyTorch (eager) | 0.293 | 8.192 | 0.014 | 0.008 |
| PyTorch (torch.compile) | 0.106 | 0.521 | 0.557 | 0.784 |
| Parakeet (CPU) | Not run on this backend | 0.437 | — | 0.125 |
| Numba (parallel) | — | 6.521 | — | 0.630 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 75.911 | 152.176 | 228.087 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 14.702 | 89.992 | 104.694 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 122.695 | 0.000 | 122.695 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.614 | 1.434 | 1.355 | 1.138 |
| JAX jit (sorted segment reductions) | 1.214 | 34.165 | 0.394 | 0.267 |
| PyTorch (scatter_reduce + autograd) | 1.660 | 36.182 | 0.136 | 0.048 |
| Numba (parallel) | — | 7.288 | — | 1.555 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,065.133 | 275.880 | 1,341.013 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,013.478 | 0.000 | 1,013.478 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.345 | 3.886 | 0.312 | 0.005 |
| JAX jit (rolling hyperplane JVP) | 4.493 | 57.088 | 0.155 | 0.153 |
| PyTorch (rolling hyperplane JVP) | 240.154 | 193.243 | 0.241 | 0.193 |
| Numba (parallel wavefront JVP) | — | 12.176 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 146.110 | 153.067 | 299.177 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.537 | 2.563 | 0.339 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.737 | 17.488 | 0.174 | 0.135 |
| PyTorch (rolling hyperplanes) | 120.536 | 96.158 | 0.218 | 0.192 |
| Numba (parallel wavefront) | — | 5.937 | — | 0.927 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 127.742 | 195.498 | 323.240 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.065 | 0.255 | 1.302 | 0.933 |
| Parakeet (Arrow input) | 20.091 | 6.408 | 0.363 | 0.156 |
| cuDF (GPU Categorical) | 4.165 | — | 0.037 | — |
| pandas Categorical | — | 1.005 | — | 0.004 |
| PyArrow (compute) | — | 374.069 | — | 0.388 |
| Polars (Categorical) | — | 5.785 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,145.838 | 121.463 | 1,267.301 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 209.308 | 119.353 | 328.661 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 810.572 | 0.000 | 810.572 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 142.591 | 0.000 | 142.591 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.140 | 0.100 | 0.203 | 0.080 |
| JAX jit (static dictionary) | 0.166 | 0.481 | 0.085 | 0.043 |
| PyTorch (static dictionary) | 0.086 | 2.901 | 0.037 | 0.012 |
| PyTorch (torch.compile) | 0.079 | 15.029 | 2.958 | 2.157 |
| Numba (parallel) | — | 0.080 | — | 0.496 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 138.344 | 61.195 | 199.539 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 78.058 | 0.000 | 78.058 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.393 | 2.288 | 1.091 | 0.886 |
| JAX jit (packed gather) | 0.396 | 8.992 | 0.105 | 0.065 |
| PyTorch (packed gather) | 1.634 | 88.868 | 0.090 | 0.084 |
| PyTorch (torch.compile) | 0.277 | 3.317 | 3.149 | 2.061 |
| Numba (parallel) | — | 2.587 | — | 0.716 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,018.493 | 59.779 | 1,078.272 | 0 | 0 |
    | Parakeet | 32-core CPU | 755.677 | 0.000 | 755.677 | 0 | 0 |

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
| Parakeet | 0.317 | 2.306 | 0.277 | 0.134 |
| PyTorch matmul | 0.055 | 3,039.305 | 0.157 | 3.083 |
| torch.compile | 0.127 | 3,116.154 | 0.134 | 3.212 |
| JAX (jit) | 0.173 | 1.891 | 1.283 | 0.030 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 82.172 | 0.115 | 82.287 | 0 | 0 |
    | Parakeet | 32-core CPU | 129.266 | 0.000 | 129.266 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.328 | 0.738 | 0.101 | 0.107 |
| PyTorch matmul | 0.093 | 113.534 | 0.001 | 0.113 |
| torch.compile | 0.110 | 113.608 | 0.160 | 0.229 |
| JAX (jit) | 0.146 | 0.901 | 1.219 | 0.026 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 85.460 | 0.114 | 85.574 | 0 | 0 |
    | Parakeet | 32-core CPU | 103.073 | 0.000 | 103.073 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.345 | 2.893 | 0.164 | 0.104 |
| PyTorch matmul | 0.050 | 3.309 | 0.131 | 0.014 |
| torch.compile | 0.107 | 3.874 | 0.126 | 0.093 |
| JAX (jit) | 0.149 | 1.179 | 1.343 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 17.867 | 0.099 | 17.966 | 0 | 0 |
    | Parakeet | 32-core CPU | 99.381 | 0.000 | 99.381 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.346 | 0.316 | 0.031 | 0.109 |
| PyTorch matmul | 0.094 | 0.327 | 0.001 | 0.002 |
| torch.compile | 0.110 | 0.370 | 0.153 | 0.108 |
| JAX (jit) | 0.115 | 0.663 | 1.279 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 21.538 | 0.105 | 21.644 | 0 | 0 |
    | Parakeet | 32-core CPU | 105.962 | 0.000 | 105.962 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.628 | 3.059 | 0.003 | 0.267 |
| PyTorch eager | 0.501 | 6.269 | 0.001 | 0.004 |
| torch.compile | 0.473 | 1.499 | 1.376 | 1.676 |
| JAX (jit value_and_grad) | 0.235 | 3.078 | 0.226 | 0.070 |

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
| Parakeet (native module) | 6.824 | 16.352 | 6.253 | 2.714 |
| PyTorch eager | 6.849 | 10.622 | 0.008 | 0.013 |
| torch.compile | 2.958 | 5.055 | 5.342 | 3.985 |
| JAX (jit value_and_grad) | 1.234 | 19.754 | 61.752 | 0.714 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 894.873 | 894.873 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.510 | 2.122 | 2.822 | 1.166 |
| PyTorch eager | 0.247 | 0.737 | 0.090 | 0.005 |
| torch.compile | 0.271 | 0.875 | 4.110 | 3.190 |
| JAX (jit) | 0.404 | 1.258 | 8.775 | 0.038 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,242.010 | 454.967 | 2,696.977 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,026.790 | 0.000 | 1,026.790 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.672 | 1.403 | 1.430 | 1.010 |
| Parakeet (resident arrays) | 0.288 | 1.087 | 0.099 | 0.141 |
| xarray with CuPy | 0.765 | — | 0.298 | — |
| JAX (jit) | 0.202 | 37.109 | 0.449 | 0.088 |
| PyTorch (eager) | 0.484 | 15.953 | 0.042 | 0.019 |
| PyTorch (torch.compile) | 0.166 | 0.770 | 3.886 | 2.415 |
| xarray with NumPy | — | 72.929 | — | 0.071 |
| Numba (parallel) | — | 2.885 | — | 0.896 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,073.634 | 327.170 | 1,400.804 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 94.532 | 0.777 | 95.308 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 870.855 | 0.000 | 870.855 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 138.061 | 0.000 | 138.061 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.846 | 0.695 | 0.745 | 0.275 |
| Parakeet (resident arrays) | 0.108 | 0.032 | 0.258 | 0.170 |
| xarray with CuPy | 1.345 | — | 0.160 | — |
| JAX (jit) | 0.118 | 2.071 | 0.278 | 0.041 |
| PyTorch (eager) | 0.136 | 0.753 | 0.078 | 0.003 |
| PyTorch (torch.compile) | 0.057 | 0.857 | 1.220 | 0.848 |
| xarray with NumPy | — | 29.856 | — | 0.043 |
| Numba (parallel) | — | 0.025 | — | 0.596 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 392.359 | 342.993 | 735.353 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 96.519 | 158.423 | 254.942 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 272.206 | 0.000 | 272.206 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 168.394 | 0.000 | 168.394 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.468 | 0.408 | 0.336 | 0.163 |
| CuPy sparse | 1.128 | — | 0.912 | — |
| PyTorch (sparse CSR) | 0.378 | 0.447 | 0.082 | 0.005 |
| JAX (jit segment_sum) | 1.064 | 30.491 | 0.118 | 0.096 |
| SciPy sparse | — | 46.759 | — | 0.047 |
| Numba (parallel) | — | 0.330 | — | 1.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 176.287 | 152.412 | 328.698 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 159.577 | 0.000 | 159.577 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.573 | 1.425 | 0.385 | 0.209 |
| CuPy | 2.260 | — | 1.858 | — |
| Parakeet (Arrow batch to result) | 6.588 | 4.796 | 0.011 | 0.006 |
| PyTorch (eager) | 1.136 | 2.720 | 0.119 | 0.006 |
| JAX (jit) | 0.281 | 2.313 | 0.377 | 0.166 |
| NumPy | — | 4.543 | — | 0.008 |
| Numba (parallel) | — | 4.225 | — | 1.673 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 145.636 | 229.422 | 375.058 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 202.530 | 0.000 | 202.530 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.390 | 0.804 | 6.867 | 1.371 |
| CuPy | 1.963 | — | 0.935 | — |
| PyTorch (unique + bincount) | 2.345 | 4.003 | 0.144 | 0.008 |
| JAX (jit sort + segment_sum) | 1.623 | 8.066 | 0.151 | 0.088 |
| NumPy | — | 36.873 | — | 0.040 |
| Numba (parallel) | — | 0.253 | — | 2.031 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,849.301 | 559.317 | 2,408.618 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 1,248.226 | 0.000 | 1,248.226 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.443 | 0.801 | 2.135 | 1.327 |
| CuPy | 1.064 | — | 1.759 | — |
| PyTorch (eager) | 0.656 | 20.858 | 0.191 | 0.018 |
| JAX (jit) | 8.847 | 14.820 | 1.812 | 0.690 |
| NumPy | — | 62.862 | — | 0.068 |
| Numba (parallel) | — | 0.377 | — | 1.687 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,586.901 | 525.295 | 2,112.196 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,201.028 | 0.000 | 1,201.028 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.382 | 0.396 | 0.616 | 0.223 |
| CuPy | 0.567 | — | 1.089 | — |
| PyTorch (autograd) | 1.056 | 1.122 | 0.108 | 0.004 |
| JAX (jit value_and_grad) | 0.187 | 0.511 | 0.255 | 0.072 |
| NumPy | — | 2.998 | — | 0.003 |
| Numba (parallel) | — | 0.059 | — | 1.385 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 261.063 | 347.647 | 608.710 | 0 | 0 |
    | Parakeet | 32-core CPU | 219.005 | 0.000 | 219.005 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.223 | 0.319 | 1.625 | 0.179 |
| CuPy | 0.345 | — | 0.343 | — |
| PyTorch (eager) | 0.236 | 0.562 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.074 | 11.993 | 3.754 | 2.338 |
| JAX (jit) | 0.149 | 0.445 | 0.091 | 0.045 |
| NumPy | — | 1.924 | — | 0.002 |
| Numba (parallel) | — | 0.039 | — | 0.641 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,461.488 | 157.516 | 1,619.004 | 2 | 0 |
    | Parakeet | 32-core CPU | 176.528 | 0.000 | 176.528 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.407 | 0.624 | 0.534 | 0.345 |
| CuPy | 0.968 | — | 0.002 | — |
| PyTorch (autograd) | 1.341 | 1.835 | 0.002 | 0.120 |
| JAX (jit value_and_grad) | 0.220 | 1.127 | 0.171 | 0.082 |
| NumPy | — | 5.913 | — | 0.006 |
| Numba (parallel) | — | 0.079 | — | 1.132 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 248.396 | 277.990 | 526.386 | 2 | 0 |
    | Parakeet | 32-core CPU | 342.562 | 0.000 | 342.562 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.225 | 0.225 | 0.351 | 0.125 |
| CuPy | 0.134 | — | 0.407 | — |
| PyTorch (eager) | 0.103 | 0.293 | 0.002 | 0.074 |
| PyTorch (torch.compile) | 0.105 | 0.078 | 0.718 | 0.724 |
| JAX (jit) | 0.162 | 0.131 | 0.407 | 0.036 |
| NumPy | — | 1.621 | — | 0.002 |
| Numba (parallel) | — | 23.985 | — | 2.612 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 119.493 | 137.964 | 257.457 | 0 | 0 |
    | Parakeet | 32-core CPU | 122.026 | 0.000 | 122.026 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.109 | 0.026 | 0.198 | 0.106 |
| RDKit bulk (CPU) | 0.140 | 0.091 | 0.000 | 0.001 |
| PyTorch (LUT popcount) | 0.301 | 0.383 | 0.034 | 0.001 |
| PyTorch (torch.compile) | 0.056 | 0.079 | 0.838 | 0.963 |
| JAX (jit popcount) | 0.149 | 0.032 | 0.072 | 0.052 |
| Numba (parallel) | — | 5.995 | — | 0.531 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 90.750 | 103.884 | 194.634 | 0 | 0 |
    | Parakeet | 32-core CPU | 103.954 | 0.000 | 103.954 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.504 | 29.922 | 0.050 | 0.031 |
| RDKit parse and bulk (CPU) | 30.210 | 19.145 | 0.033 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v2.0.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.247 | 1.456 | 1.240 | 1.081 |
| JAX ragged_dot | 1.083 | 35.322 | 7.589 | 0.089 |
| PyTorch (grouped matmul) | 1.919 | 2.547 | 0.032 | 0.013 |
| Numba (parallel) | — | 2.852 | — | 0.814 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,078.177 | 149.481 | 1,227.659 | 0 | 0 |
    | Parakeet | 32-core CPU | 928.467 | 0.000 | 928.467 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.225 | 0.190 | 0.286 | 0.112 |
| CuPy | 0.589 | — | 0.655 | — |
| PyTorch (eager) | 0.452 | 9.297 | 0.111 | 0.011 |
| PyTorch (torch.compile) | 0.335 | 5.930 | 3.174 | 2.525 |
| JAX (jit) | 0.303 | 5.098 | 0.129 | 0.062 |
| NumPy | — | 16.781 | — | 0.018 |
| Numba (parallel) | — | 0.138 | — | 0.625 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 221.769 | 59.030 | 280.799 | 0 | 0 |
    | Parakeet | 32-core CPU | 108.192 | 0.000 | 108.192 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.202 | 0.068 | 0.142 | 0.086 |
| CuPy | 0.392 | — | 0.218 | — |
| PyTorch (eager) | 0.289 | 5.602 | 0.015 | 0.006 |
| PyTorch (torch.compile) | 0.314 | 5.589 | 0.294 | 0.693 |
| JAX (jit) | 0.262 | 4.237 | 0.046 | 0.047 |
| NumPy | — | 7.261 | — | 0.007 |
| Numba (parallel) | — | 0.160 | — | 0.354 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 74.340 | 64.426 | 138.766 | 0 | 0 |
    | Parakeet | 32-core CPU | 83.746 | 0.000 | 83.746 | 0 | 0 |

<!-- end measurements -->
