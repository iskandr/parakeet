# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.14 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.14) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 8.842 | 115.322 | 1.666 | 1.230 |
| Parakeet (comprehension) | 9.990 | 114.700 | 0.127 | 0.360 |
| Parakeet (par.* combinators) | 10.006 | 116.668 | 0.582 | 0.367 |
| Parakeet (par.map) | 10.008 | 113.177 | 0.126 | 0.362 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.251 | 314.498 | 0.191 | 0.346 |
| torch.compile | 4.934 | 196.618 | 9.118 | 14.679 |
| PyTorch (blocked GEMM) | 14.530 | 4,033.237 | 0.015 | 3.927 |
| torch.compile (broadcast) | 18.617 | — | 4.508 | — |
| JAX jit | 32.883 | — | 4.757 | — |
| JAX jit (blocked GEMM) | 8.249 | 148.377 | 2.155 | 0.319 |
| Faiss (IndexFlatL2) | 5.259 | 88.904 | 0.078 | 0.176 |
| PyKeOps | 14.483 | 328.108 | 0.150 | 7.109 |
| Numba (parallel) | — | 475.839 | — | 1.831 |
| SciPy (cKDTree) | — | 984.136 | — | 0.898 |
| scikit-learn (brute) | — | 1,598.010 | — | 1.709 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 290.146 | — | 1.144 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 1,161.747 | 462.563 | 1,624.309 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 110.075 | 1.497 | 111.572 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 122.760 | 443.602 | 566.362 | 0 | 0 |
    | Parakeet (par.map) | A100 | 108.980 | 1.457 | 110.437 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 985.448 | 0.000 | 985.448 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 246.009 | 0.000 | 246.009 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 251.224 | 0.000 | 251.224 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 248.959 | 0.000 | 248.959 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 9.454 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.653 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 9.544 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.736 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.477 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.796 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.453 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.852 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.531 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.139 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.771 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.014 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.368 | 89.815 | 0.884 | 1.852 |
| Parakeet (par.nn helpers) | 12.357 | 89.803 | 0.137 | 0.174 |
| Parakeet (comprehension) | 11.594 | 89.817 | 0.839 | 0.355 |
| Parakeet (par.* combinators) | 11.589 | 92.162 | 0.129 | 0.173 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.473 | 380.617 | 0.034 | 0.454 |
| torch.compile | 3.832 | 162.930 | 4.738 | 1.287 |
| PyTorch (blocked GEMM) | 13.088 | 2,704.641 | 0.025 | 2.638 |
| torch.compile (broadcast) | 9.874 | — | 5.325 | — |
| JAX jit | 20.772 | — | 1.816 | — |
| JAX jit (blocked GEMM) | 6.113 | 184.180 | 2.475 | 0.264 |
| PyKeOps | 11.125 | 286.593 | 0.118 | 5.655 |
| Numba (parallel) | — | 319.228 | — | 1.455 |
| SciPy (cdist) | — | 4,368.685 | — | 4.634 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 255.279 | — | 1.555 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 112.724 | 754.784 | 867.507 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 119.307 | 1.191 | 120.498 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 116.597 | 706.979 | 823.575 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 112.367 | 1.198 | 113.565 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 1,759.497 | 0.000 | 1,759.497 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 82.627 | 0.000 | 82.627 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 263.272 | 0.000 | 263.272 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 79.340 | 0.000 | 79.340 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.478 | 103.683 | 2.142 | 0.341 |
| Parakeet (par.nn helpers) | 5.458 | 102.768 | 0.154 | 0.201 |
| Parakeet (par.* combinators) | 5.505 | 102.656 | 2.209 | 0.418 |
| CuPy | 38.505 | — | 1.137 | — |
| PyTorch SDPA | 3.383 | 6,572.683 | 0.016 | 6.873 |
| torch.compile | 3.466 | 6,200.537 | 0.134 | 6.171 |
| JAX jit | 6.601 | — | 2.446 | — |
| JAX jit (causal SDPA) | 6.617 | 528.173 | 0.676 | 0.478 |
| Numba (parallel) | — | 536.448 | — | 1.791 |
| NumPy | — | 3,523.215 | — | 4.038 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 138.841 | 1,992.562 | 2,131.403 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 139.987 | 3.598 | 143.586 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 222.217 | 1,976.350 | 2,198.567 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 234.431 | 0.000 | 234.431 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 95.305 | 0.000 | 95.305 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 288.253 | 0.000 | 288.253 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 0.685 | 1.731 | 0.473 | 0.166 |
| Parakeet (comprehension) | 0.677 | 1.666 | 0.344 | 0.184 |
| Parakeet (NumPy broadcast) | 0.689 | 1.687 | 0.127 | 0.160 |
| Parakeet (for loop) | 0.815 | 1.682 | 0.236 | 0.157 |
| CuPy | 13.668 | — | 1.134 | — |
| PyTorch (scatter_add) | 10.652 | 36.139 | 0.068 | 0.037 |
| torch.compile | 5.398 | 36.616 | 0.828 | 0.912 |
| JAX jit | 6.854 | — | 0.503 | — |
| JAX jit (segment sum) | 8.644 | 37.783 | 0.485 | 0.090 |
| Numba (parallel) | — | 17.990 | — | 1.303 |
| Numba (serial) | — | 19.753 | — | 0.311 |
| NumPy | — | 54.853 | — | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 127.252 | 339.505 | 466.757 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 122.253 | 216.133 | 338.385 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 120.323 | 1.317 | 121.640 | 4 | 0 |
    | Parakeet (for loop) | A100 | 119.619 | 109.693 | 229.312 | 2 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 161.905 | 0.000 | 161.905 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 181.007 | 0.000 | 181.007 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 157.004 | 0.000 | 157.004 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 153.492 | 0.000 | 153.492 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 631.900 | 36.239 | 3.347 | 0.775 |
| Parakeet (BFS->DFS) | 632.058 | 35.949 | 2.690 | 0.875 |
| XGBoost (CUDA hist, 1 tree) | 8.359 | — | 0.054 | — |
| CatBoost (CUDA, 1 tree) | 1,215.322 | — | 0.356 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 166.943 | — | 1.407 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 176.026 | — | 0.947 |
| CatBoost (CPU, 1 tree) | — | 140.203 | — | 0.202 |
| scikit-learn (HistGB) | — | 380.062 | — | 0.452 |
| LightGBM (1 tree) | — | 8.010 | — | 0.767 |
| XGBoost (hist, 1 tree) | — | 3.042 | — | 0.392 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 1,906.822 | 188.114 | 2,094.936 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,269.410 | 356.162 | 1,625.572 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 1,228.629 | 0.000 | 1,228.629 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 665.624 | 0.000 | 665.624 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 759.955 | 0.000 | 759.955 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 832.892 | 0.000 | 832.892 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 357.094 | 18.310 | 0.418 | 0.023 |
| Parakeet (BFS->DFS) | 354.600 | 19.869 | 0.376 | 0.021 |
| XGBoost (CUDA hist, 1 tree) | 7.262 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,210.845 | — | 0.287 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 91.665 | — | 0.097 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 94.032 | — | 0.097 |
| CatBoost (CPU, 1 tree) | — | 135.328 | — | 0.149 |
| scikit-learn (HistGB) | — | 332.427 | — | 0.382 |
| LightGBM (1 tree) | — | 20.675 | — | 0.124 |
| XGBoost (hist, 1 tree) | — | 2.352 | — | 0.036 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.575 | 174.437 | 2.764 | 0.353 |
| Parakeet (par.nn helpers) | 14.223 | 174.774 | 0.120 | 0.248 |
| Parakeet (par.* combinators) | 12.135 | 174.952 | 0.542 | 0.375 |
| CuPy | 19.335 | — | 0.938 | — |
| PyTorch (cross_entropy) | 6.027 | 284.736 | 0.008 | 0.351 |
| torch.compile | 3.226 | 144.831 | 2.091 | 1.241 |
| JAX jit | 4.399 | — | 2.286 | — |
| JAX jit (blocked logsumexp) | 7.663 | 119.962 | 2.259 | 0.191 |
| Numba (parallel) | — | 869.992 | — | 1.355 |
| NumPy | — | 892.629 | — | 0.885 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,350.601 | 393.679 | 2,744.280 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 100.918 | 1.009 | 101.927 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 130.566 | 395.177 | 525.742 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 175.893 | 0.000 | 175.893 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 70.767 | 0.000 | 70.767 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 198.822 | 0.000 | 198.822 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 10.018 | 13.344 | 0.538 | 0.047 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.268 | 16.530 | 7.556 | 3.524 | 7.2e-08 | 5.9e-08 | 108 |
| Parakeet par.nn.Module FP32 | 2.827 | 19.981 | 4.571 | 2.058 | 5.8e-08 | 6.6e-08 | 139 |
| Parakeet NumPy functional TF32 | 2.591 | Not run on this backend | 4.903 | — | 7.6e-05 | — | 108 |
| Parakeet par.nn.Module TF32 | 2.843 | Not run on this backend | 4.808 | — | 7.7e-05 | — | 139 |
| torch.compile FP32 | 4.374 | 9.365 | 17.076 | 20.129 | 6.1e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.461 | — | 6.237 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.520 | — | 10.552 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.397 | 14.928 | 59.835 | 0.550 | 1e-07 | 1e-07 | — |
| JAX jit TF32 | 1.800 | — | 18.563 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,525.626 | 2,680.838 | 7,206.463 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 3,185.206 | 1,206.347 | 4,391.553 | 13 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,083.621 | 2,619.646 | 4,703.268 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,378.869 | 2,253.982 | 4,632.851 | 15 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,480.003 | 0.000 | 3,480.003 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,011.340 | 0.000 | 2,011.340 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.906 | 73.727 | 0.036 | 0.106 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.607 | 96.356 | 5.413 | 2.798 | 1.5e-07 | 1.8e-07 | 186 |
| Parakeet par.nn.Module FP32 | 12.013 | 96.879 | 4.591 | 3.142 | 1.6e-07 | 1.8e-07 | 211 |
| Parakeet NumPy functional TF32 | 5.553 | Not run on this backend | 5.992 | — | 7.8e-05 | — | 194 |
| Parakeet par.nn.Module TF32 | 5.828 | Not run on this backend | 4.073 | — | 7.8e-05 | — | 219 |
| torch.compile FP32 | 10.674 | 50.493 | 13.568 | 7.876 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.202 | — | 10.072 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.421 | — | 10.535 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.562 | 121.844 | 86.896 | 0.816 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.815 | — | 27.040 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 3,930.561 | 1,144.244 | 5,074.805 | 27 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,015.381 | 272.668 | 4,288.050 | 34 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,252.046 | 2,433.398 | 5,685.444 | 29 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,319.998 | 460.393 | 3,780.391 | 39 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,640.443 | 0.000 | 2,640.443 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,988.657 | 0.000 | 2,988.657 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.192 | 449.286 | 0.070 | 0.548 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 45.908 | 394.636 | 5.743 | 3.682 | 1.9e-07 | 1.4e-07 | 274 |
| Parakeet par.nn.Module FP32 | 46.719 | 390.535 | 5.677 | 3.834 | 1.9e-07 | 1.4e-07 | 303 |
| Parakeet NumPy functional TF32 | 15.676 | Not run on this backend | 5.347 | — | 8.2e-05 (4 outlier leaves) | — | 268 |
| Parakeet par.nn.Module TF32 | 19.484 | Not run on this backend | 5.391 | — | 8.2e-05 (6 outlier leaves) | — | 297 |
| torch.compile FP32 | 45.522 | 280.190 | 16.787 | 10.466 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.836 | — | 15.919 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.213 | — | 13.488 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.532 | 518.795 | 79.716 | 1.464 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.532 | — | 29.556 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,032.284 | 71.581 | 5,103.864 | 34 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 5,127.571 | 70.250 | 5,197.821 | 37 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,145.205 | 718.915 | 4,864.121 | 37 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,244.375 | 710.747 | 4,955.122 | 41 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,203.765 | 0.000 | 3,203.765 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 3,318.587 | 0.000 | 3,318.587 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.14/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.136 | 387.423 | 1.265 | 2.103 |
| Parakeet (2D comprehension) | 5.261 | 371.148 | 0.376 | 0.563 |
| PyTorch (CUDA eager) | 98.959 | — | 0.151 | — |
| PyTorch (CUDA torch.compile) | 28.493 | — | 3.846 | — |
| JAX (CUDA jit) | 13.361 | — | 12.015 | — |
| Numba (parallel) | — | 306.651 | — | 1.154 |
| PyTorch (shifted stencil) | — | 3,903.105 | — | 3.926 |
| PyTorch (torch.compile) | — | 1,215.930 | — | 15.730 |
| JAX (jit shifted stencil) | — | 913.558 | — | 1.241 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 1,082.268 | 164.097 | 1,246.366 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 207.477 | 160.023 | 367.501 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,717.071 | 0.000 | 1,717.071 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 185.862 | 0.000 | 185.862 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.615 | 118.090 | 1.996 | 0.574 |
| Parakeet (online parfor, O(N) mem) | 424.241 | 192.187 | 0.920 | 0.677 |
| PyTorch (CUDA eager) | 15.784 | — | 0.227 | — |
| PyTorch (CUDA torch.compile) | 3.264 | — | 0.700 | — |
| JAX (CUDA jit) | 5.167 | — | 0.703 | — |
| Numba (parallel online) | — | 302.836 | — | 1.894 |
| PyTorch (cdist + logsumexp) | — | 144.419 | — | 0.150 |
| PyTorch (torch.compile) | — | 55.290 | — | 1.052 |
| JAX (jit + logsumexp) | — | 73.986 | — | 0.202 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,280.881 | 697.070 | 1,977.950 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 227.295 | 205.945 | 433.240 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 452.577 | 0.000 | 452.577 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 493.805 | 0.000 | 493.805 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.576 | 62.257 | 0.187 | 0.204 |
| Parakeet (NumPy vectorized) | 6.680 | 61.141 | 0.341 | 0.323 |
| PyTorch (CUDA eager) | 454.414 | — | 0.465 | — |
| PyTorch (CUDA torch.compile) | 20.230 | — | 1.258 | — |
| JAX (CUDA jit) | 11.042 | — | 0.240 | — |
| Numba (parallel) | — | 363.713 | — | 0.807 |
| PyTorch (vectorized RK4) | — | 4,333.004 | — | 4.444 |
| PyTorch (torch.compile) | — | 62.186 | — | 1.589 |
| JAX (jit + fori_loop) | — | 441.202 | — | 0.523 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 87.914 | 89.417 | 177.331 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 171.433 | 158.483 | 329.916 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 141.215 | 0.000 | 141.215 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 259.464 | 0.000 | 259.464 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.879 | 37.692 | 0.625 | 0.267 |
| Parakeet (par.value_and_grad) | 30.390 | 39.195 | 0.571 | 1.615 |
| Parakeet (closed-form grad) | 27.185 | 38.158 | 0.409 | 0.283 |
| PyTorch (CUDA autograd) | 36.766 | — | 0.097 | — |
| PyTorch (CUDA torch.compile) | 13.285 | — | 3.398 | — |
| JAX (CUDA jit + value_and_grad) | 8.305 | — | 1.012 | — |
| NumPy (vectorized GD) | — | 172.798 | — | 0.167 |
| Numba (parallel) | — | 290.614 | — | 1.315 |
| PyTorch (autograd GD) | — | 87.643 | — | 0.093 |
| PyTorch (torch.compile) | — | 60.550 | — | 1.539 |
| JAX (jit + value_and_grad) | — | 352.188 | — | 0.442 |
| scikit-learn (L-BFGS solver) | — | 96.958 | — | 0.186 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 217.248 | 383.809 | 601.056 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 240.561 | 291.285 | 531.846 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 193.871 | 179.937 | 373.807 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 227.244 | 0.000 | 227.244 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 1,574.395 | 0.000 | 1,574.395 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 245.143 | 0.000 | 245.143 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.789 | 7.267 | 0.315 | 1.042 |
| Parakeet (comprehension) | 4.079 | 7.687 | 0.298 | 0.141 |
| JAX (sorted segment sum) | 7.933 | — | 0.211 | — |
| CuPy (CSR SpMV) | 6.531 | — | 9.802 | — |
| PyTorch (CUDA sparse CSR mm) | 3.274 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 7.478 | — | 0.163 |
| SciPy (scipy.sparse CSR) | — | 53.285 | — | 0.060 |
| Numba (parallel) | — | 35.260 | — | 1.212 |
| PyTorch (sparse CSR mm) | — | 9.242 | — | 0.111 |
| JAX (jit segment_sum) | — | 83.391 | — | 0.147 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 192.569 | 108.722 | 301.291 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 188.101 | 97.268 | 285.369 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 911.284 | 0.000 | 911.284 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 131.646 | 0.000 | 131.646 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 152.674 | 0.000 | 152.674 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.645 | 2.203 | 0.418 | 0.170 |
| JAX (batched anti-diagonals) | 4.667 | 60.801 | 0.145 | 0.135 |
| PyTorch (CUDA anti-diagonals) | 78.789 | — | 0.103 | — |
| PyTorch (CUDA torch.compile) | 9.990 | — | 1.852 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.524 | — | 0.189 |
| Numba (parallel) | — | 1.687 | — | 0.707 |
| NumPy (anti-diagonal batched) | — | 534.012 | — | 0.539 |
| PyTorch (anti-diagonal batched) | — | 119.849 | — | 0.122 |
| PyTorch (torch.compile) | — | 12.584 | — | 2.450 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 204.831 | 207.323 | 412.154 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 166.094 | 0.000 | 166.094 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 134.484 | 0.000 | 134.484 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.182 | 0.592 | 0.483 | 0.212 |
| JAX (jit + lax.scan) | 3.627 | 26.138 | 0.316 | 0.113 |
| PyTorch (CUDA batched vectorized) | 15.228 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.160 | — | 1.329 | — |
| NumPy (batched vectorized) | — | 470.424 | — | 0.483 |
| Numba (parallel) | — | 1.559 | — | 1.407 |
| PyTorch (batched vectorized) | — | 39.143 | — | 0.038 |
| PyTorch (torch.compile) | — | 21.809 | — | 0.829 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 216.613 | 258.903 | 475.516 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 209.522 | 0.000 | 209.522 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.943 | 45.002 | 2.018 | 1.602 |
| Parakeet (comprehension) | 0.935 | 41.441 | 0.178 | 0.121 |
| Parakeet (par.map) | 0.933 | 40.907 | 0.183 | 0.124 |
| PyTorch (eager) | 7.529 | 564.359 | 0.080 | 0.621 |
| PyTorch (torch.compile) | 1.006 | 22.466 | 3.616 | 2.145 |
| JAX (jit) | 1.164 | 46.420 | 0.224 | 0.119 |
| Parakeet (loop, 1T) | Not run on this backend | 41.094 | — | 0.123 |
| NumPy (broadcast) | — | 1,794.082 | — | 1.810 |
| Numba (parallel) | — | 43.779 | — | 0.826 |
| Numba (1T) | — | 910.260 | — | 1.103 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,900.943 | 103.942 | 2,004.885 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 78.482 | 95.212 | 173.694 | 0 | 0 |
    | Parakeet (par.map) | A100 | 79.617 | 99.180 | 178.797 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,427.654 | 0.000 | 1,427.654 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 86.235 | 0.000 | 86.235 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 89.359 | 0.000 | 89.359 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 88.262 | 0.000 | 88.262 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.241 | 54.133 | 0.165 | 0.056 |
| Parakeet (comprehension) | 1.381 | 54.144 | 0.213 | 0.141 |
| PyTorch (eager) | 345.182 | 14,214.871 | 0.378 | 14.376 |
| PyTorch (torch.compile) | 58.996 | 3,582.376 | 0.741 | 4.461 |
| JAX (jit) | 61.856 | 1,619.676 | 0.166 | 1.636 |
| Parakeet (loop, 1T) | Not run on this backend | 1,709.173 | — | 1.797 |
| NumPy (vectorized) | — | 30,039.850 | — | 29.910 |
| Numba (parallel) | — | 127.886 | — | 0.832 |
| Numba (1T) | — | 1,657.755 | — | 1.821 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 77.566 | 82.785 | 160.350 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 124.584 | 82.277 | 206.861 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 83.829 | 0.000 | 83.829 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 67.360 | 0.000 | 67.360 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.370 | 2.278 | 0.329 | 0.003 |
| Parakeet (NumPy) | 0.384 | 5.552 | 0.328 | 0.125 |
| Parakeet (comprehension) | 0.432 | 5.487 | 0.326 | 0.137 |
| PyTorch (eager) | 16.934 | 2,228.188 | 0.031 | 2.243 |
| PyTorch (torch.compile) | 2.141 | 61.297 | 7.330 | 3.732 |
| JAX (jit) | 2.080 | 3,909.042 | 0.227 | 3.973 |
| Parakeet (loop, 1T) | Not run on this backend | 161.129 | — | 0.347 |
| NumPy (broadcast) | — | 7,559.197 | — | 7.575 |
| Numba (parallel) | — | 15.658 | — | 0.429 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 107.406 | 217.388 | 324.794 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 112.945 | 210.688 | 323.633 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 127.308 | 194.539 | 321.847 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 117.922 | 0.000 | 117.922 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 129.515 | 0.000 | 129.515 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 170.204 | 0.000 | 170.204 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.961 | 6.796 | 0.342 | 0.197 |
| Parakeet (par.parfor) | 2.119 | 6.871 | 0.291 | 0.182 |
| Parakeet (comprehension) | 2.166 | 6.762 | 0.302 | 0.187 |
| PyTorch (eager) | 8.269 | 247.663 | 0.009 | 0.250 |
| PyTorch (torch.compile) | 1.662 | 3.391 | 0.709 | 0.755 |
| JAX (jit) | 9.030 | 327.639 | 0.104 | 0.368 |
| Parakeet (loop, 1T) | Not run on this backend | 64.291 | — | 0.230 |
| NumPy (slicing) | — | 488.537 | — | 0.512 |
| Numba (parallel) | — | 5.535 | — | 0.429 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 141.488 | 194.120 | 335.608 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 133.409 | 151.331 | 284.740 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 139.261 | 156.720 | 295.981 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 187.366 | 0.000 | 187.366 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 172.696 | 0.000 | 172.696 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 177.512 | 0.000 | 177.512 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 164.617 | 0.000 | 164.617 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.163 | 15.556 | 0.282 | 0.008 |
| Parakeet (SciPy lfilter) | 63.941 | 17.083 | 0.365 | 0.101 |
| PyTorch (parallel scan) | 2.104 | 45.046 | 0.080 | 0.038 |
| PyTorch (torch.compile) | 1.500 | 20.263 | 1.863 | 1.475 |
| JAX (associative_scan) | 3.761 | 86.879 | 1.705 | 0.610 |
| Parakeet (1T) | Not run on this backend | 170.376 | — | 0.253 |
| SciPy (lfilter) | — | 221.607 | — | 0.221 |
| Numba (1T) | — | 152.982 | — | 0.263 |
| Numba (parallel) | — | 102.166 | — | 0.989 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 74.212 | 202.687 | 276.899 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 86.503 | 199.429 | 285.932 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 90.323 | 0.000 | 90.323 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 83.507 | 0.000 | 83.507 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.919 | 29.722 | 0.603 | 0.273 |
| Parakeet (comprehension) | 2.913 | 30.620 | 0.734 | 0.273 |
| PyTorch (cdist + scatter) | 4.916 | 217.412 | 0.028 | 0.184 |
| PyTorch (torch.compile) | 2.070 | 131.514 | 1.919 | 1.698 |
| JAX (jit) | 4.968 | 42.440 | 0.601 | 0.089 |
| Parakeet (loop, 1T) | Not run on this backend | 387.436 | — | 0.539 |
| NumPy (matmul + add.at) | — | 696.293 | — | 0.689 |
| Numba (parallel) | — | 47.923 | — | 2.301 |
| scikit-learn (KMeans, 1 iter) | — | 156.426 | — | 0.172 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 268.123 | 324.916 | 593.039 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 272.841 | 451.998 | 724.838 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 240.403 | 0.000 | 240.403 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 240.344 | 0.000 | 240.344 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 151.073 | 0.000 | 151.073 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.14/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.788 | 0.455 | 0.465 | 0.236 |
| Parakeet (Biotite sequences to score) | 14.136 | 2.333 | 0.604 | 0.344 |
| CuPy RawKernel (Gotoh affine DP) | 6.419 | — | 0.112 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.874 | — | 0.656 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.628 | — | 0.549 |
| Biopython (C PairwiseAligner) | — | 13.228 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.257 | — | 0.022 |
| parasail (C SIMD) | — | 9.598 | — | 0.010 |
| Numba (parallel) | — | 0.327 | — | 1.110 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 268.597 | 181.292 | 449.889 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 395.179 | 187.756 | 582.936 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 234.322 | 0.000 | 234.322 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 653.665 | 0.000 | 653.665 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 530.622 | 0.000 | 530.622 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 340.395 | 0.000 | 340.395 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.575 | 0.272 | 0.505 | 0.935 |
| Parakeet (list[str] to result) | 2.285 | 0.676 | 0.481 | 0.174 |
| Parakeet (pandas Arrow strings to result) | 2.245 | 0.692 | 0.253 | 0.172 |
| CuPy RawKernel (Myers 64-bit) | 0.259 | — | 0.161 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.643 | — | 0.144 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.692 | — | 0.127 |
| edlib (C++ Myers) | — | 6.227 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.803 | — | 0.005 |
| Numba (parallel) | — | 0.137 | — | 1.511 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 307.680 | 184.328 | 492.009 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 258.948 | 213.029 | 471.977 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 242.427 | 1.275 | 243.702 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 831.918 | 0.000 | 831.918 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 137.997 | 0.000 | 137.997 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 122.815 | 0.000 | 122.815 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 172.205 | 0.000 | 172.205 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 169.641 | 0.000 | 169.641 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.208 | 1.050 | 0.750 | 0.888 |
| PyTorch (float32) | 0.884 | 51.877 | 0.141 | 0.056 |
| PyTorch (torch.compile float32) | 0.829 | 27.982 | 3.133 | 2.039 |
| JAX (jit float32) | 0.415 | 10.560 | 1.680 | 0.072 |
| Parakeet (tiled, 1T) | Not run on this backend | 13.227 | — | 0.301 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.318 | — | 0.115 |
| RDKit (C++ BulkTanimoto) | — | 288.131 | — | 0.291 |
| Numba (parallel) | — | 5.994 | — | 0.674 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 150.421 | 593.033 | 743.454 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 885.209 | 0.000 | 885.209 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 286.107 | 0.000 | 286.107 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 88.826 | 0.000 | 88.826 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.591 | 0.344 | 2.986 | 1.207 |
| Parakeet (comprehension) | 0.656 | 0.428 | 3.099 | 1.226 |
| Parakeet (Biotite atoms to result) | 2.355 | 1.145 | 2.897 | 1.180 |
| PyTorch (batched SVD) | 2.429 | 7.543 | 0.895 | 0.010 |
| JAX (jit batched SVD) | 1.445 | 3.205 | 0.940 | 0.130 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.955 | — | 2.353 |
| NumPy (batched SVD) | — | 24.355 | — | 0.027 |
| Biotite (batched f32) | — | 22.189 | — | 0.024 |
| Numba (parallel) | — | 0.296 | — | 3.255 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 679.241 | 2,292.024 | 2,971.265 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 697.396 | 2,387.032 | 3,084.428 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 742.426 | 2,131.885 | 2,874.311 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 1,205.098 | 0.000 | 1,205.098 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 1,223.602 | 0.000 | 1,223.602 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 2,337.695 | 0.000 | 2,337.695 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,174.599 | 0.000 | 1,174.599 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.470 | 3.777 | 0.324 | 0.143 |
| PyTorch (scatter_add) | 0.289 | 18.325 | 0.006 | 0.017 |
| JAX (jit scatter) | 0.459 | 24.984 | 0.064 | 0.062 |
| Parakeet (scatter, 1T) | Not run on this backend | 38.615 | — | 0.144 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.317 | — | 0.128 |
| NumPy (6× bincount) | — | 46.780 | — | 0.051 |
| Numba (1T) | — | 18.833 | — | 0.219 |
| Numba (parallel) | — | 11.463 | — | 1.739 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 122.737 | 195.491 | 318.228 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 135.013 | 0.000 | 135.013 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 100.369 | 0.000 | 100.369 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 99.880 | 0.000 | 99.880 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.138 | 0.565 | 0.388 | 0.165 |
| Parakeet (par.parfor) | 0.145 | 0.395 | 0.275 | 0.172 |
| Parakeet (NumPy) | 0.317 | 0.951 | 1.012 | 0.673 |
| Parakeet (Biotite atoms to result) | 2.747 | 1.468 | 1.932 | 0.948 |
| PyTorch (vectorized) | 0.481 | 276.005 | 0.006 | 0.265 |
| PyTorch (torch.compile) | 0.122 | 17.994 | 1.934 | 1.564 |
| JAX (jit) | 0.234 | 1.920 | 0.428 | 0.091 |
| Parakeet (loop, 1T) | Not run on this backend | 11.218 | — | 0.180 |
| NumPy (broadcast) | — | 35.686 | — | 0.045 |
| Biotite (dihedral) | — | 37.666 | — | 0.038 |
| Numba (parallel) | — | 5.998 | — | 0.788 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 224.898 | 156.270 | 381.169 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 145.540 | 123.490 | 269.029 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 634.428 | 363.395 | 997.822 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,385.757 | 527.205 | 1,912.962 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 169.985 | 0.000 | 169.985 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 162.444 | 0.000 | 162.444 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 670.102 | 0.000 | 670.102 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 167.380 | 0.000 | 167.380 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 943.358 | 0.000 | 943.358 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.004 | 0.956 | 0.398 | 0.099 |
| Parakeet (filter_pairs) | 1.930 | 1.732 | 0.392 | 0.088 |
| Parakeet (Biotite atoms to result) | 4.144 | 2.122 | 0.306 | 0.107 |
| PyTorch (cdist + nonzero) | 1.098 | 87.131 | 0.045 | 0.080 |
| JAX (jit pairwise + nonzero) | 6.763 | 195.846 | 1.269 | 0.531 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.609 | — | 0.293 |
| Parakeet (loop, 1T) | Not run on this backend | 18.539 | — | 0.175 |
| SciPy (cKDTree.query_pairs) | — | 5.355 | — | 0.006 |
| Biotite (CellList) | — | 6.867 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 24.053 | — | 1.382 |
| SciPy (cdist full matrix) | — | 104.605 | — | 0.108 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 122.735 | 270.079 | 392.814 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 131.833 | 253.573 | 385.406 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 139.355 | 156.801 | 296.156 | 2 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 291.458 | 0.000 | 291.458 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 97.321 | 0.000 | 97.321 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 85.393 | 0.000 | 85.393 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 154.852 | 0.000 | 154.852 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 102.091 | 0.000 | 102.091 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 12.402 | 3.535 | 0.446 | 0.126 |
| Parakeet (FASTQ text pairs to result) | 20.886 | 7.897 | 0.332 | 0.129 |
| CuPy RawKernel (rolling 21-mer) | 0.680 | — | 1.224 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 4.331 | — | 0.144 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 39.207 | — | 0.266 |
| Numba (parallel rolling) | — | 89.638 | — | 2.710 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 157.084 | 267.794 | 424.878 | 1 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 168.054 | 134.136 | 302.189 | 5 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 119.609 | 0.000 | 119.609 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 137.433 | 0.000 | 137.433 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 211.286 | 0.000 | 211.286 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 118.205 | 0.000 | 118.205 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.431 | 0.516 | 0.815 | 0.346 |
| Parakeet (list[str] to result) | 8.360 | 1.525 | 0.221 | 0.150 |
| CuPy RawKernel (unitig scoring) | 3.403 | — | 0.226 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.795 | — | 0.379 |
| Numba (same unitig scoring, parallel) | — | 11.998 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 457.461 | 337.689 | 795.150 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 84.798 | 122.620 | 207.419 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 340.952 | 0.000 | 340.952 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 363.897 | 0.000 | 363.897 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 145.995 | 0.000 | 145.995 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 10.966 | 5.056 | 0.919 | 0.375 |
| Parakeet (list[str] to abundance) | 30.966 | 16.516 | 0.773 | 0.438 |
| CuPy RawKernel (rolling EC + EM) | 5.043 | — | 1.155 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 54.067 | — | 0.387 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 71.202 | — | 0.456 |
| Numba (parallel EC + EM) | — | 9.071 | — | 4.274 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 599.728 | 290.690 | 890.418 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 564.533 | 155.796 | 720.328 | 11 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 366.612 | 0.000 | 366.612 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 329.546 | 0.000 | 329.546 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 374.587 | 0.000 | 374.587 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 413.597 | 0.000 | 413.597 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.208 | 1.417 | 2.842 | 0.765 |
| CuPy RawKernel (partition + assemble + translate) | 10.134 | — | 0.426 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.434 | — | 1.827 |
| Parakeet (1T) | Not run on this backend | 22.071 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.972 | — | 9.686 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,883.399 | — | 1.889 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,992.645 | 461.841 | 2,454.487 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,715.371 | 0.000 | 1,715.371 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 759.115 | 0.000 | 759.115 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 0.721 | 2.304 | 0.598 | 0.936 |
| Parakeet (pandas, dense keys) | 0.771 | 2.909 | 0.468 | 0.329 |
| Parakeet (SeriesGroupBy .agg) | 0.790 | 2.925 | 0.159 | 0.219 |
| Parakeet (pandas, dynamic keys) | 2.586 | 5.120 | 0.665 | 0.368 |
| Parakeet (direct pd.DataFrame) | 21.614 | 5.675 | 0.332 | 0.246 |
| cuDF (GPU) | 9.701 | — | 0.120 | — |
| pandas (eager) | — | 144.461 | — | 0.148 |
| Polars | — | 19.038 | — | 0.040 |
| DuckDB | — | 6.338 | — | 0.012 |
| Numba (parallel) | — | 17.993 | — | 1.909 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 254.467 | 328.064 | 582.531 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 148.077 | 312.221 | 460.297 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 150.214 | 1.547 | 151.760 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 291.457 | 357.300 | 648.757 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 292.900 | 4.273 | 297.173 | 24 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 827.705 | 0.000 | 827.705 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 321.818 | 0.000 | 321.818 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 212.763 | 0.000 | 212.763 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 355.588 | 0.000 | 355.588 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 236.924 | 0.000 | 236.924 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.743 | 7.745 | 1.498 | 1.549 |
| Parakeet (direct pd.DataFrame) | 30.227 | 8.242 | 1.199 | 0.841 |
| cuDF (GPU) | 7.869 | — | 0.017 | — |
| pandas (eager) | — | 198.549 | — | 0.205 |
| Polars | — | 22.022 | — | 0.024 |
| DuckDB | — | 7.003 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,139.205 | 329.646 | 1,468.850 | 12 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,137.476 | 5.740 | 1,143.216 | 34 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,532.733 | 0.000 | 1,532.733 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 825.781 | 0.000 | 825.781 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.945 | 5.131 | 0.663 | 0.279 |
| Parakeet (direct pd.DataFrame) | 19.773 | 7.122 | 0.438 | 0.265 |
| cuDF (GPU) | 17.477 | — | 0.053 | — |
| pandas (eager) | — | 60.917 | — | 0.069 |
| Polars | — | 20.506 | — | 0.049 |
| DuckDB | — | 6.027 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 384.781 | 233.568 | 618.349 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 380.848 | 3.418 | 384.266 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 262.882 | 0.000 | 262.882 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 248.076 | 0.000 | 248.076 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.506 | 9.217 | 0.201 | 0.091 |
| Parakeet (direct pd.DataFrame) | 22.226 | 10.227 | 0.154 | 0.086 |
| pandas (eager) | — | 39.552 | — | 0.047 |
| Polars | — | 19.679 | — | 0.029 |
| DuckDB | — | 34.552 | — | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 104.254 | 89.590 | 193.843 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 105.018 | 0.893 | 105.911 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 78.399 | 0.000 | 78.399 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 71.846 | 0.000 | 71.846 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.844 | 4.095 | 0.696 | 0.272 |
| Parakeet (direct pd.Series) | 35.368 | 3.679 | 0.307 | 0.271 |
| cuDF (GPU) | 9.955 | — | 0.076 | — |
| pandas (eager) | — | 207.674 | — | 0.199 |
| Polars | — | 99.998 | — | 0.141 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 435.893 | 252.454 | 688.347 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 194.060 | 2.643 | 196.702 | 7 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 264.049 | 0.000 | 264.049 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 263.569 | 0.000 | 263.569 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.537 | 10.804 | 0.635 | 0.283 |
| Parakeet (direct pd.Series) | 43.390 | 11.007 | 0.316 | 0.271 |
| cuDF (GPU) | 18.678 | — | 4.441 | — |
| pandas (eager) | — | 342.119 | — | 0.345 |
| Polars | — | 67.514 | — | 0.079 |
| Numba (1T) | — | 79.555 | — | 0.264 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 165.206 | 455.256 | 620.462 | 1 | 0 |
    | Parakeet (direct pd.Series) | A100 | 167.847 | 2.818 | 170.665 | 6 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 264.246 | 0.000 | 264.246 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 253.687 | 0.000 | 253.687 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.412 | 1.427 | 0.236 | 0.101 |
| Parakeet (direct pd.Series Arrow) | 10.419 | 1.602 | 0.133 | 0.090 |
| cuDF (GPU) | 2.351 | — | 0.008 | — |
| pandas (eager, object str) | — | 87.458 | — | 0.092 |
| pandas (eager, pyarrow str) | — | 90.541 | — | 0.102 |
| Polars | — | 103.302 | — | 0.113 |
| PyArrow (compute) | — | 83.467 | — | 0.086 |
| DuckDB | — | 84.758 | — | 0.086 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 115.849 | 114.183 | 230.032 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 115.283 | 0.565 | 115.847 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 97.218 | 0.000 | 97.218 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 85.666 | 0.000 | 85.666 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 39.280 | 29.004 | 0.546 | 0.251 |
| Parakeet (direct pd.Series Float64) | 56.102 | 30.666 | 0.273 | 0.162 |
| cuDF (GPU) | 8.784 | — | 0.020 | — |
| pandas (eager) | — | 302.186 | — | 0.306 |
| Polars | — | 64.794 | — | 0.088 |
| DuckDB | — | 107.262 | — | 0.136 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 170.699 | 312.569 | 483.268 | 3 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 173.637 | 2.145 | 175.782 | 12 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 216.503 | 0.000 | 216.503 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 124.863 | 0.000 | 124.863 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.597 | 7.937 | 0.330 | 0.140 |
| Parakeet (direct pd.DataFrame) | 18.211 | 8.138 | 0.193 | 0.134 |
| cuDF (GPU) | 11.883 | — | 0.607 | — |
| pandas (eager) | — | 220.083 | — | 0.222 |
| Polars | — | 262.637 | — | 0.280 |
| DuckDB | — | 11.478 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 166.234 | 157.272 | 323.506 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 166.707 | 0.664 | 167.370 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 129.149 | 0.000 | 129.149 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 123.508 | 0.000 | 123.508 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.228 | 0.857 | 0.173 | 0.115 |
| PyTorch (eager) | 0.755 | 67.773 | 0.047 | 0.078 |
| PyTorch (torch.compile) | 0.141 | 8.991 | 3.473 | 2.068 |
| JAX (jit) | 0.277 | 1.095 | 0.273 | 0.036 |
| Python class + NumPy (eager) | — | 81.050 | — | 0.081 |
| Numba (parallel) | — | 6.022 | — | 0.522 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 75.900 | 93.090 | 168.990 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 112.028 | 0.000 | 112.028 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.373 | 2.017 | 0.153 | 0.083 |
| Parakeet (Alphabet LUT) | 0.406 | 0.983 | 0.150 | 0.120 |
| Parakeet (loop) | 0.187 | 0.418 | 0.163 | 0.106 |
| PyTorch (eager) | 0.984 | 45.810 | 0.059 | 0.067 |
| PyTorch (torch.compile) | 0.187 | 8.944 | 0.427 | 0.751 |
| JAX (jit) | 0.226 | 51.113 | 0.163 | 0.064 |
| NumPy (broadcast) | — | 55.291 | — | 0.053 |
| Numba (parallel) | — | 5.982 | — | 0.359 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 69.892 | 79.881 | 149.773 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 71.802 | 74.904 | 146.706 | 0 | 0 |
    | Parakeet (loop) | A100 | 72.579 | 87.518 | 160.097 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 78.083 | 0.000 | 78.083 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 117.558 | 0.000 | 117.558 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 102.223 | 0.000 | 102.223 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.077 | 3.278 | 1.508 | 0.794 |
| Parakeet (native pandas inputs) | 6.449 | 3.492 | 0.008 | 0.004 |
| cuDF (GPU) | 23.100 | — | 0.027 | — |
| pandas (eager) | — | 3.062 | — | 0.005 |
| Polars | — | 6.580 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,176.378 | 297.622 | 1,473.999 | 15 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 787.312 | 0.000 | 787.312 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.175 | 0.354 | 0.207 | 0.123 |
| Parakeet (native pandas inputs) | 9.130 | 0.513 | 0.011 | 0.001 |
| cuDF (GPU) | 26.924 | — | 0.027 | — |
| pandas (eager) | — | 8.220 | — | 0.012 |
| Polars | — | 1.199 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 140.710 | 53.568 | 194.277 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 120.937 | 0.000 | 120.937 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.415 | 1.982 | 0.260 | 0.073 |
| Parakeet (native pandas input) | 22.415 | 2.637 | 0.033 | 0.003 |
| cuDF (GPU) | 4.186 | — | 0.006 | — |
| pandas (eager) | — | 59.347 | — | 0.089 |
| Polars | — | 3.368 | — | 0.004 |
| DuckDB | — | 11.733 | — | 0.016 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 93.703 | 159.538 | 253.241 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 68.844 | 0.000 | 68.844 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.595 | 0.391 | 0.592 | 0.305 |
| Parakeet (native categorical input) | 5.403 | 0.635 | 0.021 | 0.001 |
| cuDF (GPU) | 5.506 | — | 0.010 | — |
| pandas (eager) | — | 32.148 | — | 0.037 |
| Polars | — | 0.724 | — | 0.002 |
| DuckDB | — | 18.789 | — | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 442.300 | 129.010 | 571.310 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 301.758 | 0.000 | 301.758 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.289 | 1.012 |
| Parakeet (comprehension) | 0.168 | 0.246 |
| Parakeet (par.* combinators) | 0.248 | 0.259 |
| Parakeet (par.map) | 0.202 | 0.249 |
| Parakeet (for loop) | 0.210 | 0.252 |
| Numba (parallel) | 0.032 | 0.713 |
| Faiss (IndexFlatL2) | 0.079 | 0.001 |
| SciPy (cKDTree) | 2.139 | 0.003 |
| scikit-learn (brute) | 2.872 | 0.010 |
| PyKeOps | 0.063 | 5.307 |
| NumPy | 7.057 | 0.009 |
| PyTorch (cdist) | 60.891 | 0.049 |
| torch.compile | 0.087 | 2.994 |
| PyTorch (blocked GEMM) | 57.583 | 0.039 |
| torch.compile (blocked GEMM) | 14.996 | 0.117 |
| JAX jit (blocked GEMM) | 0.305 | 0.075 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 909.676 | 0.000 | 909.676 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 244.929 | 0.000 | 244.929 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 257.045 | 0.000 | 257.045 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 247.393 | 0.000 | 247.393 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 250.526 | 0.000 | 250.526 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.850 | 1.679 |
| Parakeet (par.nn helpers) | 0.866 | 0.084 |
| Parakeet (comprehension) | 0.885 | 0.264 |
| Parakeet (par.* combinators) | 0.873 | 0.080 |
| Parakeet (for loop) | 0.452 | 0.166 |
| Numba (parallel) | 5.995 | 1.136 |
| PyKeOps | 4.089 | 5.359 |
| SciPy (cdist) | 1.295 | 0.004 |
| NumPy | 7.948 | 0.008 |
| PyTorch (cdist) | 73.010 | 0.083 |
| torch.compile | 20.997 | 0.987 |
| PyTorch (blocked GEMM) | 65.775 | 0.073 |
| torch.compile (blocked GEMM) | 20.999 | 0.145 |
| JAX jit (blocked GEMM) | 0.784 | 0.053 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 1,676.610 | 0.000 | 1,676.610 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 82.069 | 0.000 | 82.069 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 261.806 | 0.000 | 261.806 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 77.292 | 0.000 | 77.292 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 164.389 | 0.000 | 164.389 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.031 | 0.034 |
| Parakeet (comprehension) | 0.994 | 0.002 |
| Parakeet (par.* combinators) | 1.092 | 0.001 |
| Parakeet (par.map) | 1.070 | 0.003 |
| Parakeet (for loop) | 1.043 | 0.001 |
| Numba (parallel) | 11.223 | 0.007 |
| Faiss (IndexFlatL2) | 5.997 | 0.007 |
| SciPy (cKDTree) | 8.838 | 0.010 |
| scikit-learn (brute) | 104.268 | 0.115 |
| PyKeOps | 5.998 | 5.305 |
| NumPy | 301.281 | 0.302 |
| PyTorch (cdist) | 80.376 | 0.060 |
| torch.compile | 0.449 | 0.896 |
| PyTorch (blocked GEMM) | 294.009 | 0.267 |
| torch.compile (blocked GEMM) | 0.947 | 0.838 |
| JAX jit (blocked GEMM) | 3.049 | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 31.018 | 0.000 | 31.018 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.305 | 0.004 |
| Parakeet (par.nn helpers) | 2.964 | 0.004 |
| Parakeet (comprehension) | 3.055 | 0.004 |
| Parakeet (par.* combinators) | 3.136 | 0.004 |
| Parakeet (for loop) | 3.689 | 0.005 |
| Numba (parallel) | 4.977 | 0.011 |
| PyKeOps | 4.655 | 5.355 |
| SciPy (cdist) | 70.839 | 0.071 |
| NumPy | 322.991 | 0.323 |
| PyTorch (cdist) | 100.757 | 0.144 |
| torch.compile | 3.491 | 0.961 |
| PyTorch (blocked GEMM) | 357.993 | 0.321 |
| torch.compile (blocked GEMM) | 1.229 | 0.964 |
| JAX jit (blocked GEMM) | 4.072 | 0.063 |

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
| Parakeet (NumPy broadcast) | 0.663 | 0.258 |
| Parakeet (par.nn helpers) | 0.644 | 0.379 |
| Parakeet (par.* combinators) | 0.669 | 0.283 |
| Numba (parallel) | 2.035 | 0.921 |
| NumPy | 5.304 | 0.035 |
| PyTorch SDPA | 178.755 | 0.250 |
| torch.compile | 129.298 | 0.201 |
| JAX jit (causal SDPA) | 1.059 | 0.068 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 254.597 | 0.000 | 254.597 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 376.557 | 0.000 | 376.557 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 280.657 | 0.000 | 280.657 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.642 | 0.173 |
| Parakeet (par.nn helpers) | 1.480 | 0.072 |
| Parakeet (par.* combinators) | 1.485 | 0.201 |
| Numba (parallel) | 34.995 | 0.573 |
| NumPy | 2.099 | 0.008 |
| PyTorch (cross_entropy) | 14.066 | 0.024 |
| torch.compile | 0.298 | 1.036 |
| JAX jit (blocked logsumexp) | 2.161 | 0.072 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 170.388 | 0.000 | 170.388 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 69.481 | 0.000 | 69.481 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 198.485 | 0.000 | 198.485 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.139 | 0.161 |
| Parakeet (comprehension) | 0.121 | 0.155 |
| Parakeet (NumPy broadcast) | 0.133 | 0.157 |
| Parakeet (for loop) | 0.160 | 0.155 |
| Numba (parallel) | 0.104 | 1.271 |
| Numba (serial) | 0.277 | 0.289 |
| NumPy | 0.719 | 0.001 |
| PyTorch (scatter_add) | 0.634 | 0.001 |
| torch.compile | 0.622 | 0.866 |
| JAX jit (segment sum) | 0.435 | 0.054 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 158.952 | 0.000 | 158.952 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 153.706 | 0.000 | 153.706 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 155.648 | 0.000 | 155.648 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 153.498 | 0.000 | 153.498 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.14 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`6f0035ca6e70`](https://github.com/iskandr/parakeet/commit/6f0035ca6e7038d7b19025bee540c567efb12d5d).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.14/benchmarks)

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
| Parakeet (planned) | 0.162 | 0.606 | 1.369 | 1.491 |
| Parakeet (source order) | 0.164 | 0.605 | 0.132 | 0.081 |
| JAX jit (factored) | 0.189 | 1.461 | 0.306 | 0.130 |
| PyTorch (factored) | 0.103 | 0.212 | 0.069 | 0.002 |
| PyTorch (torch.compile) | 0.108 | 0.232 | 3.018 | 2.091 |
| Numba (factored) | — | 0.194 | — | 0.983 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,044.315 | 310.163 | 1,354.478 | 0 | 0 |
    | Parakeet (source order) | A100 | 125.670 | 0.592 | 126.262 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,380.077 | 0.000 | 1,380.077 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 77.979 | 0.000 | 77.979 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.110 | 0.078 | 0.452 | 0.742 |
| Parakeet (source order) | 3.457 | 0.160 | 0.362 | 0.077 |
| JAX jit (factored) | 0.123 | 0.195 | 0.179 | 0.036 |
| PyTorch (factored) | 0.068 | 0.059 | 0.028 | 0.001 |
| PyTorch (torch.compile) | 0.084 | 0.098 | 0.540 | 0.831 |
| Numba (parallel) | — | 0.031 | — | 0.606 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 101.371 | 345.109 | 446.480 | 0 | 0 |
    | Parakeet (source order) | A100 | 84.851 | 270.206 | 355.057 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 740.551 | 0.000 | 740.551 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 74.537 | 0.000 | 74.537 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.109 | 0.212 | 1.446 | 1.539 |
| Parakeet (source order) | 5.766 | 2.296 | 0.416 | 0.097 |
| JAX jit (factored) | 0.127 | 0.577 | 0.130 | 0.038 |
| PyTorch (factored) | 0.065 | 0.071 | 0.037 | 0.000 |
| PyTorch (torch.compile) | 0.068 | 0.031 | 0.421 | 0.693 |
| Numba (parallel) | — | 0.022 | — | 0.783 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,091.513 | 348.861 | 1,440.374 | 0 | 0 |
    | Parakeet (source order) | A100 | 88.569 | 318.131 | 406.700 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,537.531 | 0.000 | 1,537.531 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 92.713 | 0.000 | 92.713 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.560 | 7.849 | 0.261 | 0.321 |
| Parakeet (separate projections) | 1.574 | 6.645 | 0.147 | 0.092 |
| JAX jit (factored) | 1.617 | 20.361 | 7.580 | 0.085 |
| PyTorch (factored) | 1.353 | 12.222 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.268 | 12.183 | 0.663 | 0.726 |
| Numba (factored) | — | 12.378 | — | 0.449 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 109.733 | 3.439 | 113.172 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 126.307 | 9.148 | 135.455 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 310.371 | 0.000 | 310.371 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 81.195 | 0.000 | 81.195 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.149 | Not run on this backend | 0.223 | — |
| Parakeet (NVRTC) | 0.152 | Not run on this backend | 0.107 | — |
| JAX jit | 0.244 | 0.575 | 0.138 | 0.013 |
| PyTorch (eager) | 0.274 | 6.760 | 0.013 | 0.006 |
| PyTorch (torch.compile) | 0.106 | 0.540 | 0.554 | 0.754 |
| Parakeet (CPU) | Not run on this backend | 0.432 | — | 0.189 |
| Numba (parallel) | — | 3.753 | — | 0.602 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 78.690 | 140.767 | 219.457 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 14.312 | 90.110 | 104.422 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 187.344 | 0.000 | 187.344 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.005 | 18.191 | 1.439 | 1.114 |
| JAX jit (sorted segment reductions) | 1.224 | 33.792 | 0.377 | 0.263 |
| PyTorch (scatter_reduce + autograd) | 1.660 | 40.291 | 0.136 | 0.048 |
| Numba (parallel) | — | 7.560 | — | 1.533 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,060.975 | 362.518 | 1,423.493 | 0 | 0 |
    | Parakeet | 32-core CPU | 946.959 | 0.000 | 946.959 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.281 | 4.247 | 0.309 | 0.005 |
| JAX jit (rolling hyperplane JVP) | 4.187 | 35.579 | 0.155 | 0.127 |
| PyTorch (rolling hyperplane JVP) | 239.813 | 177.160 | 0.239 | 0.178 |
| Numba (parallel wavefront JVP) | — | 7.025 | — | 0.007 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 142.812 | 154.014 | 296.826 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.497 | 2.861 | 0.333 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.827 | 10.876 | 0.165 | 0.115 |
| PyTorch (rolling hyperplanes) | 121.967 | 87.864 | 0.217 | 0.091 |
| Numba (parallel wavefront) | — | 3.448 | — | 0.972 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 124.123 | 192.530 | 316.654 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.151 | 0.238 | 1.267 | 0.890 |
| Parakeet (Arrow input) | 19.630 | 7.540 | 0.362 | 0.157 |
| cuDF (GPU Categorical) | 4.151 | — | 0.036 | — |
| pandas Categorical | — | 1.011 | — | 0.004 |
| PyArrow (compute) | — | 375.485 | — | 0.391 |
| Polars (Categorical) | — | 6.017 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,110.446 | 121.995 | 1,232.441 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 208.838 | 118.359 | 327.197 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 785.330 | 0.000 | 785.330 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 143.961 | 0.000 | 143.961 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.136 | 0.435 | 0.230 | 0.064 |
| JAX jit (static dictionary) | 0.145 | 0.458 | 0.092 | 0.043 |
| PyTorch (static dictionary) | 0.085 | 2.781 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.079 | 5.033 | 3.004 | 2.130 |
| Numba (parallel) | — | 0.072 | — | 0.492 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 166.042 | 61.114 | 227.155 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 62.332 | 0.000 | 62.332 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.352 | 3.417 | 1.060 | 0.824 |
| JAX jit (packed gather) | 0.349 | 6.394 | 0.103 | 0.059 |
| PyTorch (packed gather) | 1.637 | 74.790 | 0.089 | 0.076 |
| PyTorch (torch.compile) | 0.280 | 2.683 | 3.145 | 2.018 |
| Numba (parallel) | — | 2.011 | — | 0.686 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 989.584 | 59.020 | 1,048.604 | 0 | 0 |
    | Parakeet | 32-core CPU | 716.936 | 0.000 | 716.936 | 0 | 0 |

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
| Parakeet | 0.347 | 1.974 | 0.279 | 0.236 |
| PyTorch matmul | 0.056 | 3,463.874 | 0.158 | 3.459 |
| torch.compile | 0.128 | 3,468.759 | 0.131 | 3.570 |
| JAX (jit) | 0.147 | 1.494 | 1.334 | 0.028 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 82.185 | 0.109 | 82.294 | 0 | 0 |
    | Parakeet | 32-core CPU | 231.522 | 0.000 | 231.522 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.314 | 0.630 | 0.102 | 0.184 |
| PyTorch matmul | 0.092 | 110.692 | 0.001 | 0.111 |
| torch.compile | 0.109 | 110.737 | 0.158 | 0.222 |
| JAX (jit) | 0.117 | 0.614 | 1.179 | 0.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 86.434 | 0.107 | 86.541 | 0 | 0 |
    | Parakeet | 32-core CPU | 180.939 | 0.000 | 180.939 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.335 | 1.962 | 0.165 | 0.153 |
| PyTorch matmul | 0.051 | 2.691 | 0.131 | 0.011 |
| torch.compile | 0.109 | 2.734 | 0.125 | 0.087 |
| JAX (jit) | 0.139 | 0.983 | 1.310 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 17.107 | 0.093 | 17.199 | 0 | 0 |
    | Parakeet | 32-core CPU | 149.582 | 0.000 | 149.582 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.326 | 0.454 | 0.029 | 0.105 |
| PyTorch matmul | 0.090 | 0.315 | 0.001 | 0.001 |
| torch.compile | 0.107 | 0.346 | 0.151 | 0.102 |
| JAX (jit) | 0.126 | 0.356 | 0.983 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 19.954 | 0.099 | 20.053 | 0 | 0 |
    | Parakeet | 32-core CPU | 102.528 | 0.000 | 102.528 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.629 | 3.221 | 0.003 | 0.855 |
| PyTorch eager | 0.495 | 4.856 | 0.001 | 0.003 |
| torch.compile | 0.462 | 1.418 | 1.347 | 1.577 |
| JAX (jit value_and_grad) | 0.214 | 1.876 | 0.203 | 0.067 |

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
| Parakeet (native module) | 6.763 | 15.429 | 6.060 | 2.676 |
| PyTorch eager | 6.820 | 7.989 | 0.008 | 0.009 |
| torch.compile | 2.885 | 3.486 | 5.414 | 3.804 |
| JAX (jit value_and_grad) | 1.250 | 14.840 | 61.176 | 0.626 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 821.135 | 821.135 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.498 | 2.600 | 2.715 | 1.714 |
| PyTorch eager | 0.251 | 0.655 | 0.089 | 0.006 |
| torch.compile | 0.269 | 0.792 | 4.111 | 2.880 |
| JAX (jit) | 0.368 | 0.913 | 8.940 | 0.034 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,147.996 | 464.924 | 2,612.920 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,607.770 | 0.000 | 1,607.770 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.667 | 1.360 | 1.386 | 0.910 |
| Parakeet (resident arrays) | 0.291 | 1.101 | 0.097 | 0.138 |
| xarray with CuPy | 0.777 | — | 0.299 | — |
| JAX (jit) | 0.206 | 35.028 | 0.435 | 0.081 |
| PyTorch (eager) | 0.487 | 12.623 | 0.041 | 0.021 |
| PyTorch (torch.compile) | 0.163 | 0.943 | 4.135 | 2.300 |
| xarray with NumPy | — | 66.824 | — | 0.068 |
| Numba (parallel) | — | 4.343 | — | 0.868 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,029.746 | 326.801 | 1,356.548 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 92.726 | 0.838 | 93.564 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 795.702 | 0.000 | 795.702 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 135.481 | 0.000 | 135.481 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.854 | 1.994 | 0.820 | 0.315 |
| Parakeet (resident arrays) | 0.194 | 0.148 | 0.241 | 0.124 |
| xarray with CuPy | 1.374 | — | 0.162 | — |
| JAX (jit) | 0.120 | 1.230 | 0.277 | 0.037 |
| PyTorch (eager) | 0.154 | 0.709 | 0.077 | 0.002 |
| PyTorch (torch.compile) | 0.060 | 0.866 | 1.215 | 0.811 |
| xarray with NumPy | — | 28.233 | — | 0.041 |
| Numba (parallel) | — | 0.021 | — | 0.569 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 430.563 | 379.277 | 809.839 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 96.281 | 141.598 | 237.879 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 311.468 | 0.000 | 311.468 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 122.586 | 0.000 | 122.586 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.465 | 0.548 | 0.472 | 0.149 |
| CuPy sparse | 1.123 | — | 0.912 | — |
| PyTorch (sparse CSR) | 0.321 | 0.448 | 0.079 | 0.025 |
| JAX (jit segment_sum) | 1.046 | 29.701 | 0.129 | 0.092 |
| SciPy sparse | — | 43.686 | — | 0.045 |
| Numba (parallel) | — | 0.334 | — | 0.969 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 318.587 | 143.224 | 461.811 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 145.399 | 0.000 | 145.399 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.588 | 1.430 | 0.371 | 0.198 |
| CuPy | 2.265 | — | 1.850 | — |
| Parakeet (Arrow batch to result) | 6.648 | 4.347 | 0.010 | 0.008 |
| PyTorch (eager) | 1.133 | 2.047 | 0.117 | 0.005 |
| JAX (jit) | 0.257 | 7.986 | 0.381 | 0.165 |
| NumPy | — | 4.346 | — | 0.008 |
| Numba (parallel) | — | 3.240 | — | 1.536 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 140.752 | 220.270 | 361.022 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 192.060 | 0.000 | 192.060 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 8.138 | 3.707 | 5.203 | 1.059 |
| CuPy | 1.919 | — | 0.926 | — |
| PyTorch (unique + bincount) | 2.361 | 4.137 | 0.142 | 0.009 |
| JAX (jit sort + segment_sum) | 1.597 | 8.070 | 0.150 | 0.088 |
| NumPy | — | 34.087 | — | 0.037 |
| Numba (parallel) | — | 0.244 | — | 2.114 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,426.181 | 335.979 | 1,762.159 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 950.029 | 0.000 | 950.029 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.420 | 0.982 | 2.002 | 1.801 |
| CuPy | 1.075 | — | 1.752 | — |
| PyTorch (eager) | 0.661 | 17.647 | 0.187 | 0.015 |
| JAX (jit) | 7.414 | 13.399 | 1.795 | 0.634 |
| NumPy | — | 63.944 | — | 0.062 |
| Numba (parallel) | — | 23.958 | — | 1.653 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,521.964 | 457.210 | 1,979.175 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,697.676 | 0.000 | 1,697.676 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.371 | 1.027 | 0.766 | 0.883 |
| CuPy | 0.558 | — | 1.077 | — |
| PyTorch (autograd) | 1.081 | 1.057 | 0.108 | 0.003 |
| JAX (jit value_and_grad) | 0.146 | 0.477 | 0.259 | 0.070 |
| NumPy | — | 2.963 | — | 0.003 |
| Numba (parallel) | — | 0.049 | — | 1.329 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 298.445 | 459.994 | 758.439 | 0 | 0 |
    | Parakeet | 32-core CPU | 879.551 | 0.000 | 879.551 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.213 | 0.703 | 1.354 | 0.179 |
| CuPy | 0.335 | — | 0.345 | — |
| PyTorch (eager) | 0.241 | 0.523 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.073 | 11.999 | 4.034 | 2.288 |
| JAX (jit) | 0.100 | 0.422 | 0.091 | 0.043 |
| NumPy | — | 1.899 | — | 0.002 |
| Numba (parallel) | — | 0.041 | — | 0.618 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,193.964 | 154.284 | 1,348.247 | 2 | 0 |
    | Parakeet | 32-core CPU | 176.660 | 0.000 | 176.660 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.395 | 1.494 | 0.586 | 0.341 |
| CuPy | 0.962 | — | 0.002 | — |
| PyTorch (autograd) | 1.455 | 1.610 | 0.002 | 0.121 |
| JAX (jit value_and_grad) | 0.163 | 0.981 | 0.176 | 0.077 |
| NumPy | — | 5.470 | — | 0.006 |
| Numba (parallel) | — | 0.068 | — | 1.106 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 241.906 | 335.823 | 577.729 | 5 | 0 |
    | Parakeet | 32-core CPU | 338.243 | 0.000 | 338.243 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.212 | 0.329 | 0.341 | 0.117 |
| CuPy | 0.128 | — | 0.353 | — |
| PyTorch (eager) | 0.107 | 0.221 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.113 | 0.069 | 0.737 | 0.697 |
| JAX (jit) | 0.165 | 0.132 | 0.398 | 0.034 |
| NumPy | — | 1.537 | — | 0.002 |
| Numba (parallel) | — | 23.997 | — | 2.533 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 115.192 | 134.221 | 249.413 | 0 | 0 |
    | Parakeet | 32-core CPU | 114.884 | 0.000 | 114.884 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.101 | 0.026 | 0.211 | 0.095 |
| RDKit bulk (CPU) | 0.139 | 0.093 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.325 | 0.293 | 0.035 | 0.001 |
| PyTorch (torch.compile) | 0.058 | 0.071 | 0.825 | 0.939 |
| JAX (jit popcount) | 0.159 | 0.032 | 0.088 | 0.049 |
| Numba (parallel) | — | 0.011 | — | 0.515 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 94.291 | 113.733 | 208.024 | 0 | 0 |
    | Parakeet | 32-core CPU | 94.169 | 0.000 | 94.169 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 51.382 | 29.927 | 0.050 | 0.033 |
| RDKit parse and bulk (CPU) | 30.326 | 19.306 | 0.031 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.14/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.261 | 2.134 | 1.205 | 0.958 |
| JAX ragged_dot | 1.096 | 32.987 | 7.350 | 0.083 |
| PyTorch (grouped matmul) | 1.893 | 2.172 | 0.032 | 0.012 |
| Numba (parallel) | — | 2.841 | — | 0.766 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,046.053 | 145.812 | 1,191.865 | 0 | 0 |
    | Parakeet | 32-core CPU | 832.075 | 0.000 | 832.075 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.208 | 0.274 | 0.161 | 0.104 |
| CuPy | 0.586 | — | 0.663 | — |
| PyTorch (eager) | 0.452 | 8.752 | 0.111 | 0.010 |
| PyTorch (torch.compile) | 0.332 | 5.861 | 3.447 | 2.446 |
| JAX (jit) | 0.355 | 4.719 | 0.124 | 0.060 |
| NumPy | — | 15.092 | — | 0.017 |
| Numba (parallel) | — | 0.125 | — | 0.592 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 98.559 | 58.256 | 156.815 | 0 | 0 |
    | Parakeet | 32-core CPU | 100.734 | 0.000 | 100.734 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.195 | 0.151 | 0.268 | 0.086 |
| CuPy | 0.386 | — | 0.216 | — |
| PyTorch (eager) | 0.284 | 5.386 | 0.015 | 0.006 |
| PyTorch (torch.compile) | 0.316 | 5.322 | 0.299 | 0.667 |
| JAX (jit) | 0.266 | 3.649 | 0.057 | 0.043 |
| NumPy | — | 6.262 | — | 0.007 |
| Numba (parallel) | — | 0.155 | — | 0.339 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 200.802 | 64.256 | 265.058 | 0 | 0 |
    | Parakeet | 32-core CPU | 81.741 | 0.000 | 81.741 | 0 | 0 |

<!-- end measurements -->
