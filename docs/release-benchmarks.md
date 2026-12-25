# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.11 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.11) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 9.998 | 109.078 | 1.343 | 0.719 |
| Parakeet (comprehension) | 10.004 | 110.036 | 0.341 | 0.407 |
| Parakeet (par.* combinators) | 10.012 | 110.946 | 0.986 | 0.417 |
| Parakeet (par.map) | 10.006 | 113.215 | 0.341 | 0.413 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.990 | 429.332 | 0.190 | 0.422 |
| torch.compile | 4.873 | 224.718 | 8.738 | 15.223 |
| PyTorch (blocked GEMM) | 14.471 | 4,731.486 | 0.015 | 4.779 |
| torch.compile (broadcast) | 18.641 | — | 4.492 | — |
| JAX jit | 32.725 | — | 4.794 | — |
| JAX jit (blocked GEMM) | 8.235 | 165.407 | 2.084 | 0.336 |
| Faiss (IndexFlatL2) | 5.015 | 79.998 | 0.077 | 0.189 |
| PyKeOps | 14.599 | 330.785 | 0.147 | 7.787 |
| Numba (parallel) | — | 477.111 | — | 1.876 |
| SciPy (cKDTree) | — | 846.327 | — | 0.792 |
| scikit-learn (brute) | — | 1,783.005 | — | 1.801 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 379.010 | — | 1.275 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 646.533 | 658.727 | 1,305.260 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 324.886 | 1.294 | 326.180 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 319.715 | 651.300 | 971.014 | 0 | 0 |
    | Parakeet (par.map) | A100 | 324.781 | 1.297 | 326.078 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 492.482 | 0.000 | 492.482 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 297.380 | 0.000 | 297.380 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 305.738 | 0.000 | 305.738 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 295.974 | 0.000 | 295.974 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.533 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.637 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.590 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.704 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.405 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.677 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.366 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.731 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.145 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.887 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.513 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.918 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.353 | 92.764 | 1.919 | 0.896 |
| Parakeet (par.nn helpers) | 11.561 | 92.518 | 0.378 | 0.728 |
| Parakeet (comprehension) | 11.568 | 90.692 | 0.960 | 0.830 |
| Parakeet (par.* combinators) | 11.636 | 94.467 | 0.374 | 0.803 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.433 | 444.626 | 0.032 | 0.469 |
| torch.compile | 3.814 | 179.555 | 4.618 | 1.282 |
| PyTorch (blocked GEMM) | 13.067 | 3,111.120 | 0.024 | 3.004 |
| torch.compile (broadcast) | 9.841 | — | 5.269 | — |
| JAX jit | 20.713 | — | 1.817 | — |
| JAX jit (blocked GEMM) | 6.082 | 245.844 | 2.538 | 0.348 |
| PyKeOps | 12.201 | 282.572 | 0.117 | 5.892 |
| Numba (parallel) | — | 322.253 | — | 1.499 |
| SciPy (cdist) | — | 4,636.446 | — | 4.856 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 316.372 | — | 2.302 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 356.962 | 1,544.963 | 1,901.925 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 361.598 | 1.088 | 362.686 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 239.843 | 705.294 | 945.136 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 357.353 | 1.093 | 358.447 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 800.613 | 0.000 | 800.613 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 633.794 | 0.000 | 633.794 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 737.012 | 0.000 | 737.012 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 708.859 | 0.000 | 708.859 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.491 | 104.375 | 4.178 | 0.742 |
| Parakeet (par.nn helpers) | 5.472 | 104.661 | 0.286 | 0.730 |
| Parakeet (par.* combinators) | 5.432 | 104.374 | 4.163 | 0.898 |
| CuPy | 40.054 | — | 1.092 | — |
| PyTorch SDPA | 3.360 | 7,440.639 | 0.013 | 8.677 |
| torch.compile | 3.426 | 7,545.233 | 0.130 | 7.422 |
| JAX jit | 6.551 | — | 2.657 | — |
| JAX jit (causal SDPA) | 6.569 | 590.199 | 0.668 | 0.506 |
| Numba (parallel) | — | 550.077 | — | 2.051 |
| NumPy | — | 3,648.448 | — | 3.975 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 269.790 | 3,897.440 | 4,167.230 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 271.802 | 3.465 | 275.267 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 355.491 | 3,797.067 | 4,152.558 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 627.221 | 0.000 | 627.221 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 621.244 | 0.000 | 621.244 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 780.863 | 0.000 | 780.863 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 0.680 | 2.212 | 0.723 | 0.266 |
| Parakeet (comprehension) | 0.760 | 2.309 | 0.580 | 0.253 |
| Parakeet (NumPy broadcast) | 0.800 | 2.149 | 0.356 | 0.258 |
| Parakeet (for loop) | 0.778 | 2.196 | 0.457 | 0.255 |
| CuPy | 13.469 | — | 1.086 | — |
| PyTorch (scatter_add) | 10.653 | 37.842 | 0.068 | 0.039 |
| torch.compile | 5.397 | 37.841 | 0.802 | 0.944 |
| JAX jit | 6.744 | — | 0.422 | — |
| JAX jit (segment sum) | 8.515 | 43.662 | 0.495 | 0.099 |
| Numba (parallel) | — | 5.990 | — | 1.357 |
| Numba (serial) | — | 20.234 | — | 0.328 |
| NumPy | — | 60.110 | — | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 303.172 | 413.542 | 716.713 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 285.558 | 288.620 | 574.179 | 0 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 292.641 | 57.430 | 350.070 | 2 | 0 |
    | Parakeet (for loop) | A100 | 280.681 | 170.285 | 450.966 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 259.778 | 0.000 | 259.778 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 248.138 | 0.000 | 248.138 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 253.416 | 0.000 | 253.416 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 250.774 | 0.000 | 250.774 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 664.467 | 45.758 | 2.489 | 1.013 |
| Parakeet (BFS->DFS) | 672.374 | 45.116 | 2.483 | 1.199 |
| XGBoost (CUDA hist, 1 tree) | 8.109 | — | 0.055 | — |
| CatBoost (CUDA, 1 tree) | 1,216.024 | — | 0.356 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 197.619 | — | 0.952 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 216.834 | — | 1.047 |
| CatBoost (CPU, 1 tree) | — | 142.147 | — | 0.201 |
| scikit-learn (HistGB) | — | 387.703 | — | 0.438 |
| LightGBM (1 tree) | — | 10.631 | — | 0.836 |
| XGBoost (hist, 1 tree) | — | 3.895 | — | 0.382 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 884.892 | 327.685 | 1,212.577 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,019.766 | 390.495 | 1,410.261 | 6 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 741.262 | 0.000 | 741.262 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 890.474 | 0.000 | 890.474 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 814.278 | 0.000 | 814.278 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,149.057 | 0.000 | 1,149.057 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 376.324 | 22.024 | 0.434 | 0.025 |
| Parakeet (BFS->DFS) | 371.291 | 20.710 | 0.390 | 0.022 |
| XGBoost (CUDA hist, 1 tree) | 7.997 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,208.836 | — | 0.292 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 96.972 | — | 0.102 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 104.271 | — | 0.105 |
| CatBoost (CPU, 1 tree) | — | 137.650 | — | 0.154 |
| scikit-learn (HistGB) | — | 316.156 | — | 0.269 |
| LightGBM (1 tree) | — | 24.441 | — | 0.143 |
| XGBoost (hist, 1 tree) | — | 3.280 | — | 0.049 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.572 | 176.733 | 2.876 | 0.585 |
| Parakeet (par.nn helpers) | 13.574 | 177.762 | 0.247 | 0.584 |
| Parakeet (par.* combinators) | 12.102 | 178.024 | 0.722 | 0.698 |
| CuPy | 19.265 | — | 0.896 | — |
| PyTorch (cross_entropy) | 6.021 | 213.516 | 0.007 | 0.285 |
| torch.compile | 3.902 | 145.096 | 2.044 | 1.287 |
| JAX jit | 4.354 | — | 2.269 | — |
| JAX jit (blocked logsumexp) | 7.509 | 125.408 | 1.665 | 0.204 |
| Numba (parallel) | — | 741.677 | — | 1.347 |
| NumPy | — | 884.311 | — | 0.853 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,379.898 | 476.481 | 2,856.380 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 228.620 | 0.757 | 229.377 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 268.029 | 437.588 | 705.618 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 401.233 | 0.000 | 401.233 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 401.233 | 0.000 | 401.233 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 517.120 | 0.000 | 517.120 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.909 | 15.652 | 0.520 | 0.046 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.215 | 18.231 | 9.209 | 7.155 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.589 | 21.280 | 6.906 | 7.060 | 5.8e-08 | 6.6e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.505 | Not run on this backend | 10.110 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.654 | Not run on this backend | 7.691 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.198 | 10.918 | 16.551 | 19.809 | 4.3e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.294 | — | 6.057 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 4.379 | — | 10.326 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.444 | 19.633 | 58.597 | 0.543 | 9.7e-08 | 1e-07 | — |
| JAX jit TF32 | 1.968 | — | 18.258 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,249.187 | 3,624.949 | 8,874.136 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,636.015 | 2,094.782 | 6,730.797 | 19 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,281.313 | 7,636.431 | 9,917.744 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,554.757 | 4,968.153 | 7,522.910 | 49 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 7,107.464 | 0.000 | 7,107.464 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,007.967 | 0.000 | 7,007.967 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 20.732 | 70.963 | 0.034 | 0.101 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.474 | 102.976 | 8.927 | 10.411 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.887 | 102.641 | 7.888 | 11.183 | 1.5e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 5.583 | Not run on this backend | 9.747 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 5.712 | Not run on this backend | 5.737 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 10.609 | 48.512 | 12.910 | 7.756 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 6.972 | — | 9.833 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.190 | — | 10.310 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.554 | 137.338 | 85.869 | 0.841 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.736 | — | 26.677 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,151.664 | 2,439.133 | 8,590.797 | 37 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,567.298 | 1,013.711 | 7,581.009 | 47 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,789.803 | 5,651.659 | 9,441.462 | 102 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,721.288 | 1,729.903 | 5,451.191 | 127 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,263.227 | 0.000 | 10,263.227 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 11,021.800 | 0.000 | 11,021.800 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.066 | 383.063 | 0.069 | 0.515 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 45.228 | 412.065 | 8.776 | 14.109 | 1.7e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 45.803 | 422.263 | 8.707 | 15.511 | 1.7e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 16.550 | Not run on this backend | 5.532 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 19.188 | Not run on this backend | 5.476 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.410 | 245.885 | 17.325 | 11.012 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.850 | — | 15.396 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.213 | — | 12.164 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.523 | 562.827 | 79.209 | 1.458 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.463 | — | 29.166 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,763.835 | 401.285 | 8,165.119 | 49 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,767.926 | 474.014 | 8,241.940 | 50 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,786.799 | 278.082 | 5,064.881 | 134 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,769.592 | 293.095 | 5,062.687 | 135 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,558.469 | 0.000 | 13,558.469 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 15,003.517 | 0.000 | 15,003.517 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.11/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.141 | 384.045 | 0.658 | 2.081 |
| Parakeet (2D comprehension) | 5.251 | 368.351 | 0.425 | 0.595 |
| PyTorch (CUDA eager) | 98.818 | — | 0.149 | — |
| PyTorch (CUDA torch.compile) | 28.407 | — | 3.759 | — |
| JAX (CUDA jit) | 13.141 | — | 11.719 | — |
| Numba (parallel) | — | 312.090 | — | 1.152 |
| PyTorch (shifted stencil) | — | 4,317.724 | — | 4.898 |
| PyTorch (torch.compile) | — | 1,253.673 | — | 15.786 |
| JAX (jit shifted stencil) | — | 930.615 | — | 1.268 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 465.837 | 173.451 | 639.288 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 253.000 | 164.182 | 417.182 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,686.095 | 0.000 | 1,686.095 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 222.416 | 0.000 | 222.416 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.620 | 127.050 | 2.751 | 0.985 |
| Parakeet (online parfor, O(N) mem) | 423.908 | 191.154 | 1.282 | 0.992 |
| PyTorch (CUDA eager) | 16.128 | — | 0.219 | — |
| PyTorch (CUDA torch.compile) | 3.391 | — | 0.686 | — |
| JAX (CUDA jit) | 5.123 | — | 0.434 | — |
| Numba (parallel online) | — | 307.240 | — | 1.646 |
| PyTorch (cdist + logsumexp) | — | 149.659 | — | 0.152 |
| PyTorch (torch.compile) | — | 56.309 | — | 1.051 |
| JAX (jit + logsumexp) | — | 75.990 | — | 0.452 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,586.374 | 1,146.523 | 2,732.897 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 614.144 | 212.669 | 826.814 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 857.860 | 0.000 | 857.860 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 799.344 | 0.000 | 799.344 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.204 | 75.896 | 0.292 | 0.256 |
| Parakeet (NumPy vectorized) | 6.731 | 63.267 | 0.502 | 0.363 |
| PyTorch (CUDA eager) | 449.165 | — | 0.467 | — |
| PyTorch (CUDA torch.compile) | 21.261 | — | 1.227 | — |
| JAX (CUDA jit) | 10.868 | — | 0.234 | — |
| Numba (parallel) | — | 366.449 | — | 0.809 |
| PyTorch (vectorized RK4) | — | 4,575.915 | — | 4.632 |
| PyTorch (torch.compile) | — | 68.137 | — | 1.589 |
| JAX (jit + fori_loop) | — | 426.152 | — | 0.489 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 186.134 | 97.286 | 283.419 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 331.548 | 159.291 | 490.839 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 178.249 | 0.000 | 178.249 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 298.212 | 0.000 | 298.212 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.852 | 44.415 | 0.848 | 0.395 |
| Parakeet (par.value_and_grad) | 30.356 | 44.890 | 0.761 | 0.846 |
| Parakeet (closed-form grad) | 27.246 | 43.659 | 0.593 | 0.422 |
| PyTorch (CUDA autograd) | 37.405 | — | 0.108 | — |
| PyTorch (CUDA torch.compile) | 13.176 | — | 3.329 | — |
| JAX (CUDA jit + value_and_grad) | 8.599 | — | 1.018 | — |
| NumPy (vectorized GD) | — | 183.694 | — | 0.174 |
| Numba (parallel) | — | 37.598 | — | 1.061 |
| PyTorch (autograd GD) | — | 90.529 | — | 0.095 |
| PyTorch (torch.compile) | — | 64.018 | — | 1.536 |
| JAX (jit + value_and_grad) | — | 359.159 | — | 0.449 |
| scikit-learn (L-BFGS solver) | — | 99.062 | — | 0.097 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 397.202 | 426.829 | 824.031 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 403.556 | 319.117 | 722.673 | 0 | 0 |
    | Parakeet (closed-form grad) | A100 | 344.844 | 212.814 | 557.659 | 1 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 349.072 | 0.000 | 349.072 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 797.557 | 0.000 | 797.557 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 378.029 | 0.000 | 378.029 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.744 | 6.940 | 0.417 | 0.539 |
| Parakeet (comprehension) | 4.066 | 8.058 | 0.410 | 0.216 |
| JAX (sorted segment sum) | 7.810 | — | 0.208 | — |
| CuPy (CSR SpMV) | 6.538 | — | 9.600 | — |
| PyTorch (CUDA sparse CSR mm) | 3.310 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 6.876 | — | 0.231 |
| SciPy (scipy.sparse CSR) | — | 53.509 | — | 0.056 |
| Numba (parallel) | — | 128.374 | — | 1.214 |
| PyTorch (sparse CSR mm) | — | 11.136 | — | 0.107 |
| JAX (jit segment_sum) | — | 83.984 | — | 0.144 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 257.939 | 146.761 | 404.700 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 257.110 | 139.617 | 396.726 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 418.408 | 0.000 | 418.408 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 206.156 | 0.000 | 206.156 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 221.729 | 0.000 | 221.729 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.641 | 1.859 | 0.606 | 0.185 |
| JAX (batched anti-diagonals) | 4.577 | 61.603 | 0.143 | 0.139 |
| PyTorch (CUDA anti-diagonals) | 78.747 | — | 0.105 | — |
| PyTorch (CUDA torch.compile) | 10.412 | — | 1.784 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.432 | — | 0.228 |
| Numba (parallel) | — | 6.990 | — | 0.728 |
| NumPy (anti-diagonal batched) | — | 534.708 | — | 0.534 |
| PyTorch (anti-diagonal batched) | — | 121.289 | — | 0.223 |
| PyTorch (torch.compile) | — | 12.884 | — | 2.476 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 316.876 | 283.886 | 600.762 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 181.363 | 0.000 | 181.363 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 173.107 | 0.000 | 173.107 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.180 | 0.653 | 0.770 | 0.257 |
| JAX (jit + lax.scan) | 3.659 | 27.762 | 0.308 | 0.431 |
| PyTorch (CUDA batched vectorized) | 15.352 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.567 | — | 1.293 | — |
| NumPy (batched vectorized) | — | 458.300 | — | 0.476 |
| Numba (parallel) | — | 1.638 | — | 1.069 |
| PyTorch (batched vectorized) | — | 40.469 | — | 0.040 |
| PyTorch (torch.compile) | — | 24.303 | — | 0.832 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 366.596 | 396.796 | 763.392 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 253.688 | 0.000 | 253.688 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.939 | 41.360 | 1.399 | 1.074 |
| Parakeet (comprehension) | 0.932 | 41.532 | 0.275 | 0.158 |
| Parakeet (par.map) | 0.934 | 41.609 | 0.278 | 0.161 |
| PyTorch (eager) | 7.538 | 567.936 | 0.078 | 0.601 |
| PyTorch (torch.compile) | 1.008 | 24.191 | 3.604 | 2.156 |
| JAX (jit) | 1.153 | 46.406 | 0.232 | 0.113 |
| Parakeet (loop, 1T) | Not run on this backend | 42.011 | — | 0.161 |
| NumPy (broadcast) | — | 1,829.271 | — | 1.804 |
| Numba (parallel) | — | 47.495 | — | 0.830 |
| Numba (1T) | — | 904.852 | — | 1.104 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,273.348 | 111.559 | 1,384.908 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 165.814 | 104.358 | 270.172 | 0 | 0 |
    | Parakeet (par.map) | A100 | 169.423 | 104.605 | 274.029 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 915.482 | 0.000 | 915.482 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 122.886 | 0.000 | 122.886 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 126.373 | 0.000 | 126.373 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 125.394 | 0.000 | 125.394 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.245 | 54.581 | 0.246 | 0.056 |
| Parakeet (comprehension) | 1.386 | 54.397 | 0.276 | 0.178 |
| PyTorch (eager) | 345.230 | 15,022.829 | 0.378 | 15.021 |
| PyTorch (torch.compile) | 58.957 | 3,761.656 | 0.725 | 4.518 |
| JAX (jit) | 61.800 | 1,590.592 | 0.159 | 1.608 |
| Parakeet (loop, 1T) | Not run on this backend | 1,701.579 | — | 1.825 |
| NumPy (vectorized) | — | 29,443.047 | — | 29.553 |
| Numba (parallel) | — | 128.488 | — | 0.839 |
| Numba (1T) | — | 1,658.273 | — | 1.823 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 151.444 | 89.823 | 241.267 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 183.058 | 88.367 | 271.425 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 120.617 | 0.000 | 120.617 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 95.742 | 0.000 | 95.742 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.367 | 2.312 | 0.448 | 0.003 |
| Parakeet (NumPy) | 0.383 | 6.073 | 0.423 | 0.165 |
| Parakeet (comprehension) | 0.428 | 6.093 | 0.514 | 0.175 |
| PyTorch (eager) | 18.396 | 2,282.065 | 0.033 | 2.266 |
| PyTorch (torch.compile) | 2.138 | 43.178 | 7.261 | 3.702 |
| JAX (jit) | 2.071 | 4,027.064 | 0.226 | 4.076 |
| Parakeet (loop, 1T) | Not run on this backend | 164.207 | — | 0.373 |
| NumPy (broadcast) | — | 7,567.507 | — | 7.553 |
| Numba (parallel) | — | 16.486 | — | 0.431 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 223.859 | 219.911 | 443.770 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 204.067 | 214.250 | 418.317 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 312.734 | 197.098 | 509.832 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 157.959 | 0.000 | 157.959 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 168.441 | 0.000 | 168.441 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 210.638 | 0.000 | 210.638 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.958 | 7.104 | 0.411 | 0.235 |
| Parakeet (par.parfor) | 2.115 | 7.079 | 0.363 | 0.220 |
| Parakeet (comprehension) | 2.164 | 6.910 | 0.385 | 0.228 |
| PyTorch (eager) | 8.269 | 258.068 | 0.009 | 0.260 |
| PyTorch (torch.compile) | 1.635 | 5.163 | 0.692 | 0.758 |
| JAX (jit) | 8.930 | 328.239 | 0.105 | 0.369 |
| Parakeet (loop, 1T) | Not run on this backend | 65.282 | — | 0.272 |
| NumPy (slicing) | — | 515.937 | — | 0.564 |
| Numba (parallel) | — | 5.097 | — | 0.428 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 207.653 | 196.481 | 404.134 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 198.169 | 158.636 | 356.805 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 212.981 | 165.035 | 378.016 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 225.390 | 0.000 | 225.390 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 210.675 | 0.000 | 210.675 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 217.807 | 0.000 | 217.807 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 201.790 | 0.000 | 201.790 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.147 | 15.780 | 0.358 | 0.008 |
| Parakeet (SciPy lfilter) | 63.737 | 17.206 | 0.441 | 0.153 |
| PyTorch (parallel scan) | 2.108 | 46.772 | 0.079 | 0.038 |
| PyTorch (torch.compile) | 1.496 | 49.163 | 1.827 | 1.520 |
| JAX (associative_scan) | 3.769 | 89.291 | 1.800 | 0.623 |
| Parakeet (1T) | Not run on this backend | 170.832 | — | 0.284 |
| SciPy (lfilter) | — | 222.043 | — | 0.221 |
| Numba (1T) | — | 153.131 | — | 0.266 |
| Numba (parallel) | — | 103.584 | — | 1.034 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 151.932 | 201.649 | 353.581 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 160.080 | 202.027 | 362.107 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 142.360 | 0.000 | 142.360 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 114.190 | 0.000 | 114.190 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.930 | 33.664 | 1.084 | 0.488 |
| Parakeet (comprehension) | 2.905 | 34.615 | 0.923 | 0.473 |
| PyTorch (cdist + scatter) | 4.894 | 161.182 | 0.028 | 0.192 |
| PyTorch (torch.compile) | 2.073 | 130.384 | 1.994 | 1.733 |
| JAX (jit) | 4.920 | 42.717 | 0.630 | 0.088 |
| Parakeet (loop, 1T) | Not run on this backend | 409.048 | — | 0.659 |
| NumPy (matmul + add.at) | — | 688.822 | — | 0.688 |
| Numba (parallel) | — | 90.588 | — | 2.314 |
| scikit-learn (KMeans, 1 iter) | — | 154.731 | — | 0.172 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 474.901 | 598.678 | 1,073.579 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 466.576 | 447.339 | 913.914 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 441.369 | 0.000 | 441.369 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 439.673 | 0.000 | 439.673 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 250.991 | 0.000 | 250.991 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.11/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.684 | 0.450 | 0.550 | 0.282 |
| Parakeet (Biotite sequences to score) | 14.044 | 2.358 | 0.806 | 0.393 |
| CuPy RawKernel (Gotoh affine DP) | 6.328 | — | 0.105 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.907 | — | 0.591 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.903 | — | 0.713 |
| Biopython (C PairwiseAligner) | — | 13.260 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.410 | — | 0.023 |
| parasail (C SIMD) | — | 9.762 | — | 0.010 |
| Numba (parallel) | — | 0.333 | — | 1.159 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 351.876 | 183.543 | 535.419 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 487.496 | 297.310 | 784.806 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 279.696 | 0.000 | 279.696 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 588.449 | 0.000 | 588.449 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 693.598 | 0.000 | 693.598 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 388.675 | 0.000 | 388.675 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.573 | 0.294 | 0.643 | 0.441 |
| Parakeet (list[str] to result) | 2.263 | 0.756 | 0.735 | 0.214 |
| Parakeet (pandas Arrow strings to result) | 2.248 | 0.762 | 0.554 | 0.213 |
| CuPy RawKernel (Myers 64-bit) | 0.260 | — | 0.155 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.641 | — | 0.171 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.739 | — | 0.169 |
| edlib (C++ Myers) | — | 6.351 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.790 | — | 0.005 |
| Numba (parallel) | — | 0.141 | — | 1.587 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 441.023 | 189.803 | 630.826 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 384.753 | 341.123 | 725.876 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 514.579 | 30.669 | 545.248 | 1 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 334.754 | 0.000 | 334.754 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 164.761 | 0.000 | 164.761 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 164.555 | 0.000 | 164.555 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 211.714 | 0.000 | 211.714 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 210.103 | 0.000 | 210.103 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.211 | 1.397 | 1.096 | 0.927 |
| PyTorch (float32) | 0.884 | 54.150 | 0.135 | 0.053 |
| PyTorch (torch.compile float32) | 0.828 | 24.984 | 3.077 | 2.104 |
| JAX (jit float32) | 0.395 | 11.342 | 1.557 | 0.074 |
| Parakeet (tiled, 1T) | Not run on this backend | 13.147 | — | 0.342 |
| Parakeet (naive loop, 1T) | Not run on this backend | 23.945 | — | 0.144 |
| RDKit (C++ BulkTanimoto) | — | 288.537 | — | 0.290 |
| Numba (parallel) | — | 5.996 | — | 0.688 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 380.731 | 709.517 | 1,090.248 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 924.222 | 0.000 | 924.222 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 327.414 | 0.000 | 327.414 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 119.126 | 0.000 | 119.126 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.600 | 0.442 | 4.997 | 2.366 |
| Parakeet (comprehension) | 0.677 | 0.575 | 5.072 | 2.268 |
| Parakeet (Biotite atoms to result) | 2.303 | 1.283 | 5.397 | 2.398 |
| PyTorch (batched SVD) | 2.372 | 7.599 | 0.884 | 0.067 |
| JAX (jit batched SVD) | 1.431 | 3.706 | 0.835 | 0.136 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.271 | — | 1.666 |
| NumPy (batched SVD) | — | 25.081 | — | 0.027 |
| Biotite (batched f32) | — | 23.902 | — | 0.026 |
| Numba (parallel) | — | 0.609 | — | 3.326 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,733.548 | 3,243.298 | 4,976.846 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,787.150 | 3,264.539 | 5,051.689 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,146.007 | 3,223.074 | 5,369.080 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,364.204 | 0.000 | 2,364.204 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,266.368 | 0.000 | 2,266.368 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,651.407 | 0.000 | 1,651.407 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,393.159 | 0.000 | 2,393.159 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.453 | 4.256 | 0.450 | 0.221 |
| PyTorch (scatter_add) | 0.295 | 19.804 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.419 | 30.618 | 0.064 | 0.067 |
| Parakeet (scatter, 1T) | Not run on this backend | 41.264 | — | 0.181 |
| Parakeet (naive loop, 1T) | Not run on this backend | 25.516 | — | 0.160 |
| NumPy (6× bincount) | — | 47.111 | — | 0.053 |
| Numba (1T) | — | 20.445 | — | 0.223 |
| Numba (parallel) | — | 13.390 | — | 1.782 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 240.340 | 203.836 | 444.177 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 211.355 | 0.000 | 211.355 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 133.291 | 0.000 | 133.291 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 131.789 | 0.000 | 131.789 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.152 | 0.599 | 0.535 | 0.277 |
| Parakeet (par.parfor) | 0.154 | 0.431 | 0.393 | 0.211 |
| Parakeet (NumPy) | 0.317 | 1.011 | 1.694 | 0.856 |
| Parakeet (Biotite atoms to result) | 2.757 | 1.628 | 2.318 | 1.190 |
| PyTorch (vectorized) | 0.483 | 250.791 | 0.006 | 0.224 |
| PyTorch (torch.compile) | 0.123 | 0.448 | 1.924 | 1.630 |
| JAX (jit) | 0.220 | 2.693 | 0.432 | 0.533 |
| Parakeet (loop, 1T) | Not run on this backend | 11.161 | — | 0.209 |
| NumPy (broadcast) | — | 39.671 | — | 0.047 |
| Biotite (dihedral) | — | 37.888 | — | 0.040 |
| Numba (parallel) | — | 0.385 | — | 0.795 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 365.641 | 162.219 | 527.860 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 257.580 | 129.868 | 387.448 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,147.974 | 531.810 | 1,679.784 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,593.177 | 706.745 | 2,299.923 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 209.208 | 0.000 | 209.208 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 274.079 | 0.000 | 274.079 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 852.499 | 0.000 | 852.499 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 196.211 | 0.000 | 196.211 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,185.179 | 0.000 | 1,185.179 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.954 | 0.981 | 0.590 | 0.223 |
| Parakeet (filter_pairs) | 1.910 | 2.115 | 0.615 | 0.214 |
| Parakeet (Biotite atoms to result) | 4.184 | 2.350 | 0.511 | 0.308 |
| PyTorch (cdist + nonzero) | 1.099 | 96.967 | 0.044 | 0.095 |
| JAX (jit pairwise + nonzero) | 6.748 | 228.970 | 1.234 | 0.553 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.656 | — | 0.986 |
| Parakeet (loop, 1T) | Not run on this backend | 18.329 | — | 0.209 |
| SciPy (cKDTree.query_pairs) | — | 5.362 | — | 0.006 |
| Biotite (CellList) | — | 6.695 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.339 | — | 0.989 |
| SciPy (cdist full matrix) | — | 108.378 | — | 0.111 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 272.308 | 311.550 | 583.858 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 321.887 | 286.213 | 608.100 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 312.252 | 189.141 | 501.393 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 984.279 | 0.000 | 984.279 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 220.555 | 0.000 | 220.555 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 208.046 | 0.000 | 208.046 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 189.245 | 0.000 | 189.245 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 302.223 | 0.000 | 302.223 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 12.330 | 5.128 | 0.898 | 0.569 |
| Parakeet (FASTQ text pairs to result) | 21.175 | 9.378 | 0.762 | 0.571 |
| CuPy RawKernel (rolling 21-mer) | 0.683 | — | 1.200 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 5.802 | — | 0.647 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 44.026 | — | 0.566 |
| Numba (parallel rolling) | — | 90.698 | — | 2.800 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 502.047 | 375.781 | 877.828 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 513.711 | 217.330 | 731.040 | 2 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 561.384 | 0.000 | 561.384 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 637.686 | 0.000 | 637.686 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 508.742 | 0.000 | 508.742 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 558.263 | 0.000 | 558.263 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.432 | 0.610 | 1.131 | 0.490 |
| Parakeet (list[str] to result) | 8.189 | 1.636 | 0.377 | 0.186 |
| CuPy RawKernel (unitig scoring) | 3.303 | — | 0.222 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.850 | — | 0.418 |
| Numba (same unitig scoring, parallel) | — | 0.598 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 665.168 | 445.824 | 1,110.992 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 185.068 | 179.796 | 364.864 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 485.538 | 0.000 | 485.538 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 403.575 | 0.000 | 403.575 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 181.618 | 0.000 | 181.618 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 10.755 | 5.846 | 1.553 | 0.843 |
| Parakeet (list[str] to abundance) | 27.776 | 18.648 | 1.258 | 0.932 |
| CuPy RawKernel (rolling EC + EM) | 4.907 | — | 1.138 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 67.374 | — | 0.602 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 73.981 | — | 0.762 |
| Numba (parallel EC + EM) | — | 9.833 | — | 3.933 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 871.156 | 658.351 | 1,529.507 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 849.635 | 357.562 | 1,207.197 | 7 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 834.111 | 0.000 | 834.111 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 528.864 | 0.000 | 528.864 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 681.458 | 0.000 | 681.458 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 906.991 | 0.000 | 906.991 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.137 | 1.446 | 2.787 | 1.049 |
| CuPy RawKernel (partition + assemble + translate) | 9.076 | — | 0.422 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.742 | — | 1.452 |
| Parakeet (1T) | Not run on this backend | 22.067 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.994 | — | 9.932 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,883.024 | — | 1.893 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,713.127 | 663.100 | 2,376.226 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,336.350 | 0.000 | 1,336.350 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,042.922 | 0.000 | 1,042.922 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 0.713 | 2.533 | 0.968 | 0.527 |
| Parakeet (pandas, dense keys) | 0.763 | 3.022 | 0.766 | 0.490 |
| Parakeet (SeriesGroupBy .agg) | 0.755 | 3.081 | 0.393 | 0.386 |
| Parakeet (pandas, dynamic keys) | 2.677 | 5.190 | 1.873 | 0.749 |
| Parakeet (direct pd.DataFrame) | 22.247 | 5.618 | 1.065 | 0.694 |
| cuDF (GPU) | 10.001 | — | 0.121 | — |
| pandas (eager) | — | 145.402 | — | 0.149 |
| Polars | — | 19.417 | — | 0.040 |
| DuckDB | — | 6.443 | — | 0.010 |
| Numba (parallel) | — | 18.990 | — | 1.800 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 530.031 | 422.961 | 952.992 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 383.448 | 374.747 | 758.195 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 385.031 | 1.042 | 386.074 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 709.037 | 1,147.251 | 1,856.288 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 719.486 | 309.734 | 1,029.220 | 14 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 418.247 | 0.000 | 418.247 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 483.296 | 0.000 | 483.296 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 379.811 | 0.000 | 379.811 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 739.950 | 0.000 | 739.950 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 682.259 | 0.000 | 682.259 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.800 | 8.158 | 2.362 | 1.849 |
| Parakeet (direct pd.DataFrame) | 30.489 | 9.220 | 1.372 | 1.175 |
| cuDF (GPU) | 8.108 | — | 0.016 | — |
| pandas (eager) | — | 200.913 | — | 0.218 |
| Polars | — | 22.996 | — | 0.023 |
| DuckDB | — | 5.939 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,157.357 | 1,176.244 | 2,333.602 | 6 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 915.657 | 400.173 | 1,315.830 | 21 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,830.388 | 0.000 | 1,830.388 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,159.677 | 0.000 | 1,159.677 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.661 | 5.559 | 1.326 | 0.738 |
| Parakeet (direct pd.DataFrame) | 20.321 | 7.301 | 0.977 | 0.734 |
| cuDF (GPU) | 18.336 | — | 0.053 | — |
| pandas (eager) | — | 62.363 | — | 0.069 |
| Polars | — | 22.234 | — | 0.047 |
| DuckDB | — | 6.205 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 829.202 | 453.443 | 1,282.645 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 829.703 | 93.828 | 923.531 | 22 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 721.546 | 0.000 | 721.546 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 717.605 | 0.000 | 717.605 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.467 | 10.015 | 0.308 | 0.178 |
| Parakeet (direct pd.DataFrame) | 22.245 | 10.649 | 0.257 | 0.175 |
| pandas (eager) | — | 40.370 | — | 0.047 |
| Polars | — | 20.381 | — | 0.028 |
| DuckDB | — | 34.483 | — | 0.057 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 206.794 | 94.471 | 301.266 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 208.620 | 0.367 | 208.987 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 162.670 | 0.000 | 162.670 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 162.223 | 0.000 | 162.223 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.842 | 3.507 | 1.220 | 0.508 |
| Parakeet (direct pd.Series) | 34.351 | 3.732 | 0.644 | 0.502 |
| cuDF (GPU) | 9.788 | — | 0.074 | — |
| pandas (eager) | — | 210.288 | — | 0.208 |
| Polars | — | 98.734 | — | 0.138 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 449.963 | 762.137 | 1,212.100 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 450.600 | 86.734 | 537.334 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 495.544 | 0.000 | 495.544 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 493.924 | 0.000 | 493.924 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.007 | 10.915 | 1.172 | 0.428 |
| Parakeet (direct pd.Series) | 43.353 | 10.917 | 0.620 | 0.423 |
| cuDF (GPU) | 18.584 | — | 4.396 | — |
| pandas (eager) | — | 343.970 | — | 0.341 |
| Polars | — | 68.596 | — | 0.078 |
| Numba (1T) | — | 79.393 | — | 0.266 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 332.120 | 824.901 | 1,157.021 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 335.763 | 140.369 | 476.131 | 1 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 409.236 | 0.000 | 409.236 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 404.355 | 0.000 | 404.355 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.414 | 1.504 | 0.362 | 0.207 |
| Parakeet (direct pd.Series Arrow) | 10.273 | 1.639 | 0.257 | 0.206 |
| cuDF (GPU) | 2.429 | — | 0.014 | — |
| pandas (eager, object str) | — | 87.864 | — | 0.093 |
| pandas (eager, pyarrow str) | — | 90.620 | — | 0.099 |
| Polars | — | 102.721 | — | 0.112 |
| PyArrow (compute) | — | 84.619 | — | 0.087 |
| DuckDB | — | 82.672 | — | 0.083 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 232.962 | 123.569 | 356.530 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 239.925 | 0.441 | 240.366 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 203.003 | 0.000 | 203.003 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 201.787 | 0.000 | 201.787 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 38.884 | 27.430 | 1.122 | 0.663 |
| Parakeet (direct pd.Series Float64) | 57.312 | 31.822 | 0.804 | 0.642 |
| cuDF (GPU) | 8.730 | — | 0.020 | — |
| pandas (eager) | — | 310.561 | — | 0.308 |
| Polars | — | 67.864 | — | 0.087 |
| DuckDB | — | 111.628 | — | 0.157 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 602.814 | 455.761 | 1,058.575 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 599.632 | 106.633 | 706.265 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 625.075 | 0.000 | 625.075 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 604.840 | 0.000 | 604.840 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.596 | 7.635 | 0.400 | 0.223 |
| Parakeet (direct pd.DataFrame) | 18.257 | 8.307 | 0.257 | 0.373 |
| cuDF (GPU) | 11.913 | — | 0.588 | — |
| pandas (eager) | — | 222.190 | — | 0.228 |
| Polars | — | 259.269 | — | 0.281 |
| DuckDB | — | 11.896 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 231.639 | 161.834 | 393.472 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 230.292 | 0.519 | 230.811 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 212.526 | 0.000 | 212.526 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 362.175 | 0.000 | 362.175 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.219 | 0.626 | 0.251 | 0.139 |
| PyTorch (eager) | 0.753 | 37.068 | 0.046 | 0.074 |
| PyTorch (torch.compile) | 0.141 | 0.572 | 3.426 | 2.077 |
| JAX (jit) | 0.244 | 1.581 | 0.285 | 0.039 |
| Python class + NumPy (eager) | — | 78.170 | — | 0.079 |
| Numba (parallel) | — | 6.008 | — | 0.378 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 148.082 | 99.406 | 247.488 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 135.634 | 0.000 | 135.634 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.367 | 2.186 | 0.214 | 0.106 |
| Parakeet (Alphabet LUT) | 0.407 | 1.438 | 0.222 | 0.143 |
| Parakeet (loop) | 0.189 | 0.559 | 0.220 | 0.148 |
| PyTorch (eager) | 0.983 | 46.121 | 0.058 | 0.047 |
| PyTorch (torch.compile) | 0.187 | 9.518 | 0.417 | 0.757 |
| JAX (jit) | 0.184 | 50.098 | 0.172 | 0.064 |
| NumPy (broadcast) | — | 56.838 | — | 0.057 |
| Numba (parallel) | — | 0.189 | — | 0.352 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 123.550 | 87.123 | 210.673 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 137.950 | 81.018 | 218.968 | 0 | 0 |
    | Parakeet (loop) | A100 | 122.451 | 94.790 | 217.242 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 103.020 | 0.000 | 103.020 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 140.714 | 0.000 | 140.714 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 146.567 | 0.000 | 146.567 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.279 | 3.965 | 1.917 | 1.157 |
| Parakeet (native pandas inputs) | 6.438 | 3.668 | 0.008 | 0.004 |
| cuDF (GPU) | 22.334 | — | 0.026 | — |
| pandas (eager) | — | 3.059 | — | 0.004 |
| Polars | — | 7.056 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,061.582 | 820.954 | 1,882.535 | 9 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,147.478 | 0.000 | 1,147.478 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.223 | 0.656 | 0.276 | 0.158 |
| Parakeet (native pandas inputs) | 9.298 | 0.888 | 0.011 | 0.001 |
| cuDF (GPU) | 26.973 | — | 0.027 | — |
| pandas (eager) | — | 11.069 | — | 0.015 |
| Polars | — | 1.308 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 203.470 | 60.329 | 263.799 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 155.334 | 0.000 | 155.334 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.411 | 2.299 | 0.468 | 0.163 |
| Parakeet (native pandas input) | 22.438 | 3.142 | 0.033 | 0.003 |
| cuDF (GPU) | 4.281 | — | 0.006 | — |
| pandas (eager) | — | 62.489 | — | 0.101 |
| Polars | — | 3.539 | — | 0.005 |
| DuckDB | — | 12.860 | — | 0.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 215.690 | 245.975 | 461.665 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 157.469 | 0.000 | 157.469 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.597 | 0.596 | 0.571 | 0.412 |
| Parakeet (native categorical input) | 5.233 | 0.656 | 0.021 | 0.001 |
| cuDF (GPU) | 5.501 | — | 0.010 | — |
| pandas (eager) | — | 34.106 | — | 0.039 |
| Polars | — | 1.031 | — | 0.002 |
| DuckDB | — | 21.093 | — | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 411.694 | 138.166 | 549.860 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 409.334 | 0.000 | 409.334 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.305 | 0.526 |
| Parakeet (comprehension) | 0.232 | 0.299 |
| Parakeet (par.* combinators) | 0.223 | 0.302 |
| Parakeet (par.map) | 0.227 | 0.298 |
| Parakeet (for loop) | 0.237 | 0.305 |
| Numba (parallel) | 0.083 | 0.747 |
| Faiss (IndexFlatL2) | 0.052 | 0.001 |
| SciPy (cKDTree) | 2.183 | 0.004 |
| scikit-learn (brute) | 3.298 | 0.011 |
| PyKeOps | 0.078 | 5.457 |
| NumPy | 7.212 | 0.009 |
| PyTorch (cdist) | 67.733 | 0.062 |
| torch.compile | 14.748 | 3.066 |
| PyTorch (blocked GEMM) | 64.973 | 0.049 |
| torch.compile (blocked GEMM) | 14.996 | 0.120 |
| JAX jit (blocked GEMM) | 0.342 | 0.076 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 416.581 | 0.000 | 416.581 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 297.234 | 0.000 | 297.234 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 300.680 | 0.000 | 300.680 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 296.250 | 0.000 | 296.250 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 303.219 | 0.000 | 303.219 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.975 | 0.709 |
| Parakeet (par.nn helpers) | 0.927 | 0.634 |
| Parakeet (comprehension) | 1.274 | 0.744 |
| Parakeet (par.* combinators) | 1.057 | 0.713 |
| Parakeet (for loop) | 0.576 | 0.212 |
| Numba (parallel) | 5.948 | 1.181 |
| PyKeOps | 0.190 | 5.494 |
| SciPy (cdist) | 1.253 | 0.004 |
| NumPy | 7.727 | 0.008 |
| PyTorch (cdist) | 70.745 | 0.098 |
| torch.compile | 0.117 | 1.029 |
| PyTorch (blocked GEMM) | 83.003 | 0.070 |
| torch.compile (blocked GEMM) | 0.122 | 0.147 |
| JAX jit (blocked GEMM) | 0.874 | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 706.040 | 0.000 | 706.040 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 631.267 | 0.000 | 631.267 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 741.125 | 0.000 | 741.125 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 710.399 | 0.000 | 710.399 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 209.573 | 0.000 | 209.573 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.881 | 0.033 |
| Parakeet (comprehension) | 0.985 | 0.002 |
| Parakeet (par.* combinators) | 0.883 | 0.002 |
| Parakeet (par.map) | 0.960 | 0.001 |
| Parakeet (for loop) | 0.877 | 0.002 |
| Numba (parallel) | 3.421 | 0.003 |
| Faiss (IndexFlatL2) | 0.639 | 0.007 |
| SciPy (cKDTree) | 10.130 | 0.014 |
| scikit-learn (brute) | 127.903 | 0.150 |
| PyKeOps | 2.351 | 5.465 |
| NumPy | 309.593 | 0.313 |
| PyTorch (cdist) | 86.040 | 0.058 |
| torch.compile | 38.994 | 0.896 |
| PyTorch (blocked GEMM) | 294.937 | 0.312 |
| torch.compile (blocked GEMM) | 1.074 | 0.959 |
| JAX jit (blocked GEMM) | 3.412 | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.078 | 0.000 | 30.078 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.501 | 0.004 |
| Parakeet (par.nn helpers) | 3.583 | 0.004 |
| Parakeet (comprehension) | 3.101 | 0.004 |
| Parakeet (par.* combinators) | 3.352 | 0.004 |
| Parakeet (for loop) | 3.293 | 0.004 |
| Numba (parallel) | 4.864 | 0.005 |
| PyKeOps | 4.599 | 5.414 |
| SciPy (cdist) | 76.151 | 0.084 |
| NumPy | 324.793 | 0.325 |
| PyTorch (cdist) | 95.102 | 0.158 |
| torch.compile | 3.994 | 1.013 |
| PyTorch (blocked GEMM) | 340.010 | 0.330 |
| torch.compile (blocked GEMM) | 1.360 | 1.060 |
| JAX jit (blocked GEMM) | 3.976 | 0.067 |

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
| Parakeet (NumPy broadcast) | 1.463 | 0.606 |
| Parakeet (par.nn helpers) | 0.698 | 0.897 |
| Parakeet (par.* combinators) | 1.160 | 0.751 |
| Numba (parallel) | 1.930 | 0.928 |
| NumPy | 5.652 | 0.009 |
| PyTorch SDPA | 176.426 | 0.405 |
| torch.compile | 141.459 | 0.257 |
| JAX jit (causal SDPA) | 1.044 | 0.070 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 603.307 | 0.000 | 603.307 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 893.982 | 0.000 | 893.982 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 748.171 | 0.000 | 748.171 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.637 | 0.402 |
| Parakeet (par.nn helpers) | 1.558 | 0.402 |
| Parakeet (par.* combinators) | 1.589 | 0.516 |
| Numba (parallel) | 37.020 | 0.588 |
| NumPy | 3.749 | 0.012 |
| PyTorch (cross_entropy) | 11.997 | 0.030 |
| torch.compile | 0.182 | 1.039 |
| JAX jit (blocked logsumexp) | 2.170 | 0.078 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 398.914 | 0.000 | 398.914 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 398.904 | 0.000 | 398.904 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 512.322 | 0.000 | 512.322 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.205 | 0.261 |
| Parakeet (comprehension) | 0.163 | 0.246 |
| Parakeet (NumPy broadcast) | 0.170 | 0.254 |
| Parakeet (for loop) | 0.172 | 0.247 |
| Numba (parallel) | 0.150 | 1.292 |
| Numba (serial) | 0.283 | 0.296 |
| NumPy | 0.745 | 0.001 |
| PyTorch (scatter_add) | 0.629 | 0.001 |
| torch.compile | 0.630 | 0.880 |
| JAX jit (segment sum) | 0.428 | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 258.275 | 0.000 | 258.275 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 244.118 | 0.000 | 244.118 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 252.603 | 0.000 | 252.603 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 245.437 | 0.000 | 245.437 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.11 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`23ba50ae36f8`](https://github.com/iskandr/parakeet/commit/23ba50ae36f8a1d075fa130841ea56ce7ecc841d).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.11/benchmarks)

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
| Parakeet (planned) | 0.164 | 0.492 | 0.874 | 0.886 |
| Parakeet (source order) | 0.166 | 0.502 | 0.352 | 0.129 |
| JAX jit (factored) | 0.256 | 1.582 | 0.206 | 0.049 |
| PyTorch (factored) | 0.102 | 0.193 | 0.069 | 0.025 |
| PyTorch (torch.compile) | 0.106 | 0.197 | 2.964 | 2.155 |
| Numba (factored) | — | 11.974 | — | 1.034 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 545.653 | 314.364 | 860.017 | 0 | 0 |
    | Parakeet (source order) | A100 | 346.044 | 0.460 | 346.503 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 772.090 | 0.000 | 772.090 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 126.206 | 0.000 | 126.206 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.109 | 0.092 | 0.642 | 0.240 |
| Parakeet (source order) | 3.441 | 0.189 | 0.501 | 0.117 |
| JAX jit (factored) | 0.101 | 0.219 | 0.151 | 0.037 |
| PyTorch (factored) | 0.069 | 0.092 | 0.028 | 0.002 |
| PyTorch (torch.compile) | 0.068 | 0.098 | 0.526 | 0.834 |
| Numba (parallel) | — | 0.039 | — | 0.606 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 289.796 | 347.110 | 636.906 | 0 | 0 |
    | Parakeet (source order) | A100 | 221.666 | 272.367 | 494.033 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 238.316 | 0.000 | 238.316 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 114.729 | 0.000 | 114.729 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.111 | 0.251 | 1.598 | 1.582 |
| Parakeet (source order) | 5.698 | 2.117 | 0.561 | 0.137 |
| JAX jit (factored) | 0.127 | 0.714 | 0.147 | 0.041 |
| PyTorch (factored) | 0.065 | 0.108 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.069 | 0.034 | 0.412 | 0.692 |
| Numba (parallel) | — | 0.027 | — | 0.799 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,243.624 | 349.243 | 1,592.867 | 0 | 0 |
    | Parakeet (source order) | A100 | 233.165 | 318.903 | 552.068 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,580.024 | 0.000 | 1,580.024 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 133.115 | 0.000 | 133.115 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.562 | 6.008 | 1.316 | 0.377 |
| Parakeet (separate projections) | 1.565 | 6.019 | 1.855 | 0.135 |
| JAX jit (factored) | 1.549 | 22.486 | 6.661 | 0.089 |
| PyTorch (factored) | 1.291 | 12.219 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.330 | 12.282 | 0.652 | 0.716 |
| Numba (factored) | — | 23.010 | — | 0.471 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 378.759 | 799.857 | 1,178.616 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 431.538 | 1,410.839 | 1,842.378 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 365.746 | 0.000 | 365.746 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 123.171 | 0.000 | 123.171 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.163 | Not run on this backend | 0.344 | — |
| Parakeet (NVRTC) | 0.163 | Not run on this backend | 0.116 | — |
| JAX jit | 0.245 | 0.465 | 0.137 | 0.015 |
| PyTorch (eager) | 0.291 | 7.289 | 0.013 | 0.008 |
| PyTorch (torch.compile) | 0.105 | 0.493 | 0.548 | 0.750 |
| Parakeet (CPU) | Not run on this backend | 0.532 | — | 0.260 |
| Numba (parallel) | — | 5.889 | — | 0.609 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 191.018 | 149.853 | 340.870 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.721 | 97.640 | 113.361 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 257.609 | 0.000 | 257.609 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.948 | 18.798 | 1.065 | 0.696 |
| JAX jit (sorted segment reductions) | 1.198 | 33.706 | 0.402 | 0.268 |
| PyTorch (scatter_reduce + autograd) | 1.659 | 36.482 | 0.134 | 0.049 |
| Numba (parallel) | — | 7.010 | — | 1.574 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 640.219 | 409.410 | 1,049.629 | 0 | 0 |
    | Parakeet | 32-core CPU | 529.839 | 0.000 | 529.839 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.373 | 4.303 | 0.388 | 0.005 |
| JAX jit (rolling hyperplane JVP) | 4.946 | 53.438 | 0.152 | 0.158 |
| PyTorch (rolling hyperplane JVP) | 238.706 | 191.072 | 0.239 | 0.190 |
| Numba (parallel wavefront JVP) | — | 11.871 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 215.995 | 158.682 | 374.677 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.092 | 3.005 | 0.581 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.681 | 16.035 | 0.161 | 0.127 |
| PyTorch (rolling hyperplanes) | 119.620 | 93.906 | 0.217 | 0.100 |
| Numba (parallel wavefront) | — | 5.911 | — | 0.998 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 366.355 | 197.929 | 564.284 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.083 | 0.323 | 0.628 | 0.442 |
| Parakeet (Arrow input) | 19.101 | 7.420 | 0.464 | 0.276 |
| cuDF (GPU Categorical) | 4.103 | — | 0.036 | — |
| pandas Categorical | — | 1.564 | — | 0.004 |
| PyArrow (compute) | — | 373.418 | — | 0.388 |
| Polars (Categorical) | — | 6.833 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 462.242 | 125.414 | 587.657 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 303.590 | 125.439 | 429.030 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 336.562 | 0.000 | 336.562 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 262.261 | 0.000 | 262.261 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.139 | 0.474 | 0.209 | 0.105 |
| JAX jit (static dictionary) | 0.157 | 0.463 | 0.085 | 0.044 |
| PyTorch (static dictionary) | 0.086 | 2.607 | 0.035 | 0.004 |
| PyTorch (torch.compile) | 0.078 | 5.163 | 2.889 | 2.123 |
| Numba (parallel) | — | 0.073 | — | 0.491 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 136.297 | 69.241 | 205.538 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 102.966 | 0.000 | 102.966 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.375 | 2.117 | 0.418 | 0.330 |
| JAX jit (packed gather) | 0.384 | 8.773 | 0.101 | 0.070 |
| PyTorch (packed gather) | 1.631 | 88.754 | 0.090 | 0.087 |
| PyTorch (torch.compile) | 0.278 | 2.011 | 3.154 | 2.033 |
| Numba (parallel) | — | 1.903 | — | 0.677 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 338.466 | 65.246 | 403.712 | 0 | 0 |
    | Parakeet | 32-core CPU | 217.095 | 0.000 | 217.095 | 0 | 0 |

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
| Parakeet | 0.319 | 2.221 | 2.522 | 0.753 |
| PyTorch matmul | 0.055 | 3,303.324 | 0.156 | 3.147 |
| torch.compile | 0.138 | 3,422.227 | 0.131 | 3.542 |
| JAX (jit) | 0.130 | 1.766 | 1.305 | 0.030 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 591.753 | 1,741.009 | 2,332.762 | 0 | 0 |
    | Parakeet | 32-core CPU | 748.067 | 0.000 | 748.067 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.325 | 0.592 | 2.381 | 0.566 |
| PyTorch matmul | 0.095 | 111.009 | 0.001 | 0.111 |
| torch.compile | 0.111 | 111.859 | 0.157 | 0.218 |
| JAX (jit) | 0.095 | 0.861 | 0.978 | 0.027 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 618.592 | 1,746.624 | 2,365.216 | 0 | 0 |
    | Parakeet | 32-core CPU | 562.878 | 0.000 | 562.878 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.316 | 2.283 | 2.433 | 0.213 |
| PyTorch matmul | 0.050 | 2.670 | 0.130 | 0.010 |
| torch.compile | 0.102 | 2.886 | 0.122 | 0.088 |
| JAX (jit) | 0.131 | 1.117 | 1.360 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 311.228 | 1,975.800 | 2,287.029 | 0 | 0 |
    | Parakeet | 32-core CPU | 208.943 | 0.000 | 208.943 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.330 | 0.527 | 2.345 | 0.409 |
| PyTorch matmul | 0.096 | 0.319 | 0.001 | 0.001 |
| torch.compile | 0.109 | 0.354 | 0.151 | 0.103 |
| JAX (jit) | 0.112 | 0.516 | 1.255 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 341.015 | 1,994.973 | 2,335.988 | 0 | 0 |
    | Parakeet | 32-core CPU | 406.030 | 0.000 | 406.030 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.606 | 3.374 | 0.003 | 0.367 |
| PyTorch eager | 0.489 | 5.691 | 0.001 | 0.004 |
| torch.compile | 0.436 | 1.385 | 1.342 | 1.611 |
| JAX (jit value_and_grad) | 0.198 | 2.563 | 0.202 | 0.071 |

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
| Parakeet (native module) | 6.841 | 17.814 | 10.617 | 5.136 |
| PyTorch eager | 6.747 | 9.832 | 0.008 | 0.011 |
| torch.compile | 2.879 | 4.171 | 5.290 | 3.587 |
| JAX (jit value_and_grad) | 1.219 | 19.109 | 59.668 | 0.671 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 2,391.277 | 2,391.277 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.498 | 2.395 | 2.339 | 0.739 |
| PyTorch eager | 0.247 | 0.738 | 0.082 | 0.005 |
| torch.compile | 0.273 | 0.863 | 4.070 | 2.948 |
| JAX (jit) | 0.386 | 0.887 | 8.921 | 0.035 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,618.197 | 618.979 | 2,237.177 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 628.655 | 0.000 | 628.655 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.665 | 1.537 | 0.833 | 0.412 |
| Parakeet (resident arrays) | 0.288 | 1.214 | 0.256 | 0.182 |
| xarray with CuPy | 0.772 | — | 0.297 | — |
| JAX (jit) | 0.257 | 37.723 | 0.447 | 0.092 |
| PyTorch (eager) | 0.484 | 14.763 | 0.041 | 0.019 |
| PyTorch (torch.compile) | 0.126 | 8.985 | 3.902 | 2.364 |
| xarray with NumPy | — | 71.603 | — | 0.070 |
| Numba (parallel) | — | 2.791 | — | 0.867 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 473.478 | 329.734 | 803.212 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 251.914 | 0.415 | 252.329 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 291.911 | 0.000 | 291.911 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 179.260 | 0.000 | 179.260 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.892 | 2.070 | 0.910 | 0.570 |
| Parakeet (resident arrays) | 0.200 | 0.176 | 0.338 | 0.211 |
| xarray with CuPy | 1.377 | — | 0.159 | — |
| JAX (jit) | 0.127 | 1.726 | 0.275 | 0.041 |
| PyTorch (eager) | 0.147 | 0.736 | 0.077 | 0.004 |
| PyTorch (torch.compile) | 0.058 | 0.859 | 1.227 | 0.839 |
| xarray with NumPy | — | 29.839 | — | 0.043 |
| Numba (parallel) | — | 0.024 | — | 0.576 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 392.708 | 508.356 | 901.064 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 187.591 | 147.156 | 334.747 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 566.244 | 0.000 | 566.244 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 209.689 | 0.000 | 209.689 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.463 | 0.618 | 0.455 | 0.277 |
| CuPy sparse | 1.117 | — | 0.897 | — |
| PyTorch (sparse CSR) | 0.327 | 0.439 | 0.079 | 0.004 |
| JAX (jit segment_sum) | 1.052 | 34.787 | 0.120 | 0.098 |
| SciPy sparse | — | 45.266 | — | 0.045 |
| Numba (parallel) | — | 0.351 | — | 1.111 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 295.993 | 149.328 | 445.321 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 272.930 | 0.000 | 272.930 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.558 | 1.768 | 0.614 | 0.336 |
| CuPy | 2.275 | — | 1.807 | — |
| Parakeet (Arrow batch to result) | 6.497 | 4.818 | 0.009 | 0.009 |
| PyTorch (eager) | 1.139 | 2.720 | 0.117 | 0.006 |
| JAX (jit) | 0.250 | 3.086 | 0.387 | 0.164 |
| NumPy | — | 4.540 | — | 0.009 |
| Numba (parallel) | — | 4.173 | — | 1.405 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 339.075 | 265.297 | 604.373 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 329.504 | 0.000 | 329.504 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 11.967 | 4.247 | 4.710 | 1.010 |
| CuPy | 1.926 | — | 0.906 | — |
| PyTorch (unique + bincount) | 2.330 | 4.106 | 0.140 | 0.009 |
| JAX (jit sort + segment_sum) | 1.615 | 8.122 | 0.148 | 0.092 |
| NumPy | — | 35.057 | — | 0.040 |
| Numba (parallel) | — | 0.245 | — | 2.122 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 770.302 | 566.035 | 1,336.337 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 899.057 | 0.000 | 899.057 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.437 | 1.093 | 2.401 | 1.100 |
| CuPy | 1.084 | — | 1.719 | — |
| PyTorch (eager) | 0.668 | 19.417 | 0.186 | 0.019 |
| JAX (jit) | 7.147 | 13.894 | 1.746 | 0.667 |
| NumPy | — | 61.125 | — | 0.061 |
| Numba (parallel) | — | 0.373 | — | 1.672 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,260.799 | 1,117.578 | 2,378.377 | 0 | 0 |
    | Parakeet | 32-core CPU | 994.068 | 0.000 | 994.068 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.371 | 1.201 | 0.962 | 0.690 |
| CuPy | 0.555 | — | 1.050 | — |
| PyTorch (autograd) | 1.068 | 1.113 | 0.109 | 0.007 |
| JAX (jit value_and_grad) | 0.163 | 0.486 | 0.253 | 0.072 |
| NumPy | — | 2.959 | — | 0.003 |
| Numba (parallel) | — | 0.061 | — | 1.362 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 489.560 | 465.576 | 955.136 | 0 | 0 |
    | Parakeet | 32-core CPU | 686.281 | 0.000 | 686.281 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.217 | 0.722 | 1.541 | 0.490 |
| CuPy | 0.331 | — | 0.332 | — |
| PyTorch (eager) | 0.239 | 0.539 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.074 | 11.995 | 3.720 | 2.301 |
| JAX (jit) | 0.109 | 0.426 | 0.095 | 0.046 |
| NumPy | — | 1.909 | — | 0.002 |
| Numba (parallel) | — | 0.040 | — | 0.629 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,375.105 | 159.827 | 1,534.932 | 2 | 0 |
    | Parakeet | 32-core CPU | 487.357 | 0.000 | 487.357 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.398 | 1.605 | 1.007 | 0.742 |
| CuPy | 0.957 | — | 0.002 | — |
| PyTorch (autograd) | 1.310 | 1.858 | 0.002 | 0.120 |
| JAX (jit value_and_grad) | 0.172 | 0.999 | 0.173 | 0.081 |
| NumPy | — | 5.436 | — | 0.006 |
| Numba (parallel) | — | 0.083 | — | 1.121 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 621.548 | 377.377 | 998.925 | 5 | 0 |
    | Parakeet | 32-core CPU | 738.835 | 0.000 | 738.835 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.218 | 0.362 | 1.143 | 0.226 |
| CuPy | 0.137 | — | 0.349 | — |
| PyTorch (eager) | 0.107 | 0.289 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.106 | 0.077 | 0.711 | 0.704 |
| JAX (jit) | 0.105 | 0.132 | 0.409 | 0.035 |
| NumPy | — | 1.576 | — | 0.002 |
| Numba (parallel) | — | 23.996 | — | 2.569 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 332.592 | 722.837 | 1,055.429 | 0 | 0 |
    | Parakeet | 32-core CPU | 223.819 | 0.000 | 223.819 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.103 | 0.028 | 0.249 | 0.138 |
| RDKit bulk (CPU) | 0.141 | 0.092 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.307 | 0.517 | 0.032 | 0.001 |
| PyTorch (torch.compile) | 0.057 | 0.077 | 0.803 | 0.941 |
| JAX (jit popcount) | 0.100 | 0.031 | 0.072 | 0.051 |
| Numba (parallel) | — | 0.014 | — | 0.518 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 167.883 | 78.272 | 246.155 | 0 | 0 |
    | Parakeet | 32-core CPU | 136.418 | 0.000 | 136.418 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.218 | 29.792 | 0.096 | 0.031 |
| RDKit parse and bulk (CPU) | 30.103 | 19.083 | 0.030 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.11/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.249 | 1.990 | 0.594 | 0.420 |
| JAX ragged_dot | 1.073 | 35.063 | 7.025 | 0.089 |
| PyTorch (grouped matmul) | 1.858 | 2.628 | 0.032 | 0.016 |
| Numba (parallel) | — | 2.838 | — | 0.808 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 429.223 | 151.519 | 580.742 | 0 | 0 |
    | Parakeet | 32-core CPU | 293.071 | 0.000 | 293.071 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.203 | 0.291 | 0.254 | 0.159 |
| CuPy | 0.578 | — | 0.634 | — |
| PyTorch (eager) | 0.456 | 9.396 | 0.110 | 0.011 |
| PyTorch (torch.compile) | 0.331 | 5.784 | 3.382 | 2.526 |
| JAX (jit) | 0.286 | 5.101 | 0.132 | 0.062 |
| NumPy | — | 18.711 | — | 0.023 |
| Numba (parallel) | — | 0.131 | — | 0.610 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 182.409 | 67.025 | 249.435 | 0 | 0 |
    | Parakeet | 32-core CPU | 155.596 | 0.000 | 155.596 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.193 | 0.182 | 0.225 | 0.123 |
| CuPy | 0.391 | — | 0.212 | — |
| PyTorch (eager) | 0.285 | 5.419 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.319 | 5.431 | 0.290 | 0.696 |
| JAX (jit) | 0.246 | 3.855 | 0.045 | 0.045 |
| NumPy | — | 6.619 | — | 0.008 |
| Numba (parallel) | — | 0.159 | — | 0.342 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 151.894 | 69.480 | 221.374 | 0 | 0 |
    | Parakeet | 32-core CPU | 121.143 | 0.000 | 121.143 | 0 | 0 |

<!-- end measurements -->
