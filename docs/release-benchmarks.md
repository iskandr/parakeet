# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.3 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.3) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 10.030 | 110.945 | 1.346 | 1.342 |
| Parakeet (comprehension) | 10.034 | 108.876 | 0.339 | 0.414 |
| Parakeet (par.* combinators) | 10.198 | 111.288 | 0.987 | 0.429 |
| Parakeet (par.map) | 10.023 | 109.137 | 0.335 | 0.423 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.038 | 396.721 | 0.191 | 0.455 |
| torch.compile | 4.898 | 232.236 | 8.931 | 16.799 |
| PyTorch (blocked GEMM) | 14.543 | 4,864.835 | 0.015 | 4.757 |
| torch.compile (broadcast) | 18.689 | — | 4.512 | — |
| JAX jit | 32.794 | — | 4.813 | — |
| JAX jit (blocked GEMM) | 8.227 | 159.540 | 2.157 | 0.329 |
| Faiss (IndexFlatL2) | 5.274 | 79.990 | 0.078 | 0.119 |
| PyKeOps | 15.900 | 333.365 | 0.141 | 7.610 |
| Numba (parallel) | — | 477.023 | — | 1.895 |
| SciPy (cKDTree) | — | 924.825 | — | 0.774 |
| scikit-learn (brute) | — | 1,796.062 | — | 1.784 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 388.706 | — | 1.389 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 639.645 | 667.913 | 1,307.558 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 323.590 | 1.294 | 324.884 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 318.280 | 654.190 | 972.470 | 0 | 0 |
    | Parakeet (par.map) | A100 | 319.091 | 1.306 | 320.396 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 654.156 | 0.000 | 654.156 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 300.391 | 0.000 | 300.391 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 308.989 | 0.000 | 308.989 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 305.448 | 0.000 | 305.448 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.571 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.648 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.648 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.713 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.429 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.717 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.438 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.778 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.948 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.112 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.819 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.992 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.493 | 92.917 | 1.945 | 0.946 |
| Parakeet (par.nn helpers) | 12.192 | 93.284 | 0.384 | 0.738 |
| Parakeet (comprehension) | 12.336 | 90.932 | 0.964 | 0.848 |
| Parakeet (par.* combinators) | 11.425 | 93.015 | 0.377 | 0.855 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.458 | 430.282 | 0.032 | 0.433 |
| torch.compile | 3.832 | 181.217 | 4.739 | 1.308 |
| PyTorch (blocked GEMM) | 13.109 | 3,239.840 | 0.024 | 3.171 |
| torch.compile (broadcast) | 9.854 | — | 5.334 | — |
| JAX jit | 20.809 | — | 1.788 | — |
| JAX jit (blocked GEMM) | 6.146 | 250.665 | 2.597 | 0.351 |
| PyKeOps | 13.454 | 281.814 | 0.119 | 5.903 |
| Numba (parallel) | — | 320.564 | — | 1.560 |
| SciPy (cdist) | — | 4,812.272 | — | 5.201 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 325.867 | — | 1.452 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 362.191 | 1,565.608 | 1,927.798 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 366.104 | 1.084 | 367.188 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 243.174 | 704.899 | 948.073 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 359.455 | 1.086 | 360.541 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 821.525 | 0.000 | 821.525 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 643.286 | 0.000 | 643.286 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 755.044 | 0.000 | 755.044 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 718.336 | 0.000 | 718.336 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.502 | 106.350 | 4.201 | 0.747 |
| Parakeet (par.nn helpers) | 5.501 | 105.898 | 0.288 | 0.739 |
| Parakeet (par.* combinators) | 5.463 | 105.349 | 4.204 | 0.897 |
| CuPy | 35.356 | — | 1.114 | — |
| PyTorch SDPA | 3.397 | 8,588.294 | 0.013 | 9.894 |
| torch.compile | 3.453 | 8,171.179 | 0.135 | 8.407 |
| JAX jit | 6.581 | — | 2.469 | — |
| JAX jit (causal SDPA) | 6.561 | 596.232 | 0.650 | 0.513 |
| Numba (parallel) | — | 543.956 | — | 1.837 |
| NumPy | — | 3,714.135 | — | 4.098 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 270.237 | 3,920.630 | 4,190.867 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 273.833 | 3.543 | 277.376 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 356.911 | 3,836.068 | 4,192.980 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 635.647 | 0.000 | 635.647 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 630.337 | 0.000 | 630.337 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 788.643 | 0.000 | 788.643 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 5.556 | 2.718 | 0.545 | 0.267 |
| Parakeet (comprehension) | 5.503 | 2.681 | 0.365 | 0.253 |
| Parakeet (NumPy broadcast) | 7.050 | 2.586 | 0.323 | 0.261 |
| Parakeet (for loop) | 7.078 | 2.672 | 0.375 | 0.254 |
| CuPy | 13.660 | — | 1.114 | — |
| PyTorch (scatter_add) | 10.630 | 41.372 | 0.069 | 0.042 |
| torch.compile | 5.380 | 41.336 | 0.814 | 0.976 |
| JAX jit | 6.854 | — | 0.417 | — |
| JAX jit (segment sum) | 8.651 | 42.887 | 0.490 | 0.099 |
| Numba (parallel) | — | 5.325 | — | 1.400 |
| Numba (serial) | — | 22.932 | — | 0.337 |
| NumPy | — | 66.987 | — | 0.068 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 296.768 | 237.619 | 534.387 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 275.464 | 79.486 | 354.950 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 282.674 | 28.998 | 311.672 | 3 | 0 |
    | Parakeet (for loop) | A100 | 275.158 | 87.484 | 362.642 | 1 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 262.114 | 0.000 | 262.114 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 248.003 | 0.000 | 248.003 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 256.497 | 0.000 | 256.497 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 249.629 | 0.000 | 249.629 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 687.340 | 51.707 | 2.456 | 1.003 |
| Parakeet (BFS->DFS) | 690.588 | 51.011 | 2.458 | 1.190 |
| XGBoost (CUDA hist, 1 tree) | 8.213 | — | 0.055 | — |
| CatBoost (CUDA, 1 tree) | 1,213.703 | — | 0.358 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 223.186 | — | 0.972 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 227.938 | — | 1.041 |
| CatBoost (CPU, 1 tree) | — | 144.393 | — | 0.210 |
| scikit-learn (HistGB) | — | 389.796 | — | 0.441 |
| LightGBM (1 tree) | — | 12.338 | — | 0.876 |
| XGBoost (hist, 1 tree) | — | 3.708 | — | 0.388 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 886.532 | 265.891 | 1,152.424 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,003.035 | 362.982 | 1,366.017 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 736.605 | 0.000 | 736.605 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 881.485 | 0.000 | 881.485 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 805.347 | 0.000 | 805.347 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,134.366 | 0.000 | 1,134.366 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 385.597 | 26.769 | 0.450 | 0.030 |
| Parakeet (BFS->DFS) | 382.487 | 25.951 | 0.401 | 0.027 |
| XGBoost (CUDA hist, 1 tree) | 8.161 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,209.490 | — | 0.287 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 120.171 | — | 0.122 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 131.179 | — | 0.124 |
| CatBoost (CPU, 1 tree) | — | 138.083 | — | 0.156 |
| scikit-learn (HistGB) | — | 386.690 | — | 0.392 |
| LightGBM (1 tree) | — | 25.611 | — | 0.138 |
| XGBoost (hist, 1 tree) | — | 3.733 | — | 0.046 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.667 | 175.323 | 2.976 | 0.588 |
| Parakeet (par.nn helpers) | 15.653 | 175.181 | 0.250 | 0.584 |
| Parakeet (par.* combinators) | 12.136 | 175.626 | 0.702 | 0.702 |
| CuPy | 19.267 | — | 0.926 | — |
| PyTorch (cross_entropy) | 6.040 | 213.956 | 0.007 | 0.279 |
| torch.compile | 3.912 | 142.549 | 2.069 | 1.351 |
| JAX jit | 4.336 | — | 2.290 | — |
| JAX jit (blocked logsumexp) | 7.522 | 131.450 | 1.633 | 0.206 |
| Numba (parallel) | — | 856.999 | — | 1.657 |
| NumPy | — | 895.527 | — | 0.902 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,530.590 | 425.380 | 2,955.970 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 229.209 | 0.837 | 230.046 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 269.035 | 416.259 | 685.294 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 409.489 | 0.000 | 409.489 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 407.587 | 0.000 | 407.587 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 525.079 | 0.000 | 525.079 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.383 | 17.460 | 0.524 | 0.052 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.163 | 20.953 | 10.753 | 7.412 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.634 | 22.089 | 6.672 | 7.400 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.325 | Not run on this backend | 9.716 | — | 7.7e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.417 | Not run on this backend | 7.640 | — | 7.6e-05 | — | 111 |
| torch.compile FP32 | 4.290 | 12.006 | 19.698 | 22.025 | 5.9e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.246 | — | 6.117 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 4.362 | — | 10.452 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.352 | 15.752 | 58.384 | 0.574 | 9.7e-08 | 9.9e-08 | — |
| JAX jit TF32 | 1.878 | — | 18.442 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,649.222 | 3,748.181 | 10,397.404 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,482.935 | 2,014.736 | 6,497.671 | 20 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,284.457 | 7,242.809 | 9,527.266 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,802.415 | 4,666.749 | 7,469.164 | 50 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 7,361.899 | 0.000 | 7,361.899 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,344.293 | 0.000 | 7,344.293 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.631 | 79.623 | 0.035 | 0.117 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.814 | 121.608 | 9.433 | 10.602 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 14.225 | 119.442 | 7.446 | 11.461 | 1.5e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 5.859 | Not run on this backend | 8.595 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 6.188 | Not run on this backend | 5.755 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 8.547 | 54.242 | 12.984 | 8.171 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.126 | — | 9.955 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.610 | — | 10.593 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.598 | 149.324 | 87.038 | 0.904 | 1.8e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.794 | — | 27.498 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,242.544 | 2,850.510 | 9,093.055 | 38 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,167.606 | 983.108 | 7,150.715 | 48 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,840.325 | 4,444.552 | 8,284.878 | 103 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,737.101 | 1,728.575 | 5,465.676 | 128 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,440.434 | 0.000 | 10,440.434 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 11,281.293 | 0.000 | 11,281.293 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.146 | 437.168 | 0.069 | 0.582 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 47.360 | 508.610 | 8.820 | 14.590 | 1.9e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 48.894 | 485.557 | 8.809 | 16.267 | 2e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 18.128 | Not run on this backend | 5.610 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 21.137 | Not run on this backend | 5.496 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.893 | 307.635 | 17.937 | 11.165 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.890 | — | 15.757 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.242 | — | 12.387 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.666 | 605.041 | 80.443 | 1.573 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.698 | — | 29.364 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,825.382 | 374.049 | 8,199.431 | 50 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,880.455 | 454.378 | 8,334.833 | 51 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,876.590 | 257.040 | 5,133.630 | 135 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,809.327 | 263.861 | 5,073.188 | 136 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,999.882 | 0.000 | 13,999.882 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 15,677.206 | 0.000 | 15,677.206 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.3/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.399 | 396.215 | 0.664 | 2.246 |
| Parakeet (2D comprehension) | 4.486 | 375.283 | 0.427 | 0.704 |
| PyTorch (CUDA eager) | 98.930 | — | 0.149 | — |
| PyTorch (CUDA torch.compile) | 28.436 | — | 3.804 | — |
| JAX (CUDA jit) | 13.299 | — | 11.872 | — |
| Numba (parallel) | — | 307.799 | — | 1.163 |
| PyTorch (shifted stencil) | — | 4,377.481 | — | 4.159 |
| PyTorch (torch.compile) | — | 1,477.690 | — | 16.698 |
| JAX (jit shifted stencil) | — | 934.176 | — | 1.239 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 469.743 | 171.738 | 641.481 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 253.129 | 166.176 | 419.304 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,845.818 | 0.000 | 1,845.818 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 322.030 | 0.000 | 322.030 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.579 | 140.473 | 2.763 | 0.997 |
| Parakeet (online parfor, O(N) mem) | 424.453 | 211.331 | 1.295 | 1.013 |
| PyTorch (CUDA eager) | 15.971 | — | 0.227 | — |
| PyTorch (CUDA torch.compile) | 3.299 | — | 0.683 | — |
| JAX (CUDA jit) | 5.168 | — | 0.405 | — |
| Numba (parallel online) | — | 315.420 | — | 1.687 |
| PyTorch (cdist + logsumexp) | — | 159.703 | — | 0.169 |
| PyTorch (torch.compile) | — | 56.977 | — | 1.105 |
| JAX (jit + logsumexp) | — | 89.216 | — | 0.213 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,592.608 | 1,152.614 | 2,745.222 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 620.525 | 209.972 | 830.498 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 859.486 | 0.000 | 859.486 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 798.583 | 0.000 | 798.583 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.217 | 64.901 | 0.296 | 0.248 |
| Parakeet (NumPy vectorized) | 6.726 | 65.795 | 0.508 | 0.367 |
| PyTorch (CUDA eager) | 454.732 | — | 0.473 | — |
| PyTorch (CUDA torch.compile) | 20.037 | — | 1.236 | — |
| JAX (CUDA jit) | 10.966 | — | 0.243 | — |
| Numba (parallel) | — | 370.213 | — | 0.826 |
| PyTorch (vectorized RK4) | — | 4,980.224 | — | 5.110 |
| PyTorch (torch.compile) | — | 74.590 | — | 1.627 |
| JAX (jit + fori_loop) | — | 462.006 | — | 0.548 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 188.266 | 98.947 | 287.212 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 334.937 | 161.536 | 496.473 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 180.824 | 0.000 | 180.824 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 300.068 | 0.000 | 300.068 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.891 | 52.728 | 0.797 | 0.408 |
| Parakeet (par.value_and_grad) | 31.001 | 54.209 | 0.738 | 1.014 |
| Parakeet (closed-form grad) | 27.828 | 50.716 | 0.564 | 0.429 |
| PyTorch (CUDA autograd) | 36.935 | — | 0.107 | — |
| PyTorch (CUDA torch.compile) | 13.240 | — | 3.365 | — |
| JAX (CUDA jit + value_and_grad) | 8.504 | — | 1.043 | — |
| NumPy (vectorized GD) | — | 212.615 | — | 0.241 |
| Numba (parallel) | — | 40.874 | — | 1.103 |
| PyTorch (autograd GD) | — | 100.475 | — | 0.105 |
| PyTorch (torch.compile) | — | 70.509 | — | 1.575 |
| JAX (jit + value_and_grad) | — | 377.797 | — | 0.473 |
| scikit-learn (L-BFGS solver) | — | 101.874 | — | 0.105 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 397.940 | 375.983 | 773.922 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 402.783 | 295.553 | 698.336 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 341.030 | 187.117 | 528.147 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 358.460 | 0.000 | 358.460 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 956.329 | 0.000 | 956.329 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 378.420 | 0.000 | 378.420 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.056 | 9.336 | 0.364 | 0.978 |
| Parakeet (comprehension) | 4.295 | 11.254 | 0.342 | 0.362 |
| JAX (sorted segment sum) | 7.864 | — | 0.204 | — |
| CuPy (CSR SpMV) | 6.503 | — | 9.712 | — |
| PyTorch (CUDA sparse CSR mm) | 3.236 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 8.926 | — | 0.364 |
| SciPy (scipy.sparse CSR) | — | 56.207 | — | 0.062 |
| Numba (parallel) | — | 72.533 | — | 1.227 |
| PyTorch (sparse CSR mm) | — | 11.005 | — | 0.110 |
| JAX (jit segment_sum) | — | 84.183 | — | 0.150 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 254.189 | 95.726 | 349.915 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 255.089 | 73.527 | 328.616 | 2 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 476.555 | 0.000 | 476.555 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 351.922 | 0.000 | 351.922 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 353.943 | 0.000 | 353.943 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.661 | 1.904 | 0.614 | 0.207 |
| JAX (batched anti-diagonals) | 4.621 | 64.112 | 0.138 | 0.139 |
| PyTorch (CUDA anti-diagonals) | 78.219 | — | 0.103 | — |
| PyTorch (CUDA torch.compile) | 9.919 | — | 1.807 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.734 | — | 0.230 |
| Numba (parallel) | — | 1.807 | — | 1.050 |
| NumPy (anti-diagonal batched) | — | 550.688 | — | 0.581 |
| PyTorch (anti-diagonal batched) | — | 135.522 | — | 0.140 |
| PyTorch (torch.compile) | — | 15.647 | — | 2.533 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 321.221 | 287.723 | 608.944 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 202.943 | 0.000 | 202.943 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 175.090 | 0.000 | 175.090 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.188 | 0.698 | 0.773 | 0.258 |
| JAX (jit + lax.scan) | 3.606 | 27.962 | 0.335 | 0.112 |
| PyTorch (CUDA batched vectorized) | 15.294 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.201 | — | 1.295 | — |
| NumPy (batched vectorized) | — | 467.848 | — | 0.488 |
| Numba (parallel) | — | 1.706 | — | 1.082 |
| PyTorch (batched vectorized) | — | 43.349 | — | 0.044 |
| PyTorch (torch.compile) | — | 25.075 | — | 0.844 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 365.518 | 400.688 | 766.206 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 254.443 | 0.000 | 254.443 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.947 | 42.403 | 1.418 | 1.106 |
| Parakeet (comprehension) | 0.940 | 42.080 | 0.276 | 0.165 |
| Parakeet (par.map) | 0.944 | 41.827 | 0.278 | 0.165 |
| PyTorch (eager) | 7.523 | 612.913 | 0.079 | 0.696 |
| PyTorch (torch.compile) | 1.008 | 26.324 | 3.632 | 3.150 |
| JAX (jit) | 1.172 | 47.965 | 0.235 | 0.115 |
| Parakeet (loop, 1T) | Not run on this backend | 42.149 | — | 0.164 |
| NumPy (broadcast) | — | 1,877.470 | — | 1.865 |
| Numba (parallel) | — | 51.942 | — | 0.847 |
| Numba (1T) | — | 907.476 | — | 1.111 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,293.981 | 111.045 | 1,405.027 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 166.106 | 105.361 | 271.467 | 0 | 0 |
    | Parakeet (par.map) | A100 | 167.240 | 106.601 | 273.840 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 945.033 | 0.000 | 945.033 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 129.188 | 0.000 | 129.188 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 128.828 | 0.000 | 128.828 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 127.957 | 0.000 | 127.957 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.243 | 54.520 | 0.244 | 0.057 |
| Parakeet (comprehension) | 1.394 | 54.658 | 0.276 | 0.179 |
| PyTorch (eager) | 345.120 | 14,792.826 | 0.378 | 15.080 |
| PyTorch (torch.compile) | 58.963 | 3,698.108 | 0.735 | 4.534 |
| JAX (jit) | 61.843 | 1,646.999 | 0.168 | 1.671 |
| Parakeet (loop, 1T) | Not run on this backend | 1,689.808 | — | 1.832 |
| NumPy (vectorized) | — | 30,187.806 | — | 30.352 |
| Numba (parallel) | — | 128.360 | — | 0.868 |
| Numba (1T) | — | 1,660.281 | — | 1.828 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 150.990 | 88.807 | 239.797 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 182.009 | 88.950 | 270.959 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 121.632 | 0.000 | 121.632 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 96.515 | 0.000 | 96.515 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.370 | 2.808 | 0.450 | 0.004 |
| Parakeet (NumPy) | 0.384 | 6.418 | 0.428 | 0.168 |
| Parakeet (comprehension) | 0.431 | 6.224 | 0.518 | 0.176 |
| PyTorch (eager) | 18.381 | 2,435.035 | 0.033 | 2.347 |
| PyTorch (torch.compile) | 2.149 | 43.980 | 7.258 | 3.774 |
| JAX (jit) | 2.111 | 4,114.921 | 0.225 | 4.107 |
| Parakeet (loop, 1T) | Not run on this backend | 161.113 | — | 0.374 |
| NumPy (broadcast) | — | 7,618.995 | — | 7.628 |
| Numba (parallel) | — | 16.611 | — | 0.438 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 225.432 | 219.645 | 445.077 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 209.519 | 214.303 | 423.822 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 315.821 | 197.813 | 513.633 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 159.077 | 0.000 | 159.077 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 168.949 | 0.000 | 168.949 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 211.266 | 0.000 | 211.266 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.963 | 11.509 | 0.408 | 0.238 |
| Parakeet (par.parfor) | 2.123 | 11.802 | 0.363 | 0.222 |
| Parakeet (comprehension) | 2.178 | 10.424 | 0.378 | 0.232 |
| PyTorch (eager) | 8.263 | 264.192 | 0.009 | 0.274 |
| PyTorch (torch.compile) | 1.631 | 4.247 | 0.701 | 0.770 |
| JAX (jit) | 8.986 | 346.929 | 0.100 | 0.389 |
| Parakeet (loop, 1T) | Not run on this backend | 74.279 | — | 0.281 |
| NumPy (slicing) | — | 577.160 | — | 0.606 |
| Numba (parallel) | — | 5.864 | — | 0.433 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 206.020 | 195.642 | 401.662 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 198.322 | 158.476 | 356.798 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 207.224 | 165.113 | 372.337 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 224.153 | 0.000 | 224.153 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 209.813 | 0.000 | 209.813 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 218.715 | 0.000 | 218.715 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 203.287 | 0.000 | 203.287 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.175 | 17.462 | 0.359 | 0.008 |
| Parakeet (SciPy lfilter) | 68.441 | 17.419 | 0.376 | 0.155 |
| PyTorch (parallel scan) | 2.104 | 45.536 | 0.080 | 0.039 |
| PyTorch (torch.compile) | 1.496 | 20.880 | 1.548 | 1.549 |
| JAX (associative_scan) | 3.849 | 88.055 | 2.123 | 0.674 |
| Parakeet (1T) | Not run on this backend | 170.314 | — | 0.289 |
| SciPy (lfilter) | — | 222.956 | — | 0.225 |
| Numba (1T) | — | 152.812 | — | 0.264 |
| Numba (parallel) | — | 104.702 | — | 1.018 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 152.393 | 201.669 | 354.062 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 193.530 | 98.364 | 291.894 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 143.123 | 0.000 | 143.123 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 117.533 | 0.000 | 117.533 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 22.596 | 37.073 | 1.082 | 0.491 |
| Parakeet (comprehension) | 17.762 | 38.759 | 0.921 | 0.480 |
| PyTorch (cdist + scatter) | 4.233 | 193.177 | 0.028 | 0.171 |
| PyTorch (torch.compile) | 2.075 | 133.829 | 2.011 | 1.791 |
| JAX (jit) | 5.005 | 43.879 | 0.592 | 0.099 |
| Parakeet (loop, 1T) | Not run on this backend | 410.656 | — | 0.662 |
| NumPy (matmul + add.at) | — | 717.289 | — | 0.718 |
| Numba (parallel) | — | 52.802 | — | 2.383 |
| scikit-learn (KMeans, 1 iter) | — | 156.059 | — | 0.190 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 454.717 | 598.749 | 1,053.465 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 446.571 | 451.316 | 897.887 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 449.254 | 0.000 | 449.254 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 438.910 | 0.000 | 438.910 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 250.075 | 0.000 | 250.075 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.3/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.804 | 0.500 | 0.555 | 0.284 |
| Parakeet (Biotite sequences to score) | 14.437 | 2.440 | 0.763 | 0.392 |
| CuPy RawKernel (Gotoh affine DP) | 6.391 | — | 0.108 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.965 | — | 0.593 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.206 | — | 0.731 |
| Biopython (C PairwiseAligner) | — | 13.269 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.417 | — | 0.023 |
| parasail (C SIMD) | — | 9.655 | — | 0.010 |
| Numba (parallel) | — | 0.337 | — | 1.199 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 352.988 | 187.394 | 540.381 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 507.632 | 234.210 | 741.843 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 282.103 | 0.000 | 282.103 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 590.504 | 0.000 | 590.504 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 711.426 | 0.000 | 711.426 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 387.710 | 0.000 | 387.710 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.571 | 0.413 | 0.812 | 0.463 |
| Parakeet (list[str] to result) | 2.236 | 0.807 | 0.646 | 0.221 |
| Parakeet (pandas Arrow strings to result) | 2.242 | 0.746 | 0.376 | 0.221 |
| CuPy RawKernel (Myers 64-bit) | 0.258 | — | 0.168 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.837 | — | 0.178 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.810 | — | 0.180 |
| edlib (C++ Myers) | — | 6.234 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.792 | — | 0.005 |
| Numba (parallel) | — | 0.140 | — | 1.669 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 604.890 | 194.205 | 799.095 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 376.908 | 260.466 | 637.374 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 366.086 | 0.988 | 367.074 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 355.236 | 0.000 | 355.236 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 172.085 | 0.000 | 172.085 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 174.841 | 0.000 | 174.841 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 218.911 | 0.000 | 218.911 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 218.405 | 0.000 | 218.405 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.213 | 1.505 | 1.100 | 0.903 |
| PyTorch (float32) | 0.886 | 8.100 | 0.140 | 0.008 |
| PyTorch (torch.compile float32) | 0.836 | 3.239 | 3.178 | 3.065 |
| JAX (jit float32) | 0.411 | 12.148 | 1.631 | 0.077 |
| Parakeet (tiled, 1T) | Not run on this backend | 33.103 | — | 0.321 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.469 | — | 0.176 |
| RDKit (C++ BulkTanimoto) | — | 287.651 | — | 0.288 |
| Numba (parallel) | — | 1.420 | — | 0.715 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 380.456 | 713.534 | 1,093.990 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 899.318 | 0.000 | 899.318 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 286.968 | 0.000 | 286.968 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 116.490 | 0.000 | 116.490 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.604 | 0.466 | 5.076 | 2.365 |
| Parakeet (comprehension) | 0.658 | 0.554 | 5.159 | 2.285 |
| Parakeet (Biotite atoms to result) | 2.318 | 1.216 | 5.510 | 2.403 |
| PyTorch (batched SVD) | 2.371 | 7.783 | 0.895 | 0.011 |
| JAX (jit batched SVD) | 1.451 | 3.756 | 0.913 | 0.139 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.109 | — | 1.672 |
| NumPy (batched SVD) | — | 26.969 | — | 0.028 |
| Biotite (batched f32) | — | 24.993 | — | 0.026 |
| Numba (parallel) | — | 0.406 | — | 3.502 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,727.409 | 3,327.903 | 5,055.312 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,797.858 | 3,340.797 | 5,138.655 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,140.061 | 3,342.675 | 5,482.735 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,363.284 | 0.000 | 2,363.284 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,283.315 | 0.000 | 2,283.315 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,657.814 | 0.000 | 1,657.814 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,397.536 | 0.000 | 2,397.536 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.456 | 5.293 | 0.315 | 0.227 |
| PyTorch (scatter_add) | 0.281 | 20.932 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.423 | 29.485 | 0.065 | 0.066 |
| Parakeet (scatter, 1T) | Not run on this backend | 41.584 | — | 0.183 |
| Parakeet (naive loop, 1T) | Not run on this backend | 25.737 | — | 0.163 |
| NumPy (6× bincount) | — | 53.179 | — | 0.058 |
| Numba (1T) | — | 21.672 | — | 0.233 |
| Numba (parallel) | — | 14.233 | — | 1.852 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 236.526 | 73.087 | 309.613 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 214.254 | 0.000 | 214.254 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 137.174 | 0.000 | 137.174 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 134.223 | 0.000 | 134.223 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.144 | 0.691 | 0.532 | 0.282 |
| Parakeet (par.parfor) | 0.138 | 0.499 | 0.394 | 0.214 |
| Parakeet (NumPy) | 0.319 | 1.155 | 1.661 | 0.870 |
| Parakeet (Biotite atoms to result) | 2.839 | 1.741 | 2.339 | 1.703 |
| PyTorch (vectorized) | 0.489 | 265.158 | 0.007 | 0.234 |
| PyTorch (torch.compile) | 0.121 | 0.508 | 1.908 | 1.655 |
| JAX (jit) | 0.253 | 2.553 | 0.426 | 0.098 |
| Parakeet (loop, 1T) | Not run on this backend | 11.267 | — | 0.211 |
| NumPy (broadcast) | — | 41.398 | — | 0.049 |
| Biotite (dihedral) | — | 41.886 | — | 0.042 |
| Numba (parallel) | — | 0.596 | — | 0.818 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 363.372 | 161.636 | 525.008 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 257.293 | 130.740 | 388.033 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,114.999 | 532.339 | 1,647.338 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,602.683 | 717.275 | 2,319.959 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 211.379 | 0.000 | 211.379 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 279.195 | 0.000 | 279.195 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 867.247 | 0.000 | 867.247 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 197.535 | 0.000 | 197.535 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,697.565 | 0.000 | 1,697.565 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.004 | 1.110 | 0.600 | 0.236 |
| Parakeet (filter_pairs) | 1.904 | 1.895 | 0.622 | 0.217 |
| Parakeet (Biotite atoms to result) | 4.236 | 2.208 | 0.523 | 0.278 |
| PyTorch (cdist + nonzero) | 1.081 | 98.266 | 0.045 | 0.076 |
| JAX (jit pairwise + nonzero) | 6.922 | 219.772 | 1.302 | 0.579 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.729 | — | 0.989 |
| Parakeet (loop, 1T) | Not run on this backend | 18.448 | — | 0.212 |
| SciPy (cKDTree.query_pairs) | — | 5.395 | — | 0.006 |
| Biotite (CellList) | — | 7.049 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.171 | — | 1.054 |
| SciPy (cdist full matrix) | — | 109.801 | — | 0.112 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 274.620 | 318.912 | 593.532 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 324.487 | 290.880 | 615.368 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 320.609 | 192.224 | 512.833 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 986.946 | 0.000 | 986.946 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 233.200 | 0.000 | 233.200 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 213.420 | 0.000 | 213.420 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 191.916 | 0.000 | 191.916 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 272.188 | 0.000 | 272.188 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 14.608 | 6.458 | 0.771 | 0.587 |
| Parakeet (FASTQ text pairs to result) | 21.983 | 11.677 | 0.731 | 0.588 |
| CuPy RawKernel (rolling 21-mer) | 0.668 | — | 1.331 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 7.352 | — | 0.665 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 67.840 | — | 0.599 |
| Numba (parallel rolling) | — | 115.229 | — | 2.915 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 506.970 | 241.668 | 748.638 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 516.263 | 183.178 | 699.440 | 4 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 577.611 | 0.000 | 577.611 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 654.699 | 0.000 | 654.699 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 523.610 | 0.000 | 523.610 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 573.498 | 0.000 | 573.498 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.434 | 0.609 | 1.495 | 0.495 |
| Parakeet (list[str] to result) | 8.376 | 1.724 | 0.307 | 0.141 |
| CuPy RawKernel (unitig scoring) | 3.318 | — | 0.226 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.057 | — | 0.425 |
| Numba (same unitig scoring, parallel) | — | 0.271 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 1,103.044 | 372.082 | 1,475.125 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 185.189 | 109.021 | 294.211 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 490.237 | 0.000 | 490.237 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 411.167 | 0.000 | 411.167 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 136.844 | 0.000 | 136.844 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 11.278 | 6.266 | 1.122 | 0.854 |
| Parakeet (list[str] to abundance) | 30.103 | 20.405 | 1.113 | 0.955 |
| CuPy RawKernel (rolling EC + EM) | 4.880 | — | 1.279 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 71.565 | — | 0.610 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 77.837 | — | 0.777 |
| Numba (parallel EC + EM) | — | 10.020 | — | 4.589 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 861.937 | 232.987 | 1,094.924 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 849.732 | 211.131 | 1,060.863 | 11 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 844.526 | 0.000 | 844.526 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 536.880 | 0.000 | 536.880 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 695.086 | 0.000 | 695.086 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 927.727 | 0.000 | 927.727 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.317 | 1.674 | 2.792 | 1.038 |
| CuPy RawKernel (partition + assemble + translate) | 9.840 | — | 0.440 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.752 | — | 1.450 |
| Parakeet (1T) | Not run on this backend | 22.708 | — | 0.025 |
| Numba (parallel, 32T) | — | 42.084 | — | 9.897 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,878.879 | — | 1.897 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,713.559 | 668.547 | 2,382.106 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,335.947 | 0.000 | 1,335.947 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,030.853 | 0.000 | 1,030.853 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 5.834 | 2.852 | 0.699 | 0.526 |
| Parakeet (pandas, dense keys) | 5.804 | 3.982 | 0.564 | 0.498 |
| Parakeet (SeriesGroupBy .agg) | 5.807 | 3.885 | 0.372 | 0.387 |
| Parakeet (pandas, dynamic keys) | 11.161 | 6.094 | 1.270 | 0.758 |
| Parakeet (direct pd.DataFrame) | 30.107 | 8.444 | 0.800 | 0.695 |
| cuDF (GPU) | 9.954 | — | 0.232 | — |
| pandas (eager) | — | 148.152 | — | 0.157 |
| Polars | — | 20.973 | — | 0.042 |
| DuckDB | — | 6.424 | — | 0.010 |
| Numba (parallel) | — | 17.971 | — | 1.975 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 474.910 | 204.491 | 679.401 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 360.450 | 191.907 | 552.357 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 359.690 | 0.893 | 360.582 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 686.171 | 560.435 | 1,246.607 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 690.356 | 68.338 | 758.694 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 417.387 | 0.000 | 417.387 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 490.176 | 0.000 | 490.176 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 379.960 | 0.000 | 379.960 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 747.456 | 0.000 | 747.456 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 683.925 | 0.000 | 683.925 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.199 | 9.885 | 1.744 | 1.883 |
| Parakeet (direct pd.DataFrame) | 36.678 | 10.495 | 1.051 | 1.153 |
| cuDF (GPU) | 7.745 | — | 0.015 | — |
| pandas (eager) | — | 205.597 | — | 0.208 |
| Polars | — | 23.652 | — | 0.027 |
| DuckDB | — | 7.255 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,117.214 | 594.991 | 1,712.206 | 10 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 879.256 | 113.490 | 992.746 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,863.317 | 0.000 | 1,863.317 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,137.899 | 0.000 | 1,137.899 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 34.629 | 6.100 | 1.137 | 0.747 |
| Parakeet (direct pd.DataFrame) | 51.342 | 7.728 | 0.933 | 0.741 |
| cuDF (GPU) | 17.855 | — | 0.055 | — |
| pandas (eager) | — | 61.954 | — | 0.069 |
| Polars | — | 21.153 | — | 0.051 |
| DuckDB | — | 6.721 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 809.940 | 220.197 | 1,030.138 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 809.987 | 2.478 | 812.465 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 728.834 | 0.000 | 728.834 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 721.169 | 0.000 | 721.169 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.532 | 10.264 | 0.305 | 0.178 |
| Parakeet (direct pd.DataFrame) | 22.493 | 10.626 | 0.256 | 0.178 |
| pandas (eager) | — | 41.989 | — | 0.048 |
| Polars | — | 20.640 | — | 0.029 |
| DuckDB | — | 34.727 | — | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 204.924 | 93.419 | 298.343 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 206.667 | 0.376 | 207.044 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 163.885 | 0.000 | 163.885 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 164.649 | 0.000 | 164.649 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.849 | 15.214 | 1.034 | 0.481 |
| Parakeet (direct pd.Series) | 40.806 | 15.286 | 0.586 | 0.471 |
| cuDF (GPU) | 9.944 | — | 0.076 | — |
| pandas (eager) | — | 208.718 | — | 0.211 |
| Polars | — | 99.454 | — | 0.138 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 412.698 | 580.499 | 993.197 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 415.797 | 59.794 | 475.591 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 448.846 | 0.000 | 448.846 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 439.889 | 0.000 | 439.889 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 46.065 | 38.446 | 1.168 | 0.336 |
| Parakeet (direct pd.Series) | 79.394 | 38.119 | 0.616 | 0.330 |
| cuDF (GPU) | 18.669 | — | 8.288 | — |
| pandas (eager) | — | 349.410 | — | 0.349 |
| Polars | — | 68.804 | — | 0.078 |
| Numba (1T) | — | 80.839 | — | 0.267 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 560.997 | 511.467 | 1,072.464 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 336.604 | 83.636 | 420.240 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 265.469 | 0.000 | 265.469 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 262.674 | 0.000 | 262.674 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.544 | 2.319 | 0.368 | 0.208 |
| Parakeet (direct pd.Series Arrow) | 10.869 | 2.249 | 0.258 | 0.206 |
| cuDF (GPU) | 2.404 | — | 0.008 | — |
| pandas (eager, object str) | — | 88.167 | — | 0.093 |
| pandas (eager, pyarrow str) | — | 91.704 | — | 0.099 |
| Polars | — | 103.549 | — | 0.113 |
| PyArrow (compute) | — | 83.856 | — | 0.086 |
| DuckDB | — | 81.593 | — | 0.084 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 233.787 | 128.401 | 362.188 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 240.033 | 0.423 | 240.456 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 202.467 | 0.000 | 202.467 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 201.470 | 0.000 | 201.470 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 52.396 | 36.543 | 0.798 | 0.668 |
| Parakeet (direct pd.Series Float64) | 64.372 | 41.202 | 0.651 | 0.661 |
| cuDF (GPU) | 8.608 | — | 0.020 | — |
| pandas (eager) | — | 305.522 | — | 0.311 |
| Polars | — | 69.448 | — | 0.094 |
| DuckDB | — | 113.584 | — | 0.151 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 526.422 | 187.501 | 713.923 | 2 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 519.359 | 29.169 | 548.528 | 7 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 623.817 | 0.000 | 623.817 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 616.040 | 0.000 | 616.040 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.906 | 7.862 | 0.341 | 0.223 |
| Parakeet (direct pd.DataFrame) | 24.535 | 8.530 | 0.256 | 0.221 |
| cuDF (GPU) | 11.709 | — | 0.598 | — |
| pandas (eager) | — | 230.762 | — | 0.233 |
| Polars | — | 293.628 | — | 0.302 |
| DuckDB | — | 9.490 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 224.770 | 106.964 | 331.734 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 223.828 | 0.392 | 224.220 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 211.521 | 0.000 | 211.521 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 209.468 | 0.000 | 209.468 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.154 | 0.907 | 0.229 | 0.139 |
| PyTorch (eager) | 0.751 | 27.508 | 0.047 | 0.029 |
| PyTorch (torch.compile) | 0.140 | 0.590 | 3.476 | 2.984 |
| JAX (jit) | 0.289 | 1.610 | 0.270 | 0.037 |
| Python class + NumPy (eager) | — | 85.238 | — | 0.085 |
| Numba (parallel) | — | 0.625 | — | 0.539 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 153.275 | 71.327 | 224.602 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 135.866 | 0.000 | 135.866 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 4.176 | 8.658 | 0.202 | 0.121 |
| Parakeet (Alphabet LUT) | 4.425 | 2.232 | 0.196 | 0.113 |
| Parakeet (loop) | 2.167 | 0.579 | 0.203 | 0.150 |
| PyTorch (eager) | 0.983 | 45.636 | 0.060 | 0.045 |
| PyTorch (torch.compile) | 0.186 | 9.382 | 0.422 | 0.761 |
| JAX (jit) | 0.226 | 50.152 | 0.173 | 0.065 |
| NumPy (broadcast) | — | 56.118 | — | 0.057 |
| Numba (parallel) | — | 0.186 | — | 0.350 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 132.217 | 63.167 | 195.384 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 130.790 | 58.340 | 189.129 | 0 | 0 |
    | Parakeet (loop) | A100 | 130.349 | 68.184 | 198.533 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 110.845 | 0.000 | 110.845 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 109.733 | 0.000 | 109.733 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 147.919 | 0.000 | 147.919 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.996 | 3.507 | 1.563 | 1.136 |
| Parakeet (native pandas inputs) | 6.351 | 3.377 | 0.008 | 0.004 |
| cuDF (GPU) | 24.613 | — | 0.028 | — |
| pandas (eager) | — | 3.118 | — | 0.005 |
| Polars | — | 7.292 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,111.991 | 420.322 | 1,532.313 | 13 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,129.979 | 0.000 | 1,129.979 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.155 | 0.483 | 0.276 | 0.159 |
| Parakeet (native pandas inputs) | 9.171 | 0.802 | 0.012 | 0.001 |
| cuDF (GPU) | 26.472 | — | 0.027 | — |
| pandas (eager) | — | 10.136 | — | 0.013 |
| Polars | — | 1.366 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 204.284 | 60.328 | 264.612 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 156.648 | 0.000 | 156.648 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.867 | 2.564 | 0.325 | 0.160 |
| Parakeet (native pandas input) | 23.614 | 3.123 | 0.026 | 0.003 |
| cuDF (GPU) | 4.187 | — | 0.006 | — |
| pandas (eager) | — | 66.522 | — | 0.105 |
| Polars | — | 3.567 | — | 0.005 |
| DuckDB | — | 12.525 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 213.662 | 104.147 | 317.808 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 154.833 | 0.000 | 154.833 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.579 | 0.528 | 0.536 | 0.394 |
| Parakeet (native categorical input) | 5.420 | 0.758 | 0.021 | 0.001 |
| cuDF (GPU) | 5.591 | — | 0.010 | — |
| pandas (eager) | — | 34.086 | — | 0.038 |
| Polars | — | 0.870 | — | 0.002 |
| DuckDB | — | 21.883 | — | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 399.225 | 114.987 | 514.212 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 389.602 | 0.000 | 389.602 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.296 | 0.536 |
| Parakeet (comprehension) | 0.354 | 0.304 |
| Parakeet (par.* combinators) | 0.194 | 0.315 |
| Parakeet (par.map) | 0.264 | 0.304 |
| Parakeet (for loop) | 0.293 | 0.311 |
| Numba (parallel) | 5.996 | 0.769 |
| Faiss (IndexFlatL2) | 0.053 | 0.001 |
| SciPy (cKDTree) | 2.269 | 0.004 |
| scikit-learn (brute) | 4.006 | 0.012 |
| PyKeOps | 5.998 | 5.732 |
| NumPy | 7.480 | 0.009 |
| PyTorch (cdist) | 76.994 | 0.071 |
| torch.compile | 0.129 | 4.198 |
| PyTorch (blocked GEMM) | 67.924 | 0.063 |
| torch.compile (blocked GEMM) | 8.133 | 0.124 |
| JAX jit (blocked GEMM) | 0.287 | 0.085 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 427.488 | 0.000 | 427.488 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 301.969 | 0.000 | 301.969 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 313.748 | 0.000 | 313.748 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 302.756 | 0.000 | 302.756 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 309.909 | 0.000 | 309.909 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.220 | 0.727 |
| Parakeet (par.nn helpers) | 1.051 | 0.649 |
| Parakeet (comprehension) | 1.003 | 0.758 |
| Parakeet (par.* combinators) | 1.073 | 0.722 |
| Parakeet (for loop) | 0.601 | 0.216 |
| Numba (parallel) | 0.234 | 1.191 |
| PyKeOps | 0.177 | 5.698 |
| SciPy (cdist) | 1.397 | 0.004 |
| NumPy | 8.160 | 0.008 |
| PyTorch (cdist) | 91.978 | 0.102 |
| torch.compile | 21.012 | 1.111 |
| PyTorch (blocked GEMM) | 90.058 | 0.081 |
| torch.compile (blocked GEMM) | 0.139 | 0.151 |
| JAX jit (blocked GEMM) | 0.469 | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 723.949 | 0.000 | 723.949 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 646.518 | 0.000 | 646.518 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 755.142 | 0.000 | 755.142 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 719.361 | 0.000 | 719.361 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 213.970 | 0.000 | 213.970 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.073 | 0.033 |
| Parakeet (comprehension) | 1.087 | 0.002 |
| Parakeet (par.* combinators) | 1.026 | 0.002 |
| Parakeet (par.map) | 1.320 | 0.002 |
| Parakeet (for loop) | 1.197 | 0.002 |
| Numba (parallel) | 3.444 | 0.004 |
| Faiss (IndexFlatL2) | 0.660 | 0.007 |
| SciPy (cKDTree) | 10.599 | 0.014 |
| scikit-learn (brute) | 125.176 | 0.120 |
| PyKeOps | 2.876 | 5.626 |
| NumPy | 321.636 | 0.322 |
| PyTorch (cdist) | 75.772 | 0.106 |
| torch.compile | 0.558 | 0.974 |
| PyTorch (blocked GEMM) | 343.627 | 0.325 |
| torch.compile (blocked GEMM) | 1.625 | 1.037 |
| JAX jit (blocked GEMM) | 3.946 | 0.065 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.859 | 0.000 | 30.859 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.549 | 0.004 |
| Parakeet (par.nn helpers) | 3.496 | 0.004 |
| Parakeet (comprehension) | 3.437 | 0.004 |
| Parakeet (par.* combinators) | 3.525 | 0.004 |
| Parakeet (for loop) | 3.583 | 0.005 |
| Numba (parallel) | 4.916 | 0.005 |
| PyKeOps | 4.712 | 5.674 |
| SciPy (cdist) | 79.196 | 0.085 |
| NumPy | 342.789 | 0.340 |
| PyTorch (cdist) | 89.638 | 0.149 |
| torch.compile | 4.358 | 1.086 |
| PyTorch (blocked GEMM) | 412.063 | 0.330 |
| torch.compile (blocked GEMM) | 1.450 | 1.140 |
| JAX jit (blocked GEMM) | 5.180 | 0.068 |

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
| Parakeet (NumPy broadcast) | 1.264 | 0.626 |
| Parakeet (par.nn helpers) | 1.464 | 0.935 |
| Parakeet (par.* combinators) | 1.057 | 0.772 |
| Numba (parallel) | 2.213 | 0.971 |
| NumPy | 6.819 | 0.013 |
| PyTorch SDPA | 166.086 | 0.367 |
| torch.compile | 141.890 | 0.290 |
| JAX jit (causal SDPA) | 1.499 | 0.073 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 623.316 | 0.000 | 623.316 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 931.649 | 0.000 | 931.649 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 769.210 | 0.000 | 769.210 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.046 | 0.414 |
| Parakeet (par.nn helpers) | 1.672 | 0.412 |
| Parakeet (par.* combinators) | 2.347 | 0.532 |
| Numba (parallel) | 23.978 | 0.595 |
| NumPy | 5.922 | 0.013 |
| PyTorch (cross_entropy) | 17.986 | 0.015 |
| torch.compile | 0.309 | 1.154 |
| JAX jit (blocked logsumexp) | 2.297 | 0.076 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 410.708 | 0.000 | 410.708 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 408.499 | 0.000 | 408.499 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 529.223 | 0.000 | 529.223 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.230 | 0.263 |
| Parakeet (comprehension) | 0.251 | 0.250 |
| Parakeet (NumPy broadcast) | 0.208 | 0.256 |
| Parakeet (for loop) | 0.255 | 0.253 |
| Numba (parallel) | 0.171 | 1.348 |
| Numba (serial) | 0.296 | 0.309 |
| NumPy | 0.757 | 0.001 |
| PyTorch (scatter_add) | 0.631 | 0.001 |
| torch.compile | 0.635 | 0.959 |
| JAX jit (segment sum) | 0.730 | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 261.400 | 0.000 | 261.400 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 248.002 | 0.000 | 248.002 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 254.028 | 0.000 | 254.028 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 251.062 | 0.000 | 251.062 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.3 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`fe27cf294c29`](https://github.com/iskandr/parakeet/commit/fe27cf294c29e97245794a7ad07f5d283e32168a).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.3/benchmarks)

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
| Parakeet (planned) | 0.165 | 0.604 | 0.886 | 0.946 |
| Parakeet (source order) | 0.167 | 0.610 | 0.353 | 0.133 |
| JAX jit (factored) | 0.190 | 1.673 | 0.301 | 0.057 |
| PyTorch (factored) | 0.102 | 0.191 | 0.068 | 0.022 |
| PyTorch (torch.compile) | 0.108 | 0.201 | 3.019 | 3.164 |
| Numba (factored) | — | 0.189 | — | 1.065 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 553.439 | 318.610 | 872.049 | 0 | 0 |
    | Parakeet (source order) | A100 | 347.015 | 0.452 | 347.468 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 809.801 | 0.000 | 809.801 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 130.457 | 0.000 | 130.457 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.113 | 0.097 | 0.646 | 0.301 |
| Parakeet (source order) | 3.444 | 0.240 | 0.505 | 0.123 |
| JAX jit (factored) | 0.101 | 0.205 | 0.164 | 0.041 |
| PyTorch (factored) | 0.068 | 0.100 | 0.028 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.102 | 0.540 | 0.903 |
| Numba (parallel) | — | 0.041 | — | 0.650 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 290.907 | 350.199 | 641.106 | 0 | 0 |
    | Parakeet (source order) | A100 | 224.576 | 273.321 | 497.897 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 299.741 | 0.000 | 299.741 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 120.167 | 0.000 | 120.167 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.116 | 0.237 | 1.672 | 1.650 |
| Parakeet (source order) | 5.760 | 2.276 | 0.559 | 0.141 |
| JAX jit (factored) | 0.105 | 0.706 | 0.142 | 0.048 |
| PyTorch (factored) | 0.066 | 0.117 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.071 | 0.041 | 0.415 | 0.733 |
| Numba (parallel) | — | 0.028 | — | 0.838 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,318.140 | 348.951 | 1,667.091 | 0 | 0 |
    | Parakeet (source order) | A100 | 233.336 | 316.489 | 549.825 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,647.775 | 0.000 | 1,647.775 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 137.329 | 0.000 | 137.329 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.567 | 6.844 | 1.321 | 0.402 |
| Parakeet (separate projections) | 1.563 | 10.222 | 1.874 | 0.141 |
| JAX jit (factored) | 1.653 | 23.479 | 6.737 | 0.093 |
| PyTorch (factored) | 1.352 | 12.322 | 0.004 | 0.009 |
| PyTorch (torch.compile) | 1.230 | 11.767 | 0.660 | 0.753 |
| Numba (factored) | — | 13.734 | — | 0.489 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 377.233 | 803.158 | 1,180.391 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 429.171 | 1,432.536 | 1,861.706 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 390.343 | 0.000 | 390.343 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 129.425 | 0.000 | 129.425 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.184 | Not run on this backend | 0.344 | — |
| Parakeet (NVRTC) | 0.191 | Not run on this backend | 0.116 | — |
| JAX jit | 0.192 | 0.620 | 0.137 | 0.015 |
| PyTorch (eager) | 0.290 | 7.553 | 0.013 | 0.007 |
| PyTorch (torch.compile) | 0.107 | 0.568 | 0.556 | 0.804 |
| Parakeet (CPU) | Not run on this backend | 0.715 | — | 0.268 |
| Numba (parallel) | — | 7.937 | — | 0.639 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 192.148 | 148.735 | 340.882 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.430 | 97.332 | 112.761 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 264.986 | 0.000 | 264.986 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.013 | 19.822 | 0.931 | 0.620 |
| JAX jit (sorted segment reductions) | 1.233 | 34.521 | 0.383 | 0.266 |
| PyTorch (scatter_reduce + autograd) | 1.667 | 35.553 | 0.135 | 0.049 |
| Numba (parallel) | — | 7.287 | — | 1.610 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 579.939 | 335.417 | 915.356 | 0 | 0 |
    | Parakeet | 32-core CPU | 452.860 | 0.000 | 452.860 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.284 | 4.577 | 0.389 | 0.005 |
| JAX jit (rolling hyperplane JVP) | 4.193 | 54.343 | 0.150 | 0.159 |
| PyTorch (rolling hyperplane JVP) | 241.059 | 191.660 | 0.262 | 0.195 |
| Numba (parallel wavefront JVP) | — | 12.072 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 217.049 | 159.489 | 376.538 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.499 | 3.360 | 0.589 | 0.004 |
| JAX jit (rolling hyperplanes) | 5.671 | 17.354 | 0.170 | 0.129 |
| PyTorch (rolling hyperplanes) | 119.841 | 97.042 | 0.218 | 0.100 |
| Numba (parallel wavefront) | — | 5.953 | — | 1.045 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 372.670 | 200.075 | 572.745 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.165 | 0.339 | 0.621 | 0.427 |
| Parakeet (Arrow input) | 19.419 | 7.040 | 0.468 | 0.273 |
| cuDF (GPU Categorical) | 4.089 | — | 0.036 | — |
| pandas Categorical | — | 1.142 | — | 0.004 |
| PyArrow (compute) | — | 374.597 | — | 0.390 |
| Polars (Categorical) | — | 6.251 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 460.515 | 124.188 | 584.704 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 310.429 | 123.169 | 433.599 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 322.569 | 0.000 | 322.569 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 258.818 | 0.000 | 258.818 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.139 | 0.502 | 0.208 | 0.105 |
| JAX jit (static dictionary) | 0.158 | 0.491 | 0.081 | 0.044 |
| PyTorch (static dictionary) | 0.085 | 3.025 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.080 | 5.459 | 2.956 | 3.102 |
| Numba (parallel) | — | 0.081 | — | 0.499 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 135.189 | 69.297 | 204.485 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 102.973 | 0.000 | 102.973 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.367 | 4.081 | 0.429 | 0.343 |
| JAX jit (packed gather) | 0.368 | 9.466 | 0.103 | 0.066 |
| PyTorch (packed gather) | 1.637 | 91.365 | 0.093 | 0.090 |
| PyTorch (torch.compile) | 0.281 | 3.437 | 3.154 | 3.044 |
| Numba (parallel) | — | 2.547 | — | 0.744 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 342.322 | 73.792 | 416.114 | 0 | 0 |
    | Parakeet | 32-core CPU | 223.835 | 0.000 | 223.835 | 0 | 0 |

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
| Parakeet | 0.497 | 3.232 | 2.539 | 0.782 |
| PyTorch matmul | 0.055 | 3,006.502 | 0.156 | 2.958 |
| torch.compile | 0.126 | 2,841.294 | 0.130 | 2.955 |
| JAX (jit) | 0.177 | 2.040 | 1.388 | 0.031 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 592.366 | 1,752.374 | 2,344.740 | 0 | 0 |
    | Parakeet | 32-core CPU | 777.305 | 0.000 | 777.305 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.502 | 1.099 | 2.379 | 0.582 |
| PyTorch matmul | 0.094 | 110.824 | 0.001 | 0.112 |
| torch.compile | 0.111 | 113.667 | 0.157 | 0.231 |
| JAX (jit) | 0.146 | 1.057 | 1.232 | 0.029 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 614.515 | 1,749.412 | 2,363.927 | 0 | 0 |
    | Parakeet | 32-core CPU | 578.341 | 0.000 | 578.341 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.504 | 2.978 | 2.442 | 0.222 |
| PyTorch matmul | 0.050 | 3.802 | 0.130 | 0.011 |
| torch.compile | 0.105 | 3.622 | 0.123 | 0.094 |
| JAX (jit) | 0.174 | 1.208 | 1.320 | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 310.308 | 1,986.274 | 2,296.583 | 0 | 0 |
    | Parakeet | 32-core CPU | 217.941 | 0.000 | 217.941 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.512 | 0.936 | 2.330 | 0.422 |
| PyTorch matmul | 0.094 | 0.327 | 0.001 | 0.002 |
| torch.compile | 0.110 | 0.357 | 0.151 | 0.110 |
| JAX (jit) | 0.158 | 0.677 | 1.016 | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 337.367 | 1,984.181 | 2,321.547 | 0 | 0 |
    | Parakeet | 32-core CPU | 419.397 | 0.000 | 419.397 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 18.104 | 5.067 | 0.025 | 0.381 |
| PyTorch eager | 0.505 | 5.938 | 0.001 | 0.004 |
| torch.compile | 0.450 | 1.532 | 1.365 | 1.707 |
| JAX (jit value_and_grad) | 0.180 | 3.240 | 0.218 | 0.073 |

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
| Parakeet (native module) | 9.907 | 22.973 | 9.999 | 5.310 |
| PyTorch eager | 6.859 | 11.634 | 0.008 | 0.013 |
| torch.compile | 2.879 | 5.046 | 5.354 | 3.717 |
| JAX (jit value_and_grad) | 1.219 | 21.120 | 61.093 | 0.690 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 1,649.426 | 1,649.426 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.673 | 3.125 | 2.397 | 0.805 |
| PyTorch eager | 0.252 | 0.923 | 0.083 | 0.005 |
| torch.compile | 0.278 | 0.867 | 4.095 | 4.024 |
| JAX (jit) | 0.401 | 1.258 | 8.898 | 0.038 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,676.611 | 625.004 | 2,301.615 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 688.728 | 0.000 | 688.728 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.673 | 6.283 | 0.827 | 0.637 |
| Parakeet (resident arrays) | 0.288 | 5.727 | 0.254 | 0.364 |
| xarray with CuPy | 0.770 | — | 0.301 | — |
| JAX (jit) | 0.226 | 39.585 | 0.431 | 0.092 |
| PyTorch (eager) | 0.490 | 15.648 | 0.043 | 0.019 |
| PyTorch (torch.compile) | 0.121 | 8.984 | 3.857 | 3.350 |
| xarray with NumPy | — | 74.482 | — | 0.076 |
| Numba (parallel) | — | 6.002 | — | 0.907 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 468.125 | 329.556 | 797.681 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 249.753 | 0.407 | 250.160 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 511.955 | 0.000 | 511.955 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 356.598 | 0.000 | 356.598 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.859 | 2.154 | 0.691 | 0.581 |
| Parakeet (resident arrays) | 0.196 | 0.211 | 0.336 | 0.212 |
| xarray with CuPy | 1.375 | — | 0.162 | — |
| JAX (jit) | 0.133 | 1.706 | 0.276 | 0.042 |
| PyTorch (eager) | 0.136 | 53.981 | 0.078 | 0.054 |
| PyTorch (torch.compile) | 0.058 | 11.995 | 1.228 | 0.887 |
| xarray with NumPy | — | 30.186 | — | 0.043 |
| Numba (parallel) | — | 5.998 | — | 0.594 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 383.922 | 296.954 | 680.877 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 186.496 | 146.285 | 332.781 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 574.466 | 0.000 | 574.466 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 210.731 | 0.000 | 210.731 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.526 | 3.453 | 0.498 | 0.288 |
| CuPy sparse | 1.125 | — | 5.788 | — |
| PyTorch (sparse CSR) | 0.332 | 0.441 | 0.080 | 0.005 |
| JAX (jit segment_sum) | 1.065 | 28.813 | 0.136 | 0.095 |
| SciPy sparse | — | 45.696 | — | 0.046 |
| Numba (parallel) | — | 0.326 | — | 1.171 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 325.115 | 166.892 | 492.006 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 281.773 | 0.000 | 281.773 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.493 | 1.775 | 0.565 | 0.337 |
| CuPy | 2.258 | — | 1.937 | — |
| Parakeet (Arrow batch to result) | 6.675 | 4.849 | 0.010 | 0.006 |
| PyTorch (eager) | 1.177 | 2.716 | 0.119 | 0.006 |
| JAX (jit) | 0.262 | 2.319 | 0.383 | 0.156 |
| NumPy | — | 4.396 | — | 0.008 |
| Numba (parallel) | — | 4.185 | — | 1.445 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 323.791 | 232.463 | 556.254 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 329.915 | 0.000 | 329.915 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.158 | 4.230 | 4.304 | 1.024 |
| CuPy | 1.918 | — | 1.062 | — |
| PyTorch (unique + bincount) | 2.343 | 3.712 | 0.144 | 0.010 |
| JAX (jit sort + segment_sum) | 1.674 | 8.025 | 0.139 | 0.089 |
| NumPy | — | 35.043 | — | 0.039 |
| Numba (parallel) | — | 0.269 | — | 2.179 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 769.877 | 243.111 | 1,012.987 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 896.796 | 0.000 | 896.796 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.265 | 1.429 | 2.259 | 1.077 |
| CuPy | 1.070 | — | 6.507 | — |
| PyTorch (eager) | 0.673 | 19.313 | 0.185 | 0.019 |
| JAX (jit) | 6.990 | 15.633 | 1.780 | 0.752 |
| NumPy | — | 68.350 | — | 0.072 |
| Numba (parallel) | — | 0.382 | — | 1.777 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,119.474 | 1,115.382 | 2,234.857 | 0 | 0 |
    | Parakeet | 32-core CPU | 963.359 | 0.000 | 963.359 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.388 | 1.339 | 0.789 | 0.711 |
| CuPy | 0.548 | — | 1.194 | — |
| PyTorch (autograd) | 1.085 | 1.133 | 0.108 | 0.008 |
| JAX (jit value_and_grad) | 0.150 | 0.512 | 0.242 | 0.074 |
| NumPy | — | 3.000 | — | 0.003 |
| Numba (parallel) | — | 0.063 | — | 1.439 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 456.471 | 325.724 | 782.195 | 0 | 0 |
    | Parakeet | 32-core CPU | 706.979 | 0.000 | 706.979 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.225 | 0.848 | 1.518 | 0.498 |
| CuPy | 0.330 | — | 0.338 | — |
| PyTorch (eager) | 0.241 | 0.538 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.074 | 11.996 | 3.947 | 3.355 |
| JAX (jit) | 0.122 | 0.434 | 0.091 | 0.048 |
| NumPy | — | 1.923 | — | 0.002 |
| Numba (parallel) | — | 0.040 | — | 0.658 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,399.294 | 113.128 | 1,512.422 | 2 | 0 |
    | Parakeet | 32-core CPU | 494.899 | 0.000 | 494.899 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.420 | 1.914 | 0.882 | 0.754 |
| CuPy | 0.963 | — | 0.002 | — |
| PyTorch (autograd) | 1.592 | 1.876 | 0.002 | 0.060 |
| JAX (jit value_and_grad) | 0.169 | 1.163 | 0.169 | 0.086 |
| NumPy | — | 5.562 | — | 0.006 |
| Numba (parallel) | — | 0.083 | — | 1.171 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 594.790 | 279.935 | 874.725 | 5 | 0 |
    | Parakeet | 32-core CPU | 750.539 | 0.000 | 750.539 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.222 | 0.390 | 1.141 | 0.235 |
| CuPy | 0.128 | — | 0.335 | — |
| PyTorch (eager) | 0.105 | 0.304 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.109 | 0.084 | 0.718 | 0.778 |
| JAX (jit) | 0.128 | 0.133 | 0.439 | 0.039 |
| NumPy | — | 1.635 | — | 0.002 |
| Numba (parallel) | — | 23.993 | — | 2.686 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 332.051 | 688.108 | 1,020.159 | 0 | 0 |
    | Parakeet | 32-core CPU | 232.530 | 0.000 | 232.530 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.352 | 0.047 | 0.251 | 0.144 |
| RDKit bulk (CPU) | 0.142 | 0.092 | 0.000 | 0.001 |
| PyTorch (LUT popcount) | 0.306 | 0.461 | 0.034 | 0.001 |
| PyTorch (torch.compile) | 0.059 | 0.079 | 0.812 | 1.003 |
| JAX (jit popcount) | 0.122 | 0.043 | 0.072 | 0.070 |
| Numba (parallel) | — | 0.015 | — | 0.556 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 169.210 | 78.845 | 248.054 | 0 | 0 |
    | Parakeet | 32-core CPU | 141.959 | 0.000 | 141.959 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.418 | 30.467 | 0.051 | 0.036 |
| RDKit parse and bulk (CPU) | 30.660 | 19.418 | 0.031 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.3/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.236 | 2.153 | 0.596 | 0.417 |
| JAX ragged_dot | 1.090 | 34.833 | 7.098 | 0.090 |
| PyTorch (grouped matmul) | 1.858 | 2.840 | 0.032 | 0.017 |
| Numba (parallel) | — | 2.844 | — | 0.844 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 433.909 | 149.716 | 583.624 | 0 | 0 |
    | Parakeet | 32-core CPU | 300.698 | 0.000 | 300.698 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.214 | 0.322 | 0.369 | 0.164 |
| CuPy | 0.583 | — | 0.649 | — |
| PyTorch (eager) | 0.456 | 9.463 | 0.111 | 0.011 |
| PyTorch (torch.compile) | 0.334 | 5.963 | 3.407 | 3.520 |
| JAX (jit) | 0.300 | 5.276 | 0.131 | 0.066 |
| NumPy | — | 19.394 | — | 0.023 |
| Numba (parallel) | — | 0.135 | — | 0.635 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 298.040 | 66.293 | 364.333 | 0 | 0 |
    | Parakeet | 32-core CPU | 160.950 | 0.000 | 160.950 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.208 | 0.211 | 0.223 | 0.128 |
| CuPy | 0.391 | — | 0.212 | — |
| PyTorch (eager) | 0.285 | 5.637 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.325 | 5.654 | 0.296 | 0.707 |
| JAX (jit) | 0.257 | 4.476 | 0.046 | 0.047 |
| NumPy | — | 8.175 | — | 0.008 |
| Numba (parallel) | — | 0.159 | — | 0.357 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 150.024 | 69.228 | 219.252 | 0 | 0 |
    | Parakeet | 32-core CPU | 126.105 | 0.000 | 126.105 | 0 | 0 |

<!-- end measurements -->
