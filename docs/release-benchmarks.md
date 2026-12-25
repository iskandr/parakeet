# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.12 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.12) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 9.986 | 106.931 | 1.823 | 1.144 |
| Parakeet (comprehension) | 9.993 | 107.527 | 0.213 | 0.405 |
| Parakeet (par.* combinators) | 10.049 | 108.332 | 0.868 | 0.411 |
| Parakeet (par.map) | 9.994 | 107.735 | 0.212 | 0.408 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.002 | 350.307 | 0.191 | 0.422 |
| torch.compile | 4.915 | 213.404 | 8.881 | 15.278 |
| PyTorch (blocked GEMM) | 14.534 | 4,759.006 | 0.015 | 4.738 |
| torch.compile (broadcast) | 18.616 | — | 4.499 | — |
| JAX jit | 32.733 | — | 4.797 | — |
| JAX jit (blocked GEMM) | 8.256 | 167.189 | 2.176 | 0.353 |
| Faiss (IndexFlatL2) | 4.844 | 83.251 | 0.077 | 0.171 |
| PyKeOps | 14.423 | 330.110 | 0.140 | 6.544 |
| Numba (parallel) | — | 481.723 | — | 1.847 |
| SciPy (cKDTree) | — | 944.698 | — | 0.977 |
| scikit-learn (brute) | — | 1,800.103 | — | 1.886 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 395.704 | — | 1.357 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 1,128.302 | 655.719 | 1,784.021 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 195.532 | 1.430 | 196.962 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 206.467 | 646.654 | 853.121 | 0 | 0 |
    | Parakeet (par.map) | A100 | 195.514 | 1.438 | 196.953 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 921.510 | 0.000 | 921.510 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 296.226 | 0.000 | 296.226 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 302.802 | 0.000 | 302.802 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 299.643 | 0.000 | 299.643 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.536 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.657 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.589 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.719 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.365 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.690 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.361 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.751 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.923 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.963 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.589 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.967 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.373 | 93.694 | 1.758 | 1.839 |
| Parakeet (par.nn helpers) | 11.610 | 93.143 | 0.212 | 0.225 |
| Parakeet (comprehension) | 11.584 | 92.848 | 0.906 | 0.375 |
| Parakeet (par.* combinators) | 11.647 | 94.092 | 0.209 | 0.350 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.472 | 413.206 | 0.032 | 0.444 |
| torch.compile | 3.822 | 178.004 | 4.676 | 1.283 |
| PyTorch (blocked GEMM) | 13.123 | 3,151.891 | 0.024 | 3.113 |
| torch.compile (broadcast) | 9.827 | — | 5.298 | — |
| JAX jit | 20.178 | — | 1.844 | — |
| JAX jit (blocked GEMM) | 6.150 | 257.093 | 2.562 | 0.350 |
| PyKeOps | 11.111 | 282.953 | 0.116 | 5.804 |
| Numba (parallel) | — | 321.439 | — | 1.490 |
| SciPy (cdist) | — | 4,915.542 | — | 5.032 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 322.769 | — | 2.289 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 188.324 | 1,552.449 | 1,740.773 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 194.307 | 1.191 | 195.498 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 185.695 | 705.201 | 890.896 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 190.903 | 1.195 | 192.098 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 1,700.738 | 0.000 | 1,700.738 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 129.733 | 0.000 | 129.733 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 281.463 | 0.000 | 281.463 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 254.216 | 0.000 | 254.216 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.502 | 105.537 | 4.210 | 0.393 |
| Parakeet (par.nn helpers) | 5.467 | 106.841 | 0.211 | 0.251 |
| Parakeet (par.* combinators) | 5.428 | 105.565 | 4.097 | 0.421 |
| CuPy | 37.547 | — | 1.097 | — |
| PyTorch SDPA | 3.362 | 8,443.026 | 0.013 | 9.838 |
| torch.compile | 3.446 | 8,188.845 | 0.133 | 8.545 |
| JAX jit | 6.572 | — | 2.462 | — |
| JAX jit (causal SDPA) | 6.613 | 598.472 | 0.670 | 0.516 |
| Numba (parallel) | — | 789.751 | — | 2.037 |
| NumPy | — | 3,698.995 | — | 4.017 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 197.674 | 4,001.920 | 4,199.595 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 196.780 | 3.616 | 200.397 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 284.435 | 3,801.564 | 4,085.999 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 281.667 | 0.000 | 281.667 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 142.916 | 0.000 | 142.916 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 304.215 | 0.000 | 304.215 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 0.692 | 2.515 | 0.567 | 0.203 |
| Parakeet (comprehension) | 0.761 | 2.363 | 0.443 | 0.193 |
| Parakeet (NumPy broadcast) | 0.785 | 2.538 | 0.230 | 0.196 |
| Parakeet (for loop) | 0.783 | 2.338 | 0.331 | 0.192 |
| CuPy | 13.665 | — | 1.100 | — |
| PyTorch (scatter_add) | 10.628 | 37.151 | 0.066 | 0.037 |
| torch.compile | 5.365 | 37.396 | 0.804 | 0.946 |
| JAX jit | 6.909 | — | 0.413 | — |
| JAX jit (segment sum) | 8.647 | 43.278 | 0.498 | 0.095 |
| Numba (parallel) | — | 20.998 | — | 1.353 |
| Numba (serial) | — | 20.143 | — | 0.327 |
| NumPy | — | 59.011 | — | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 234.083 | 326.961 | 561.044 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 223.512 | 213.338 | 436.850 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 222.736 | 1.272 | 224.008 | 4 | 0 |
    | Parakeet (for loop) | A100 | 216.676 | 108.634 | 325.311 | 2 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 197.977 | 0.000 | 197.977 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 188.534 | 0.000 | 188.534 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 191.573 | 0.000 | 191.573 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 187.392 | 0.000 | 187.392 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 628.762 | 51.774 | 3.525 | 0.872 |
| Parakeet (BFS->DFS) | 631.694 | 46.987 | 2.966 | 0.964 |
| XGBoost (CUDA hist, 1 tree) | 8.019 | — | 0.055 | — |
| CatBoost (CUDA, 1 tree) | 1,215.114 | — | 0.356 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 194.820 | — | 1.372 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 197.377 | — | 1.052 |
| CatBoost (CPU, 1 tree) | — | 145.167 | — | 0.207 |
| scikit-learn (HistGB) | — | 332.337 | — | 0.446 |
| LightGBM (1 tree) | — | 11.650 | — | 0.758 |
| XGBoost (hist, 1 tree) | — | 3.832 | — | 0.381 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 1,977.185 | 278.628 | 2,255.813 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,545.753 | 358.408 | 1,904.161 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 1,170.740 | 0.000 | 1,170.740 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 745.828 | 0.000 | 745.828 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 817.640 | 0.000 | 817.640 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 911.248 | 0.000 | 911.248 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 358.076 | 24.322 | 0.418 | 0.030 |
| Parakeet (BFS->DFS) | 354.908 | 23.374 | 0.374 | 0.028 |
| XGBoost (CUDA hist, 1 tree) | 8.126 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,209.381 | — | 0.288 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 117.981 | — | 0.119 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 114.385 | — | 0.127 |
| CatBoost (CPU, 1 tree) | — | 141.946 | — | 0.154 |
| scikit-learn (HistGB) | — | 385.873 | — | 0.335 |
| LightGBM (1 tree) | — | 24.933 | — | 0.141 |
| XGBoost (hist, 1 tree) | — | 3.220 | — | 0.043 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.502 | 176.746 | 2.806 | 0.458 |
| Parakeet (par.nn helpers) | 13.451 | 175.589 | 0.176 | 0.456 |
| Parakeet (par.* combinators) | 13.461 | 176.353 | 0.617 | 0.398 |
| CuPy | 19.259 | — | 0.923 | — |
| PyTorch (cross_entropy) | 6.017 | 286.102 | 0.008 | 0.440 |
| torch.compile | 3.229 | 142.249 | 2.066 | 1.335 |
| JAX jit | 4.357 | — | 2.233 | — |
| JAX jit (blocked logsumexp) | 7.547 | 129.083 | 1.614 | 0.208 |
| Numba (parallel) | — | 1,009.190 | — | 1.484 |
| NumPy | — | 903.740 | — | 0.912 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,354.765 | 431.582 | 2,786.347 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 158.217 | 0.954 | 159.171 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 191.504 | 407.279 | 598.783 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 279.707 | 0.000 | 279.707 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 277.965 | 0.000 | 277.965 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 220.662 | 0.000 | 220.662 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.335 | 13.466 | 0.523 | 0.055 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.239 | 16.040 | 7.973 | 4.400 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.661 | 16.895 | 5.147 | 2.444 | 5.8e-08 | 6.6e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.575 | Not run on this backend | 4.980 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.690 | Not run on this backend | 5.185 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.261 | 8.658 | 16.900 | 20.238 | 6.9e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.320 | — | 6.112 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.391 | — | 10.469 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.359 | 14.723 | 58.639 | 0.554 | 9.7e-08 | 1e-07 | — |
| JAX jit TF32 | 1.879 | — | 18.391 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,766.667 | 2,869.171 | 7,635.838 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 3,563.509 | 1,410.009 | 4,973.518 | 14 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,207.557 | 2,579.063 | 4,786.620 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,488.110 | 2,523.975 | 5,012.086 | 14 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 4,354.370 | 0.000 | 4,354.370 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,395.517 | 0.000 | 2,395.517 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.724 | 71.221 | 0.036 | 0.102 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.549 | 97.235 | 7.446 | 3.321 | 1.6e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 13.020 | 104.327 | 5.992 | 3.447 | 1.5e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 5.393 | Not run on this backend | 6.641 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 5.700 | Not run on this backend | 4.281 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 8.575 | 49.077 | 12.961 | 8.022 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.128 | — | 10.037 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.291 | — | 10.572 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.520 | 119.776 | 87.429 | 0.809 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.843 | — | 27.101 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,794.233 | 2,310.935 | 7,105.168 | 25 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 5,268.423 | 418.011 | 5,686.434 | 32 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,712.380 | 2,618.638 | 6,331.018 | 25 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,647.988 | 338.546 | 3,986.533 | 32 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,164.815 | 0.000 | 3,164.815 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 3,278.159 | 0.000 | 3,278.159 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.126 | 428.674 | 0.070 | 0.540 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 45.351 | 419.735 | 7.261 | 4.284 | 1.9e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 45.863 | 405.455 | 7.130 | 4.711 | 1.9e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 15.572 | Not run on this backend | 5.373 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 19.144 | Not run on this backend | 5.310 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.767 | 290.222 | 17.750 | 10.438 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 16.018 | — | 15.845 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 16.643 | — | 12.670 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 48.124 | 514.276 | 86.402 | 1.464 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.652 | — | 29.649 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,251.618 | 376.042 | 6,627.660 | 33 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,201.411 | 458.322 | 6,659.732 | 34 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,717.386 | 185.991 | 4,903.377 | 33 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,686.800 | 199.597 | 4,886.397 | 34 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,818.731 | 0.000 | 3,818.731 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 4,172.971 | 0.000 | 4,172.971 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.12/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.479 | 377.332 | 1.147 | 2.047 |
| Parakeet (2D comprehension) | 4.579 | 370.196 | 0.495 | 0.779 |
| PyTorch (CUDA eager) | 98.870 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.425 | — | 3.818 | — |
| JAX (CUDA jit) | 13.281 | — | 11.797 | — |
| Numba (parallel) | — | 289.255 | — | 1.155 |
| PyTorch (shifted stencil) | — | 4,621.997 | — | 4.599 |
| PyTorch (torch.compile) | — | 1,498.697 | — | 16.087 |
| JAX (jit shifted stencil) | — | 1,029.058 | — | 1.343 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 966.343 | 162.997 | 1,129.340 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 329.253 | 158.203 | 487.457 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,666.973 | 0.000 | 1,666.973 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 412.977 | 0.000 | 412.977 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.604 | 121.578 | 2.546 | 0.624 |
| Parakeet (online parfor, O(N) mem) | 423.758 | 180.025 | 1.260 | 0.748 |
| PyTorch (CUDA eager) | 15.936 | — | 0.223 | — |
| PyTorch (CUDA torch.compile) | 3.329 | — | 0.680 | — |
| JAX (CUDA jit) | 5.127 | — | 0.454 | — |
| Numba (parallel online) | — | 301.279 | — | 2.072 |
| PyTorch (cdist + logsumexp) | — | 146.899 | — | 0.149 |
| PyTorch (torch.compile) | — | 61.668 | — | 1.093 |
| JAX (jit + logsumexp) | — | 112.222 | — | 0.241 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,384.421 | 1,143.513 | 2,527.933 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 564.961 | 202.320 | 767.281 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 500.389 | 0.000 | 500.389 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 552.974 | 0.000 | 552.974 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.202 | 62.048 | 0.238 | 0.246 |
| Parakeet (NumPy vectorized) | 6.689 | 61.365 | 0.404 | 0.380 |
| PyTorch (CUDA eager) | 454.506 | — | 0.465 | — |
| PyTorch (CUDA torch.compile) | 20.901 | — | 1.229 | — |
| JAX (CUDA jit) | 10.910 | — | 0.239 | — |
| Numba (parallel) | — | 365.402 | — | 0.809 |
| PyTorch (vectorized RK4) | — | 3,829.839 | — | 4.188 |
| PyTorch (torch.compile) | — | 58.703 | — | 1.579 |
| JAX (jit + fori_loop) | — | 996.726 | — | 1.043 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 140.532 | 89.103 | 229.635 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 237.821 | 154.597 | 392.418 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 182.113 | 0.000 | 182.113 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 313.646 | 0.000 | 313.646 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.855 | 57.092 | 0.724 | 0.311 |
| Parakeet (par.value_and_grad) | 30.142 | 58.645 | 0.656 | 1.561 |
| Parakeet (closed-form grad) | 27.172 | 57.768 | 0.498 | 0.360 |
| PyTorch (CUDA autograd) | 37.578 | — | 0.111 | — |
| PyTorch (CUDA torch.compile) | 13.225 | — | 3.349 | — |
| JAX (CUDA jit + value_and_grad) | 8.301 | — | 1.018 | — |
| NumPy (vectorized GD) | — | 215.451 | — | 0.193 |
| Numba (parallel) | — | 35.252 | — | 1.062 |
| PyTorch (autograd GD) | — | 75.070 | — | 0.081 |
| PyTorch (torch.compile) | — | 44.559 | — | 1.539 |
| JAX (jit + value_and_grad) | — | 455.895 | — | 0.556 |
| scikit-learn (L-BFGS solver) | — | 95.983 | — | 0.099 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 320.324 | 379.691 | 700.015 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 326.742 | 290.734 | 617.476 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 284.925 | 178.546 | 463.471 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 252.180 | 0.000 | 252.180 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 1,500.217 | 0.000 | 1,500.217 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 299.521 | 0.000 | 299.521 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.757 | 7.503 | 0.380 | 0.948 |
| Parakeet (comprehension) | 4.085 | 8.064 | 0.363 | 0.182 |
| JAX (sorted segment sum) | 7.886 | — | 0.208 | — |
| CuPy (CSR SpMV) | 6.454 | — | 9.716 | — |
| PyTorch (CUDA sparse CSR mm) | 3.276 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 7.323 | — | 0.199 |
| SciPy (scipy.sparse CSR) | — | 53.875 | — | 0.057 |
| Numba (parallel) | — | 4.333 | — | 1.230 |
| PyTorch (sparse CSR mm) | — | 8.991 | — | 0.044 |
| JAX (jit segment_sum) | — | 82.434 | — | 0.145 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 264.570 | 102.953 | 367.523 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 255.358 | 95.153 | 350.511 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 825.182 | 0.000 | 825.182 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 172.153 | 0.000 | 172.153 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 190.171 | 0.000 | 190.171 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.644 | 2.233 | 0.528 | 0.188 |
| JAX (batched anti-diagonals) | 4.587 | 94.320 | 0.154 | 0.172 |
| PyTorch (CUDA anti-diagonals) | 79.534 | — | 0.106 | — |
| PyTorch (CUDA torch.compile) | 10.326 | — | 1.796 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.479 | — | 0.230 |
| Numba (parallel) | — | 1.730 | — | 1.001 |
| NumPy (anti-diagonal batched) | — | 544.410 | — | 0.542 |
| PyTorch (anti-diagonal batched) | — | 141.109 | — | 0.145 |
| PyTorch (torch.compile) | — | 13.651 | — | 2.508 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 284.305 | 238.554 | 522.859 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 184.383 | 0.000 | 184.383 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 175.047 | 0.000 | 175.047 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.183 | 0.604 | 0.666 | 0.257 |
| JAX (jit + lax.scan) | 3.674 | 31.184 | 0.317 | 0.119 |
| PyTorch (CUDA batched vectorized) | 15.430 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.679 | — | 1.289 | — |
| NumPy (batched vectorized) | — | 477.194 | — | 0.490 |
| Numba (parallel) | — | 5.925 | — | 1.097 |
| PyTorch (batched vectorized) | — | 48.345 | — | 0.049 |
| PyTorch (torch.compile) | — | 22.475 | — | 0.845 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 302.167 | 357.040 | 659.207 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 253.383 | 0.000 | 253.383 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.940 | 42.504 | 1.947 | 1.523 |
| Parakeet (comprehension) | 0.932 | 42.549 | 0.234 | 0.166 |
| Parakeet (par.map) | 0.937 | 42.417 | 0.238 | 0.164 |
| PyTorch (eager) | 7.522 | 647.983 | 0.079 | 0.668 |
| PyTorch (torch.compile) | 1.016 | 31.466 | 3.631 | 2.189 |
| JAX (jit) | 1.154 | 47.285 | 0.245 | 0.116 |
| Parakeet (loop, 1T) | Not run on this backend | 41.990 | — | 0.163 |
| NumPy (broadcast) | — | 1,806.173 | — | 1.796 |
| Numba (parallel) | — | 51.185 | — | 0.835 |
| Numba (1T) | — | 910.657 | — | 1.108 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,830.137 | 102.444 | 1,932.581 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 132.739 | 96.540 | 229.280 | 0 | 0 |
    | Parakeet (par.map) | A100 | 136.028 | 97.646 | 233.674 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,363.280 | 0.000 | 1,363.280 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 130.632 | 0.000 | 130.632 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 129.424 | 0.000 | 129.424 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 128.289 | 0.000 | 128.289 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.244 | 54.193 | 0.215 | 0.056 |
| Parakeet (comprehension) | 1.384 | 54.256 | 0.272 | 0.179 |
| PyTorch (eager) | 345.071 | 15,441.390 | 0.378 | 15.342 |
| PyTorch (torch.compile) | 58.945 | 4,501.806 | 0.737 | 5.217 |
| JAX (jit) | 61.782 | 1,759.643 | 0.165 | 1.796 |
| Parakeet (loop, 1T) | Not run on this backend | 1,705.090 | — | 1.826 |
| NumPy (vectorized) | — | 29,207.979 | — | 29.406 |
| Numba (parallel) | — | 128.817 | — | 0.843 |
| Numba (1T) | — | 1,657.052 | — | 1.822 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 126.475 | 84.165 | 210.640 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 184.303 | 83.264 | 267.568 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 121.997 | 0.000 | 121.997 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 97.134 | 0.000 | 97.134 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.370 | 2.318 | 0.378 | 0.003 |
| Parakeet (NumPy) | 0.383 | 5.631 | 0.378 | 0.165 |
| Parakeet (comprehension) | 0.429 | 5.586 | 0.403 | 0.178 |
| PyTorch (eager) | 16.916 | 2,533.949 | 0.032 | 2.524 |
| PyTorch (torch.compile) | 2.132 | 98.454 | 7.302 | 3.804 |
| JAX (jit) | 2.077 | 3,896.195 | 0.222 | 3.967 |
| Parakeet (loop, 1T) | Not run on this backend | 161.037 | — | 0.373 |
| NumPy (broadcast) | — | 7,497.929 | — | 7.519 |
| Numba (parallel) | — | 16.327 | — | 0.429 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 158.077 | 215.834 | 373.911 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 162.046 | 211.662 | 373.709 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 203.747 | 194.816 | 398.562 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 158.104 | 0.000 | 158.104 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 171.144 | 0.000 | 171.144 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 210.620 | 0.000 | 210.620 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.962 | 7.943 | 0.395 | 0.235 |
| Parakeet (par.parfor) | 2.121 | 7.931 | 0.350 | 0.220 |
| Parakeet (comprehension) | 2.159 | 7.894 | 0.359 | 0.228 |
| PyTorch (eager) | 8.260 | 255.183 | 0.008 | 0.269 |
| PyTorch (torch.compile) | 1.747 | 5.212 | 0.702 | 0.756 |
| JAX (jit) | 8.975 | 430.811 | 0.110 | 0.481 |
| Parakeet (loop, 1T) | Not run on this backend | 69.778 | — | 0.276 |
| NumPy (slicing) | — | 499.209 | — | 0.512 |
| Numba (parallel) | — | 6.629 | — | 0.432 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 198.121 | 190.666 | 388.787 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 192.971 | 150.967 | 343.938 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 195.047 | 157.608 | 352.655 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 223.895 | 0.000 | 223.895 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 210.155 | 0.000 | 210.155 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 217.754 | 0.000 | 217.754 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 202.691 | 0.000 | 202.691 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.165 | 16.786 | 0.339 | 0.009 |
| Parakeet (SciPy lfilter) | 63.745 | 18.666 | 0.426 | 0.155 |
| PyTorch (parallel scan) | 2.103 | 47.612 | 0.080 | 0.039 |
| PyTorch (torch.compile) | 1.498 | 20.617 | 1.870 | 1.474 |
| JAX (associative_scan) | 3.793 | 98.668 | 1.740 | 0.622 |
| Parakeet (1T) | Not run on this backend | 171.394 | — | 0.285 |
| SciPy (lfilter) | — | 221.764 | — | 0.224 |
| Numba (1T) | — | 154.050 | — | 0.264 |
| Numba (parallel) | — | 103.183 | — | 1.047 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 134.150 | 199.606 | 333.756 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 145.723 | 200.833 | 346.557 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 143.846 | 0.000 | 143.846 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 116.985 | 0.000 | 116.985 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.923 | 26.760 | 1.094 | 0.290 |
| Parakeet (comprehension) | 2.921 | 28.724 | 0.854 | 0.288 |
| PyTorch (cdist + scatter) | 4.921 | 176.524 | 0.028 | 0.144 |
| PyTorch (torch.compile) | 2.079 | 151.421 | 1.937 | 1.714 |
| JAX (jit) | 4.964 | 47.543 | 0.631 | 0.096 |
| Parakeet (loop, 1T) | Not run on this backend | 412.778 | — | 0.615 |
| NumPy (matmul + add.at) | — | 684.873 | — | 0.693 |
| Numba (parallel) | — | 51.057 | — | 2.263 |
| scikit-learn (KMeans, 1 iter) | — | 168.238 | — | 0.187 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 401.073 | 682.293 | 1,083.367 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 396.814 | 446.922 | 843.736 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 262.014 | 0.000 | 262.014 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 258.778 | 0.000 | 258.778 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 203.357 | 0.000 | 203.357 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.12/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.771 | 0.467 | 0.539 | 0.287 |
| Parakeet (Biotite sequences to score) | 14.070 | 2.372 | 0.732 | 0.397 |
| CuPy RawKernel (Gotoh affine DP) | 6.398 | — | 0.106 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 1.000 | — | 0.596 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.839 | — | 0.735 |
| Biopython (C PairwiseAligner) | — | 13.159 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.473 | — | 0.023 |
| parasail (C SIMD) | — | 9.714 | — | 0.011 |
| Numba (parallel) | — | 0.330 | — | 1.206 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 336.975 | 186.207 | 523.182 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 453.599 | 256.968 | 710.567 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 284.788 | 0.000 | 284.788 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 593.401 | 0.000 | 593.401 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 715.886 | 0.000 | 715.886 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 393.249 | 0.000 | 393.249 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.583 | 0.313 | 0.463 | 0.882 |
| Parakeet (list[str] to result) | 2.247 | 0.717 | 0.636 | 0.218 |
| Parakeet (pandas Arrow strings to result) | 2.256 | 0.729 | 0.485 | 0.217 |
| CuPy RawKernel (Myers 64-bit) | 0.261 | — | 0.156 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.664 | — | 0.175 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.776 | — | 0.173 |
| edlib (C++ Myers) | — | 6.313 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.811 | — | 0.005 |
| Numba (parallel) | — | 0.143 | — | 1.661 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 266.177 | 182.949 | 449.127 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 334.795 | 292.958 | 627.753 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 475.192 | 1.271 | 476.464 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 772.225 | 0.000 | 772.225 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 168.647 | 0.000 | 168.647 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 167.836 | 0.000 | 167.836 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 215.575 | 0.000 | 215.575 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 214.025 | 0.000 | 214.025 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.205 | 1.283 | 1.184 | 0.945 |
| PyTorch (float32) | 0.888 | 49.108 | 0.135 | 0.052 |
| PyTorch (torch.compile float32) | 0.822 | 4.460 | 3.096 | 2.120 |
| JAX (jit float32) | 0.398 | 11.412 | 1.581 | 0.078 |
| Parakeet (tiled, 1T) | Not run on this backend | 12.955 | — | 0.347 |
| Parakeet (naive loop, 1T) | Not run on this backend | 22.001 | — | 0.144 |
| RDKit (C++ BulkTanimoto) | — | 292.803 | — | 0.294 |
| Numba (parallel) | — | 5.995 | — | 0.698 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 411.647 | 765.858 | 1,177.505 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 940.880 | 0.000 | 940.880 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 332.303 | 0.000 | 332.303 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 120.641 | 0.000 | 120.641 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.612 | 0.516 | 4.315 | 3.470 |
| Parakeet (comprehension) | 0.669 | 0.649 | 4.389 | 2.211 |
| Parakeet (Biotite atoms to result) | 2.307 | 1.290 | 4.787 | 2.331 |
| PyTorch (batched SVD) | 2.398 | 7.782 | 0.885 | 0.013 |
| JAX (jit batched SVD) | 1.433 | 3.811 | 0.891 | 0.136 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.584 | — | 1.632 |
| NumPy (batched SVD) | — | 25.832 | — | 0.027 |
| Biotite (batched f32) | — | 24.333 | — | 0.026 |
| Numba (parallel) | — | 12.006 | — | 3.448 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,037.998 | 3,257.110 | 4,295.108 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,072.201 | 3,297.029 | 4,369.231 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,482.584 | 3,277.244 | 4,759.828 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 3,468.154 | 0.000 | 3,468.154 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,208.864 | 0.000 | 2,208.864 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,617.311 | 0.000 | 1,617.311 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,325.864 | 0.000 | 2,325.864 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.431 | 4.504 | 0.392 | 0.195 |
| PyTorch (scatter_add) | 0.283 | 20.671 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.485 | 30.817 | 0.063 | 0.067 |
| Parakeet (scatter, 1T) | Not run on this backend | 40.823 | — | 0.195 |
| Parakeet (naive loop, 1T) | Not run on this backend | 26.300 | — | 0.163 |
| NumPy (6× bincount) | — | 53.032 | — | 0.057 |
| Numba (1T) | — | 20.856 | — | 0.231 |
| Numba (parallel) | — | 13.820 | — | 1.840 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 190.707 | 195.591 | 386.297 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 185.653 | 0.000 | 185.653 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 149.125 | 0.000 | 149.125 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 133.822 | 0.000 | 133.822 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.139 | 0.637 | 0.460 | 0.280 |
| Parakeet (par.parfor) | 0.134 | 0.429 | 0.332 | 0.212 |
| Parakeet (NumPy) | 0.316 | 1.008 | 1.273 | 0.683 |
| Parakeet (Biotite atoms to result) | 2.738 | 1.625 | 1.845 | 0.976 |
| PyTorch (vectorized) | 0.489 | 281.001 | 0.006 | 0.254 |
| PyTorch (torch.compile) | 0.145 | 0.410 | 1.918 | 1.623 |
| JAX (jit) | 0.221 | 2.476 | 0.405 | 0.504 |
| Parakeet (loop, 1T) | Not run on this backend | 11.201 | — | 0.212 |
| NumPy (broadcast) | — | 40.632 | — | 0.049 |
| Biotite (dihedral) | — | 41.078 | — | 0.041 |
| Numba (parallel) | — | 0.360 | — | 0.814 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 296.300 | 156.370 | 452.670 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 202.440 | 124.071 | 326.511 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 730.161 | 528.897 | 1,259.057 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,116.143 | 710.409 | 1,826.552 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 210.118 | 0.000 | 210.118 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 277.618 | 0.000 | 277.618 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 680.202 | 0.000 | 680.202 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 199.007 | 0.000 | 199.007 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 971.892 | 0.000 | 971.892 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.990 | 1.001 | 0.482 | 0.131 |
| Parakeet (filter_pairs) | 1.925 | 1.807 | 0.487 | 0.129 |
| Parakeet (Biotite atoms to result) | 4.023 | 2.333 | 0.402 | 0.152 |
| PyTorch (cdist + nonzero) | 1.094 | 106.018 | 0.044 | 0.100 |
| JAX (jit pairwise + nonzero) | 6.863 | 231.632 | 1.269 | 0.611 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.672 | — | 0.351 |
| Parakeet (loop, 1T) | Not run on this backend | 18.527 | — | 0.211 |
| SciPy (cKDTree.query_pairs) | — | 5.391 | — | 0.006 |
| Biotite (CellList) | — | 7.082 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 4.240 | — | 1.050 |
| SciPy (cdist full matrix) | — | 108.430 | — | 0.110 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 207.563 | 269.176 | 476.738 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 225.870 | 254.141 | 480.010 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 234.541 | 157.043 | 391.584 | 2 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 349.079 | 0.000 | 349.079 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 128.897 | 0.000 | 128.897 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 125.318 | 0.000 | 125.318 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 191.456 | 0.000 | 191.456 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 147.322 | 0.000 | 147.322 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 12.602 | 5.123 | 0.544 | 0.167 |
| Parakeet (FASTQ text pairs to result) | 21.214 | 10.130 | 0.432 | 0.178 |
| CuPy RawKernel (rolling 21-mer) | 0.691 | — | 1.211 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 5.995 | — | 0.199 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 63.807 | — | 0.302 |
| Numba (parallel rolling) | — | 91.672 | — | 2.869 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 258.258 | 264.382 | 522.640 | 1 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 266.991 | 133.286 | 400.277 | 5 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 159.500 | 0.000 | 159.500 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 189.350 | 0.000 | 189.350 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 231.591 | 0.000 | 231.591 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 164.703 | 0.000 | 164.703 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.442 | 0.595 | 0.994 | 0.497 |
| Parakeet (list[str] to result) | 8.306 | 1.714 | 0.284 | 0.219 |
| CuPy RawKernel (unitig scoring) | 3.292 | — | 0.222 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.999 | — | 0.420 |
| Numba (same unitig scoring, parallel) | — | 0.259 | — | 0.000 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 572.443 | 401.229 | 973.671 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 154.207 | 117.503 | 271.710 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 492.003 | 0.000 | 492.003 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 405.176 | 0.000 | 405.176 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 214.917 | 0.000 | 214.917 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 10.815 | 6.030 | 1.063 | 0.415 |
| Parakeet (list[str] to abundance) | 28.592 | 19.716 | 0.989 | 0.488 |
| CuPy RawKernel (rolling EC + EM) | 4.741 | — | 1.152 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 68.363 | — | 0.462 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 73.959 | — | 0.503 |
| Numba (parallel EC + EM) | — | 9.973 | — | 3.980 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 740.758 | 293.755 | 1,034.513 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 724.120 | 212.353 | 936.473 | 11 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 405.694 | 0.000 | 405.694 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 382.479 | 0.000 | 382.479 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 420.156 | 0.000 | 420.156 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 461.477 | 0.000 | 461.477 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.824 | 1.612 | 3.018 | 0.899 |
| CuPy RawKernel (partition + assemble + translate) | 9.140 | — | 0.427 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.702 | — | 1.869 |
| Parakeet (1T) | Not run on this backend | 21.844 | — | 0.025 |
| Numba (parallel, 32T) | — | 42.004 | — | 9.712 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,872.175 | — | 1.881 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,947.281 | 659.549 | 2,606.830 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,751.100 | 0.000 | 1,751.100 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 892.644 | 0.000 | 892.644 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 0.718 | 2.705 | 0.763 | 0.855 |
| Parakeet (pandas, dense keys) | 0.777 | 3.023 | 0.574 | 0.377 |
| Parakeet (SeriesGroupBy .agg) | 0.775 | 2.977 | 0.260 | 0.264 |
| Parakeet (pandas, dynamic keys) | 2.585 | 5.010 | 0.939 | 0.461 |
| Parakeet (direct pd.DataFrame) | 21.687 | 5.511 | 0.447 | 0.263 |
| cuDF (GPU) | 9.790 | — | 0.119 | — |
| pandas (eager) | — | 144.879 | — | 0.151 |
| Polars | — | 20.969 | — | 0.041 |
| DuckDB | — | 6.664 | — | 0.011 |
| Numba (parallel) | — | 17.989 | — | 1.817 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 418.998 | 328.706 | 747.704 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 252.485 | 313.608 | 566.093 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 251.137 | 1.393 | 252.530 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 567.738 | 354.202 | 921.940 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 407.573 | 4.135 | 411.708 | 24 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 743.871 | 0.000 | 743.871 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 369.250 | 0.000 | 369.250 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 257.960 | 0.000 | 257.960 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 451.105 | 0.000 | 451.105 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 251.937 | 0.000 | 251.937 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.695 | 6.540 | 2.260 | 1.536 |
| Parakeet (direct pd.DataFrame) | 30.257 | 7.647 | 1.949 | 0.858 |
| cuDF (GPU) | 7.823 | — | 0.017 | — |
| pandas (eager) | — | 197.709 | — | 0.208 |
| Polars | — | 20.544 | — | 0.024 |
| DuckDB | — | 6.489 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,902.358 | 327.937 | 2,230.295 | 12 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,888.292 | 5.576 | 1,893.868 | 34 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,519.393 | 0.000 | 1,519.393 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 840.487 | 0.000 | 840.487 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.076 | 5.986 | 0.805 | 0.316 |
| Parakeet (direct pd.DataFrame) | 20.062 | 7.801 | 0.556 | 0.299 |
| cuDF (GPU) | 17.805 | — | 0.053 | — |
| pandas (eager) | — | 61.086 | — | 0.069 |
| Polars | — | 20.968 | — | 0.048 |
| DuckDB | — | 5.412 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 497.540 | 263.296 | 760.836 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 499.213 | 3.319 | 502.532 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 298.828 | 0.000 | 298.828 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 281.046 | 0.000 | 281.046 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.461 | 9.643 | 0.497 | 0.177 |
| Parakeet (direct pd.DataFrame) | 22.263 | 10.277 | 0.215 | 0.175 |
| pandas (eager) | — | 41.707 | — | 0.049 |
| Polars | — | 21.096 | — | 0.029 |
| DuckDB | — | 35.321 | — | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 402.223 | 88.462 | 490.685 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 165.874 | 0.431 | 166.305 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 161.954 | 0.000 | 161.954 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 160.857 | 0.000 | 160.857 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.840 | 3.309 | 0.972 | 0.326 |
| Parakeet (direct pd.Series) | 34.975 | 3.501 | 0.437 | 0.316 |
| cuDF (GPU) | 10.021 | — | 0.075 | — |
| pandas (eager) | — | 209.569 | — | 0.206 |
| Polars | — | 104.328 | — | 0.140 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 324.056 | 639.358 | 963.414 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 326.442 | 2.655 | 329.096 | 7 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 315.051 | 0.000 | 315.051 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 306.675 | 0.000 | 306.675 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.014 | 8.976 | 0.905 | 0.328 |
| Parakeet (direct pd.Series) | 43.780 | 9.428 | 0.395 | 0.322 |
| cuDF (GPU) | 18.633 | — | 4.414 | — |
| pandas (eager) | — | 347.036 | — | 0.339 |
| Polars | — | 68.792 | — | 0.078 |
| Numba (1T) | — | 79.147 | — | 0.267 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 247.746 | 642.767 | 890.513 | 1 | 0 |
    | Parakeet (direct pd.Series) | A100 | 248.420 | 2.814 | 251.234 | 6 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 307.786 | 0.000 | 307.786 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 303.315 | 0.000 | 303.315 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.419 | 1.460 | 0.301 | 0.124 |
| Parakeet (direct pd.Series Arrow) | 10.518 | 1.722 | 0.206 | 0.133 |
| cuDF (GPU) | 2.456 | — | 0.008 | — |
| pandas (eager, object str) | — | 87.174 | — | 0.092 |
| pandas (eager, pyarrow str) | — | 90.551 | — | 0.098 |
| Polars | — | 104.865 | — | 0.113 |
| PyArrow (compute) | — | 83.529 | — | 0.087 |
| DuckDB | — | 80.388 | — | 0.081 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 179.735 | 114.809 | 294.544 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 187.461 | 0.513 | 187.974 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 119.415 | 0.000 | 119.415 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 127.728 | 0.000 | 127.728 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 38.066 | 32.735 | 0.687 | 0.248 |
| Parakeet (direct pd.Series Float64) | 55.501 | 37.268 | 0.415 | 0.238 |
| cuDF (GPU) | 8.744 | — | 0.020 | — |
| pandas (eager) | — | 304.773 | — | 0.312 |
| Polars | — | 68.570 | — | 0.093 |
| DuckDB | — | 118.124 | — | 0.161 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 309.972 | 314.491 | 624.463 | 3 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 315.096 | 2.118 | 317.214 | 12 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 199.770 | 0.000 | 199.770 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 192.024 | 0.000 | 192.024 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.596 | 8.806 | 0.395 | 0.334 |
| Parakeet (direct pd.DataFrame) | 18.562 | 9.877 | 0.265 | 0.178 |
| cuDF (GPU) | 12.114 | — | 0.601 | — |
| pandas (eager) | — | 227.367 | — | 0.233 |
| Polars | — | 276.234 | — | 0.289 |
| DuckDB | — | 9.728 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 232.976 | 155.888 | 388.864 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 238.442 | 0.598 | 239.040 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 323.193 | 0.000 | 323.193 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 165.967 | 0.000 | 165.967 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.216 | 0.418 | 0.215 | 0.140 |
| PyTorch (eager) | 0.755 | 31.698 | 0.046 | 0.061 |
| PyTorch (torch.compile) | 0.142 | 8.993 | 3.447 | 2.009 |
| JAX (jit) | 0.299 | 1.795 | 0.274 | 0.037 |
| Python class + NumPy (eager) | — | 82.398 | — | 0.084 |
| Numba (parallel) | — | 5.998 | — | 0.383 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 117.451 | 94.187 | 211.638 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 136.225 | 0.000 | 136.225 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.374 | 2.048 | 0.193 | 0.107 |
| Parakeet (Alphabet LUT) | 0.409 | 1.003 | 0.189 | 0.143 |
| Parakeet (loop) | 0.190 | 0.439 | 0.202 | 0.151 |
| PyTorch (eager) | 0.990 | 48.160 | 0.059 | 0.060 |
| PyTorch (torch.compile) | 0.188 | 8.999 | 0.425 | 0.753 |
| JAX (jit) | 0.245 | 54.211 | 0.164 | 0.062 |
| NumPy (broadcast) | — | 54.580 | — | 0.056 |
| Numba (parallel) | — | 6.019 | — | 0.354 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 107.489 | 82.127 | 189.616 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 109.260 | 77.027 | 186.287 | 0 | 0 |
    | Parakeet (loop) | A100 | 110.654 | 88.854 | 199.508 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 104.146 | 0.000 | 104.146 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 140.042 | 0.000 | 140.042 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 145.487 | 0.000 | 145.487 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.443 | 4.529 | 2.143 | 0.823 |
| Parakeet (native pandas inputs) | 6.722 | 4.750 | 0.009 | 0.005 |
| cuDF (GPU) | 22.820 | — | 0.027 | — |
| pandas (eager) | — | 3.035 | — | 0.004 |
| Polars | — | 8.207 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,811.370 | 297.617 | 2,108.987 | 15 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 815.796 | 0.000 | 815.796 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.191 | 0.444 | 0.276 | 0.158 |
| Parakeet (native pandas inputs) | 9.202 | 0.630 | 0.012 | 0.001 |
| cuDF (GPU) | 26.801 | — | 0.027 | — |
| pandas (eager) | — | 9.351 | — | 0.013 |
| Polars | — | 1.229 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 209.096 | 53.943 | 263.039 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 155.536 | 0.000 | 155.536 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.416 | 1.832 | 0.335 | 0.111 |
| Parakeet (native pandas input) | 22.577 | 2.371 | 0.033 | 0.003 |
| cuDF (GPU) | 4.213 | — | 0.006 | — |
| pandas (eager) | — | 62.768 | — | 0.091 |
| Polars | — | 3.044 | — | 0.005 |
| DuckDB | — | 12.076 | — | 0.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 168.754 | 160.366 | 329.121 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 105.890 | 0.000 | 105.890 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.595 | 0.501 | 0.758 | 0.343 |
| Parakeet (native categorical input) | 5.364 | 0.747 | 0.021 | 0.001 |
| cuDF (GPU) | 5.438 | — | 0.009 | — |
| pandas (eager) | — | 34.124 | — | 0.038 |
| Polars | — | 0.715 | — | 0.002 |
| DuckDB | — | 21.603 | — | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 604.940 | 131.802 | 736.742 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 339.932 | 0.000 | 339.932 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.306 | 0.941 |
| Parakeet (comprehension) | 0.326 | 0.296 |
| Parakeet (par.* combinators) | 0.263 | 0.302 |
| Parakeet (par.map) | 0.300 | 0.295 |
| Parakeet (for loop) | 0.205 | 0.300 |
| Numba (parallel) | 0.080 | 0.726 |
| Faiss (IndexFlatL2) | 0.047 | 0.001 |
| SciPy (cKDTree) | 2.356 | 0.003 |
| scikit-learn (brute) | 3.035 | 0.011 |
| PyKeOps | 0.066 | 5.379 |
| NumPy | 7.187 | 0.009 |
| PyTorch (cdist) | 59.492 | 0.053 |
| torch.compile | 14.726 | 3.054 |
| PyTorch (blocked GEMM) | 59.202 | 0.047 |
| torch.compile (blocked GEMM) | 0.098 | 0.109 |
| JAX jit (blocked GEMM) | 0.327 | 0.073 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 836.215 | 0.000 | 836.215 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 294.169 | 0.000 | 294.169 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 300.055 | 0.000 | 300.055 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 293.664 | 0.000 | 293.664 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 298.897 | 0.000 | 298.897 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.854 | 1.594 |
| Parakeet (par.nn helpers) | 0.883 | 0.131 |
| Parakeet (comprehension) | 0.868 | 0.281 |
| Parakeet (par.* combinators) | 0.879 | 0.131 |
| Parakeet (for loop) | 0.439 | 0.208 |
| Numba (parallel) | 0.213 | 1.137 |
| PyKeOps | 0.225 | 5.394 |
| SciPy (cdist) | 1.268 | 0.003 |
| NumPy | 7.630 | 0.008 |
| PyTorch (cdist) | 73.996 | 0.092 |
| torch.compile | 0.100 | 0.967 |
| PyTorch (blocked GEMM) | 76.971 | 0.069 |
| torch.compile (blocked GEMM) | 0.315 | 0.126 |
| JAX jit (blocked GEMM) | 0.747 | 0.052 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 1,591.380 | 0.000 | 1,591.380 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 128.916 | 0.000 | 128.916 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 278.932 | 0.000 | 278.932 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 128.169 | 0.000 | 128.169 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 206.293 | 0.000 | 206.293 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.020 | 0.032 |
| Parakeet (comprehension) | 0.938 | 0.002 |
| Parakeet (par.* combinators) | 1.023 | 0.002 |
| Parakeet (par.map) | 1.032 | 0.001 |
| Parakeet (for loop) | 1.025 | 0.002 |
| Numba (parallel) | 3.489 | 0.003 |
| Faiss (IndexFlatL2) | 0.711 | 0.007 |
| SciPy (cKDTree) | 9.935 | 0.013 |
| scikit-learn (brute) | 121.089 | 0.111 |
| PyKeOps | 2.480 | 5.359 |
| NumPy | 310.465 | 0.308 |
| PyTorch (cdist) | 83.795 | 0.052 |
| torch.compile | 0.444 | 0.858 |
| PyTorch (blocked GEMM) | 277.868 | 0.250 |
| torch.compile (blocked GEMM) | 119.986 | 0.955 |
| JAX jit (blocked GEMM) | 3.141 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 29.849 | 0.000 | 29.849 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.065 | 0.004 |
| Parakeet (par.nn helpers) | 3.074 | 0.004 |
| Parakeet (comprehension) | 3.041 | 0.004 |
| Parakeet (par.* combinators) | 3.139 | 0.004 |
| Parakeet (for loop) | 3.491 | 0.005 |
| Numba (parallel) | 5.041 | 0.010 |
| PyKeOps | 4.801 | 5.429 |
| SciPy (cdist) | 73.848 | 0.075 |
| NumPy | 329.997 | 0.329 |
| PyTorch (cdist) | 100.620 | 0.168 |
| torch.compile | 3.484 | 0.985 |
| PyTorch (blocked GEMM) | 337.987 | 0.339 |
| torch.compile (blocked GEMM) | 1.232 | 0.976 |
| JAX jit (blocked GEMM) | 4.157 | 0.066 |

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
| Parakeet (NumPy broadcast) | 0.662 | 0.268 |
| Parakeet (par.nn helpers) | 0.666 | 0.458 |
| Parakeet (par.* combinators) | 1.040 | 0.296 |
| Numba (parallel) | 2.033 | 0.939 |
| NumPy | 5.249 | 0.022 |
| PyTorch SDPA | 165.261 | 0.518 |
| torch.compile | 143.288 | 0.295 |
| JAX jit (causal SDPA) | 1.072 | 0.071 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 265.232 | 0.000 | 265.232 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 454.810 | 0.000 | 454.810 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 293.902 | 0.000 | 293.902 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.847 | 0.282 |
| Parakeet (par.nn helpers) | 1.599 | 0.278 |
| Parakeet (par.* combinators) | 1.634 | 0.217 |
| Numba (parallel) | 39.994 | 0.582 |
| NumPy | 5.380 | 0.008 |
| PyTorch (cross_entropy) | 12.000 | 0.039 |
| torch.compile | 20.999 | 1.067 |
| JAX jit (blocked logsumexp) | 1.379 | 0.079 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 279.197 | 0.000 | 279.197 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 274.397 | 0.000 | 274.397 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 214.020 | 0.000 | 214.020 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.148 | 0.193 |
| Parakeet (comprehension) | 0.174 | 0.187 |
| Parakeet (NumPy broadcast) | 0.187 | 0.191 |
| Parakeet (for loop) | 0.185 | 0.186 |
| Numba (parallel) | 17.998 | 1.307 |
| Numba (serial) | 0.268 | 0.299 |
| NumPy | 0.741 | 0.001 |
| PyTorch (scatter_add) | 0.632 | 0.001 |
| torch.compile | 0.635 | 0.892 |
| JAX jit (segment sum) | 0.576 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 191.294 | 0.000 | 191.294 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 184.995 | 0.000 | 184.995 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 188.744 | 0.000 | 188.744 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 184.437 | 0.000 | 184.437 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.12 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`1cbf56aa8ac7`](https://github.com/iskandr/parakeet/commit/1cbf56aa8ac7fed9426b030ddbd0b1bdf5094c68).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.12/benchmarks)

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
| Parakeet (planned) | 0.164 | 0.598 | 1.336 | 1.402 |
| Parakeet (source order) | 0.167 | 0.618 | 0.226 | 0.112 |
| JAX jit (factored) | 0.176 | 1.509 | 0.179 | 0.049 |
| PyTorch (factored) | 0.102 | 0.220 | 0.068 | 0.002 |
| PyTorch (torch.compile) | 0.108 | 0.247 | 2.993 | 2.170 |
| Numba (factored) | — | 11.987 | — | 1.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,013.415 | 307.739 | 1,321.154 | 0 | 0 |
    | Parakeet (source order) | A100 | 219.659 | 0.623 | 220.283 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,284.917 | 0.000 | 1,284.917 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 108.758 | 0.000 | 108.758 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.109 | 0.076 | 0.532 | 0.657 |
| Parakeet (source order) | 3.445 | 0.162 | 0.430 | 0.117 |
| JAX jit (factored) | 0.101 | 0.193 | 0.155 | 0.036 |
| PyTorch (factored) | 0.070 | 0.073 | 0.028 | 0.002 |
| PyTorch (torch.compile) | 0.069 | 0.106 | 0.532 | 0.830 |
| Numba (parallel) | — | 0.031 | — | 0.600 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 183.159 | 343.554 | 526.713 | 0 | 0 |
    | Parakeet (source order) | A100 | 155.303 | 268.066 | 423.369 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 655.611 | 0.000 | 655.611 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 114.001 | 0.000 | 114.001 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.110 | 0.215 | 1.482 | 1.594 |
| Parakeet (source order) | 5.718 | 2.504 | 0.479 | 0.138 |
| JAX jit (factored) | 0.103 | 0.577 | 0.139 | 0.041 |
| PyTorch (factored) | 0.065 | 0.072 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.031 | 0.408 | 0.692 |
| Numba (parallel) | — | 0.022 | — | 0.795 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,134.040 | 342.476 | 1,476.516 | 0 | 0 |
    | Parakeet (source order) | A100 | 155.114 | 313.807 | 468.921 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,591.896 | 0.000 | 1,591.896 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 134.042 | 0.000 | 134.042 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.560 | 7.431 | 0.326 | 0.374 |
| Parakeet (separate projections) | 1.560 | 8.093 | 0.222 | 0.121 |
| JAX jit (factored) | 1.651 | 20.272 | 7.281 | 0.090 |
| PyTorch (factored) | 1.383 | 12.402 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.423 | 12.281 | 0.661 | 0.726 |
| Numba (factored) | — | 21.082 | — | 0.469 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 176.161 | 3.406 | 179.567 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 201.032 | 8.950 | 209.982 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 362.324 | 0.000 | 362.324 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 106.739 | 0.000 | 106.739 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.159 | Not run on this backend | 0.287 | — |
| Parakeet (NVRTC) | 0.162 | Not run on this backend | 0.108 | — |
| JAX jit | 0.179 | 0.684 | 0.136 | 0.014 |
| PyTorch (eager) | 0.292 | 6.596 | 0.013 | 0.007 |
| PyTorch (torch.compile) | 0.107 | 0.577 | 0.558 | 0.758 |
| Parakeet (CPU) | Not run on this backend | 0.458 | — | 0.240 |
| Numba (parallel) | — | 3.585 | — | 0.600 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 135.285 | 148.663 | 283.948 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.329 | 89.641 | 104.970 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 238.266 | 0.000 | 238.266 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.984 | 20.053 | 1.415 | 1.045 |
| JAX jit (sorted segment reductions) | 1.229 | 47.204 | 0.394 | 0.277 |
| PyTorch (scatter_reduce + autograd) | 1.652 | 49.476 | 0.138 | 0.053 |
| Numba (parallel) | — | 7.843 | — | 1.617 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,038.858 | 361.001 | 1,399.859 | 0 | 0 |
    | Parakeet | 32-core CPU | 878.957 | 0.000 | 878.957 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.399 | 4.303 | 0.359 | 0.006 |
| JAX jit (rolling hyperplane JVP) | 4.287 | 57.510 | 0.149 | 0.161 |
| PyTorch (rolling hyperplane JVP) | 241.822 | 195.298 | 0.245 | 0.196 |
| Numba (parallel wavefront JVP) | — | 11.520 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 193.773 | 152.884 | 346.658 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.556 | 3.030 | 0.381 | 0.004 |
| JAX jit (rolling hyperplanes) | 5.734 | 17.195 | 0.181 | 0.127 |
| PyTorch (rolling hyperplanes) | 121.066 | 98.668 | 0.217 | 0.102 |
| Numba (parallel wavefront) | — | 5.733 | — | 1.170 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 171.461 | 193.350 | 364.811 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.122 | 0.321 | 1.169 | 0.799 |
| Parakeet (Arrow input) | 19.966 | 7.004 | 0.445 | 0.200 |
| cuDF (GPU Categorical) | 4.185 | — | 0.036 | — |
| pandas Categorical | — | 1.150 | — | 0.004 |
| PyArrow (compute) | — | 380.078 | — | 0.397 |
| Polars (Categorical) | — | 5.799 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,012.519 | 116.483 | 1,129.002 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 293.779 | 116.608 | 410.387 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 693.988 | 0.000 | 693.988 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 185.672 | 0.000 | 185.672 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.136 | 0.457 | 0.351 | 0.104 |
| JAX jit (static dictionary) | 0.145 | 0.545 | 0.080 | 0.044 |
| PyTorch (static dictionary) | 0.085 | 3.403 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.079 | 5.029 | 2.921 | 2.179 |
| Numba (parallel) | — | 5.993 | — | 0.503 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 288.038 | 60.476 | 348.514 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 101.926 | 0.000 | 101.926 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.355 | 2.298 | 0.983 | 0.745 |
| JAX jit (packed gather) | 0.369 | 6.723 | 0.102 | 0.062 |
| PyTorch (packed gather) | 1.632 | 76.943 | 0.090 | 0.080 |
| PyTorch (torch.compile) | 0.280 | 2.615 | 3.158 | 2.019 |
| Numba (parallel) | — | 2.209 | — | 0.699 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 909.859 | 58.894 | 968.753 | 0 | 0 |
    | Parakeet | 32-core CPU | 633.337 | 0.000 | 633.337 | 0 | 0 |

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
| Parakeet | 0.317 | 1.999 | 0.348 | 0.277 |
| PyTorch matmul | 0.056 | 3,279.603 | 0.157 | 3.301 |
| torch.compile | 0.129 | 3,212.018 | 0.129 | 3.436 |
| JAX (jit) | 0.172 | 1.536 | 1.309 | 0.028 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 140.850 | 2.272 | 143.122 | 0 | 0 |
    | Parakeet | 32-core CPU | 273.342 | 0.000 | 273.342 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.323 | 0.553 | 0.166 | 0.199 |
| PyTorch matmul | 0.095 | 111.644 | 0.001 | 0.113 |
| torch.compile | 0.112 | 111.262 | 0.158 | 0.223 |
| JAX (jit) | 0.094 | 0.711 | 1.216 | 0.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 147.839 | 2.329 | 150.168 | 0 | 0 |
    | Parakeet | 32-core CPU | 195.122 | 0.000 | 195.122 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.325 | 1.994 | 0.168 | 0.198 |
| PyTorch matmul | 0.050 | 2.794 | 0.132 | 0.010 |
| torch.compile | 0.108 | 2.667 | 0.124 | 0.086 |
| JAX (jit) | 0.156 | 1.030 | 1.303 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 19.305 | 2.258 | 21.563 | 0 | 0 |
    | Parakeet | 32-core CPU | 193.427 | 0.000 | 193.427 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.333 | 0.567 | 0.034 | 0.145 |
| PyTorch matmul | 0.097 | 0.309 | 0.001 | 0.001 |
| torch.compile | 0.111 | 0.349 | 0.152 | 0.101 |
| JAX (jit) | 0.100 | 0.436 | 1.196 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 23.098 | 2.301 | 25.400 | 0 | 0 |
    | Parakeet | 32-core CPU | 142.715 | 0.000 | 142.715 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.659 | 3.156 | 0.003 | 0.808 |
| PyTorch eager | 0.510 | 4.871 | 0.001 | 0.003 |
| torch.compile | 0.457 | 1.535 | 1.364 | 1.609 |
| JAX (jit value_and_grad) | 0.268 | 2.062 | 0.200 | 0.069 |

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
| Parakeet (native module) | 6.862 | 15.314 | 6.875 | 2.833 |
| PyTorch eager | 6.921 | 8.354 | 0.008 | 0.012 |
| torch.compile | 2.873 | 4.031 | 5.378 | 3.547 |
| JAX (jit value_and_grad) | 1.201 | 16.225 | 61.594 | 0.645 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 999.476 | 999.476 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.501 | 2.388 | 2.783 | 1.623 |
| PyTorch eager | 0.250 | 0.935 | 0.082 | 0.005 |
| torch.compile | 0.272 | 0.826 | 4.112 | 2.884 |
| JAX (jit) | 0.395 | 1.037 | 8.955 | 0.035 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,062.720 | 619.211 | 2,681.931 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,514.217 | 0.000 | 1,514.217 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.668 | 1.624 | 1.325 | 0.846 |
| Parakeet (resident arrays) | 0.286 | 1.310 | 0.168 | 0.179 |
| xarray with CuPy | 0.766 | — | 0.297 | — |
| JAX (jit) | 0.222 | 39.493 | 0.436 | 0.090 |
| PyTorch (eager) | 0.484 | 16.344 | 0.041 | 0.019 |
| PyTorch (torch.compile) | 0.123 | 0.632 | 3.903 | 2.435 |
| xarray with NumPy | — | 72.608 | — | 0.072 |
| Numba (parallel) | — | 2.906 | — | 0.879 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 969.414 | 321.443 | 1,290.858 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 163.304 | 0.490 | 163.795 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 722.485 | 0.000 | 722.485 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 175.950 | 0.000 | 175.950 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.855 | 2.110 | 0.910 | 0.327 |
| Parakeet (resident arrays) | 0.189 | 0.176 | 0.297 | 0.209 |
| xarray with CuPy | 1.367 | — | 0.158 | — |
| JAX (jit) | 0.122 | 1.914 | 0.293 | 0.040 |
| PyTorch (eager) | 0.138 | 0.752 | 0.076 | 0.003 |
| PyTorch (torch.compile) | 0.063 | 0.859 | 1.224 | 0.843 |
| xarray with NumPy | — | 29.882 | — | 0.043 |
| Numba (parallel) | — | 0.024 | — | 0.583 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 525.023 | 375.578 | 900.601 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 153.555 | 140.232 | 293.787 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 322.596 | 0.000 | 322.596 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 207.719 | 0.000 | 207.719 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.465 | 0.626 | 0.553 | 0.279 |
| CuPy sparse | 1.123 | — | 0.907 | — |
| PyTorch (sparse CSR) | 0.322 | 0.459 | 0.080 | 0.033 |
| JAX (jit segment_sum) | 1.042 | 30.177 | 0.142 | 0.097 |
| SciPy sparse | — | 46.375 | — | 0.046 |
| Numba (parallel) | — | 11.985 | — | 1.170 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 399.338 | 143.787 | 543.125 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 275.263 | 0.000 | 275.263 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.577 | 1.766 | 0.475 | 0.246 |
| CuPy | 2.251 | — | 1.838 | — |
| Parakeet (Arrow batch to result) | 6.706 | 4.989 | 0.010 | 0.006 |
| PyTorch (eager) | 1.165 | 2.865 | 0.118 | 0.006 |
| JAX (jit) | 0.257 | 2.346 | 0.417 | 0.164 |
| NumPy | — | 4.461 | — | 0.008 |
| Numba (parallel) | — | 17.603 | — | 1.450 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 245.868 | 219.797 | 465.666 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 239.016 | 0.000 | 239.016 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 8.316 | 5.168 | 5.188 | 0.990 |
| CuPy | 1.904 | — | 0.917 | — |
| PyTorch (unique + bincount) | 2.349 | 4.853 | 0.142 | 0.010 |
| JAX (jit sort + segment_sum) | 1.686 | 7.995 | 0.136 | 0.089 |
| NumPy | — | 36.261 | — | 0.039 |
| Numba (parallel) | — | 0.306 | — | 2.111 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,396.708 | 373.109 | 1,769.817 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 877.627 | 0.000 | 877.627 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.407 | 1.042 | 2.638 | 1.707 |
| CuPy | 1.081 | — | 1.740 | — |
| PyTorch (eager) | 0.665 | 17.905 | 0.188 | 0.017 |
| JAX (jit) | 7.133 | 12.953 | 1.782 | 0.654 |
| NumPy | — | 61.292 | — | 0.060 |
| Numba (parallel) | — | 0.365 | — | 1.650 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,475.223 | 1,139.881 | 2,615.104 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,604.020 | 0.000 | 1,604.020 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.375 | 1.020 | 0.955 | 0.822 |
| CuPy | 0.570 | — | 1.069 | — |
| PyTorch (autograd) | 1.074 | 1.072 | 0.109 | 0.004 |
| JAX (jit value_and_grad) | 0.157 | 0.500 | 0.234 | 0.071 |
| NumPy | — | 3.061 | — | 0.003 |
| Numba (parallel) | — | 0.048 | — | 1.354 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 484.306 | 463.358 | 947.664 | 0 | 0 |
    | Parakeet | 32-core CPU | 817.987 | 0.000 | 817.987 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.224 | 0.622 | 1.450 | 0.272 |
| CuPy | 0.339 | — | 0.339 | — |
| PyTorch (eager) | 0.248 | 0.547 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.074 | 11.984 | 3.794 | 2.258 |
| JAX (jit) | 0.118 | 0.452 | 0.090 | 0.044 |
| NumPy | — | 1.923 | — | 0.002 |
| Numba (parallel) | — | 0.034 | — | 0.631 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,288.280 | 155.498 | 1,443.779 | 2 | 0 |
    | Parakeet | 32-core CPU | 269.633 | 0.000 | 269.633 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.403 | 1.610 | 0.718 | 0.418 |
| CuPy | 0.979 | — | 0.002 | — |
| PyTorch (autograd) | 1.321 | 1.637 | 0.002 | 0.119 |
| JAX (jit value_and_grad) | 0.173 | 1.036 | 0.166 | 0.079 |
| NumPy | — | 5.449 | — | 0.006 |
| Numba (parallel) | — | 0.068 | — | 1.117 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 376.439 | 333.357 | 709.797 | 5 | 0 |
    | Parakeet | 32-core CPU | 414.681 | 0.000 | 414.681 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.210 | 0.345 | 0.417 | 0.168 |
| CuPy | 0.130 | — | 0.353 | — |
| PyTorch (eager) | 0.105 | 0.229 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.107 | 0.072 | 0.715 | 0.705 |
| JAX (jit) | 0.171 | 0.131 | 0.392 | 0.034 |
| NumPy | — | 1.598 | — | 0.002 |
| Numba (parallel) | — | 23.991 | — | 2.564 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 190.389 | 134.783 | 325.172 | 0 | 0 |
    | Parakeet | 32-core CPU | 165.678 | 0.000 | 165.678 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.102 | 0.026 | 0.264 | 0.143 |
| RDKit bulk (CPU) | 0.138 | 0.094 | 0.000 | 0.001 |
| PyTorch (LUT popcount) | 0.308 | 0.296 | 0.033 | 0.001 |
| PyTorch (torch.compile) | 0.058 | 0.072 | 0.808 | 0.939 |
| JAX (jit popcount) | 0.161 | 0.031 | 0.073 | 0.051 |
| Numba (parallel) | — | 0.011 | — | 0.519 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 147.606 | 113.282 | 260.888 | 0 | 0 |
    | Parakeet | 32-core CPU | 140.795 | 0.000 | 140.795 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.475 | 30.011 | 0.050 | 0.034 |
| RDKit parse and bulk (CPU) | 30.306 | 19.277 | 0.031 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.12/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.257 | 2.116 | 1.137 | 0.844 |
| JAX ragged_dot | 1.087 | 36.572 | 7.142 | 0.094 |
| PyTorch (grouped matmul) | 1.870 | 2.910 | 0.032 | 0.073 |
| Numba (parallel) | — | 2.849 | — | 0.830 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 978.593 | 145.017 | 1,123.610 | 0 | 0 |
    | Parakeet | 32-core CPU | 720.320 | 0.000 | 720.320 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.211 | 0.296 | 0.215 | 0.162 |
| CuPy | 0.584 | — | 0.647 | — |
| PyTorch (eager) | 0.454 | 9.409 | 0.111 | 0.011 |
| PyTorch (torch.compile) | 0.332 | 6.180 | 3.471 | 2.547 |
| JAX (jit) | 0.357 | 5.269 | 0.123 | 0.065 |
| NumPy | — | 19.599 | — | 0.023 |
| Numba (parallel) | — | 0.132 | — | 0.629 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 152.197 | 58.311 | 210.508 | 0 | 0 |
    | Parakeet | 32-core CPU | 158.880 | 0.000 | 158.880 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.198 | 0.183 | 0.198 | 0.125 |
| CuPy | 0.393 | — | 0.330 | — |
| PyTorch (eager) | 0.284 | 5.538 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.318 | 5.662 | 0.295 | 0.692 |
| JAX (jit) | 0.326 | 4.359 | 0.046 | 0.048 |
| NumPy | — | 7.926 | — | 0.008 |
| Numba (parallel) | — | 0.160 | — | 0.354 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 131.101 | 63.887 | 194.987 | 0 | 0 |
    | Parakeet | 32-core CPU | 123.419 | 0.000 | 123.419 | 0 | 0 |

<!-- end measurements -->
