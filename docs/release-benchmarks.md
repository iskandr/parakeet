# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.6 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.6) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 9.988 | 108.479 | 1.361 | 0.960 |
| Parakeet (comprehension) | 10.048 | 111.750 | 0.341 | 0.432 |
| Parakeet (par.* combinators) | 10.154 | 114.783 | 0.982 | 0.429 |
| Parakeet (par.map) | 9.987 | 112.405 | 0.337 | 0.442 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.416 | 327.991 | 0.191 | 0.363 |
| torch.compile | 5.278 | 212.952 | 8.964 | 16.539 |
| PyTorch (blocked GEMM) | 14.536 | 4,811.320 | 0.015 | 4.960 |
| torch.compile (broadcast) | 18.517 | — | 4.495 | — |
| JAX jit | 32.770 | — | 4.801 | — |
| JAX jit (blocked GEMM) | 8.243 | 166.884 | 2.136 | 0.355 |
| Faiss (IndexFlatL2) | 5.209 | 82.052 | 0.078 | 0.121 |
| PyKeOps | 14.447 | 328.873 | 0.147 | 7.541 |
| Numba (parallel) | — | 478.488 | — | 1.972 |
| SciPy (cKDTree) | — | 870.489 | — | 1.056 |
| scikit-learn (brute) | — | 1,771.909 | — | 1.764 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 396.808 | — | 1.280 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 654.068 | 669.218 | 1,323.287 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 325.565 | 1.287 | 326.852 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 316.822 | 649.640 | 966.462 | 0 | 0 |
    | Parakeet (par.map) | A100 | 321.093 | 1.292 | 322.385 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 619.258 | 0.000 | 619.258 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 310.840 | 0.000 | 310.840 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 311.103 | 0.000 | 311.103 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 324.561 | 0.000 | 324.561 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.609 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.643 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.771 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.710 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.368 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.679 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.383 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.730 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.902 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.915 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.578 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.928 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.353 | 92.833 | 1.924 | 0.910 |
| Parakeet (par.nn helpers) | 11.575 | 93.004 | 0.384 | 0.734 |
| Parakeet (comprehension) | 11.554 | 92.271 | 0.963 | 0.846 |
| Parakeet (par.* combinators) | 12.339 | 93.176 | 0.377 | 0.814 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.472 | 435.424 | 0.032 | 0.504 |
| torch.compile | 3.805 | 177.689 | 4.666 | 1.342 |
| PyTorch (blocked GEMM) | 13.082 | 3,246.710 | 0.024 | 3.137 |
| torch.compile (broadcast) | 9.849 | — | 5.270 | — |
| JAX jit | 20.686 | — | 1.517 | — |
| JAX jit (blocked GEMM) | 6.082 | 257.669 | 2.599 | 0.356 |
| PyKeOps | 11.127 | 283.801 | 0.118 | 5.910 |
| Numba (parallel) | — | 333.648 | — | 1.503 |
| SciPy (cdist) | — | 4,913.111 | — | 5.167 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 322.473 | — | 1.591 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 358.802 | 1,548.153 | 1,906.955 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 366.035 | 1.095 | 367.130 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 242.755 | 704.908 | 947.663 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 359.066 | 1.114 | 360.180 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 814.329 | 0.000 | 814.329 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 639.408 | 0.000 | 639.408 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 751.887 | 0.000 | 751.887 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 719.639 | 0.000 | 719.639 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.480 | 105.359 | 4.250 | 0.744 |
| Parakeet (par.nn helpers) | 5.475 | 105.294 | 0.288 | 0.737 |
| Parakeet (par.* combinators) | 5.424 | 105.046 | 4.174 | 0.919 |
| CuPy | 33.412 | — | 1.106 | — |
| PyTorch SDPA | 3.389 | 7,981.838 | 0.014 | 9.247 |
| torch.compile | 3.473 | 8,034.559 | 0.132 | 7.963 |
| JAX jit | 6.597 | — | 2.518 | — |
| JAX jit (causal SDPA) | 6.581 | 594.731 | 0.674 | 0.524 |
| Numba (parallel) | — | 551.875 | — | 1.823 |
| NumPy | — | 3,793.256 | — | 4.185 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 271.305 | 3,967.882 | 4,239.187 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 274.538 | 3.485 | 278.023 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 355.314 | 3,807.903 | 4,163.218 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 635.221 | 0.000 | 635.221 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 628.860 | 0.000 | 628.860 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 787.025 | 0.000 | 787.025 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 5.555 | 2.720 | 0.676 | 0.268 |
| Parakeet (comprehension) | 7.067 | 2.384 | 0.532 | 0.252 |
| Parakeet (NumPy broadcast) | 7.052 | 2.516 | 0.355 | 0.259 |
| Parakeet (for loop) | 7.077 | 2.634 | 0.402 | 0.253 |
| CuPy | 13.662 | — | 1.106 | — |
| PyTorch (scatter_add) | 10.646 | 38.877 | 0.068 | 0.040 |
| torch.compile | 5.377 | 37.733 | 0.804 | 0.978 |
| JAX jit | 6.846 | — | 0.493 | — |
| JAX jit (segment sum) | 8.736 | 45.145 | 0.488 | 0.099 |
| Numba (parallel) | — | 17.995 | — | 1.368 |
| Numba (serial) | — | 21.769 | — | 0.333 |
| NumPy | — | 61.863 | — | 0.060 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 302.839 | 362.268 | 665.107 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 279.470 | 240.351 | 519.821 | 0 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 286.102 | 56.917 | 343.020 | 2 | 0 |
    | Parakeet (for loop) | A100 | 275.373 | 114.298 | 389.671 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 263.053 | 0.000 | 263.053 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 247.433 | 0.000 | 247.433 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 254.688 | 0.000 | 254.688 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 248.083 | 0.000 | 248.083 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 678.199 | 48.326 | 2.486 | 0.994 |
| Parakeet (BFS->DFS) | 682.006 | 48.375 | 2.470 | 1.189 |
| XGBoost (CUDA hist, 1 tree) | 7.702 | — | 0.054 | — |
| CatBoost (CUDA, 1 tree) | 1,216.063 | — | 0.357 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 199.576 | — | 0.933 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 194.714 | — | 1.013 |
| CatBoost (CPU, 1 tree) | — | 144.227 | — | 0.209 |
| scikit-learn (HistGB) | — | 388.125 | — | 0.445 |
| LightGBM (1 tree) | — | 12.424 | — | 0.889 |
| XGBoost (hist, 1 tree) | — | 3.853 | — | 0.358 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 867.713 | 325.413 | 1,193.126 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 997.858 | 392.251 | 1,390.109 | 6 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 731.799 | 0.000 | 731.799 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 874.140 | 0.000 | 874.140 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 808.659 | 0.000 | 808.659 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,138.975 | 0.000 | 1,138.975 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 381.161 | 21.906 | 0.441 | 0.028 |
| Parakeet (BFS->DFS) | 377.907 | 25.326 | 0.396 | 0.025 |
| XGBoost (CUDA hist, 1 tree) | 7.883 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,210.343 | — | 0.289 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 112.626 | — | 0.135 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 108.191 | — | 0.101 |
| CatBoost (CPU, 1 tree) | — | 141.746 | — | 0.160 |
| scikit-learn (HistGB) | — | 329.803 | — | 0.336 |
| LightGBM (1 tree) | — | 26.700 | — | 0.144 |
| XGBoost (hist, 1 tree) | — | 3.291 | — | 0.104 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.564 | 174.669 | 3.003 | 0.591 |
| Parakeet (par.nn helpers) | 13.573 | 176.572 | 0.248 | 0.584 |
| Parakeet (par.* combinators) | 13.511 | 176.636 | 0.729 | 0.719 |
| CuPy | 19.299 | — | 0.915 | — |
| PyTorch (cross_entropy) | 6.037 | 219.650 | 0.007 | 0.308 |
| torch.compile | 3.239 | 147.866 | 2.062 | 1.314 |
| JAX jit | 4.401 | — | 2.285 | — |
| JAX jit (blocked logsumexp) | 7.683 | 130.203 | 2.177 | 0.204 |
| Numba (parallel) | — | 882.000 | — | 1.453 |
| NumPy | — | 880.035 | — | 0.853 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,506.666 | 477.344 | 2,984.010 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 229.932 | 0.770 | 230.701 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 272.247 | 438.815 | 711.062 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 412.602 | 0.000 | 412.602 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 405.417 | 0.000 | 405.417 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 523.523 | 0.000 | 523.523 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.424 | 10.912 | 0.524 | 0.024 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.147 | 16.501 | 9.806 | 6.960 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.532 | 16.941 | 7.690 | 6.881 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.449 | Not run on this backend | 10.934 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.583 | Not run on this backend | 8.306 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.293 | 8.913 | 17.077 | 21.200 | 6e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.405 | — | 6.151 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.467 | — | 10.469 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.406 | 15.595 | 58.046 | 0.546 | 1e-07 | 9.9e-08 | — |
| JAX jit TF32 | 1.822 | — | 18.351 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,280.822 | 4,195.536 | 9,476.358 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,634.808 | 2,882.396 | 7,517.204 | 19 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,294.679 | 8,450.442 | 10,745.121 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,585.652 | 5,548.920 | 8,134.572 | 49 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 6,914.336 | 0.000 | 6,914.336 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 6,834.114 | 0.000 | 6,834.114 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.732 | 73.263 | 0.036 | 0.104 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.752 | 87.604 | 8.981 | 10.426 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.473 | 93.549 | 7.921 | 10.896 | 1.6e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 5.594 | Not run on this backend | 9.054 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 6.306 | Not run on this backend | 5.778 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 8.543 | 45.283 | 12.832 | 7.557 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.076 | — | 9.997 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.520 | — | 10.549 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.499 | 114.888 | 87.108 | 0.813 | 1.8e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.716 | — | 27.164 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,150.185 | 2,495.302 | 8,645.487 | 37 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,603.148 | 1,013.443 | 7,616.591 | 47 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,800.312 | 4,945.237 | 8,745.548 | 102 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,722.346 | 1,760.931 | 5,483.278 | 127 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,282.843 | 0.000 | 10,282.843 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 10,748.414 | 0.000 | 10,748.414 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.078 | 385.539 | 0.069 | 0.504 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 45.777 | 373.474 | 8.813 | 13.756 | 1.7e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 46.342 | 374.434 | 8.692 | 15.228 | 1.7e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 15.893 | Not run on this backend | 5.579 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 19.622 | Not run on this backend | 5.486 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.343 | 246.033 | 17.536 | 10.229 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.830 | — | 15.632 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.243 | — | 12.371 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.859 | 502.318 | 80.285 | 1.454 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.479 | — | 28.493 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,780.858 | 403.280 | 8,184.139 | 49 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,748.390 | 475.195 | 8,223.585 | 50 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,823.991 | 278.902 | 5,102.893 | 134 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,772.736 | 291.478 | 5,064.214 | 135 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,317.224 | 0.000 | 13,317.224 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 14,753.877 | 0.000 | 14,753.877 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.6/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.330 | 380.994 | 0.662 | 2.186 |
| Parakeet (2D comprehension) | 4.448 | 364.339 | 0.428 | 0.595 |
| PyTorch (CUDA eager) | 99.038 | — | 0.149 | — |
| PyTorch (CUDA torch.compile) | 28.563 | — | 3.814 | — |
| JAX (CUDA jit) | 13.190 | — | 11.945 | — |
| Numba (parallel) | — | 287.395 | — | 1.195 |
| PyTorch (shifted stencil) | — | 4,589.585 | — | 4.719 |
| PyTorch (torch.compile) | — | 1,577.554 | — | 17.143 |
| JAX (jit shifted stencil) | — | 1,025.391 | — | 1.416 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 476.237 | 168.484 | 644.721 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 255.704 | 165.140 | 420.844 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,805.716 | 0.000 | 1,805.716 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 225.520 | 0.000 | 225.520 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.618 | 128.571 | 2.753 | 1.012 |
| Parakeet (online parfor, O(N) mem) | 423.798 | 197.888 | 1.309 | 1.022 |
| PyTorch (CUDA eager) | 15.382 | — | 0.228 | — |
| PyTorch (CUDA torch.compile) | 3.333 | — | 0.687 | — |
| JAX (CUDA jit) | 5.155 | — | 0.435 | — |
| Numba (parallel online) | — | 304.940 | — | 1.700 |
| PyTorch (cdist + logsumexp) | — | 144.881 | — | 0.146 |
| PyTorch (torch.compile) | — | 60.999 | — | 1.169 |
| JAX (jit + logsumexp) | — | 126.485 | — | 0.266 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,582.765 | 1,152.354 | 2,735.119 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 635.451 | 210.017 | 845.468 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 881.173 | 0.000 | 881.173 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 822.291 | 0.000 | 822.291 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.213 | 62.893 | 0.294 | 0.249 |
| Parakeet (NumPy vectorized) | 6.758 | 63.251 | 0.501 | 0.370 |
| PyTorch (CUDA eager) | 452.210 | — | 0.472 | — |
| PyTorch (CUDA torch.compile) | 20.288 | — | 1.234 | — |
| JAX (CUDA jit) | 11.059 | — | 0.247 | — |
| Numba (parallel) | — | 365.021 | — | 0.822 |
| PyTorch (vectorized RK4) | — | 3,983.998 | — | 4.286 |
| PyTorch (torch.compile) | — | 53.993 | — | 1.647 |
| JAX (jit + fori_loop) | — | 1,067.731 | — | 1.158 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 187.359 | 98.034 | 285.393 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 329.569 | 160.021 | 489.591 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 184.834 | 0.000 | 184.834 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 304.061 | 0.000 | 304.061 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.829 | 69.321 | 0.849 | 0.432 |
| Parakeet (par.value_and_grad) | 30.608 | 65.998 | 0.761 | 0.904 |
| Parakeet (closed-form grad) | 27.370 | 64.760 | 0.592 | 0.458 |
| PyTorch (CUDA autograd) | 37.010 | — | 0.107 | — |
| PyTorch (CUDA torch.compile) | 13.278 | — | 3.350 | — |
| JAX (CUDA jit + value_and_grad) | 8.305 | — | 1.006 | — |
| NumPy (vectorized GD) | — | 202.450 | — | 0.202 |
| Numba (parallel) | — | 36.980 | — | 1.102 |
| PyTorch (autograd GD) | — | 76.385 | — | 0.089 |
| PyTorch (torch.compile) | — | 46.964 | — | 1.604 |
| JAX (jit + value_and_grad) | — | 502.894 | — | 0.622 |
| scikit-learn (L-BFGS solver) | — | 102.045 | — | 0.097 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 395.663 | 430.019 | 825.682 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 401.192 | 321.097 | 722.289 | 0 | 0 |
    | Parakeet (closed-form grad) | A100 | 346.626 | 209.929 | 556.556 | 1 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 364.226 | 0.000 | 364.226 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 835.670 | 0.000 | 835.670 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 388.647 | 0.000 | 388.647 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.849 | 8.666 | 0.420 | 1.360 |
| Parakeet (comprehension) | 4.208 | 9.236 | 0.411 | 0.371 |
| JAX (sorted segment sum) | 7.909 | — | 0.216 | — |
| CuPy (CSR SpMV) | 6.549 | — | 9.672 | — |
| PyTorch (CUDA sparse CSR mm) | 3.203 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 8.641 | — | 0.238 |
| SciPy (scipy.sparse CSR) | — | 63.554 | — | 0.066 |
| Numba (parallel) | — | 148.985 | — | 1.288 |
| PyTorch (sparse CSR mm) | — | 9.410 | — | 0.043 |
| JAX (jit segment_sum) | — | 105.031 | — | 0.155 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 258.214 | 148.953 | 407.167 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 255.567 | 142.464 | 398.032 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 635.396 | 0.000 | 635.396 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 359.636 | 0.000 | 359.636 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 227.727 | 0.000 | 227.727 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.642 | 1.895 | 0.607 | 0.193 |
| JAX (batched anti-diagonals) | 4.679 | 96.895 | 0.138 | 0.175 |
| PyTorch (CUDA anti-diagonals) | 76.476 | — | 0.101 | — |
| PyTorch (CUDA torch.compile) | 10.058 | — | 1.795 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.671 | — | 0.235 |
| Numba (parallel) | — | 1.733 | — | 1.030 |
| NumPy (anti-diagonal batched) | — | 550.165 | — | 0.555 |
| PyTorch (anti-diagonal batched) | — | 147.257 | — | 0.152 |
| PyTorch (torch.compile) | — | 13.994 | — | 2.541 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 317.222 | 284.753 | 601.975 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 189.385 | 0.000 | 189.385 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 180.348 | 0.000 | 180.348 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.184 | 0.679 | 0.772 | 0.259 |
| JAX (jit + lax.scan) | 3.707 | 33.215 | 0.316 | 0.126 |
| PyTorch (CUDA batched vectorized) | 15.006 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.133 | — | 1.303 | — |
| NumPy (batched vectorized) | — | 481.189 | — | 0.504 |
| Numba (parallel) | — | 6.021 | — | 1.102 |
| PyTorch (batched vectorized) | — | 50.527 | — | 0.137 |
| PyTorch (torch.compile) | — | 26.673 | — | 0.862 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 365.892 | 399.254 | 765.146 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 255.490 | 0.000 | 255.490 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.938 | 43.824 | 1.411 | 1.153 |
| Parakeet (comprehension) | 0.928 | 43.907 | 0.276 | 0.164 |
| Parakeet (par.map) | 0.932 | 44.129 | 0.277 | 0.167 |
| PyTorch (eager) | 7.554 | 692.888 | 0.079 | 0.723 |
| PyTorch (torch.compile) | 1.007 | 24.773 | 3.610 | 3.247 |
| JAX (jit) | 1.160 | 47.226 | 0.224 | 0.115 |
| Parakeet (loop, 1T) | Not run on this backend | 44.292 | — | 0.168 |
| NumPy (broadcast) | — | 1,919.473 | — | 1.931 |
| Numba (parallel) | — | 52.867 | — | 0.876 |
| Numba (1T) | — | 924.498 | — | 1.122 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,281.343 | 117.040 | 1,398.383 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 166.786 | 105.132 | 271.919 | 0 | 0 |
    | Parakeet (par.map) | A100 | 167.313 | 105.704 | 273.017 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,007.465 | 0.000 | 1,007.465 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 128.415 | 0.000 | 128.415 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 131.911 | 0.000 | 131.911 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 132.775 | 0.000 | 132.775 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.247 | 54.504 | 0.245 | 0.056 |
| Parakeet (comprehension) | 1.381 | 54.461 | 0.274 | 0.182 |
| PyTorch (eager) | 345.290 | 16,929.268 | 0.379 | 17.202 |
| PyTorch (torch.compile) | 58.976 | 5,010.919 | 0.741 | 5.841 |
| JAX (jit) | 61.844 | 1,776.557 | 0.154 | 1.840 |
| Parakeet (loop, 1T) | Not run on this backend | 1,686.396 | — | 1.833 |
| NumPy (vectorized) | — | 31,035.585 | — | 31.431 |
| Numba (parallel) | — | 131.009 | — | 0.883 |
| Numba (1T) | — | 1,662.602 | — | 1.836 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 150.879 | 89.378 | 240.257 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 181.145 | 88.297 | 269.442 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 125.047 | 0.000 | 125.047 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 99.118 | 0.000 | 99.118 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.368 | 2.428 | 0.450 | 0.003 |
| Parakeet (NumPy) | 0.379 | 6.049 | 0.424 | 0.168 |
| Parakeet (comprehension) | 0.425 | 5.810 | 0.513 | 0.182 |
| PyTorch (eager) | 16.948 | 2,683.688 | 0.032 | 2.705 |
| PyTorch (torch.compile) | 2.143 | 43.377 | 7.256 | 3.868 |
| JAX (jit) | 2.086 | 4,186.965 | 0.221 | 4.217 |
| Parakeet (loop, 1T) | Not run on this backend | 161.601 | — | 0.377 |
| NumPy (broadcast) | — | 7,658.415 | — | 7.660 |
| Numba (parallel) | — | 16.441 | — | 0.456 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 224.522 | 220.670 | 445.192 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 204.441 | 215.075 | 419.516 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 311.361 | 197.143 | 508.504 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 160.261 | 0.000 | 160.261 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 174.128 | 0.000 | 174.128 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 214.395 | 0.000 | 214.395 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.958 | 18.562 | 0.408 | 0.253 |
| Parakeet (par.parfor) | 2.112 | 18.401 | 0.363 | 0.237 |
| Parakeet (comprehension) | 2.163 | 18.060 | 0.375 | 0.245 |
| PyTorch (eager) | 8.277 | 299.892 | 0.009 | 0.292 |
| PyTorch (torch.compile) | 1.655 | 4.110 | 0.698 | 0.832 |
| JAX (jit) | 8.981 | 443.559 | 0.106 | 0.486 |
| Parakeet (loop, 1T) | Not run on this backend | 99.998 | — | 0.302 |
| NumPy (slicing) | — | 630.220 | — | 0.689 |
| Numba (parallel) | — | 7.697 | — | 0.452 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 205.377 | 196.416 | 401.793 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 196.459 | 160.520 | 356.979 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 203.588 | 165.373 | 368.962 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 230.970 | 0.000 | 230.970 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 216.032 | 0.000 | 216.032 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 223.823 | 0.000 | 223.823 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 210.287 | 0.000 | 210.287 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.167 | 18.098 | 0.361 | 0.009 |
| Parakeet (SciPy lfilter) | 68.222 | 19.244 | 0.376 | 0.162 |
| PyTorch (parallel scan) | 2.111 | 51.609 | 0.080 | 0.043 |
| PyTorch (torch.compile) | 1.836 | 21.396 | 1.514 | 1.544 |
| JAX (associative_scan) | 3.790 | 97.931 | 2.083 | 0.671 |
| Parakeet (1T) | Not run on this backend | 173.012 | — | 0.295 |
| SciPy (lfilter) | — | 222.345 | — | 0.223 |
| Numba (1T) | — | 152.675 | — | 0.273 |
| Numba (parallel) | — | 104.058 | — | 1.101 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 153.152 | 202.434 | 355.586 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 193.025 | 98.867 | 291.892 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 149.727 | 0.000 | 149.727 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 119.786 | 0.000 | 119.786 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 22.599 | 43.859 | 1.048 | 0.490 |
| Parakeet (comprehension) | 17.700 | 44.000 | 0.916 | 0.496 |
| PyTorch (cdist + scatter) | 4.228 | 234.180 | 0.028 | 0.163 |
| PyTorch (torch.compile) | 2.064 | 153.117 | 1.968 | 1.890 |
| JAX (jit) | 4.983 | 50.671 | 0.604 | 0.101 |
| Parakeet (loop, 1T) | Not run on this backend | 412.231 | — | 0.669 |
| NumPy (matmul + add.at) | — | 695.578 | — | 0.723 |
| Numba (parallel) | — | 51.223 | — | 2.510 |
| scikit-learn (KMeans, 1 iter) | — | 182.989 | — | 0.198 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 451.129 | 568.296 | 1,019.425 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 441.449 | 451.363 | 892.812 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 445.028 | 0.000 | 445.028 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 447.505 | 0.000 | 447.505 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 256.629 | 0.000 | 256.629 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.6/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.656 | 0.490 | 0.546 | 0.276 |
| Parakeet (Biotite sequences to score) | 13.933 | 2.395 | 0.825 | 0.387 |
| CuPy RawKernel (Gotoh affine DP) | 6.336 | — | 0.106 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.970 | — | 0.723 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.210 | — | 0.580 |
| Biopython (C PairwiseAligner) | — | 13.204 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.366 | — | 0.023 |
| parasail (C SIMD) | — | 9.766 | — | 0.010 |
| Numba (parallel) | — | 0.356 | — | 1.163 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 348.097 | 183.576 | 531.673 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 505.148 | 298.412 | 803.559 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 273.786 | 0.000 | 273.786 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 720.395 | 0.000 | 720.395 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 560.199 | 0.000 | 560.199 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 382.205 | 0.000 | 382.205 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.576 | 0.377 | 0.647 | 0.447 |
| Parakeet (list[str] to result) | 2.266 | 0.793 | 0.735 | 0.216 |
| Parakeet (pandas Arrow strings to result) | 2.223 | 0.777 | 0.561 | 0.214 |
| CuPy RawKernel (Myers 64-bit) | 0.259 | — | 0.156 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.637 | — | 0.171 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.781 | — | 0.169 |
| edlib (C++ Myers) | — | 6.290 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.775 | — | 0.005 |
| Numba (parallel) | — | 5.994 | — | 1.597 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 443.897 | 190.233 | 634.131 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 382.456 | 343.702 | 726.158 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 521.660 | 30.785 | 552.446 | 1 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 340.745 | 0.000 | 340.745 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 164.839 | 0.000 | 164.839 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 164.267 | 0.000 | 164.267 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 213.790 | 0.000 | 213.790 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 211.064 | 0.000 | 211.064 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.223 | 1.398 | 1.087 | 0.899 |
| PyTorch (float32) | 0.881 | 7.626 | 0.136 | 0.009 |
| PyTorch (torch.compile float32) | 0.838 | 3.099 | 3.167 | 3.035 |
| JAX (jit float32) | 0.427 | 11.642 | 1.619 | 0.073 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.974 | — | 0.317 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.642 | — | 0.174 |
| RDKit (C++ BulkTanimoto) | — | 295.001 | — | 0.291 |
| Numba (parallel) | — | 1.418 | — | 0.693 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 373.188 | 708.331 | 1,081.519 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 895.203 | 0.000 | 895.203 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 282.987 | 0.000 | 282.987 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 113.920 | 0.000 | 113.920 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.603 | 0.603 | 4.993 | 2.300 |
| Parakeet (comprehension) | 0.667 | 0.631 | 5.078 | 2.224 |
| Parakeet (Biotite atoms to result) | 2.328 | 1.247 | 5.377 | 2.309 |
| PyTorch (batched SVD) | 2.385 | 7.684 | 0.890 | 0.013 |
| JAX (jit batched SVD) | 1.413 | 3.696 | 0.861 | 0.132 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.171 | — | 1.626 |
| NumPy (batched SVD) | — | 25.746 | — | 0.028 |
| Biotite (batched f32) | — | 23.611 | — | 0.026 |
| Numba (parallel) | — | 11.996 | — | 3.379 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,717.946 | 3,255.231 | 4,973.177 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,779.714 | 3,278.148 | 5,057.862 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,118.009 | 3,230.858 | 5,348.866 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,298.095 | 0.000 | 2,298.095 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,222.035 | 0.000 | 2,222.035 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,611.284 | 0.000 | 1,611.284 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,303.677 | 0.000 | 2,303.677 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.452 | 5.521 | 0.312 | 0.221 |
| PyTorch (scatter_add) | 0.296 | 21.070 | 0.006 | 0.035 |
| JAX (jit scatter) | 0.423 | 29.383 | 0.068 | 0.066 |
| Parakeet (scatter, 1T) | Not run on this backend | 39.153 | — | 0.177 |
| Parakeet (naive loop, 1T) | Not run on this backend | 25.052 | — | 0.160 |
| NumPy (6× bincount) | — | 48.803 | — | 0.052 |
| Numba (1T) | — | 19.800 | — | 0.221 |
| Numba (parallel) | — | 13.380 | — | 1.781 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 234.292 | 72.121 | 306.413 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 211.585 | 0.000 | 211.585 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 134.368 | 0.000 | 134.368 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 131.694 | 0.000 | 131.694 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.134 | 0.693 | 0.532 | 0.276 |
| Parakeet (par.parfor) | 0.148 | 0.490 | 0.394 | 0.208 |
| Parakeet (NumPy) | 0.314 | 1.162 | 1.660 | 0.854 |
| Parakeet (Biotite atoms to result) | 2.767 | 1.829 | 2.331 | 1.227 |
| PyTorch (vectorized) | 0.480 | 269.638 | 0.006 | 0.233 |
| PyTorch (torch.compile) | 0.124 | 0.426 | 1.912 | 1.640 |
| JAX (jit) | 0.227 | 2.541 | 0.404 | 0.569 |
| Parakeet (loop, 1T) | Not run on this backend | 11.196 | — | 0.209 |
| NumPy (broadcast) | — | 37.198 | — | 0.047 |
| Biotite (dihedral) | — | 38.855 | — | 0.039 |
| Numba (parallel) | — | 0.364 | — | 0.791 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 363.606 | 161.592 | 525.199 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 257.138 | 130.354 | 387.492 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,112.129 | 534.266 | 1,646.395 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,600.310 | 712.004 | 2,312.314 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 205.775 | 0.000 | 205.775 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 273.564 | 0.000 | 273.564 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 850.777 | 0.000 | 850.777 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 196.558 | 0.000 | 196.558 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,220.726 | 0.000 | 1,220.726 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.967 | 1.062 | 0.588 | 0.225 |
| Parakeet (filter_pairs) | 1.908 | 1.847 | 0.613 | 0.212 |
| Parakeet (Biotite atoms to result) | 4.096 | 2.325 | 0.513 | 0.274 |
| PyTorch (cdist + nonzero) | 1.088 | 102.281 | 0.045 | 0.097 |
| JAX (jit pairwise + nonzero) | 6.872 | 228.236 | 1.229 | 0.564 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.760 | — | 0.977 |
| Parakeet (loop, 1T) | Not run on this backend | 18.517 | — | 0.206 |
| SciPy (cKDTree.query_pairs) | — | 5.399 | — | 0.006 |
| Biotite (CellList) | — | 6.768 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.145 | — | 1.002 |
| SciPy (cdist full matrix) | — | 105.096 | — | 0.110 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 271.701 | 310.347 | 582.048 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 320.149 | 285.965 | 606.114 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 313.205 | 189.713 | 502.917 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 974.851 | 0.000 | 974.851 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 222.728 | 0.000 | 222.728 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 207.963 | 0.000 | 207.963 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 186.580 | 0.000 | 186.580 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 268.560 | 0.000 | 268.560 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 14.190 | 6.301 | 0.904 | 0.569 |
| Parakeet (FASTQ text pairs to result) | 21.181 | 10.937 | 0.764 | 0.572 |
| CuPy RawKernel (rolling 21-mer) | 0.689 | — | 1.204 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 7.083 | — | 0.647 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 46.001 | — | 0.571 |
| Numba (parallel rolling) | — | 91.465 | — | 2.793 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 503.264 | 377.758 | 881.021 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 515.117 | 218.729 | 733.846 | 2 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 559.931 | 0.000 | 559.931 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 636.261 | 0.000 | 636.261 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 512.505 | 0.000 | 512.505 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 558.330 | 0.000 | 558.330 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.425 | 0.625 | 1.568 | 0.492 |
| Parakeet (list[str] to result) | 8.158 | 1.746 | 0.374 | 0.187 |
| CuPy RawKernel (unitig scoring) | 3.313 | — | 0.224 | — |
| Parakeet (packed, 1T) | Not run on this backend | 9.957 | — | 0.413 |
| Numba (same unitig scoring, parallel) | — | 0.607 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 1,100.143 | 447.497 | 1,547.640 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 182.898 | 178.430 | 361.328 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 486.841 | 0.000 | 486.841 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 399.169 | 0.000 | 399.169 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 182.715 | 0.000 | 182.715 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 10.780 | 6.008 | 1.526 | 0.832 |
| Parakeet (list[str] to abundance) | 29.564 | 18.332 | 1.257 | 0.928 |
| CuPy RawKernel (rolling EC + EM) | 4.979 | — | 1.142 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 70.815 | — | 0.598 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 70.740 | — | 0.765 |
| Numba (parallel EC + EM) | — | 9.704 | — | 3.877 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 840.538 | 660.713 | 1,501.251 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 847.495 | 358.338 | 1,205.833 | 7 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 822.274 | 0.000 | 822.274 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 520.876 | 0.000 | 520.876 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 684.387 | 0.000 | 684.387 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 902.698 | 0.000 | 902.698 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.181 | 1.772 | 2.760 | 1.053 |
| CuPy RawKernel (partition + assemble + translate) | 8.921 | — | 0.420 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.881 | — | 1.486 |
| Parakeet (1T) | Not run on this backend | 22.931 | — | 0.026 |
| Numba (parallel, 32T) | — | 41.864 | — | 10.302 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,894.417 | — | 1.907 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,692.087 | 663.398 | 2,355.484 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,358.669 | 0.000 | 1,358.669 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,045.988 | 0.000 | 1,045.988 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 4.894 | 3.757 | 0.833 | 0.550 |
| Parakeet (pandas, dense keys) | 4.969 | 4.566 | 0.615 | 0.514 |
| Parakeet (SeriesGroupBy .agg) | 4.969 | 4.604 | 0.377 | 0.397 |
| Parakeet (pandas, dynamic keys) | 7.964 | 7.082 | 1.784 | 0.787 |
| Parakeet (direct pd.DataFrame) | 26.954 | 7.953 | 1.024 | 0.720 |
| cuDF (GPU) | 9.884 | — | 0.120 | — |
| pandas (eager) | — | 155.199 | — | 0.159 |
| Polars | — | 21.154 | — | 0.041 |
| DuckDB | — | 8.360 | — | 0.012 |
| Numba (parallel) | — | 17.982 | — | 1.956 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 470.300 | 307.242 | 777.541 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 362.037 | 241.409 | 603.446 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 365.006 | 0.827 | 365.833 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 682.585 | 1,080.817 | 1,763.402 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 684.028 | 300.274 | 984.303 | 14 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 434.679 | 0.000 | 434.679 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 505.932 | 0.000 | 505.932 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 389.255 | 0.000 | 389.255 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 774.755 | 0.000 | 774.755 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 705.539 | 0.000 | 705.539 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.102 | 9.851 | 2.207 | 1.893 |
| Parakeet (direct pd.DataFrame) | 36.101 | 11.278 | 1.314 | 1.196 |
| cuDF (GPU) | 7.506 | — | 0.016 | — |
| pandas (eager) | — | 210.140 | — | 0.213 |
| Polars | — | 22.736 | — | 0.026 |
| DuckDB | — | 7.182 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,113.504 | 1,060.127 | 2,173.631 | 6 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 869.081 | 384.509 | 1,253.589 | 21 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,874.123 | 0.000 | 1,874.123 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,176.470 | 0.000 | 1,176.470 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 33.565 | 7.407 | 1.361 | 0.757 |
| Parakeet (direct pd.DataFrame) | 50.184 | 9.575 | 1.031 | 0.750 |
| cuDF (GPU) | 17.892 | — | 0.053 | — |
| pandas (eager) | — | 67.789 | — | 0.072 |
| Polars | — | 23.331 | — | 0.052 |
| DuckDB | — | 7.383 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 809.260 | 446.850 | 1,256.110 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 819.289 | 93.274 | 912.562 | 22 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 738.432 | 0.000 | 738.432 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 729.860 | 0.000 | 729.860 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.463 | 10.142 | 0.305 | 0.180 |
| Parakeet (direct pd.DataFrame) | 22.024 | 10.991 | 0.253 | 0.179 |
| pandas (eager) | — | 42.893 | — | 0.050 |
| Polars | — | 22.027 | — | 0.030 |
| DuckDB | — | 37.400 | — | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 205.002 | 93.406 | 298.408 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 204.339 | 0.380 | 204.719 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 166.520 | 0.000 | 166.520 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 163.681 | 0.000 | 163.681 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.713 | 15.485 | 1.030 | 0.485 |
| Parakeet (direct pd.Series) | 40.409 | 15.802 | 0.584 | 0.484 |
| cuDF (GPU) | 9.662 | — | 0.075 | — |
| pandas (eager) | — | 218.149 | — | 0.214 |
| Polars | — | 98.077 | — | 0.139 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 410.824 | 579.150 | 989.974 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 416.123 | 58.741 | 474.864 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 451.801 | 0.000 | 451.801 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 451.195 | 0.000 | 451.195 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 46.016 | 37.972 | 1.189 | 0.345 |
| Parakeet (direct pd.Series) | 78.832 | 37.971 | 0.614 | 0.336 |
| cuDF (GPU) | 18.831 | — | 4.412 | — |
| pandas (eager) | — | 354.452 | — | 0.353 |
| Polars | — | 71.025 | — | 0.080 |
| Numba (1T) | — | 83.512 | — | 0.271 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 582.675 | 510.350 | 1,093.025 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 334.836 | 83.103 | 417.939 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 275.789 | 0.000 | 275.789 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 266.990 | 0.000 | 266.990 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.413 | 1.672 | 0.359 | 0.212 |
| Parakeet (direct pd.Series Arrow) | 10.608 | 1.851 | 0.249 | 0.212 |
| cuDF (GPU) | 2.402 | — | 0.014 | — |
| pandas (eager, object str) | — | 88.591 | — | 0.093 |
| pandas (eager, pyarrow str) | — | 91.281 | — | 0.099 |
| Polars | — | 103.683 | — | 0.114 |
| PyArrow (compute) | — | 83.758 | — | 0.087 |
| DuckDB | — | 82.544 | — | 0.083 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 229.980 | 123.383 | 353.363 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 231.199 | 0.460 | 231.659 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 207.327 | 0.000 | 207.327 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 206.992 | 0.000 | 206.992 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 40.252 | 41.105 | 1.048 | 0.666 |
| Parakeet (direct pd.Series Float64) | 58.324 | 47.037 | 0.795 | 0.660 |
| cuDF (GPU) | 8.561 | — | 0.020 | — |
| pandas (eager) | — | 324.925 | — | 0.339 |
| Polars | — | 78.192 | — | 0.100 |
| DuckDB | — | 121.901 | — | 0.156 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 591.474 | 392.820 | 984.294 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 591.584 | 105.803 | 697.388 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 613.001 | 0.000 | 613.001 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 604.253 | 0.000 | 604.253 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.894 | 8.677 | 0.339 | 0.229 |
| Parakeet (direct pd.DataFrame) | 24.340 | 9.707 | 0.256 | 0.224 |
| cuDF (GPU) | 11.583 | — | 0.591 | — |
| pandas (eager) | — | 235.158 | — | 0.238 |
| Polars | — | 281.683 | — | 0.295 |
| DuckDB | — | 10.277 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 222.079 | 107.085 | 329.164 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 223.614 | 0.416 | 224.030 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 217.766 | 0.000 | 217.766 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 211.937 | 0.000 | 211.937 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.213 | 0.980 | 0.249 | 0.140 |
| PyTorch (eager) | 0.747 | 32.790 | 0.046 | 0.071 |
| PyTorch (torch.compile) | 0.140 | 0.313 | 3.446 | 2.994 |
| JAX (jit) | 0.243 | 1.828 | 0.274 | 0.040 |
| Python class + NumPy (eager) | — | 88.921 | — | 0.088 |
| Numba (parallel) | — | 5.939 | — | 0.557 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 147.275 | 98.188 | 245.463 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 136.452 | 0.000 | 136.452 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.369 | 2.106 | 0.214 | 0.110 |
| Parakeet (Alphabet LUT) | 0.409 | 1.319 | 0.224 | 0.148 |
| Parakeet (loop) | 0.186 | 0.578 | 0.220 | 0.153 |
| PyTorch (eager) | 0.986 | 47.908 | 0.058 | 0.061 |
| PyTorch (torch.compile) | 0.185 | 9.056 | 0.417 | 0.803 |
| JAX (jit) | 0.193 | 56.495 | 0.164 | 0.064 |
| NumPy (broadcast) | — | 60.504 | — | 0.060 |
| Numba (parallel) | — | 5.988 | — | 0.377 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 123.756 | 87.523 | 211.279 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 140.283 | 80.565 | 220.848 | 0 | 0 |
    | Parakeet (loop) | A100 | 123.556 | 93.776 | 217.332 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 106.696 | 0.000 | 106.696 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 144.337 | 0.000 | 144.337 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 150.873 | 0.000 | 150.873 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.151 | 4.586 | 1.891 | 1.185 |
| Parakeet (native pandas inputs) | 6.420 | 4.880 | 0.008 | 0.005 |
| cuDF (GPU) | 23.635 | — | 0.027 | — |
| pandas (eager) | — | 3.463 | — | 0.005 |
| Polars | — | 8.828 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,046.917 | 810.171 | 1,857.088 | 9 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,176.808 | 0.000 | 1,176.808 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.252 | 0.639 | 0.276 | 0.163 |
| Parakeet (native pandas inputs) | 9.165 | 0.930 | 0.011 | 0.001 |
| cuDF (GPU) | 26.434 | — | 0.026 | — |
| pandas (eager) | — | 11.122 | — | 0.014 |
| Polars | — | 1.468 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 203.599 | 60.326 | 263.925 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 160.237 | 0.000 | 160.237 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.410 | 2.557 | 0.471 | 0.164 |
| Parakeet (native pandas input) | 22.532 | 3.285 | 0.033 | 0.003 |
| cuDF (GPU) | 4.213 | — | 0.006 | — |
| pandas (eager) | — | 65.659 | — | 0.101 |
| Polars | — | 3.761 | — | 0.005 |
| DuckDB | — | 13.300 | — | 0.016 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 215.543 | 249.738 | 465.280 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 158.249 | 0.000 | 158.249 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.596 | 0.673 | 0.561 | 0.419 |
| Parakeet (native categorical input) | 5.277 | 0.886 | 0.021 | 0.001 |
| cuDF (GPU) | 5.577 | — | 0.010 | — |
| pandas (eager) | — | 36.604 | — | 0.040 |
| Polars | — | 0.761 | — | 0.003 |
| DuckDB | — | 24.241 | — | 0.026 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 401.467 | 138.533 | 539.999 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 415.086 | 0.000 | 415.086 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.265 | 0.504 |
| Parakeet (comprehension) | 0.179 | 0.293 |
| Parakeet (par.* combinators) | 0.200 | 0.298 |
| Parakeet (par.map) | 0.230 | 0.293 |
| Parakeet (for loop) | 0.203 | 0.299 |
| Numba (parallel) | 5.999 | 0.714 |
| Faiss (IndexFlatL2) | 0.047 | 0.001 |
| SciPy (cKDTree) | 2.229 | 0.004 |
| scikit-learn (brute) | 2.949 | 0.010 |
| PyKeOps | 0.064 | 5.298 |
| NumPy | 7.103 | 0.009 |
| PyTorch (cdist) | 63.102 | 0.058 |
| torch.compile | 0.110 | 3.945 |
| PyTorch (blocked GEMM) | 62.924 | 0.048 |
| torch.compile (blocked GEMM) | 0.111 | 0.107 |
| JAX jit (blocked GEMM) | 0.291 | 0.073 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 404.530 | 0.000 | 404.530 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 290.979 | 0.000 | 290.979 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 296.025 | 0.000 | 296.025 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 291.250 | 0.000 | 291.250 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 297.801 | 0.000 | 297.801 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.002 | 0.713 |
| Parakeet (par.nn helpers) | 0.974 | 0.628 |
| Parakeet (comprehension) | 0.993 | 0.732 |
| Parakeet (par.* combinators) | 0.966 | 0.697 |
| Parakeet (for loop) | 0.469 | 0.207 |
| Numba (parallel) | 0.234 | 1.141 |
| PyKeOps | 0.177 | 5.301 |
| SciPy (cdist) | 1.297 | 0.004 |
| NumPy | 7.619 | 0.008 |
| PyTorch (cdist) | 68.035 | 0.108 |
| torch.compile | 0.088 | 0.982 |
| PyTorch (blocked GEMM) | 71.030 | 0.060 |
| torch.compile (blocked GEMM) | 20.997 | 0.146 |
| JAX jit (blocked GEMM) | 0.393 | 0.053 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 710.435 | 0.000 | 710.435 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 625.064 | 0.000 | 625.064 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 728.938 | 0.000 | 728.938 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 694.367 | 0.000 | 694.367 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 205.046 | 0.000 | 205.046 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.977 | 0.034 |
| Parakeet (comprehension) | 0.876 | 0.002 |
| Parakeet (par.* combinators) | 0.873 | 0.002 |
| Parakeet (par.map) | 0.871 | 0.001 |
| Parakeet (for loop) | 0.874 | 0.002 |
| Numba (parallel) | 11.538 | 0.007 |
| Faiss (IndexFlatL2) | 0.761 | 0.010 |
| SciPy (cKDTree) | 9.213 | 0.009 |
| scikit-learn (brute) | 112.955 | 0.119 |
| PyKeOps | 2.349 | 5.325 |
| NumPy | 301.469 | 0.302 |
| PyTorch (cdist) | 84.664 | 0.071 |
| torch.compile | 38.997 | 0.889 |
| PyTorch (blocked GEMM) | 296.632 | 0.241 |
| torch.compile (blocked GEMM) | 0.992 | 0.950 |
| JAX jit (blocked GEMM) | 3.096 | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 31.460 | 0.000 | 31.460 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.132 | 0.004 |
| Parakeet (par.nn helpers) | 3.120 | 0.004 |
| Parakeet (comprehension) | 3.130 | 0.004 |
| Parakeet (par.* combinators) | 3.125 | 0.004 |
| Parakeet (for loop) | 3.490 | 0.004 |
| Numba (parallel) | 4.838 | 0.005 |
| PyKeOps | 4.656 | 5.378 |
| SciPy (cdist) | 69.897 | 0.074 |
| NumPy | 323.048 | 0.323 |
| PyTorch (cdist) | 78.054 | 0.137 |
| torch.compile | 45.041 | 1.027 |
| PyTorch (blocked GEMM) | 340.688 | 0.321 |
| torch.compile (blocked GEMM) | 1.233 | 0.993 |
| JAX jit (blocked GEMM) | 3.933 | 0.064 |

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
| Parakeet (NumPy broadcast) | 0.954 | 0.599 |
| Parakeet (par.nn helpers) | 0.984 | 0.888 |
| Parakeet (par.* combinators) | 0.896 | 0.744 |
| Numba (parallel) | 2.022 | 0.919 |
| NumPy | 5.112 | 0.009 |
| PyTorch SDPA | 138.558 | 0.218 |
| torch.compile | 128.541 | 0.273 |
| JAX jit (causal SDPA) | 1.092 | 0.071 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 596.355 | 0.000 | 596.355 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 885.347 | 0.000 | 885.347 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 741.059 | 0.000 | 741.059 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.578 | 0.399 |
| Parakeet (par.nn helpers) | 1.609 | 0.398 |
| Parakeet (par.* combinators) | 1.591 | 0.515 |
| Numba (parallel) | 38.858 | 0.568 |
| NumPy | 2.986 | 0.013 |
| PyTorch (cross_entropy) | 11.995 | 0.041 |
| torch.compile | 0.172 | 1.047 |
| JAX jit (blocked logsumexp) | 1.482 | 0.074 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 395.612 | 0.000 | 395.612 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 395.063 | 0.000 | 395.063 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 511.547 | 0.000 | 511.547 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.175 | 0.256 |
| Parakeet (comprehension) | 0.159 | 0.241 |
| Parakeet (NumPy broadcast) | 0.168 | 0.253 |
| Parakeet (for loop) | 0.175 | 0.242 |
| Numba (parallel) | 0.102 | 1.288 |
| Numba (serial) | 0.308 | 0.293 |
| NumPy | 0.733 | 0.001 |
| PyTorch (scatter_add) | 0.634 | 0.001 |
| torch.compile | 0.639 | 0.877 |
| JAX jit (segment sum) | 0.436 | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 254.375 | 0.000 | 254.375 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 239.204 | 0.000 | 239.204 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 250.792 | 0.000 | 250.792 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 240.341 | 0.000 | 240.341 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.6 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`3aa66f690eed`](https://github.com/iskandr/parakeet/commit/3aa66f690eeda59b6789b561b60e1adfe3ce057b).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.6/benchmarks)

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
| Parakeet (planned) | 0.163 | 0.564 | 0.875 | 0.881 |
| Parakeet (source order) | 0.164 | 0.567 | 0.353 | 0.127 |
| JAX jit (factored) | 0.183 | 1.511 | 0.299 | 0.046 |
| PyTorch (factored) | 0.102 | 0.214 | 0.068 | 0.002 |
| PyTorch (torch.compile) | 0.107 | 0.229 | 2.976 | 3.016 |
| Numba (factored) | — | 0.199 | — | 0.982 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 546.618 | 314.025 | 860.644 | 0 | 0 |
    | Parakeet (source order) | A100 | 346.465 | 0.473 | 346.938 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 770.174 | 0.000 | 770.174 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 123.874 | 0.000 | 123.874 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.111 | 0.080 | 0.645 | 0.269 |
| Parakeet (source order) | 3.448 | 0.182 | 0.505 | 0.116 |
| JAX jit (factored) | 0.101 | 0.196 | 0.152 | 0.036 |
| PyTorch (factored) | 0.068 | 0.058 | 0.028 | 0.001 |
| PyTorch (torch.compile) | 0.069 | 0.092 | 0.528 | 0.827 |
| Numba (parallel) | — | 0.031 | — | 0.596 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 290.295 | 349.654 | 639.948 | 0 | 0 |
    | Parakeet (source order) | A100 | 224.024 | 273.936 | 497.961 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 267.309 | 0.000 | 267.309 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 113.577 | 0.000 | 113.577 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.110 | 0.201 | 1.644 | 1.550 |
| Parakeet (source order) | 5.707 | 2.390 | 0.560 | 0.136 |
| JAX jit (factored) | 0.102 | 0.581 | 0.142 | 0.038 |
| PyTorch (factored) | 0.065 | 0.063 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.069 | 0.031 | 0.406 | 0.686 |
| Numba (parallel) | — | 0.022 | — | 0.785 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,291.638 | 347.177 | 1,638.815 | 0 | 0 |
    | Parakeet (source order) | A100 | 232.440 | 317.698 | 550.138 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,548.251 | 0.000 | 1,548.251 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 132.292 | 0.000 | 132.292 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.564 | 6.336 | 1.317 | 0.366 |
| Parakeet (separate projections) | 1.560 | 6.898 | 1.852 | 0.135 |
| JAX jit (factored) | 1.574 | 18.936 | 7.322 | 0.086 |
| PyTorch (factored) | 1.296 | 11.299 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.330 | 11.945 | 0.651 | 0.719 |
| Numba (factored) | — | 11.478 | — | 0.450 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 376.639 | 801.279 | 1,177.918 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 424.416 | 1,416.091 | 1,840.507 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 354.747 | 0.000 | 354.747 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 123.597 | 0.000 | 123.597 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.200 | Not run on this backend | 0.337 | — |
| Parakeet (NVRTC) | 0.206 | Not run on this backend | 0.115 | — |
| JAX jit | 0.244 | 0.476 | 0.136 | 0.014 |
| PyTorch (eager) | 0.291 | 6.413 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.105 | 0.527 | 0.549 | 0.748 |
| Parakeet (CPU) | Not run on this backend | 0.458 | — | 0.261 |
| Numba (parallel) | — | 2.903 | — | 0.597 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 190.608 | 143.033 | 333.642 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.361 | 96.949 | 112.310 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 258.549 | 0.000 | 258.549 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.995 | 21.415 | 1.009 | 0.635 |
| JAX jit (sorted segment reductions) | 1.245 | 48.079 | 0.384 | 0.286 |
| PyTorch (scatter_reduce + autograd) | 1.673 | 41.901 | 0.136 | 0.056 |
| Numba (parallel) | — | 8.665 | — | 1.641 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 582.029 | 411.495 | 993.524 | 0 | 0 |
    | Parakeet | 32-core CPU | 461.637 | 0.000 | 461.637 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.653 | 4.772 | 0.388 | 0.006 |
| JAX jit (rolling hyperplane JVP) | 4.468 | 53.953 | 0.149 | 0.156 |
| PyTorch (rolling hyperplane JVP) | 238.725 | 188.812 | 0.239 | 0.192 |
| Numba (parallel wavefront JVP) | — | 12.027 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 216.215 | 158.971 | 375.186 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.699 | 3.417 | 0.579 | 0.004 |
| JAX jit (rolling hyperplanes) | 5.681 | 16.902 | 0.166 | 0.134 |
| PyTorch (rolling hyperplanes) | 119.700 | 95.502 | 0.216 | 0.101 |
| Numba (parallel wavefront) | — | 5.998 | — | 1.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 363.112 | 200.005 | 563.117 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.096 | 0.423 | 0.620 | 0.449 |
| Parakeet (Arrow input) | 19.222 | 8.897 | 0.462 | 0.281 |
| cuDF (GPU Categorical) | 4.144 | — | 0.037 | — |
| pandas Categorical | — | 1.432 | — | 0.004 |
| PyArrow (compute) | — | 374.957 | — | 0.391 |
| Polars (Categorical) | — | 7.069 | — | 0.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 456.823 | 126.475 | 583.298 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 301.561 | 125.478 | 427.039 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 339.915 | 0.000 | 339.915 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 266.666 | 0.000 | 266.666 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.133 | 0.509 | 0.208 | 0.108 |
| JAX jit (static dictionary) | 0.159 | 0.613 | 0.080 | 0.045 |
| PyTorch (static dictionary) | 0.085 | 3.377 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.079 | 5.112 | 2.966 | 3.137 |
| Numba (parallel) | — | 0.061 | — | 0.526 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 136.027 | 69.090 | 205.117 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 105.946 | 0.000 | 105.946 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.386 | 3.813 | 0.423 | 0.317 |
| JAX jit (packed gather) | 0.393 | 6.146 | 0.104 | 0.061 |
| PyTorch (packed gather) | 1.636 | 73.435 | 0.090 | 0.075 |
| PyTorch (torch.compile) | 0.281 | 2.326 | 3.154 | 2.922 |
| Numba (parallel) | — | 1.927 | — | 0.670 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 341.945 | 68.702 | 410.647 | 0 | 0 |
    | Parakeet | 32-core CPU | 207.783 | 0.000 | 207.783 | 0 | 0 |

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
| Parakeet | 0.324 | 2.233 | 2.546 | 0.747 |
| PyTorch matmul | 0.056 | 3,267.298 | 0.157 | 3.224 |
| torch.compile | 0.128 | 3,079.688 | 0.129 | 3.209 |
| JAX (jit) | 0.148 | 1.282 | 1.335 | 0.027 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 594.110 | 1,759.705 | 2,353.816 | 0 | 0 |
    | Parakeet | 32-core CPU | 742.492 | 0.000 | 742.492 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.320 | 0.638 | 2.383 | 0.559 |
| PyTorch matmul | 0.096 | 110.641 | 0.001 | 0.111 |
| torch.compile | 0.114 | 110.900 | 0.157 | 0.225 |
| JAX (jit) | 0.158 | 0.625 | 1.184 | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 613.634 | 1,753.573 | 2,367.207 | 0 | 0 |
    | Parakeet | 32-core CPU | 555.976 | 0.000 | 555.976 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.329 | 2.345 | 2.441 | 0.214 |
| PyTorch matmul | 0.050 | 5.985 | 0.131 | 0.013 |
| torch.compile | 0.105 | 2.753 | 0.124 | 0.088 |
| JAX (jit) | 0.169 | 0.983 | 1.272 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 309.673 | 1,984.596 | 2,294.270 | 0 | 0 |
    | Parakeet | 32-core CPU | 210.228 | 0.000 | 210.228 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.335 | 0.537 | 2.345 | 0.405 |
| PyTorch matmul | 0.096 | 0.308 | 0.001 | 0.002 |
| torch.compile | 0.112 | 0.342 | 0.152 | 0.103 |
| JAX (jit) | 0.107 | 0.263 | 1.266 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 335.415 | 2,000.002 | 2,335.417 | 0 | 0 |
    | Parakeet | 32-core CPU | 402.438 | 0.000 | 402.438 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.860 | 3.146 | 0.003 | 0.369 |
| PyTorch eager | 0.525 | 4.523 | 0.001 | 0.003 |
| torch.compile | 0.466 | 1.290 | 1.338 | 1.585 |
| JAX (jit value_and_grad) | 0.259 | 1.903 | 0.210 | 0.067 |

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
| Parakeet (native module) | 6.874 | 15.943 | 10.563 | 5.024 |
| PyTorch eager | 7.039 | 7.314 | 0.008 | 0.008 |
| torch.compile | 2.975 | 3.461 | 5.347 | 3.515 |
| JAX (jit value_and_grad) | 1.227 | 15.389 | 60.272 | 0.617 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 2,409.582 | 2,409.582 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.500 | 2.377 | 2.388 | 0.724 |
| PyTorch eager | 0.249 | 0.668 | 0.083 | 0.005 |
| torch.compile | 0.274 | 0.794 | 4.078 | 3.791 |
| JAX (jit) | 0.374 | 0.780 | 9.023 | 0.035 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,664.143 | 626.513 | 2,290.656 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 619.886 | 0.000 | 619.886 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.671 | 6.465 | 0.825 | 0.629 |
| Parakeet (resident arrays) | 0.283 | 5.953 | 0.255 | 0.366 |
| xarray with CuPy | 0.778 | — | 0.297 | — |
| JAX (jit) | 0.191 | 32.921 | 0.431 | 0.086 |
| PyTorch (eager) | 0.487 | 14.445 | 0.042 | 0.019 |
| PyTorch (torch.compile) | 0.158 | 8.990 | 4.107 | 3.325 |
| xarray with NumPy | — | 72.278 | — | 0.074 |
| Numba (parallel) | — | 2.885 | — | 0.890 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 466.323 | 329.172 | 795.495 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 251.165 | 0.408 | 251.573 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 508.627 | 0.000 | 508.627 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 358.002 | 0.000 | 358.002 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.845 | 2.109 | 0.913 | 0.580 |
| Parakeet (resident arrays) | 0.189 | 0.210 | 0.337 | 0.214 |
| xarray with CuPy | 1.355 | — | 0.160 | — |
| JAX (jit) | 0.098 | 1.279 | 0.270 | 0.040 |
| PyTorch (eager) | 0.148 | 0.742 | 0.076 | 0.004 |
| PyTorch (torch.compile) | 0.059 | 0.861 | 1.219 | 0.884 |
| xarray with NumPy | — | 29.842 | — | 0.044 |
| Numba (parallel) | — | 0.025 | — | 0.585 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 393.856 | 509.153 | 903.010 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 186.111 | 147.710 | 333.821 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 573.126 | 0.000 | 573.126 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 212.118 | 0.000 | 212.118 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.537 | 3.381 | 0.501 | 0.284 |
| CuPy sparse | 1.129 | — | 0.913 | — |
| PyTorch (sparse CSR) | 0.323 | 0.461 | 0.079 | 0.012 |
| JAX (jit segment_sum) | 1.055 | 27.559 | 0.119 | 0.092 |
| SciPy sparse | — | 47.439 | — | 0.047 |
| Numba (parallel) | — | 11.993 | — | 1.156 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 327.983 | 166.741 | 494.724 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 277.543 | 0.000 | 277.543 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.502 | 1.758 | 0.573 | 0.330 |
| CuPy | 2.243 | — | 1.835 | — |
| Parakeet (Arrow batch to result) | 6.574 | 5.038 | 0.010 | 0.006 |
| PyTorch (eager) | 1.160 | 2.691 | 0.117 | 0.006 |
| JAX (jit) | 0.261 | 2.312 | 0.373 | 0.162 |
| NumPy | — | 4.570 | — | 0.008 |
| Numba (parallel) | — | 18.187 | — | 1.415 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 327.681 | 236.274 | 563.955 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 323.542 | 0.000 | 323.542 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.359 | 5.525 | 4.688 | 1.068 |
| CuPy | 1.919 | — | 0.920 | — |
| PyTorch (unique + bincount) | 2.341 | 4.744 | 0.142 | 0.020 |
| JAX (jit sort + segment_sum) | 1.628 | 8.992 | 0.138 | 0.097 |
| NumPy | — | 36.981 | — | 0.043 |
| Numba (parallel) | — | 0.309 | — | 2.268 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 777.449 | 581.161 | 1,358.610 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 929.094 | 0.000 | 929.094 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.301 | 1.307 | 2.198 | 1.028 |
| CuPy | 1.070 | — | 1.737 | — |
| PyTorch (eager) | 0.670 | 17.017 | 0.187 | 0.015 |
| JAX (jit) | 8.697 | 14.696 | 1.798 | 0.625 |
| NumPy | — | 59.796 | — | 0.059 |
| Numba (parallel) | — | 0.361 | — | 1.635 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,122.865 | 1,050.970 | 2,173.835 | 0 | 0 |
    | Parakeet | 32-core CPU | 927.021 | 0.000 | 927.021 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.369 | 1.082 | 0.860 | 0.690 |
| CuPy | 0.545 | — | 1.068 | — |
| PyTorch (autograd) | 1.100 | 1.046 | 0.109 | 0.004 |
| JAX (jit value_and_grad) | 0.143 | 0.482 | 0.252 | 0.071 |
| NumPy | — | 2.935 | — | 0.003 |
| Numba (parallel) | — | 0.048 | — | 1.333 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 448.239 | 405.129 | 853.369 | 0 | 0 |
    | Parakeet | 32-core CPU | 685.997 | 0.000 | 685.997 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.226 | 0.715 | 1.546 | 0.485 |
| CuPy | 0.333 | — | 0.336 | — |
| PyTorch (eager) | 0.249 | 0.543 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.075 | 11.994 | 3.949 | 3.236 |
| JAX (jit) | 0.116 | 0.430 | 0.090 | 0.043 |
| NumPy | — | 1.908 | — | 0.002 |
| Numba (parallel) | — | 0.034 | — | 0.619 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,419.806 | 120.248 | 1,540.053 | 2 | 0 |
    | Parakeet | 32-core CPU | 482.456 | 0.000 | 482.456 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.394 | 1.548 | 0.955 | 0.730 |
| CuPy | 0.968 | — | 0.002 | — |
| PyTorch (autograd) | 1.334 | 1.613 | 0.003 | 0.120 |
| JAX (jit value_and_grad) | 0.152 | 1.015 | 0.169 | 0.078 |
| NumPy | — | 5.454 | — | 0.006 |
| Numba (parallel) | — | 0.069 | — | 1.101 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 603.574 | 343.413 | 946.988 | 5 | 0 |
    | Parakeet | 32-core CPU | 726.497 | 0.000 | 726.497 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.210 | 0.353 | 1.107 | 0.226 |
| CuPy | 0.132 | — | 0.351 | — |
| PyTorch (eager) | 0.106 | 0.217 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.106 | 0.070 | 0.713 | 0.701 |
| JAX (jit) | 0.104 | 0.131 | 0.436 | 0.034 |
| NumPy | — | 1.541 | — | 0.002 |
| Numba (parallel) | — | 23.998 | — | 2.539 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 328.975 | 688.979 | 1,017.954 | 0 | 0 |
    | Parakeet | 32-core CPU | 223.259 | 0.000 | 223.259 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.354 | 0.047 | 0.252 | 0.129 |
| RDKit bulk (CPU) | 0.141 | 0.092 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.303 | 0.301 | 0.034 | 0.001 |
| PyTorch (torch.compile) | 0.058 | 0.073 | 0.803 | 0.933 |
| JAX (jit popcount) | 0.099 | 0.042 | 0.072 | 0.064 |
| Numba (parallel) | — | 5.998 | — | 0.526 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 169.384 | 78.903 | 248.287 | 0 | 0 |
    | Parakeet | 32-core CPU | 127.624 | 0.000 | 127.624 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.980 | 30.429 | 0.050 | 0.032 |
| RDKit parse and bulk (CPU) | 30.263 | 19.678 | 0.030 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.6/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.244 | 2.224 | 0.613 | 0.417 |
| JAX ragged_dot | 1.083 | 35.342 | 7.254 | 0.090 |
| PyTorch (grouped matmul) | 1.925 | 2.689 | 0.032 | 0.017 |
| Numba (parallel) | — | 2.859 | — | 0.803 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 446.172 | 154.251 | 600.423 | 0 | 0 |
    | Parakeet | 32-core CPU | 291.473 | 0.000 | 291.473 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.207 | 0.324 | 0.373 | 0.158 |
| CuPy | 0.590 | — | 0.645 | — |
| PyTorch (eager) | 0.458 | 9.416 | 0.111 | 0.010 |
| PyTorch (torch.compile) | 0.334 | 5.766 | 3.400 | 3.450 |
| JAX (jit) | 0.342 | 5.155 | 0.103 | 0.064 |
| NumPy | — | 18.919 | — | 0.019 |
| Numba (parallel) | — | 0.135 | — | 0.613 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 301.446 | 67.339 | 368.784 | 0 | 0 |
    | Parakeet | 32-core CPU | 154.585 | 0.000 | 154.585 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.198 | 0.213 | 0.223 | 0.124 |
| CuPy | 0.394 | — | 0.212 | — |
| PyTorch (eager) | 0.288 | 5.472 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.319 | 5.440 | 0.293 | 0.709 |
| JAX (jit) | 0.308 | 4.195 | 0.046 | 0.045 |
| NumPy | — | 6.809 | — | 0.008 |
| Numba (parallel) | — | 0.157 | — | 0.345 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 149.572 | 70.289 | 219.861 | 0 | 0 |
    | Parakeet | 32-core CPU | 121.636 | 0.000 | 121.636 | 0 | 0 |

<!-- end measurements -->
