# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.5 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.5) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 9.985 | 110.289 | 1.717 | 0.726 |
| Parakeet (comprehension) | 9.981 | 116.453 | 0.336 | 0.412 |
| Parakeet (par.* combinators) | 10.152 | 127.911 | 0.976 | 0.558 |
| Parakeet (par.map) | 9.983 | 113.485 | 0.334 | 0.542 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.038 | 452.520 | 0.191 | 0.419 |
| torch.compile | 4.887 | 217.885 | 8.798 | 17.044 |
| PyTorch (blocked GEMM) | 14.489 | 5,041.678 | 0.015 | 4.836 |
| torch.compile (broadcast) | 18.598 | — | 4.499 | — |
| JAX jit | 32.764 | — | 4.726 | — |
| JAX jit (blocked GEMM) | 8.638 | 211.812 | 2.240 | 0.405 |
| Faiss (IndexFlatL2) | 4.932 | 51.142 | 0.078 | 0.109 |
| PyKeOps | 16.085 | 331.606 | 0.141 | 7.362 |
| Numba (parallel) | — | 477.388 | — | 1.767 |
| SciPy (cKDTree) | — | 1,121.864 | — | 0.925 |
| scikit-learn (brute) | — | 1,832.027 | — | 1.838 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 407.571 | — | 1.492 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 1,020.996 | 658.499 | 1,679.494 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 319.693 | 1.291 | 320.983 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 313.616 | 647.862 | 961.478 | 0 | 0 |
    | Parakeet (par.map) | A100 | 318.656 | 1.280 | 319.936 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 502.022 | 0.000 | 502.022 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 299.941 | 0.000 | 299.941 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 443.838 | 0.000 | 443.838 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 431.196 | 0.000 | 431.196 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.744 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.638 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.689 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.706 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.383 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.677 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.414 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.735 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.953 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.871 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.641 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.926 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.357 | 93.951 | 1.914 | 0.918 |
| Parakeet (par.nn helpers) | 12.336 | 93.220 | 0.382 | 0.738 |
| Parakeet (comprehension) | 12.330 | 91.186 | 0.963 | 0.936 |
| Parakeet (par.* combinators) | 11.571 | 93.081 | 0.376 | 0.806 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.446 | 438.956 | 0.032 | 0.449 |
| torch.compile | 3.825 | 184.381 | 4.640 | 1.387 |
| PyTorch (blocked GEMM) | 13.169 | 3,319.504 | 0.024 | 3.404 |
| torch.compile (broadcast) | 9.855 | — | 5.275 | — |
| JAX jit | 20.704 | — | 1.824 | — |
| JAX jit (blocked GEMM) | 6.116 | 256.834 | 2.546 | 0.365 |
| PyKeOps | 13.590 | 287.030 | 0.118 | 6.034 |
| Numba (parallel) | — | 322.575 | — | 1.555 |
| SciPy (cdist) | — | 4,719.627 | — | 4.910 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 331.040 | — | 2.324 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 355.879 | 1,541.914 | 1,897.794 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 363.292 | 1.082 | 364.374 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 241.977 | 705.271 | 947.248 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 358.548 | 1.079 | 359.626 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 821.039 | 0.000 | 821.039 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 642.964 | 0.000 | 642.964 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 841.280 | 0.000 | 841.280 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 711.835 | 0.000 | 711.835 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.479 | 105.115 | 4.161 | 0.742 |
| Parakeet (par.nn helpers) | 5.473 | 105.431 | 0.286 | 0.739 |
| Parakeet (par.* combinators) | 5.425 | 108.365 | 4.142 | 0.915 |
| CuPy | 40.346 | — | 1.097 | — |
| PyTorch SDPA | 3.389 | 8,994.034 | 0.016 | 9.935 |
| torch.compile | 3.435 | 8,506.621 | 0.131 | 8.823 |
| JAX jit | 6.616 | — | 2.628 | — |
| JAX jit (causal SDPA) | 6.559 | 609.423 | 0.678 | 0.528 |
| Numba (parallel) | — | 551.887 | — | 2.091 |
| NumPy | — | 3,788.743 | — | 4.142 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 271.261 | 3,879.553 | 4,150.814 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 272.556 | 3.502 | 276.057 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 357.579 | 3,773.753 | 4,131.332 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 630.694 | 0.000 | 630.694 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 630.118 | 0.000 | 630.118 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 782.723 | 0.000 | 782.723 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 5.534 | 2.762 | 0.539 | 0.265 |
| Parakeet (comprehension) | 5.550 | 2.613 | 0.365 | 0.252 |
| Parakeet (NumPy broadcast) | 7.084 | 2.767 | 0.322 | 0.261 |
| Parakeet (for loop) | 7.056 | 2.712 | 0.373 | 0.254 |
| CuPy | 13.668 | — | 1.100 | — |
| PyTorch (scatter_add) | 10.625 | 38.404 | 0.068 | 0.039 |
| torch.compile | 5.379 | 38.769 | 0.809 | 0.970 |
| JAX jit | 6.852 | — | 0.481 | — |
| JAX jit (segment sum) | 8.662 | 45.710 | 0.495 | 0.099 |
| Numba (parallel) | — | 12.749 | — | 1.407 |
| Numba (serial) | — | 22.064 | — | 0.335 |
| NumPy | — | 62.118 | — | 0.063 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 294.329 | 234.008 | 528.337 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 275.003 | 79.643 | 354.646 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 281.091 | 28.999 | 310.091 | 3 | 0 |
    | Parakeet (for loop) | A100 | 273.724 | 87.016 | 360.739 | 1 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 259.403 | 0.000 | 259.403 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 247.222 | 0.000 | 247.222 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 256.472 | 0.000 | 256.472 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 248.854 | 0.000 | 248.854 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 673.440 | 54.868 | 2.407 | 1.010 |
| Parakeet (BFS->DFS) | 672.017 | 53.012 | 2.441 | 1.211 |
| XGBoost (CUDA hist, 1 tree) | 7.780 | — | 0.053 | — |
| CatBoost (CUDA, 1 tree) | 1,215.140 | — | 0.354 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 244.530 | — | 1.028 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 236.802 | — | 1.050 |
| CatBoost (CPU, 1 tree) | — | 148.482 | — | 0.205 |
| scikit-learn (HistGB) | — | 390.331 | — | 0.445 |
| LightGBM (1 tree) | — | 11.120 | — | 0.580 |
| XGBoost (hist, 1 tree) | — | 3.710 | — | 0.385 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 864.647 | 266.656 | 1,131.303 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 997.911 | 357.859 | 1,355.770 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 750.515 | 0.000 | 750.515 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 887.105 | 0.000 | 887.105 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 812.419 | 0.000 | 812.419 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,153.355 | 0.000 | 1,153.355 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 375.447 | 26.356 | 0.438 | 0.029 |
| Parakeet (BFS->DFS) | 373.544 | 27.934 | 0.399 | 0.029 |
| XGBoost (CUDA hist, 1 tree) | 7.791 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,210.067 | — | 0.288 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 124.655 | — | 0.138 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 136.975 | — | 0.139 |
| CatBoost (CPU, 1 tree) | — | 141.912 | — | 0.160 |
| scikit-learn (HistGB) | — | 338.064 | — | 0.389 |
| LightGBM (1 tree) | — | 27.270 | — | 0.138 |
| XGBoost (hist, 1 tree) | — | 3.148 | — | 0.047 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.526 | 186.161 | 2.946 | 0.603 |
| Parakeet (par.nn helpers) | 14.224 | 185.961 | 0.245 | 0.593 |
| Parakeet (par.* combinators) | 12.109 | 186.622 | 0.692 | 0.715 |
| CuPy | 19.278 | — | 0.903 | — |
| PyTorch (cross_entropy) | 6.031 | 211.447 | 0.007 | 0.287 |
| torch.compile | 3.229 | 150.351 | 2.054 | 1.327 |
| JAX jit | 4.373 | — | 2.276 | — |
| JAX jit (blocked logsumexp) | 7.524 | 137.527 | 1.698 | 0.211 |
| Numba (parallel) | — | 808.943 | — | 1.416 |
| NumPy | — | 907.249 | — | 0.902 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,504.369 | 421.705 | 2,926.074 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 225.984 | 0.842 | 226.826 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 267.145 | 408.395 | 675.540 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 409.302 | 0.000 | 409.302 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 405.383 | 0.000 | 405.383 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 526.972 | 0.000 | 526.972 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.493 | 11.920 | 0.525 | 0.028 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.190 | 16.497 | 8.831 | 7.181 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.557 | 17.514 | 6.757 | 7.055 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.433 | Not run on this backend | 10.639 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.589 | Not run on this backend | 7.401 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.220 | 8.909 | 16.972 | 21.039 | 5.9e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.261 | — | 6.077 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 4.530 | — | 10.404 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.351 | 14.399 | 58.398 | 0.546 | 9.8e-08 | 9.9e-08 | — |
| JAX jit TF32 | 1.843 | — | 18.379 | — | 7.2e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,241.643 | 3,259.590 | 8,501.233 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,619.351 | 1,964.570 | 6,583.920 | 20 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,285.241 | 8,166.423 | 10,451.664 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,557.333 | 4,675.315 | 7,232.647 | 50 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 7,136.260 | 0.000 | 7,136.260 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,006.528 | 0.000 | 7,006.528 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.910 | 76.343 | 0.036 | 0.101 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.746 | 92.956 | 9.238 | 10.234 | 1.6e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 13.421 | 96.315 | 7.790 | 10.962 | 1.5e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 5.796 | Not run on this backend | 8.288 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 6.173 | Not run on this backend | 5.699 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 10.673 | 50.263 | 12.793 | 7.759 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.211 | — | 9.930 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.394 | — | 10.406 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.495 | 119.807 | 86.307 | 0.838 | 1.8e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.701 | — | 27.136 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,117.815 | 2,784.494 | 8,902.309 | 38 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,503.424 | 986.438 | 7,489.862 | 48 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,751.517 | 4,229.820 | 7,981.336 | 103 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,686.429 | 1,727.541 | 5,413.971 | 128 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,098.856 | 0.000 | 10,098.856 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 10,809.794 | 0.000 | 10,809.794 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.136 | 372.151 | 0.069 | 0.557 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 45.855 | 392.647 | 8.655 | 13.820 | 1.7e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 46.143 | 404.273 | 8.560 | 15.429 | 1.7e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 15.997 | Not run on this backend | 5.462 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 18.908 | Not run on this backend | 5.363 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.487 | 262.508 | 17.509 | 10.472 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.820 | — | 15.563 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.184 | — | 12.301 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.635 | 513.854 | 81.437 | 1.427 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.506 | — | 28.612 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,672.353 | 375.747 | 8,048.100 | 50 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,647.825 | 446.818 | 8,094.643 | 51 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,741.083 | 253.533 | 4,994.615 | 135 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,677.276 | 265.698 | 4,942.974 | 136 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,363.146 | 0.000 | 13,363.146 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 14,942.768 | 0.000 | 14,942.768 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.5/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.112 | 462.932 | 0.661 | 2.507 |
| Parakeet (2D comprehension) | 5.235 | 381.462 | 0.424 | 0.813 |
| PyTorch (CUDA eager) | 98.857 | — | 0.149 | — |
| PyTorch (CUDA torch.compile) | 28.431 | — | 3.760 | — |
| JAX (CUDA jit) | 13.246 | — | 11.762 | — |
| Numba (parallel) | — | 302.155 | — | 1.179 |
| PyTorch (shifted stencil) | — | 4,502.407 | — | 4.566 |
| PyTorch (torch.compile) | — | 1,477.709 | — | 16.102 |
| JAX (jit shifted stencil) | — | 1,039.313 | — | 1.382 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 465.000 | 172.804 | 637.804 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 251.856 | 164.276 | 416.132 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 2,042.588 | 0.000 | 2,042.588 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 360.590 | 0.000 | 360.590 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.657 | 133.326 | 2.727 | 0.995 |
| Parakeet (online parfor, O(N) mem) | 424.000 | 222.224 | 1.312 | 1.022 |
| PyTorch (CUDA eager) | 15.715 | — | 0.228 | — |
| PyTorch (CUDA torch.compile) | 3.316 | — | 0.677 | — |
| JAX (CUDA jit) | 5.160 | — | 0.420 | — |
| Numba (parallel online) | — | 312.943 | — | 1.652 |
| PyTorch (cdist + logsumexp) | — | 153.528 | — | 0.159 |
| PyTorch (torch.compile) | — | 64.044 | — | 1.150 |
| JAX (jit + logsumexp) | — | 124.154 | — | 0.250 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,567.235 | 1,142.341 | 2,709.576 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 611.894 | 208.748 | 820.642 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 856.940 | 0.000 | 856.940 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 803.261 | 0.000 | 803.261 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.209 | 66.132 | 0.292 | 0.258 |
| Parakeet (NumPy vectorized) | 6.712 | 76.981 | 0.500 | 0.380 |
| PyTorch (CUDA eager) | 454.925 | — | 0.469 | — |
| PyTorch (CUDA torch.compile) | 20.147 | — | 1.230 | — |
| JAX (CUDA jit) | 12.851 | — | 0.237 | — |
| Numba (parallel) | — | 370.848 | — | 0.812 |
| PyTorch (vectorized RK4) | — | 4,059.828 | — | 4.340 |
| PyTorch (torch.compile) | — | 63.181 | — | 1.576 |
| JAX (jit + fori_loop) | — | 1,010.276 | — | 1.086 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 186.471 | 97.249 | 283.719 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 327.501 | 160.789 | 488.290 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 180.541 | 0.000 | 180.541 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 299.802 | 0.000 | 299.802 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 8.336 | 62.324 | 0.789 | 0.413 |
| Parakeet (par.value_and_grad) | 31.153 | 64.533 | 0.731 | 0.878 |
| Parakeet (closed-form grad) | 27.852 | 63.599 | 0.561 | 0.450 |
| PyTorch (CUDA autograd) | 36.616 | — | 0.106 | — |
| PyTorch (CUDA torch.compile) | 13.085 | — | 3.310 | — |
| JAX (CUDA jit + value_and_grad) | 8.543 | — | 1.015 | — |
| NumPy (vectorized GD) | — | 197.878 | — | 0.198 |
| Numba (parallel) | — | 37.183 | — | 1.072 |
| PyTorch (autograd GD) | — | 81.063 | — | 0.085 |
| PyTorch (torch.compile) | — | 50.243 | — | 1.544 |
| JAX (jit + value_and_grad) | — | 478.973 | — | 0.595 |
| scikit-learn (L-BFGS solver) | — | 150.001 | — | 0.125 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 397.530 | 368.906 | 766.436 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 398.168 | 294.012 | 692.180 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 340.298 | 185.490 | 525.788 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 348.245 | 0.000 | 348.245 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 810.576 | 0.000 | 810.576 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 383.837 | 0.000 | 383.837 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.947 | 8.567 | 0.360 | 1.003 |
| Parakeet (comprehension) | 4.233 | 9.442 | 0.338 | 0.281 |
| JAX (sorted segment sum) | 7.876 | — | 0.203 | — |
| CuPy (CSR SpMV) | 6.567 | — | 9.627 | — |
| PyTorch (CUDA sparse CSR mm) | 3.233 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 8.665 | — | 0.231 |
| SciPy (scipy.sparse CSR) | — | 53.894 | — | 0.057 |
| Numba (parallel) | — | 6.016 | — | 1.206 |
| PyTorch (sparse CSR mm) | — | 10.689 | — | 0.480 |
| JAX (jit segment_sum) | — | 82.652 | — | 0.147 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 251.902 | 95.099 | 347.000 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 251.978 | 72.802 | 324.780 | 2 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 617.683 | 0.000 | 617.683 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 269.484 | 0.000 | 269.484 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 220.124 | 0.000 | 220.124 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.638 | 1.939 | 0.607 | 0.187 |
| JAX (batched anti-diagonals) | 4.658 | 105.296 | 0.133 | 0.183 |
| PyTorch (CUDA anti-diagonals) | 78.852 | — | 0.103 | — |
| PyTorch (CUDA torch.compile) | 10.013 | — | 1.802 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.605 | — | 0.228 |
| Numba (parallel) | — | 1.873 | — | 1.010 |
| NumPy (anti-diagonal batched) | — | 535.204 | — | 0.540 |
| PyTorch (anti-diagonal batched) | — | 146.690 | — | 0.152 |
| PyTorch (torch.compile) | — | 18.660 | — | 2.598 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 317.719 | 283.524 | 601.243 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 182.788 | 0.000 | 182.788 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 173.198 | 0.000 | 173.198 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.185 | 0.896 | 0.780 | 0.257 |
| JAX (jit + lax.scan) | 3.605 | 33.850 | 0.316 | 0.120 |
| PyTorch (CUDA batched vectorized) | 15.169 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.145 | — | 1.296 | — |
| NumPy (batched vectorized) | — | 469.324 | — | 0.491 |
| Numba (parallel) | — | 1.586 | — | 1.083 |
| PyTorch (batched vectorized) | — | 47.190 | — | 0.046 |
| PyTorch (torch.compile) | — | 21.568 | — | 0.832 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 364.906 | 408.348 | 773.254 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 253.100 | 0.000 | 253.100 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.940 | 43.366 | 1.393 | 1.065 |
| Parakeet (comprehension) | 0.931 | 44.056 | 0.278 | 0.161 |
| Parakeet (par.map) | 0.933 | 43.631 | 0.275 | 0.164 |
| PyTorch (eager) | 7.549 | 689.998 | 0.078 | 0.752 |
| PyTorch (torch.compile) | 1.004 | 31.336 | 3.533 | 3.121 |
| JAX (jit) | 1.139 | 47.952 | 0.215 | 0.122 |
| Parakeet (loop, 1T) | Not run on this backend | 44.867 | — | 0.162 |
| NumPy (broadcast) | — | 1,773.040 | — | 1.831 |
| Numba (parallel) | — | 48.697 | — | 0.819 |
| Numba (1T) | — | 913.929 | — | 1.120 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,267.561 | 112.994 | 1,380.555 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 168.894 | 104.187 | 273.081 | 0 | 0 |
    | Parakeet (par.map) | A100 | 165.750 | 104.501 | 270.251 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 908.888 | 0.000 | 908.888 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 124.210 | 0.000 | 124.210 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 127.955 | 0.000 | 127.955 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 126.429 | 0.000 | 126.429 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.247 | 55.185 | 0.243 | 0.057 |
| Parakeet (comprehension) | 1.383 | 55.596 | 0.274 | 0.179 |
| PyTorch (eager) | 345.125 | 15,828.833 | 0.379 | 16.147 |
| PyTorch (torch.compile) | 58.914 | 4,321.654 | 0.745 | 5.006 |
| JAX (jit) | 61.729 | 1,838.723 | 0.165 | 1.888 |
| Parakeet (loop, 1T) | Not run on this backend | 1,697.927 | — | 1.829 |
| NumPy (vectorized) | — | 28,978.833 | — | 29.089 |
| Numba (parallel) | — | 130.066 | — | 0.856 |
| Numba (1T) | — | 1,662.259 | — | 1.826 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 149.690 | 88.307 | 237.996 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 180.992 | 88.258 | 269.250 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 120.265 | 0.000 | 120.265 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 95.427 | 0.000 | 95.427 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.366 | 2.867 | 0.448 | 0.003 |
| Parakeet (NumPy) | 0.380 | 6.403 | 0.421 | 0.165 |
| Parakeet (comprehension) | 0.425 | 6.369 | 0.513 | 0.176 |
| PyTorch (eager) | 16.930 | 2,644.326 | 0.031 | 2.804 |
| PyTorch (torch.compile) | 2.064 | 43.581 | 7.232 | 3.760 |
| JAX (jit) | 2.097 | 4,066.195 | 0.212 | 4.125 |
| Parakeet (loop, 1T) | Not run on this backend | 160.841 | — | 0.373 |
| NumPy (broadcast) | — | 7,507.179 | — | 7.531 |
| Numba (parallel) | — | 16.593 | — | 0.428 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 223.657 | 220.097 | 443.755 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 203.457 | 213.236 | 416.694 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 312.023 | 196.588 | 508.611 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 156.788 | 0.000 | 156.788 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 167.789 | 0.000 | 167.789 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 211.370 | 0.000 | 211.370 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.960 | 18.193 | 0.409 | 0.245 |
| Parakeet (par.parfor) | 2.112 | 18.283 | 0.359 | 0.230 |
| Parakeet (comprehension) | 2.163 | 17.749 | 0.371 | 0.235 |
| PyTorch (eager) | 8.255 | 271.923 | 0.008 | 0.275 |
| PyTorch (torch.compile) | 1.627 | 3.847 | 0.691 | 0.758 |
| JAX (jit) | 8.746 | 455.351 | 0.101 | 0.487 |
| Parakeet (loop, 1T) | Not run on this backend | 75.113 | — | 0.278 |
| NumPy (slicing) | — | 502.133 | — | 0.540 |
| Numba (parallel) | — | 6.985 | — | 0.430 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 206.390 | 195.994 | 402.384 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 196.567 | 156.927 | 353.494 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 202.948 | 162.334 | 365.283 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 224.111 | 0.000 | 224.111 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 209.795 | 0.000 | 209.795 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 215.338 | 0.000 | 215.338 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 201.005 | 0.000 | 201.005 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.166 | 18.116 | 0.360 | 0.010 |
| Parakeet (SciPy lfilter) | 66.928 | 19.262 | 0.374 | 0.155 |
| PyTorch (parallel scan) | 2.102 | 49.227 | 0.079 | 0.042 |
| PyTorch (torch.compile) | 1.497 | 21.506 | 1.510 | 1.479 |
| JAX (associative_scan) | 3.845 | 96.624 | 2.013 | 0.618 |
| Parakeet (1T) | Not run on this backend | 173.551 | — | 0.284 |
| SciPy (lfilter) | — | 220.657 | — | 0.223 |
| Numba (1T) | — | 155.987 | — | 0.264 |
| Numba (parallel) | — | 105.262 | — | 1.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 153.074 | 201.806 | 354.880 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 192.035 | 98.180 | 290.215 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 143.439 | 0.000 | 143.439 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 115.679 | 0.000 | 115.679 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 22.549 | 46.174 | 1.080 | 0.481 |
| Parakeet (comprehension) | 17.699 | 41.589 | 0.913 | 0.482 |
| PyTorch (cdist + scatter) | 4.229 | 211.226 | 0.028 | 0.210 |
| PyTorch (torch.compile) | 2.071 | 148.986 | 1.894 | 1.719 |
| JAX (jit) | 4.964 | 51.987 | 0.619 | 0.101 |
| Parakeet (loop, 1T) | Not run on this backend | 390.396 | — | 0.643 |
| NumPy (matmul + add.at) | — | 682.346 | — | 0.691 |
| Numba (parallel) | — | 52.139 | — | 2.277 |
| scikit-learn (KMeans, 1 iter) | — | 169.548 | — | 0.188 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 453.189 | 598.306 | 1,051.495 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 442.323 | 447.873 | 890.196 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 436.057 | 0.000 | 436.057 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 439.064 | 0.000 | 439.064 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 249.554 | 0.000 | 249.554 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.5/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.652 | 0.487 | 0.548 | 0.287 |
| Parakeet (Biotite sequences to score) | 14.041 | 2.596 | 0.761 | 0.400 |
| CuPy RawKernel (Gotoh affine DP) | 6.335 | — | 0.105 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.968 | — | 0.592 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.100 | — | 0.728 |
| Biopython (C PairwiseAligner) | — | 13.223 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.489 | — | 0.023 |
| parasail (C SIMD) | — | 9.711 | — | 0.010 |
| Numba (parallel) | — | 0.336 | — | 1.190 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 349.920 | 183.851 | 533.772 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 507.685 | 232.099 | 739.784 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 285.068 | 0.000 | 285.068 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 589.651 | 0.000 | 589.651 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 708.816 | 0.000 | 708.816 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 395.434 | 0.000 | 395.434 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.577 | 0.331 | 0.766 | 0.457 |
| Parakeet (list[str] to result) | 2.236 | 0.790 | 0.643 | 0.220 |
| Parakeet (pandas Arrow strings to result) | 2.184 | 0.766 | 0.371 | 0.221 |
| CuPy RawKernel (Myers 64-bit) | 0.258 | — | 0.157 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.695 | — | 0.177 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.370 | — | 0.180 |
| edlib (C++ Myers) | — | 6.270 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.778 | — | 0.005 |
| Numba (parallel) | — | 0.278 | — | 1.686 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 562.529 | 190.964 | 753.493 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 375.373 | 259.147 | 634.520 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 361.632 | 1.024 | 362.656 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 351.337 | 0.000 | 351.337 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 170.225 | 0.000 | 170.225 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 175.298 | 0.000 | 175.298 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 217.630 | 0.000 | 217.630 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 218.368 | 0.000 | 218.368 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.211 | 1.535 | 1.081 | 0.913 |
| PyTorch (float32) | 0.889 | 8.179 | 0.135 | 0.010 |
| PyTorch (torch.compile float32) | 0.829 | 3.161 | 3.080 | 3.051 |
| JAX (jit float32) | 0.401 | 11.408 | 1.602 | 0.076 |
| Parakeet (tiled, 1T) | Not run on this backend | 33.068 | — | 0.321 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.530 | — | 0.175 |
| RDKit (C++ BulkTanimoto) | — | 294.713 | — | 0.290 |
| Numba (parallel) | — | 6.143 | — | 0.715 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 373.507 | 701.852 | 1,075.360 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 908.999 | 0.000 | 908.999 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 286.295 | 0.000 | 286.295 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 115.390 | 0.000 | 115.390 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.647 | 0.483 | 4.958 | 2.398 |
| Parakeet (comprehension) | 0.669 | 0.554 | 5.065 | 2.255 |
| Parakeet (Biotite atoms to result) | 2.329 | 1.330 | 5.389 | 2.379 |
| PyTorch (batched SVD) | 2.376 | 8.207 | 0.886 | 0.074 |
| JAX (jit batched SVD) | 1.409 | 3.762 | 0.872 | 0.139 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.341 | — | 1.655 |
| NumPy (batched SVD) | — | 26.973 | — | 0.028 |
| Biotite (batched f32) | — | 25.393 | — | 0.026 |
| Numba (parallel) | — | 0.545 | — | 3.456 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,711.417 | 3,226.466 | 4,937.883 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,788.891 | 3,255.647 | 5,044.538 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,111.995 | 3,249.506 | 5,361.501 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,396.346 | 0.000 | 2,396.346 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,252.857 | 0.000 | 2,252.857 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,640.328 | 0.000 | 1,640.328 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,373.749 | 0.000 | 2,373.749 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.477 | 5.209 | 0.313 | 0.223 |
| PyTorch (scatter_add) | 0.286 | 20.655 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.417 | 29.582 | 0.069 | 0.069 |
| Parakeet (scatter, 1T) | Not run on this backend | 40.453 | — | 0.178 |
| Parakeet (naive loop, 1T) | Not run on this backend | 25.938 | — | 0.161 |
| NumPy (6× bincount) | — | 52.974 | — | 0.058 |
| Numba (1T) | — | 21.147 | — | 0.231 |
| Numba (parallel) | — | 13.973 | — | 1.852 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 234.525 | 72.707 | 307.232 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 213.467 | 0.000 | 213.467 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 134.792 | 0.000 | 134.792 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 132.254 | 0.000 | 132.254 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.137 | 0.705 | 0.532 | 0.282 |
| Parakeet (par.parfor) | 0.152 | 0.498 | 0.393 | 0.214 |
| Parakeet (NumPy) | 0.334 | 1.196 | 1.659 | 0.872 |
| Parakeet (Biotite atoms to result) | 2.716 | 1.744 | 2.331 | 1.666 |
| PyTorch (vectorized) | 0.473 | 225.985 | 0.006 | 0.238 |
| PyTorch (torch.compile) | 0.124 | 0.414 | 1.900 | 1.644 |
| JAX (jit) | 0.199 | 2.908 | 0.415 | 0.094 |
| Parakeet (loop, 1T) | Not run on this backend | 11.252 | — | 0.211 |
| NumPy (broadcast) | — | 42.812 | — | 0.051 |
| Biotite (dihedral) | — | 42.607 | — | 0.043 |
| Numba (parallel) | — | 0.367 | — | 0.812 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 363.914 | 161.940 | 525.854 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 256.782 | 130.164 | 386.946 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,111.690 | 533.790 | 1,645.480 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,601.731 | 710.368 | 2,312.099 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 211.771 | 0.000 | 211.771 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 279.035 | 0.000 | 279.035 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 869.191 | 0.000 | 869.191 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 198.611 | 0.000 | 198.611 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,661.347 | 0.000 | 1,661.347 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.955 | 1.075 | 0.592 | 0.227 |
| Parakeet (filter_pairs) | 1.917 | 2.106 | 0.613 | 0.218 |
| Parakeet (Biotite atoms to result) | 4.127 | 2.425 | 0.512 | 0.281 |
| PyTorch (cdist + nonzero) | 1.085 | 107.999 | 0.044 | 0.100 |
| JAX (jit pairwise + nonzero) | 6.852 | 234.900 | 1.210 | 0.584 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.754 | — | 0.986 |
| Parakeet (loop, 1T) | Not run on this backend | 18.376 | — | 0.213 |
| SciPy (cKDTree.query_pairs) | — | 5.410 | — | 0.006 |
| Biotite (CellList) | — | 7.522 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.337 | — | 1.023 |
| SciPy (cdist full matrix) | — | 110.446 | — | 0.113 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 272.538 | 313.185 | 585.723 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 322.903 | 283.682 | 606.585 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 312.381 | 189.109 | 501.490 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 983.930 | 0.000 | 983.930 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 224.555 | 0.000 | 224.555 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 214.419 | 0.000 | 214.419 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 193.537 | 0.000 | 193.537 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 275.849 | 0.000 | 275.849 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 13.942 | 6.358 | 0.765 | 0.584 |
| Parakeet (FASTQ text pairs to result) | 22.134 | 11.611 | 0.728 | 0.620 |
| CuPy RawKernel (rolling 21-mer) | 0.679 | — | 1.209 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 7.395 | — | 0.664 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 65.109 | — | 0.595 |
| Numba (parallel rolling) | — | 92.387 | — | 2.854 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 503.801 | 238.522 | 742.323 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 515.420 | 181.780 | 697.200 | 4 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 573.266 | 0.000 | 573.266 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 653.507 | 0.000 | 653.507 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 521.809 | 0.000 | 521.809 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 593.096 | 0.000 | 593.096 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.434 | 0.660 | 1.464 | 0.498 |
| Parakeet (list[str] to result) | 8.271 | 1.724 | 0.304 | 0.138 |
| CuPy RawKernel (unitig scoring) | 3.290 | — | 0.223 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.241 | — | 0.419 |
| Numba (same unitig scoring, parallel) | — | 0.606 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 1,072.830 | 370.801 | 1,443.631 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 183.661 | 108.288 | 291.949 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 493.528 | 0.000 | 493.528 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 404.526 | 0.000 | 404.526 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 133.193 | 0.000 | 133.193 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 10.753 | 6.283 | 1.096 | 0.851 |
| Parakeet (list[str] to abundance) | 29.345 | 19.965 | 1.100 | 0.945 |
| CuPy RawKernel (rolling EC + EM) | 4.849 | — | 1.135 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 70.877 | — | 0.609 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 83.984 | — | 0.776 |
| Numba (parallel EC + EM) | — | 10.047 | — | 3.935 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 835.477 | 232.214 | 1,067.691 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 839.838 | 207.923 | 1,047.761 | 11 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 840.835 | 0.000 | 840.835 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 532.256 | 0.000 | 532.256 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 691.012 | 0.000 | 691.012 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 916.143 | 0.000 | 916.143 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.241 | 1.720 | 2.762 | 1.029 |
| CuPy RawKernel (partition + assemble + translate) | 9.921 | — | 0.424 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 2.128 | — | 1.480 |
| Parakeet (1T) | Not run on this backend | 23.387 | — | 0.026 |
| Numba (parallel, 32T) | — | 41.992 | — | 9.732 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,879.220 | — | 1.897 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,693.078 | 663.921 | 2,356.999 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,365.639 | 0.000 | 1,365.639 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,022.753 | 0.000 | 1,022.753 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 5.790 | 4.002 | 0.684 | 0.540 |
| Parakeet (pandas, dense keys) | 5.785 | 5.019 | 0.560 | 0.496 |
| Parakeet (SeriesGroupBy .agg) | 5.796 | 4.749 | 0.371 | 0.388 |
| Parakeet (pandas, dynamic keys) | 10.971 | 7.275 | 1.244 | 0.765 |
| Parakeet (direct pd.DataFrame) | 29.678 | 7.704 | 0.789 | 0.710 |
| cuDF (GPU) | 11.547 | — | 0.120 | — |
| pandas (eager) | — | 158.691 | — | 0.171 |
| Polars | — | 22.236 | — | 0.040 |
| DuckDB | — | 7.078 | — | 0.012 |
| Numba (parallel) | — | 18.985 | — | 2.132 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 464.862 | 200.236 | 665.098 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 357.669 | 190.782 | 548.450 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 358.133 | 0.916 | 359.049 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 674.436 | 546.653 | 1,221.089 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 680.367 | 67.142 | 747.509 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 428.373 | 0.000 | 428.373 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 487.717 | 0.000 | 487.717 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 379.718 | 0.000 | 379.718 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 752.803 | 0.000 | 752.803 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 698.269 | 0.000 | 698.269 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.114 | 10.169 | 1.716 | 1.921 |
| Parakeet (direct pd.DataFrame) | 36.453 | 11.355 | 1.028 | 1.197 |
| cuDF (GPU) | 7.471 | — | 0.013 | — |
| pandas (eager) | — | 214.726 | — | 0.218 |
| Polars | — | 22.252 | — | 0.031 |
| DuckDB | — | 7.689 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,097.703 | 586.393 | 1,684.096 | 10 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 857.859 | 112.086 | 969.944 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,902.222 | 0.000 | 1,902.222 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,178.036 | 0.000 | 1,178.036 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 33.339 | 7.289 | 1.123 | 0.760 |
| Parakeet (direct pd.DataFrame) | 50.142 | 9.650 | 0.926 | 0.762 |
| cuDF (GPU) | 17.462 | — | 0.053 | — |
| pandas (eager) | — | 68.853 | — | 0.079 |
| Polars | — | 23.415 | — | 0.053 |
| DuckDB | — | 6.990 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 801.908 | 215.894 | 1,017.802 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 802.283 | 2.537 | 804.820 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 741.762 | 0.000 | 741.762 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 741.832 | 0.000 | 741.832 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.463 | 10.202 | 0.302 | 0.183 |
| Parakeet (direct pd.DataFrame) | 22.174 | 11.331 | 0.255 | 0.179 |
| pandas (eager) | — | 43.531 | — | 0.050 |
| Polars | — | 22.186 | — | 0.030 |
| DuckDB | — | 37.160 | — | 0.057 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 202.950 | 93.215 | 296.166 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 206.380 | 0.376 | 206.757 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 167.186 | 0.000 | 167.186 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 165.424 | 0.000 | 165.424 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.664 | 15.390 | 1.031 | 0.497 |
| Parakeet (direct pd.Series) | 40.389 | 16.315 | 0.583 | 0.489 |
| cuDF (GPU) | 10.177 | — | 0.075 | — |
| pandas (eager) | — | 218.037 | — | 0.226 |
| Polars | — | 97.624 | — | 0.140 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 409.307 | 580.463 | 989.770 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 413.920 | 59.252 | 473.173 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 459.980 | 0.000 | 459.980 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 455.533 | 0.000 | 455.533 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 45.882 | 37.606 | 1.149 | 0.346 |
| Parakeet (direct pd.Series) | 78.424 | 37.867 | 0.614 | 0.343 |
| cuDF (GPU) | 18.783 | — | 4.397 | — |
| pandas (eager) | — | 354.262 | — | 0.352 |
| Polars | — | 69.848 | — | 0.079 |
| Numba (1T) | — | 83.297 | — | 0.275 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 546.975 | 506.255 | 1,053.230 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 334.531 | 82.796 | 417.327 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 271.929 | 0.000 | 271.929 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 273.414 | 0.000 | 273.414 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.541 | 2.120 | 0.366 | 0.212 |
| Parakeet (direct pd.Series Arrow) | 10.534 | 2.230 | 0.256 | 0.211 |
| cuDF (GPU) | 2.384 | — | 0.008 | — |
| pandas (eager, object str) | — | 88.889 | — | 0.094 |
| pandas (eager, pyarrow str) | — | 92.635 | — | 0.105 |
| Polars | — | 104.862 | — | 0.114 |
| PyArrow (compute) | — | 84.614 | — | 0.087 |
| DuckDB | — | 83.111 | — | 0.087 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 232.194 | 127.995 | 360.189 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 238.376 | 0.450 | 238.825 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 207.947 | 0.000 | 207.947 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 206.269 | 0.000 | 206.269 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 40.956 | 47.690 | 1.016 | 0.686 |
| Parakeet (direct pd.Series Float64) | 57.516 | 55.231 | 0.757 | 0.666 |
| cuDF (GPU) | 8.661 | — | 0.020 | — |
| pandas (eager) | — | 333.810 | — | 0.344 |
| Polars | — | 76.616 | — | 0.093 |
| DuckDB | — | 132.638 | — | 0.179 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 616.536 | 335.029 | 951.565 | 2 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 611.391 | 56.438 | 667.829 | 10 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 628.535 | 0.000 | 628.535 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 605.212 | 0.000 | 605.212 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.886 | 9.365 | 0.339 | 0.231 |
| Parakeet (direct pd.DataFrame) | 24.221 | 9.911 | 0.255 | 0.229 |
| cuDF (GPU) | 11.984 | — | 0.586 | — |
| pandas (eager) | — | 234.956 | — | 0.238 |
| Polars | — | 281.646 | — | 0.291 |
| DuckDB | — | 10.875 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 223.265 | 106.609 | 329.874 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 222.643 | 0.383 | 223.026 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 218.593 | 0.000 | 218.593 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 217.214 | 0.000 | 217.214 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.156 | 0.807 | 0.227 | 0.146 |
| PyTorch (eager) | 0.753 | 33.993 | 0.048 | 0.055 |
| PyTorch (torch.compile) | 0.141 | 8.976 | 3.480 | 3.054 |
| JAX (jit) | 0.245 | 1.583 | 0.287 | 0.038 |
| Python class + NumPy (eager) | — | 92.573 | — | 0.092 |
| Numba (parallel) | — | 5.969 | — | 0.585 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 151.280 | 71.479 | 222.759 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 138.607 | 0.000 | 138.607 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 4.197 | 9.437 | 0.200 | 0.125 |
| Parakeet (Alphabet LUT) | 4.432 | 2.175 | 0.194 | 0.117 |
| Parakeet (loop) | 2.169 | 0.741 | 0.200 | 0.154 |
| PyTorch (eager) | 0.986 | 53.132 | 0.059 | 0.053 |
| PyTorch (torch.compile) | 0.181 | 10.189 | 0.434 | 0.822 |
| JAX (jit) | 0.196 | 55.463 | 0.179 | 0.070 |
| NumPy (broadcast) | — | 57.763 | — | 0.058 |
| Numba (parallel) | — | 0.183 | — | 0.358 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 130.608 | 62.663 | 193.271 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 128.955 | 57.453 | 186.408 | 0 | 0 |
    | Parakeet (loop) | A100 | 127.346 | 67.942 | 195.287 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 115.062 | 0.000 | 115.062 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 113.888 | 0.000 | 113.888 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 151.961 | 0.000 | 151.961 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.076 | 4.592 | 1.482 | 1.183 |
| Parakeet (native pandas inputs) | 6.313 | 4.932 | 0.008 | 0.005 |
| cuDF (GPU) | 24.223 | — | 0.026 | — |
| pandas (eager) | — | 3.339 | — | 0.008 |
| Polars | — | 8.840 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,032.403 | 418.523 | 1,450.927 | 13 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,175.385 | 0.000 | 1,175.385 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.177 | 0.651 | 0.274 | 0.168 |
| Parakeet (native pandas inputs) | 9.168 | 0.898 | 0.011 | 0.001 |
| cuDF (GPU) | 26.171 | — | 0.026 | — |
| pandas (eager) | — | 11.136 | — | 0.014 |
| Polars | — | 1.553 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 202.695 | 59.261 | 261.957 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 164.881 | 0.000 | 164.881 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.874 | 2.840 | 0.324 | 0.167 |
| Parakeet (native pandas input) | 23.732 | 3.782 | 0.026 | 0.003 |
| cuDF (GPU) | 4.196 | — | 0.006 | — |
| pandas (eager) | — | 64.820 | — | 0.101 |
| Polars | — | 3.721 | — | 0.006 |
| DuckDB | — | 13.373 | — | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 213.461 | 102.958 | 316.419 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 161.252 | 0.000 | 161.252 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.576 | 0.722 | 0.531 | 0.404 |
| Parakeet (native categorical input) | 5.301 | 0.979 | 0.021 | 0.002 |
| cuDF (GPU) | 5.505 | — | 0.010 | — |
| pandas (eager) | — | 37.061 | — | 0.042 |
| Polars | — | 0.988 | — | 0.002 |
| DuckDB | — | 25.727 | — | 0.026 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 393.530 | 115.624 | 509.153 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 399.536 | 0.000 | 399.536 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.268 | 0.505 |
| Parakeet (comprehension) | 0.238 | 0.293 |
| Parakeet (par.* combinators) | 0.210 | 0.298 |
| Parakeet (par.map) | 0.210 | 0.291 |
| Parakeet (for loop) | 0.226 | 0.299 |
| Numba (parallel) | 0.085 | 0.722 |
| Faiss (IndexFlatL2) | 0.045 | 0.001 |
| SciPy (cKDTree) | 2.257 | 0.003 |
| scikit-learn (brute) | 3.059 | 0.011 |
| PyKeOps | 0.065 | 5.342 |
| NumPy | 7.360 | 0.009 |
| PyTorch (cdist) | 59.820 | 0.052 |
| torch.compile | 0.098 | 3.949 |
| PyTorch (blocked GEMM) | 57.026 | 0.050 |
| torch.compile (blocked GEMM) | 0.121 | 0.111 |
| JAX jit (blocked GEMM) | 0.351 | 0.072 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 404.547 | 0.000 | 404.547 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 291.267 | 0.000 | 291.267 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 296.794 | 0.000 | 296.794 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 289.597 | 0.000 | 289.597 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 297.399 | 0.000 | 297.399 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.014 | 0.704 |
| Parakeet (par.nn helpers) | 0.950 | 0.627 |
| Parakeet (comprehension) | 0.915 | 0.734 |
| Parakeet (par.* combinators) | 0.949 | 0.698 |
| Parakeet (for loop) | 0.467 | 0.212 |
| Numba (parallel) | 5.999 | 1.151 |
| PyKeOps | 6.006 | 5.353 |
| SciPy (cdist) | 1.308 | 0.003 |
| NumPy | 7.743 | 0.008 |
| PyTorch (cdist) | 66.209 | 0.104 |
| torch.compile | 0.092 | 0.976 |
| PyTorch (blocked GEMM) | 65.105 | 0.058 |
| torch.compile (blocked GEMM) | 0.119 | 0.122 |
| JAX jit (blocked GEMM) | 0.532 | 0.053 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 700.929 | 0.000 | 700.929 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 624.327 | 0.000 | 624.327 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 731.131 | 0.000 | 731.131 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 695.366 | 0.000 | 695.366 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 209.744 | 0.000 | 209.744 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.046 | 0.033 |
| Parakeet (comprehension) | 0.898 | 0.002 |
| Parakeet (par.* combinators) | 0.944 | 0.002 |
| Parakeet (par.map) | 1.018 | 0.002 |
| Parakeet (for loop) | 0.877 | 0.001 |
| Numba (parallel) | 11.763 | 0.007 |
| Faiss (IndexFlatL2) | 0.659 | 0.007 |
| SciPy (cKDTree) | 9.965 | 0.011 |
| scikit-learn (brute) | 108.349 | 0.116 |
| PyKeOps | 2.366 | 5.358 |
| NumPy | 296.276 | 0.298 |
| PyTorch (cdist) | 83.019 | 0.058 |
| torch.compile | 0.452 | 0.887 |
| PyTorch (blocked GEMM) | 292.031 | 0.196 |
| torch.compile (blocked GEMM) | 0.948 | 0.949 |
| JAX jit (blocked GEMM) | 2.945 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.321 | 0.000 | 30.321 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.255 | 0.004 |
| Parakeet (par.nn helpers) | 3.176 | 0.004 |
| Parakeet (comprehension) | 3.064 | 0.004 |
| Parakeet (par.* combinators) | 3.152 | 0.004 |
| Parakeet (for loop) | 4.189 | 0.005 |
| Numba (parallel) | 4.868 | 0.005 |
| PyKeOps | 4.666 | 5.343 |
| SciPy (cdist) | 73.454 | 0.083 |
| NumPy | 324.787 | 0.325 |
| PyTorch (cdist) | 75.139 | 0.147 |
| torch.compile | 3.418 | 1.000 |
| PyTorch (blocked GEMM) | 369.993 | 0.350 |
| torch.compile (blocked GEMM) | 1.264 | 1.058 |
| JAX jit (blocked GEMM) | 4.022 | 0.066 |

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
| Parakeet (NumPy broadcast) | 0.828 | 0.602 |
| Parakeet (par.nn helpers) | 0.898 | 0.895 |
| Parakeet (par.* combinators) | 1.069 | 0.745 |
| Numba (parallel) | 6.000 | 0.926 |
| NumPy | 5.399 | 0.028 |
| PyTorch SDPA | 144.126 | 0.275 |
| torch.compile | 111.829 | 0.312 |
| JAX jit (causal SDPA) | 1.036 | 0.068 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 598.968 | 0.000 | 598.968 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 892.745 | 0.000 | 892.745 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 743.019 | 0.000 | 743.019 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.607 | 0.398 |
| Parakeet (par.nn helpers) | 1.590 | 0.395 |
| Parakeet (par.* combinators) | 1.612 | 0.515 |
| Numba (parallel) | 49.273 | 0.574 |
| NumPy | 2.112 | 0.012 |
| PyTorch (cross_entropy) | 11.996 | 0.056 |
| torch.compile | 0.179 | 1.007 |
| JAX jit (blocked logsumexp) | 1.755 | 0.072 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 395.411 | 0.000 | 395.411 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 392.314 | 0.000 | 392.314 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 510.943 | 0.000 | 510.943 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.172 | 0.255 |
| Parakeet (comprehension) | 0.162 | 0.241 |
| Parakeet (NumPy broadcast) | 0.175 | 0.248 |
| Parakeet (for loop) | 0.162 | 0.243 |
| Numba (parallel) | 0.100 | 1.288 |
| Numba (serial) | 0.312 | 0.294 |
| NumPy | 0.750 | 0.001 |
| PyTorch (scatter_add) | 0.635 | 0.001 |
| torch.compile | 0.638 | 0.865 |
| JAX jit (segment sum) | 0.435 | 0.054 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 252.715 | 0.000 | 252.715 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 239.162 | 0.000 | 239.162 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 246.317 | 0.000 | 246.317 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 240.960 | 0.000 | 240.960 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.5 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`f327d0f53a3e`](https://github.com/iskandr/parakeet/commit/f327d0f53a3eebaa738e808e72938e54ecf65fe1).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.5/benchmarks)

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
| Parakeet (planned) | 0.162 | 0.596 | 0.871 | 0.892 |
| Parakeet (source order) | 0.164 | 0.599 | 0.351 | 0.127 |
| JAX jit (factored) | 0.196 | 1.515 | 0.286 | 0.046 |
| PyTorch (factored) | 0.102 | 0.212 | 0.068 | 0.010 |
| PyTorch (torch.compile) | 0.107 | 0.234 | 3.000 | 3.001 |
| Numba (factored) | — | 0.201 | — | 0.990 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 545.418 | 311.793 | 857.211 | 0 | 0 |
    | Parakeet (source order) | A100 | 344.819 | 0.455 | 345.274 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 771.712 | 0.000 | 771.712 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 124.138 | 0.000 | 124.138 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.109 | 0.089 | 0.643 | 0.275 |
| Parakeet (source order) | 3.437 | 0.190 | 0.502 | 0.116 |
| JAX jit (factored) | 0.118 | 0.191 | 0.164 | 0.035 |
| PyTorch (factored) | 0.069 | 0.058 | 0.028 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.104 | 0.529 | 0.823 |
| Numba (parallel) | — | 0.032 | — | 0.601 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 290.944 | 347.187 | 638.131 | 0 | 0 |
    | Parakeet (source order) | A100 | 223.545 | 270.974 | 494.519 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 273.038 | 0.000 | 273.038 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 113.626 | 0.000 | 113.626 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.110 | 0.210 | 1.654 | 1.549 |
| Parakeet (source order) | 5.701 | 2.249 | 0.556 | 0.136 |
| JAX jit (factored) | 0.122 | 0.585 | 0.142 | 0.038 |
| PyTorch (factored) | 0.066 | 0.063 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.030 | 0.406 | 0.685 |
| Numba (parallel) | — | 0.021 | — | 0.797 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,302.348 | 346.226 | 1,648.574 | 0 | 0 |
    | Parakeet (source order) | A100 | 232.817 | 313.471 | 546.289 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,547.387 | 0.000 | 1,547.387 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 132.357 | 0.000 | 132.357 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.561 | 7.832 | 1.310 | 0.366 |
| Parakeet (separate projections) | 1.564 | 7.005 | 1.837 | 0.136 |
| JAX jit (factored) | 1.630 | 19.770 | 7.113 | 0.083 |
| PyTorch (factored) | 1.354 | 11.935 | 0.004 | 0.007 |
| PyTorch (torch.compile) | 1.233 | 13.387 | 0.659 | 0.718 |
| Numba (factored) | — | 12.110 | — | 0.450 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 374.674 | 795.986 | 1,170.660 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 424.377 | 1,401.139 | 1,825.517 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 354.574 | 0.000 | 354.574 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 124.456 | 0.000 | 124.456 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.183 | Not run on this backend | 0.349 | — |
| Parakeet (NVRTC) | 0.189 | Not run on this backend | 0.115 | — |
| JAX jit | 0.190 | 0.507 | 0.154 | 0.014 |
| PyTorch (eager) | 0.292 | 6.055 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.106 | 0.548 | 0.550 | 0.750 |
| Parakeet (CPU) | Not run on this backend | 0.486 | — | 0.258 |
| Numba (parallel) | — | 3.126 | — | 0.592 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 190.458 | 155.614 | 346.072 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.493 | 96.878 | 112.371 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 256.009 | 0.000 | 256.009 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.003 | 20.582 | 0.915 | 0.616 |
| JAX jit (sorted segment reductions) | 1.252 | 46.247 | 0.377 | 0.281 |
| PyTorch (scatter_reduce + autograd) | 1.669 | 39.888 | 0.134 | 0.067 |
| Numba (parallel) | — | 8.371 | — | 1.542 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 568.550 | 331.464 | 900.014 | 0 | 0 |
    | Parakeet | 32-core CPU | 450.483 | 0.000 | 450.483 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.391 | 4.882 | 0.388 | 0.006 |
| JAX jit (rolling hyperplane JVP) | 4.964 | 59.467 | 0.165 | 0.154 |
| PyTorch (rolling hyperplane JVP) | 242.114 | 193.071 | 0.242 | 0.206 |
| Numba (parallel wavefront JVP) | — | 12.324 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 215.964 | 158.434 | 374.397 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.089 | 3.488 | 0.582 | 0.004 |
| JAX jit (rolling hyperplanes) | 5.750 | 18.077 | 0.179 | 0.136 |
| PyTorch (rolling hyperplanes) | 120.988 | 98.081 | 0.217 | 0.102 |
| Numba (parallel wavefront) | — | 6.278 | — | 1.039 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 363.842 | 201.747 | 565.589 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 6.957 | 0.420 | 0.530 | 0.427 |
| Parakeet (Arrow input) | 19.378 | 6.909 | 0.465 | 0.270 |
| cuDF (GPU Categorical) | 4.162 | — | 0.036 | — |
| pandas Categorical | — | 1.138 | — | 0.004 |
| PyArrow (compute) | — | 373.766 | — | 0.388 |
| Polars (Categorical) | — | 5.562 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 458.492 | 34.761 | 493.253 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 299.190 | 123.729 | 422.919 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 321.846 | 0.000 | 321.846 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 257.236 | 0.000 | 257.236 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.136 | 0.537 | 0.206 | 0.106 |
| JAX jit (static dictionary) | 0.159 | 0.462 | 0.080 | 0.045 |
| PyTorch (static dictionary) | 0.085 | 3.068 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.080 | 5.152 | 2.968 | 3.072 |
| Numba (parallel) | — | 0.068 | — | 0.499 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 134.513 | 68.328 | 202.841 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 103.805 | 0.000 | 103.805 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.386 | 6.941 | 0.423 | 0.317 |
| JAX jit (packed gather) | 0.394 | 6.630 | 0.103 | 0.061 |
| PyTorch (packed gather) | 1.636 | 75.649 | 0.089 | 0.075 |
| PyTorch (torch.compile) | 0.282 | 2.508 | 3.141 | 2.936 |
| Numba (parallel) | — | 1.965 | — | 0.490 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 342.047 | 69.177 | 411.223 | 0 | 0 |
    | Parakeet | 32-core CPU | 208.166 | 0.000 | 208.166 | 0 | 0 |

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
| Parakeet | 0.307 | 2.006 | 2.529 | 0.752 |
| PyTorch matmul | 0.056 | 3,271.687 | 0.155 | 3.287 |
| torch.compile | 0.123 | 3,296.801 | 0.129 | 3.379 |
| JAX (jit) | 0.167 | 1.358 | 1.190 | 0.028 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 592.706 | 1,746.197 | 2,338.902 | 0 | 0 |
    | Parakeet | 32-core CPU | 748.165 | 0.000 | 748.165 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.321 | 0.795 | 2.390 | 0.559 |
| PyTorch matmul | 0.096 | 110.822 | 0.001 | 0.111 |
| torch.compile | 0.108 | 110.841 | 0.156 | 0.223 |
| JAX (jit) | 0.131 | 0.703 | 1.229 | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 613.777 | 1,760.302 | 2,374.079 | 0 | 0 |
    | Parakeet | 32-core CPU | 555.157 | 0.000 | 555.157 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.336 | 2.000 | 2.444 | 0.214 |
| PyTorch matmul | 0.051 | 2.783 | 0.130 | 0.014 |
| torch.compile | 0.105 | 2.781 | 0.124 | 0.087 |
| JAX (jit) | 0.160 | 0.991 | 1.298 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 308.754 | 1,989.428 | 2,298.183 | 0 | 0 |
    | Parakeet | 32-core CPU | 209.220 | 0.000 | 209.220 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.332 | 0.555 | 2.337 | 0.406 |
| PyTorch matmul | 0.093 | 0.311 | 0.001 | 0.002 |
| torch.compile | 0.108 | 5.901 | 0.150 | 0.103 |
| JAX (jit) | 0.172 | 0.338 | 1.040 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 336.001 | 1,991.841 | 2,327.842 | 0 | 0 |
    | Parakeet | 32-core CPU | 403.675 | 0.000 | 403.675 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.853 | 3.370 | 0.003 | 0.372 |
| PyTorch eager | 0.501 | 5.340 | 0.001 | 0.004 |
| torch.compile | 0.450 | 1.305 | 1.365 | 1.580 |
| JAX (jit value_and_grad) | 0.270 | 1.993 | 0.199 | 0.069 |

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
| Parakeet (native module) | 6.997 | 18.914 | 9.800 | 5.056 |
| PyTorch eager | 6.989 | 7.541 | 0.008 | 0.010 |
| torch.compile | 2.908 | 3.725 | 5.350 | 3.538 |
| JAX (jit value_and_grad) | 1.244 | 15.290 | 60.942 | 0.656 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 1,558.208 | 1,558.208 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.495 | 2.629 | 2.341 | 0.730 |
| PyTorch eager | 0.251 | 0.684 | 0.081 | 0.005 |
| torch.compile | 0.271 | 0.817 | 4.084 | 3.782 |
| JAX (jit) | 0.408 | 0.824 | 9.124 | 0.034 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,621.180 | 623.416 | 2,244.596 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 625.535 | 0.000 | 625.535 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.656 | 6.719 | 0.824 | 0.644 |
| Parakeet (resident arrays) | 0.285 | 6.253 | 0.253 | 0.366 |
| xarray with CuPy | 0.770 | — | 0.294 | — |
| JAX (jit) | 0.217 | 40.392 | 0.437 | 0.090 |
| PyTorch (eager) | 0.487 | 15.685 | 0.041 | 0.019 |
| PyTorch (torch.compile) | 0.129 | 0.654 | 3.846 | 3.451 |
| xarray with NumPy | — | 75.703 | — | 0.078 |
| Numba (parallel) | — | 2.950 | — | 0.904 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 465.427 | 329.613 | 795.041 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 249.269 | 0.407 | 249.676 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 517.202 | 0.000 | 517.202 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 357.992 | 0.000 | 357.992 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.846 | 2.136 | 0.685 | 0.581 |
| Parakeet (resident arrays) | 0.187 | 0.211 | 0.336 | 0.213 |
| xarray with CuPy | 1.350 | — | 0.157 | — |
| JAX (jit) | 0.130 | 1.904 | 0.274 | 0.042 |
| PyTorch (eager) | 0.159 | 0.756 | 0.078 | 0.002 |
| PyTorch (torch.compile) | 0.061 | 0.861 | 1.213 | 0.855 |
| xarray with NumPy | — | 30.063 | — | 0.044 |
| Numba (parallel) | — | 0.024 | — | 0.603 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 380.768 | 295.190 | 675.958 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 186.108 | 146.295 | 332.403 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 574.060 | 0.000 | 574.060 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 211.516 | 0.000 | 211.516 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.535 | 3.465 | 0.498 | 0.286 |
| CuPy sparse | 1.123 | — | 0.896 | — |
| PyTorch (sparse CSR) | 0.328 | 0.479 | 0.079 | 0.006 |
| JAX (jit segment_sum) | 1.058 | 30.846 | 0.118 | 0.097 |
| SciPy sparse | — | 47.010 | — | 0.047 |
| Numba (parallel) | — | 11.981 | — | 1.190 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 325.561 | 166.258 | 491.819 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 279.730 | 0.000 | 279.730 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.493 | 1.736 | 0.562 | 0.334 |
| CuPy | 2.242 | — | 1.807 | — |
| Parakeet (Arrow batch to result) | 6.586 | 5.625 | 0.008 | 0.006 |
| PyTorch (eager) | 1.137 | 2.959 | 0.117 | 0.006 |
| JAX (jit) | 0.259 | 2.381 | 0.372 | 0.170 |
| NumPy | — | 4.617 | — | 0.008 |
| Numba (parallel) | — | 4.333 | — | 1.425 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 323.372 | 229.281 | 552.653 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 326.917 | 0.000 | 326.917 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 11.905 | 5.763 | 4.296 | 1.010 |
| CuPy | 1.951 | — | 0.910 | — |
| PyTorch (unique + bincount) | 2.341 | 4.957 | 0.140 | 0.010 |
| JAX (jit sort + segment_sum) | 1.643 | 8.009 | 0.136 | 0.088 |
| NumPy | — | 35.972 | — | 0.039 |
| Numba (parallel) | — | 0.333 | — | 2.110 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 771.625 | 218.144 | 989.769 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 885.942 | 0.000 | 885.942 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.273 | 1.328 | 2.178 | 1.026 |
| CuPy | 1.068 | — | 1.728 | — |
| PyTorch (eager) | 0.665 | 16.752 | 0.191 | 0.016 |
| JAX (jit) | 7.171 | 14.023 | 1.769 | 0.630 |
| NumPy | — | 61.171 | — | 0.061 |
| Numba (parallel) | — | 0.365 | — | 1.619 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,110.185 | 1,044.104 | 2,154.289 | 0 | 0 |
    | Parakeet | 32-core CPU | 925.033 | 0.000 | 925.033 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.386 | 1.081 | 0.774 | 0.690 |
| CuPy | 0.544 | — | 1.056 | — |
| PyTorch (autograd) | 1.027 | 1.032 | 0.111 | 0.003 |
| JAX (jit value_and_grad) | 0.158 | 0.479 | 0.238 | 0.072 |
| NumPy | — | 3.016 | — | 0.003 |
| Numba (parallel) | — | 0.049 | — | 1.349 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 444.482 | 322.738 | 767.220 | 0 | 0 |
    | Parakeet | 32-core CPU | 685.498 | 0.000 | 685.498 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.216 | 0.774 | 1.506 | 0.484 |
| CuPy | 0.338 | — | 0.335 | — |
| PyTorch (eager) | 0.237 | 0.524 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.072 | 11.995 | 3.950 | 3.186 |
| JAX (jit) | 0.117 | 0.441 | 0.091 | 0.043 |
| NumPy | — | 1.907 | — | 0.002 |
| Numba (parallel) | — | 11.985 | — | 0.638 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,380.819 | 119.134 | 1,499.954 | 2 | 0 |
    | Parakeet | 32-core CPU | 481.892 | 0.000 | 481.892 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.419 | 1.585 | 0.883 | 0.729 |
| CuPy | 0.980 | — | 0.002 | — |
| PyTorch (autograd) | 1.266 | 1.613 | 0.002 | 0.120 |
| JAX (jit value_and_grad) | 0.166 | 0.984 | 0.159 | 0.077 |
| NumPy | — | 5.421 | — | 0.006 |
| Numba (parallel) | — | 0.068 | — | 1.140 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 592.944 | 283.106 | 876.050 | 5 | 0 |
    | Parakeet | 32-core CPU | 726.223 | 0.000 | 726.223 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.211 | 0.361 | 1.099 | 0.226 |
| CuPy | 0.130 | — | 0.349 | — |
| PyTorch (eager) | 0.104 | 0.219 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.103 | 0.069 | 0.703 | 0.698 |
| JAX (jit) | 0.104 | 0.132 | 0.435 | 0.034 |
| NumPy | — | 1.537 | — | 0.002 |
| Numba (parallel) | — | 23.979 | — | 2.548 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 327.266 | 683.632 | 1,010.898 | 0 | 0 |
    | Parakeet | 32-core CPU | 223.492 | 0.000 | 223.492 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.353 | 0.047 | 0.250 | 0.131 |
| RDKit bulk (CPU) | 0.139 | 0.093 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.294 | 0.300 | 0.033 | 0.001 |
| PyTorch (torch.compile) | 0.056 | 0.072 | 0.799 | 0.936 |
| JAX (jit popcount) | 0.099 | 0.042 | 0.071 | 0.065 |
| Numba (parallel) | — | 0.013 | — | 0.533 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 168.655 | 77.777 | 246.432 | 0 | 0 |
    | Parakeet | 32-core CPU | 130.174 | 0.000 | 130.174 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.126 | 30.149 | 0.049 | 0.031 |
| RDKit parse and bulk (CPU) | 29.662 | 19.267 | 0.030 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.5/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.233 | 2.477 | 0.594 | 0.448 |
| JAX ragged_dot | 1.108 | 37.917 | 7.228 | 0.089 |
| PyTorch (grouped matmul) | 1.876 | 2.761 | 0.032 | 0.017 |
| Numba (parallel) | — | 2.859 | — | 0.829 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 428.542 | 153.226 | 581.768 | 0 | 0 |
    | Parakeet | 32-core CPU | 303.657 | 0.000 | 303.657 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.204 | 0.323 | 0.363 | 0.161 |
| CuPy | 0.588 | — | 0.642 | — |
| PyTorch (eager) | 0.457 | 9.637 | 0.110 | 0.011 |
| PyTorch (torch.compile) | 0.332 | 5.955 | 3.372 | 3.534 |
| JAX (jit) | 0.320 | 5.300 | 0.120 | 0.065 |
| NumPy | — | 20.064 | — | 0.023 |
| Numba (parallel) | — | 0.135 | — | 0.620 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 292.407 | 65.894 | 358.301 | 0 | 0 |
    | Parakeet | 32-core CPU | 158.078 | 0.000 | 158.078 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.199 | 0.218 | 0.223 | 0.127 |
| CuPy | 0.399 | — | 0.211 | — |
| PyTorch (eager) | 0.284 | 5.610 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.312 | 5.606 | 0.289 | 0.715 |
| JAX (jit) | 0.264 | 4.324 | 0.049 | 0.046 |
| NumPy | — | 8.486 | — | 0.008 |
| Numba (parallel) | — | 0.161 | — | 0.348 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 150.183 | 69.605 | 219.788 | 0 | 0 |
    | Parakeet | 32-core CPU | 125.020 | 0.000 | 125.020 | 0 | 0 |

<!-- end measurements -->
