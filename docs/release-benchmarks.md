# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.9 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.9) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 8.482 | 106.536 | 1.362 | 0.705 |
| Parakeet (comprehension) | 10.017 | 106.350 | 0.343 | 0.403 |
| Parakeet (par.* combinators) | 10.053 | 106.397 | 0.992 | 0.406 |
| Parakeet (par.map) | 9.999 | 106.583 | 0.344 | 0.483 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.337 | 325.980 | 0.193 | 0.382 |
| torch.compile | 4.888 | 212.515 | 9.092 | 14.919 |
| PyTorch (blocked GEMM) | 14.554 | 4,776.811 | 0.015 | 4.476 |
| torch.compile (broadcast) | 18.648 | — | 4.509 | — |
| JAX jit | 32.865 | — | 4.839 | — |
| JAX jit (blocked GEMM) | 8.248 | 163.755 | 2.287 | 0.346 |
| Faiss (IndexFlatL2) | 5.140 | 115.673 | 0.080 | 0.201 |
| PyKeOps | 14.218 | 327.736 | 0.141 | 7.461 |
| Numba (parallel) | — | 476.761 | — | 1.925 |
| SciPy (cKDTree) | — | 812.878 | — | 0.982 |
| scikit-learn (brute) | — | 1,724.993 | — | 1.834 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 361.612 | — | 1.361 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 659.355 | 665.297 | 1,324.652 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 327.312 | 1.285 | 328.597 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 323.815 | 652.981 | 976.796 | 0 | 0 |
    | Parakeet (par.map) | A100 | 327.219 | 1.289 | 328.508 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 484.365 | 0.000 | 484.365 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 294.208 | 0.000 | 294.208 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 297.162 | 0.000 | 297.162 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 375.100 | 0.000 | 375.100 | 0 | 0 |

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
| Parakeet (NumPy style) · tiled | 0.652 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.661 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.726 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.367 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.717 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.467 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.774 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.831 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.108 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.711 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.998 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.365 | 92.962 | 1.938 | 0.916 |
| Parakeet (par.nn helpers) | 12.416 | 97.484 | 0.385 | 0.721 |
| Parakeet (comprehension) | 11.448 | 90.737 | 0.969 | 0.829 |
| Parakeet (par.* combinators) | 11.481 | 92.892 | 0.377 | 0.798 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.448 | 423.096 | 0.032 | 0.496 |
| torch.compile | 3.837 | 176.243 | 4.705 | 1.312 |
| PyTorch (blocked GEMM) | 13.157 | 3,031.514 | 0.024 | 3.069 |
| torch.compile (broadcast) | 9.872 | — | 5.313 | — |
| JAX jit | 19.288 | — | 1.746 | — |
| JAX jit (blocked GEMM) | 6.102 | 234.640 | 2.580 | 0.340 |
| PyKeOps | 11.113 | 282.825 | 0.118 | 5.701 |
| Numba (parallel) | — | 322.266 | — | 1.487 |
| SciPy (cdist) | — | 4,482.915 | — | 4.613 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 314.531 | — | 1.396 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 358.634 | 1,562.091 | 1,920.724 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 367.195 | 1.128 | 368.322 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 243.615 | 710.660 | 954.275 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 360.218 | 1.087 | 361.305 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 802.455 | 0.000 | 802.455 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 626.666 | 0.000 | 626.666 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 733.128 | 0.000 | 733.128 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 703.215 | 0.000 | 703.215 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.481 | 105.034 | 4.251 | 0.729 |
| Parakeet (par.nn helpers) | 5.464 | 104.509 | 0.290 | 0.719 |
| Parakeet (par.* combinators) | 5.408 | 103.960 | 4.224 | 0.881 |
| CuPy | 40.319 | — | 1.121 | — |
| PyTorch SDPA | 3.373 | 7,671.721 | 0.013 | 8.703 |
| torch.compile | 3.459 | 7,605.956 | 0.136 | 7.669 |
| JAX jit | 6.650 | — | 2.774 | — |
| JAX jit (causal SDPA) | 6.737 | 584.347 | 0.695 | 0.500 |
| Numba (parallel) | — | 546.219 | — | 1.780 |
| NumPy | — | 3,645.015 | — | 3.917 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 273.850 | 3,966.927 | 4,240.777 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 275.415 | 3.532 | 278.947 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 359.188 | 3,854.109 | 4,213.297 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 621.349 | 0.000 | 621.349 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 611.455 | 0.000 | 611.455 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 773.660 | 0.000 | 773.660 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 0.695 | 2.139 | 0.735 | 0.265 |
| Parakeet (comprehension) | 0.761 | 1.966 | 0.589 | 0.250 |
| Parakeet (NumPy broadcast) | 0.793 | 2.171 | 0.359 | 0.255 |
| Parakeet (for loop) | 0.803 | 2.187 | 0.463 | 0.250 |
| CuPy | 13.667 | — | 1.133 | — |
| PyTorch (scatter_add) | 10.633 | 43.476 | 0.069 | 0.044 |
| torch.compile | 5.409 | 43.783 | 0.824 | 0.947 |
| JAX jit | 6.907 | — | 0.445 | — |
| JAX jit (segment sum) | 8.647 | 40.660 | 0.486 | 0.097 |
| Numba (parallel) | — | 5.163 | — | 1.326 |
| Numba (serial) | — | 20.115 | — | 0.326 |
| NumPy | — | 72.199 | — | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 307.288 | 421.177 | 728.465 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 288.965 | 294.596 | 583.561 | 0 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 294.954 | 58.642 | 353.596 | 2 | 0 |
    | Parakeet (for loop) | A100 | 283.752 | 173.638 | 457.390 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 258.969 | 0.000 | 258.969 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 245.854 | 0.000 | 245.854 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 250.580 | 0.000 | 250.580 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 244.073 | 0.000 | 244.073 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 686.576 | 48.227 | 2.561 | 1.019 |
| Parakeet (BFS->DFS) | 687.183 | 45.450 | 2.534 | 1.199 |
| XGBoost (CUDA hist, 1 tree) | 8.192 | — | 0.055 | — |
| CatBoost (CUDA, 1 tree) | 1,216.563 | — | 0.357 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 189.774 | — | 0.948 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 182.678 | — | 1.014 |
| CatBoost (CPU, 1 tree) | — | 142.280 | — | 0.205 |
| scikit-learn (HistGB) | — | 321.755 | — | 0.433 |
| LightGBM (1 tree) | — | 11.269 | — | 0.890 |
| XGBoost (hist, 1 tree) | — | 3.912 | — | 0.373 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 894.291 | 330.148 | 1,224.439 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,030.351 | 392.650 | 1,423.001 | 6 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 743.325 | 0.000 | 743.325 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 892.914 | 0.000 | 892.914 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 815.002 | 0.000 | 815.002 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,147.391 | 0.000 | 1,147.391 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 382.865 | 21.921 | 0.445 | 0.030 |
| Parakeet (BFS->DFS) | 381.738 | 21.550 | 0.402 | 0.026 |
| XGBoost (CUDA hist, 1 tree) | 8.026 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,210.892 | — | 0.292 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 97.992 | — | 0.100 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 93.968 | — | 0.093 |
| CatBoost (CPU, 1 tree) | — | 138.827 | — | 0.154 |
| scikit-learn (HistGB) | — | 380.448 | — | 0.145 |
| LightGBM (1 tree) | — | 24.936 | — | 0.135 |
| XGBoost (hist, 1 tree) | — | 3.218 | — | 0.045 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.582 | 174.721 | 2.947 | 0.580 |
| Parakeet (par.nn helpers) | 13.550 | 175.102 | 0.251 | 0.575 |
| Parakeet (par.* combinators) | 13.538 | 175.349 | 0.732 | 0.694 |
| CuPy | 19.297 | — | 0.933 | — |
| PyTorch (cross_entropy) | 6.021 | 214.267 | 0.008 | 0.306 |
| torch.compile | 3.243 | 149.235 | 2.087 | 1.295 |
| JAX jit | 4.396 | — | 2.374 | — |
| JAX jit (blocked logsumexp) | 7.555 | 119.509 | 1.638 | 0.207 |
| Numba (parallel) | — | 859.766 | — | 1.492 |
| NumPy | — | 861.626 | — | 0.846 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,447.957 | 479.435 | 2,927.392 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 233.292 | 0.770 | 234.062 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 274.573 | 439.658 | 714.231 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 401.510 | 0.000 | 401.510 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 398.045 | 0.000 | 398.045 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 516.068 | 0.000 | 516.068 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.333 | 16.992 | 0.525 | 0.054 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.147 | 20.128 | 9.586 | 7.073 | 7.3e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.538 | 20.257 | 6.836 | 7.076 | 5.7e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.488 | Not run on this backend | 10.717 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.552 | Not run on this backend | 8.008 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.420 | 11.271 | 17.063 | 20.306 | 5.3e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.323 | — | 6.273 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 4.446 | — | 10.657 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.303 | 15.752 | 59.689 | 0.551 | 9.8e-08 | 1e-07 | — |
| JAX jit TF32 | 1.811 | — | 18.485 | — | 7.2e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,345.081 | 3,890.188 | 9,235.269 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,730.183 | 1,927.663 | 6,657.846 | 19 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,316.186 | 8,207.120 | 10,523.306 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,608.658 | 5,226.171 | 7,834.830 | 49 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 7,023.927 | 0.000 | 7,023.927 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,024.860 | 0.000 | 7,024.860 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 22.074 | 76.946 | 0.039 | 0.110 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 10.461 | 113.076 | 9.168 | 10.356 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.334 | 117.244 | 8.101 | 11.120 | 1.5e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 5.600 | Not run on this backend | 9.887 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 5.906 | Not run on this backend | 5.871 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 10.673 | 52.339 | 13.155 | 7.595 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.112 | — | 10.160 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.482 | — | 10.770 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.648 | 143.565 | 87.520 | 0.880 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.812 | — | 27.138 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,290.163 | 2,535.761 | 8,825.924 | 37 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,765.912 | 1,027.055 | 7,792.967 | 47 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,885.692 | 5,685.250 | 9,570.942 | 102 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,805.237 | 1,769.621 | 5,574.858 | 127 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,193.896 | 0.000 | 10,193.896 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 10,947.126 | 0.000 | 10,947.126 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.164 | 390.783 | 0.070 | 0.544 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.178 | 436.927 | 8.964 | 14.117 | 1.8e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 46.458 | 440.850 | 8.950 | 15.596 | 1.9e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 16.997 | Not run on this backend | 5.665 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 20.005 | Not run on this backend | 5.560 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.752 | 262.944 | 17.895 | 13.085 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.903 | — | 15.783 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.576 | — | 12.493 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.733 | 553.726 | 79.775 | 1.491 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.486 | — | 28.901 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,946.783 | 405.961 | 8,352.744 | 49 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,996.651 | 481.192 | 8,477.843 | 50 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,909.217 | 280.747 | 5,189.965 | 134 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,839.390 | 295.459 | 5,134.848 | 135 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,610.160 | 0.000 | 13,610.160 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 15,059.968 | 0.000 | 15,059.968 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.9/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.355 | 381.402 | 0.672 | 2.236 |
| Parakeet (2D comprehension) | 4.439 | 364.927 | 0.435 | 0.767 |
| PyTorch (CUDA eager) | 99.069 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.592 | — | 3.795 | — |
| JAX (CUDA jit) | 13.226 | — | 11.935 | — |
| Numba (parallel) | — | 308.777 | — | 1.158 |
| PyTorch (shifted stencil) | — | 3,905.416 | — | 3.804 |
| PyTorch (torch.compile) | — | 1,297.791 | — | 14.984 |
| JAX (jit shifted stencil) | — | 930.592 | — | 1.230 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 484.725 | 169.787 | 654.512 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 256.151 | 170.975 | 427.126 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,833.395 | 0.000 | 1,833.395 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 402.189 | 0.000 | 402.189 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.547 | 118.136 | 2.775 | 0.987 |
| Parakeet (online parfor, O(N) mem) | 423.809 | 187.698 | 1.302 | 0.992 |
| PyTorch (CUDA eager) | 15.771 | — | 0.223 | — |
| PyTorch (CUDA torch.compile) | 3.273 | — | 0.691 | — |
| JAX (CUDA jit) | 5.135 | — | 0.407 | — |
| Numba (parallel online) | — | 301.255 | — | 1.637 |
| PyTorch (cdist + logsumexp) | — | 144.669 | — | 0.174 |
| PyTorch (torch.compile) | — | 53.877 | — | 1.062 |
| JAX (jit + logsumexp) | — | 75.361 | — | 0.469 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,607.933 | 1,149.247 | 2,757.181 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 631.265 | 211.465 | 842.731 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 866.075 | 0.000 | 866.075 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 804.618 | 0.000 | 804.618 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.224 | 61.618 | 0.297 | 0.240 |
| Parakeet (NumPy vectorized) | 6.686 | 61.376 | 0.508 | 0.360 |
| PyTorch (CUDA eager) | 457.153 | — | 0.478 | — |
| PyTorch (CUDA torch.compile) | 20.164 | — | 1.253 | — |
| JAX (CUDA jit) | 11.049 | — | 0.240 | — |
| Numba (parallel) | — | 364.996 | — | 0.808 |
| PyTorch (vectorized RK4) | — | 4,464.874 | — | 4.503 |
| PyTorch (torch.compile) | — | 65.133 | — | 1.582 |
| JAX (jit + fori_loop) | — | 454.562 | — | 0.527 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 189.637 | 99.345 | 288.982 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 336.431 | 159.925 | 496.356 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 177.239 | 0.000 | 177.239 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 297.212 | 0.000 | 297.212 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.872 | 38.416 | 0.856 | 0.390 |
| Parakeet (par.value_and_grad) | 30.360 | 39.590 | 0.765 | 0.846 |
| Parakeet (closed-form grad) | 27.275 | 40.898 | 0.594 | 0.415 |
| PyTorch (CUDA autograd) | 36.822 | — | 0.107 | — |
| PyTorch (CUDA torch.compile) | 13.262 | — | 3.376 | — |
| JAX (CUDA jit + value_and_grad) | 8.293 | — | 1.048 | — |
| NumPy (vectorized GD) | — | 166.984 | — | 0.170 |
| Numba (parallel) | — | 35.648 | — | 1.064 |
| PyTorch (autograd GD) | — | 85.301 | — | 0.093 |
| PyTorch (torch.compile) | — | 58.769 | — | 1.546 |
| JAX (jit + value_and_grad) | — | 358.937 | — | 0.448 |
| scikit-learn (L-BFGS solver) | — | 89.999 | — | 0.094 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 400.927 | 431.146 | 832.074 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 406.504 | 319.710 | 726.214 | 0 | 0 |
    | Parakeet (closed-form grad) | A100 | 348.319 | 211.365 | 559.684 | 1 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 348.453 | 0.000 | 348.453 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 804.413 | 0.000 | 804.413 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 375.329 | 0.000 | 375.329 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.899 | 7.125 | 0.424 | 0.902 |
| Parakeet (comprehension) | 4.224 | 7.552 | 0.415 | 0.253 |
| JAX (sorted segment sum) | 7.893 | — | 0.209 | — |
| CuPy (CSR SpMV) | 6.490 | — | 9.744 | — |
| PyTorch (CUDA sparse CSR mm) | 3.190 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 7.356 | — | 0.329 |
| SciPy (scipy.sparse CSR) | — | 51.485 | — | 0.056 |
| Numba (parallel) | — | 148.078 | — | 1.224 |
| PyTorch (sparse CSR mm) | — | 9.112 | — | 0.012 |
| JAX (jit segment_sum) | — | 82.393 | — | 0.146 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 262.038 | 149.913 | 411.951 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 260.751 | 140.982 | 401.734 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 434.226 | 0.000 | 434.226 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 241.541 | 0.000 | 241.541 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 320.282 | 0.000 | 320.282 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.642 | 1.823 | 0.613 | 0.205 |
| JAX (batched anti-diagonals) | 4.718 | 61.961 | 0.132 | 0.135 |
| PyTorch (CUDA anti-diagonals) | 76.170 | — | 0.101 | — |
| PyTorch (CUDA torch.compile) | 10.056 | — | 1.815 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.468 | — | 0.227 |
| Numba (parallel) | — | 1.714 | — | 0.711 |
| NumPy (anti-diagonal batched) | — | 527.822 | — | 0.535 |
| PyTorch (anti-diagonal batched) | — | 120.007 | — | 0.156 |
| PyTorch (torch.compile) | — | 12.606 | — | 2.467 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 320.413 | 286.889 | 607.302 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 200.735 | 0.000 | 200.735 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 172.291 | 0.000 | 172.291 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.190 | 0.591 | 0.786 | 0.254 |
| JAX (jit + lax.scan) | 3.736 | 27.194 | 0.315 | 0.421 |
| PyTorch (CUDA batched vectorized) | 15.319 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.511 | — | 1.320 | — |
| NumPy (batched vectorized) | — | 467.908 | — | 0.488 |
| Numba (parallel) | — | 1.553 | — | 1.070 |
| PyTorch (batched vectorized) | — | 37.719 | — | 0.037 |
| PyTorch (torch.compile) | — | 22.371 | — | 0.827 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 376.239 | 403.159 | 779.398 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 251.014 | 0.000 | 251.014 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.943 | 43.056 | 1.394 | 1.083 |
| Parakeet (comprehension) | 0.930 | 42.334 | 0.276 | 0.159 |
| Parakeet (par.map) | 0.934 | 42.133 | 0.277 | 0.161 |
| PyTorch (eager) | 7.533 | 551.113 | 0.079 | 0.639 |
| PyTorch (torch.compile) | 1.009 | 22.997 | 3.603 | 2.174 |
| JAX (jit) | 1.161 | 45.827 | 0.216 | 0.114 |
| Parakeet (loop, 1T) | Not run on this backend | 41.773 | — | 0.161 |
| NumPy (broadcast) | — | 1,811.855 | — | 1.841 |
| Numba (parallel) | — | 49.450 | — | 0.814 |
| Numba (1T) | — | 912.534 | — | 1.103 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,267.893 | 111.964 | 1,379.857 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 166.688 | 104.724 | 271.412 | 0 | 0 |
    | Parakeet (par.map) | A100 | 167.933 | 104.788 | 272.721 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 921.382 | 0.000 | 921.382 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 123.936 | 0.000 | 123.936 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 126.593 | 0.000 | 126.593 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 126.320 | 0.000 | 126.320 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.245 | 54.174 | 0.245 | 0.057 |
| Parakeet (comprehension) | 1.393 | 54.213 | 0.280 | 0.177 |
| PyTorch (eager) | 345.201 | 14,045.502 | 0.379 | 14.315 |
| PyTorch (torch.compile) | 58.984 | 3,411.634 | 0.736 | 4.074 |
| JAX (jit) | 61.920 | 1,617.382 | 0.156 | 1.644 |
| Parakeet (loop, 1T) | Not run on this backend | 1,684.380 | — | 1.829 |
| NumPy (vectorized) | — | 29,972.756 | — | 29.883 |
| Numba (parallel) | — | 127.868 | — | 0.838 |
| Numba (1T) | — | 1,659.637 | — | 1.824 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 150.921 | 89.616 | 240.537 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 184.334 | 91.176 | 275.510 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 120.247 | 0.000 | 120.247 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 95.902 | 0.000 | 95.902 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.368 | 2.283 | 0.453 | 0.003 |
| Parakeet (NumPy) | 0.381 | 5.523 | 0.427 | 0.163 |
| Parakeet (comprehension) | 0.427 | 5.524 | 0.523 | 0.175 |
| PyTorch (eager) | 18.437 | 2,157.678 | 0.035 | 2.182 |
| PyTorch (torch.compile) | 1.786 | 41.315 | 7.298 | 3.711 |
| JAX (jit) | 2.119 | 3,825.679 | 0.225 | 3.881 |
| Parakeet (loop, 1T) | Not run on this backend | 160.761 | — | 0.373 |
| NumPy (broadcast) | — | 7,555.688 | — | 7.561 |
| Numba (parallel) | — | 16.266 | — | 0.426 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 227.054 | 221.156 | 448.210 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 206.418 | 216.259 | 422.676 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 318.273 | 200.392 | 518.665 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 155.948 | 0.000 | 155.948 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 168.212 | 0.000 | 168.212 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 209.641 | 0.000 | 209.641 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.960 | 7.040 | 0.414 | 0.234 |
| Parakeet (par.parfor) | 2.112 | 7.002 | 0.368 | 0.217 |
| Parakeet (comprehension) | 2.158 | 6.927 | 0.380 | 0.227 |
| PyTorch (eager) | 8.022 | 245.718 | 0.009 | 0.249 |
| PyTorch (torch.compile) | 1.645 | 3.479 | 0.705 | 0.755 |
| JAX (jit) | 8.842 | 320.565 | 0.100 | 0.360 |
| Parakeet (loop, 1T) | Not run on this backend | 63.793 | — | 0.272 |
| NumPy (slicing) | — | 511.273 | — | 0.543 |
| Numba (parallel) | — | 5.220 | — | 0.429 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 209.630 | 197.601 | 407.230 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 200.952 | 161.211 | 362.163 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 208.410 | 165.874 | 374.284 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 224.273 | 0.000 | 224.273 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 208.137 | 0.000 | 208.137 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 217.729 | 0.000 | 217.729 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 204.024 | 0.000 | 204.024 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.161 | 14.919 | 0.367 | 0.008 |
| Parakeet (SciPy lfilter) | 64.194 | 16.394 | 0.443 | 0.152 |
| PyTorch (parallel scan) | 2.104 | 42.569 | 0.080 | 0.036 |
| PyTorch (torch.compile) | 1.604 | 19.410 | 1.570 | 1.491 |
| JAX (associative_scan) | 3.836 | 85.671 | 2.025 | 0.612 |
| Parakeet (1T) | Not run on this backend | 169.618 | — | 0.286 |
| SciPy (lfilter) | — | 222.123 | — | 0.222 |
| Numba (1T) | — | 153.072 | — | 0.261 |
| Numba (parallel) | — | 101.567 | — | 0.992 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 154.061 | 208.040 | 362.101 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 162.111 | 202.264 | 364.375 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 141.386 | 0.000 | 141.386 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 115.400 | 0.000 | 115.400 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.917 | 29.916 | 1.097 | 0.472 |
| Parakeet (comprehension) | 2.931 | 30.633 | 0.937 | 0.470 |
| PyTorch (cdist + scatter) | 4.940 | 187.134 | 0.028 | 0.196 |
| PyTorch (torch.compile) | 2.075 | 127.217 | 1.956 | 1.722 |
| JAX (jit) | 4.941 | 41.201 | 0.616 | 0.088 |
| Parakeet (loop, 1T) | Not run on this backend | 405.393 | — | 0.658 |
| NumPy (matmul + add.at) | — | 690.017 | — | 0.682 |
| Numba (parallel) | — | 49.496 | — | 2.323 |
| scikit-learn (KMeans, 1 iter) | — | 154.906 | — | 0.172 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 483.370 | 604.469 | 1,087.839 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 469.086 | 458.322 | 927.408 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 437.673 | 0.000 | 437.673 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 436.910 | 0.000 | 436.910 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 248.279 | 0.000 | 248.279 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.9/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.797 | 0.457 | 0.557 | 0.279 |
| Parakeet (Biotite sequences to score) | 14.206 | 2.367 | 0.815 | 0.388 |
| CuPy RawKernel (Gotoh affine DP) | 6.378 | — | 0.109 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.941 | — | 0.587 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.776 | — | 0.705 |
| Biopython (C PairwiseAligner) | — | 13.347 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.398 | — | 0.023 |
| parasail (C SIMD) | — | 9.583 | — | 0.010 |
| Numba (parallel) | — | 5.995 | — | 1.157 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 352.646 | 188.846 | 541.491 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 487.555 | 306.054 | 793.609 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 277.175 | 0.000 | 277.175 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 584.706 | 0.000 | 584.706 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 686.143 | 0.000 | 686.143 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 383.472 | 0.000 | 383.472 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.580 | 0.303 | 0.656 | 0.436 |
| Parakeet (list[str] to result) | 2.251 | 0.743 | 0.749 | 0.215 |
| Parakeet (pandas Arrow strings to result) | 2.237 | 0.761 | 0.564 | 0.213 |
| CuPy RawKernel (Myers 64-bit) | 0.261 | — | 0.159 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.846 | — | 0.173 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.752 | — | 0.170 |
| edlib (C++ Myers) | — | 6.313 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.814 | — | 0.005 |
| Numba (parallel) | — | 5.999 | — | 1.573 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 451.561 | 191.957 | 643.518 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 390.038 | 349.669 | 739.708 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 524.428 | 30.853 | 555.280 | 1 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 331.157 | 0.000 | 331.157 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 166.974 | 0.000 | 166.974 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 165.920 | 0.000 | 165.920 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 212.639 | 0.000 | 212.639 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 210.163 | 0.000 | 210.163 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.215 | 1.270 | 1.107 | 0.929 |
| PyTorch (float32) | 0.893 | 7.638 | 0.136 | 0.008 |
| PyTorch (torch.compile float32) | 0.831 | 3.141 | 3.086 | 2.071 |
| JAX (jit float32) | 0.387 | 12.535 | 1.604 | 0.074 |
| Parakeet (tiled, 1T) | Not run on this backend | 13.272 | — | 0.342 |
| Parakeet (naive loop, 1T) | Not run on this backend | 22.749 | — | 0.142 |
| RDKit (C++ BulkTanimoto) | — | 288.173 | — | 0.286 |
| Numba (parallel) | — | 5.993 | — | 0.677 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 383.103 | 718.186 | 1,101.289 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 925.580 | 0.000 | 925.580 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 327.485 | 0.000 | 327.485 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 118.143 | 0.000 | 118.143 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.608 | 0.412 | 5.063 | 2.362 |
| Parakeet (comprehension) | 0.665 | 0.444 | 5.136 | 2.245 |
| Parakeet (Biotite atoms to result) | 2.378 | 1.209 | 5.507 | 2.378 |
| PyTorch (batched SVD) | 2.418 | 7.530 | 0.886 | 0.029 |
| JAX (jit batched SVD) | 1.447 | 3.458 | 0.877 | 0.131 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.086 | — | 1.666 |
| NumPy (batched SVD) | — | 25.202 | — | 0.028 |
| Biotite (batched f32) | — | 22.767 | — | 0.025 |
| Numba (parallel) | — | 0.323 | — | 3.328 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,749.488 | 3,292.858 | 5,042.347 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,831.005 | 3,285.561 | 5,116.566 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,181.280 | 3,298.148 | 5,479.429 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,358.838 | 0.000 | 2,358.838 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,242.858 | 0.000 | 2,242.858 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,651.691 | 0.000 | 1,651.691 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,372.940 | 0.000 | 2,372.940 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.442 | 4.879 | 0.457 | 0.221 |
| PyTorch (scatter_add) | 0.290 | 19.064 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.416 | 26.216 | 0.064 | 0.062 |
| Parakeet (scatter, 1T) | Not run on this backend | 38.263 | — | 0.178 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.678 | — | 0.159 |
| NumPy (6× bincount) | — | 46.005 | — | 0.050 |
| Numba (1T) | — | 19.718 | — | 0.220 |
| Numba (parallel) | — | 12.561 | — | 1.750 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 246.634 | 205.109 | 451.743 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 211.988 | 0.000 | 211.988 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 132.788 | 0.000 | 132.788 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 130.598 | 0.000 | 130.598 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.139 | 0.609 | 0.546 | 0.274 |
| Parakeet (par.parfor) | 0.143 | 0.461 | 0.397 | 0.208 |
| Parakeet (NumPy) | 0.325 | 0.999 | 1.709 | 0.852 |
| Parakeet (Biotite atoms to result) | 2.820 | 1.951 | 2.334 | 1.186 |
| PyTorch (vectorized) | 0.511 | 210.250 | 0.006 | 0.134 |
| PyTorch (torch.compile) | 0.130 | 0.403 | 1.920 | 1.612 |
| JAX (jit) | 0.227 | 2.523 | 0.422 | 0.529 |
| Parakeet (loop, 1T) | Not run on this backend | 11.155 | — | 0.208 |
| NumPy (broadcast) | — | 38.351 | — | 0.045 |
| Biotite (dihedral) | — | 38.966 | — | 0.041 |
| Numba (parallel) | — | 0.365 | — | 0.789 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 374.653 | 164.021 | 538.674 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 259.021 | 131.867 | 390.888 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,158.961 | 536.106 | 1,695.068 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,593.963 | 721.479 | 2,315.442 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 205.896 | 0.000 | 205.896 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 271.700 | 0.000 | 271.700 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 848.855 | 0.000 | 848.855 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 195.773 | 0.000 | 195.773 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,181.016 | 0.000 | 1,181.016 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.973 | 0.960 | 0.596 | 0.226 |
| Parakeet (filter_pairs) | 2.007 | 1.772 | 0.622 | 0.211 |
| Parakeet (Biotite atoms to result) | 4.176 | 2.270 | 0.520 | 0.273 |
| PyTorch (cdist + nonzero) | 1.105 | 93.159 | 0.044 | 0.090 |
| JAX (jit pairwise + nonzero) | 6.896 | 222.716 | 1.262 | 0.542 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.683 | — | 0.973 |
| Parakeet (loop, 1T) | Not run on this backend | 18.341 | — | 0.208 |
| SciPy (cKDTree.query_pairs) | — | 5.366 | — | 0.006 |
| Biotite (CellList) | — | 6.637 | — | 0.010 |
| Numba (parallel O(N^2)) | — | 4.184 | — | 0.994 |
| SciPy (cdist full matrix) | — | 106.711 | — | 0.107 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 274.579 | 315.691 | 590.270 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 325.818 | 289.707 | 615.524 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 317.162 | 192.093 | 509.255 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 970.769 | 0.000 | 970.769 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 223.930 | 0.000 | 223.930 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 207.976 | 0.000 | 207.976 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 188.523 | 0.000 | 188.523 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 267.390 | 0.000 | 267.390 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 14.998 | 4.886 | 0.912 | 0.574 |
| Parakeet (FASTQ text pairs to result) | 21.806 | 8.979 | 0.769 | 0.568 |
| CuPy RawKernel (rolling 21-mer) | 0.700 | — | 1.227 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 5.579 | — | 0.649 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 39.608 | — | 0.560 |
| Numba (parallel rolling) | — | 90.138 | — | 2.745 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 506.547 | 382.427 | 888.974 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 517.084 | 220.935 | 738.019 | 2 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 564.205 | 0.000 | 564.205 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 639.926 | 0.000 | 639.926 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 507.952 | 0.000 | 507.952 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 555.081 | 0.000 | 555.081 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.458 | 0.570 | 1.139 | 0.493 |
| Parakeet (list[str] to result) | 8.373 | 1.613 | 0.379 | 0.184 |
| CuPy RawKernel (unitig scoring) | 3.327 | — | 0.225 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.746 | — | 0.413 |
| Numba (same unitig scoring, parallel) | — | 0.255 | — | 0.000 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 664.770 | 453.796 | 1,118.565 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 186.319 | 179.782 | 366.100 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 488.416 | 0.000 | 488.416 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 398.310 | 0.000 | 398.310 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 180.477 | 0.000 | 180.477 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 11.060 | 5.804 | 1.591 | 0.840 |
| Parakeet (list[str] to abundance) | 29.205 | 17.832 | 1.271 | 0.924 |
| CuPy RawKernel (rolling EC + EM) | 4.944 | — | 1.167 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 67.192 | — | 0.601 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 71.269 | — | 0.766 |
| Numba (parallel EC + EM) | — | 9.859 | — | 3.832 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 887.440 | 679.465 | 1,566.905 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 853.615 | 364.349 | 1,217.964 | 7 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 831.078 | 0.000 | 831.078 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 527.282 | 0.000 | 527.282 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 688.930 | 0.000 | 688.930 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 899.333 | 0.000 | 899.333 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.190 | 1.395 | 2.827 | 1.038 |
| CuPy RawKernel (partition + assemble + translate) | 9.898 | — | 0.427 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.423 | — | 1.445 |
| Parakeet (1T) | Not run on this backend | 21.704 | — | 0.024 |
| Numba (parallel, 32T) | — | 42.008 | — | 9.694 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,866.271 | — | 1.885 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,745.702 | 667.483 | 2,413.186 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,331.665 | 0.000 | 1,331.665 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,031.586 | 0.000 | 1,031.586 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 0.716 | 2.402 | 0.967 | 0.526 |
| Parakeet (pandas, dense keys) | 0.767 | 3.101 | 0.763 | 0.495 |
| Parakeet (SeriesGroupBy .agg) | 0.778 | 4.699 | 0.391 | 0.384 |
| Parakeet (pandas, dynamic keys) | 2.649 | 5.118 | 1.884 | 0.749 |
| Parakeet (direct pd.DataFrame) | 21.868 | 5.684 | 1.058 | 0.692 |
| cuDF (GPU) | 9.803 | — | 0.121 | — |
| pandas (eager) | — | 144.679 | — | 0.148 |
| Polars | — | 18.889 | — | 0.037 |
| DuckDB | — | 6.370 | — | 0.012 |
| Numba (parallel) | — | 17.992 | — | 1.820 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 528.208 | 423.202 | 951.410 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 382.047 | 373.957 | 756.003 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 382.220 | 1.054 | 383.275 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 711.598 | 1,154.850 | 1,866.449 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 713.016 | 309.378 | 1,022.394 | 14 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 417.091 | 0.000 | 417.091 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 489.173 | 0.000 | 489.173 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 377.086 | 0.000 | 377.086 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 735.077 | 0.000 | 735.077 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 681.304 | 0.000 | 681.304 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.741 | 7.880 | 2.359 | 1.836 |
| Parakeet (direct pd.DataFrame) | 30.555 | 8.353 | 1.381 | 1.161 |
| cuDF (GPU) | 7.812 | — | 0.016 | — |
| pandas (eager) | — | 202.399 | — | 0.214 |
| Polars | — | 22.201 | — | 0.026 |
| DuckDB | — | 6.960 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,149.180 | 1,181.299 | 2,330.478 | 6 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 918.498 | 406.417 | 1,324.914 | 21 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,819.862 | 0.000 | 1,819.862 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,145.679 | 0.000 | 1,145.679 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 34.907 | 5.341 | 1.406 | 0.740 |
| Parakeet (direct pd.DataFrame) | 51.555 | 7.184 | 1.047 | 0.734 |
| cuDF (GPU) | 18.192 | — | 0.053 | — |
| pandas (eager) | — | 61.941 | — | 0.069 |
| Polars | — | 20.706 | — | 0.048 |
| DuckDB | — | 4.719 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 834.071 | 466.330 | 1,300.401 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 831.181 | 94.885 | 926.066 | 22 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 724.688 | 0.000 | 724.688 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 717.411 | 0.000 | 717.411 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.470 | 9.557 | 0.308 | 0.177 |
| Parakeet (direct pd.DataFrame) | 22.431 | 10.235 | 0.257 | 0.174 |
| pandas (eager) | — | 39.796 | — | 0.049 |
| Polars | — | 20.277 | — | 0.028 |
| DuckDB | — | 34.406 | — | 0.062 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 207.516 | 94.027 | 301.543 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 207.728 | 0.387 | 208.115 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 164.597 | 0.000 | 164.597 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 160.595 | 0.000 | 160.595 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.846 | 3.552 | 1.230 | 0.508 |
| Parakeet (direct pd.Series) | 34.449 | 3.752 | 0.662 | 0.504 |
| cuDF (GPU) | 9.752 | — | 0.077 | — |
| pandas (eager) | — | 207.557 | — | 0.213 |
| Polars | — | 97.790 | — | 0.140 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 451.296 | 770.128 | 1,221.424 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 458.145 | 95.432 | 553.577 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 499.263 | 0.000 | 499.263 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 494.995 | 0.000 | 494.995 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.031 | 11.105 | 1.181 | 0.434 |
| Parakeet (direct pd.Series) | 43.498 | 11.182 | 0.623 | 0.427 |
| cuDF (GPU) | 18.578 | — | 4.436 | — |
| pandas (eager) | — | 339.561 | — | 0.337 |
| Polars | — | 68.318 | — | 0.079 |
| Numba (1T) | — | 79.704 | — | 0.266 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 332.202 | 834.485 | 1,166.687 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 336.917 | 141.404 | 478.322 | 1 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 415.311 | 0.000 | 415.311 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 406.528 | 0.000 | 406.528 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.412 | 1.408 | 0.366 | 0.207 |
| Parakeet (direct pd.Series Arrow) | 10.625 | 1.596 | 0.258 | 0.211 |
| cuDF (GPU) | 2.420 | — | 0.014 | — |
| pandas (eager, object str) | — | 87.903 | — | 0.093 |
| pandas (eager, pyarrow str) | — | 91.614 | — | 0.099 |
| Polars | — | 101.926 | — | 0.113 |
| PyArrow (compute) | — | 85.307 | — | 0.087 |
| DuckDB | — | 81.422 | — | 0.081 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 237.088 | 123.393 | 360.481 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 240.321 | 0.416 | 240.737 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 202.796 | 0.000 | 202.796 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 206.942 | 0.000 | 206.942 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 39.922 | 26.511 | 1.141 | 0.631 |
| Parakeet (direct pd.Series Float64) | 58.968 | 30.196 | 0.818 | 0.788 |
| cuDF (GPU) | 8.722 | — | 0.020 | — |
| pandas (eager) | — | 297.139 | — | 0.299 |
| Polars | — | 64.499 | — | 0.087 |
| DuckDB | — | 110.050 | — | 0.140 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 615.600 | 461.001 | 1,076.601 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 610.488 | 107.899 | 718.387 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 596.396 | 0.000 | 596.396 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 750.966 | 0.000 | 750.966 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.603 | 7.383 | 0.402 | 0.222 |
| Parakeet (direct pd.DataFrame) | 18.581 | 7.930 | 0.258 | 0.220 |
| cuDF (GPU) | 12.793 | — | 0.605 | — |
| pandas (eager) | — | 223.435 | — | 0.227 |
| Polars | — | 269.711 | — | 0.287 |
| DuckDB | — | 9.271 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 232.314 | 163.240 | 395.554 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 231.501 | 0.499 | 232.000 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 211.529 | 0.000 | 211.529 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 210.211 | 0.000 | 210.211 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.219 | 0.610 | 0.258 | 0.139 |
| PyTorch (eager) | 0.756 | 25.879 | 0.048 | 0.059 |
| PyTorch (torch.compile) | 0.141 | 8.985 | 3.452 | 2.282 |
| JAX (jit) | 0.243 | 1.708 | 0.281 | 0.036 |
| Python class + NumPy (eager) | — | 81.370 | — | 0.083 |
| Numba (parallel) | — | 5.988 | — | 0.372 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 153.010 | 101.326 | 254.336 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 135.702 | 0.000 | 135.702 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.376 | 2.022 | 0.219 | 0.106 |
| Parakeet (Alphabet LUT) | 0.411 | 1.116 | 0.226 | 0.143 |
| Parakeet (loop) | 0.190 | 0.421 | 0.223 | 0.147 |
| PyTorch (eager) | 0.988 | 43.226 | 0.059 | 0.063 |
| PyTorch (torch.compile) | 0.189 | 8.941 | 0.423 | 0.764 |
| JAX (jit) | 0.160 | 48.405 | 0.181 | 0.063 |
| NumPy (broadcast) | — | 54.060 | — | 0.053 |
| Numba (parallel) | — | 5.995 | — | 0.347 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 125.099 | 90.458 | 215.557 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 140.887 | 81.944 | 222.831 | 0 | 0 |
    | Parakeet (loop) | A100 | 124.746 | 94.881 | 219.627 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 103.309 | 0.000 | 103.309 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 140.438 | 0.000 | 140.438 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 145.853 | 0.000 | 145.853 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.171 | 3.281 | 1.960 | 1.169 |
| Parakeet (native pandas inputs) | 6.513 | 3.412 | 0.008 | 0.004 |
| cuDF (GPU) | 22.804 | — | 0.027 | — |
| pandas (eager) | — | 3.035 | — | 0.004 |
| Polars | — | 6.636 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,082.518 | 843.190 | 1,925.707 | 9 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,162.612 | 0.000 | 1,162.612 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.027 | 0.343 | 0.278 | 0.157 |
| Parakeet (native pandas inputs) | 9.191 | 0.529 | 0.012 | 0.001 |
| cuDF (GPU) | 26.958 | — | 0.027 | — |
| pandas (eager) | — | 9.403 | — | 0.015 |
| Polars | — | 1.389 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 205.568 | 60.226 | 265.794 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 154.769 | 0.000 | 154.769 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.406 | 1.992 | 0.474 | 0.161 |
| Parakeet (native pandas input) | 22.701 | 2.679 | 0.033 | 0.003 |
| cuDF (GPU) | 4.168 | — | 0.006 | — |
| pandas (eager) | — | 63.011 | — | 0.093 |
| Polars | — | 3.512 | — | 0.006 |
| DuckDB | — | 11.906 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 217.396 | 250.086 | 467.482 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 156.095 | 0.000 | 156.095 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.591 | 0.391 | 0.578 | 0.414 |
| Parakeet (native categorical input) | 5.420 | 0.642 | 0.021 | 0.001 |
| cuDF (GPU) | 5.530 | — | 0.010 | — |
| pandas (eager) | — | 33.331 | — | 0.038 |
| Polars | — | 0.855 | — | 0.002 |
| DuckDB | — | 19.806 | — | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 414.713 | 141.410 | 556.123 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 410.412 | 0.000 | 410.412 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.252 | 0.523 |
| Parakeet (comprehension) | 0.281 | 0.297 |
| Parakeet (par.* combinators) | 0.221 | 0.302 |
| Parakeet (par.map) | 0.250 | 0.296 |
| Parakeet (for loop) | 0.315 | 0.301 |
| Numba (parallel) | 0.084 | 0.735 |
| Faiss (IndexFlatL2) | 0.051 | 0.001 |
| SciPy (cKDTree) | 2.079 | 0.003 |
| scikit-learn (brute) | 3.388 | 0.011 |
| PyKeOps | 0.074 | 5.397 |
| NumPy | 7.149 | 0.009 |
| PyTorch (cdist) | 74.274 | 0.076 |
| torch.compile | 0.117 | 3.129 |
| PyTorch (blocked GEMM) | 65.852 | 0.057 |
| torch.compile (blocked GEMM) | 14.997 | 0.122 |
| JAX jit (blocked GEMM) | 0.312 | 0.075 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 413.507 | 0.000 | 413.507 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 294.789 | 0.000 | 294.789 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 300.049 | 0.000 | 300.049 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 294.225 | 0.000 | 294.225 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 299.738 | 0.000 | 299.738 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.940 | 0.713 |
| Parakeet (par.nn helpers) | 0.990 | 1.054 |
| Parakeet (comprehension) | 1.140 | 0.738 |
| Parakeet (par.* combinators) | 0.991 | 0.707 |
| Parakeet (for loop) | 0.652 | 0.214 |
| Numba (parallel) | 0.227 | 1.187 |
| PyKeOps | 0.179 | 5.452 |
| SciPy (cdist) | 1.327 | 0.004 |
| NumPy | 7.798 | 0.008 |
| PyTorch (cdist) | 88.018 | 0.098 |
| torch.compile | 20.996 | 1.024 |
| PyTorch (blocked GEMM) | 82.525 | 0.091 |
| torch.compile (blocked GEMM) | 20.996 | 0.151 |
| JAX jit (blocked GEMM) | 0.769 | 0.054 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 709.832 | 0.000 | 709.832 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 1,051.277 | 0.000 | 1,051.277 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 735.304 | 0.000 | 735.304 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 704.221 | 0.000 | 704.221 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 212.274 | 0.000 | 212.274 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.009 | 0.033 |
| Parakeet (comprehension) | 1.258 | 0.002 |
| Parakeet (par.* combinators) | 1.058 | 0.002 |
| Parakeet (par.map) | 0.892 | 0.002 |
| Parakeet (for loop) | 0.927 | 0.001 |
| Numba (parallel) | 11.067 | 0.007 |
| Faiss (IndexFlatL2) | 8.995 | 0.009 |
| SciPy (cKDTree) | 9.029 | 0.010 |
| scikit-learn (brute) | 133.272 | 0.118 |
| PyKeOps | 2.367 | 5.409 |
| NumPy | 307.529 | 0.310 |
| PyTorch (cdist) | 96.461 | 0.073 |
| torch.compile | 0.587 | 0.897 |
| PyTorch (blocked GEMM) | 336.964 | 0.282 |
| torch.compile (blocked GEMM) | 119.998 | 0.965 |
| JAX jit (blocked GEMM) | 3.577 | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.400 | 0.000 | 30.400 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.755 | 0.005 |
| Parakeet (par.nn helpers) | 3.230 | 0.004 |
| Parakeet (comprehension) | 3.618 | 0.004 |
| Parakeet (par.* combinators) | 3.202 | 0.004 |
| Parakeet (for loop) | 3.602 | 0.004 |
| Numba (parallel) | 13.800 | 0.010 |
| PyKeOps | 4.629 | 5.463 |
| SciPy (cdist) | 75.051 | 0.074 |
| NumPy | 328.079 | 0.328 |
| PyTorch (cdist) | 96.722 | 0.156 |
| torch.compile | 44.797 | 1.023 |
| PyTorch (blocked GEMM) | 384.629 | 0.382 |
| torch.compile (blocked GEMM) | 143.997 | 1.126 |
| JAX jit (blocked GEMM) | 4.729 | 0.064 |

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
| Parakeet (NumPy broadcast) | 1.081 | 0.605 |
| Parakeet (par.nn helpers) | 1.364 | 0.917 |
| Parakeet (par.* combinators) | 1.380 | 0.758 |
| Numba (parallel) | 6.326 | 0.943 |
| NumPy | 6.347 | 0.039 |
| PyTorch SDPA | 137.196 | 0.363 |
| torch.compile | 202.158 | 0.239 |
| JAX jit (causal SDPA) | 1.234 | 0.070 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 602.340 | 0.000 | 602.340 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 914.540 | 0.000 | 914.540 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 754.987 | 0.000 | 754.987 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.748 | 0.409 |
| Parakeet (par.nn helpers) | 2.585 | 0.403 |
| Parakeet (par.* combinators) | 1.679 | 0.519 |
| Numba (parallel) | 12.001 | 0.575 |
| NumPy | 2.433 | 0.006 |
| PyTorch (cross_entropy) | 0.167 | 0.001 |
| torch.compile | 0.384 | 1.035 |
| JAX jit (blocked logsumexp) | 1.800 | 0.075 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 405.486 | 0.000 | 405.486 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 399.773 | 0.000 | 399.773 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 515.542 | 0.000 | 515.542 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.207 | 0.258 |
| Parakeet (comprehension) | 0.175 | 0.246 |
| Parakeet (NumPy broadcast) | 0.183 | 0.254 |
| Parakeet (for loop) | 0.181 | 0.247 |
| Numba (parallel) | 0.140 | 1.321 |
| Numba (serial) | 0.281 | 0.304 |
| NumPy | 0.756 | 0.001 |
| PyTorch (scatter_add) | 0.647 | 0.001 |
| torch.compile | 0.619 | 0.883 |
| JAX jit (segment sum) | 0.451 | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 256.061 | 0.000 | 256.061 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 243.974 | 0.000 | 243.974 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 251.798 | 0.000 | 251.798 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 245.225 | 0.000 | 245.225 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.9 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`d91337bc7ed6`](https://github.com/iskandr/parakeet/commit/d91337bc7ed6fab8abe91c6f5f9dffe31102c890).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.9/benchmarks)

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
| Parakeet (planned) | 0.162 | 0.525 | 0.885 | 0.889 |
| Parakeet (source order) | 0.168 | 0.538 | 0.354 | 0.130 |
| JAX jit (factored) | 0.194 | 1.598 | 0.203 | 0.050 |
| PyTorch (factored) | 0.102 | 0.180 | 0.069 | 0.002 |
| PyTorch (torch.compile) | 0.108 | 0.206 | 3.050 | 2.176 |
| Numba (factored) | — | 11.990 | — | 1.036 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 553.411 | 316.610 | 870.021 | 0 | 0 |
    | Parakeet (source order) | A100 | 347.650 | 0.500 | 348.151 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 772.567 | 0.000 | 772.567 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 126.536 | 0.000 | 126.536 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.109 | 0.091 | 0.652 | 0.245 |
| Parakeet (source order) | 3.476 | 0.189 | 0.514 | 0.118 |
| JAX jit (factored) | 0.170 | 0.193 | 0.151 | 0.038 |
| PyTorch (factored) | 0.068 | 0.094 | 0.029 | 0.001 |
| PyTorch (torch.compile) | 0.071 | 0.101 | 0.551 | 0.842 |
| Numba (parallel) | — | 0.039 | — | 0.610 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 292.932 | 354.426 | 647.357 | 0 | 0 |
    | Parakeet (source order) | A100 | 228.736 | 277.444 | 506.180 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 243.602 | 0.000 | 243.602 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 115.500 | 0.000 | 115.500 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.112 | 0.257 | 1.648 | 1.583 |
| Parakeet (source order) | 5.754 | 1.939 | 0.565 | 0.137 |
| JAX jit (factored) | 0.161 | 0.667 | 0.140 | 0.049 |
| PyTorch (factored) | 0.065 | 0.109 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.035 | 0.412 | 0.694 |
| Numba (parallel) | — | 0.029 | — | 0.804 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,290.684 | 351.758 | 1,642.443 | 0 | 0 |
    | Parakeet (source order) | A100 | 236.422 | 319.253 | 555.675 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,580.722 | 0.000 | 1,580.722 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 133.562 | 0.000 | 133.562 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.568 | 6.330 | 1.334 | 0.382 |
| Parakeet (separate projections) | 1.561 | 6.310 | 1.884 | 0.137 |
| JAX jit (factored) | 1.623 | 22.786 | 7.714 | 0.090 |
| PyTorch (factored) | 1.353 | 12.098 | 0.004 | 0.009 |
| PyTorch (torch.compile) | 1.302 | 11.724 | 0.664 | 0.723 |
| Numba (factored) | — | 21.023 | — | 0.477 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 380.722 | 812.587 | 1,193.308 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 436.782 | 1,434.424 | 1,871.206 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 370.461 | 0.000 | 370.461 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 124.714 | 0.000 | 124.714 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.185 | Not run on this backend | 0.356 | — |
| Parakeet (NVRTC) | 0.191 | Not run on this backend | 0.117 | — |
| JAX jit | 0.185 | 0.560 | 0.144 | 0.017 |
| PyTorch (eager) | 0.292 | 7.115 | 0.013 | 0.007 |
| PyTorch (torch.compile) | 0.106 | 0.519 | 0.562 | 0.758 |
| Parakeet (CPU) | Not run on this backend | 0.630 | — | 0.262 |
| Numba (parallel) | — | 6.183 | — | 0.617 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 204.549 | 147.008 | 351.557 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 16.255 | 98.476 | 114.732 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 259.268 | 0.000 | 259.268 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.988 | 18.855 | 1.079 | 0.694 |
| JAX jit (sorted segment reductions) | 1.240 | 34.306 | 0.382 | 0.266 |
| PyTorch (scatter_reduce + autograd) | 1.669 | 46.614 | 0.136 | 0.095 |
| Numba (parallel) | — | 7.009 | — | 1.518 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 648.528 | 415.002 | 1,063.530 | 0 | 0 |
    | Parakeet | 32-core CPU | 529.393 | 0.000 | 529.393 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.874 | 4.347 | 0.389 | 0.005 |
| JAX jit (rolling hyperplane JVP) | 4.649 | 52.210 | 0.161 | 0.161 |
| PyTorch (rolling hyperplane JVP) | 238.259 | 189.023 | 0.238 | 0.189 |
| Numba (parallel wavefront JVP) | — | 11.195 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 216.515 | 159.597 | 376.112 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.815 | 3.039 | 0.584 | 0.004 |
| JAX jit (rolling hyperplanes) | 5.775 | 16.159 | 0.166 | 0.128 |
| PyTorch (rolling hyperplanes) | 123.214 | 92.305 | 0.216 | 0.128 |
| Numba (parallel wavefront) | — | 5.576 | — | 1.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 368.124 | 199.459 | 567.583 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.143 | 0.241 | 0.629 | 0.435 |
| Parakeet (Arrow input) | 20.598 | 7.014 | 0.467 | 0.274 |
| cuDF (GPU Categorical) | 4.199 | — | 0.037 | — |
| pandas Categorical | — | 1.059 | — | 0.002 |
| PyArrow (compute) | — | 373.229 | — | 0.389 |
| Polars (Categorical) | — | 6.024 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 467.821 | 126.400 | 594.221 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 305.390 | 126.787 | 432.177 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 330.470 | 0.000 | 330.470 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 260.701 | 0.000 | 260.701 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.135 | 0.435 | 0.214 | 0.105 |
| JAX jit (static dictionary) | 0.197 | 0.460 | 0.080 | 0.043 |
| PyTorch (static dictionary) | 0.086 | 2.828 | 0.037 | 0.004 |
| PyTorch (torch.compile) | 0.079 | 5.030 | 2.993 | 2.142 |
| Numba (parallel) | — | 0.074 | — | 0.491 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 141.293 | 69.561 | 210.854 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 102.860 | 0.000 | 102.860 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.385 | 2.332 | 0.425 | 0.330 |
| JAX jit (packed gather) | 0.389 | 9.004 | 0.103 | 0.066 |
| PyTorch (packed gather) | 1.638 | 87.454 | 0.092 | 0.113 |
| PyTorch (torch.compile) | 0.281 | 2.947 | 3.161 | 2.108 |
| Numba (parallel) | — | 5.952 | — | 0.729 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 346.151 | 66.420 | 412.571 | 0 | 0 |
    | Parakeet | 32-core CPU | 217.989 | 0.000 | 217.989 | 0 | 0 |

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
| Parakeet | 0.323 | 2.580 | 2.571 | 0.759 |
| PyTorch matmul | 0.055 | 3,249.712 | 0.156 | 3.266 |
| torch.compile | 0.129 | 3,154.609 | 0.136 | 3.477 |
| JAX (jit) | 0.161 | 1.944 | 1.315 | 0.032 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 602.239 | 1,776.558 | 2,378.797 | 0 | 0 |
    | Parakeet | 32-core CPU | 753.711 | 0.000 | 753.711 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.334 | 0.804 | 2.413 | 0.581 |
| PyTorch matmul | 0.097 | 113.696 | 0.001 | 0.113 |
| torch.compile | 0.116 | 113.427 | 0.161 | 0.231 |
| JAX (jit) | 0.154 | 0.890 | 1.153 | 0.028 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 626.348 | 1,770.206 | 2,396.554 | 0 | 0 |
    | Parakeet | 32-core CPU | 577.056 | 0.000 | 577.056 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.365 | 2.960 | 2.471 | 0.219 |
| PyTorch matmul | 0.050 | 3.255 | 0.131 | 0.016 |
| torch.compile | 0.106 | 3.575 | 0.125 | 0.090 |
| JAX (jit) | 0.156 | 1.135 | 1.279 | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 314.406 | 2,009.660 | 2,324.066 | 0 | 0 |
    | Parakeet | 32-core CPU | 214.447 | 0.000 | 214.447 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.336 | 0.706 | 2.354 | 0.414 |
| PyTorch matmul | 0.093 | 0.325 | 0.001 | 0.002 |
| torch.compile | 0.110 | 0.352 | 0.152 | 0.108 |
| JAX (jit) | 0.119 | 0.693 | 1.301 | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 339.980 | 2,004.480 | 2,344.460 | 0 | 0 |
    | Parakeet | 32-core CPU | 411.492 | 0.000 | 411.492 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.832 | 3.792 | 0.003 | 0.380 |
| PyTorch eager | 0.490 | 5.800 | 0.001 | 0.004 |
| torch.compile | 0.441 | 1.480 | 1.353 | 1.681 |
| JAX (jit value_and_grad) | 0.196 | 3.007 | 0.206 | 0.074 |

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
| Parakeet (native module) | 6.769 | 19.107 | 10.823 | 5.213 |
| PyTorch eager | 6.742 | 10.383 | 0.009 | 0.011 |
| torch.compile | 2.883 | 4.704 | 5.418 | 3.869 |
| JAX (jit value_and_grad) | 1.210 | 19.413 | 61.695 | 0.677 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 2,454.413 | 2,454.413 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.499 | 2.864 | 2.364 | 0.772 |
| PyTorch eager | 0.250 | 0.738 | 0.083 | 0.005 |
| torch.compile | 0.275 | 0.854 | 4.115 | 3.023 |
| JAX (jit) | 0.397 | 1.026 | 8.937 | 0.037 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,631.485 | 630.786 | 2,262.271 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 656.531 | 0.000 | 656.531 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.665 | 6.332 | 0.828 | 0.618 |
| Parakeet (resident arrays) | 0.286 | 6.068 | 0.256 | 0.360 |
| xarray with CuPy | 0.776 | — | 0.299 | — |
| JAX (jit) | 0.212 | 37.760 | 0.433 | 0.089 |
| PyTorch (eager) | 0.488 | 14.673 | 0.041 | 0.018 |
| PyTorch (torch.compile) | 0.126 | 0.737 | 3.943 | 2.339 |
| xarray with NumPy | — | 69.781 | — | 0.071 |
| Numba (parallel) | — | 2.833 | — | 0.868 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 468.922 | 330.087 | 799.009 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 252.065 | 0.439 | 252.505 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 494.203 | 0.000 | 494.203 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 352.253 | 0.000 | 352.253 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.858 | 2.077 | 0.911 | 0.572 |
| Parakeet (resident arrays) | 0.197 | 0.172 | 0.339 | 0.207 |
| xarray with CuPy | 1.373 | — | 0.160 | — |
| JAX (jit) | 0.121 | 1.572 | 0.279 | 0.040 |
| PyTorch (eager) | 0.148 | 0.739 | 0.077 | 0.002 |
| PyTorch (torch.compile) | 0.072 | 0.857 | 1.230 | 0.824 |
| xarray with NumPy | — | 28.591 | — | 0.042 |
| Numba (parallel) | — | 0.024 | — | 0.581 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 389.664 | 512.297 | 901.961 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 187.641 | 148.068 | 335.708 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 565.184 | 0.000 | 565.184 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 205.969 | 0.000 | 205.969 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.468 | 0.611 | 0.453 | 0.273 |
| CuPy sparse | 1.112 | — | 0.915 | — |
| PyTorch (sparse CSR) | 0.322 | 0.440 | 0.079 | 0.005 |
| JAX (jit segment_sum) | 1.071 | 26.438 | 0.124 | 0.095 |
| SciPy sparse | — | 44.367 | — | 0.045 |
| Numba (parallel) | — | 0.328 | — | 1.112 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 295.199 | 150.421 | 445.620 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 269.278 | 0.000 | 269.278 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.581 | 1.741 | 0.616 | 0.327 |
| CuPy | 2.259 | — | 1.857 | — |
| Parakeet (Arrow batch to result) | 6.740 | 4.797 | 0.010 | 0.006 |
| PyTorch (eager) | 1.130 | 2.689 | 0.118 | 0.006 |
| JAX (jit) | 0.282 | 2.264 | 0.385 | 0.165 |
| NumPy | — | 4.482 | — | 0.008 |
| Numba (parallel) | — | 4.054 | — | 1.385 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 340.170 | 266.366 | 606.536 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 320.353 | 0.000 | 320.353 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.321 | 3.441 | 4.739 | 1.008 |
| CuPy | 1.960 | — | 0.927 | — |
| PyTorch (unique + bincount) | 2.364 | 4.105 | 0.143 | 0.009 |
| JAX (jit sort + segment_sum) | 1.624 | 7.654 | 0.166 | 0.089 |
| NumPy | — | 33.301 | — | 0.037 |
| Numba (parallel) | — | 0.239 | — | 2.076 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 790.107 | 578.824 | 1,368.931 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 897.321 | 0.000 | 897.321 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.304 | 1.351 | 2.232 | 1.058 |
| CuPy | 1.071 | — | 1.766 | — |
| PyTorch (eager) | 0.674 | 18.352 | 0.188 | 0.018 |
| JAX (jit) | 7.470 | 16.060 | 1.823 | 0.728 |
| NumPy | — | 64.458 | — | 0.071 |
| Numba (parallel) | — | 23.965 | — | 1.728 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,145.465 | 1,064.254 | 2,209.720 | 0 | 0 |
    | Parakeet | 32-core CPU | 943.633 | 0.000 | 943.633 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.373 | 1.290 | 0.947 | 0.707 |
| CuPy | 0.554 | — | 1.080 | — |
| PyTorch (autograd) | 1.067 | 1.124 | 0.109 | 0.004 |
| JAX (jit value_and_grad) | 0.152 | 0.490 | 0.253 | 0.074 |
| NumPy | — | 3.043 | — | 0.003 |
| Numba (parallel) | — | 0.059 | — | 1.387 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 465.855 | 473.199 | 939.054 | 0 | 0 |
    | Parakeet | 32-core CPU | 702.533 | 0.000 | 702.533 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.216 | 0.762 | 1.621 | 0.489 |
| CuPy | 0.338 | — | 0.341 | — |
| PyTorch (eager) | 0.238 | 0.556 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.074 | 11.994 | 4.035 | 2.365 |
| JAX (jit) | 0.131 | 0.446 | 0.092 | 0.047 |
| NumPy | — | 1.987 | — | 0.002 |
| Numba (parallel) | — | 0.041 | — | 0.641 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,453.796 | 161.001 | 1,614.797 | 2 | 0 |
    | Parakeet | 32-core CPU | 486.411 | 0.000 | 486.411 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.408 | 1.683 | 1.019 | 0.744 |
| CuPy | 0.979 | — | 0.002 | — |
| PyTorch (autograd) | 1.306 | 1.846 | 0.003 | 0.118 |
| JAX (jit value_and_grad) | 0.160 | 1.036 | 0.164 | 0.083 |
| NumPy | — | 5.484 | — | 0.006 |
| Numba (parallel) | — | 0.082 | — | 1.139 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 624.579 | 386.154 | 1,010.733 | 5 | 0 |
    | Parakeet | 32-core CPU | 740.222 | 0.000 | 740.222 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.212 | 0.388 | 1.157 | 0.232 |
| CuPy | 0.130 | — | 0.357 | — |
| PyTorch (eager) | 0.105 | 0.289 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.106 | 0.080 | 0.714 | 0.742 |
| JAX (jit) | 0.106 | 0.134 | 0.397 | 0.036 |
| NumPy | — | 1.628 | — | 0.002 |
| Numba (parallel) | — | 23.992 | — | 2.621 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 336.937 | 730.955 | 1,067.892 | 0 | 0 |
    | Parakeet | 32-core CPU | 228.749 | 0.000 | 228.749 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.359 | 0.037 | 0.259 | 0.140 |
| RDKit bulk (CPU) | 0.140 | 0.092 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.309 | 0.422 | 0.033 | 0.001 |
| PyTorch (torch.compile) | 0.057 | 0.078 | 0.808 | 0.995 |
| JAX (jit popcount) | 0.098 | 0.032 | 0.072 | 0.054 |
| Numba (parallel) | — | 0.014 | — | 0.540 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 176.522 | 79.518 | 256.039 | 0 | 0 |
    | Parakeet | 32-core CPU | 138.553 | 0.000 | 138.553 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.839 | 30.277 | 0.051 | 0.033 |
| RDKit parse and bulk (CPU) | 30.679 | 19.317 | 0.031 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.9/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.256 | 2.020 | 0.602 | 0.424 |
| JAX ragged_dot | 1.081 | 34.806 | 7.322 | 0.089 |
| PyTorch (grouped matmul) | 1.912 | 2.598 | 0.032 | 0.014 |
| Numba (parallel) | — | 2.819 | — | 0.798 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 438.223 | 150.854 | 589.077 | 0 | 0 |
    | Parakeet | 32-core CPU | 290.225 | 0.000 | 290.225 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.212 | 0.290 | 0.257 | 0.157 |
| CuPy | 0.586 | — | 0.653 | — |
| PyTorch (eager) | 0.458 | 9.121 | 0.110 | 0.011 |
| PyTorch (torch.compile) | 0.334 | 5.817 | 3.390 | 2.488 |
| JAX (jit) | 0.312 | 4.977 | 0.135 | 0.064 |
| NumPy | — | 15.628 | — | 0.017 |
| Numba (parallel) | — | 0.133 | — | 0.611 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 184.676 | 67.372 | 252.047 | 0 | 0 |
    | Parakeet | 32-core CPU | 154.354 | 0.000 | 154.354 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.198 | 0.180 | 0.227 | 0.124 |
| CuPy | 0.396 | — | 0.218 | — |
| PyTorch (eager) | 0.288 | 5.459 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.319 | 5.427 | 0.296 | 0.681 |
| JAX (jit) | 0.269 | 4.082 | 0.056 | 0.046 |
| NumPy | — | 6.483 | — | 0.007 |
| Numba (parallel) | — | 0.158 | — | 0.345 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 152.886 | 70.713 | 223.598 | 0 | 0 |
    | Parakeet | 32-core CPU | 122.557 | 0.000 | 122.557 | 0 | 0 |

<!-- end measurements -->
