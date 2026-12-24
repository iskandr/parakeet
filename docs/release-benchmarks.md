# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.7 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.7) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 8.468 | 114.794 | 1.343 | 1.524 |
| Parakeet (comprehension) | 10.010 | 119.221 | 0.346 | 0.696 |
| Parakeet (par.* combinators) | 10.063 | 117.010 | 0.991 | 0.425 |
| Parakeet (par.map) | 10.018 | 115.802 | 0.342 | 0.597 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.974 | 422.577 | 0.190 | 0.483 |
| torch.compile | 5.824 | 226.460 | 8.869 | 16.648 |
| PyTorch (blocked GEMM) | 14.513 | 4,925.149 | 0.016 | 4.912 |
| torch.compile (broadcast) | 18.629 | — | 4.496 | — |
| JAX jit | 32.755 | — | 4.861 | — |
| JAX jit (blocked GEMM) | 8.724 | 175.632 | 2.264 | 0.363 |
| Faiss (IndexFlatL2) | 4.863 | 86.014 | 0.078 | 0.118 |
| PyKeOps | 16.877 | 331.332 | 0.148 | 7.497 |
| Numba (parallel) | — | 480.042 | — | 1.942 |
| SciPy (cKDTree) | — | 991.373 | — | 1.105 |
| scikit-learn (brute) | — | 1,705.881 | — | 1.733 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 418.745 | — | 1.354 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 644.374 | 661.524 | 1,305.899 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 330.431 | 1.310 | 331.741 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 322.960 | 652.875 | 975.835 | 0 | 0 |
    | Parakeet (par.map) | A100 | 325.103 | 1.301 | 326.404 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 777.294 | 0.000 | 777.294 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 573.427 | 0.000 | 573.427 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 305.227 | 0.000 | 305.227 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 475.673 | 0.000 | 475.673 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.597 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.641 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.657 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.710 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.312 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.687 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.520 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.741 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.828 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.916 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.596 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.948 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.383 | 95.117 | 1.927 | 0.910 |
| Parakeet (par.nn helpers) | 12.364 | 96.882 | 0.382 | 0.733 |
| Parakeet (comprehension) | 11.559 | 95.249 | 0.962 | 0.841 |
| Parakeet (par.* combinators) | 11.631 | 95.877 | 0.377 | 0.811 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.452 | 429.913 | 0.032 | 0.490 |
| torch.compile | 3.825 | 186.141 | 4.683 | 1.376 |
| PyTorch (blocked GEMM) | 13.059 | 3,153.893 | 0.024 | 3.281 |
| torch.compile (broadcast) | 9.916 | — | 5.288 | — |
| JAX jit | 20.361 | — | 1.832 | — |
| JAX jit (blocked GEMM) | 6.132 | 236.245 | 2.591 | 0.332 |
| PyKeOps | 11.061 | 287.085 | 0.116 | 5.847 |
| Numba (parallel) | — | 323.723 | — | 1.500 |
| SciPy (cdist) | — | 4,802.101 | — | 4.963 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 326.553 | — | 1.520 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 356.331 | 1,553.935 | 1,910.266 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 363.091 | 1.095 | 364.186 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 240.896 | 705.795 | 946.691 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 359.214 | 1.089 | 360.303 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 802.981 | 0.000 | 802.981 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 636.315 | 0.000 | 636.315 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 744.316 | 0.000 | 744.316 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 711.926 | 0.000 | 711.926 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.493 | 112.204 | 4.225 | 0.748 |
| Parakeet (par.nn helpers) | 5.482 | 111.681 | 0.287 | 0.734 |
| Parakeet (par.* combinators) | 5.499 | 110.185 | 4.259 | 0.894 |
| CuPy | 40.345 | — | 1.108 | — |
| PyTorch SDPA | 3.361 | 8,150.884 | 0.013 | 9.355 |
| torch.compile | 3.427 | 7,886.738 | 0.132 | 8.132 |
| JAX jit | 6.614 | — | 2.694 | — |
| JAX jit (causal SDPA) | 6.599 | 582.048 | 0.684 | 0.492 |
| Numba (parallel) | — | 555.692 | — | 1.817 |
| NumPy | — | 3,835.963 | — | 4.172 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 270.519 | 3,944.438 | 4,214.957 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 272.710 | 3.471 | 276.182 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 360.463 | 3,887.697 | 4,248.160 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 631.117 | 0.000 | 631.117 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 620.586 | 0.000 | 620.586 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 780.858 | 0.000 | 780.858 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 0.771 | 2.772 | 0.726 | 0.263 |
| Parakeet (comprehension) | 0.758 | 2.420 | 0.579 | 0.251 |
| Parakeet (NumPy broadcast) | 0.769 | 2.912 | 0.357 | 0.257 |
| Parakeet (for loop) | 0.796 | 2.317 | 0.460 | 0.250 |
| CuPy | 13.661 | — | 1.112 | — |
| PyTorch (scatter_add) | 10.631 | 38.477 | 0.066 | 0.039 |
| torch.compile | 5.371 | 38.190 | 0.803 | 0.972 |
| JAX jit | 6.879 | — | 0.494 | — |
| JAX jit (segment sum) | 8.640 | 39.126 | 0.422 | 0.100 |
| Numba (parallel) | — | 5.337 | — | 1.377 |
| Numba (serial) | — | 21.760 | — | 0.328 |
| NumPy | — | 60.749 | — | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 303.370 | 415.872 | 719.242 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 285.798 | 287.515 | 573.313 | 0 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 294.457 | 56.821 | 351.278 | 2 | 0 |
    | Parakeet (for loop) | A100 | 282.137 | 171.572 | 453.709 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 258.567 | 0.000 | 258.567 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 246.264 | 0.000 | 246.264 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 252.471 | 0.000 | 252.471 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 245.767 | 0.000 | 245.767 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 692.271 | 53.347 | 2.561 | 1.013 |
| Parakeet (BFS->DFS) | 693.155 | 50.147 | 2.527 | 1.203 |
| XGBoost (CUDA hist, 1 tree) | 9.091 | — | 0.055 | — |
| CatBoost (CUDA, 1 tree) | 1,219.326 | — | 0.358 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 224.561 | — | 0.958 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 211.196 | — | 1.026 |
| CatBoost (CPU, 1 tree) | — | 144.729 | — | 0.203 |
| scikit-learn (HistGB) | — | 387.457 | — | 0.437 |
| LightGBM (1 tree) | — | 10.714 | — | 0.883 |
| XGBoost (hist, 1 tree) | — | 3.484 | — | 0.377 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 916.826 | 335.181 | 1,252.007 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,037.878 | 396.391 | 1,434.270 | 6 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 744.716 | 0.000 | 744.716 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 891.012 | 0.000 | 891.012 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 807.097 | 0.000 | 807.097 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,147.993 | 0.000 | 1,147.993 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 387.017 | 29.819 | 0.449 | 0.031 |
| Parakeet (BFS->DFS) | 386.336 | 28.971 | 0.400 | 0.028 |
| XGBoost (CUDA hist, 1 tree) | 8.691 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,210.148 | — | 0.292 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 117.409 | — | 0.119 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 123.325 | — | 0.141 |
| CatBoost (CPU, 1 tree) | — | 143.108 | — | 0.161 |
| scikit-learn (HistGB) | — | 355.103 | — | 0.174 |
| LightGBM (1 tree) | — | 26.340 | — | 0.136 |
| XGBoost (hist, 1 tree) | — | 3.045 | — | 0.036 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.549 | 180.365 | 3.006 | 0.595 |
| Parakeet (par.nn helpers) | 15.549 | 180.606 | 0.249 | 0.641 |
| Parakeet (par.* combinators) | 12.083 | 183.015 | 0.720 | 0.739 |
| CuPy | 19.304 | — | 0.907 | — |
| PyTorch (cross_entropy) | 6.024 | 221.855 | 0.007 | 0.297 |
| torch.compile | 3.244 | 154.327 | 2.063 | 1.316 |
| JAX jit | 4.390 | — | 2.268 | — |
| JAX jit (blocked logsumexp) | 7.700 | 156.797 | 2.098 | 0.232 |
| Numba (parallel) | — | 823.042 | — | 1.439 |
| NumPy | — | 901.366 | — | 0.973 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,510.711 | 475.353 | 2,986.064 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 229.013 | 0.777 | 229.790 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 269.291 | 434.224 | 703.515 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 404.573 | 0.000 | 404.573 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 400.527 | 0.000 | 400.527 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 523.179 | 0.000 | 523.179 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.254 | 16.840 | 0.523 | 0.123 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.118 | 21.236 | 9.509 | 7.330 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.509 | 24.278 | 6.824 | 7.476 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.313 | Not run on this backend | 10.922 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.584 | Not run on this backend | 8.159 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.336 | 12.548 | 16.813 | 22.410 | 7.6e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.382 | — | 6.146 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 4.475 | — | 10.461 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.363 | 16.505 | 59.979 | 0.583 | 1e-07 | 9.9e-08 | — |
| JAX jit TF32 | 1.967 | — | 18.389 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,292.249 | 3,882.659 | 9,174.907 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,636.806 | 2,009.898 | 6,646.704 | 19 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,308.780 | 8,422.407 | 10,731.187 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,583.898 | 5,401.498 | 7,985.396 | 49 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 7,278.443 | 0.000 | 7,278.443 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,422.247 | 0.000 | 7,422.247 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 22.083 | 82.679 | 0.036 | 0.125 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.937 | 121.390 | 9.147 | 10.564 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.252 | 125.562 | 8.001 | 11.516 | 1.6e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 6.024 | Not run on this backend | 9.717 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 6.149 | Not run on this backend | 5.718 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 10.313 | 53.306 | 12.857 | 7.976 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.173 | — | 9.939 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.643 | — | 10.501 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.653 | 154.772 | 88.343 | 0.906 | 1.8e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.792 | — | 27.197 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,235.055 | 2,567.051 | 8,802.106 | 37 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,677.936 | 1,017.035 | 7,694.971 | 47 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,775.278 | 5,630.412 | 9,405.690 | 102 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,676.305 | 1,750.666 | 5,426.971 | 127 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,393.908 | 0.000 | 10,393.908 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 11,336.345 | 0.000 | 11,336.345 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.198 | 420.264 | 0.069 | 0.613 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.197 | 474.426 | 8.816 | 14.604 | 1.8e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 46.826 | 473.780 | 8.864 | 16.135 | 1.8e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 15.780 | Not run on this backend | 5.556 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 19.595 | Not run on this backend | 5.625 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.719 | 283.459 | 17.809 | 10.898 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 16.026 | — | 15.759 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.380 | — | 12.522 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.353 | 598.776 | 82.474 | 1.605 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.743 | — | 31.327 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,779.003 | 407.076 | 8,186.080 | 49 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,899.376 | 478.103 | 8,377.480 | 50 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,797.939 | 282.240 | 5,080.180 | 134 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,894.001 | 300.013 | 5,194.014 | 135 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 14,054.485 | 0.000 | 14,054.485 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 15,559.706 | 0.000 | 15,559.706 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.7/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.361 | 404.495 | 0.665 | 2.307 |
| Parakeet (2D comprehension) | 4.433 | 384.435 | 0.426 | 0.647 |
| PyTorch (CUDA eager) | 99.021 | — | 0.149 | — |
| PyTorch (CUDA torch.compile) | 28.559 | — | 3.842 | — |
| JAX (CUDA jit) | 13.280 | — | 11.815 | — |
| Numba (parallel) | — | 318.697 | — | 1.202 |
| PyTorch (shifted stencil) | — | 4,410.670 | — | 4.157 |
| PyTorch (torch.compile) | — | 1,388.861 | — | 16.682 |
| JAX (jit shifted stencil) | — | 953.960 | — | 1.277 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 471.113 | 176.347 | 647.461 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 254.665 | 164.018 | 418.683 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,867.953 | 0.000 | 1,867.953 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 221.671 | 0.000 | 221.671 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.597 | 142.172 | 2.728 | 1.008 |
| Parakeet (online parfor, O(N) mem) | 423.777 | 225.731 | 1.292 | 1.031 |
| PyTorch (CUDA eager) | 15.435 | — | 0.224 | — |
| PyTorch (CUDA torch.compile) | 3.287 | — | 0.682 | — |
| JAX (CUDA jit) | 5.163 | — | 0.428 | — |
| Numba (parallel online) | — | 321.481 | — | 1.706 |
| PyTorch (cdist + logsumexp) | — | 183.745 | — | 0.180 |
| PyTorch (torch.compile) | — | 64.938 | — | 1.082 |
| JAX (jit + logsumexp) | — | 88.566 | — | 0.221 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,571.625 | 1,139.583 | 2,711.208 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 620.259 | 208.208 | 828.467 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 855.916 | 0.000 | 855.916 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 805.081 | 0.000 | 805.081 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.204 | 67.066 | 0.294 | 0.247 |
| Parakeet (NumPy vectorized) | 6.741 | 67.398 | 0.504 | 0.370 |
| PyTorch (CUDA eager) | 457.329 | — | 0.474 | — |
| PyTorch (CUDA torch.compile) | 20.212 | — | 1.260 | — |
| JAX (CUDA jit) | 11.197 | — | 0.254 | — |
| Numba (parallel) | — | 372.713 | — | 0.822 |
| PyTorch (vectorized RK4) | — | 5,318.557 | — | 7.891 |
| PyTorch (torch.compile) | — | 89.006 | — | 1.618 |
| JAX (jit + fori_loop) | — | 465.860 | — | 0.553 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 187.285 | 98.230 | 285.515 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 330.800 | 161.331 | 492.130 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 180.533 | 0.000 | 180.533 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 301.608 | 0.000 | 301.608 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.993 | 52.415 | 0.871 | 0.409 |
| Parakeet (par.value_and_grad) | 27.234 | 54.718 | 0.771 | 0.868 |
| Parakeet (closed-form grad) | 27.301 | 55.056 | 0.595 | 0.438 |
| PyTorch (CUDA autograd) | 37.683 | — | 0.110 | — |
| PyTorch (CUDA torch.compile) | 13.288 | — | 3.324 | — |
| JAX (CUDA jit + value_and_grad) | 8.357 | — | 0.996 | — |
| NumPy (vectorized GD) | — | 189.408 | — | 0.218 |
| Numba (parallel) | — | 45.452 | — | 1.105 |
| PyTorch (autograd GD) | — | 104.016 | — | 0.143 |
| PyTorch (torch.compile) | — | 74.203 | — | 1.563 |
| JAX (jit + value_and_grad) | — | 382.325 | — | 0.476 |
| scikit-learn (L-BFGS solver) | — | 96.046 | — | 0.096 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 410.161 | 437.414 | 847.574 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 410.636 | 321.185 | 731.821 | 0 | 0 |
    | Parakeet (closed-form grad) | A100 | 346.899 | 213.300 | 560.199 | 1 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 354.796 | 0.000 | 354.796 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 809.674 | 0.000 | 809.674 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 378.093 | 0.000 | 378.093 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.878 | 10.772 | 0.417 | 0.779 |
| Parakeet (comprehension) | 4.148 | 10.821 | 0.417 | 0.223 |
| JAX (sorted segment sum) | 7.885 | — | 0.203 | — |
| CuPy (CSR SpMV) | 6.527 | — | 9.650 | — |
| PyTorch (CUDA sparse CSR mm) | 3.176 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.156 | — | 0.234 |
| SciPy (scipy.sparse CSR) | — | 51.913 | — | 0.057 |
| Numba (parallel) | — | 149.939 | — | 1.224 |
| PyTorch (sparse CSR mm) | — | 12.745 | — | 0.235 |
| JAX (jit segment_sum) | — | 85.285 | — | 0.148 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 256.633 | 148.581 | 405.214 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 262.214 | 141.330 | 403.544 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 480.723 | 0.000 | 480.723 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 210.849 | 0.000 | 210.849 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 222.677 | 0.000 | 222.677 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.638 | 1.942 | 0.607 | 0.204 |
| JAX (batched anti-diagonals) | 4.738 | 63.241 | 0.134 | 0.139 |
| PyTorch (CUDA anti-diagonals) | 75.576 | — | 0.102 | — |
| PyTorch (CUDA torch.compile) | 9.943 | — | 1.795 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.589 | — | 0.227 |
| Numba (parallel) | — | 1.960 | — | 1.045 |
| NumPy (anti-diagonal batched) | — | 557.638 | — | 0.549 |
| PyTorch (anti-diagonal batched) | — | 145.610 | — | 0.145 |
| PyTorch (torch.compile) | — | 18.339 | — | 2.502 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 316.768 | 285.290 | 602.059 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 200.863 | 0.000 | 200.863 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 172.458 | 0.000 | 172.458 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.185 | 0.703 | 0.772 | 0.256 |
| JAX (jit + lax.scan) | 3.676 | 28.234 | 0.322 | 0.114 |
| PyTorch (CUDA batched vectorized) | 14.956 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.196 | — | 1.302 | — |
| NumPy (batched vectorized) | — | 477.027 | — | 0.493 |
| Numba (parallel) | — | 2.464 | — | 1.081 |
| PyTorch (batched vectorized) | — | 45.808 | — | 0.046 |
| PyTorch (torch.compile) | — | 29.350 | — | 0.840 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 365.263 | 399.528 | 764.790 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 252.531 | 0.000 | 252.531 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.941 | 46.382 | 1.452 | 1.123 |
| Parakeet (comprehension) | 0.936 | 45.247 | 0.277 | 0.163 |
| Parakeet (par.map) | 0.935 | 44.924 | 0.281 | 0.168 |
| PyTorch (eager) | 7.575 | 620.417 | 0.079 | 0.696 |
| PyTorch (torch.compile) | 0.986 | 24.957 | 3.615 | 3.113 |
| JAX (jit) | 1.180 | 49.332 | 0.240 | 0.124 |
| Parakeet (loop, 1T) | Not run on this backend | 45.110 | — | 0.163 |
| NumPy (broadcast) | — | 1,867.488 | — | 1.859 |
| Numba (parallel) | — | 50.405 | — | 0.839 |
| Numba (1T) | — | 911.469 | — | 1.113 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,322.806 | 115.774 | 1,438.580 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 166.108 | 106.732 | 272.840 | 0 | 0 |
    | Parakeet (par.map) | A100 | 167.597 | 108.893 | 276.490 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 957.543 | 0.000 | 957.543 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 125.062 | 0.000 | 125.062 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 131.322 | 0.000 | 131.322 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 126.897 | 0.000 | 126.897 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.254 | 54.964 | 0.247 | 0.058 |
| Parakeet (comprehension) | 1.383 | 55.060 | 0.278 | 0.179 |
| PyTorch (eager) | 345.246 | 15,693.821 | 0.379 | 15.728 |
| PyTorch (torch.compile) | 59.012 | 3,973.608 | 0.751 | 4.829 |
| JAX (jit) | 61.996 | 1,605.357 | 0.158 | 1.651 |
| Parakeet (loop, 1T) | Not run on this backend | 1,686.391 | — | 1.830 |
| NumPy (vectorized) | — | 30,475.862 | — | 30.006 |
| Numba (parallel) | — | 129.363 | — | 0.870 |
| Numba (1T) | — | 1,659.632 | — | 1.829 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 152.493 | 89.719 | 242.212 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 183.947 | 89.638 | 273.585 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 121.161 | 0.000 | 121.161 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 96.185 | 0.000 | 96.185 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.367 | 2.900 | 0.463 | 0.003 |
| Parakeet (NumPy) | 0.379 | 6.271 | 0.431 | 0.167 |
| Parakeet (comprehension) | 0.428 | 6.260 | 0.520 | 0.176 |
| PyTorch (eager) | 18.431 | 2,454.902 | 0.034 | 2.474 |
| PyTorch (torch.compile) | 2.151 | 95.669 | 7.387 | 3.823 |
| JAX (jit) | 2.129 | 4,095.617 | 0.228 | 4.149 |
| Parakeet (loop, 1T) | Not run on this backend | 160.679 | — | 0.374 |
| NumPy (broadcast) | — | 7,876.209 | — | 7.861 |
| Numba (parallel) | — | 16.492 | — | 0.435 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 233.851 | 225.006 | 458.857 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 208.842 | 218.177 | 427.018 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 315.374 | 200.237 | 515.611 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 159.306 | 0.000 | 159.306 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 169.018 | 0.000 | 169.018 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 210.969 | 0.000 | 210.969 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.021 | 12.020 | 0.458 | 0.240 |
| Parakeet (par.parfor) | 2.122 | 11.655 | 0.376 | 0.225 |
| Parakeet (comprehension) | 2.171 | 12.522 | 0.383 | 0.230 |
| PyTorch (eager) | 8.319 | 278.919 | 0.009 | 0.288 |
| PyTorch (torch.compile) | 1.685 | 5.840 | 0.717 | 0.771 |
| JAX (jit) | 8.825 | 337.479 | 0.100 | 0.376 |
| Parakeet (loop, 1T) | Not run on this backend | 71.028 | — | 0.281 |
| NumPy (slicing) | — | 571.320 | — | 0.636 |
| Numba (parallel) | — | 7.357 | — | 0.450 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 223.997 | 227.403 | 451.400 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 206.822 | 163.015 | 369.837 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 208.923 | 168.401 | 377.324 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 225.043 | 0.000 | 225.043 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 210.878 | 0.000 | 210.878 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 216.898 | 0.000 | 216.898 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 203.578 | 0.000 | 203.578 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.169 | 16.457 | 0.364 | 0.009 |
| Parakeet (SciPy lfilter) | 64.537 | 18.194 | 0.445 | 0.155 |
| PyTorch (parallel scan) | 2.110 | 47.794 | 0.083 | 0.044 |
| PyTorch (torch.compile) | 1.843 | 21.426 | 1.875 | 1.486 |
| JAX (associative_scan) | 3.808 | 87.196 | 1.824 | 0.621 |
| Parakeet (1T) | Not run on this backend | 171.292 | — | 0.285 |
| SciPy (lfilter) | — | 221.952 | — | 0.222 |
| Numba (1T) | — | 154.786 | — | 0.265 |
| Numba (parallel) | — | 106.640 | — | 1.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 155.030 | 203.735 | 358.766 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 161.793 | 203.331 | 365.124 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 144.173 | 0.000 | 144.173 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 117.480 | 0.000 | 117.480 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.935 | 40.770 | 1.093 | 0.480 |
| Parakeet (comprehension) | 2.917 | 42.379 | 0.933 | 0.481 |
| PyTorch (cdist + scatter) | 4.941 | 191.749 | 0.028 | 0.203 |
| PyTorch (torch.compile) | 2.080 | 134.846 | 1.993 | 1.751 |
| JAX (jit) | 4.971 | 45.557 | 0.642 | 0.093 |
| Parakeet (loop, 1T) | Not run on this backend | 410.604 | — | 0.665 |
| NumPy (matmul + add.at) | — | 695.246 | — | 0.706 |
| Numba (parallel) | — | 51.532 | — | 2.295 |
| scikit-learn (KMeans, 1 iter) | — | 162.290 | — | 0.177 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 479.075 | 604.377 | 1,083.452 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 467.907 | 455.579 | 923.486 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 441.104 | 0.000 | 441.104 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 438.619 | 0.000 | 438.619 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 253.094 | 0.000 | 253.094 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.7/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.784 | 0.624 | 0.563 | 0.279 |
| Parakeet (Biotite sequences to score) | 14.277 | 2.428 | 0.844 | 0.389 |
| CuPy RawKernel (Gotoh affine DP) | 6.396 | — | 0.110 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.992 | — | 0.724 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.201 | — | 0.588 |
| Biopython (C PairwiseAligner) | — | 13.203 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.481 | — | 0.023 |
| parasail (C SIMD) | — | 10.050 | — | 0.010 |
| Numba (parallel) | — | 0.347 | — | 1.180 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 359.099 | 189.616 | 548.715 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 512.932 | 309.840 | 822.772 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 277.022 | 0.000 | 277.022 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 720.512 | 0.000 | 720.512 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 568.596 | 0.000 | 568.596 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 384.851 | 0.000 | 384.851 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.578 | 0.373 | 0.661 | 0.452 |
| Parakeet (list[str] to result) | 2.264 | 0.805 | 0.749 | 0.217 |
| Parakeet (pandas Arrow strings to result) | 2.232 | 0.957 | 0.566 | 0.215 |
| CuPy RawKernel (Myers 64-bit) | 0.262 | — | 0.161 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.639 | — | 0.173 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.010 | — | 0.170 |
| edlib (C++ Myers) | — | 6.314 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.801 | — | 0.005 |
| Numba (parallel) | — | 0.144 | — | 1.615 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 455.844 | 192.731 | 648.575 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 388.126 | 352.258 | 740.384 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 525.689 | 31.619 | 557.308 | 1 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 346.247 | 0.000 | 346.247 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 167.184 | 0.000 | 167.184 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 165.332 | 0.000 | 165.332 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 214.203 | 0.000 | 214.203 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 212.695 | 0.000 | 212.695 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.227 | 2.426 | 1.107 | 0.907 |
| PyTorch (float32) | 0.886 | 54.103 | 0.137 | 0.058 |
| PyTorch (torch.compile float32) | 0.831 | 28.744 | 3.147 | 3.058 |
| JAX (jit float32) | 0.398 | 11.832 | 1.694 | 0.078 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.880 | — | 0.321 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.697 | — | 0.176 |
| RDKit (C++ BulkTanimoto) | — | 293.005 | — | 0.292 |
| Numba (parallel) | — | 5.940 | — | 0.712 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 384.223 | 716.464 | 1,100.687 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 903.240 | 0.000 | 903.240 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 286.235 | 0.000 | 286.235 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 115.399 | 0.000 | 115.399 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.645 | 0.632 | 5.083 | 2.374 |
| Parakeet (comprehension) | 0.657 | 0.650 | 5.148 | 2.292 |
| Parakeet (Biotite atoms to result) | 2.330 | 1.341 | 5.532 | 2.401 |
| PyTorch (batched SVD) | 2.421 | 7.998 | 0.896 | 0.084 |
| JAX (jit batched SVD) | 1.425 | 3.579 | 0.860 | 0.138 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.286 | — | 1.671 |
| NumPy (batched SVD) | — | 26.692 | — | 0.028 |
| Biotite (batched f32) | — | 25.377 | — | 0.026 |
| Numba (parallel) | — | 0.540 | — | 3.458 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,737.598 | 3,325.693 | 5,063.291 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,804.096 | 3,323.695 | 5,127.791 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,187.527 | 3,316.922 | 5,504.449 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,372.266 | 0.000 | 2,372.266 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,289.800 | 0.000 | 2,289.800 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,656.135 | 0.000 | 1,656.135 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,395.450 | 0.000 | 2,395.450 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.469 | 4.091 | 0.459 | 0.221 |
| PyTorch (scatter_add) | 0.295 | 21.723 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.448 | 26.964 | 0.073 | 0.065 |
| Parakeet (scatter, 1T) | Not run on this backend | 41.044 | — | 0.180 |
| Parakeet (naive loop, 1T) | Not run on this backend | 26.354 | — | 0.162 |
| NumPy (6× bincount) | — | 54.228 | — | 0.060 |
| Numba (1T) | — | 21.194 | — | 0.228 |
| Numba (parallel) | — | 14.851 | — | 1.821 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 245.380 | 207.790 | 453.170 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 212.008 | 0.000 | 212.008 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 136.040 | 0.000 | 136.040 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 132.720 | 0.000 | 132.720 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.154 | 1.125 | 0.543 | 0.280 |
| Parakeet (par.parfor) | 0.138 | 0.589 | 0.395 | 0.212 |
| Parakeet (NumPy) | 0.315 | 1.728 | 1.683 | 0.867 |
| Parakeet (Biotite atoms to result) | 2.811 | 2.166 | 2.356 | 1.240 |
| PyTorch (vectorized) | 0.493 | 298.093 | 0.007 | 0.173 |
| PyTorch (torch.compile) | 0.125 | 0.754 | 1.944 | 1.650 |
| JAX (jit) | 0.244 | 2.612 | 0.418 | 0.540 |
| Parakeet (loop, 1T) | Not run on this backend | 11.228 | — | 0.212 |
| NumPy (broadcast) | — | 41.859 | — | 0.050 |
| Biotite (dihedral) | — | 41.854 | — | 0.042 |
| Numba (parallel) | — | 0.391 | — | 0.810 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 371.473 | 164.822 | 536.296 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 258.293 | 130.931 | 389.223 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,127.233 | 542.051 | 1,669.284 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,616.901 | 720.159 | 2,337.059 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 209.599 | 0.000 | 209.599 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 277.373 | 0.000 | 277.373 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 863.430 | 0.000 | 863.430 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 199.186 | 0.000 | 199.186 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,235.118 | 0.000 | 1,235.118 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.011 | 1.279 | 0.604 | 0.228 |
| Parakeet (filter_pairs) | 1.923 | 2.390 | 0.627 | 0.216 |
| Parakeet (Biotite atoms to result) | 4.203 | 2.476 | 0.530 | 0.276 |
| PyTorch (cdist + nonzero) | 1.081 | 97.378 | 0.045 | 0.105 |
| JAX (jit pairwise + nonzero) | 6.888 | 209.857 | 1.328 | 0.576 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.954 | — | 0.989 |
| Parakeet (loop, 1T) | Not run on this backend | 18.448 | — | 0.209 |
| SciPy (cKDTree.query_pairs) | — | 5.478 | — | 0.006 |
| Biotite (CellList) | — | 7.019 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.356 | — | 1.020 |
| SciPy (cdist full matrix) | — | 111.664 | — | 0.114 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 277.692 | 320.185 | 597.876 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 328.539 | 291.686 | 620.225 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 324.563 | 195.623 | 520.186 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 986.802 | 0.000 | 986.802 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 225.035 | 0.000 | 225.035 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 213.023 | 0.000 | 213.023 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 189.183 | 0.000 | 189.183 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 270.028 | 0.000 | 270.028 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 15.793 | 7.123 | 0.931 | 0.586 |
| Parakeet (FASTQ text pairs to result) | 23.006 | 12.341 | 0.789 | 0.579 |
| CuPy RawKernel (rolling 21-mer) | 0.726 | — | 1.245 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 8.986 | — | 0.659 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 64.549 | — | 0.590 |
| Numba (parallel rolling) | — | 94.786 | — | 2.813 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 516.257 | 391.349 | 907.606 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 527.791 | 228.323 | 756.113 | 2 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 575.127 | 0.000 | 575.127 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 648.539 | 0.000 | 648.539 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 519.363 | 0.000 | 519.363 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 564.009 | 0.000 | 564.009 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.581 | 0.824 | 1.606 | 0.499 |
| Parakeet (list[str] to result) | 8.657 | 2.432 | 0.387 | 0.190 |
| CuPy RawKernel (unitig scoring) | 3.414 | — | 0.230 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.248 | — | 0.420 |
| Numba (same unitig scoring, parallel) | — | 0.350 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 1,130.213 | 455.112 | 1,585.325 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 187.866 | 186.147 | 374.013 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 494.183 | 0.000 | 494.183 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 405.909 | 0.000 | 405.909 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 185.410 | 0.000 | 185.410 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 11.356 | 7.209 | 1.557 | 0.849 |
| Parakeet (list[str] to abundance) | 28.478 | 20.275 | 1.271 | 0.947 |
| CuPy RawKernel (rolling EC + EM) | 5.241 | — | 1.163 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 84.537 | — | 0.614 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 75.097 | — | 0.775 |
| Numba (parallel EC + EM) | — | 11.254 | — | 3.911 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 856.820 | 676.188 | 1,533.008 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 859.168 | 361.090 | 1,220.259 | 7 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 838.426 | 0.000 | 838.426 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 532.557 | 0.000 | 532.557 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 692.895 | 0.000 | 692.895 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 920.867 | 0.000 | 920.867 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.276 | 1.637 | 2.794 | 1.042 |
| CuPy RawKernel (partition + assemble + translate) | 9.186 | — | 0.420 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.702 | — | 1.447 |
| Parakeet (1T) | Not run on this backend | 21.993 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.983 | — | 9.784 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,881.284 | — | 1.900 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,715.432 | 668.688 | 2,384.120 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,332.809 | 0.000 | 1,332.809 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,036.096 | 0.000 | 1,036.096 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 0.659 | 3.142 | 0.971 | 0.523 |
| Parakeet (pandas, dense keys) | 0.766 | 3.972 | 0.754 | 0.499 |
| Parakeet (SeriesGroupBy .agg) | 0.777 | 3.987 | 0.389 | 0.384 |
| Parakeet (pandas, dynamic keys) | 2.598 | 6.851 | 1.868 | 0.754 |
| Parakeet (direct pd.DataFrame) | 21.421 | 7.734 | 1.034 | 0.699 |
| cuDF (GPU) | 9.646 | — | 0.119 | — |
| pandas (eager) | — | 148.950 | — | 0.151 |
| Polars | — | 22.756 | — | 0.043 |
| DuckDB | — | 6.556 | — | 0.012 |
| Numba (parallel) | — | 17.984 | — | 1.840 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 489.161 | 428.503 | 917.664 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 376.462 | 370.265 | 746.727 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 381.020 | 1.049 | 382.069 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 699.582 | 1,151.971 | 1,851.553 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 699.804 | 299.048 | 998.852 | 14 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 415.848 | 0.000 | 415.848 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 491.765 | 0.000 | 491.765 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 377.610 | 0.000 | 377.610 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 741.888 | 0.000 | 741.888 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 686.386 | 0.000 | 686.386 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.748 | 9.684 | 2.329 | 1.839 |
| Parakeet (direct pd.DataFrame) | 30.515 | 9.897 | 1.333 | 1.160 |
| cuDF (GPU) | 7.803 | — | 0.016 | — |
| pandas (eager) | — | 207.020 | — | 0.208 |
| Polars | — | 23.272 | — | 0.024 |
| DuckDB | — | 7.094 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,137.216 | 1,162.716 | 2,299.932 | 6 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 891.952 | 385.277 | 1,277.229 | 21 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,819.933 | 0.000 | 1,819.933 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,143.699 | 0.000 | 1,143.699 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 34.156 | 6.175 | 1.379 | 0.736 |
| Parakeet (direct pd.DataFrame) | 51.107 | 8.439 | 1.031 | 0.740 |
| cuDF (GPU) | 17.978 | — | 0.053 | — |
| pandas (eager) | — | 63.120 | — | 0.069 |
| Polars | — | 21.243 | — | 0.050 |
| DuckDB | — | 6.092 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 810.503 | 460.954 | 1,271.457 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 817.556 | 93.561 | 911.117 | 22 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 716.822 | 0.000 | 716.822 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 719.636 | 0.000 | 719.636 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.462 | 10.610 | 0.306 | 0.176 |
| Parakeet (direct pd.DataFrame) | 22.119 | 11.077 | 0.254 | 0.176 |
| pandas (eager) | — | 41.055 | — | 0.049 |
| Polars | — | 21.165 | — | 0.028 |
| DuckDB | — | 36.257 | — | 0.065 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 205.117 | 93.948 | 299.065 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 205.734 | 0.376 | 206.111 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 162.484 | 0.000 | 162.484 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 162.020 | 0.000 | 162.020 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.843 | 4.098 | 1.212 | 0.505 |
| Parakeet (direct pd.Series) | 34.960 | 4.266 | 0.646 | 0.500 |
| cuDF (GPU) | 10.007 | — | 0.075 | — |
| pandas (eager) | — | 207.980 | — | 0.210 |
| Polars | — | 102.989 | — | 0.138 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 443.934 | 759.635 | 1,203.569 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 446.249 | 90.536 | 536.785 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 495.715 | 0.000 | 495.715 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 491.030 | 0.000 | 491.030 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.032 | 12.752 | 1.178 | 0.428 |
| Parakeet (direct pd.Series) | 43.935 | 13.105 | 0.618 | 0.423 |
| cuDF (GPU) | 18.699 | — | 4.424 | — |
| pandas (eager) | — | 344.490 | — | 0.348 |
| Polars | — | 68.097 | — | 0.079 |
| Numba (1T) | — | 80.857 | — | 0.261 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 331.705 | 831.870 | 1,163.575 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 332.985 | 139.104 | 472.090 | 1 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 406.227 | 0.000 | 406.227 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 404.236 | 0.000 | 404.236 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.409 | 1.803 | 0.358 | 0.205 |
| Parakeet (direct pd.Series Arrow) | 10.570 | 1.952 | 0.248 | 0.210 |
| cuDF (GPU) | 2.498 | — | 0.014 | — |
| pandas (eager, object str) | — | 87.831 | — | 0.092 |
| pandas (eager, pyarrow str) | — | 90.899 | — | 0.098 |
| Polars | — | 104.670 | — | 0.116 |
| PyArrow (compute) | — | 83.643 | — | 0.090 |
| DuckDB | — | 83.566 | — | 0.083 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 228.831 | 123.579 | 352.410 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 230.492 | 0.419 | 230.911 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 200.638 | 0.000 | 200.638 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 205.420 | 0.000 | 205.420 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 41.682 | 32.665 | 1.114 | 0.643 |
| Parakeet (direct pd.Series Float64) | 58.905 | 36.251 | 0.806 | 0.637 |
| cuDF (GPU) | 8.737 | — | 0.020 | — |
| pandas (eager) | — | 308.149 | — | 0.309 |
| Polars | — | 67.450 | — | 0.087 |
| DuckDB | — | 113.176 | — | 0.157 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 598.459 | 450.614 | 1,049.073 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 598.864 | 106.775 | 705.639 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 603.095 | 0.000 | 603.095 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 595.130 | 0.000 | 595.130 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.596 | 8.477 | 0.399 | 0.222 |
| Parakeet (direct pd.DataFrame) | 18.517 | 9.053 | 0.257 | 0.221 |
| cuDF (GPU) | 11.896 | — | 0.599 | — |
| pandas (eager) | — | 227.445 | — | 0.231 |
| Polars | — | 293.517 | — | 0.303 |
| DuckDB | — | 12.106 | — | 0.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 229.998 | 162.489 | 392.487 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 230.388 | 0.507 | 230.895 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 210.992 | 0.000 | 210.992 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 210.055 | 0.000 | 210.055 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.273 | 0.954 | 0.251 | 0.140 |
| PyTorch (eager) | 0.755 | 30.125 | 0.047 | 0.055 |
| PyTorch (torch.compile) | 0.142 | 0.574 | 3.518 | 2.946 |
| JAX (jit) | 0.247 | 1.782 | 0.271 | 0.037 |
| Python class + NumPy (eager) | — | 82.523 | — | 0.084 |
| Numba (parallel) | — | 6.003 | — | 0.531 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 147.888 | 99.656 | 247.543 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 136.413 | 0.000 | 136.413 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.370 | 2.348 | 0.219 | 0.108 |
| Parakeet (Alphabet LUT) | 0.407 | 1.397 | 0.225 | 0.143 |
| Parakeet (loop) | 0.187 | 0.664 | 0.220 | 0.150 |
| PyTorch (eager) | 0.985 | 45.088 | 0.059 | 0.047 |
| PyTorch (torch.compile) | 0.188 | 10.297 | 0.427 | 0.739 |
| JAX (jit) | 0.196 | 48.843 | 0.166 | 0.063 |
| NumPy (broadcast) | — | 57.171 | — | 0.058 |
| Numba (parallel) | — | 5.985 | — | 0.347 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 125.004 | 91.157 | 216.161 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 141.180 | 81.269 | 222.449 | 0 | 0 |
    | Parakeet (loop) | A100 | 123.443 | 94.240 | 217.683 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 103.412 | 0.000 | 103.412 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 140.421 | 0.000 | 140.421 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 147.955 | 0.000 | 147.955 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.720 | 3.741 | 1.954 | 1.149 |
| Parakeet (native pandas inputs) | 7.203 | 3.859 | 0.008 | 0.004 |
| cuDF (GPU) | 23.608 | — | 0.028 | — |
| pandas (eager) | — | 3.164 | — | 0.005 |
| Polars | — | 7.332 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,066.082 | 853.586 | 1,919.668 | 9 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,142.323 | 0.000 | 1,142.323 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.077 | 0.641 | 0.280 | 0.158 |
| Parakeet (native pandas inputs) | 9.411 | 0.767 | 0.012 | 0.001 |
| cuDF (GPU) | 27.290 | — | 0.028 | — |
| pandas (eager) | — | 9.220 | — | 0.013 |
| Polars | — | 1.294 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 207.103 | 60.885 | 267.988 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 155.203 | 0.000 | 155.203 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.411 | 2.603 | 0.484 | 0.163 |
| Parakeet (native pandas input) | 22.790 | 3.116 | 0.033 | 0.003 |
| cuDF (GPU) | 4.323 | — | 0.006 | — |
| pandas (eager) | — | 64.117 | — | 0.093 |
| Polars | — | 3.665 | — | 0.005 |
| DuckDB | — | 13.188 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 220.982 | 257.334 | 478.316 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 157.930 | 0.000 | 157.930 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.586 | 0.598 | 0.566 | 0.408 |
| Parakeet (native categorical input) | 5.626 | 0.784 | 0.021 | 0.001 |
| cuDF (GPU) | 5.569 | — | 0.010 | — |
| pandas (eager) | — | 33.913 | — | 0.038 |
| Polars | — | 0.889 | — | 0.002 |
| DuckDB | — | 21.657 | — | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 406.704 | 138.599 | 545.304 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 404.091 | 0.000 | 404.091 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.304 | 0.536 |
| Parakeet (comprehension) | 0.288 | 0.302 |
| Parakeet (par.* combinators) | 0.247 | 0.306 |
| Parakeet (par.map) | 0.299 | 0.303 |
| Parakeet (for loop) | 0.292 | 0.311 |
| Numba (parallel) | 5.997 | 0.771 |
| Faiss (IndexFlatL2) | 0.050 | 0.001 |
| SciPy (cKDTree) | 2.382 | 0.004 |
| scikit-learn (brute) | 3.848 | 0.012 |
| PyKeOps | 0.081 | 5.659 |
| NumPy | 7.385 | 0.009 |
| PyTorch (cdist) | 76.687 | 0.072 |
| torch.compile | 0.127 | 4.103 |
| PyTorch (blocked GEMM) | 74.930 | 0.068 |
| torch.compile (blocked GEMM) | 0.141 | 0.117 |
| JAX jit (blocked GEMM) | 0.362 | 0.078 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 427.383 | 0.000 | 427.383 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 299.987 | 0.000 | 299.987 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 304.757 | 0.000 | 304.757 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 301.695 | 0.000 | 301.695 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 309.717 | 0.000 | 309.717 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.198 | 0.727 |
| Parakeet (par.nn helpers) | 1.084 | 0.645 |
| Parakeet (comprehension) | 1.053 | 0.753 |
| Parakeet (par.* combinators) | 1.083 | 0.717 |
| Parakeet (for loop) | 0.675 | 0.215 |
| Numba (parallel) | 5.960 | 1.207 |
| PyKeOps | 0.182 | 5.684 |
| SciPy (cdist) | 1.416 | 0.003 |
| NumPy | 8.086 | 0.008 |
| PyTorch (cdist) | 89.953 | 0.113 |
| torch.compile | 0.157 | 1.098 |
| PyTorch (blocked GEMM) | 89.064 | 0.053 |
| torch.compile (blocked GEMM) | 20.985 | 0.149 |
| JAX jit (blocked GEMM) | 0.523 | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 723.853 | 0.000 | 723.853 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 642.658 | 0.000 | 642.658 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 750.902 | 0.000 | 750.902 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 713.987 | 0.000 | 713.987 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 212.431 | 0.000 | 212.431 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.159 | 0.035 |
| Parakeet (comprehension) | 1.273 | 0.002 |
| Parakeet (par.* combinators) | 0.927 | 0.002 |
| Parakeet (par.map) | 0.992 | 0.002 |
| Parakeet (for loop) | 0.995 | 0.002 |
| Numba (parallel) | 10.858 | 0.007 |
| Faiss (IndexFlatL2) | 0.679 | 0.008 |
| SciPy (cKDTree) | 10.320 | 0.011 |
| scikit-learn (brute) | 120.792 | 0.122 |
| PyKeOps | 5.986 | 5.648 |
| NumPy | 313.145 | 0.316 |
| PyTorch (cdist) | 94.225 | 0.080 |
| torch.compile | 38.992 | 0.956 |
| PyTorch (blocked GEMM) | 349.913 | 0.370 |
| torch.compile (blocked GEMM) | 120.003 | 1.010 |
| JAX jit (blocked GEMM) | 3.181 | 0.064 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 31.385 | 0.000 | 31.385 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.573 | 0.004 |
| Parakeet (par.nn helpers) | 3.549 | 0.005 |
| Parakeet (comprehension) | 3.421 | 0.004 |
| Parakeet (par.* combinators) | 3.727 | 0.004 |
| Parakeet (for loop) | 4.261 | 0.005 |
| Numba (parallel) | 4.880 | 0.010 |
| PyKeOps | 4.782 | 5.734 |
| SciPy (cdist) | 80.058 | 0.078 |
| NumPy | 335.608 | 0.345 |
| PyTorch (cdist) | 112.622 | 0.153 |
| torch.compile | 4.319 | 1.100 |
| PyTorch (blocked GEMM) | 408.923 | 0.369 |
| torch.compile (blocked GEMM) | 9.634 | 1.188 |
| JAX jit (blocked GEMM) | 6.056 | 0.068 |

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
| Parakeet (NumPy broadcast) | 1.351 | 0.623 |
| Parakeet (par.nn helpers) | 1.366 | 0.936 |
| Parakeet (par.* combinators) | 1.591 | 0.767 |
| Numba (parallel) | 2.038 | 0.961 |
| NumPy | 6.029 | 0.015 |
| PyTorch SDPA | 155.838 | 0.229 |
| torch.compile | 148.141 | 0.275 |
| JAX jit (causal SDPA) | 1.272 | 0.072 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 619.462 | 0.000 | 619.462 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 932.658 | 0.000 | 932.658 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 764.412 | 0.000 | 764.412 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.667 | 0.412 |
| Parakeet (par.nn helpers) | 1.707 | 0.415 |
| Parakeet (par.* combinators) | 1.695 | 0.530 |
| Numba (parallel) | 33.991 | 0.627 |
| NumPy | 3.248 | 0.014 |
| PyTorch (cross_entropy) | 12.005 | 0.024 |
| torch.compile | 20.992 | 1.131 |
| JAX jit (blocked logsumexp) | 2.262 | 0.079 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 408.469 | 0.000 | 408.469 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 410.983 | 0.000 | 410.983 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 527.057 | 0.000 | 527.057 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.244 | 0.264 |
| Parakeet (comprehension) | 0.207 | 0.249 |
| Parakeet (NumPy broadcast) | 0.252 | 0.257 |
| Parakeet (for loop) | 0.205 | 0.254 |
| Numba (parallel) | 17.999 | 1.371 |
| Numba (serial) | 0.305 | 0.315 |
| NumPy | 0.749 | 0.001 |
| PyTorch (scatter_add) | 0.631 | 0.001 |
| torch.compile | 0.665 | 0.922 |
| JAX jit (segment sum) | 0.767 | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 262.236 | 0.000 | 262.236 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 246.893 | 0.000 | 246.893 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 254.763 | 0.000 | 254.763 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 252.417 | 0.000 | 252.417 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.7 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`5454350f5be0`](https://github.com/iskandr/parakeet/commit/5454350f5be02f01312c7655b58ebf2e060702fe).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.7/benchmarks)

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
| Parakeet (planned) | 0.163 | 0.607 | 0.878 | 0.933 |
| Parakeet (source order) | 0.163 | 0.565 | 0.355 | 0.133 |
| JAX jit (factored) | 0.197 | 1.672 | 0.280 | 0.048 |
| PyTorch (factored) | 0.102 | 0.194 | 0.069 | 0.002 |
| PyTorch (torch.compile) | 0.108 | 0.210 | 2.979 | 3.150 |
| Numba (factored) | — | 0.174 | — | 1.076 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 549.836 | 314.452 | 864.289 | 0 | 0 |
    | Parakeet (source order) | A100 | 348.599 | 0.488 | 349.087 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 811.097 | 0.000 | 811.097 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 130.137 | 0.000 | 130.137 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.110 | 0.105 | 0.648 | 0.284 |
| Parakeet (source order) | 3.442 | 0.220 | 0.505 | 0.120 |
| JAX jit (factored) | 0.124 | 0.198 | 0.198 | 0.039 |
| PyTorch (factored) | 0.068 | 0.096 | 0.029 | 0.002 |
| PyTorch (torch.compile) | 0.070 | 0.102 | 0.533 | 0.917 |
| Numba (parallel) | — | 0.038 | — | 0.639 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 292.231 | 350.761 | 642.992 | 0 | 0 |
    | Parakeet (source order) | A100 | 224.065 | 273.466 | 497.531 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 282.763 | 0.000 | 282.763 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 117.498 | 0.000 | 117.498 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.112 | 0.246 | 1.661 | 1.658 |
| Parakeet (source order) | 5.777 | 2.217 | 0.561 | 0.141 |
| JAX jit (factored) | 0.125 | 0.740 | 0.138 | 0.042 |
| PyTorch (factored) | 0.066 | 0.118 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.038 | 0.413 | 0.759 |
| Numba (parallel) | — | 0.030 | — | 0.833 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,308.297 | 347.531 | 1,655.827 | 0 | 0 |
    | Parakeet (source order) | A100 | 233.510 | 318.420 | 551.930 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,655.750 | 0.000 | 1,655.750 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 137.537 | 0.000 | 137.537 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.567 | 6.430 | 1.318 | 0.392 |
| Parakeet (separate projections) | 1.567 | 6.203 | 1.849 | 0.141 |
| JAX jit (factored) | 1.565 | 21.525 | 7.690 | 0.086 |
| PyTorch (factored) | 1.296 | 12.409 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.546 | 12.836 | 0.666 | 0.787 |
| Numba (factored) | — | 13.515 | — | 0.490 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 377.325 | 800.512 | 1,177.836 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 426.509 | 1,410.891 | 1,837.400 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 378.939 | 0.000 | 378.939 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 129.305 | 0.000 | 129.305 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.197 | Not run on this backend | 0.342 | — |
| Parakeet (NVRTC) | 0.207 | Not run on this backend | 0.121 | — |
| JAX jit | 0.229 | 0.572 | 0.164 | 0.015 |
| PyTorch (eager) | 0.292 | 7.834 | 0.013 | 0.008 |
| PyTorch (torch.compile) | 0.107 | 0.554 | 0.558 | 0.824 |
| Parakeet (CPU) | Not run on this backend | 0.665 | — | 0.265 |
| Numba (parallel) | — | 7.587 | — | 0.632 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 191.875 | 146.584 | 338.459 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.402 | 102.526 | 117.928 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 262.274 | 0.000 | 262.274 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.945 | 19.538 | 1.008 | 0.618 |
| JAX jit (sorted segment reductions) | 1.221 | 35.075 | 0.386 | 0.265 |
| PyTorch (scatter_reduce + autograd) | 1.665 | 37.503 | 0.138 | 0.051 |
| Numba (parallel) | — | 7.720 | — | 1.567 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 582.509 | 410.474 | 992.983 | 0 | 0 |
    | Parakeet | 32-core CPU | 451.346 | 0.000 | 451.346 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.417 | 4.747 | 0.390 | 0.007 |
| JAX jit (rolling hyperplane JVP) | 4.995 | 39.831 | 0.159 | 0.143 |
| PyTorch (rolling hyperplane JVP) | 240.552 | 198.639 | 0.242 | 0.195 |
| Numba (parallel wavefront JVP) | — | 12.020 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 217.378 | 159.737 | 377.115 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.097 | 3.176 | 0.580 | 0.004 |
| JAX jit (rolling hyperplanes) | 5.761 | 13.317 | 0.176 | 0.122 |
| PyTorch (rolling hyperplanes) | 120.844 | 100.778 | 0.221 | 0.106 |
| Numba (parallel wavefront) | — | 5.559 | — | 1.033 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 365.090 | 198.355 | 563.445 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.228 | 0.350 | 0.625 | 0.434 |
| Parakeet (Arrow input) | 19.729 | 7.096 | 0.462 | 0.277 |
| cuDF (GPU Categorical) | 4.205 | — | 0.037 | — |
| pandas Categorical | — | 1.136 | — | 0.004 |
| PyArrow (compute) | — | 379.192 | — | 0.389 |
| Polars (Categorical) | — | 7.185 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 463.482 | 126.609 | 590.092 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 300.686 | 125.919 | 426.605 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 330.467 | 0.000 | 330.467 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 262.723 | 0.000 | 262.723 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.132 | 0.585 | 0.209 | 0.105 |
| JAX jit (static dictionary) | 0.166 | 0.494 | 0.080 | 0.044 |
| PyTorch (static dictionary) | 0.086 | 3.184 | 0.036 | 0.005 |
| PyTorch (torch.compile) | 0.080 | 5.816 | 2.955 | 3.096 |
| Numba (parallel) | — | 0.094 | — | 0.498 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 136.147 | 69.773 | 205.920 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 102.994 | 0.000 | 102.994 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.355 | 4.129 | 0.423 | 0.332 |
| JAX jit (packed gather) | 0.365 | 9.555 | 0.104 | 0.069 |
| PyTorch (packed gather) | 1.636 | 91.989 | 0.091 | 0.104 |
| PyTorch (torch.compile) | 0.282 | 3.148 | 3.171 | 3.021 |
| Numba (parallel) | — | 2.297 | — | 0.715 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 342.047 | 68.674 | 410.721 | 0 | 0 |
    | Parakeet | 32-core CPU | 217.057 | 0.000 | 217.057 | 0 | 0 |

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
| Parakeet | 0.316 | 3.003 | 2.533 | 0.767 |
| PyTorch matmul | 0.057 | 3,131.388 | 0.154 | 3.204 |
| torch.compile | 0.128 | 3,202.686 | 0.128 | 3.340 |
| JAX (jit) | 0.171 | 2.014 | 1.235 | 0.030 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 595.267 | 1,748.380 | 2,343.646 | 0 | 0 |
    | Parakeet | 32-core CPU | 762.610 | 0.000 | 762.610 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.324 | 0.943 | 2.393 | 0.577 |
| PyTorch matmul | 0.096 | 112.393 | 0.001 | 0.114 |
| torch.compile | 0.119 | 111.958 | 0.161 | 0.226 |
| JAX (jit) | 0.117 | 0.933 | 0.986 | 0.026 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 621.471 | 1,755.752 | 2,377.223 | 0 | 0 |
    | Parakeet | 32-core CPU | 573.551 | 0.000 | 573.551 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.338 | 3.019 | 2.460 | 0.219 |
| PyTorch matmul | 0.051 | 3.842 | 0.131 | 0.011 |
| torch.compile | 0.112 | 3.819 | 0.126 | 0.094 |
| JAX (jit) | 0.173 | 1.170 | 1.284 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 311.415 | 2,001.995 | 2,313.410 | 0 | 0 |
    | Parakeet | 32-core CPU | 214.487 | 0.000 | 214.487 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.343 | 0.782 | 2.357 | 0.416 |
| PyTorch matmul | 0.102 | 0.326 | 0.001 | 0.002 |
| torch.compile | 0.118 | 6.012 | 0.155 | 0.112 |
| JAX (jit) | 0.109 | 0.678 | 0.927 | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 341.228 | 2,006.794 | 2,348.022 | 0 | 0 |
    | Parakeet | 32-core CPU | 413.622 | 0.000 | 413.622 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.874 | 4.446 | 0.003 | 0.383 |
| PyTorch eager | 0.515 | 6.143 | 0.001 | 0.004 |
| torch.compile | 0.456 | 1.463 | 1.379 | 1.716 |
| JAX (jit value_and_grad) | 0.267 | 3.245 | 0.203 | 0.071 |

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
| Parakeet (native module) | 6.927 | 22.237 | 10.591 | 5.238 |
| PyTorch eager | 6.891 | 11.233 | 0.009 | 0.013 |
| torch.compile | 2.913 | 5.045 | 5.396 | 3.734 |
| JAX (jit value_and_grad) | 1.229 | 21.419 | 61.073 | 0.689 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 2,432.252 | 2,432.252 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.501 | 2.872 | 2.378 | 0.798 |
| PyTorch eager | 0.253 | 0.753 | 0.083 | 0.005 |
| torch.compile | 0.284 | 0.862 | 4.149 | 4.048 |
| JAX (jit) | 0.380 | 1.093 | 8.043 | 0.037 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,654.295 | 626.026 | 2,280.321 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 679.627 | 0.000 | 679.627 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.665 | 6.463 | 0.830 | 0.637 |
| Parakeet (resident arrays) | 0.287 | 6.133 | 0.254 | 0.375 |
| xarray with CuPy | 0.782 | — | 0.298 | — |
| JAX (jit) | 0.207 | 37.817 | 0.432 | 0.086 |
| PyTorch (eager) | 0.488 | 15.581 | 0.042 | 0.019 |
| PyTorch (torch.compile) | 0.131 | 0.854 | 3.920 | 3.314 |
| xarray with NumPy | — | 72.427 | — | 0.073 |
| Numba (parallel) | — | 3.348 | — | 0.894 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 469.410 | 331.106 | 800.516 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 250.152 | 0.444 | 250.596 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 513.800 | 0.000 | 513.800 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 367.775 | 0.000 | 367.775 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.867 | 2.435 | 0.911 | 0.584 |
| Parakeet (resident arrays) | 0.192 | 0.333 | 0.337 | 0.213 |
| xarray with CuPy | 1.359 | — | 0.158 | — |
| JAX (jit) | 0.122 | 1.583 | 0.274 | 0.040 |
| PyTorch (eager) | 0.160 | 0.880 | 0.077 | 0.003 |
| PyTorch (torch.compile) | 0.061 | 1.001 | 1.225 | 0.849 |
| xarray with NumPy | — | 29.966 | — | 0.044 |
| Numba (parallel) | — | 0.024 | — | 0.597 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 389.691 | 511.471 | 901.162 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 185.288 | 148.494 | 333.782 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 577.438 | 0.000 | 577.438 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 211.017 | 0.000 | 211.017 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.548 | 4.082 | 0.541 | 0.284 |
| CuPy sparse | 1.125 | — | 0.904 | — |
| PyTorch (sparse CSR) | 0.329 | 0.501 | 0.081 | 0.006 |
| JAX (jit segment_sum) | 1.066 | 30.161 | 0.127 | 0.096 |
| SciPy sparse | — | 47.504 | — | 0.048 |
| Numba (parallel) | — | 11.995 | — | 1.186 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 333.898 | 200.639 | 534.537 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 276.960 | 0.000 | 276.960 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.555 | 1.632 | 0.612 | 0.334 |
| CuPy | 2.286 | — | 1.823 | — |
| Parakeet (Arrow batch to result) | 6.589 | 5.327 | 0.010 | 0.007 |
| PyTorch (eager) | 1.145 | 2.910 | 0.119 | 0.006 |
| JAX (jit) | 0.305 | 2.339 | 0.388 | 0.173 |
| NumPy | — | 4.477 | — | 0.009 |
| Numba (parallel) | — | 3.723 | — | 1.449 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 336.572 | 265.851 | 602.423 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 327.005 | 0.000 | 327.005 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.288 | 4.908 | 4.702 | 1.025 |
| CuPy | 1.978 | — | 0.931 | — |
| PyTorch (unique + bincount) | 2.332 | 3.974 | 0.142 | 0.102 |
| JAX (jit sort + segment_sum) | 1.627 | 8.171 | 0.143 | 0.089 |
| NumPy | — | 34.636 | — | 0.038 |
| Numba (parallel) | — | 0.402 | — | 2.149 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 780.196 | 577.556 | 1,357.752 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 899.994 | 0.000 | 899.994 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.305 | 1.451 | 2.195 | 1.095 |
| CuPy | 1.069 | — | 1.751 | — |
| PyTorch (eager) | 0.675 | 20.284 | 0.189 | 0.021 |
| JAX (jit) | 7.238 | 14.001 | 1.800 | 0.769 |
| NumPy | — | 69.283 | — | 0.071 |
| Numba (parallel) | — | 0.383 | — | 1.774 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,118.574 | 1,053.102 | 2,171.676 | 0 | 0 |
    | Parakeet | 32-core CPU | 979.785 | 0.000 | 979.785 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.375 | 1.327 | 0.943 | 0.734 |
| CuPy | 0.546 | — | 1.070 | — |
| PyTorch (autograd) | 1.077 | 1.188 | 0.109 | 0.005 |
| JAX (jit value_and_grad) | 0.158 | 0.498 | 0.250 | 0.076 |
| NumPy | — | 3.087 | — | 0.003 |
| Numba (parallel) | — | 0.064 | — | 1.450 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 466.182 | 469.655 | 935.837 | 0 | 0 |
    | Parakeet | 32-core CPU | 729.407 | 0.000 | 729.407 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.217 | 0.941 | 1.563 | 0.512 |
| CuPy | 0.331 | — | 0.337 | — |
| PyTorch (eager) | 0.248 | 0.580 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.075 | 11.984 | 3.990 | 3.421 |
| JAX (jit) | 0.126 | 0.435 | 0.091 | 0.048 |
| NumPy | — | 1.969 | — | 0.002 |
| Numba (parallel) | — | 0.044 | — | 0.668 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,397.399 | 159.616 | 1,557.015 | 2 | 0 |
    | Parakeet | 32-core CPU | 508.692 | 0.000 | 508.692 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.396 | 1.706 | 1.009 | 0.772 |
| CuPy | 0.963 | — | 0.002 | — |
| PyTorch (autograd) | 1.425 | 2.591 | 0.002 | 0.120 |
| JAX (jit value_and_grad) | 0.164 | 1.075 | 0.176 | 0.083 |
| NumPy | — | 5.788 | — | 0.006 |
| Numba (parallel) | — | 23.959 | — | 1.199 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 621.340 | 380.060 | 1,001.399 | 5 | 0 |
    | Parakeet | 32-core CPU | 768.110 | 0.000 | 768.110 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.220 | 0.390 | 1.155 | 0.239 |
| CuPy | 0.135 | — | 0.356 | — |
| PyTorch (eager) | 0.109 | 0.314 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.108 | 0.082 | 0.723 | 0.765 |
| JAX (jit) | 0.107 | 0.134 | 0.434 | 0.038 |
| NumPy | — | 1.631 | — | 0.002 |
| Numba (parallel) | — | 23.961 | — | 2.732 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 334.694 | 730.874 | 1,065.568 | 0 | 0 |
    | Parakeet | 32-core CPU | 236.227 | 0.000 | 236.227 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.357 | 0.047 | 0.251 | 0.148 |
| RDKit bulk (CPU) | 0.140 | 0.093 | 0.000 | 0.001 |
| PyTorch (LUT popcount) | 0.310 | 0.407 | 0.034 | 0.001 |
| PyTorch (torch.compile) | 0.059 | 0.080 | 0.814 | 1.017 |
| JAX (jit popcount) | 0.101 | 0.043 | 0.072 | 0.070 |
| Numba (parallel) | — | 0.014 | — | 0.558 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 168.145 | 79.143 | 247.287 | 0 | 0 |
    | Parakeet | 32-core CPU | 145.906 | 0.000 | 145.906 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.703 | 30.800 | 0.053 | 0.036 |
| RDKit parse and bulk (CPU) | 30.541 | 19.606 | 0.030 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.7/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.247 | 2.511 | 0.611 | 0.428 |
| JAX ragged_dot | 1.124 | 35.487 | 7.412 | 0.087 |
| PyTorch (grouped matmul) | 1.875 | 3.119 | 0.032 | 0.022 |
| Numba (parallel) | — | 2.993 | — | 0.829 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 443.239 | 153.878 | 597.117 | 0 | 0 |
    | Parakeet | 32-core CPU | 296.908 | 0.000 | 296.908 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.209 | 0.497 | 0.254 | 0.162 |
| CuPy | 0.593 | — | 0.646 | — |
| PyTorch (eager) | 0.457 | 10.068 | 0.111 | 0.011 |
| PyTorch (torch.compile) | 0.336 | 6.513 | 3.418 | 3.471 |
| JAX (jit) | 0.349 | 5.187 | 0.114 | 0.062 |
| NumPy | — | 16.344 | — | 0.019 |
| Numba (parallel) | — | 0.167 | — | 0.619 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 182.887 | 67.039 | 249.926 | 0 | 0 |
    | Parakeet | 32-core CPU | 158.155 | 0.000 | 158.155 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.197 | 0.340 | 0.226 | 0.125 |
| CuPy | 0.400 | — | 0.334 | — |
| PyTorch (eager) | 0.288 | 6.079 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.327 | 5.939 | 0.298 | 0.697 |
| JAX (jit) | 0.309 | 4.208 | 0.046 | 0.046 |
| NumPy | — | 7.220 | — | 0.007 |
| Numba (parallel) | — | 0.189 | — | 0.353 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 152.876 | 69.863 | 222.739 | 0 | 0 |
    | Parakeet | 32-core CPU | 122.975 | 0.000 | 122.975 | 0 | 0 |

<!-- end measurements -->
