# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 8.620 | 109.280 | 1.506 | 1.366 |
| Parakeet (comprehension) | 10.109 | 109.026 | 0.339 | 0.476 |
| Parakeet (par.* combinators) | 10.163 | 109.599 | 0.988 | 0.420 |
| Parakeet (par.map) | 10.041 | 104.279 | 0.335 | 0.555 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.637 | 323.760 | 0.191 | 0.335 |
| torch.compile | 5.189 | 208.590 | 9.041 | 15.814 |
| PyTorch (blocked GEMM) | 14.608 | 4,594.773 | 0.015 | 4.906 |
| torch.compile (broadcast) | 18.621 | — | 4.501 | — |
| JAX jit | 32.901 | — | 4.776 | — |
| JAX jit (blocked GEMM) | 8.308 | 164.923 | 2.275 | 0.349 |
| Faiss (IndexFlatL2) | 4.871 | 57.979 | 0.078 | 0.117 |
| PyKeOps | 14.424 | 328.012 | 0.148 | 7.498 |
| Numba (parallel) | — | 477.024 | — | 1.821 |
| SciPy (cKDTree) | — | 1,008.384 | — | 0.796 |
| scikit-learn (brute) | — | 1,786.060 | — | 1.805 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 359.706 | — | 1.233 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 812.001 | 657.903 | 1,469.903 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 322.710 | 1.291 | 324.001 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 317.971 | 654.809 | 972.779 | 0 | 0 |
    | Parakeet (par.map) | A100 | 319.615 | 1.289 | 320.904 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 694.866 | 0.000 | 694.866 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 364.772 | 0.000 | 364.772 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 307.969 | 0.000 | 307.969 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 447.337 | 0.000 | 447.337 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.620 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.664 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.663 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.762 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.504 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.891 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.556 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.961 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.020 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.130 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.881 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.985 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.361 | 92.673 | 1.930 | 0.932 |
| Parakeet (par.nn helpers) | 12.357 | 92.733 | 0.388 | 0.721 |
| Parakeet (comprehension) | 12.385 | 92.740 | 0.962 | 0.827 |
| Parakeet (par.* combinators) | 11.678 | 92.823 | 0.377 | 0.805 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.457 | 407.213 | 0.032 | 0.511 |
| torch.compile | 3.840 | 175.720 | 4.695 | 1.262 |
| PyTorch (blocked GEMM) | 13.074 | 3,206.608 | 0.024 | 3.094 |
| torch.compile (broadcast) | 9.888 | — | 5.343 | — |
| JAX jit | 20.747 | — | 1.863 | — |
| JAX jit (blocked GEMM) | 6.175 | 240.028 | 2.619 | 0.330 |
| PyKeOps | 11.591 | 282.542 | 0.118 | 5.694 |
| Numba (parallel) | — | 320.673 | — | 1.621 |
| SciPy (cdist) | — | 4,726.652 | — | 4.779 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 299.645 | — | 1.403 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 359.253 | 1,553.950 | 1,913.203 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 369.508 | 1.088 | 370.596 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 241.133 | 704.631 | 945.764 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 359.210 | 1.106 | 360.316 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 793.748 | 0.000 | 793.748 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 627.202 | 0.000 | 627.202 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 732.746 | 0.000 | 732.746 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 710.937 | 0.000 | 710.937 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.498 | 104.921 | 4.219 | 0.734 |
| Parakeet (par.nn helpers) | 5.467 | 104.580 | 0.287 | 0.723 |
| Parakeet (par.* combinators) | 5.527 | 104.016 | 4.182 | 0.879 |
| CuPy | 33.304 | — | 1.106 | — |
| PyTorch SDPA | 3.399 | 7,843.019 | 0.013 | 9.004 |
| torch.compile | 3.454 | 7,593.618 | 0.137 | 8.008 |
| JAX jit | 6.639 | — | 2.583 | — |
| JAX jit (causal SDPA) | 6.576 | 592.794 | 0.684 | 0.518 |
| Numba (parallel) | — | 549.508 | — | 1.959 |
| NumPy | — | 3,685.539 | — | 3.959 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 272.469 | 3,936.462 | 4,208.931 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 272.762 | 3.544 | 276.306 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 357.677 | 3,813.766 | 4,171.443 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 621.226 | 0.000 | 621.226 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 615.588 | 0.000 | 615.588 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 763.808 | 0.000 | 763.808 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 5.548 | 3.232 | 0.541 | 0.260 |
| Parakeet (comprehension) | 5.560 | 3.003 | 0.377 | 0.244 |
| Parakeet (NumPy broadcast) | 7.063 | 2.993 | 0.326 | 0.253 |
| Parakeet (for loop) | 7.065 | 3.110 | 0.373 | 0.245 |
| CuPy | 13.662 | — | 1.130 | — |
| PyTorch (scatter_add) | 10.648 | 36.549 | 0.070 | 0.037 |
| torch.compile | 5.374 | 36.757 | 0.826 | 0.924 |
| JAX jit | 6.871 | — | 0.491 | — |
| JAX jit (segment sum) | 8.655 | 41.669 | 0.501 | 0.096 |
| Numba (parallel) | — | 7.333 | — | 1.313 |
| Numba (serial) | — | 21.145 | — | 0.319 |
| NumPy | — | 58.019 | — | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 294.706 | 236.095 | 530.801 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 279.487 | 87.109 | 366.596 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 284.967 | 29.242 | 314.209 | 3 | 0 |
    | Parakeet (for loop) | A100 | 272.986 | 87.792 | 360.777 | 1 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 253.930 | 0.000 | 253.930 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 239.325 | 0.000 | 239.325 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 247.899 | 0.000 | 247.899 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 240.048 | 0.000 | 240.048 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 685.443 | 45.576 | 2.446 | 0.990 |
| Parakeet (BFS->DFS) | 689.623 | 45.947 | 2.426 | 1.165 |
| XGBoost (CUDA hist, 1 tree) | 9.063 | — | 0.057 | — |
| CatBoost (CUDA, 1 tree) | 1,217.304 | — | 0.354 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 183.318 | — | 0.925 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 178.402 | — | 0.998 |
| CatBoost (CPU, 1 tree) | — | 139.806 | — | 0.204 |
| scikit-learn (HistGB) | — | 385.557 | — | 0.446 |
| LightGBM (1 tree) | — | 11.778 | — | 0.864 |
| XGBoost (hist, 1 tree) | — | 3.858 | — | 0.397 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 882.594 | 268.847 | 1,151.440 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,008.194 | 362.782 | 1,370.976 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 723.525 | 0.000 | 723.525 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 869.988 | 0.000 | 869.988 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 796.841 | 0.000 | 796.841 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,116.228 | 0.000 | 1,116.228 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 386.137 | 20.019 | 0.448 | 0.025 |
| Parakeet (BFS->DFS) | 384.594 | 19.316 | 0.405 | 0.023 |
| XGBoost (CUDA hist, 1 tree) | 7.862 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,213.243 | — | 0.290 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 84.233 | — | 0.089 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 88.136 | — | 0.085 |
| CatBoost (CPU, 1 tree) | — | 138.827 | — | 0.154 |
| scikit-learn (HistGB) | — | 297.576 | — | 0.209 |
| LightGBM (1 tree) | — | 24.947 | — | 0.128 |
| XGBoost (hist, 1 tree) | — | 3.417 | — | 0.045 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.807 | 182.592 | 2.966 | 0.583 |
| Parakeet (par.nn helpers) | 13.594 | 182.640 | 0.246 | 0.580 |
| Parakeet (par.* combinators) | 12.218 | 182.938 | 0.694 | 0.696 |
| CuPy | 19.344 | — | 0.925 | — |
| PyTorch (cross_entropy) | 6.051 | 291.030 | 0.008 | 0.364 |
| torch.compile | 3.948 | 140.048 | 2.083 | 1.337 |
| JAX jit | 4.414 | — | 2.242 | — |
| JAX jit (blocked logsumexp) | 7.682 | 127.308 | 2.139 | 0.200 |
| Numba (parallel) | — | 849.796 | — | 1.511 |
| NumPy | — | 873.895 | — | 0.880 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,525.453 | 421.054 | 2,946.507 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 228.106 | 0.806 | 228.911 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 266.942 | 411.264 | 678.206 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 396.787 | 0.000 | 396.787 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 395.212 | 0.000 | 395.212 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 511.395 | 0.000 | 511.395 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.414 | 16.969 | 0.527 | 0.033 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.169 | 23.055 | 10.217 | 7.322 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.602 | 22.983 | 6.648 | 7.372 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.290 | Not run on this backend | 10.557 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.420 | Not run on this backend | 7.956 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.284 | 11.265 | 19.854 | 22.412 | 7.3e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.359 | — | 6.102 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.455 | — | 10.397 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.334 | 15.907 | 59.173 | 0.566 | 1e-07 | 9.9e-08 | — |
| JAX jit TF32 | 1.921 | — | 18.434 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,668.703 | 3,170.008 | 9,838.711 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,454.385 | 2,020.267 | 6,474.651 | 20 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,293.450 | 8,068.159 | 10,361.608 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,819.964 | 4,961.783 | 7,781.746 | 50 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 7,270.541 | 0.000 | 7,270.541 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,317.462 | 0.000 | 7,317.462 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.778 | 68.951 | 0.035 | 0.113 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.774 | 121.874 | 9.373 | 10.527 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 13.191 | 122.315 | 7.362 | 11.482 | 1.5e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 5.776 | Not run on this backend | 8.240 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 6.188 | Not run on this backend | 5.709 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 9.046 | 56.394 | 12.844 | 7.897 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.208 | — | 9.941 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.508 | — | 10.476 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.594 | 149.532 | 87.654 | 0.906 | 1.8e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.803 | — | 27.217 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,172.897 | 2,859.694 | 9,032.591 | 38 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,079.307 | 986.967 | 7,066.274 | 48 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,802.476 | 4,130.054 | 7,932.530 | 103 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,689.415 | 1,730.535 | 5,419.950 | 128 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,358.259 | 0.000 | 10,358.259 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 11,288.115 | 0.000 | 11,288.115 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.095 | 381.420 | 0.069 | 0.571 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 47.421 | 475.625 | 8.755 | 14.486 | 1.8e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 47.677 | 485.638 | 8.612 | 15.996 | 1.8e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 17.420 | Not run on this backend | 5.504 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 20.861 | Not run on this backend | 5.421 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.475 | 273.122 | 17.500 | 11.045 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 18.256 | — | 14.864 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.214 | — | 12.237 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.596 | 601.293 | 83.229 | 1.606 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.168 | — | 28.708 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,747.053 | 379.478 | 8,126.531 | 50 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,701.553 | 447.536 | 8,149.089 | 51 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,777.151 | 255.552 | 5,032.703 | 135 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,737.450 | 266.180 | 5,003.630 | 136 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,903.384 | 0.000 | 13,903.384 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 15,446.213 | 0.000 | 15,446.213 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.0/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.125 | 424.961 | 0.661 | 2.741 |
| Parakeet (2D comprehension) | 5.306 | 418.621 | 0.431 | 0.855 |
| PyTorch (CUDA eager) | 98.912 | — | 0.151 | — |
| PyTorch (CUDA torch.compile) | 28.453 | — | 3.829 | — |
| JAX (CUDA jit) | 13.293 | — | 11.971 | — |
| Numba (parallel) | — | 339.712 | — | 1.395 |
| PyTorch (shifted stencil) | — | 6,847.560 | — | 6.817 |
| PyTorch (torch.compile) | — | 2,159.036 | — | 20.669 |
| JAX (jit shifted stencil) | — | 1,203.373 | — | 1.637 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 473.300 | 169.502 | 642.803 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 253.449 | 169.234 | 422.682 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 2,310.597 | 0.000 | 2,310.597 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 436.163 | 0.000 | 436.163 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.675 | 154.028 | 2.772 | 1.133 |
| Parakeet (online parfor, O(N) mem) | 425.682 | 233.229 | 1.306 | 1.148 |
| PyTorch (CUDA eager) | 15.687 | — | 0.224 | — |
| PyTorch (CUDA torch.compile) | 3.285 | — | 0.695 | — |
| JAX (CUDA jit) | 5.143 | — | 0.449 | — |
| Numba (parallel online) | — | 356.587 | — | 1.959 |
| PyTorch (cdist + logsumexp) | — | 191.940 | — | 0.192 |
| PyTorch (torch.compile) | — | 67.974 | — | 1.385 |
| JAX (jit + logsumexp) | — | 179.472 | — | 0.337 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,597.012 | 1,157.368 | 2,754.380 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 628.625 | 208.526 | 837.150 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 974.949 | 0.000 | 974.949 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 910.771 | 0.000 | 910.771 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.239 | 69.526 | 0.296 | 0.271 |
| Parakeet (NumPy vectorized) | 6.762 | 72.112 | 0.505 | 0.404 |
| PyTorch (CUDA eager) | 450.158 | — | 0.469 | — |
| PyTorch (CUDA torch.compile) | 20.127 | — | 1.244 | — |
| JAX (CUDA jit) | 11.117 | — | 0.231 | — |
| Numba (parallel) | — | 392.588 | — | 0.916 |
| PyTorch (vectorized RK4) | — | 5,439.427 | — | 5.619 |
| PyTorch (torch.compile) | — | 78.333 | — | 1.874 |
| JAX (jit + fori_loop) | — | 1,261.930 | — | 1.341 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 188.233 | 99.461 | 287.694 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 330.612 | 161.833 | 492.446 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 200.774 | 0.000 | 200.774 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 330.821 | 0.000 | 330.821 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.897 | 91.008 | 0.791 | 0.488 |
| Parakeet (par.value_and_grad) | 31.375 | 91.030 | 0.742 | 0.589 |
| Parakeet (closed-form grad) | 28.066 | 92.076 | 0.563 | 0.519 |
| PyTorch (CUDA autograd) | 37.442 | — | 0.107 | — |
| PyTorch (CUDA torch.compile) | 13.208 | — | 3.345 | — |
| JAX (CUDA jit + value_and_grad) | 8.318 | — | 1.045 | — |
| NumPy (vectorized GD) | — | 257.900 | — | 0.253 |
| Numba (parallel) | — | 59.000 | — | 1.300 |
| PyTorch (autograd GD) | — | 156.395 | — | 0.169 |
| PyTorch (torch.compile) | — | 77.311 | — | 1.955 |
| JAX (jit + value_and_grad) | — | 631.609 | — | 0.755 |
| scikit-learn (L-BFGS solver) | — | 147.550 | — | 0.116 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 397.771 | 370.477 | 768.248 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 397.854 | 303.494 | 701.348 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 340.460 | 186.476 | 526.936 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 395.584 | 0.000 | 395.584 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 497.919 | 0.000 | 497.919 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 422.518 | 0.000 | 422.518 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.915 | 13.655 | 0.363 | 1.540 |
| Parakeet (comprehension) | 4.205 | 13.803 | 0.340 | 0.480 |
| JAX (sorted segment sum) | 7.900 | — | 0.216 | — |
| CuPy (CSR SpMV) | 6.444 | — | 9.763 | — |
| PyTorch (CUDA sparse CSR mm) | 3.200 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 12.969 | — | 0.484 |
| SciPy (scipy.sparse CSR) | — | 79.313 | — | 0.086 |
| Numba (parallel) | — | 8.527 | — | 1.477 |
| PyTorch (sparse CSR mm) | — | 17.214 | — | 0.039 |
| JAX (jit segment_sum) | — | 112.867 | — | 0.193 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 254.253 | 96.478 | 350.730 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 255.158 | 72.469 | 327.627 | 2 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 783.938 | 0.000 | 783.938 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 464.619 | 0.000 | 464.619 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 469.895 | 0.000 | 469.895 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.648 | 2.401 | 0.610 | 0.233 |
| JAX (batched anti-diagonals) | 4.727 | 128.110 | 0.136 | 0.220 |
| PyTorch (CUDA anti-diagonals) | 77.364 | — | 0.104 | — |
| PyTorch (CUDA torch.compile) | 10.008 | — | 1.812 | — |
| Parakeet (loop, 1T) | Not run on this backend | 54.202 | — | 0.253 |
| Numba (parallel) | — | 1.800 | — | 1.266 |
| NumPy (anti-diagonal batched) | — | 945.591 | — | 0.986 |
| PyTorch (anti-diagonal batched) | — | 181.883 | — | 0.191 |
| PyTorch (torch.compile) | — | 16.804 | — | 3.037 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 317.170 | 287.897 | 605.067 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 228.968 | 0.000 | 228.968 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 196.146 | 0.000 | 196.146 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.191 | 0.825 | 0.776 | 0.280 |
| JAX (jit + lax.scan) | 3.711 | 41.552 | 0.317 | 0.142 |
| PyTorch (CUDA batched vectorized) | 15.226 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.351 | — | 1.314 | — |
| NumPy (batched vectorized) | — | 657.013 | — | 0.699 |
| Numba (parallel) | — | 1.940 | — | 1.240 |
| PyTorch (batched vectorized) | — | 63.644 | — | 0.064 |
| PyTorch (torch.compile) | — | 32.413 | — | 1.044 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 365.878 | 403.358 | 769.236 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 276.603 | 0.000 | 276.603 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.940 | 54.663 | 1.390 | 1.317 |
| Parakeet (comprehension) | 0.934 | 56.974 | 0.272 | 0.201 |
| Parakeet (par.map) | 0.936 | 49.543 | 0.272 | 0.187 |
| PyTorch (eager) | 7.523 | 809.081 | 0.078 | 0.852 |
| PyTorch (torch.compile) | 1.006 | 28.607 | 3.573 | 3.554 |
| JAX (jit) | 1.167 | 55.339 | 0.230 | 0.126 |
| Parakeet (loop, 1T) | Not run on this backend | 49.804 | — | 0.202 |
| NumPy (broadcast) | — | 2,259.151 | — | 2.222 |
| Numba (parallel) | — | 55.509 | — | 0.954 |
| Numba (1T) | — | 919.723 | — | 1.145 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,262.040 | 114.884 | 1,376.924 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 163.887 | 103.373 | 267.260 | 0 | 0 |
    | Parakeet (par.map) | A100 | 163.973 | 104.072 | 268.046 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,111.012 | 0.000 | 1,111.012 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 144.717 | 0.000 | 144.717 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 145.378 | 0.000 | 145.378 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 146.532 | 0.000 | 146.532 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.247 | 58.133 | 0.246 | 0.069 |
| Parakeet (comprehension) | 1.391 | 57.772 | 0.281 | 0.203 |
| PyTorch (eager) | 345.187 | 19,312.832 | 0.379 | 19.736 |
| PyTorch (torch.compile) | 58.928 | 6,612.204 | 0.729 | 7.283 |
| JAX (jit) | 61.786 | 2,373.434 | 0.163 | 2.500 |
| Parakeet (loop, 1T) | Not run on this backend | 1,689.873 | — | 1.852 |
| NumPy (vectorized) | — | 37,163.195 | — | 37.828 |
| Numba (parallel) | — | 132.060 | — | 0.966 |
| Numba (1T) | — | 1,672.063 | — | 1.865 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 149.547 | 91.467 | 241.014 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 188.388 | 88.329 | 276.717 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 140.569 | 0.000 | 140.569 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 110.011 | 0.000 | 110.011 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.371 | 3.013 | 0.446 | 0.008 |
| Parakeet (NumPy) | 0.429 | 6.965 | 0.402 | 0.186 |
| Parakeet (comprehension) | 0.431 | 6.777 | 0.513 | 0.198 |
| PyTorch (eager) | 18.421 | 3,163.133 | 0.033 | 3.118 |
| PyTorch (torch.compile) | 2.135 | 58.145 | 7.272 | 4.403 |
| JAX (jit) | 2.095 | 4,421.258 | 0.230 | 4.452 |
| Parakeet (loop, 1T) | Not run on this backend | 160.435 | — | 0.400 |
| NumPy (broadcast) | — | 8,142.444 | — | 8.204 |
| Numba (parallel) | — | 17.904 | — | 0.489 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 221.282 | 220.252 | 441.534 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 200.578 | 196.797 | 397.376 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 311.222 | 197.583 | 508.805 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 177.661 | 0.000 | 177.661 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 190.252 | 0.000 | 190.252 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 237.200 | 0.000 | 237.200 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.961 | 25.208 | 0.407 | 0.278 |
| Parakeet (par.parfor) | 2.115 | 26.745 | 0.358 | 0.269 |
| Parakeet (comprehension) | 2.166 | 27.008 | 0.372 | 0.271 |
| PyTorch (eager) | 8.268 | 399.072 | 0.008 | 0.395 |
| PyTorch (torch.compile) | 1.652 | 4.571 | 0.700 | 0.952 |
| JAX (jit) | 8.830 | 531.393 | 0.100 | 0.567 |
| Parakeet (loop, 1T) | Not run on this backend | 176.331 | — | 0.411 |
| NumPy (slicing) | — | 884.997 | — | 0.970 |
| Numba (parallel) | — | 9.393 | — | 0.484 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 204.248 | 196.081 | 400.330 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 195.447 | 157.155 | 352.601 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 202.479 | 163.117 | 365.596 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 248.812 | 0.000 | 248.812 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 238.678 | 0.000 | 238.678 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 243.138 | 0.000 | 243.138 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 231.750 | 0.000 | 231.750 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.174 | 21.772 | 0.359 | 0.012 |
| Parakeet (SciPy lfilter) | 67.083 | 22.649 | 0.374 | 0.179 |
| PyTorch (parallel scan) | 2.102 | 57.412 | 0.080 | 0.051 |
| PyTorch (torch.compile) | 1.498 | 25.283 | 1.562 | 1.751 |
| JAX (associative_scan) | 3.782 | 123.334 | 2.102 | 0.790 |
| Parakeet (1T) | Not run on this backend | 181.522 | — | 0.313 |
| SciPy (lfilter) | — | 231.993 | — | 0.231 |
| Numba (1T) | — | 163.007 | — | 0.293 |
| Numba (parallel) | — | 115.095 | — | 1.210 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 151.822 | 201.959 | 353.781 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 191.123 | 98.763 | 289.886 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 165.650 | 0.000 | 165.650 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 131.729 | 0.000 | 131.729 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 22.556 | 66.671 | 1.077 | 0.555 |
| Parakeet (comprehension) | 17.660 | 64.040 | 0.914 | 0.554 |
| PyTorch (cdist + scatter) | 4.226 | 273.325 | 0.028 | 0.219 |
| PyTorch (torch.compile) | 2.071 | 154.355 | 1.950 | 2.153 |
| JAX (jit) | 4.960 | 55.876 | 0.596 | 0.115 |
| Parakeet (loop, 1T) | Not run on this backend | 419.238 | — | 0.704 |
| NumPy (matmul + add.at) | — | 760.626 | — | 0.769 |
| Numba (parallel) | — | 54.518 | — | 2.560 |
| scikit-learn (KMeans, 1 iter) | — | 192.569 | — | 0.208 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 451.271 | 598.093 | 1,049.364 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 441.820 | 448.795 | 890.616 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 487.139 | 0.000 | 487.139 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 486.868 | 0.000 | 486.868 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 281.681 | 0.000 | 281.681 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.682 | 0.466 | 0.552 | 0.275 |
| Parakeet (Biotite sequences to score) | 14.255 | 2.499 | 0.757 | 0.378 |
| CuPy RawKernel (Gotoh affine DP) | 6.307 | — | 0.109 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.983 | — | 0.582 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.264 | — | 0.703 |
| Biopython (C PairwiseAligner) | — | 13.206 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.371 | — | 0.022 |
| parasail (C SIMD) | — | 9.496 | — | 0.010 |
| Numba (parallel) | — | 0.336 | — | 1.158 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 351.423 | 186.119 | 537.542 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 501.089 | 234.771 | 735.860 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 272.459 | 0.000 | 272.459 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 579.330 | 0.000 | 579.330 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 682.689 | 0.000 | 682.689 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 373.418 | 0.000 | 373.418 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.589 | 0.318 | 0.724 | 0.442 |
| Parakeet (list[str] to result) | 2.232 | 0.776 | 0.705 | 0.220 |
| Parakeet (pandas Arrow strings to result) | 2.231 | 0.836 | 0.531 | 0.221 |
| CuPy RawKernel (Myers 64-bit) | 0.258 | — | 0.170 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.641 | — | 0.177 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.779 | — | 0.168 |
| edlib (C++ Myers) | — | 6.260 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.770 | — | 0.005 |
| Numba (parallel) | — | 0.139 | — | 1.581 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 496.103 | 198.283 | 694.386 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 439.565 | 256.373 | 695.938 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 521.401 | 1.036 | 522.436 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 338.193 | 0.000 | 338.193 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 170.727 | 0.000 | 170.727 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 163.241 | 0.000 | 163.241 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 217.243 | 0.000 | 217.243 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 217.786 | 0.000 | 217.786 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.225 | 1.346 | 1.111 | 0.891 |
| PyTorch (float32) | 0.890 | 7.711 | 0.139 | 0.008 |
| PyTorch (torch.compile float32) | 0.828 | 3.205 | 4.838 | 2.990 |
| JAX (jit float32) | 0.423 | 12.699 | 1.547 | 0.074 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.794 | — | 0.316 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.493 | — | 0.174 |
| RDKit (C++ BulkTanimoto) | — | 287.289 | — | 0.288 |
| Numba (parallel) | — | 1.389 | — | 0.692 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 387.698 | 717.339 | 1,105.038 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 888.538 | 0.000 | 888.538 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 281.724 | 0.000 | 281.724 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 114.202 | 0.000 | 114.202 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.605 | 0.458 | 5.101 | 2.336 |
| Parakeet (comprehension) | 0.658 | 0.516 | 5.197 | 2.251 |
| Parakeet (Biotite atoms to result) | 2.319 | 1.342 | 5.617 | 2.335 |
| PyTorch (batched SVD) | 2.349 | 7.653 | 0.895 | 0.041 |
| JAX (jit batched SVD) | 1.412 | 3.336 | 0.862 | 0.131 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.027 | — | 1.584 |
| NumPy (batched SVD) | — | 25.391 | — | 0.028 |
| Biotite (batched f32) | — | 23.567 | — | 0.028 |
| Numba (parallel) | — | 11.999 | — | 3.314 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,791.290 | 3,287.476 | 5,078.765 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,845.809 | 3,328.709 | 5,174.518 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,240.969 | 3,345.802 | 5,586.771 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,333.526 | 0.000 | 2,333.526 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,248.723 | 0.000 | 2,248.723 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,570.714 | 0.000 | 1,570.714 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,330.216 | 0.000 | 2,330.216 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.467 | 4.912 | 0.314 | 0.217 |
| PyTorch (scatter_add) | 0.289 | 19.441 | 0.006 | 0.017 |
| JAX (jit scatter) | 0.424 | 23.413 | 0.069 | 0.064 |
| Parakeet (scatter, 1T) | Not run on this backend | 41.071 | — | 0.177 |
| Parakeet (naive loop, 1T) | Not run on this backend | 25.260 | — | 0.160 |
| NumPy (6× bincount) | — | 47.963 | — | 0.053 |
| Numba (1T) | — | 20.635 | — | 0.223 |
| Numba (parallel) | — | 12.804 | — | 1.786 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 235.068 | 73.143 | 308.211 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 207.797 | 0.000 | 207.797 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 133.234 | 0.000 | 133.234 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 131.557 | 0.000 | 131.557 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.147 | 0.705 | 0.541 | 0.272 |
| Parakeet (par.parfor) | 0.134 | 0.488 | 0.397 | 0.211 |
| Parakeet (NumPy) | 0.331 | 1.138 | 1.687 | 0.854 |
| Parakeet (Biotite atoms to result) | 2.794 | 1.634 | 2.356 | 1.206 |
| PyTorch (vectorized) | 0.474 | 197.998 | 0.006 | 0.267 |
| PyTorch (torch.compile) | 0.150 | 0.426 | 2.372 | 1.596 |
| JAX (jit) | 0.214 | 2.329 | 0.432 | 0.493 |
| Parakeet (loop, 1T) | Not run on this backend | 11.176 | — | 0.211 |
| NumPy (broadcast) | — | 38.361 | — | 0.049 |
| Biotite (dihedral) | — | 39.110 | — | 0.038 |
| Numba (parallel) | — | 0.366 | — | 0.800 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 369.533 | 163.782 | 533.315 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 257.825 | 132.568 | 390.393 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,129.689 | 543.802 | 1,673.491 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,614.602 | 721.740 | 2,336.342 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 208.742 | 0.000 | 208.742 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 269.825 | 0.000 | 269.825 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 850.853 | 0.000 | 850.853 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 198.234 | 0.000 | 198.234 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,201.818 | 0.000 | 1,201.818 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.988 | 1.034 | 0.596 | 0.225 |
| Parakeet (filter_pairs) | 1.937 | 1.881 | 0.616 | 0.211 |
| Parakeet (Biotite atoms to result) | 4.209 | 2.301 | 0.524 | 0.269 |
| PyTorch (cdist + nonzero) | 1.097 | 92.373 | 0.046 | 0.094 |
| JAX (jit pairwise + nonzero) | 6.612 | 205.624 | 1.282 | 0.551 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.779 | — | 0.777 |
| Parakeet (loop, 1T) | Not run on this backend | 18.413 | — | 0.211 |
| SciPy (cKDTree.query_pairs) | — | 5.327 | — | 0.006 |
| Biotite (CellList) | — | 6.541 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.190 | — | 0.994 |
| SciPy (cdist full matrix) | — | 106.867 | — | 0.110 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 273.675 | 316.247 | 589.922 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 323.040 | 286.467 | 609.507 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 321.294 | 192.651 | 513.945 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 774.703 | 0.000 | 774.703 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 222.238 | 0.000 | 222.238 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 207.645 | 0.000 | 207.645 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 189.476 | 0.000 | 189.476 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 263.797 | 0.000 | 263.797 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 23.073 | 10.928 | 0.761 | 0.385 |
| Parakeet (FASTQ text pairs to result) | 30.624 | 15.415 | 0.704 | 0.385 |
| CuPy RawKernel (rolling 21-mer) | 0.684 | — | 1.334 | — |
| Parakeet (read comprehension) | Not run on this backend | 11.627 | — | 0.460 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 63.601 | — | 0.382 |
| Numba (parallel rolling) | — | 91.749 | — | 2.777 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 475.686 | 239.809 | 715.494 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 482.562 | 178.722 | 661.283 | 4 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 369.659 | 0.000 | 369.659 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 444.110 | 0.000 | 444.110 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 314.207 | 0.000 | 314.207 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 364.001 | 0.000 | 364.001 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.482 | 0.630 | 1.059 | 0.493 |
| Parakeet (list[str] to result) | 9.030 | 1.702 | 0.311 | 0.135 |
| CuPy RawKernel (unitig scoring) | 3.353 | — | 0.228 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.230 | — | 0.413 |
| Numba (same unitig scoring, parallel) | — | 0.585 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 665.821 | 372.027 | 1,037.849 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 186.674 | 111.689 | 298.364 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 488.339 | 0.000 | 488.339 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 398.756 | 0.000 | 398.756 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 131.351 | 0.000 | 131.351 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 11.669 | 6.968 | 1.054 | 0.647 |
| Parakeet (list[str] to abundance) | 30.276 | 19.100 | 1.091 | 0.681 |
| CuPy RawKernel (rolling EC + EM) | 5.332 | — | 1.288 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 119.453 | — | 0.645 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 78.562 | — | 0.575 |
| Numba (parallel EC + EM) | — | 9.809 | — | 3.918 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 780.830 | 232.647 | 1,013.477 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 818.356 | 210.762 | 1,029.118 | 11 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 633.844 | 0.000 | 633.844 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 523.791 | 0.000 | 523.791 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 487.541 | 0.000 | 487.541 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 654.724 | 0.000 | 654.724 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.445 | 2.678 | 2.804 | 1.141 |
| CuPy RawKernel (partition + assemble + translate) | 10.525 | — | 0.424 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 2.595 | — | 1.641 |
| Parakeet (1T) | Not run on this backend | 23.284 | — | 0.027 |
| Numba (parallel, 32T) | — | 41.970 | — | 11.694 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,947.509 | — | 1.955 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,722.625 | 669.762 | 2,392.387 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,503.385 | 0.000 | 1,503.385 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,133.263 | 0.000 | 1,133.263 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 23.666 | 6.466 | 1.047 | 0.635 |
| Parakeet (pandas, dense keys) | 23.918 | 8.158 | 0.593 | 0.597 |
| Parakeet (SeriesGroupBy .agg) | 24.065 | 7.731 | 0.395 | 0.437 |
| Parakeet (pandas, dynamic keys) | 29.371 | 11.369 | 1.253 | 0.750 |
| Parakeet (direct pd.DataFrame) | 28.688 | 13.059 | 0.763 | 0.664 |
| cuDF (GPU) | 11.243 | — | 0.235 | — |
| pandas (eager) | — | 181.895 | — | 0.193 |
| Polars | — | 29.050 | — | 0.065 |
| DuckDB | — | 10.581 | — | 0.015 |
| Numba (parallel) | — | 18.983 | — | 2.333 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 472.170 | 202.887 | 675.056 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 365.556 | 195.542 | 561.099 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 362.606 | 0.907 | 363.513 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 646.576 | 559.054 | 1,205.630 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 649.923 | 68.640 | 718.564 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 499.331 | 0.000 | 499.331 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 585.077 | 0.000 | 585.077 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 426.087 | 0.000 | 426.087 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 732.407 | 0.000 | 732.407 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 646.953 | 0.000 | 646.953 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 36.166 | 15.723 | 1.633 | 2.015 |
| Parakeet (direct pd.DataFrame) | 37.024 | 16.681 | 1.169 | 1.199 |
| cuDF (GPU) | 8.478 | — | 0.016 | — |
| pandas (eager) | — | 248.884 | — | 0.258 |
| Polars | — | 28.015 | — | 0.041 |
| DuckDB | — | 9.876 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 992.076 | 571.770 | 1,563.845 | 10 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 980.591 | 117.879 | 1,098.470 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,987.011 | 0.000 | 1,987.011 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,175.355 | 0.000 | 1,175.355 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 49.321 | 11.615 | 1.046 | 0.716 |
| Parakeet (direct pd.DataFrame) | 51.742 | 14.545 | 0.821 | 0.717 |
| cuDF (GPU) | 18.207 | — | 0.054 | — |
| pandas (eager) | — | 93.030 | — | 0.101 |
| Polars | — | 30.139 | — | 0.063 |
| DuckDB | — | 8.665 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 775.461 | 218.102 | 993.562 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 771.512 | 2.546 | 774.058 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 693.589 | 0.000 | 693.589 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 691.577 | 0.000 | 691.577 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 21.102 | 12.343 | 0.349 | 0.202 |
| Parakeet (direct pd.DataFrame) | 22.354 | 12.972 | 0.255 | 0.201 |
| pandas (eager) | — | 49.153 | — | 0.061 |
| Polars | — | 24.272 | — | 0.033 |
| DuckDB | — | 48.448 | — | 0.082 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 206.957 | 93.935 | 300.892 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 206.043 | 0.377 | 206.420 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 187.013 | 0.000 | 187.013 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 185.032 | 0.000 | 185.032 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 40.803 | 17.257 | 1.114 | 0.545 |
| Parakeet (direct pd.Series) | 40.539 | 18.113 | 0.589 | 0.538 |
| cuDF (GPU) | 10.007 | — | 0.076 | — |
| pandas (eager) | — | 259.802 | — | 0.262 |
| Polars | — | 111.743 | — | 0.146 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 418.659 | 585.187 | 1,003.847 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 419.803 | 59.796 | 479.598 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 506.764 | 0.000 | 506.764 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 499.756 | 0.000 | 499.756 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 79.064 | 42.185 | 1.305 | 0.378 |
| Parakeet (direct pd.Series) | 79.461 | 42.944 | 0.621 | 0.382 |
| cuDF (GPU) | 18.841 | — | 8.343 | — |
| pandas (eager) | — | 401.334 | — | 0.400 |
| Polars | — | 73.535 | — | 0.084 |
| Numba (1T) | — | 95.075 | — | 0.305 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 592.342 | 515.266 | 1,107.609 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 339.565 | 84.739 | 424.304 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 301.025 | 0.000 | 301.025 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 298.302 | 0.000 | 298.302 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.574 | 2.875 | 0.385 | 0.242 |
| Parakeet (direct pd.Series Arrow) | 11.145 | 3.186 | 0.263 | 0.235 |
| cuDF (GPU) | 2.400 | — | 0.008 | — |
| pandas (eager, object str) | — | 92.347 | — | 0.099 |
| pandas (eager, pyarrow str) | — | 96.867 | — | 0.106 |
| Polars | — | 105.869 | — | 0.119 |
| PyArrow (compute) | — | 86.404 | — | 0.091 |
| DuckDB | — | 97.951 | — | 0.097 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 236.920 | 129.956 | 366.876 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 243.737 | 0.455 | 244.191 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 235.318 | 0.000 | 235.318 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 229.876 | 0.000 | 229.876 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 135.199 | 71.129 | 0.725 | 0.451 |
| Parakeet (direct pd.Series Float64) | 140.226 | 76.855 | 0.590 | 0.416 |
| cuDF (GPU) | 8.939 | — | 0.020 | — |
| pandas (eager) | — | 415.101 | — | 0.415 |
| Polars | — | 103.669 | — | 0.127 |
| DuckDB | — | 152.877 | — | 0.190 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 383.649 | 143.103 | 526.752 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 378.540 | 0.362 | 378.901 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 356.315 | 0.000 | 356.315 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 334.640 | 0.000 | 334.640 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 21.148 | 10.180 | 0.364 | 0.250 |
| Parakeet (direct pd.DataFrame) | 21.844 | 11.195 | 0.254 | 0.250 |
| cuDF (GPU) | 11.870 | — | 0.604 | — |
| pandas (eager) | — | 261.566 | — | 0.269 |
| Polars | — | 306.237 | — | 0.319 |
| DuckDB | — | 13.878 | — | 0.016 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 228.006 | 107.204 | 335.210 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 225.140 | 0.406 | 225.546 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 235.956 | 0.000 | 235.956 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 235.569 | 0.000 | 235.569 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 27.017 | 1.705 | 0.257 | 0.158 |
| PyTorch (eager) | 0.753 | 39.876 | 0.047 | 0.056 |
| PyTorch (torch.compile) | 0.141 | 9.003 | 3.510 | 3.345 |
| JAX (jit) | 0.242 | 2.883 | 0.268 | 0.046 |
| Python class + NumPy (eager) | — | 115.603 | — | 0.112 |
| Numba (parallel) | — | 5.996 | — | 0.455 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 151.719 | 72.209 | 223.929 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 154.342 | 0.000 | 154.342 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 15.082 | 9.704 | 0.219 | 0.138 |
| Parakeet (Alphabet LUT) | 15.345 | 2.738 | 0.212 | 0.128 |
| PyTorch (eager) | 0.984 | 59.911 | 0.061 | 0.077 |
| PyTorch (torch.compile) | 0.168 | 10.159 | 0.449 | 0.922 |
| JAX (jit) | 0.163 | 62.420 | 0.184 | 0.082 |
| Parakeet (loop) | 13.134 | Not run on this backend | 0.218 | — |
| Parakeet (loop, 1T) | Not run on this backend | 1.157 | — | 0.170 |
| NumPy (broadcast) | — | 70.665 | — | 0.070 |
| Numba (parallel) | — | 5.997 | — | 0.825 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 133.831 | 63.689 | 197.520 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 130.405 | 60.433 | 190.839 | 0 | 0 |
    | Parakeet (loop) | A100 | 128.908 | 70.159 | 199.067 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 127.120 | 0.000 | 127.120 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 124.163 | 0.000 | 124.163 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 167.805 | 0.000 | 167.805 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 7.530 | 8.910 | 1.503 | 1.130 |
| cuDF (GPU) | 23.780 | — | 0.027 | — |
| pandas (eager) | — | 5.972 | — | 0.006 |
| Polars | — | 12.685 | — | 0.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas inputs) | A100 | 1,040.694 | 426.027 | 1,466.721 | 13 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 1,118.504 | 0.000 | 1,118.504 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 9.442 | 1.319 | 0.281 | 0.183 |
| cuDF (GPU) | 26.303 | — | 0.026 | — |
| pandas (eager) | — | 15.804 | — | 0.021 |
| Polars | — | 3.153 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas inputs) | A100 | 203.196 | 60.218 | 263.414 | 1 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 180.486 | 0.000 | 180.486 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 23.875 | 4.787 | 0.354 | 0.184 |
| cuDF (GPU) | 4.246 | — | 0.006 | — |
| pandas (eager) | — | 85.371 | — | 0.126 |
| Polars | — | 5.530 | — | 0.007 |
| DuckDB | — | 20.340 | — | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas input) | A100 | 212.035 | 104.290 | 316.325 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 176.671 | 0.000 | 176.671 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 5.401 | 1.458 | 0.553 | 0.435 |
| cuDF (GPU) | 5.713 | — | 0.010 | — |
| pandas (eager) | — | 42.126 | — | 0.048 |
| Polars | — | 1.421 | — | 0.003 |
| DuckDB | — | 33.299 | — | 0.035 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native categorical input) | A100 | 399.119 | 121.337 | 520.456 | 0 | 0 |
    | Parakeet (native categorical input) | 32-core CPU | 429.519 | 0.000 | 429.519 | 0 | 0 |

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
| Parakeet (NumPy broadcast) | 0.306 | 0.523 |
| Parakeet (comprehension) | 0.287 | 0.297 |
| Parakeet (par.* combinators) | 0.290 | 0.302 |
| Parakeet (par.map) | 0.237 | 0.298 |
| Parakeet (for loop) | 0.272 | 0.304 |
| Numba (parallel) | 0.089 | 0.756 |
| Faiss (IndexFlatL2) | 0.051 | 0.001 |
| SciPy (cKDTree) | 2.202 | 0.003 |
| scikit-learn (brute) | 3.774 | 0.012 |
| PyKeOps | 0.072 | 5.536 |
| NumPy | 7.205 | 0.009 |
| PyTorch (cdist) | 77.815 | 0.074 |
| torch.compile | 0.137 | 4.120 |
| PyTorch (blocked GEMM) | 72.077 | 0.065 |
| torch.compile (blocked GEMM) | 14.996 | 0.125 |
| JAX jit (blocked GEMM) | 0.287 | 0.081 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 415.160 | 0.000 | 415.160 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 295.030 | 0.000 | 295.030 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 300.801 | 0.000 | 300.801 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 296.159 | 0.000 | 296.159 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 302.367 | 0.000 | 302.367 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.895 | 0.723 |
| Parakeet (par.nn helpers) | 1.018 | 0.643 |
| Parakeet (comprehension) | 1.037 | 0.744 |
| Parakeet (par.* combinators) | 1.416 | 0.710 |
| Parakeet (for loop) | 0.651 | 0.211 |
| Numba (parallel) | 5.964 | 1.206 |
| PyKeOps | 0.174 | 5.607 |
| SciPy (cdist) | 1.408 | 0.004 |
| NumPy | 7.927 | 0.008 |
| PyTorch (cdist) | 84.991 | 0.092 |
| torch.compile | 0.116 | 1.036 |
| PyTorch (blocked GEMM) | 83.853 | 0.068 |
| torch.compile (blocked GEMM) | 21.005 | 0.150 |
| JAX jit (blocked GEMM) | 0.526 | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 720.065 | 0.000 | 720.065 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 640.540 | 0.000 | 640.540 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 741.508 | 0.000 | 741.508 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 707.391 | 0.000 | 707.391 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 208.553 | 0.000 | 208.553 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.095 | 0.033 |
| Parakeet (comprehension) | 0.975 | 0.002 |
| Parakeet (par.* combinators) | 1.049 | 0.002 |
| Parakeet (par.map) | 0.984 | 0.002 |
| Parakeet (for loop) | 0.998 | 0.002 |
| Numba (parallel) | 11.728 | 0.007 |
| Faiss (IndexFlatL2) | 8.997 | 0.008 |
| SciPy (cKDTree) | 9.587 | 0.010 |
| scikit-learn (brute) | 131.936 | 0.137 |
| PyKeOps | 6.015 | 5.587 |
| NumPy | 311.851 | 0.317 |
| PyTorch (cdist) | 96.363 | 0.098 |
| torch.compile | 38.997 | 0.929 |
| PyTorch (blocked GEMM) | 333.326 | 0.351 |
| torch.compile (blocked GEMM) | 1.107 | 0.896 |
| JAX jit (blocked GEMM) | 3.291 | 0.060 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.511 | 0.000 | 30.511 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.314 | 0.004 |
| Parakeet (par.nn helpers) | 3.303 | 0.004 |
| Parakeet (comprehension) | 3.255 | 0.005 |
| Parakeet (par.* combinators) | 3.370 | 0.005 |
| Parakeet (for loop) | 3.585 | 0.005 |
| Numba (parallel) | 13.803 | 0.010 |
| PyKeOps | 4.645 | 5.613 |
| SciPy (cdist) | 77.491 | 0.080 |
| NumPy | 346.779 | 0.343 |
| PyTorch (cdist) | 115.023 | 0.137 |
| torch.compile | 4.136 | 1.056 |
| PyTorch (blocked GEMM) | 373.782 | 0.393 |
| torch.compile (blocked GEMM) | 1.393 | 1.213 |
| JAX jit (blocked GEMM) | 4.301 | 0.070 |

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
| Parakeet (NumPy broadcast) | 1.397 | 0.610 |
| Parakeet (par.nn helpers) | 0.959 | 0.931 |
| Parakeet (par.* combinators) | 1.167 | 0.765 |
| Numba (parallel) | 6.422 | 0.972 |
| NumPy | 6.319 | 0.026 |
| PyTorch SDPA | 154.606 | 0.367 |
| torch.compile | 161.986 | 0.236 |
| JAX jit (causal SDPA) | 1.204 | 0.074 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 607.637 | 0.000 | 607.637 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 928.580 | 0.000 | 928.580 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 762.768 | 0.000 | 762.768 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.732 | 0.415 |
| Parakeet (par.nn helpers) | 1.897 | 0.410 |
| Parakeet (par.* combinators) | 1.744 | 0.526 |
| Numba (parallel) | 38.665 | 0.606 |
| NumPy | 2.666 | 0.008 |
| PyTorch (cross_entropy) | 16.935 | 0.020 |
| torch.compile | 0.198 | 1.165 |
| JAX jit (blocked logsumexp) | 1.996 | 0.081 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 411.409 | 0.000 | 411.409 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 407.035 | 0.000 | 407.035 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 523.096 | 0.000 | 523.096 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.494 | 0.258 |
| Parakeet (comprehension) | 0.495 | 0.247 |
| Parakeet (NumPy broadcast) | 0.491 | 0.251 |
| Parakeet (for loop) | 0.494 | 0.247 |
| Numba (parallel) | 0.142 | 1.386 |
| Numba (serial) | 0.307 | 0.320 |
| NumPy | 0.751 | 0.001 |
| PyTorch (scatter_add) | 0.628 | 0.001 |
| torch.compile | 0.647 | 0.965 |
| JAX jit (segment sum) | 0.462 | 0.062 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 255.610 | 0.000 | 255.610 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 244.688 | 0.000 | 244.688 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 248.350 | 0.000 | 248.350 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 244.669 | 0.000 | 244.669 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.0 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`3ae53e3a0255`](https://github.com/iskandr/parakeet/commit/3ae53e3a025561d270a818e64e332a4454b80acf).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-40GB · GCP `a2-highgpu-1g` in `us-east1-b` | 3.12.3 | 2.4.6 | 2.16.0+cu132 | 0.12.2 |
| 32-core CPU | 32 physical cores · GCP `n2-standard-64` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.16.0+cu132 | 0.12.2 |



### Backend failure & cross-backend parity audit

Parakeet and comparator arm failures (excluding expected baseline OOMs): **0**.

Cross-backend Parakeet coverage gaps (**58** arm(s) succeeded on one backend and failed or did not run on another):

| Stage | Workload | Parakeet arm | Succeeded on | Failed / missing on | Reason |
|---|---|---|---|---|---|
| `bio` | `bam_pileup_2m` | Parakeet (naive loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `bam_pileup_2m` | Parakeet (scatter, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `contact_map_4096` | Parakeet (cell list, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `contact_map_4096` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `edit_distance_1000x256` | Parakeet (Myers, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `edit_distance_1000x256` | Parakeet (naive DP, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `fastq_kmers_10k` | Parakeet (read comprehension) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `fastq_kmers_10k` | Parakeet (rolling loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `gotoh_align_200x128` | Parakeet (traceback, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `gotoh_align_200x128` | Parakeet (traceback, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `kabsch_rmsd_2000x128` | Parakeet (naive loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `patro_longread_rna` | Parakeet (packed, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `ramachandran_500x256` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `rnaseq_quant_100k` | Parakeet (k-mer + EM, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `rnaseq_quant_100k` | Parakeet (rolling EC + EM, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `tanimoto_256x8192` | Parakeet (naive loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `tanimoto_256x8192` | Parakeet (tiled, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `dtw_1000x128` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `pagerank_100k` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `index_networks` | `projected_moments` | Parakeet (CPU) | 32-core CPU | A100 | not run / missing on this backend |
| `index_networks` | `projected_moments` | Parakeet (NVRTC) | A100 | 32-core CPU | not run / missing on this backend |
| `index_networks` | `projected_moments` | Parakeet (PTX) | A100 | 32-core CPU | not run / missing on this backend |
| `isovar` | `isovar_assembly` | Parakeet (1T) | 32-core CPU | A100 | not run / missing on this backend |
| `isovar` | `isovar_assembly` | Parakeet (par.parfor, 32T) | 32-core CPU | A100 | not run / missing on this backend |
| `nanogpt` | `large_B32_T256_C384_L6` | parakeet_batched_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `large_B32_T256_C384_L6` | parakeet_nn_module_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `med_B32_T128_C256_L4` | parakeet_batched_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `med_B32_T128_C256_L4` | parakeet_nn_module_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `small_B16_T64_C128_L2` | parakeet_batched_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `small_B16_T64_C128_L2` | parakeet_nn_module_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `pandas` | `gc_content_10m` | Parakeet (loop) | A100 | 32-core CPU | not run / missing on this backend |
| `pandas` | `gc_content_10m` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `black_scholes_2m` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `ema_scan_10m` | Parakeet (1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `jacobi_2d_1024` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `kmeans_200k` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `mandelbrot_1024` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `nbody_4096` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `causal` | parakeet-helpers | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `causal` | parakeet-numpy | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `causal` | parakeet-par | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `cce` | parakeet-helpers | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `cce` | parakeet-numpy | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `cce` | parakeet-par | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `nn` | parakeet-comp | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `nn` | parakeet-loop | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `nn` | parakeet-map | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `nn` | parakeet-numpy | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `nn` | parakeet-par | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `rbf` | parakeet-comp | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `rbf` | parakeet-helpers | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `rbf` | parakeet-loop | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `rbf` | parakeet-numpy | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `rbf` | parakeet-par | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `split` | parakeet-comp | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `split` | parakeet-loop | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `split` | parakeet-numpy | 32-core CPU | A100 | not run / missing on this backend |
| `shape_reuse` | `split` | parakeet-par | 32-core CPU | A100 | not run / missing on this backend |

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.0/benchmarks)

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
| Parakeet (planned) | 0.168 | 0.617 | 0.908 | 0.340 |
| Parakeet (source order) | 0.167 | 0.606 | 0.357 | 0.133 |
| JAX jit (factored) | 0.243 | 1.643 | 0.294 | 0.053 |
| PyTorch (factored) | 0.103 | 0.200 | 0.070 | 0.024 |
| PyTorch (torch.compile) | 0.108 | 0.217 | 3.022 | 3.146 |
| Numba (factored) | — | 0.207 | — | 1.063 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 575.548 | 318.175 | 893.723 | 0 | 0 |
    | Parakeet (source order) | A100 | 350.549 | 0.459 | 351.007 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 216.851 | 0.000 | 216.851 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 130.261 | 0.000 | 130.261 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.116 | 0.334 | 0.652 | 0.263 |
| Parakeet (source order) | 3.462 | 0.215 | 0.510 | 0.117 |
| JAX jit (factored) | 0.102 | 0.197 | 0.159 | 0.040 |
| PyTorch (factored) | 0.069 | 0.099 | 0.028 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.107 | 0.541 | 0.885 |
| Numba (parallel) | — | 0.042 | — | 0.639 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 292.986 | 353.616 | 646.602 | 0 | 0 |
    | Parakeet (source order) | A100 | 227.180 | 275.443 | 502.622 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 259.369 | 0.000 | 259.369 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 115.580 | 0.000 | 115.580 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.116 | 0.341 | 1.678 | 1.662 |
| Parakeet (source order) | 5.722 | 2.097 | 0.567 | 0.141 |
| JAX jit (factored) | 0.105 | 0.752 | 0.142 | 0.046 |
| PyTorch (factored) | 0.065 | 0.122 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.036 | 0.433 | 0.725 |
| Numba (parallel) | — | 0.031 | — | 0.832 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,320.329 | 351.882 | 1,672.211 | 0 | 0 |
    | Parakeet (source order) | A100 | 237.746 | 319.644 | 557.390 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,659.909 | 0.000 | 1,659.909 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 136.842 | 0.000 | 136.842 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.568 | 6.301 | 1.319 | 0.406 |
| Parakeet (separate projections) | 1.568 | 6.764 | 1.865 | 0.139 |
| JAX jit (factored) | 1.576 | 22.894 | 6.997 | 0.083 |
| PyTorch (factored) | 1.299 | 11.981 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.550 | 12.203 | 0.672 | 0.757 |
| Numba (factored) | — | 13.781 | — | 0.486 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 377.681 | 801.471 | 1,179.153 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 426.955 | 1,426.136 | 1,853.091 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 393.116 | 0.000 | 393.116 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 127.846 | 0.000 | 127.846 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.203 | Not run on this backend | 0.346 | — |
| Parakeet (NVRTC) | 0.212 | Not run on this backend | 0.117 | — |
| JAX jit | 0.251 | 0.565 | 0.143 | 0.015 |
| PyTorch (eager) | 0.293 | 7.375 | 0.014 | 0.008 |
| PyTorch (torch.compile) | 0.107 | 0.548 | 0.573 | 0.800 |
| Parakeet (CPU) | Not run on this backend | 0.688 | — | 0.262 |
| Numba (parallel) | — | 6.673 | — | 0.627 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 192.058 | 150.248 | 342.307 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.413 | 98.354 | 113.767 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 258.868 | 0.000 | 258.868 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.963 | 29.226 | 0.924 | 0.737 |
| JAX jit (sorted segment reductions) | 1.220 | 53.028 | 0.394 | 0.325 |
| PyTorch (scatter_reduce + autograd) | 1.676 | 48.832 | 0.135 | 0.066 |
| Numba (parallel) | — | 10.731 | — | 1.792 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 575.858 | 333.341 | 909.199 | 0 | 0 |
    | Parakeet | 32-core CPU | 536.602 | 0.000 | 536.602 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.423 | 3.916 | 0.386 | 0.004 |
| JAX jit (rolling hyperplane JVP) | 5.008 | 50.803 | 0.153 | 0.158 |
| PyTorch (rolling hyperplane JVP) | 240.628 | 189.082 | 0.240 | 0.188 |
| Numba (parallel wavefront JVP) | — | 11.848 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 213.561 | 159.260 | 372.821 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.095 | 3.754 | 0.578 | 0.004 |
| JAX jit (rolling hyperplanes) | 5.819 | 16.076 | 0.163 | 0.125 |
| PyTorch (rolling hyperplanes) | 120.515 | 94.045 | 0.216 | 0.099 |
| Numba (parallel wavefront) | — | 5.900 | — | 1.064 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 362.505 | 198.784 | 561.289 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.136 | 0.549 | 0.622 | 0.503 |
| Parakeet (Arrow input) | 20.396 | 12.711 | 0.459 | 0.298 |
| cuDF (GPU Categorical) | 4.078 | — | 0.037 | — |
| pandas Categorical | — | 2.866 | — | 0.003 |
| PyArrow (compute) | — | 379.382 | — | 0.402 |
| Polars (Categorical) | — | 8.235 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 459.464 | 125.476 | 584.941 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 301.064 | 123.067 | 424.131 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 379.770 | 0.000 | 379.770 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 278.212 | 0.000 | 278.212 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.141 | 0.834 | 0.212 | 0.118 |
| JAX jit (static dictionary) | 0.205 | 1.204 | 0.088 | 0.056 |
| PyTorch (static dictionary) | 0.085 | 4.094 | 0.036 | 0.003 |
| PyTorch (torch.compile) | 0.079 | 17.196 | 2.907 | 3.425 |
| Numba (parallel) | — | 5.999 | — | 0.616 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 139.113 | 69.463 | 208.576 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 115.518 | 0.000 | 115.518 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.355 | 6.987 | 0.439 | 0.340 |
| JAX jit (packed gather) | 0.381 | 9.772 | 0.108 | 0.068 |
| PyTorch (packed gather) | 1.632 | 92.556 | 0.091 | 0.088 |
| PyTorch (torch.compile) | 0.280 | 3.486 | 3.192 | 3.033 |
| Numba (parallel) | — | 2.231 | — | 0.723 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 356.376 | 70.704 | 427.080 | 0 | 0 |
    | Parakeet | 32-core CPU | 221.850 | 0.000 | 221.850 | 0 | 0 |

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
| Parakeet | 0.496 | 2.531 | 2.603 | 0.300 |
| PyTorch matmul | 0.058 | 3,100.834 | 0.156 | 3.160 |
| torch.compile | 0.132 | 3,034.604 | 0.130 | 3.204 |
| JAX (jit) | 0.132 | 1.907 | 1.247 | 0.030 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 620.175 | 1,790.677 | 2,410.852 | 0 | 0 |
    | Parakeet | 32-core CPU | 294.755 | 0.000 | 294.755 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.508 | 0.998 | 2.414 | 0.576 |
| PyTorch matmul | 0.103 | 111.656 | 0.001 | 0.112 |
| torch.compile | 0.119 | 111.498 | 0.164 | 0.233 |
| JAX (jit) | 0.096 | 0.943 | 1.336 | 0.026 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 621.107 | 1,777.788 | 2,398.894 | 0 | 0 |
    | Parakeet | 32-core CPU | 572.672 | 0.000 | 572.672 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.505 | 3.273 | 2.509 | 0.217 |
| PyTorch matmul | 0.051 | 3.807 | 0.131 | 0.013 |
| torch.compile | 0.113 | 3.161 | 0.131 | 0.093 |
| JAX (jit) | 0.137 | 1.210 | 1.322 | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 315.389 | 2,047.582 | 2,362.971 | 0 | 0 |
    | Parakeet | 32-core CPU | 213.331 | 0.000 | 213.331 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.510 | 0.919 | 2.385 | 0.416 |
| PyTorch matmul | 0.099 | 0.329 | 0.001 | 0.002 |
| torch.compile | 0.116 | 0.361 | 0.157 | 0.110 |
| JAX (jit) | 0.105 | 0.667 | 1.301 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 349.491 | 2,027.517 | 2,377.008 | 0 | 0 |
    | Parakeet | 32-core CPU | 413.640 | 0.000 | 413.640 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 17.893 | 4.507 | 0.025 | 0.386 |
| PyTorch eager | 0.504 | 6.050 | 0.001 | 0.004 |
| torch.compile | 0.452 | 1.494 | 1.370 | 1.701 |
| JAX (jit value_and_grad) | 0.195 | 3.306 | 0.207 | 0.074 |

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
| Parakeet (native module) | 10.279 | 22.377 | 10.028 | 5.229 |
| PyTorch eager | 7.118 | 10.885 | 0.008 | 0.012 |
| torch.compile | 2.937 | 4.578 | 11.775 | 3.679 |
| JAX (jit value_and_grad) | 1.243 | 20.154 | 62.783 | 0.672 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 1,580.812 | 1,580.812 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.667 | 3.015 | 2.450 | 0.791 |
| PyTorch eager | 0.255 | 0.765 | 0.085 | 0.006 |
| torch.compile | 0.278 | 0.888 | 4.155 | 4.122 |
| JAX (jit) | 0.394 | 1.034 | 9.047 | 0.037 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,713.792 | 637.115 | 2,350.907 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 680.481 | 0.000 | 680.481 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.678 | 5.891 | 3.493 | 0.614 |
| xarray with CuPy | 0.779 | — | 0.418 | — |
| JAX (jit) | 0.217 | 38.516 | 0.432 | 0.088 |
| PyTorch (eager) | 0.489 | 14.945 | 0.041 | 0.019 |
| PyTorch (torch.compile) | 0.107 | 0.736 | 4.170 | 3.329 |
| xarray with NumPy | — | 71.689 | — | 0.070 |
| Numba (parallel) | — | 2.999 | — | 0.867 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 465.894 | 329.874 | 795.768 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 493.964 | 0.000 | 493.964 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.894 | 2.093 | 0.688 | 0.462 |
| xarray with CuPy | 1.402 | — | 0.161 | — |
| JAX (jit) | 0.120 | 1.510 | 0.273 | 0.040 |
| PyTorch (eager) | 0.140 | 0.739 | 0.077 | 0.003 |
| PyTorch (torch.compile) | 0.061 | 0.859 | 1.223 | 0.840 |
| xarray with NumPy | — | 29.440 | — | 0.042 |
| Numba (parallel) | — | 0.023 | — | 0.577 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 379.794 | 298.620 | 678.414 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 455.856 | 0.000 | 455.856 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.533 | 3.757 | 0.501 | 0.280 |
| CuPy sparse | 1.134 | — | 9.942 | — |
| PyTorch (sparse CSR) | 0.327 | 0.460 | 0.067 | 0.025 |
| JAX (jit segment_sum) | 1.070 | 32.262 | 0.126 | 0.093 |
| SciPy sparse | — | 44.515 | — | 0.046 |
| Numba (parallel) | — | 11.997 | — | 1.124 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 327.919 | 167.117 | 495.037 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 272.511 | 0.000 | 272.511 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.493 | 1.775 | 0.564 | 0.325 |
| CuPy | 2.277 | — | 6.751 | — |
| Parakeet (Arrow batch to result) | 6.720 | 4.747 | 0.010 | 0.006 |
| PyTorch (eager) | 1.155 | 2.711 | 0.117 | 0.006 |
| JAX (jit) | 0.263 | 2.364 | 0.372 | 0.169 |
| NumPy | — | 4.441 | — | 0.008 |
| Numba (parallel) | — | 18.075 | — | 1.412 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 322.928 | 231.607 | 554.535 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 318.060 | 0.000 | 318.060 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 34.765 | 23.484 | 4.211 | 0.889 |
| CuPy | 2.192 | — | 5.712 | — |
| PyTorch (unique + bincount) | 2.340 | 6.492 | 0.141 | 0.010 |
| JAX (jit sort + segment_sum) | 1.635 | 9.899 | 0.147 | 0.113 |
| NumPy | — | 68.773 | — | 0.073 |
| Numba (parallel) | — | 0.340 | — | 2.449 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 756.554 | 223.711 | 980.265 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 711.041 | 0.000 | 711.041 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.297 | 1.423 | 2.265 | 0.768 |
| CuPy | 1.069 | — | 2.198 | — |
| PyTorch (eager) | 0.674 | 19.783 | 0.187 | 0.018 |
| JAX (jit) | 7.287 | 14.551 | 1.787 | 0.715 |
| NumPy | — | 65.560 | — | 0.071 |
| Numba (parallel) | — | 0.378 | — | 1.751 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,126.441 | 1,114.345 | 2,240.787 | 0 | 0 |
    | Parakeet | 32-core CPU | 657.772 | 0.000 | 657.772 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.389 | 1.337 | 0.781 | 0.703 |
| CuPy | 0.552 | — | 1.196 | — |
| PyTorch (autograd) | 1.112 | 1.112 | 0.108 | 0.005 |
| JAX (jit value_and_grad) | 0.155 | 0.538 | 0.235 | 0.074 |
| NumPy | — | 2.982 | — | 0.003 |
| Numba (parallel) | — | 0.064 | — | 1.396 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 446.715 | 327.573 | 774.287 | 0 | 0 |
    | Parakeet | 32-core CPU | 697.894 | 0.000 | 697.894 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.234 | 0.821 | 1.547 | 0.492 |
| CuPy | 0.332 | — | 0.342 | — |
| PyTorch (eager) | 0.257 | 0.522 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.075 | 11.988 | 3.978 | 3.292 |
| JAX (jit) | 0.121 | 0.497 | 0.094 | 0.046 |
| NumPy | — | 1.927 | — | 0.002 |
| Numba (parallel) | — | 0.044 | — | 0.653 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,418.850 | 122.192 | 1,541.043 | 3 | 0 |
    | Parakeet | 32-core CPU | 488.982 | 0.000 | 488.982 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.416 | 2.686 | 0.996 | 0.820 |
| CuPy | 0.967 | — | 0.002 | — |
| PyTorch (autograd) | 1.361 | 1.695 | 0.002 | 0.120 |
| JAX (jit value_and_grad) | 0.166 | 1.171 | 0.171 | 0.083 |
| NumPy | — | 5.549 | — | 0.006 |
| Numba (parallel) | — | 0.087 | — | 1.135 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 574.281 | 413.925 | 988.206 | 5 | 0 |
    | Parakeet | 32-core CPU | 814.928 | 0.000 | 814.928 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.240 | 0.659 | 1.170 | 0.256 |
| CuPy | 0.138 | — | 0.355 | — |
| PyTorch (eager) | 0.108 | 0.287 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.108 | 0.084 | 0.721 | 0.746 |
| JAX (jit) | 0.126 | 0.133 | 0.401 | 0.036 |
| NumPy | — | 1.623 | — | 0.002 |
| Numba (parallel) | — | 23.989 | — | 2.676 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 327.036 | 694.830 | 1,021.866 | 0 | 0 |
    | Parakeet | 32-core CPU | 252.438 | 0.000 | 252.438 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.365 | 0.047 | 0.252 | 0.141 |
| RDKit bulk (CPU) | 0.142 | 0.092 | 0.000 | 0.001 |
| PyTorch (LUT popcount) | 0.321 | 0.437 | 0.034 | 0.001 |
| PyTorch (torch.compile) | 0.058 | 0.078 | 0.814 | 0.982 |
| JAX (jit popcount) | 0.120 | 0.043 | 0.073 | 0.068 |
| Numba (parallel) | — | 5.995 | — | 0.550 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 167.660 | 80.697 | 248.357 | 0 | 0 |
    | Parakeet | 32-core CPU | 139.429 | 0.000 | 139.429 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.508 | 30.342 | 0.050 | 0.032 |
| RDKit parse and bulk (CPU) | 30.419 | 19.306 | 0.030 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.249 | 2.014 | 0.591 | 0.412 |
| JAX ragged_dot | 1.104 | 35.205 | 7.059 | 0.086 |
| PyTorch (grouped matmul) | 1.872 | 2.653 | 0.032 | 0.045 |
| Numba (parallel) | — | 2.825 | — | 0.811 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 427.481 | 150.694 | 578.175 | 0 | 0 |
    | Parakeet | 32-core CPU | 285.504 | 0.000 | 285.504 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.216 | 0.316 | 0.366 | 0.160 |
| CuPy | 0.578 | — | 0.648 | — |
| PyTorch (eager) | 0.454 | 9.204 | 0.112 | 0.010 |
| PyTorch (torch.compile) | 0.333 | 5.790 | 3.366 | 3.457 |
| JAX (jit) | 0.357 | 4.973 | 0.132 | 0.064 |
| NumPy | — | 17.404 | — | 0.019 |
| Numba (parallel) | — | 0.136 | — | 0.605 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 295.427 | 66.549 | 361.976 | 0 | 0 |
    | Parakeet | 32-core CPU | 156.288 | 0.000 | 156.288 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.205 | 0.209 | 0.225 | 0.126 |
| CuPy | 0.396 | — | 0.217 | — |
| PyTorch (eager) | 0.286 | 5.401 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.313 | 5.442 | 0.290 | 0.693 |
| JAX (jit) | 0.315 | 4.055 | 0.046 | 0.045 |
| NumPy | — | 6.666 | — | 0.008 |
| Numba (parallel) | — | 0.159 | — | 0.342 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 151.340 | 70.705 | 222.046 | 0 | 0 |
    | Parakeet | 32-core CPU | 123.527 | 0.000 | 123.527 | 0 | 0 |

<!-- end measurements -->
