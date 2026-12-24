# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.10 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.10) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 10.006 | 105.945 | 1.378 | 0.701 |
| Parakeet (comprehension) | 9.992 | 105.751 | 0.346 | 0.398 |
| Parakeet (par.* combinators) | 10.028 | 109.385 | 1.000 | 0.405 |
| Parakeet (par.map) | 9.999 | 109.135 | 0.345 | 0.402 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.973 | 395.574 | 0.195 | 0.441 |
| torch.compile | 5.830 | 271.661 | 8.869 | 14.547 |
| PyTorch (blocked GEMM) | 14.553 | 3,963.982 | 0.016 | 4.147 |
| torch.compile (broadcast) | 18.560 | — | 4.493 | — |
| JAX jit | 32.714 | — | 4.810 | — |
| JAX jit (blocked GEMM) | 8.217 | 145.857 | 2.214 | 0.327 |
| Faiss (IndexFlatL2) | 5.181 | 82.774 | 0.078 | 0.153 |
| PyKeOps | 15.865 | 327.630 | 0.141 | 7.460 |
| Numba (parallel) | — | 477.006 | — | 1.673 |
| SciPy (cKDTree) | — | 997.631 | — | 1.049 |
| scikit-learn (brute) | — | 1,588.950 | — | 1.631 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 294.095 | — | 2.273 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 671.122 | 667.286 | 1,338.408 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 329.853 | 1.292 | 331.145 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 328.876 | 655.761 | 984.638 | 0 | 0 |
    | Parakeet (par.map) | A100 | 328.447 | 1.323 | 329.770 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 480.435 | 0.000 | 480.435 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 291.019 | 0.000 | 291.019 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 297.393 | 0.000 | 297.393 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 292.082 | 0.000 | 292.082 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.547 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.649 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.724 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.713 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.347 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.699 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.433 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.742 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.934 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.907 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.558 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.934 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.363 | 91.691 | 1.944 | 0.887 |
| Parakeet (par.nn helpers) | 12.367 | 91.708 | 0.386 | 0.719 |
| Parakeet (comprehension) | 11.419 | 89.812 | 0.977 | 0.822 |
| Parakeet (par.* combinators) | 11.426 | 91.849 | 0.382 | 0.798 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.444 | 393.683 | 0.032 | 0.448 |
| torch.compile | 3.817 | 166.623 | 4.674 | 1.281 |
| PyTorch (blocked GEMM) | 13.102 | 2,611.872 | 0.024 | 2.696 |
| torch.compile (broadcast) | 9.859 | — | 5.307 | — |
| JAX jit | 20.725 | — | 1.715 | — |
| JAX jit (blocked GEMM) | 6.109 | 178.159 | 2.524 | 0.259 |
| PyKeOps | 11.047 | 281.691 | 0.122 | 5.617 |
| Numba (parallel) | — | 321.143 | — | 1.485 |
| SciPy (cdist) | — | 4,786.953 | — | 5.045 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 257.368 | — | 1.292 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 359.541 | 1,567.654 | 1,927.194 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 368.071 | 1.100 | 369.172 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 248.406 | 713.309 | 961.715 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 365.084 | 1.165 | 366.249 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 789.282 | 0.000 | 789.282 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 624.670 | 0.000 | 624.670 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 730.822 | 0.000 | 730.822 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 703.721 | 0.000 | 703.721 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.477 | 102.422 | 4.350 | 0.725 |
| Parakeet (par.nn helpers) | 5.457 | 102.595 | 0.287 | 0.719 |
| Parakeet (par.* combinators) | 5.432 | 102.602 | 4.199 | 0.874 |
| CuPy | 35.520 | — | 1.113 | — |
| PyTorch SDPA | 3.372 | 6,924.078 | 0.013 | 7.362 |
| torch.compile | 3.433 | 5,901.723 | 0.132 | 6.192 |
| JAX jit | 6.659 | — | 2.574 | — |
| JAX jit (causal SDPA) | 6.578 | 538.154 | 0.658 | 0.476 |
| Numba (parallel) | — | 533.498 | — | 1.753 |
| NumPy | — | 3,666.308 | — | 3.959 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 273.383 | 4,065.969 | 4,339.352 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 273.372 | 3.539 | 276.912 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 359.706 | 3,828.527 | 4,188.233 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 616.040 | 0.000 | 616.040 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 613.783 | 0.000 | 613.783 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 768.303 | 0.000 | 768.303 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 0.681 | 1.803 | 0.733 | 0.259 |
| Parakeet (comprehension) | 0.764 | 1.761 | 0.594 | 0.243 |
| Parakeet (NumPy broadcast) | 0.801 | 1.801 | 0.368 | 0.252 |
| Parakeet (for loop) | 0.800 | 1.754 | 0.467 | 0.247 |
| CuPy | 13.489 | — | 1.115 | — |
| PyTorch (scatter_add) | 10.631 | 36.091 | 0.069 | 0.037 |
| torch.compile | 5.384 | 36.491 | 0.812 | 0.908 |
| JAX jit | 6.819 | — | 0.493 | — |
| JAX jit (segment sum) | 8.637 | 37.623 | 0.480 | 0.090 |
| Numba (parallel) | — | 2.918 | — | 1.295 |
| Numba (serial) | — | 19.579 | — | 0.310 |
| NumPy | — | 54.929 | — | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 305.990 | 420.217 | 726.207 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 291.110 | 297.636 | 588.746 | 0 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 302.845 | 59.382 | 362.227 | 2 | 0 |
    | Parakeet (for loop) | A100 | 289.837 | 170.844 | 460.681 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 254.537 | 0.000 | 254.537 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 239.823 | 0.000 | 239.823 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 248.212 | 0.000 | 248.212 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 243.481 | 0.000 | 243.481 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 675.073 | 37.628 | 2.540 | 0.979 |
| Parakeet (BFS->DFS) | 675.455 | 37.147 | 2.478 | 1.176 |
| XGBoost (CUDA hist, 1 tree) | 7.725 | — | 0.054 | — |
| CatBoost (CUDA, 1 tree) | 1,215.212 | — | 0.363 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 169.302 | — | 0.904 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 198.453 | — | 1.014 |
| CatBoost (CPU, 1 tree) | — | 135.161 | — | 0.203 |
| scikit-learn (HistGB) | — | 378.934 | — | 0.445 |
| LightGBM (1 tree) | — | 7.969 | — | 0.788 |
| XGBoost (hist, 1 tree) | — | 2.935 | — | 0.390 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 886.861 | 326.171 | 1,213.033 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,023.699 | 392.263 | 1,415.963 | 6 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 725.076 | 0.000 | 725.076 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 870.028 | 0.000 | 870.028 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 806.149 | 0.000 | 806.149 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,134.230 | 0.000 | 1,134.230 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 382.189 | 18.660 | 0.442 | 0.023 |
| Parakeet (BFS->DFS) | 376.232 | 18.392 | 0.401 | 0.024 |
| XGBoost (CUDA hist, 1 tree) | 7.185 | — | 0.010 | — |
| CatBoost (CUDA, 1 tree) | 1,210.306 | — | 0.292 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 94.986 | — | 0.101 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 97.395 | — | 0.099 |
| CatBoost (CPU, 1 tree) | — | 132.891 | — | 0.146 |
| scikit-learn (HistGB) | — | 375.874 | — | 0.381 |
| LightGBM (1 tree) | — | 19.978 | — | 0.127 |
| XGBoost (hist, 1 tree) | — | 2.570 | — | 0.034 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.554 | 178.881 | 2.964 | 0.580 |
| Parakeet (par.nn helpers) | 13.512 | 179.158 | 0.248 | 0.576 |
| Parakeet (par.* combinators) | 13.129 | 179.514 | 0.741 | 0.692 |
| CuPy | 19.286 | — | 0.936 | — |
| PyTorch (cross_entropy) | 6.014 | 204.581 | 0.008 | 0.257 |
| torch.compile | 3.249 | 144.214 | 2.064 | 1.225 |
| JAX jit | 4.381 | — | 2.314 | — |
| JAX jit (blocked logsumexp) | 7.513 | 108.627 | 1.654 | 0.186 |
| Numba (parallel) | — | 871.234 | — | 1.492 |
| NumPy | — | 900.056 | — | 0.963 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,464.983 | 480.069 | 2,945.052 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 230.285 | 0.785 | 231.070 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 276.350 | 447.473 | 723.822 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 398.660 | 0.000 | 398.660 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 395.203 | 0.000 | 395.203 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 510.233 | 0.000 | 510.233 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.440 | 12.677 | 0.527 | 0.052 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.158 | 17.918 | 9.483 | 7.030 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.557 | 16.178 | 6.790 | 7.225 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.461 | Not run on this backend | 10.721 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.599 | Not run on this backend | 8.150 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.440 | 9.298 | 16.679 | 20.016 | 6.1e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.320 | — | 6.117 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 4.647 | — | 10.511 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.392 | 14.041 | 59.211 | 0.561 | 1e-07 | 1e-07 | — |
| JAX jit TF32 | 1.821 | — | 18.571 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,331.287 | 3,815.926 | 9,147.213 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,686.698 | 1,928.015 | 6,614.713 | 19 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,328.165 | 8,199.458 | 10,527.624 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,603.859 | 5,375.351 | 7,979.210 | 49 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 6,985.193 | 0.000 | 6,985.193 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,178.380 | 0.000 | 7,178.380 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 23.578 | 73.195 | 0.037 | 0.109 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.794 | 87.722 | 9.162 | 10.351 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.347 | 99.820 | 8.157 | 11.058 | 1.6e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 5.605 | Not run on this backend | 9.921 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 6.231 | Not run on this backend | 5.879 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 8.588 | 48.271 | 13.100 | 8.551 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.217 | — | 10.169 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.473 | — | 10.804 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.673 | 119.312 | 89.917 | 0.813 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.804 | — | 27.638 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,323.072 | 2,494.983 | 8,818.056 | 37 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,819.250 | 1,028.485 | 7,847.735 | 47 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,894.347 | 5,706.894 | 9,601.240 | 102 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,838.454 | 1,747.000 | 5,585.453 | 127 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,211.559 | 0.000 | 10,211.559 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 10,887.426 | 0.000 | 10,887.426 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.190 | 458.053 | 0.070 | 0.527 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.031 | 380.003 | 9.042 | 13.892 | 1.8e-07 | 1.4e-07 | 272 |
| Parakeet par.nn.Module FP32 | 46.149 | 382.104 | 8.935 | 15.308 | 1.8e-07 | 1.4e-07 | 286 |
| Parakeet NumPy functional TF32 | 17.009 | Not run on this backend | 5.652 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 19.564 | Not run on this backend | 5.641 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.676 | 259.898 | 17.728 | 10.379 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.830 | — | 15.759 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.664 | — | 12.334 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 49.395 | 509.186 | 80.170 | 1.432 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.504 | — | 28.554 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 8,003.314 | 404.867 | 8,408.182 | 49 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,979.337 | 480.185 | 8,459.522 | 50 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,893.281 | 284.124 | 5,177.405 | 134 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,920.476 | 293.252 | 5,213.728 | 135 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,400.015 | 0.000 | 13,400.015 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 14,833.628 | 0.000 | 14,833.628 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.10/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.120 | 379.139 | 0.666 | 2.053 |
| Parakeet (2D comprehension) | 5.247 | 371.549 | 0.429 | 0.657 |
| PyTorch (CUDA eager) | 98.889 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.525 | — | 3.820 | — |
| JAX (CUDA jit) | 13.286 | — | 11.749 | — |
| Numba (parallel) | — | 306.089 | — | 1.169 |
| PyTorch (shifted stencil) | — | 3,912.304 | — | 3.802 |
| PyTorch (torch.compile) | — | 1,243.632 | — | 15.572 |
| JAX (jit shifted stencil) | — | 917.072 | — | 1.256 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 477.343 | 170.080 | 647.423 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 255.600 | 164.815 | 420.415 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,674.214 | 0.000 | 1,674.214 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 292.129 | 0.000 | 292.129 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.676 | 118.527 | 2.771 | 0.978 |
| Parakeet (online parfor, O(N) mem) | 423.733 | 184.264 | 1.323 | 0.981 |
| PyTorch (CUDA eager) | 16.304 | — | 0.222 | — |
| PyTorch (CUDA torch.compile) | 3.399 | — | 0.702 | — |
| JAX (CUDA jit) | 5.129 | — | 0.422 | — |
| Numba (parallel online) | — | 301.830 | — | 1.629 |
| PyTorch (cdist + logsumexp) | — | 142.777 | — | 1.095 |
| PyTorch (torch.compile) | — | 54.880 | — | 1.046 |
| JAX (jit + logsumexp) | — | 74.144 | — | 0.443 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,602.502 | 1,151.571 | 2,754.073 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 621.767 | 209.422 | 831.189 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 857.545 | 0.000 | 857.545 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 797.903 | 0.000 | 797.903 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.321 | 61.463 | 0.293 | 0.243 |
| Parakeet (NumPy vectorized) | 6.627 | 61.231 | 0.508 | 0.359 |
| PyTorch (CUDA eager) | 454.354 | — | 0.467 | — |
| PyTorch (CUDA torch.compile) | 21.071 | — | 1.248 | — |
| JAX (CUDA jit) | 11.123 | — | 0.255 | — |
| Numba (parallel) | — | 363.496 | — | 0.808 |
| PyTorch (vectorized RK4) | — | 4,324.394 | — | 4.404 |
| PyTorch (torch.compile) | — | 72.798 | — | 1.579 |
| JAX (jit + fori_loop) | — | 496.798 | — | 0.506 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 187.813 | 97.346 | 285.159 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 335.167 | 161.190 | 496.357 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 179.843 | 0.000 | 179.843 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 296.017 | 0.000 | 296.017 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.865 | 35.744 | 0.853 | 0.473 |
| Parakeet (par.value_and_grad) | 30.903 | 36.577 | 0.761 | 0.837 |
| Parakeet (closed-form grad) | 27.564 | 35.621 | 0.602 | 0.412 |
| PyTorch (CUDA autograd) | 39.175 | — | 0.109 | — |
| PyTorch (CUDA torch.compile) | 13.272 | — | 3.406 | — |
| JAX (CUDA jit + value_and_grad) | 8.356 | — | 1.054 | — |
| NumPy (vectorized GD) | — | 174.768 | — | 0.165 |
| Numba (parallel) | — | 34.490 | — | 1.059 |
| PyTorch (autograd GD) | — | 86.090 | — | 0.092 |
| PyTorch (torch.compile) | — | 56.552 | — | 1.542 |
| JAX (jit + value_and_grad) | — | 342.964 | — | 0.449 |
| scikit-learn (L-BFGS solver) | — | 90.056 | — | 0.094 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 397.900 | 432.041 | 829.940 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 402.848 | 319.605 | 722.453 | 0 | 0 |
    | Parakeet (closed-form grad) | A100 | 352.738 | 214.586 | 567.324 | 1 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 435.768 | 0.000 | 435.768 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 798.635 | 0.000 | 798.635 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 374.166 | 0.000 | 374.166 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.854 | 6.777 | 0.429 | 0.534 |
| Parakeet (comprehension) | 4.061 | 7.385 | 0.422 | 0.217 |
| JAX (sorted segment sum) | 7.967 | — | 0.226 | — |
| CuPy (CSR SpMV) | 6.621 | — | 9.658 | — |
| PyTorch (CUDA sparse CSR mm) | 3.353 | — | 0.012 | — |
| Parakeet (loop, 1T) | Not run on this backend | 6.699 | — | 0.229 |
| SciPy (scipy.sparse CSR) | — | 52.517 | — | 0.054 |
| Numba (parallel) | — | 4.491 | — | 1.213 |
| PyTorch (sparse CSR mm) | — | 9.289 | — | 0.012 |
| JAX (jit segment_sum) | — | 82.542 | — | 0.144 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 264.217 | 152.316 | 416.533 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 265.909 | 142.580 | 408.489 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 415.424 | 0.000 | 415.424 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 207.530 | 0.000 | 207.530 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 220.187 | 0.000 | 220.187 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.641 | 2.207 | 0.610 | 0.203 |
| JAX (batched anti-diagonals) | 4.771 | 60.324 | 0.136 | 0.135 |
| PyTorch (CUDA anti-diagonals) | 80.232 | — | 0.106 | — |
| PyTorch (CUDA torch.compile) | 10.459 | — | 1.801 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.622 | — | 0.227 |
| Numba (parallel) | — | 6.000 | — | 0.722 |
| NumPy (anti-diagonal batched) | — | 551.290 | — | 0.527 |
| PyTorch (anti-diagonal batched) | — | 120.848 | — | 0.154 |
| PyTorch (torch.compile) | — | 12.722 | — | 2.487 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 319.325 | 285.542 | 604.867 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 199.368 | 0.000 | 199.368 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 171.731 | 0.000 | 171.731 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.186 | 0.659 | 0.775 | 0.255 |
| JAX (jit + lax.scan) | 3.720 | 25.907 | 0.303 | 0.428 |
| PyTorch (CUDA batched vectorized) | 15.432 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.511 | — | 1.302 | — |
| NumPy (batched vectorized) | — | 467.287 | — | 0.486 |
| Numba (parallel) | — | 1.571 | — | 1.062 |
| PyTorch (batched vectorized) | — | 37.675 | — | 0.037 |
| PyTorch (torch.compile) | — | 22.644 | — | 0.821 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 366.175 | 401.954 | 768.129 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 251.825 | 0.000 | 251.825 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.942 | 40.688 | 1.411 | 1.094 |
| Parakeet (comprehension) | 0.931 | 40.665 | 0.277 | 0.158 |
| Parakeet (par.map) | 0.933 | 40.825 | 0.278 | 0.160 |
| PyTorch (eager) | 7.523 | 581.224 | 0.079 | 0.606 |
| PyTorch (torch.compile) | 1.005 | 26.251 | 3.618 | 2.151 |
| JAX (jit) | 1.186 | 46.265 | 0.220 | 0.109 |
| Parakeet (loop, 1T) | Not run on this backend | 40.796 | — | 0.159 |
| NumPy (broadcast) | — | 1,769.696 | — | 1.795 |
| Numba (parallel) | — | 49.178 | — | 0.822 |
| Numba (1T) | — | 906.093 | — | 1.108 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,278.323 | 119.406 | 1,397.729 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 165.526 | 106.421 | 271.947 | 0 | 0 |
    | Parakeet (par.map) | A100 | 168.916 | 105.175 | 274.091 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 922.976 | 0.000 | 922.976 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 123.450 | 0.000 | 123.450 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 125.532 | 0.000 | 125.532 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 124.785 | 0.000 | 124.785 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.246 | 54.301 | 0.247 | 0.056 |
| Parakeet (comprehension) | 1.379 | 54.104 | 0.276 | 0.176 |
| PyTorch (eager) | 344.989 | 14,006.130 | 0.378 | 14.106 |
| PyTorch (torch.compile) | 58.947 | 3,586.716 | 0.729 | 4.378 |
| JAX (jit) | 61.780 | 1,597.374 | 0.162 | 1.617 |
| Parakeet (loop, 1T) | Not run on this backend | 1,714.623 | — | 1.823 |
| NumPy (vectorized) | — | 29,636.598 | — | 28.722 |
| Numba (parallel) | — | 126.870 | — | 0.837 |
| Numba (1T) | — | 1,655.592 | — | 1.820 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 150.816 | 91.917 | 242.733 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 182.183 | 88.680 | 270.863 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 119.389 | 0.000 | 119.389 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 94.859 | 0.000 | 94.859 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.366 | 2.280 | 0.451 | 0.003 |
| Parakeet (NumPy) | 0.381 | 5.505 | 0.424 | 0.163 |
| Parakeet (comprehension) | 0.525 | 5.493 | 0.519 | 0.174 |
| PyTorch (eager) | 18.424 | 2,174.920 | 0.033 | 2.157 |
| PyTorch (torch.compile) | 2.075 | 70.763 | 7.323 | 3.751 |
| JAX (jit) | 2.076 | 4,001.837 | 0.248 | 4.070 |
| Parakeet (loop, 1T) | Not run on this backend | 161.321 | — | 0.373 |
| NumPy (broadcast) | — | 7,463.979 | — | 7.498 |
| Numba (parallel) | — | 15.660 | — | 0.429 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 223.910 | 222.571 | 446.481 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 204.745 | 215.436 | 420.181 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 315.135 | 199.616 | 514.751 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 155.946 | 0.000 | 155.946 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 167.446 | 0.000 | 167.446 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 209.826 | 0.000 | 209.826 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.954 | 6.976 | 0.413 | 0.233 |
| Parakeet (par.parfor) | 2.117 | 6.863 | 0.365 | 0.216 |
| Parakeet (comprehension) | 2.164 | 6.926 | 0.380 | 0.225 |
| PyTorch (eager) | 8.262 | 245.107 | 0.009 | 0.245 |
| PyTorch (torch.compile) | 1.720 | 3.494 | 0.704 | 0.746 |
| JAX (jit) | 8.946 | 313.233 | 0.100 | 0.356 |
| Parakeet (loop, 1T) | Not run on this backend | 62.511 | — | 0.270 |
| NumPy (slicing) | — | 471.245 | — | 0.563 |
| Numba (parallel) | — | 5.217 | — | 0.430 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 208.435 | 198.213 | 406.648 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 198.670 | 160.508 | 359.178 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 207.543 | 166.616 | 374.160 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 222.807 | 0.000 | 222.807 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 207.403 | 0.000 | 207.403 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 216.074 | 0.000 | 216.074 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 202.959 | 0.000 | 202.959 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.165 | 14.611 | 0.366 | 0.007 |
| Parakeet (SciPy lfilter) | 64.081 | 16.265 | 0.449 | 0.154 |
| PyTorch (parallel scan) | 2.104 | 43.505 | 0.081 | 0.037 |
| PyTorch (torch.compile) | 1.493 | 20.239 | 1.612 | 1.487 |
| JAX (associative_scan) | 3.819 | 86.476 | 2.068 | 0.638 |
| Parakeet (1T) | Not run on this backend | 168.468 | — | 0.282 |
| SciPy (lfilter) | — | 220.074 | — | 0.220 |
| Numba (1T) | — | 151.013 | — | 0.264 |
| Numba (parallel) | — | 100.924 | — | 0.989 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 155.247 | 205.307 | 360.554 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 164.365 | 204.928 | 369.293 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 143.250 | 0.000 | 143.250 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 112.996 | 0.000 | 112.996 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.899 | 30.236 | 1.102 | 0.471 |
| Parakeet (comprehension) | 2.893 | 30.076 | 0.933 | 0.467 |
| PyTorch (cdist + scatter) | 4.913 | 183.479 | 0.029 | 0.199 |
| PyTorch (torch.compile) | 2.063 | 129.574 | 1.944 | 1.689 |
| JAX (jit) | 4.940 | 40.951 | 0.618 | 0.092 |
| Parakeet (loop, 1T) | Not run on this backend | 419.132 | — | 0.671 |
| NumPy (matmul + add.at) | — | 679.830 | — | 0.683 |
| Numba (parallel) | — | 47.925 | — | 2.271 |
| scikit-learn (KMeans, 1 iter) | — | 151.938 | — | 0.174 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 482.237 | 610.059 | 1,092.296 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 464.192 | 458.309 | 922.501 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 439.758 | 0.000 | 439.758 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 436.284 | 0.000 | 436.284 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 249.395 | 0.000 | 249.395 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.10/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.607 | 0.440 | 0.553 | 0.279 |
| Parakeet (Biotite sequences to score) | 13.948 | 2.339 | 0.815 | 0.388 |
| CuPy RawKernel (Gotoh affine DP) | 6.297 | — | 0.108 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.891 | — | 0.586 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.757 | — | 0.692 |
| Biopython (C PairwiseAligner) | — | 13.191 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.306 | — | 0.022 |
| parasail (C SIMD) | — | 9.819 | — | 0.010 |
| Numba (parallel) | — | 0.329 | — | 1.114 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 350.806 | 186.843 | 537.649 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 485.298 | 308.724 | 794.022 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 276.840 | 0.000 | 276.840 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 583.757 | 0.000 | 583.757 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 673.321 | 0.000 | 673.321 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 383.816 | 0.000 | 383.816 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.564 | 0.271 | 0.646 | 0.431 |
| Parakeet (list[str] to result) | 2.254 | 0.654 | 0.742 | 0.211 |
| Parakeet (pandas Arrow strings to result) | 2.239 | 0.722 | 0.559 | 0.211 |
| CuPy RawKernel (Myers 64-bit) | 0.259 | — | 0.158 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.657 | — | 0.168 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.707 | — | 0.173 |
| edlib (C++ Myers) | — | 6.250 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.784 | — | 0.005 |
| Numba (parallel) | — | 5.995 | — | 1.534 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 444.671 | 189.328 | 633.998 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 384.928 | 348.497 | 733.425 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 519.840 | 30.780 | 550.619 | 1 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 329.247 | 0.000 | 329.247 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 162.253 | 0.000 | 162.253 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 168.369 | 0.000 | 168.369 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 208.930 | 0.000 | 208.930 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 208.776 | 0.000 | 208.776 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.218 | 1.119 | 1.103 | 0.917 |
| PyTorch (float32) | 0.886 | 6.580 | 0.135 | 0.006 |
| PyTorch (torch.compile float32) | 0.833 | 3.027 | 3.096 | 2.025 |
| JAX (jit float32) | 0.372 | 12.760 | 1.530 | 0.072 |
| Parakeet (tiled, 1T) | Not run on this backend | 13.091 | — | 0.338 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.956 | — | 0.143 |
| RDKit (C++ BulkTanimoto) | — | 286.288 | — | 0.290 |
| Numba (parallel) | — | 0.871 | — | 0.674 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 384.029 | 712.283 | 1,096.312 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 914.340 | 0.000 | 914.340 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 323.238 | 0.000 | 323.238 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 116.900 | 0.000 | 116.900 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.612 | 0.427 | 5.012 | 2.346 |
| Parakeet (comprehension) | 0.651 | 0.460 | 5.083 | 2.258 |
| Parakeet (Biotite atoms to result) | 2.334 | 1.215 | 5.396 | 2.377 |
| PyTorch (batched SVD) | 2.417 | 7.507 | 0.888 | 0.009 |
| JAX (jit batched SVD) | 1.437 | 3.253 | 0.847 | 0.131 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.946 | — | 1.664 |
| NumPy (batched SVD) | — | 24.615 | — | 0.027 |
| Biotite (batched f32) | — | 23.146 | — | 0.024 |
| Numba (parallel) | — | 12.019 | — | 3.270 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,731.216 | 3,260.770 | 4,991.987 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,791.031 | 3,272.462 | 5,063.493 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,161.234 | 3,207.089 | 5,368.323 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,344.484 | 0.000 | 2,344.484 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,255.531 | 0.000 | 2,255.531 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,649.227 | 0.000 | 1,649.227 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,371.815 | 0.000 | 2,371.815 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.446 | 3.738 | 0.452 | 0.217 |
| PyTorch (scatter_add) | 0.289 | 18.033 | 0.006 | 0.016 |
| JAX (jit scatter) | 0.438 | 25.319 | 0.065 | 0.061 |
| Parakeet (scatter, 1T) | Not run on this backend | 36.900 | — | 0.174 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.262 | — | 0.157 |
| NumPy (6× bincount) | — | 43.003 | — | 0.049 |
| Numba (1T) | — | 18.114 | — | 0.214 |
| Numba (parallel) | — | 11.616 | — | 1.741 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 240.765 | 205.856 | 446.621 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 208.814 | 0.000 | 208.814 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 133.116 | 0.000 | 133.116 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 129.681 | 0.000 | 129.681 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.136 | 0.573 | 0.537 | 0.274 |
| Parakeet (par.parfor) | 0.139 | 0.414 | 0.395 | 0.207 |
| Parakeet (NumPy) | 0.316 | 0.941 | 1.707 | 0.852 |
| Parakeet (Biotite atoms to result) | 2.808 | 1.464 | 2.336 | 1.184 |
| PyTorch (vectorized) | 0.487 | 221.999 | 0.007 | 0.163 |
| PyTorch (torch.compile) | 0.124 | 17.996 | 1.935 | 1.599 |
| JAX (jit) | 0.267 | 1.897 | 0.439 | 0.553 |
| Parakeet (loop, 1T) | Not run on this backend | 11.136 | — | 0.207 |
| NumPy (broadcast) | — | 34.843 | — | 0.044 |
| Biotite (dihedral) | — | 36.686 | — | 0.038 |
| Numba (parallel) | — | 0.355 | — | 0.774 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 367.252 | 163.048 | 530.300 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 258.039 | 130.844 | 388.883 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,151.412 | 541.159 | 1,692.572 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,597.774 | 719.849 | 2,317.623 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 205.108 | 0.000 | 205.108 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 271.756 | 0.000 | 271.756 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 848.211 | 0.000 | 848.211 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 194.072 | 0.000 | 194.072 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,179.932 | 0.000 | 1,179.932 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.976 | 0.966 | 0.594 | 0.224 |
| Parakeet (filter_pairs) | 1.906 | 1.738 | 0.615 | 0.208 |
| Parakeet (Biotite atoms to result) | 4.079 | 2.096 | 0.515 | 0.270 |
| PyTorch (cdist + nonzero) | 1.085 | 71.953 | 0.045 | 0.082 |
| JAX (jit pairwise + nonzero) | 6.769 | 196.899 | 1.253 | 0.527 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.582 | — | 0.971 |
| Parakeet (loop, 1T) | Not run on this backend | 18.421 | — | 0.205 |
| SciPy (cKDTree.query_pairs) | — | 5.347 | — | 0.006 |
| Biotite (CellList) | — | 6.489 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.165 | — | 0.996 |
| SciPy (cdist full matrix) | — | 105.342 | — | 0.107 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 271.518 | 316.073 | 587.591 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 322.981 | 285.787 | 608.768 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 314.848 | 189.963 | 504.811 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 968.766 | 0.000 | 968.766 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 221.778 | 0.000 | 221.778 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 205.464 | 0.000 | 205.464 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 185.701 | 0.000 | 185.701 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 264.494 | 0.000 | 264.494 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 14.067 | 3.503 | 0.905 | 0.566 |
| Parakeet (FASTQ text pairs to result) | 20.727 | 7.861 | 0.763 | 0.565 |
| CuPy RawKernel (rolling 21-mer) | 0.677 | — | 1.202 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 4.575 | — | 0.637 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 36.957 | — | 0.566 |
| Numba (parallel rolling) | — | 89.839 | — | 2.722 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 504.785 | 378.005 | 882.789 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 516.402 | 217.171 | 733.573 | 2 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 558.263 | 0.000 | 558.263 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 630.057 | 0.000 | 630.057 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 511.073 | 0.000 | 511.073 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 553.868 | 0.000 | 553.868 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.427 | 0.525 | 1.135 | 0.485 |
| Parakeet (list[str] to result) | 8.369 | 1.447 | 0.374 | 0.184 |
| CuPy RawKernel (unitig scoring) | 3.298 | — | 0.223 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.844 | — | 0.414 |
| Numba (same unitig scoring, parallel) | — | 0.432 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 666.673 | 447.286 | 1,113.959 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 183.410 | 178.833 | 362.243 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 480.764 | 0.000 | 480.764 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 399.550 | 0.000 | 399.550 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 180.145 | 0.000 | 180.145 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 10.801 | 5.004 | 1.572 | 0.837 |
| Parakeet (list[str] to abundance) | 28.751 | 16.643 | 1.266 | 0.922 |
| CuPy RawKernel (rolling EC + EM) | 5.077 | — | 1.153 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 53.643 | — | 0.581 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 72.691 | — | 0.757 |
| Numba (parallel EC + EM) | — | 9.182 | — | 3.773 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 883.000 | 664.657 | 1,547.657 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 854.429 | 359.581 | 1,214.009 | 7 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 828.407 | 0.000 | 828.407 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 520.499 | 0.000 | 520.499 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 676.490 | 0.000 | 676.490 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 898.264 | 0.000 | 898.264 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.204 | 1.395 | 2.801 | 1.040 |
| CuPy RawKernel (partition + assemble + translate) | 8.736 | — | 0.423 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.446 | — | 1.438 |
| Parakeet (1T) | Not run on this backend | 22.068 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.929 | — | 9.620 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,892.942 | — | 1.897 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,723.633 | 669.237 | 2,392.870 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,324.060 | 0.000 | 1,324.060 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,032.928 | 0.000 | 1,032.928 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 0.709 | 2.331 | 0.957 | 0.523 |
| Parakeet (pandas, dense keys) | 0.773 | 2.948 | 0.761 | 0.496 |
| Parakeet (SeriesGroupBy .agg) | 0.757 | 2.908 | 0.388 | 0.386 |
| Parakeet (pandas, dynamic keys) | 2.595 | 5.069 | 1.847 | 0.737 |
| Parakeet (direct pd.DataFrame) | 21.970 | 5.695 | 1.042 | 0.694 |
| cuDF (GPU) | 9.786 | — | 0.120 | — |
| pandas (eager) | — | 141.993 | — | 0.149 |
| Polars | — | 18.829 | — | 0.040 |
| DuckDB | — | 6.209 | — | 0.010 |
| Numba (parallel) | — | 18.986 | — | 1.797 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 520.897 | 420.712 | 941.609 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 380.082 | 373.035 | 753.117 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 379.839 | 1.073 | 380.912 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 697.273 | 1,133.240 | 1,830.513 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 705.266 | 300.347 | 1,005.613 | 14 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 415.134 | 0.000 | 415.134 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 489.581 | 0.000 | 489.581 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 379.268 | 0.000 | 379.268 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 727.726 | 0.000 | 727.726 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 684.232 | 0.000 | 684.232 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.733 | 7.755 | 2.329 | 1.827 |
| Parakeet (direct pd.DataFrame) | 30.281 | 8.333 | 1.359 | 1.157 |
| cuDF (GPU) | 7.770 | — | 0.016 | — |
| pandas (eager) | — | 197.059 | — | 0.202 |
| Polars | — | 22.102 | — | 0.028 |
| DuckDB | — | 5.942 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,135.702 | 1,164.171 | 2,299.872 | 6 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 903.559 | 399.844 | 1,303.404 | 21 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,809.967 | 0.000 | 1,809.967 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,141.292 | 0.000 | 1,141.292 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 33.821 | 5.177 | 1.378 | 0.735 |
| Parakeet (direct pd.DataFrame) | 50.911 | 7.160 | 1.033 | 0.733 |
| cuDF (GPU) | 17.528 | — | 0.053 | — |
| pandas (eager) | — | 58.792 | — | 0.068 |
| Polars | — | 19.778 | — | 0.045 |
| DuckDB | — | 6.231 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 824.356 | 447.907 | 1,272.262 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 819.494 | 92.773 | 912.267 | 22 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 720.461 | 0.000 | 720.461 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 716.300 | 0.000 | 716.300 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.507 | 9.596 | 0.308 | 0.177 |
| Parakeet (direct pd.DataFrame) | 22.173 | 10.207 | 0.258 | 0.176 |
| pandas (eager) | — | 40.464 | — | 0.049 |
| Polars | — | 20.114 | — | 0.029 |
| DuckDB | — | 33.476 | — | 0.064 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 207.383 | 93.474 | 300.856 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 209.124 | 0.354 | 209.478 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 163.864 | 0.000 | 163.864 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 161.118 | 0.000 | 161.118 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.839 | 3.577 | 1.220 | 0.508 |
| Parakeet (direct pd.Series) | 35.067 | 3.821 | 0.649 | 0.500 |
| cuDF (GPU) | 10.072 | — | 0.074 | — |
| pandas (eager) | — | 203.032 | — | 0.203 |
| Polars | — | 96.271 | — | 0.135 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 447.680 | 763.781 | 1,211.462 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 451.686 | 87.643 | 539.329 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 499.349 | 0.000 | 499.349 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 492.534 | 0.000 | 492.534 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.014 | 10.893 | 1.187 | 0.425 |
| Parakeet (direct pd.Series) | 43.848 | 11.128 | 0.623 | 0.422 |
| cuDF (GPU) | 18.237 | — | 4.395 | — |
| pandas (eager) | — | 338.978 | — | 0.338 |
| Polars | — | 67.583 | — | 0.078 |
| Numba (1T) | — | 77.307 | — | 0.272 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 335.972 | 836.387 | 1,172.359 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 335.908 | 143.108 | 479.017 | 1 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 407.218 | 0.000 | 407.218 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 404.348 | 0.000 | 404.348 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.409 | 1.398 | 0.375 | 0.206 |
| Parakeet (direct pd.Series Arrow) | 10.974 | 1.607 | 0.263 | 0.211 |
| cuDF (GPU) | 2.434 | — | 0.014 | — |
| pandas (eager, object str) | — | 87.029 | — | 0.092 |
| pandas (eager, pyarrow str) | — | 89.947 | — | 0.099 |
| Polars | — | 101.576 | — | 0.113 |
| PyArrow (compute) | — | 83.214 | — | 0.086 |
| DuckDB | — | 79.428 | — | 0.080 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 235.373 | 133.881 | 369.254 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 245.180 | 0.424 | 245.605 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 202.076 | 0.000 | 202.076 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 206.651 | 0.000 | 206.651 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 41.981 | 26.607 | 1.134 | 0.636 |
| Parakeet (direct pd.Series Float64) | 59.663 | 29.934 | 0.817 | 0.796 |
| cuDF (GPU) | 8.520 | — | 0.020 | — |
| pandas (eager) | — | 294.025 | — | 0.299 |
| Polars | — | 63.663 | — | 0.082 |
| DuckDB | — | 107.107 | — | 0.155 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 610.051 | 457.476 | 1,067.528 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 609.178 | 107.125 | 716.302 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 603.254 | 0.000 | 603.254 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 758.744 | 0.000 | 758.744 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.595 | 7.523 | 0.408 | 0.225 |
| Parakeet (direct pd.DataFrame) | 18.746 | 8.085 | 0.265 | 0.219 |
| cuDF (GPU) | 12.075 | — | 0.609 | — |
| pandas (eager) | — | 218.409 | — | 0.226 |
| Polars | — | 270.006 | — | 0.279 |
| DuckDB | — | 9.337 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 235.465 | 166.788 | 402.253 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 238.783 | 0.504 | 239.286 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 213.327 | 0.000 | 213.327 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 209.184 | 0.000 | 209.184 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.217 | 0.636 | 0.253 | 0.137 |
| PyTorch (eager) | 0.754 | 26.182 | 0.047 | 0.049 |
| PyTorch (torch.compile) | 0.140 | 8.981 | 3.438 | 2.294 |
| JAX (jit) | 0.222 | 1.770 | 0.276 | 0.037 |
| Python class + NumPy (eager) | — | 78.596 | — | 0.082 |
| Numba (parallel) | — | 5.992 | — | 0.369 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 149.669 | 99.370 | 249.039 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 133.816 | 0.000 | 133.816 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.375 | 2.085 | 0.216 | 0.109 |
| Parakeet (Alphabet LUT) | 0.410 | 0.997 | 0.225 | 0.142 |
| Parakeet (loop) | 0.189 | 0.422 | 0.220 | 0.148 |
| PyTorch (eager) | 0.985 | 43.475 | 0.059 | 0.044 |
| PyTorch (torch.compile) | 0.185 | 8.959 | 0.420 | 0.735 |
| JAX (jit) | 0.168 | 47.854 | 0.167 | 0.061 |
| NumPy (broadcast) | — | 54.316 | — | 0.054 |
| Numba (parallel) | — | 0.183 | — | 0.349 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 124.058 | 89.230 | 213.289 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 140.397 | 81.146 | 221.543 | 0 | 0 |
    | Parakeet (loop) | A100 | 122.829 | 93.862 | 216.691 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 104.258 | 0.000 | 104.258 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 139.551 | 0.000 | 139.551 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 146.352 | 0.000 | 146.352 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.046 | 3.241 | 1.926 | 1.135 |
| Parakeet (native pandas inputs) | 6.386 | 3.446 | 0.008 | 0.004 |
| cuDF (GPU) | 22.738 | — | 0.027 | — |
| pandas (eager) | — | 3.072 | — | 0.004 |
| Polars | — | 6.618 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,066.641 | 825.531 | 1,892.172 | 9 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,128.943 | 0.000 | 1,128.943 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.138 | 0.344 | 0.277 | 0.157 |
| Parakeet (native pandas inputs) | 9.136 | 0.513 | 0.011 | 0.001 |
| cuDF (GPU) | 26.604 | — | 0.027 | — |
| pandas (eager) | — | 8.940 | — | 0.012 |
| Polars | — | 1.189 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 205.103 | 60.104 | 265.207 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 155.011 | 0.000 | 155.011 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.410 | 1.988 | 0.472 | 0.161 |
| Parakeet (native pandas input) | 22.482 | 2.591 | 0.033 | 0.003 |
| cuDF (GPU) | 4.243 | — | 0.006 | — |
| pandas (eager) | — | 58.441 | — | 0.088 |
| Polars | — | 3.260 | — | 0.006 |
| DuckDB | — | 11.425 | — | 0.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 217.270 | 248.550 | 465.820 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 155.371 | 0.000 | 155.371 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.583 | 0.385 | 0.576 | 0.412 |
| Parakeet (native categorical input) | 5.315 | 0.623 | 0.021 | 0.001 |
| cuDF (GPU) | 5.401 | — | 0.009 | — |
| pandas (eager) | — | 33.008 | — | 0.038 |
| Polars | — | 0.745 | — | 0.002 |
| DuckDB | — | 18.532 | — | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 415.580 | 139.150 | 554.730 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 408.616 | 0.000 | 408.616 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.216 | 0.511 |
| Parakeet (comprehension) | 0.199 | 0.293 |
| Parakeet (par.* combinators) | 0.193 | 0.298 |
| Parakeet (par.map) | 0.205 | 0.293 |
| Parakeet (for loop) | 0.181 | 0.298 |
| Numba (parallel) | 0.049 | 0.728 |
| Faiss (IndexFlatL2) | 0.049 | 0.001 |
| SciPy (cKDTree) | 2.108 | 0.003 |
| scikit-learn (brute) | 2.786 | 0.011 |
| PyKeOps | 0.068 | 5.351 |
| NumPy | 7.069 | 0.009 |
| PyTorch (cdist) | 62.037 | 0.049 |
| torch.compile | 0.079 | 3.048 |
| PyTorch (blocked GEMM) | 56.000 | 0.049 |
| torch.compile (blocked GEMM) | 0.214 | 0.120 |
| JAX jit (blocked GEMM) | 0.360 | 0.072 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 408.915 | 0.000 | 408.915 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 290.860 | 0.000 | 290.860 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 296.692 | 0.000 | 296.692 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 291.713 | 0.000 | 291.713 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 296.534 | 0.000 | 296.534 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.904 | 0.712 |
| Parakeet (par.nn helpers) | 0.910 | 0.631 |
| Parakeet (comprehension) | 0.874 | 0.737 |
| Parakeet (par.* combinators) | 0.876 | 0.700 |
| Parakeet (for loop) | 0.447 | 0.209 |
| Numba (parallel) | 5.992 | 1.172 |
| PyKeOps | 5.997 | 5.395 |
| SciPy (cdist) | 1.265 | 0.003 |
| NumPy | 7.725 | 0.008 |
| PyTorch (cdist) | 75.996 | 0.089 |
| torch.compile | 0.101 | 0.974 |
| PyTorch (blocked GEMM) | 65.045 | 0.065 |
| torch.compile (blocked GEMM) | 0.130 | 0.132 |
| JAX jit (blocked GEMM) | 0.640 | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 708.996 | 0.000 | 708.996 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 628.804 | 0.000 | 628.804 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 734.330 | 0.000 | 734.330 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 696.676 | 0.000 | 696.676 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 207.010 | 0.000 | 207.010 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.974 | 0.033 |
| Parakeet (comprehension) | 0.960 | 0.002 |
| Parakeet (par.* combinators) | 0.895 | 0.002 |
| Parakeet (par.map) | 0.937 | 0.001 |
| Parakeet (for loop) | 0.873 | 0.002 |
| Numba (parallel) | 3.499 | 0.003 |
| Faiss (IndexFlatL2) | 0.688 | 0.004 |
| SciPy (cKDTree) | 10.212 | 0.009 |
| scikit-learn (brute) | 108.966 | 0.103 |
| PyKeOps | 2.437 | 5.350 |
| NumPy | 307.872 | 0.313 |
| PyTorch (cdist) | 83.444 | 0.079 |
| torch.compile | 0.461 | 0.853 |
| PyTorch (blocked GEMM) | 275.687 | 0.271 |
| torch.compile (blocked GEMM) | 0.926 | 0.829 |
| JAX jit (blocked GEMM) | 2.957 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.226 | 0.000 | 30.226 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.126 | 0.004 |
| Parakeet (par.nn helpers) | 3.049 | 0.004 |
| Parakeet (comprehension) | 2.974 | 0.004 |
| Parakeet (par.* combinators) | 3.371 | 0.004 |
| Parakeet (for loop) | 3.671 | 0.004 |
| Numba (parallel) | 14.020 | 0.010 |
| PyKeOps | 12.985 | 5.425 |
| SciPy (cdist) | 71.313 | 0.072 |
| NumPy | 327.639 | 0.327 |
| PyTorch (cdist) | 96.032 | 0.150 |
| torch.compile | 3.450 | 1.013 |
| PyTorch (blocked GEMM) | 323.268 | 0.347 |
| torch.compile (blocked GEMM) | 1.178 | 1.054 |
| JAX jit (blocked GEMM) | 4.090 | 0.065 |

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
| Parakeet (NumPy broadcast) | 0.851 | 0.598 |
| Parakeet (par.nn helpers) | 0.915 | 0.912 |
| Parakeet (par.* combinators) | 0.996 | 0.750 |
| Numba (parallel) | 1.951 | 0.950 |
| NumPy | 5.468 | 0.010 |
| PyTorch SDPA | 135.568 | 0.389 |
| torch.compile | 170.955 | 0.248 |
| JAX jit (causal SDPA) | 1.053 | 0.071 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 595.038 | 0.000 | 595.038 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 909.299 | 0.000 | 909.299 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 747.052 | 0.000 | 747.052 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.484 | 0.406 |
| Parakeet (par.nn helpers) | 1.473 | 0.403 |
| Parakeet (par.* combinators) | 1.487 | 0.518 |
| Numba (parallel) | 39.039 | 0.592 |
| NumPy | 2.128 | 0.017 |
| PyTorch (cross_entropy) | 11.996 | 0.027 |
| torch.compile | 20.998 | 1.053 |
| JAX jit (blocked logsumexp) | 1.747 | 0.077 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 403.098 | 0.000 | 403.098 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 399.693 | 0.000 | 399.693 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 514.986 | 0.000 | 514.986 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.161 | 0.258 |
| Parakeet (comprehension) | 0.150 | 0.243 |
| Parakeet (NumPy broadcast) | 0.148 | 0.250 |
| Parakeet (for loop) | 0.157 | 0.243 |
| Numba (parallel) | 17.997 | 1.324 |
| Numba (serial) | 0.278 | 0.303 |
| NumPy | 0.746 | 0.001 |
| PyTorch (scatter_add) | 0.631 | 0.001 |
| torch.compile | 0.640 | 0.892 |
| JAX jit (segment sum) | 0.451 | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 255.675 | 0.000 | 255.675 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 241.045 | 0.000 | 241.045 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 248.540 | 0.000 | 248.540 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 241.444 | 0.000 | 241.444 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.10 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`40c28b4eb973`](https://github.com/iskandr/parakeet/commit/40c28b4eb97350ab01661dc45c6ac7e4656f9683).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.10/benchmarks)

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
| Parakeet (planned) | 0.163 | 0.602 | 0.875 | 0.890 |
| Parakeet (source order) | 0.168 | 0.603 | 0.355 | 0.128 |
| JAX jit (factored) | 0.244 | 1.505 | 0.174 | 0.050 |
| PyTorch (factored) | 0.103 | 0.220 | 0.069 | 0.002 |
| PyTorch (torch.compile) | 0.108 | 0.230 | 2.989 | 2.096 |
| Numba (factored) | — | 0.202 | — | 1.000 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 547.804 | 312.821 | 860.625 | 0 | 0 |
    | Parakeet (source order) | A100 | 348.452 | 0.496 | 348.947 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 775.264 | 0.000 | 775.264 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 125.013 | 0.000 | 125.013 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.109 | 0.078 | 0.644 | 0.275 |
| Parakeet (source order) | 3.440 | 0.160 | 0.507 | 0.116 |
| JAX jit (factored) | 0.116 | 0.194 | 0.166 | 0.035 |
| PyTorch (factored) | 0.068 | 0.057 | 0.029 | 0.001 |
| PyTorch (torch.compile) | 0.068 | 0.092 | 0.529 | 0.832 |
| Numba (parallel) | — | 0.032 | — | 0.594 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 291.455 | 347.361 | 638.817 | 0 | 0 |
    | Parakeet (source order) | A100 | 224.443 | 275.153 | 499.595 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 273.088 | 0.000 | 273.088 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 113.603 | 0.000 | 113.603 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.110 | 0.214 | 1.607 | 1.573 |
| Parakeet (source order) | 5.691 | 2.319 | 0.558 | 0.135 |
| JAX jit (factored) | 0.108 | 0.564 | 0.134 | 0.039 |
| PyTorch (factored) | 0.066 | 0.063 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.069 | 0.032 | 0.406 | 0.683 |
| Numba (parallel) | — | 0.022 | — | 0.789 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,255.850 | 346.396 | 1,602.246 | 0 | 0 |
    | Parakeet (source order) | A100 | 232.220 | 316.148 | 548.368 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,571.296 | 0.000 | 1,571.296 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 131.471 | 0.000 | 131.471 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.564 | 7.331 | 1.323 | 0.390 |
| Parakeet (separate projections) | 1.564 | 6.947 | 1.860 | 0.133 |
| JAX jit (factored) | 1.606 | 20.280 | 6.978 | 0.085 |
| PyTorch (factored) | 1.293 | 11.825 | 0.004 | 0.009 |
| PyTorch (torch.compile) | 1.341 | 12.013 | 0.660 | 0.721 |
| Numba (factored) | — | 11.543 | — | 0.453 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 380.394 | 803.360 | 1,183.754 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 429.462 | 1,417.432 | 1,846.895 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 379.539 | 0.000 | 379.539 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 123.166 | 0.000 | 123.166 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.198 | Not run on this backend | 0.354 | — |
| Parakeet (NVRTC) | 0.207 | Not run on this backend | 0.116 | — |
| JAX jit | 0.262 | 0.468 | 0.149 | 0.014 |
| PyTorch (eager) | 0.291 | 6.310 | 0.013 | 0.006 |
| PyTorch (torch.compile) | 0.106 | 0.531 | 0.556 | 0.753 |
| Parakeet (CPU) | Not run on this backend | 0.434 | — | 0.259 |
| Numba (parallel) | — | 3.459 | — | 0.596 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 196.343 | 155.069 | 351.411 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.852 | 97.379 | 113.231 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 256.907 | 0.000 | 256.907 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.989 | 18.124 | 1.073 | 0.695 |
| JAX jit (sorted segment reductions) | 1.228 | 33.268 | 0.398 | 0.261 |
| PyTorch (scatter_reduce + autograd) | 1.667 | 36.361 | 0.138 | 0.046 |
| Numba (parallel) | — | 7.017 | — | 1.531 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 645.071 | 412.104 | 1,057.175 | 0 | 0 |
    | Parakeet | 32-core CPU | 526.528 | 0.000 | 526.528 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.400 | 4.086 | 0.391 | 0.005 |
| JAX jit (rolling hyperplane JVP) | 4.938 | 34.648 | 0.162 | 0.127 |
| PyTorch (rolling hyperplane JVP) | 241.947 | 179.660 | 0.244 | 0.181 |
| Numba (parallel wavefront JVP) | — | 6.990 | — | 0.007 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 218.342 | 159.856 | 378.198 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.088 | 2.827 | 0.587 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.801 | 10.796 | 0.173 | 0.116 |
| PyTorch (rolling hyperplanes) | 123.085 | 88.918 | 0.222 | 0.094 |
| Numba (parallel wavefront) | — | 3.467 | — | 0.975 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 369.106 | 201.233 | 570.339 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 6.998 | 0.245 | 0.626 | 0.429 |
| Parakeet (Arrow input) | 20.533 | 6.493 | 0.466 | 0.275 |
| cuDF (GPU Categorical) | 4.116 | — | 0.037 | — |
| pandas Categorical | — | 1.056 | — | 0.002 |
| PyArrow (compute) | — | 372.318 | — | 0.386 |
| Polars (Categorical) | — | 5.404 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 464.849 | 126.720 | 591.569 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 306.769 | 124.349 | 431.118 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 326.472 | 0.000 | 326.472 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 261.717 | 0.000 | 261.717 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.133 | 0.439 | 0.209 | 0.105 |
| JAX jit (static dictionary) | 0.197 | 0.450 | 0.079 | 0.043 |
| PyTorch (static dictionary) | 0.085 | 2.685 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.079 | 5.029 | 2.887 | 2.113 |
| Numba (parallel) | — | 0.081 | — | 0.496 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 136.615 | 69.218 | 205.833 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 102.228 | 0.000 | 102.228 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.354 | 3.542 | 0.427 | 0.320 |
| JAX jit (packed gather) | 0.370 | 6.378 | 0.103 | 0.061 |
| PyTorch (packed gather) | 1.629 | 91.825 | 0.089 | 0.089 |
| PyTorch (torch.compile) | 0.276 | 2.430 | 3.146 | 2.029 |
| Numba (parallel) | — | 1.977 | — | 0.683 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 349.328 | 65.553 | 414.881 | 0 | 0 |
    | Parakeet | 32-core CPU | 211.958 | 0.000 | 211.958 | 0 | 0 |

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
| Parakeet | 0.315 | 1.999 | 2.538 | 0.746 |
| PyTorch matmul | 0.056 | 3,138.855 | 0.157 | 3.152 |
| torch.compile | 0.128 | 3,040.184 | 0.133 | 3.265 |
| JAX (jit) | 0.149 | 1.485 | 1.292 | 0.028 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 597.732 | 1,749.355 | 2,347.087 | 0 | 0 |
    | Parakeet | 32-core CPU | 741.370 | 0.000 | 741.370 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.331 | 0.730 | 2.381 | 0.563 |
| PyTorch matmul | 0.094 | 112.667 | 0.001 | 0.112 |
| torch.compile | 0.110 | 110.598 | 0.161 | 0.222 |
| JAX (jit) | 0.116 | 0.611 | 1.201 | 0.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 619.356 | 1,745.699 | 2,365.055 | 0 | 0 |
    | Parakeet | 32-core CPU | 559.607 | 0.000 | 559.607 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.322 | 2.656 | 2.456 | 0.214 |
| PyTorch matmul | 0.050 | 2.703 | 0.131 | 0.010 |
| torch.compile | 0.102 | 2.846 | 0.123 | 0.088 |
| JAX (jit) | 0.145 | 1.029 | 1.346 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 313.087 | 1,995.128 | 2,308.215 | 0 | 0 |
    | Parakeet | 32-core CPU | 210.319 | 0.000 | 210.319 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.335 | 0.559 | 2.341 | 0.405 |
| PyTorch matmul | 0.092 | 0.311 | 0.001 | 0.002 |
| torch.compile | 0.106 | 0.373 | 0.151 | 0.107 |
| JAX (jit) | 0.116 | 0.362 | 1.244 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 340.657 | 1,990.844 | 2,331.501 | 0 | 0 |
    | Parakeet | 32-core CPU | 402.617 | 0.000 | 402.617 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.844 | 3.524 | 0.003 | 0.372 |
| PyTorch eager | 0.505 | 5.228 | 0.001 | 0.005 |
| torch.compile | 0.452 | 1.435 | 1.361 | 1.585 |
| JAX (jit value_and_grad) | 0.228 | 1.960 | 0.203 | 0.068 |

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
| Parakeet (native module) | 6.900 | 15.989 | 10.590 | 5.093 |
| PyTorch eager | 6.849 | 8.520 | 0.008 | 0.009 |
| torch.compile | 2.899 | 3.499 | 5.372 | 3.533 |
| JAX (jit value_and_grad) | 1.199 | 15.183 | 60.729 | 0.622 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 2,330.460 | 2,330.460 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.505 | 2.196 | 2.314 | 0.725 |
| PyTorch eager | 0.250 | 0.660 | 0.082 | 0.004 |
| torch.compile | 0.276 | 0.855 | 4.046 | 2.891 |
| JAX (jit) | 0.382 | 0.763 | 8.559 | 0.034 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,591.551 | 622.268 | 2,213.819 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 618.527 | 0.000 | 618.527 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.668 | 6.008 | 0.826 | 0.605 |
| Parakeet (resident arrays) | 0.282 | 5.612 | 0.256 | 0.357 |
| xarray with CuPy | 0.769 | — | 0.297 | — |
| JAX (jit) | 0.192 | 33.325 | 0.434 | 0.082 |
| PyTorch (eager) | 0.481 | 12.992 | 0.042 | 0.017 |
| PyTorch (torch.compile) | 0.151 | 0.940 | 3.867 | 2.271 |
| xarray with NumPy | — | 68.503 | — | 0.071 |
| Numba (parallel) | — | 4.036 | — | 0.894 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 465.567 | 331.031 | 796.598 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 252.018 | 0.419 | 252.437 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 486.855 | 0.000 | 486.855 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 350.133 | 0.000 | 350.133 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.857 | 2.040 | 0.912 | 0.569 |
| Parakeet (resident arrays) | 0.184 | 0.149 | 0.337 | 0.206 |
| xarray with CuPy | 1.379 | — | 0.160 | — |
| JAX (jit) | 0.100 | 1.229 | 0.278 | 0.038 |
| PyTorch (eager) | 0.147 | 0.668 | 0.076 | 0.002 |
| PyTorch (torch.compile) | 0.058 | 0.853 | 1.211 | 0.810 |
| xarray with NumPy | — | 28.227 | — | 0.042 |
| Numba (parallel) | — | 0.022 | — | 0.571 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 392.144 | 509.954 | 902.098 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 186.129 | 146.964 | 333.093 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 562.729 | 0.000 | 562.729 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 204.655 | 0.000 | 204.655 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.459 | 0.548 | 0.449 | 0.269 |
| CuPy sparse | 1.114 | — | 0.902 | — |
| PyTorch (sparse CSR) | 0.326 | 0.450 | 0.080 | 0.004 |
| JAX (jit segment_sum) | 1.044 | 28.560 | 0.138 | 0.089 |
| SciPy sparse | — | 43.704 | — | 0.045 |
| Numba (parallel) | — | 0.324 | — | 1.091 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 293.283 | 148.437 | 441.720 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 266.212 | 0.000 | 266.212 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.593 | 1.460 | 0.611 | 0.331 |
| CuPy | 2.217 | — | 1.826 | — |
| Parakeet (Arrow batch to result) | 6.574 | 4.497 | 0.010 | 0.005 |
| PyTorch (eager) | 1.133 | 2.083 | 0.116 | 0.005 |
| JAX (jit) | 0.252 | 2.151 | 0.389 | 0.156 |
| NumPy | — | 4.422 | — | 0.008 |
| Numba (parallel) | — | 3.100 | — | 1.365 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 337.363 | 264.481 | 601.843 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 324.848 | 0.000 | 324.848 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.219 | 3.551 | 4.680 | 1.002 |
| CuPy | 1.922 | — | 0.927 | — |
| PyTorch (unique + bincount) | 2.335 | 4.068 | 0.141 | 0.008 |
| JAX (jit sort + segment_sum) | 1.592 | 8.066 | 0.142 | 0.086 |
| NumPy | — | 35.339 | — | 0.039 |
| Numba (parallel) | — | 0.237 | — | 2.097 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 774.193 | 571.691 | 1,345.884 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 892.504 | 0.000 | 892.504 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.292 | 1.209 | 2.214 | 1.040 |
| CuPy | 1.060 | — | 1.736 | — |
| PyTorch (eager) | 0.682 | 17.735 | 0.185 | 0.106 |
| JAX (jit) | 9.024 | 14.428 | 1.744 | 0.625 |
| NumPy | — | 62.571 | — | 0.061 |
| Numba (parallel) | — | 0.359 | — | 1.633 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,138.105 | 1,053.809 | 2,191.914 | 0 | 0 |
    | Parakeet | 32-core CPU | 936.353 | 0.000 | 936.353 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.369 | 1.050 | 0.940 | 0.687 |
| CuPy | 0.552 | — | 1.064 | — |
| PyTorch (autograd) | 1.064 | 1.011 | 0.109 | 0.004 |
| JAX (jit value_and_grad) | 0.222 | 0.478 | 0.229 | 0.070 |
| NumPy | — | 2.941 | — | 0.003 |
| Numba (parallel) | — | 0.047 | — | 1.329 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 465.812 | 466.569 | 932.380 | 0 | 0 |
    | Parakeet | 32-core CPU | 682.770 | 0.000 | 682.770 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.216 | 0.563 | 1.572 | 0.486 |
| CuPy | 0.330 | — | 0.335 | — |
| PyTorch (eager) | 0.234 | 0.518 | 0.013 | 0.001 |
| PyTorch (torch.compile) | 0.074 | 11.996 | 4.003 | 2.273 |
| JAX (jit) | 0.194 | 0.408 | 0.092 | 0.047 |
| NumPy | — | 1.902 | — | 0.002 |
| Numba (parallel) | — | 0.035 | — | 0.627 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,404.588 | 161.331 | 1,565.919 | 2 | 0 |
    | Parakeet | 32-core CPU | 484.051 | 0.000 | 484.051 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.397 | 1.583 | 1.011 | 0.731 |
| CuPy | 0.972 | — | 0.002 | — |
| PyTorch (autograd) | 1.318 | 1.660 | 0.002 | 0.120 |
| JAX (jit value_and_grad) | 0.185 | 0.980 | 0.153 | 0.079 |
| NumPy | — | 5.506 | — | 0.006 |
| Numba (parallel) | — | 0.068 | — | 1.115 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 623.061 | 380.175 | 1,003.236 | 5 | 0 |
    | Parakeet | 32-core CPU | 727.353 | 0.000 | 727.353 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.213 | 0.343 | 1.150 | 0.226 |
| CuPy | 0.130 | — | 0.354 | — |
| PyTorch (eager) | 0.103 | 0.215 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.106 | 0.068 | 0.712 | 0.702 |
| JAX (jit) | 0.129 | 0.131 | 0.390 | 0.034 |
| NumPy | — | 1.573 | — | 0.002 |
| Numba (parallel) | — | 23.985 | — | 2.548 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 334.338 | 726.832 | 1,061.170 | 0 | 0 |
    | Parakeet | 32-core CPU | 222.967 | 0.000 | 222.967 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.355 | 0.026 | 0.252 | 0.135 |
| RDKit bulk (CPU) | 0.140 | 0.093 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.309 | 0.291 | 0.033 | 0.001 |
| PyTorch (torch.compile) | 0.059 | 0.071 | 0.811 | 0.938 |
| JAX (jit popcount) | 0.122 | 0.031 | 0.073 | 0.049 |
| Numba (parallel) | — | 0.011 | — | 0.518 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 170.334 | 78.741 | 249.076 | 0 | 0 |
    | Parakeet | 32-core CPU | 134.051 | 0.000 | 134.051 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.561 | 29.994 | 0.049 | 0.033 |
| RDKit parse and bulk (CPU) | 30.264 | 19.315 | 0.031 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.10/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.237 | 1.940 | 0.592 | 0.405 |
| JAX ragged_dot | 1.109 | 31.908 | 7.125 | 0.082 |
| PyTorch (grouped matmul) | 1.893 | 2.189 | 0.032 | 0.011 |
| Numba (parallel) | — | 2.814 | — | 0.770 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 429.452 | 150.007 | 579.458 | 0 | 0 |
    | Parakeet | 32-core CPU | 286.257 | 0.000 | 286.257 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.203 | 0.269 | 0.262 | 0.155 |
| CuPy | 0.582 | — | 0.643 | — |
| PyTorch (eager) | 0.452 | 8.662 | 0.110 | 0.009 |
| PyTorch (torch.compile) | 0.330 | 5.693 | 3.440 | 2.415 |
| JAX (jit) | 0.340 | 4.734 | 0.128 | 0.059 |
| NumPy | — | 13.842 | — | 0.016 |
| Numba (parallel) | — | 0.125 | — | 0.590 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 184.476 | 72.508 | 256.983 | 0 | 0 |
    | Parakeet | 32-core CPU | 152.548 | 0.000 | 152.548 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.190 | 0.148 | 0.226 | 0.121 |
| CuPy | 0.390 | — | 0.213 | — |
| PyTorch (eager) | 0.283 | 5.236 | 0.014 | 0.005 |
| PyTorch (torch.compile) | 0.316 | 5.319 | 0.295 | 0.666 |
| JAX (jit) | 0.301 | 3.674 | 0.046 | 0.043 |
| NumPy | — | 6.134 | — | 0.007 |
| Numba (parallel) | — | 0.153 | — | 0.337 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 152.311 | 69.910 | 222.221 | 0 | 0 |
    | Parakeet | 32-core CPU | 119.405 | 0.000 | 119.405 | 0 | 0 |

<!-- end measurements -->
