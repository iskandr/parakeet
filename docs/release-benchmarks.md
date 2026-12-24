# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.8 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.8) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 8.465 | 109.867 | 1.352 | 0.746 |
| Parakeet (comprehension) | 9.989 | 109.875 | 0.340 | 0.401 |
| Parakeet (par.* combinators) | 10.017 | 109.895 | 1.010 | 0.407 |
| Parakeet (par.map) | 9.991 | 110.527 | 0.343 | 0.404 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.162 | 331.674 | 0.190 | 0.350 |
| torch.compile | 5.839 | 201.366 | 8.839 | 14.779 |
| PyTorch (blocked GEMM) | 14.494 | 4,214.846 | 0.015 | 4.109 |
| torch.compile (broadcast) | 18.686 | — | 4.492 | — |
| JAX jit | 32.853 | — | 4.839 | — |
| JAX jit (blocked GEMM) | 8.236 | 181.924 | 2.223 | 0.357 |
| Faiss (IndexFlatL2) | 5.068 | 86.473 | 0.079 | 0.185 |
| PyKeOps | 14.322 | 327.732 | 0.147 | 7.619 |
| Numba (parallel) | — | 477.247 | — | 1.864 |
| SciPy (cKDTree) | — | 868.308 | — | 0.955 |
| scikit-learn (brute) | — | 1,611.942 | — | 1.593 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 292.115 | — | 1.126 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 652.456 | 662.723 | 1,315.179 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 324.993 | 1.308 | 326.300 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 329.808 | 664.632 | 994.440 | 0 | 0 |
    | Parakeet (par.map) | A100 | 326.306 | 1.307 | 327.614 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 524.041 | 0.000 | 524.041 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 289.726 | 0.000 | 289.726 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 297.921 | 0.000 | 297.921 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 294.008 | 0.000 | 294.008 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.560 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.639 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.752 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.700 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.465 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.670 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.423 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.735 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.265 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.936 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.752 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.944 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.354 | 92.134 | 1.924 | 0.890 |
| Parakeet (par.nn helpers) | 12.433 | 92.102 | 0.381 | 0.720 |
| Parakeet (comprehension) | 11.627 | 89.758 | 0.978 | 0.865 |
| Parakeet (par.* combinators) | 11.620 | 91.962 | 0.382 | 0.794 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.450 | 378.998 | 0.032 | 0.440 |
| torch.compile | 3.829 | 168.375 | 4.663 | 1.258 |
| PyTorch (blocked GEMM) | 13.080 | 2,589.321 | 0.024 | 2.625 |
| torch.compile (broadcast) | 9.894 | — | 5.297 | — |
| JAX jit | 20.072 | — | 1.823 | — |
| JAX jit (blocked GEMM) | 6.149 | 184.515 | 2.566 | 0.275 |
| PyKeOps | 11.157 | 282.907 | 0.116 | 6.103 |
| Numba (parallel) | — | 321.785 | — | 1.609 |
| SciPy (cdist) | — | 4,746.853 | — | 4.838 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 260.018 | — | 1.412 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 356.647 | 1,551.057 | 1,907.704 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 362.701 | 1.101 | 363.802 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 243.891 | 718.737 | 962.627 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 364.479 | 1.121 | 365.600 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 795.866 | 0.000 | 795.866 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 626.270 | 0.000 | 626.270 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 731.628 | 0.000 | 731.628 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 700.529 | 0.000 | 700.529 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.484 | 102.614 | 4.215 | 0.725 |
| Parakeet (par.nn helpers) | 5.474 | 102.648 | 0.288 | 0.720 |
| Parakeet (par.* combinators) | 5.430 | 102.580 | 4.177 | 0.874 |
| CuPy | 33.296 | — | 1.112 | — |
| PyTorch SDPA | 3.356 | 6,703.279 | 0.013 | 7.225 |
| torch.compile | 3.481 | 6,505.102 | 0.133 | 6.750 |
| JAX jit | 6.584 | — | 2.559 | — |
| JAX jit (causal SDPA) | 6.567 | 539.642 | 0.660 | 0.478 |
| Numba (parallel) | — | 533.807 | — | 1.783 |
| NumPy | — | 3,813.630 | — | 4.037 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 271.184 | 3,933.593 | 4,204.778 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 273.436 | 3.553 | 276.989 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 359.583 | 3,806.372 | 4,165.954 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 617.048 | 0.000 | 617.048 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 613.242 | 0.000 | 613.242 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 768.647 | 0.000 | 768.647 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 0.690 | 1.842 | 0.726 | 0.260 |
| Parakeet (comprehension) | 0.759 | 1.828 | 0.577 | 0.246 |
| Parakeet (NumPy broadcast) | 0.791 | 1.851 | 0.355 | 0.253 |
| Parakeet (for loop) | 0.789 | 1.827 | 0.458 | 0.247 |
| CuPy | 13.657 | — | 1.094 | — |
| PyTorch (scatter_add) | 10.631 | 37.278 | 0.067 | 0.037 |
| torch.compile | 5.374 | 36.918 | 0.806 | 0.918 |
| JAX jit | 6.831 | — | 0.479 | — |
| JAX jit (segment sum) | 8.639 | 38.266 | 0.483 | 0.090 |
| Numba (parallel) | — | 3.644 | — | 1.317 |
| Numba (serial) | — | 20.222 | — | 0.319 |
| NumPy | — | 56.997 | — | 0.057 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 302.849 | 417.058 | 719.907 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 282.987 | 288.044 | 571.031 | 0 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 292.269 | 56.847 | 349.116 | 2 | 0 |
    | Parakeet (for loop) | A100 | 281.478 | 170.323 | 451.801 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 255.293 | 0.000 | 255.293 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 242.393 | 0.000 | 242.393 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 249.553 | 0.000 | 249.553 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 242.446 | 0.000 | 242.446 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 680.343 | 36.019 | 2.511 | 0.984 |
| Parakeet (BFS->DFS) | 678.209 | 35.972 | 2.487 | 1.172 |
| XGBoost (CUDA hist, 1 tree) | 7.916 | — | 0.053 | — |
| CatBoost (CUDA, 1 tree) | 1,215.545 | — | 0.360 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 173.567 | — | 0.908 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 175.608 | — | 0.983 |
| CatBoost (CPU, 1 tree) | — | 138.494 | — | 0.201 |
| scikit-learn (HistGB) | — | 381.537 | — | 0.441 |
| LightGBM (1 tree) | — | 8.697 | — | 0.881 |
| XGBoost (hist, 1 tree) | — | 2.927 | — | 0.384 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 887.805 | 326.139 | 1,213.945 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,021.638 | 389.471 | 1,411.109 | 6 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 729.329 | 0.000 | 729.329 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 873.019 | 0.000 | 873.019 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 807.591 | 0.000 | 807.591 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,131.086 | 0.000 | 1,131.086 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 381.682 | 16.828 | 0.443 | 0.021 |
| Parakeet (BFS->DFS) | 379.700 | 16.892 | 0.402 | 0.023 |
| XGBoost (CUDA hist, 1 tree) | 6.985 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,210.336 | — | 0.286 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 82.363 | — | 0.089 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 82.632 | — | 0.081 |
| CatBoost (CPU, 1 tree) | — | 132.054 | — | 0.148 |
| scikit-learn (HistGB) | — | 380.303 | — | 0.297 |
| LightGBM (1 tree) | — | 20.721 | — | 0.356 |
| XGBoost (hist, 1 tree) | — | 2.663 | — | 0.035 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.559 | 179.596 | 2.978 | 0.603 |
| Parakeet (par.nn helpers) | 13.551 | 179.161 | 0.248 | 0.579 |
| Parakeet (par.* combinators) | 13.526 | 178.935 | 0.725 | 0.696 |
| CuPy | 19.312 | — | 0.919 | — |
| PyTorch (cross_entropy) | 6.027 | 207.229 | 0.007 | 0.280 |
| torch.compile | 3.894 | 144.040 | 2.062 | 1.231 |
| JAX jit | 4.403 | — | 2.357 | — |
| JAX jit (blocked logsumexp) | 7.633 | 117.581 | 2.203 | 0.186 |
| Numba (parallel) | — | 780.966 | — | 1.355 |
| NumPy | — | 914.935 | — | 0.922 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,480.312 | 478.669 | 2,958.981 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 229.786 | 0.800 | 230.585 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 269.405 | 438.209 | 707.614 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 398.173 | 0.000 | 398.173 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 397.766 | 0.000 | 397.766 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 513.546 | 0.000 | 513.546 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.293 | 15.236 | 0.525 | 0.031 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.179 | 19.115 | 9.315 | 7.147 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.512 | 21.015 | 6.759 | 7.092 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.464 | Not run on this backend | 10.851 | — | 7.7e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.584 | Not run on this backend | 8.055 | — | 7.6e-05 | — | 111 |
| torch.compile FP32 | 4.227 | 10.999 | 16.723 | 20.679 | 5.6e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.361 | — | 6.068 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 4.387 | — | 10.436 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.417 | 20.430 | 58.482 | 0.572 | 1e-07 | 1e-07 | — |
| JAX jit TF32 | 1.822 | — | 18.431 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,289.834 | 3,685.176 | 8,975.010 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,643.946 | 1,939.829 | 6,583.774 | 19 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,290.874 | 8,371.372 | 10,662.246 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,570.477 | 5,057.960 | 7,628.437 | 49 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 7,098.795 | 0.000 | 7,098.795 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,041.327 | 0.000 | 7,041.327 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 20.961 | 73.948 | 0.035 | 0.108 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.841 | 110.004 | 9.055 | 10.384 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.439 | 107.647 | 7.955 | 11.133 | 1.6e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 5.704 | Not run on this backend | 9.817 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 6.185 | Not run on this backend | 5.785 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 10.712 | 49.660 | 12.888 | 7.731 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.133 | — | 9.898 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.429 | — | 10.469 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.784 | 144.018 | 87.523 | 0.859 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.690 | — | 27.282 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,215.999 | 2,500.469 | 8,716.468 | 37 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,635.998 | 1,015.558 | 7,651.556 | 47 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,816.254 | 5,691.306 | 9,507.560 | 102 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,729.498 | 1,765.766 | 5,495.264 | 127 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,233.744 | 0.000 | 10,233.744 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 10,969.242 | 0.000 | 10,969.242 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.328 | 371.390 | 0.070 | 0.652 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 45.950 | 422.008 | 8.912 | 14.076 | 1.8e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 46.495 | 420.268 | 8.803 | 15.624 | 1.8e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 15.830 | Not run on this backend | 5.551 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 19.664 | Not run on this backend | 5.478 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.598 | 255.409 | 17.386 | 10.462 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.851 | — | 15.496 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.178 | — | 12.244 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 48.697 | 560.277 | 80.080 | 1.603 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.516 | — | 28.700 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,870.843 | 409.638 | 8,280.481 | 49 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 7,850.996 | 477.034 | 8,328.029 | 50 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,802.200 | 280.555 | 5,082.756 | 134 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,760.275 | 292.738 | 5,053.013 | 135 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,604.606 | 0.000 | 13,604.606 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 15,116.033 | 0.000 | 15,116.033 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.8/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.424 | 387.576 | 0.661 | 2.134 |
| Parakeet (2D comprehension) | 4.521 | 366.710 | 0.424 | 0.684 |
| PyTorch (CUDA eager) | 98.964 | — | 0.149 | — |
| PyTorch (CUDA torch.compile) | 28.434 | — | 3.799 | — |
| JAX (CUDA jit) | 13.172 | — | 11.845 | — |
| Numba (parallel) | — | 292.618 | — | 1.191 |
| PyTorch (shifted stencil) | — | 4,502.734 | — | 4.170 |
| PyTorch (torch.compile) | — | 1,379.084 | — | 15.939 |
| JAX (jit shifted stencil) | — | 1,028.039 | — | 1.341 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 469.700 | 173.175 | 642.876 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 252.191 | 164.358 | 416.548 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,753.788 | 0.000 | 1,753.788 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 298.938 | 0.000 | 298.938 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.580 | 120.758 | 2.738 | 0.989 |
| Parakeet (online parfor, O(N) mem) | 424.456 | 181.570 | 1.291 | 0.997 |
| PyTorch (CUDA eager) | 15.587 | — | 0.225 | — |
| PyTorch (CUDA torch.compile) | 3.319 | — | 0.685 | — |
| JAX (CUDA jit) | 5.102 | — | 0.413 | — |
| Numba (parallel online) | — | 302.939 | — | 1.693 |
| PyTorch (cdist + logsumexp) | — | 144.839 | — | 0.146 |
| PyTorch (torch.compile) | — | 61.813 | — | 1.068 |
| JAX (jit + logsumexp) | — | 114.084 | — | 0.245 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,578.558 | 1,142.174 | 2,720.732 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 616.778 | 208.228 | 825.006 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 857.190 | 0.000 | 857.190 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 812.755 | 0.000 | 812.755 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.201 | 62.115 | 0.293 | 0.244 |
| Parakeet (NumPy vectorized) | 6.730 | 61.486 | 0.502 | 0.368 |
| PyTorch (CUDA eager) | 456.676 | — | 0.466 | — |
| PyTorch (CUDA torch.compile) | 20.561 | — | 1.233 | — |
| JAX (CUDA jit) | 11.074 | — | 0.253 | — |
| Numba (parallel) | — | 363.922 | — | 0.810 |
| PyTorch (vectorized RK4) | — | 3,821.472 | — | 3.856 |
| PyTorch (torch.compile) | — | 59.366 | — | 1.583 |
| JAX (jit + fori_loop) | — | 953.142 | — | 1.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 187.347 | 97.011 | 284.358 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 330.482 | 159.901 | 490.384 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 180.568 | 0.000 | 180.568 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 303.906 | 0.000 | 303.906 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 7.836 | 57.553 | 0.848 | 0.553 |
| Parakeet (par.value_and_grad) | 30.268 | 58.832 | 0.761 | 0.878 |
| Parakeet (closed-form grad) | 27.077 | 57.483 | 0.590 | 0.440 |
| PyTorch (CUDA autograd) | 36.948 | — | 0.106 | — |
| PyTorch (CUDA torch.compile) | 13.257 | — | 3.334 | — |
| JAX (CUDA jit + value_and_grad) | 8.488 | — | 1.015 | — |
| NumPy (vectorized GD) | — | 204.658 | — | 0.186 |
| Numba (parallel) | — | 36.208 | — | 1.237 |
| PyTorch (autograd GD) | — | 73.793 | — | 0.082 |
| PyTorch (torch.compile) | — | 45.504 | — | 1.535 |
| JAX (jit + value_and_grad) | — | 449.316 | — | 0.547 |
| scikit-learn (L-BFGS solver) | — | 126.163 | — | 0.111 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 399.111 | 425.442 | 824.554 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 405.438 | 316.835 | 722.273 | 0 | 0 |
    | Parakeet (closed-form grad) | A100 | 344.792 | 210.558 | 555.350 | 1 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 492.835 | 0.000 | 492.835 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 817.533 | 0.000 | 817.533 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 380.267 | 0.000 | 380.267 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.915 | 7.362 | 0.421 | 0.542 |
| Parakeet (comprehension) | 4.193 | 8.094 | 0.420 | 0.217 |
| JAX (sorted segment sum) | 7.882 | — | 0.215 | — |
| CuPy (CSR SpMV) | 6.596 | — | 9.661 | — |
| PyTorch (CUDA sparse CSR mm) | 3.207 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 7.328 | — | 0.230 |
| SciPy (scipy.sparse CSR) | — | 58.657 | — | 0.062 |
| Numba (parallel) | — | 149.943 | — | 1.204 |
| PyTorch (sparse CSR mm) | — | 8.951 | — | 0.043 |
| JAX (jit segment_sum) | — | 86.257 | — | 0.145 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 258.818 | 149.758 | 408.577 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 264.260 | 141.971 | 406.230 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 420.182 | 0.000 | 420.182 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 206.724 | 0.000 | 206.724 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 221.408 | 0.000 | 221.408 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.638 | 1.867 | 0.613 | 0.200 |
| JAX (batched anti-diagonals) | 4.739 | 92.641 | 0.141 | 0.170 |
| PyTorch (CUDA anti-diagonals) | 76.994 | — | 0.103 | — |
| PyTorch (CUDA torch.compile) | 10.373 | — | 1.794 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.471 | — | 0.229 |
| Numba (parallel) | — | 1.722 | — | 1.019 |
| NumPy (anti-diagonal batched) | — | 529.392 | — | 0.533 |
| PyTorch (anti-diagonal batched) | — | 131.528 | — | 0.135 |
| PyTorch (torch.compile) | — | 13.299 | — | 2.459 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 322.376 | 285.262 | 607.638 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 196.373 | 0.000 | 196.373 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 174.290 | 0.000 | 174.290 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.183 | 0.601 | 0.774 | 0.257 |
| JAX (jit + lax.scan) | 3.648 | 31.748 | 0.309 | 0.115 |
| PyTorch (CUDA batched vectorized) | 15.222 | — | 0.018 | — |
| PyTorch (CUDA torch.compile) | 16.212 | — | 1.293 | — |
| NumPy (batched vectorized) | — | 469.647 | — | 0.492 |
| Numba (parallel) | — | 1.566 | — | 1.069 |
| PyTorch (batched vectorized) | — | 46.777 | — | 0.045 |
| PyTorch (torch.compile) | — | 22.801 | — | 0.829 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 366.517 | 400.393 | 766.910 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 253.704 | 0.000 | 253.704 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.939 | 42.208 | 1.392 | 1.131 |
| Parakeet (comprehension) | 0.933 | 42.063 | 0.275 | 0.166 |
| Parakeet (par.map) | 0.934 | 41.736 | 0.277 | 0.166 |
| PyTorch (eager) | 7.527 | 665.671 | 0.079 | 0.701 |
| PyTorch (torch.compile) | 1.005 | 24.326 | 3.560 | 2.259 |
| JAX (jit) | 1.178 | 47.485 | 0.222 | 0.114 |
| Parakeet (loop, 1T) | Not run on this backend | 41.472 | — | 0.164 |
| NumPy (broadcast) | — | 1,731.644 | — | 1.800 |
| Numba (parallel) | — | 50.010 | — | 0.830 |
| Numba (1T) | — | 914.268 | — | 1.125 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,267.872 | 111.311 | 1,379.183 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 166.536 | 104.402 | 270.937 | 0 | 0 |
    | Parakeet (par.map) | A100 | 167.090 | 105.417 | 272.507 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 950.729 | 0.000 | 950.729 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 130.251 | 0.000 | 130.251 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 131.043 | 0.000 | 131.043 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 129.068 | 0.000 | 129.068 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.246 | 54.315 | 0.245 | 0.056 |
| Parakeet (comprehension) | 1.380 | 54.236 | 0.277 | 0.178 |
| PyTorch (eager) | 345.166 | 15,268.913 | 0.378 | 15.120 |
| PyTorch (torch.compile) | 58.935 | 4,165.064 | 0.731 | 5.056 |
| JAX (jit) | 61.764 | 1,754.141 | 0.164 | 1.760 |
| Parakeet (loop, 1T) | Not run on this backend | 1,719.829 | — | 1.825 |
| NumPy (vectorized) | — | 28,842.242 | — | 28.516 |
| Numba (parallel) | — | 128.111 | — | 0.854 |
| Numba (1T) | — | 1,657.060 | — | 1.822 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 150.559 | 89.639 | 240.198 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 182.712 | 89.421 | 272.133 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 120.268 | 0.000 | 120.268 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 96.253 | 0.000 | 96.253 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.368 | 2.322 | 0.450 | 0.003 |
| Parakeet (NumPy) | 0.381 | 5.646 | 0.425 | 0.165 |
| Parakeet (comprehension) | 0.428 | 5.578 | 0.517 | 0.176 |
| PyTorch (eager) | 18.442 | 2,395.352 | 0.032 | 2.404 |
| PyTorch (torch.compile) | 2.143 | 78.877 | 7.274 | 3.741 |
| JAX (jit) | 2.093 | 4,006.336 | 0.229 | 4.057 |
| Parakeet (loop, 1T) | Not run on this backend | 177.538 | — | 0.390 |
| NumPy (broadcast) | — | 7,693.670 | — | 7.694 |
| Numba (parallel) | — | 16.255 | — | 0.429 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 223.750 | 221.646 | 445.397 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 205.189 | 215.642 | 420.831 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 314.169 | 198.690 | 512.858 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 157.585 | 0.000 | 157.585 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 168.369 | 0.000 | 168.369 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 211.397 | 0.000 | 211.397 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.963 | 8.117 | 0.410 | 0.234 |
| Parakeet (par.parfor) | 2.112 | 7.982 | 0.363 | 0.220 |
| Parakeet (comprehension) | 2.163 | 8.043 | 0.375 | 0.227 |
| PyTorch (eager) | 8.294 | 260.462 | 0.009 | 0.260 |
| PyTorch (torch.compile) | 1.723 | 5.156 | 0.699 | 0.760 |
| JAX (jit) | 8.913 | 422.123 | 0.097 | 0.471 |
| Parakeet (loop, 1T) | Not run on this backend | 71.869 | — | 0.277 |
| NumPy (slicing) | — | 478.839 | — | 0.527 |
| Numba (parallel) | — | 6.638 | — | 0.430 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 206.964 | 196.274 | 403.238 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 198.184 | 159.438 | 357.623 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 203.339 | 165.304 | 368.644 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 223.756 | 0.000 | 223.756 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 209.436 | 0.000 | 209.436 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 217.379 | 0.000 | 217.379 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 202.452 | 0.000 | 202.452 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.161 | 16.534 | 0.361 | 0.009 |
| Parakeet (SciPy lfilter) | 63.887 | 18.365 | 0.441 | 0.155 |
| PyTorch (parallel scan) | 2.109 | 47.042 | 0.079 | 0.041 |
| PyTorch (torch.compile) | 1.724 | 20.534 | 1.838 | 1.502 |
| JAX (associative_scan) | 3.791 | 97.446 | 1.738 | 0.647 |
| Parakeet (1T) | Not run on this backend | 171.267 | — | 0.285 |
| SciPy (lfilter) | — | 219.890 | — | 0.223 |
| Numba (1T) | — | 153.154 | — | 0.266 |
| Numba (parallel) | — | 102.452 | — | 0.996 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 152.705 | 202.745 | 355.450 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 161.068 | 201.348 | 362.416 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 144.653 | 0.000 | 144.653 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 117.364 | 0.000 | 117.364 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.913 | 26.583 | 1.091 | 0.474 |
| Parakeet (comprehension) | 2.908 | 26.748 | 0.932 | 0.467 |
| PyTorch (cdist + scatter) | 4.913 | 160.870 | 0.028 | 0.167 |
| PyTorch (torch.compile) | 2.078 | 148.273 | 1.993 | 1.738 |
| JAX (jit) | 4.951 | 45.992 | 0.609 | 0.092 |
| Parakeet (loop, 1T) | Not run on this backend | 389.687 | — | 0.642 |
| NumPy (matmul + add.at) | — | 685.619 | — | 0.681 |
| Numba (parallel) | — | 50.980 | — | 2.289 |
| scikit-learn (KMeans, 1 iter) | — | 165.290 | — | 0.183 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 476.946 | 604.121 | 1,081.067 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 468.273 | 454.007 | 922.280 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 445.671 | 0.000 | 445.671 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 438.592 | 0.000 | 438.592 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 251.728 | 0.000 | 251.728 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.8/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.777 | 0.448 | 0.549 | 0.277 |
| Parakeet (Biotite sequences to score) | 14.099 | 2.298 | 0.828 | 0.388 |
| CuPy RawKernel (Gotoh affine DP) | 6.374 | — | 0.106 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.873 | — | 0.690 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.800 | — | 0.570 |
| Biopython (C PairwiseAligner) | — | 13.205 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.348 | — | 0.022 |
| parasail (C SIMD) | — | 9.686 | — | 0.010 |
| Numba (parallel) | — | 0.328 | — | 1.119 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 349.895 | 184.129 | 534.024 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 505.554 | 301.205 | 806.758 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 274.374 | 0.000 | 274.374 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 687.601 | 0.000 | 687.601 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 550.972 | 0.000 | 550.972 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 384.320 | 0.000 | 384.320 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.574 | 0.277 | 0.647 | 0.435 |
| Parakeet (list[str] to result) | 2.277 | 0.670 | 0.737 | 0.211 |
| Parakeet (pandas Arrow strings to result) | 2.228 | 0.715 | 0.559 | 0.211 |
| CuPy RawKernel (Myers 64-bit) | 0.259 | — | 0.157 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.794 | — | 0.167 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.707 | — | 0.165 |
| edlib (C++ Myers) | — | 6.228 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.796 | — | 0.005 |
| Numba (parallel) | — | 5.999 | — | 1.541 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 445.045 | 189.475 | 634.520 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 384.756 | 342.913 | 727.669 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 519.401 | 30.860 | 550.261 | 1 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 332.054 | 0.000 | 332.054 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 160.553 | 0.000 | 160.553 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 160.584 | 0.000 | 160.584 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 208.747 | 0.000 | 208.747 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 208.026 | 0.000 | 208.026 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.218 | 0.687 | 1.100 | 0.931 |
| PyTorch (float32) | 0.886 | 51.978 | 0.135 | 0.051 |
| PyTorch (torch.compile float32) | 0.833 | 27.819 | 3.087 | 2.060 |
| JAX (jit float32) | 0.392 | 13.339 | 1.585 | 0.073 |
| Parakeet (tiled, 1T) | Not run on this backend | 13.240 | — | 0.341 |
| Parakeet (naive loop, 1T) | Not run on this backend | 23.008 | — | 0.143 |
| RDKit (C++ BulkTanimoto) | — | 284.183 | — | 0.286 |
| Numba (parallel) | — | 6.020 | — | 0.677 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 381.406 | 712.518 | 1,093.925 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 928.979 | 0.000 | 928.979 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 325.627 | 0.000 | 325.627 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 118.414 | 0.000 | 118.414 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.594 | 0.529 | 5.014 | 2.357 |
| Parakeet (comprehension) | 0.665 | 0.475 | 5.109 | 2.277 |
| Parakeet (Biotite atoms to result) | 2.304 | 1.205 | 5.432 | 2.367 |
| PyTorch (batched SVD) | 2.430 | 88.996 | 0.889 | 0.066 |
| JAX (jit batched SVD) | 1.426 | 3.209 | 0.879 | 0.135 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.454 | — | 1.653 |
| NumPy (batched SVD) | — | 24.508 | — | 0.027 |
| Biotite (batched f32) | — | 22.796 | — | 0.025 |
| Numba (parallel) | — | 0.293 | — | 3.265 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,715.448 | 3,278.627 | 4,994.075 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,784.510 | 3,304.239 | 5,088.749 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,134.129 | 3,270.542 | 5,404.671 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,354.785 | 0.000 | 2,354.785 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,274.894 | 0.000 | 2,274.894 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,638.379 | 0.000 | 1,638.379 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,362.617 | 0.000 | 2,362.617 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.451 | 3.941 | 0.452 | 0.219 |
| PyTorch (scatter_add) | 0.283 | 18.284 | 0.006 | 0.017 |
| JAX (jit scatter) | 0.430 | 25.076 | 0.073 | 0.063 |
| Parakeet (scatter, 1T) | Not run on this backend | 39.730 | — | 0.178 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.118 | — | 0.159 |
| NumPy (6× bincount) | — | 45.972 | — | 0.051 |
| Numba (1T) | — | 19.095 | — | 0.217 |
| Numba (parallel) | — | 11.948 | — | 1.752 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 241.924 | 204.630 | 446.554 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 210.171 | 0.000 | 210.171 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 132.956 | 0.000 | 132.956 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 129.987 | 0.000 | 129.987 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.141 | 0.844 | 0.537 | 0.274 |
| Parakeet (par.parfor) | 0.141 | 0.403 | 0.394 | 0.208 |
| Parakeet (NumPy) | 0.336 | 0.917 | 1.682 | 0.851 |
| Parakeet (Biotite atoms to result) | 2.768 | 1.481 | 2.305 | 1.215 |
| PyTorch (vectorized) | 0.490 | 237.411 | 0.006 | 0.132 |
| PyTorch (torch.compile) | 0.132 | 0.387 | 1.899 | 1.563 |
| JAX (jit) | 0.263 | 1.940 | 0.448 | 0.456 |
| Parakeet (loop, 1T) | Not run on this backend | 11.169 | — | 0.208 |
| NumPy (broadcast) | — | 37.735 | — | 0.048 |
| Biotite (dihedral) | — | 38.037 | — | 0.039 |
| Numba (parallel) | — | 0.354 | — | 0.781 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 365.640 | 164.118 | 529.759 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 257.520 | 130.729 | 388.248 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,135.735 | 532.434 | 1,668.169 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,577.428 | 709.051 | 2,286.479 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 205.659 | 0.000 | 205.659 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 271.510 | 0.000 | 271.510 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 848.686 | 0.000 | 848.686 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 194.907 | 0.000 | 194.907 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,210.956 | 0.000 | 1,210.956 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.006 | 0.966 | 0.595 | 0.223 |
| Parakeet (filter_pairs) | 1.904 | 1.984 | 0.614 | 0.210 |
| Parakeet (Biotite atoms to result) | 4.077 | 2.142 | 0.512 | 0.267 |
| PyTorch (cdist + nonzero) | 1.087 | 85.685 | 0.043 | 0.088 |
| JAX (jit pairwise + nonzero) | 6.546 | 198.142 | 1.230 | 0.538 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.601 | — | 0.969 |
| Parakeet (loop, 1T) | Not run on this backend | 18.316 | — | 0.208 |
| SciPy (cKDTree.query_pairs) | — | 5.347 | — | 0.006 |
| Biotite (CellList) | — | 7.009 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.170 | — | 0.976 |
| SciPy (cdist full matrix) | — | 105.615 | — | 0.108 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 273.868 | 314.693 | 588.561 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 321.179 | 286.123 | 607.301 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 312.796 | 189.498 | 502.294 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 966.697 | 0.000 | 966.697 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 220.822 | 0.000 | 220.822 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 206.711 | 0.000 | 206.711 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 187.949 | 0.000 | 187.949 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 261.886 | 0.000 | 261.886 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 14.003 | 3.560 | 0.899 | 0.568 |
| Parakeet (FASTQ text pairs to result) | 21.396 | 7.676 | 0.759 | 0.570 |
| CuPy RawKernel (rolling 21-mer) | 0.678 | — | 1.212 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 4.365 | — | 0.643 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 38.666 | — | 0.565 |
| Numba (parallel rolling) | — | 89.637 | — | 2.719 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 500.980 | 375.872 | 876.851 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 511.704 | 216.677 | 728.380 | 2 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 561.658 | 0.000 | 561.658 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 635.398 | 0.000 | 635.398 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 507.070 | 0.000 | 507.070 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 558.210 | 0.000 | 558.210 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.428 | 0.523 | 1.559 | 0.485 |
| Parakeet (list[str] to result) | 8.232 | 1.480 | 0.377 | 0.186 |
| CuPy RawKernel (unitig scoring) | 3.359 | — | 0.225 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.839 | — | 0.415 |
| Numba (same unitig scoring, parallel) | — | 0.421 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 1,084.851 | 453.487 | 1,538.338 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 183.524 | 180.957 | 364.481 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 480.501 | 0.000 | 480.501 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 400.455 | 0.000 | 400.455 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 181.737 | 0.000 | 181.737 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 10.958 | 5.044 | 1.534 | 0.835 |
| Parakeet (list[str] to abundance) | 28.886 | 16.728 | 1.266 | 0.925 |
| CuPy RawKernel (rolling EC + EM) | 5.446 | — | 1.144 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 54.105 | — | 0.581 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 70.408 | — | 0.762 |
| Numba (parallel EC + EM) | — | 9.126 | — | 3.761 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 842.071 | 667.351 | 1,509.422 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 854.320 | 361.313 | 1,215.634 | 7 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 826.654 | 0.000 | 826.654 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 524.210 | 0.000 | 524.210 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 679.020 | 0.000 | 679.020 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 901.413 | 0.000 | 901.413 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.933 | 1.596 | 2.789 | 1.036 |
| CuPy RawKernel (partition + assemble + translate) | 8.573 | — | 0.429 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.685 | — | 1.445 |
| Parakeet (1T) | Not run on this backend | 21.704 | — | 0.025 |
| Numba (parallel, 32T) | — | 42.003 | — | 9.742 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,881.272 | — | 1.893 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,710.083 | 668.288 | 2,378.371 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,328.641 | 0.000 | 1,328.641 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,030.094 | 0.000 | 1,030.094 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 0.700 | 2.560 | 0.958 | 0.532 |
| Parakeet (pandas, dense keys) | 0.763 | 3.036 | 0.756 | 0.495 |
| Parakeet (SeriesGroupBy .agg) | 0.779 | 2.994 | 0.391 | 0.387 |
| Parakeet (pandas, dynamic keys) | 2.637 | 5.178 | 1.859 | 0.747 |
| Parakeet (direct pd.DataFrame) | 21.533 | 5.627 | 1.041 | 0.696 |
| cuDF (GPU) | 9.746 | — | 0.120 | — |
| pandas (eager) | — | 144.875 | — | 0.151 |
| Polars | — | 21.139 | — | 0.041 |
| DuckDB | — | 6.863 | — | 0.011 |
| Numba (parallel) | — | 17.988 | — | 2.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 483.943 | 421.327 | 905.270 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 377.617 | 370.745 | 748.362 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 382.280 | 1.061 | 383.341 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 705.203 | 1,136.045 | 1,841.249 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 703.612 | 301.330 | 1,004.942 | 14 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 421.573 | 0.000 | 421.573 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 488.042 | 0.000 | 488.042 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 379.923 | 0.000 | 379.923 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 735.241 | 0.000 | 735.241 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 685.952 | 0.000 | 685.952 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.728 | 7.175 | 2.333 | 1.888 |
| Parakeet (direct pd.DataFrame) | 30.182 | 7.952 | 1.348 | 1.167 |
| cuDF (GPU) | 7.929 | — | 0.023 | — |
| pandas (eager) | — | 202.360 | — | 0.208 |
| Polars | — | 20.961 | — | 0.029 |
| DuckDB | — | 7.147 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,143.361 | 1,160.443 | 2,303.804 | 6 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 901.734 | 390.657 | 1,292.391 | 21 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,866.273 | 0.000 | 1,866.273 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,147.307 | 0.000 | 1,147.307 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 33.949 | 5.694 | 1.375 | 0.744 |
| Parakeet (direct pd.DataFrame) | 50.711 | 7.851 | 1.028 | 0.738 |
| cuDF (GPU) | 17.259 | — | 0.053 | — |
| pandas (eager) | — | 62.138 | — | 0.069 |
| Polars | — | 21.826 | — | 0.050 |
| DuckDB | — | 4.856 | — | 0.007 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 816.265 | 452.575 | 1,268.840 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 817.256 | 92.793 | 910.049 | 22 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 726.944 | 0.000 | 726.944 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 719.163 | 0.000 | 719.163 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.498 | 9.646 | 0.307 | 0.183 |
| Parakeet (direct pd.DataFrame) | 22.109 | 10.374 | 0.254 | 0.175 |
| pandas (eager) | — | 41.647 | — | 0.049 |
| Polars | — | 21.154 | — | 0.029 |
| DuckDB | — | 35.129 | — | 0.049 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 206.974 | 93.674 | 300.648 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 205.642 | 0.359 | 206.001 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 167.692 | 0.000 | 167.692 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 162.069 | 0.000 | 162.069 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.840 | 3.317 | 1.222 | 0.508 |
| Parakeet (direct pd.Series) | 34.881 | 3.429 | 0.646 | 0.500 |
| cuDF (GPU) | 10.171 | — | 0.074 | — |
| pandas (eager) | — | 206.470 | — | 0.207 |
| Polars | — | 104.115 | — | 0.139 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 447.307 | 766.747 | 1,214.053 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 447.953 | 88.113 | 536.066 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 498.545 | 0.000 | 498.545 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 491.348 | 0.000 | 491.348 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.029 | 9.342 | 1.174 | 0.429 |
| Parakeet (direct pd.Series) | 44.009 | 9.075 | 0.615 | 0.422 |
| cuDF (GPU) | 18.827 | — | 4.412 | — |
| pandas (eager) | — | 344.517 | — | 0.341 |
| Polars | — | 69.353 | — | 0.079 |
| Numba (1T) | — | 80.078 | — | 0.268 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 333.637 | 825.486 | 1,159.123 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 330.587 | 139.751 | 470.338 | 1 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 408.565 | 0.000 | 408.565 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 402.683 | 0.000 | 402.683 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.410 | 1.476 | 0.360 | 0.207 |
| Parakeet (direct pd.Series Arrow) | 10.466 | 1.643 | 0.254 | 0.209 |
| cuDF (GPU) | 2.453 | — | 0.008 | — |
| pandas (eager, object str) | — | 87.831 | — | 0.093 |
| pandas (eager, pyarrow str) | — | 90.618 | — | 0.097 |
| Polars | — | 103.191 | — | 0.113 |
| PyArrow (compute) | — | 83.451 | — | 0.086 |
| DuckDB | — | 80.891 | — | 0.084 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 229.990 | 123.703 | 353.693 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 229.469 | 0.419 | 229.887 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 202.657 | 0.000 | 202.657 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 203.709 | 0.000 | 203.709 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 40.905 | 29.025 | 1.124 | 0.650 |
| Parakeet (direct pd.Series Float64) | 58.772 | 36.367 | 0.805 | 0.629 |
| cuDF (GPU) | 8.634 | — | 0.020 | — |
| pandas (eager) | — | 297.596 | — | 0.306 |
| Polars | — | 65.105 | — | 0.085 |
| DuckDB | — | 127.664 | — | 0.148 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 601.542 | 457.370 | 1,058.912 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 600.205 | 105.624 | 705.829 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 609.100 | 0.000 | 609.100 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 586.747 | 0.000 | 586.747 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.599 | 8.353 | 0.395 | 0.224 |
| Parakeet (direct pd.DataFrame) | 18.137 | 8.947 | 0.254 | 0.223 |
| cuDF (GPU) | 12.058 | — | 0.598 | — |
| pandas (eager) | — | 225.211 | — | 0.228 |
| Polars | — | 260.507 | — | 0.289 |
| DuckDB | — | 11.077 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 227.325 | 161.541 | 388.866 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 228.328 | 0.483 | 228.811 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 212.120 | 0.000 | 212.120 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 211.787 | 0.000 | 211.787 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.217 | 0.453 | 0.253 | 0.141 |
| PyTorch (eager) | 0.755 | 32.203 | 0.047 | 0.044 |
| PyTorch (torch.compile) | 0.142 | 0.316 | 3.465 | 2.020 |
| JAX (jit) | 0.235 | 1.194 | 0.282 | 0.037 |
| Python class + NumPy (eager) | — | 81.649 | — | 0.085 |
| Numba (parallel) | — | 5.985 | — | 0.526 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 149.325 | 99.612 | 248.937 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 137.769 | 0.000 | 137.769 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.368 | 2.038 | 0.216 | 0.105 |
| Parakeet (Alphabet LUT) | 0.404 | 1.003 | 0.222 | 0.143 |
| Parakeet (loop) | 0.187 | 0.440 | 0.221 | 0.149 |
| PyTorch (eager) | 0.984 | 47.821 | 0.058 | 0.049 |
| PyTorch (torch.compile) | 0.187 | 8.979 | 0.420 | 0.746 |
| JAX (jit) | 0.219 | 51.304 | 0.175 | 0.065 |
| NumPy (broadcast) | — | 55.077 | — | 0.056 |
| Numba (parallel) | — | 0.181 | — | 0.345 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 124.100 | 88.433 | 212.533 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 138.706 | 80.556 | 219.262 | 0 | 0 |
    | Parakeet (loop) | A100 | 122.611 | 95.325 | 217.936 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 102.009 | 0.000 | 102.009 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 140.698 | 0.000 | 140.698 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 147.173 | 0.000 | 147.173 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.157 | 4.428 | 1.926 | 1.155 |
| Parakeet (native pandas inputs) | 6.421 | 4.641 | 0.009 | 0.005 |
| cuDF (GPU) | 22.960 | — | 0.027 | — |
| pandas (eager) | — | 3.224 | — | 0.005 |
| Polars | — | 7.590 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,065.258 | 827.065 | 1,892.323 | 9 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,147.250 | 0.000 | 1,147.250 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.042 | 0.439 | 0.276 | 0.159 |
| Parakeet (native pandas inputs) | 9.098 | 0.638 | 0.012 | 0.001 |
| cuDF (GPU) | 27.295 | — | 0.027 | — |
| pandas (eager) | — | 9.330 | — | 0.013 |
| Polars | — | 1.243 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 204.155 | 59.922 | 264.077 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 156.159 | 0.000 | 156.159 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.408 | 1.704 | 0.470 | 0.159 |
| Parakeet (native pandas input) | 22.740 | 2.262 | 0.033 | 0.003 |
| cuDF (GPU) | 4.268 | — | 0.006 | — |
| pandas (eager) | — | 62.601 | — | 0.093 |
| Polars | — | 3.092 | — | 0.006 |
| DuckDB | — | 11.858 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 215.092 | 248.208 | 463.300 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 154.346 | 0.000 | 154.346 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.582 | 0.489 | 0.570 | 0.411 |
| Parakeet (native categorical input) | 5.283 | 0.730 | 0.021 | 0.001 |
| cuDF (GPU) | 5.550 | — | 0.010 | — |
| pandas (eager) | — | 34.192 | — | 0.039 |
| Polars | — | 0.772 | — | 0.003 |
| DuckDB | — | 23.544 | — | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 408.794 | 139.517 | 548.310 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 407.331 | 0.000 | 407.331 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.311 | 0.523 |
| Parakeet (comprehension) | 0.262 | 0.300 |
| Parakeet (par.* combinators) | 0.239 | 0.306 |
| Parakeet (par.map) | 0.255 | 0.298 |
| Parakeet (for loop) | 0.210 | 0.304 |
| Numba (parallel) | 0.084 | 0.751 |
| Faiss (IndexFlatL2) | 0.050 | 0.001 |
| SciPy (cKDTree) | 2.260 | 0.003 |
| scikit-learn (brute) | 3.503 | 0.011 |
| PyKeOps | 0.073 | 5.560 |
| NumPy | 7.202 | 0.009 |
| PyTorch (cdist) | 72.798 | 0.062 |
| torch.compile | 0.110 | 3.161 |
| PyTorch (blocked GEMM) | 68.629 | 0.056 |
| torch.compile (blocked GEMM) | 14.994 | 0.126 |
| JAX jit (blocked GEMM) | 0.305 | 0.077 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 415.101 | 0.000 | 415.101 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 298.285 | 0.000 | 298.285 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 304.006 | 0.000 | 304.006 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 296.405 | 0.000 | 296.405 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 302.542 | 0.000 | 302.542 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.979 | 0.720 |
| Parakeet (par.nn helpers) | 0.949 | 0.643 |
| Parakeet (comprehension) | 0.933 | 0.746 |
| Parakeet (par.* combinators) | 0.970 | 0.709 |
| Parakeet (for loop) | 0.603 | 0.211 |
| Numba (parallel) | 5.950 | 1.193 |
| PyKeOps | 0.180 | 5.594 |
| SciPy (cdist) | 1.246 | 0.004 |
| NumPy | 7.986 | 0.008 |
| PyTorch (cdist) | 89.946 | 0.103 |
| torch.compile | 20.996 | 1.061 |
| PyTorch (blocked GEMM) | 83.886 | 0.077 |
| torch.compile (blocked GEMM) | 20.994 | 0.147 |
| JAX jit (blocked GEMM) | 0.887 | 0.056 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 716.830 | 0.000 | 716.830 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 640.215 | 0.000 | 640.215 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 743.651 | 0.000 | 743.651 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 706.337 | 0.000 | 706.337 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 208.608 | 0.000 | 208.608 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.928 | 0.033 |
| Parakeet (comprehension) | 0.849 | 0.002 |
| Parakeet (par.* combinators) | 0.854 | 0.002 |
| Parakeet (par.map) | 0.912 | 0.002 |
| Parakeet (for loop) | 0.990 | 0.002 |
| Numba (parallel) | 11.460 | 0.007 |
| Faiss (IndexFlatL2) | 5.992 | 0.007 |
| SciPy (cKDTree) | 9.933 | 0.010 |
| scikit-learn (brute) | 91.346 | 0.127 |
| PyKeOps | 2.378 | 5.558 |
| NumPy | 318.152 | 0.320 |
| PyTorch (cdist) | 86.802 | 0.055 |
| torch.compile | 38.993 | 0.912 |
| PyTorch (blocked GEMM) | 288.980 | 0.355 |
| torch.compile (blocked GEMM) | 1.076 | 0.858 |
| JAX jit (blocked GEMM) | 3.246 | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.375 | 0.000 | 30.375 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.259 | 0.004 |
| Parakeet (par.nn helpers) | 3.469 | 0.004 |
| Parakeet (comprehension) | 3.496 | 0.004 |
| Parakeet (par.* combinators) | 3.697 | 0.005 |
| Parakeet (for loop) | 3.585 | 0.004 |
| Numba (parallel) | 9.883 | 0.011 |
| PyKeOps | 4.632 | 5.483 |
| SciPy (cdist) | 74.582 | 0.075 |
| NumPy | 332.361 | 0.332 |
| PyTorch (cdist) | 71.620 | 0.157 |
| torch.compile | 4.428 | 1.046 |
| PyTorch (blocked GEMM) | 385.990 | 0.316 |
| torch.compile (blocked GEMM) | 143.992 | 1.148 |
| JAX jit (blocked GEMM) | 4.281 | 0.063 |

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
| Parakeet (NumPy broadcast) | 1.562 | 0.606 |
| Parakeet (par.nn helpers) | 1.112 | 0.904 |
| Parakeet (par.* combinators) | 0.767 | 0.753 |
| Numba (parallel) | 5.990 | 0.944 |
| NumPy | 6.055 | 0.031 |
| PyTorch SDPA | 167.199 | 0.402 |
| torch.compile | 185.215 | 0.316 |
| JAX jit (causal SDPA) | 1.103 | 0.069 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 602.537 | 0.000 | 602.537 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 901.240 | 0.000 | 901.240 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 750.324 | 0.000 | 750.324 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.654 | 0.405 |
| Parakeet (par.nn helpers) | 1.871 | 0.400 |
| Parakeet (par.* combinators) | 1.623 | 0.521 |
| Numba (parallel) | 17.994 | 0.597 |
| NumPy | 3.223 | 0.007 |
| PyTorch (cross_entropy) | 17.992 | 0.016 |
| torch.compile | 20.997 | 1.087 |
| JAX jit (blocked logsumexp) | 1.967 | 0.077 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 401.419 | 0.000 | 401.419 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 396.311 | 0.000 | 396.311 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 517.910 | 0.000 | 517.910 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.211 | 0.258 |
| Parakeet (comprehension) | 0.169 | 0.247 |
| Parakeet (NumPy broadcast) | 0.215 | 0.255 |
| Parakeet (for loop) | 0.205 | 0.246 |
| Numba (parallel) | 0.167 | 1.352 |
| Numba (serial) | 0.279 | 0.306 |
| NumPy | 0.747 | 0.001 |
| PyTorch (scatter_add) | 0.639 | 0.001 |
| torch.compile | 0.637 | 0.912 |
| JAX jit (segment sum) | 0.554 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 255.357 | 0.000 | 255.357 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 244.962 | 0.000 | 244.962 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 252.412 | 0.000 | 252.412 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 243.764 | 0.000 | 243.764 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.8 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`00f709915bb2`](https://github.com/iskandr/parakeet/commit/00f709915bb238e9af1040d65d175033bb0bb601).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.8/benchmarks)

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
| Parakeet (planned) | 0.162 | 0.499 | 0.875 | 0.925 |
| Parakeet (source order) | 0.164 | 0.516 | 0.352 | 0.131 |
| JAX jit (factored) | 0.192 | 1.613 | 0.303 | 0.051 |
| PyTorch (factored) | 0.102 | 0.194 | 0.068 | 0.015 |
| PyTorch (torch.compile) | 0.109 | 17.973 | 2.959 | 2.254 |
| Numba (factored) | — | 11.991 | — | 1.064 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 547.076 | 314.112 | 861.188 | 0 | 0 |
    | Parakeet (source order) | A100 | 345.533 | 0.464 | 345.997 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 793.367 | 0.000 | 793.367 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 127.617 | 0.000 | 127.617 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.111 | 0.091 | 0.649 | 0.247 |
| Parakeet (source order) | 3.467 | 0.185 | 0.509 | 0.118 |
| JAX jit (factored) | 0.102 | 0.221 | 0.160 | 0.040 |
| PyTorch (factored) | 0.068 | 0.091 | 0.029 | 0.002 |
| PyTorch (torch.compile) | 0.070 | 0.100 | 0.542 | 0.884 |
| Numba (parallel) | — | 0.039 | — | 0.626 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 292.942 | 351.035 | 643.977 | 0 | 0 |
    | Parakeet (source order) | A100 | 222.928 | 278.995 | 501.923 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 244.831 | 0.000 | 244.831 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 115.770 | 0.000 | 115.770 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.111 | 0.262 | 1.648 | 1.620 |
| Parakeet (source order) | 5.728 | 2.019 | 0.562 | 0.138 |
| JAX jit (factored) | 0.108 | 0.739 | 0.139 | 0.045 |
| PyTorch (factored) | 0.066 | 0.105 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.036 | 0.408 | 0.725 |
| Numba (parallel) | — | 0.029 | — | 0.817 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,295.891 | 346.367 | 1,642.257 | 0 | 0 |
    | Parakeet (source order) | A100 | 232.946 | 319.793 | 552.739 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,617.329 | 0.000 | 1,617.329 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 134.047 | 0.000 | 134.047 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.565 | 6.033 | 1.313 | 0.401 |
| Parakeet (separate projections) | 1.565 | 6.074 | 1.861 | 0.137 |
| JAX jit (factored) | 1.584 | 23.178 | 7.657 | 0.095 |
| PyTorch (factored) | 1.294 | 12.685 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.342 | 12.553 | 0.666 | 0.760 |
| Numba (factored) | — | 19.285 | — | 0.486 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 377.064 | 797.408 | 1,174.472 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 432.027 | 1,415.106 | 1,847.133 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 387.460 | 0.000 | 387.460 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 125.591 | 0.000 | 125.591 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.197 | Not run on this backend | 0.336 | — |
| Parakeet (NVRTC) | 0.206 | Not run on this backend | 0.121 | — |
| JAX jit | 0.208 | 0.514 | 0.154 | 0.016 |
| PyTorch (eager) | 0.293 | 7.575 | 0.014 | 0.008 |
| PyTorch (torch.compile) | 0.107 | 0.522 | 0.552 | 0.812 |
| Parakeet (CPU) | Not run on this backend | 0.612 | — | 0.269 |
| Numba (parallel) | — | 7.166 | — | 0.629 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 191.437 | 141.181 | 332.619 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.970 | 102.065 | 118.036 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 265.971 | 0.000 | 265.971 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.000 | 19.586 | 1.070 | 0.694 |
| JAX jit (sorted segment reductions) | 1.219 | 46.516 | 0.399 | 0.283 |
| PyTorch (scatter_reduce + autograd) | 1.660 | 40.306 | 0.136 | 0.099 |
| Numba (parallel) | — | 7.545 | — | 1.538 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 643.521 | 411.193 | 1,054.714 | 0 | 0 |
    | Parakeet | 32-core CPU | 526.201 | 0.000 | 526.201 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.402 | 4.092 | 0.389 | 0.005 |
| JAX jit (rolling hyperplane JVP) | 4.976 | 35.442 | 0.149 | 0.139 |
| PyTorch (rolling hyperplane JVP) | 241.090 | 175.916 | 0.242 | 0.185 |
| Numba (parallel wavefront JVP) | — | 7.127 | — | 0.007 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 216.473 | 159.715 | 376.188 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.096 | 2.835 | 0.578 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.705 | 10.552 | 0.175 | 0.115 |
| PyTorch (rolling hyperplanes) | 120.855 | 87.149 | 0.218 | 0.093 |
| Numba (parallel wavefront) | — | 3.527 | — | 1.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 361.411 | 199.510 | 560.921 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.024 | 0.308 | 0.625 | 0.433 |
| Parakeet (Arrow input) | 20.383 | 7.310 | 0.460 | 0.276 |
| cuDF (GPU Categorical) | 4.194 | — | 0.037 | — |
| pandas Categorical | — | 1.202 | — | 0.004 |
| PyArrow (compute) | — | 372.860 | — | 0.389 |
| Polars (Categorical) | — | 5.505 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 464.608 | 125.853 | 590.461 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 300.231 | 125.682 | 425.913 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 326.949 | 0.000 | 326.949 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 263.168 | 0.000 | 263.168 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.137 | 0.460 | 0.208 | 0.106 |
| JAX jit (static dictionary) | 0.171 | 0.496 | 0.079 | 0.044 |
| PyTorch (static dictionary) | 0.085 | 2.848 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.079 | 5.028 | 2.975 | 2.152 |
| Numba (parallel) | — | 0.063 | — | 0.511 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 135.617 | 69.307 | 204.925 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 103.591 | 0.000 | 103.591 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.388 | 3.657 | 0.418 | 0.329 |
| JAX jit (packed gather) | 0.394 | 9.097 | 0.104 | 0.065 |
| PyTorch (packed gather) | 1.636 | 93.575 | 0.089 | 0.103 |
| PyTorch (torch.compile) | 0.282 | 2.460 | 3.131 | 2.041 |
| Numba (parallel) | — | 2.314 | — | 0.714 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 340.490 | 65.503 | 405.993 | 0 | 0 |
    | Parakeet | 32-core CPU | 215.512 | 0.000 | 215.512 | 0 | 0 |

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
| Parakeet | 0.321 | 2.262 | 2.539 | 0.772 |
| PyTorch matmul | 0.056 | 3,196.398 | 0.155 | 3.099 |
| torch.compile | 0.128 | 3,083.907 | 0.129 | 3.214 |
| JAX (jit) | 0.140 | 1.782 | 1.247 | 0.031 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 597.396 | 1,751.571 | 2,348.967 | 0 | 0 |
    | Parakeet | 32-core CPU | 767.214 | 0.000 | 767.214 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.325 | 0.762 | 2.385 | 0.568 |
| PyTorch matmul | 0.097 | 111.755 | 0.001 | 0.112 |
| torch.compile | 0.115 | 113.020 | 0.159 | 0.223 |
| JAX (jit) | 0.124 | 0.897 | 1.123 | 0.027 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 620.334 | 1,749.022 | 2,369.355 | 0 | 0 |
    | Parakeet | 32-core CPU | 564.637 | 0.000 | 564.637 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.337 | 2.690 | 2.437 | 0.216 |
| PyTorch matmul | 0.050 | 3.466 | 0.131 | 0.011 |
| torch.compile | 0.106 | 2.782 | 0.124 | 0.091 |
| JAX (jit) | 0.144 | 1.125 | 1.262 | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 310.399 | 1,981.410 | 2,291.808 | 0 | 0 |
    | Parakeet | 32-core CPU | 211.368 | 0.000 | 211.368 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.334 | 0.521 | 2.345 | 0.409 |
| PyTorch matmul | 0.095 | 0.323 | 0.001 | 0.001 |
| torch.compile | 0.112 | 0.360 | 0.152 | 0.105 |
| JAX (jit) | 0.146 | 0.573 | 0.988 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 340.265 | 1,995.595 | 2,335.860 | 0 | 0 |
    | Parakeet | 32-core CPU | 406.960 | 0.000 | 406.960 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.838 | 3.907 | 0.003 | 0.379 |
| PyTorch eager | 0.514 | 5.726 | 0.001 | 0.004 |
| torch.compile | 0.449 | 1.479 | 1.355 | 1.611 |
| JAX (jit value_and_grad) | 0.267 | 2.700 | 0.201 | 0.072 |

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
| Parakeet (native module) | 6.972 | 18.235 | 10.602 | 5.133 |
| PyTorch eager | 7.004 | 10.241 | 0.009 | 0.011 |
| torch.compile | 2.910 | 4.606 | 5.332 | 3.595 |
| JAX (jit value_and_grad) | 1.225 | 19.107 | 60.204 | 0.669 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 2,441.554 | 2,441.554 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.496 | 2.515 | 2.362 | 0.754 |
| PyTorch eager | 0.251 | 0.736 | 0.082 | 0.005 |
| torch.compile | 0.274 | 0.854 | 4.064 | 2.954 |
| JAX (jit) | 0.381 | 0.992 | 8.880 | 0.036 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,634.583 | 626.250 | 2,260.833 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 639.546 | 0.000 | 639.546 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.668 | 6.019 | 0.829 | 0.611 |
| Parakeet (resident arrays) | 0.284 | 5.818 | 0.255 | 0.360 |
| xarray with CuPy | 0.775 | — | 0.296 | — |
| JAX (jit) | 0.265 | 35.351 | 0.430 | 0.084 |
| PyTorch (eager) | 0.488 | 12.732 | 0.041 | 0.017 |
| PyTorch (torch.compile) | 0.109 | 0.912 | 4.129 | 2.301 |
| xarray with NumPy | — | 68.814 | — | 0.071 |
| Numba (parallel) | — | 4.075 | — | 0.857 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 468.450 | 331.247 | 799.697 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 251.040 | 0.407 | 251.447 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 489.927 | 0.000 | 489.927 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 352.933 | 0.000 | 352.933 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.885 | 2.022 | 0.911 | 0.572 |
| Parakeet (resident arrays) | 0.195 | 0.150 | 0.338 | 0.207 |
| xarray with CuPy | 1.382 | — | 0.160 | — |
| JAX (jit) | 0.175 | 1.301 | 0.279 | 0.037 |
| PyTorch (eager) | 0.142 | 0.671 | 0.077 | 0.002 |
| PyTorch (torch.compile) | 0.060 | 0.853 | 1.221 | 0.819 |
| xarray with NumPy | — | 29.275 | — | 0.042 |
| Numba (parallel) | — | 0.022 | — | 0.575 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 388.728 | 513.262 | 901.991 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 186.296 | 147.807 | 334.103 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 565.602 | 0.000 | 565.602 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 205.314 | 0.000 | 205.314 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.462 | 0.554 | 0.447 | 0.273 |
| CuPy sparse | 1.140 | — | 0.904 | — |
| PyTorch (sparse CSR) | 0.328 | 0.434 | 0.079 | 0.004 |
| JAX (jit segment_sum) | 1.067 | 27.364 | 0.131 | 0.091 |
| SciPy sparse | — | 44.028 | — | 0.046 |
| Numba (parallel) | — | 0.331 | — | 1.111 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 292.298 | 147.815 | 440.114 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 269.979 | 0.000 | 269.979 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.585 | 1.425 | 0.614 | 0.327 |
| CuPy | 2.288 | — | 1.826 | — |
| Parakeet (Arrow batch to result) | 6.695 | 4.312 | 0.010 | 0.005 |
| PyTorch (eager) | 1.131 | 2.216 | 0.116 | 0.008 |
| JAX (jit) | 0.255 | 2.156 | 0.372 | 0.166 |
| NumPy | — | 4.397 | — | 0.008 |
| Numba (parallel) | — | 3.076 | — | 1.386 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 339.338 | 265.323 | 604.662 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 320.235 | 0.000 | 320.235 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.222 | 4.828 | 4.689 | 1.025 |
| CuPy | 1.892 | — | 0.911 | — |
| PyTorch (unique + bincount) | 2.330 | 4.871 | 0.140 | 0.009 |
| JAX (jit sort + segment_sum) | 1.662 | 8.009 | 0.146 | 0.089 |
| NumPy | — | 36.252 | — | 0.041 |
| Numba (parallel) | — | 0.299 | — | 2.112 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 781.882 | 576.080 | 1,357.962 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 897.785 | 0.000 | 897.785 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.334 | 1.324 | 2.202 | 1.058 |
| CuPy | 1.056 | — | 1.734 | — |
| PyTorch (eager) | 0.676 | 18.601 | 0.188 | 0.018 |
| JAX (jit) | 9.011 | 13.830 | 1.770 | 0.674 |
| NumPy | — | 65.180 | — | 0.069 |
| Numba (parallel) | — | 0.375 | — | 1.674 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,124.040 | 1,054.106 | 2,178.146 | 0 | 0 |
    | Parakeet | 32-core CPU | 946.172 | 0.000 | 946.172 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.380 | 1.295 | 0.939 | 0.699 |
| CuPy | 0.539 | — | 1.065 | — |
| PyTorch (autograd) | 1.096 | 1.093 | 0.109 | 0.004 |
| JAX (jit value_and_grad) | 0.189 | 0.512 | 0.232 | 0.074 |
| NumPy | — | 2.969 | — | 0.003 |
| Numba (parallel) | — | 0.066 | — | 1.379 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 460.734 | 470.822 | 931.555 | 0 | 0 |
    | Parakeet | 32-core CPU | 694.547 | 0.000 | 694.547 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.217 | 0.748 | 1.562 | 0.490 |
| CuPy | 0.332 | — | 0.337 | — |
| PyTorch (eager) | 0.243 | 0.566 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.077 | 11.996 | 3.962 | 2.330 |
| JAX (jit) | 0.153 | 0.464 | 0.091 | 0.047 |
| NumPy | — | 1.920 | — | 0.002 |
| Numba (parallel) | — | 0.044 | — | 0.641 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,396.143 | 160.392 | 1,556.536 | 2 | 0 |
    | Parakeet | 32-core CPU | 487.035 | 0.000 | 487.035 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.404 | 1.555 | 1.012 | 0.738 |
| CuPy | 0.965 | — | 0.002 | — |
| PyTorch (autograd) | 1.329 | 1.703 | 0.002 | 0.120 |
| JAX (jit value_and_grad) | 0.224 | 1.069 | 0.167 | 0.084 |
| NumPy | — | 5.560 | — | 0.006 |
| Numba (parallel) | — | 0.083 | — | 1.108 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 621.240 | 382.473 | 1,003.713 | 5 | 0 |
    | Parakeet | 32-core CPU | 733.840 | 0.000 | 733.840 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.216 | 0.386 | 1.147 | 0.231 |
| CuPy | 0.132 | — | 0.352 | — |
| PyTorch (eager) | 0.111 | 0.296 | 0.002 | 0.074 |
| PyTorch (torch.compile) | 0.112 | 0.079 | 0.716 | 0.705 |
| JAX (jit) | 0.155 | 0.133 | 0.414 | 0.036 |
| NumPy | — | 1.625 | — | 0.002 |
| Numba (parallel) | — | 23.996 | — | 2.595 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 333.923 | 724.517 | 1,058.440 | 0 | 0 |
    | Parakeet | 32-core CPU | 228.313 | 0.000 | 228.313 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.358 | 0.026 | 0.250 | 0.140 |
| RDKit bulk (CPU) | 0.140 | 0.092 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.311 | 0.394 | 0.034 | 0.001 |
| PyTorch (torch.compile) | 0.060 | 0.079 | 0.805 | 0.952 |
| JAX (jit popcount) | 0.148 | 0.032 | 0.086 | 0.052 |
| Numba (parallel) | — | 0.015 | — | 0.525 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 167.715 | 78.697 | 246.412 | 0 | 0 |
    | Parakeet | 32-core CPU | 138.172 | 0.000 | 138.172 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.853 | 30.008 | 0.053 | 0.034 |
| RDKit parse and bulk (CPU) | 30.414 | 19.251 | 0.030 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.8/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.247 | 1.943 | 0.595 | 0.421 |
| JAX ragged_dot | 1.074 | 31.926 | 7.271 | 0.081 |
| PyTorch (grouped matmul) | 1.875 | 2.186 | 0.032 | 0.012 |
| Numba (parallel) | — | 2.806 | — | 0.802 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 431.382 | 151.124 | 582.506 | 0 | 0 |
    | Parakeet | 32-core CPU | 287.340 | 0.000 | 287.340 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.207 | 0.271 | 0.253 | 0.156 |
| CuPy | 0.583 | — | 0.643 | — |
| PyTorch (eager) | 0.455 | 8.573 | 0.110 | 0.009 |
| PyTorch (torch.compile) | 0.333 | 5.672 | 3.386 | 2.439 |
| JAX (jit) | 0.289 | 4.773 | 0.122 | 0.059 |
| NumPy | — | 14.142 | — | 0.017 |
| Numba (parallel) | — | 0.125 | — | 0.590 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 181.542 | 66.758 | 248.300 | 0 | 0 |
    | Parakeet | 32-core CPU | 153.453 | 0.000 | 153.453 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.194 | 0.150 | 0.226 | 0.123 |
| CuPy | 0.394 | — | 0.214 | — |
| PyTorch (eager) | 0.287 | 5.453 | 0.014 | 0.005 |
| PyTorch (torch.compile) | 0.320 | 5.298 | 0.295 | 0.670 |
| JAX (jit) | 0.251 | 3.760 | 0.045 | 0.043 |
| NumPy | — | 6.115 | — | 0.007 |
| Numba (parallel) | — | 0.154 | — | 0.334 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 152.589 | 69.968 | 222.557 | 0 | 0 |
    | Parakeet | 32-core CPU | 121.028 | 0.000 | 121.028 | 0 | 0 |

<!-- end measurements -->
