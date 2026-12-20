# Release benchmarks

<a id="overview"></a>

Parakeet v1.54.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.54.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## Contents

| Category | Benchmarks |
|---|---|
| **Core array, ML &amp; attention** | [1. Exact 1-NN](#exact-1-nn-search) · [2. Gaussian / RBF](#gaussian-rbf-kernel-regression) · [3. Causal attention](#causal-self-attention) · [4. GBDT &amp; trees](#gbdt-histogram-split-and-decision-tree-training) · [5. Linear cross-entropy](#linear-cross-entropy) · [6. nanoGPT &amp; CUDA compilers](#end-to-end-nanogpt-training-nvidia-a100) · [22. PyTorch across compilers](#22-one-pytorch-function-across-compilers) |
| **Scientific, numerical &amp; graph** | [7. 2D bilateral filter](#2d-bilateral-image-filter) · [8. Sinkhorn OT](#sinkhorn-optimal-transport) · [9. Lorenz-63 RK4](#lorenz-63-rk4-chaotic-ode-ensemble) · [10. L2 logistic regression](#l2-regularized-logistic-regression) · [11. Sparse graph &amp; sequence DP](#sparse-graph-and-sequence-dynamic-programming) · [12. Scientific computing (Numba suite)](#scientific-computing-numba-benchmark-suite-32-core-cpu) · [19. N-D causal wavefronts](#19-n-dimensional-causal-wavefronts) |
| **Algebraic, ragged &amp; irregular** | [17. Distributive index-network planning](#17-distributive-index-network-planning) · [18. Nested CSR log pooling](#18-nested-csr-log-pooling-and-gradient) · [25. Typed posting indexes](#25-typed-posting-indexes) · [27. Irregular histories, tokens &amp; grouped products](#27-irregular-histories-token-counts-and-grouped-products) |
| **Bioinformatics &amp; atomistic** | [13. Bioinformatics &amp; structural biology](#bioinformatics-and-structural-biology-32-core-cpu) · [21. Sub-byte sequence indexing](#21-sub-byte-sequence-indexing) · [24. Sparse products &amp; alignment coverage](#24-sparse-products-and-alignment-coverage) · [26. Periodic atomistic &amp; molecular](#26-periodic-atomistic-and-molecular-workloads) |
| **Tabular, pandas &amp; labeled arrays** | [14. Tabular / pandas &amp; idiomatic Python](#tabular-pandas-and-idiomatic-python-styles) · [20. Dictionary label comparisons](#20-dictionary-label-comparisons) · [23. Labeled climate arrays](#23-labeled-climate-arrays) |
| **Compile times &amp; methodology** | [15. Cold compile times](#cold-compile-times-first-call-vs-warmed-runtime) · [16. Unified suite, methodology &amp; raw data](#hardware-methodology-and-raw-data) |

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.385 | 436.835 | 1.768 | 1.019 |
| Parakeet (comprehension) | 31.430 | 434.131 | 0.531 | 0.731 |
| Parakeet (par.* combinators) | 31.370 | 432.870 | 1.252 | 0.732 |
| Parakeet (par.map) | 31.375 | 433.027 | 0.544 | 0.729 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.381 | — | 0.209 | — |
| torch.compile | 18.714 | — | 8.777 | — |
| torch.compile (broadcast) | 75.200 | — | 6.854 | — |
| JAX jit | 130.405 | — | 0.500 | — |
| JAX jit (blocked GEMM) | 26.439 | 511.482 | 2.541 | 0.576 |
| Faiss (IndexFlatL2) | 19.553 | 244.766 | 0.086 | 0.420 |
| PyKeOps | 43.096 | 1,310.833 | 0.189 | 5.040 |
| Numba (parallel) | — | 1,900.795 | — | 3.065 |
| SciPy (cKDTree) | — | 3,872.322 | — | 4.205 |
| scikit-learn (brute) | — | 4,000.931 | — | 4.000 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 1,046.241 | 653.906 | 1,700.147 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 493.327 | 1.395 | 494.722 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 575.320 | 640.179 | 1,215.499 | 0 | 0 |
    | Parakeet (par.map) | A100 | 506.735 | 1.301 | 508.036 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 402.118 | 0.000 | 402.118 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 292.691 | 0.000 | 292.691 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 296.066 | 0.000 | 296.066 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 290.525 | 0.000 | 290.525 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.595 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.654 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.610 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.741 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.281 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.705 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.400 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.779 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.964 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.019 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.691 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.973 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 66.670 | 844.383 | 2.751 | 1.672 |
| Parakeet (par.nn helpers) | 66.651 | 844.829 | 0.623 | 1.474 |
| Parakeet (comprehension) | 66.697 | 844.387 | 1.557 | 1.610 |
| Parakeet (par.* combinators) | 66.643 | 829.828 | 0.524 | 1.526 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 104.060 | — | 0.112 | — |
| torch.compile | 40.359 | — | 4.684 | — |
| torch.compile (broadcast) | 97.243 | — | 3.973 | — |
| JAX jit | 155.392 | — | 9.840 | — |
| JAX jit (blocked GEMM) | 55.648 | 1,487.797 | 2.356 | 1.709 |
| PyKeOps | 46.879 | 2,528.240 | 0.160 | 6.360 |
| Numba (parallel) | — | 2,827.184 | — | 3.942 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 551.367 | 2,110.065 | 2,661.432 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 549.790 | 1.066 | 550.856 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 500.737 | 986.369 | 1,487.106 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 452.033 | 1.070 | 453.103 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 810.779 | 0.000 | 810.779 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 626.671 | 0.000 | 626.671 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 724.655 | 0.000 | 724.655 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 689.306 | 0.000 | 689.306 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.706 | 404.463 | 4.755 | 1.042 |
| Parakeet (par.nn helpers) | 17.206 | 402.336 | 0.440 | 1.014 |
| Parakeet (par.* combinators) | 17.086 | 400.890 | 4.731 | 1.161 |
| CuPy | 129.230 | — | 5.776 | — |
| PyTorch SDPA | 12.686 | 24,533.618 | 0.021 | 26.273 |
| torch.compile | 12.809 | — | 0.136 | — |
| JAX jit | 26.413 | — | 4.520 | — |
| JAX jit (causal SDPA) | 26.407 | 2,750.822 | 0.700 | 2.397 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 489.076 | 4,239.144 | 4,728.220 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 414.343 | 3.550 | 417.893 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 599.427 | 4,104.773 | 4,704.200 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 607.281 | 0.000 | 607.281 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 608.450 | 0.000 | 608.450 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 756.321 | 0.000 | 756.321 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 17.212 | 4.766 | 0.549 | 0.257 |
| Parakeet (comprehension) | 13.415 | 5.192 | 0.369 | 0.245 |
| Parakeet (NumPy broadcast) | 13.437 | 4.981 | 0.328 | 0.250 |
| Parakeet (for loop) | 13.436 | 4.606 | 0.374 | 0.243 |
| CuPy | 26.416 | — | 1.060 | — |
| PyTorch (scatter_add) | 26.395 | 86.036 | 0.080 | 0.087 |
| torch.compile | 13.270 | — | 0.885 | — |
| JAX jit | 13.095 | — | 0.199 | — |
| JAX jit (segment sum) | 16.655 | 89.108 | 0.170 | 0.137 |
| Numba (parallel) | — | 20.054 | — | 1.306 |
| Numba (serial) | — | 52.979 | — | 0.608 |
| NumPy | — | 139.902 | — | 0.141 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 298.874 | 227.979 | 526.853 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 276.216 | 74.929 | 351.145 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 283.174 | 27.053 | 310.227 | 3 | 0 |
    | Parakeet (for loop) | A100 | 275.582 | 80.456 | 356.038 | 1 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 250.019 | 0.000 | 250.019 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 238.410 | 0.000 | 238.410 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 243.391 | 0.000 | 243.391 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 236.215 | 0.000 | 236.215 | 0 | 0 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 107.769 | Not run on this backend | 1.852 | — |
| Parakeet (BFS->DFS, CUDA) | 108.806 | Not run on this backend | 1.845 | — |
| XGBoost (CUDA hist, 1 tree) | 6.477 | — | 0.063 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 13.409 | — | 0.724 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 6.983 | — | 0.920 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.400 | — | 0.800 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 6.789 | — | 1.106 |
| scikit-learn (HistGB) | — | 164.238 | — | 0.194 |
| LightGBM (1 tree) | — | 2.875 | — | 0.701 |
| XGBoost (hist, 1 tree) | — | 1.939 | — | 0.343 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS, CUDA) | A100 | 872.214 | 263.145 | 1,135.360 | 0 | 0 |
    | Parakeet (BFS->DFS, CUDA) | A100 | 1,017.642 | 349.569 | 1,367.210 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 705.018 | 0.000 | 705.018 | 0 | 0 |
    | Parakeet (pure BFS, multicore) | 32-core CPU | 850.989 | 0.000 | 850.989 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 783.840 | 0.000 | 783.840 | 0 | 0 |
    | Parakeet (BFS->DFS, multicore) | 32-core CPU | 1,096.808 | 0.000 | 1,096.808 | 0 | 0 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 64.638 | Not run on this backend | 0.066 | — |
| Parakeet (BFS->DFS, CUDA) | 64.167 | Not run on this backend | 0.066 | — |
| XGBoost (CUDA hist, 1 tree) | 6.348 | — | 0.008 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.416 | — | 0.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.294 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.655 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.287 | — | 0.004 |
| scikit-learn (HistGB) | — | 159.898 | — | 0.161 |
| LightGBM (1 tree) | — | 3.896 | — | 0.017 |
| XGBoost (hist, 1 tree) | — | 1.786 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS, CUDA) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS, CUDA) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (pure BFS, multicore) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS, multicore) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.915 | 753.827 | 3.022 | 1.150 |
| Parakeet (par.nn helpers) | 38.888 | 753.654 | 0.270 | 1.150 |
| Parakeet (par.* combinators) | 39.019 | 753.477 | 0.722 | 1.259 |
| CuPy | 76.720 | — | 0.726 | — |
| PyTorch (cross_entropy) | 21.804 | 836.892 | 0.025 | 1.064 |
| torch.compile | 12.829 | — | 2.147 | — |
| JAX jit | 15.808 | — | 5.333 | — |
| JAX jit (blocked logsumexp) | 26.125 | 909.078 | 2.297 | 1.205 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,547.671 | 420.524 | 2,968.195 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 227.020 | 0.822 | 227.842 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 269.228 | 409.660 | 678.888 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 392.310 | 0.000 | 392.310 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 393.998 | 0.000 | 393.998 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 504.423 | 0.000 | 504.423 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/nanogpt_bench.py#L607)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.963 | 11.723 | 0.460 | 0.244 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.164 | 17.304 | 9.224 | 6.720 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.616 | 18.439 | 6.553 | 7.032 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 1.920 | Not run on this backend | 10.220 | — | 7.6e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.298 | Not run on this backend | 7.460 | — | 7.7e-05 | — | 110 |
| torch.compile FP32 | 4.235 | 8.475 | 15.841 | 18.427 | 5.9e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.363 | — | 7.629 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.739 | — | 9.846 | — | 6.7e-05 | — | — |
| JAX jit FP32 | 2.363 | 12.536 | 58.014 | 0.584 | 1.4e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.796 | — | 19.518 | — | 7.1e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,305.557 | 3,739.222 | 9,044.779 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,640.524 | 1,736.257 | 6,376.782 | 20 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,298.057 | 7,750.918 | 10,048.975 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,545.429 | 4,741.630 | 7,287.059 | 50 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 6,673.104 | 0.000 | 6,673.104 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 6,984.445 | 0.000 | 6,984.445 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 15.701 | 66.668 | 0.476 | 0.097 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.983 | 92.977 | 12.124 | 10.370 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.384 | 94.011 | 8.566 | 10.611 | 1.5e-07 | 1.8e-07 | 192 |
| Parakeet NumPy functional TF32 | 5.627 | Not run on this backend | 13.876 | — | 7.8e-05 | — | 190 |
| Parakeet par.nn.Module TF32 | 6.053 | Not run on this backend | 8.673 | — | 7.8e-05 | — | 199 |
| torch.compile FP32 | 8.661 | 49.220 | 14.377 | 8.355 | 1.7e-07 | 1.2e-07 | — |
| torch.compile TF32 | 6.955 | — | 9.337 | — | 7.6e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.120 | — | 9.249 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.562 | 116.097 | 81.347 | 1.170 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.868 | — | 25.924 | — | 7.7e-05 (1 outlier leaf) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,146.746 | 4,632.152 | 11,778.898 | 0 | 1 |
    | Parakeet par.nn.Module FP32 | A100 | 6,188.361 | 2,077.489 | 8,265.850 | 26 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,727.081 | 9,838.863 | 13,565.944 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,366.997 | 5,016.531 | 8,383.528 | 71 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,218.697 | 0.000 | 10,218.697 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 10,465.030 | 0.000 | 10,465.030 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.757 | 432.049 | 0.508 | 0.638 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 48.165 | 392.064 | 13.918 | 13.751 | 1.7e-07 | 1.4e-07 | 280 |
| Parakeet par.nn.Module FP32 | 49.050 | 400.345 | 10.758 | 15.218 | 1.7e-07 | 1.4e-07 | 261 |
| Parakeet NumPy functional TF32 | 16.890 | Not run on this backend | 10.139 | — | 8.2e-05 (4 outlier leaves) | — | 264 |
| Parakeet par.nn.Module TF32 | 17.863 | Not run on this backend | 8.427 | — | 8.2e-05 (6 outlier leaves) | — | 278 |
| torch.compile FP32 | 45.711 | 257.444 | 18.462 | 11.268 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.952 | — | 14.192 | — | 8.1e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.482 | — | 11.341 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.495 | 525.757 | 82.310 | 1.465 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 20.454 | — | 27.865 | — | 8.1e-05 (4 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 8,598.469 | 4,709.790 | 13,308.259 | 0 | 1 |
    | Parakeet par.nn.Module FP32 | A100 | 7,589.480 | 2,702.815 | 10,292.295 | 26 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,606.195 | 5,064.466 | 9,670.661 | 0 | 3 |
    | Parakeet par.nn.Module TF32 | A100 | 4,455.870 | 3,251.994 | 7,707.863 | 71 | 5 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,232.856 | 0.000 | 13,232.856 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 14,748.286 | 0.000 | 14,748.286 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.54.0/parakeet/backends/cuda.py#L1107) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/nanogpt_bench.py#L825)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 15.671 | 0.474 |
| Parakeet TF32 PTX | 5.396 | 19.592 |
| Parakeet TF32 NVRTC | 5.647 | 11.544 |
| Parakeet TF32 nvcc | 5.728 | 17.174 |
| torch.compile FP32 | 8.633 | 14.805 |
| torch.compile TF32 | 7.072 | 9.665 |
| torch.compile SDPA TF32 | 7.363 | 8.965 |
| JAX jit FP32 | 11.205 | 81.305 |
| JAX jit TF32 | 5.903 | 26.049 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet TF32 PTX | A100 | 7,343.020 | 11,917.021 | 19,260.041 | 0 | 0 |
    | Parakeet TF32 NVRTC | A100 | 6,311.667 | 4,676.600 | 10,988.267 | 0 | 0 |
    | Parakeet TF32 nvcc | A100 | 6,399.699 | 10,455.890 | 16,855.589 | 0 | 0 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 19.728 | 1,518.440 | 0.673 | 2.443 |
| Parakeet (2D comprehension) | 15.787 | 1,458.154 | 0.438 | 1.672 |
| PyTorch (CUDA eager) | 377.153 | — | 0.424 | — |
| PyTorch (CUDA torch.compile) | 17.616 | — | 197.970 | — |
| JAX (CUDA jit) | 44.649 | — | 8.388 | — |
| Numba (parallel) | — | 1,144.735 | — | 1.984 |
| PyTorch (shifted stencil) | — | 17,631.949 | — | 16.434 |
| JAX (jit shifted stencil) | — | 4,309.543 | — | 3.785 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 473.082 | 167.066 | 640.148 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 257.926 | 161.607 | 419.533 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 915.477 | 0.000 | 915.477 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 227.469 | 0.000 | 227.469 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.167 | 455.740 | 2.765 | 1.314 |
| Parakeet (online parfor, O(N) mem) | 847.328 | 703.138 | 1.432 | 1.508 |
| PyTorch (CUDA eager) | 54.533 | — | 0.306 | — |
| PyTorch (CUDA torch.compile) | 17.162 | — | 25.682 | — |
| JAX (CUDA jit) | 14.275 | — | 5.171 | — |
| SciPy (cdist + logsumexp) | — | 25,425.323 | — | 25.528 |
| Numba (parallel online) | — | 1,180.953 | — | 2.492 |
| PyTorch (cdist + logsumexp) | — | 2,072.394 | — | 2.136 |
| JAX (jit + logsumexp) | — | 443.744 | — | 0.511 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,630.599 | 1,109.828 | 2,740.427 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 371.786 | 207.193 | 578.978 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 853.003 | 0.000 | 853.003 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 793.997 | 0.000 | 793.997 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.479 | 123.064 | 0.309 | 0.311 |
| Parakeet (NumPy vectorized) | 9.887 | 124.101 | 1.011 | 0.418 |
| PyTorch (CUDA eager) | 1,027.552 | — | 1.028 | — |
| JAX (CUDA jit) | 41.342 | — | 0.216 | — |
| NumPy (vectorized RK4) | — | 70,766.679 | — | 70.356 |
| Numba (parallel) | — | 732.988 | — | 1.218 |
| PyTorch (vectorized RK4) | — | 4,767.566 | — | 4.715 |
| JAX (jit + fori_loop) | — | 8,297.962 | — | 8.460 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 194.398 | 99.623 | 294.021 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 839.166 | 157.296 | 996.463 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 179.595 | 0.000 | 179.595 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 291.714 | 0.000 | 291.714 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 804.024 | 231.443 | 1.672 | 0.614 |
| Parakeet (par.value_and_grad) | 81.141 | 234.040 | 0.793 | 0.660 |
| Parakeet (closed-form grad) | 81.704 | 235.918 | 0.622 | 0.610 |
| PyTorch (CUDA autograd) | 42.140 | — | 0.108 | — |
| JAX (CUDA jit + value_and_grad) | 37.493 | — | 0.506 | — |
| NumPy (vectorized GD) | — | 706.013 | — | 0.829 |
| Numba (parallel) | — | 201.476 | — | 1.267 |
| PyTorch (autograd GD) | — | 299.018 | — | 0.306 |
| JAX (jit + value_and_grad) | — | 2,410.379 | — | 2.501 |
| scikit-learn (L-BFGS solver) | — | 257.226 | — | 0.257 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 403.486 | 381.676 | 785.162 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 406.006 | 296.965 | 702.971 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 345.070 | 187.447 | 532.517 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 347.837 | 0.000 | 347.837 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 425.762 | 0.000 | 425.762 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 372.040 | 0.000 | 372.040 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.391 | 8.082 | 0.365 | 0.447 |
| JAX (sorted segment sum) | 6.587 | — | 0.208 | — |
| Parakeet (comprehension) | Not run on this backend | 8.651 | — | 0.219 |
| Parakeet (loop, 1T) | Not run on this backend | 7.905 | — | 0.230 |
| SciPy (scipy.sparse CSR) | — | 59.870 | — | 0.064 |
| Numba (parallel) | — | 4.446 | — | 1.620 |
| PyTorch (sparse CSR mm) | — | 8.899 | — | 0.012 |
| JAX (jit segment_sum) | — | 132.087 | — | 0.235 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 259.697 | 92.946 | 352.643 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 332.870 | 0.000 | 332.870 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 209.075 | 0.000 | 209.075 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 219.670 | 0.000 | 219.670 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.690 | 2.240 | 0.597 | 0.190 |
| JAX (batched anti-diagonals) | 4.735 | — | 0.154 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.578 | — | 0.227 |
| Numba (parallel) | — | 1.691 | — | 0.702 |
| NumPy (anti-diagonal batched) | — | 543.947 | — | 0.539 |
| PyTorch (anti-diagonal batched) | — | 133.984 | — | 0.133 |
| JAX (vmap + lax.scan) | — | 94.706 | — | 0.343 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 316.326 | 275.003 | 591.329 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 186.024 | 0.000 | 186.024 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 171.940 | 0.000 | 171.940 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.191 | 0.633 | 0.758 | 0.246 |
| JAX (jit + lax.scan) | 3.607 | 42.389 | 0.171 | 0.189 |
| NumPy (batched vectorized) | — | 470.557 | — | 0.483 |
| Numba (parallel) | — | 5.969 | — | 1.027 |
| PyTorch (batched vectorized) | — | 48.513 | — | 0.176 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 366.701 | 383.302 | 750.002 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 243.561 | 0.000 | 243.561 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.185 | 6.338 | 0.472 | 2.025 |
| Parakeet (par.map) | 0.179 | Not run on this backend | 0.271 | — |
| Parakeet (comprehension) | 0.182 | 3.365 | 0.262 | 0.131 |
| PyTorch (torch.compile) | 0.188 | — | 4.066 | — |
| PyTorch (eager) | 0.758 | — | 0.052 | — |
| JAX (jit) | 0.287 | — | 0.202 | — |
| Parakeet (par operators) | Not run on this backend | 3.423 | — | 0.130 |
| Parakeet (loop, 1T) | Not run on this backend | 3.418 | — | 0.131 |
| NumPy (broadcast) | — | 113.224 | — | 0.140 |
| Numba (parallel) | — | 7.043 | — | 1.601 |
| Numba (1T) | — | 85.317 | — | 0.297 |
| PyTorch (CPU) | — | 339.185 | — | 0.351 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 348.521 | 112.640 | 461.161 | 0 | 0 |
    | Parakeet (par.map) | A100 | 167.981 | 99.552 | 267.533 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 161.974 | 96.724 | 258.698 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,910.966 | 0.000 | 1,910.966 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 123.328 | 0.000 | 123.328 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 124.973 | 0.000 | 124.973 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 126.247 | 0.000 | 126.247 | 0 | 0 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.180 | Not run on this backend | 0.241 | — |
| Parakeet (comprehension) | 0.190 | 3.571 | 0.278 | 0.124 |
| JAX (jit) | 4.396 | — | 0.095 | — |
| Parakeet (par operators) | Not run on this backend | 3.575 | — | 0.125 |
| Parakeet (loop, 1T) | Not run on this backend | 105.933 | — | 0.202 |
| NumPy (vectorized) | — | 1,265.999 | — | 1.293 |
| Numba (parallel) | — | 7.584 | — | 0.472 |
| Numba (1T) | — | 101.242 | — | 0.266 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 153.050 | 85.072 | 238.121 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 189.217 | 85.206 | 274.423 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 119.568 | 0.000 | 119.568 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 119.171 | 0.000 | 119.171 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 94.505 | 0.000 | 94.505 | 0 | 0 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.265 | Not run on this backend | 0.500 | — |
| Parakeet (NumPy) | 0.266 | 0.794 | 0.439 | 0.203 |
| Parakeet (comprehension) | 0.264 | 0.771 | 0.549 | 0.169 |
| PyTorch (torch.compile) | 0.567 | — | 1.165 | — |
| JAX (jit) | 0.481 | — | 2.037 | — |
| Parakeet (par operators) | Not run on this backend | 0.397 | — | 0.262 |
| Parakeet (loop, 1T) | Not run on this backend | 20.766 | — | 0.234 |
| NumPy (broadcast) | — | 849.859 | — | 0.848 |
| Numba (parallel) | — | 2.001 | — | 0.413 |
| PyTorch (broadcast) | — | 145.050 | — | 0.143 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 227.591 | 268.376 | 495.967 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 199.242 | 235.513 | 434.756 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 306.574 | 238.692 | 545.266 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 259.442 | 0.000 | 259.442 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 166.628 | 0.000 | 166.628 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 201.301 | 0.000 | 201.301 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 211.488 | 0.000 | 211.488 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.410 | 2.567 | 0.397 | 0.234 |
| Parakeet (par.parfor) | 0.373 | Not run on this backend | 0.349 | — |
| Parakeet (comprehension) | 0.378 | 2.524 | 0.359 | 0.274 |
| PyTorch (torch.compile) | 0.379 | — | 3.845 | — |
| JAX (jit) | 2.169 | — | 0.087 | — |
| Parakeet (par operators) | Not run on this backend | 2.553 | — | 0.259 |
| Parakeet (loop, 1T) | Not run on this backend | 5.780 | — | 0.218 |
| NumPy (slicing) | — | 36.685 | — | 0.036 |
| Numba (parallel) | — | 52.194 | — | 0.666 |
| PyTorch (conv2d) | — | 160.569 | — | 0.157 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 203.805 | 187.712 | 391.516 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 196.518 | 148.641 | 345.159 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 200.363 | 154.019 | 354.382 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 230.142 | 0.000 | 230.142 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 255.489 | 0.000 | 255.489 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 270.597 | 0.000 | 270.597 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 211.250 | 0.000 | 211.250 | 0 | 0 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.660 | Not run on this backend | 0.358 | — |
| JAX (associative_scan) | 1.153 | — | 1.024 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.560 | — | 0.177 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.593 | — | 0.324 |
| Parakeet (1T) | Not run on this backend | 27.638 | — | 0.319 |
| SciPy (lfilter) | — | 110.853 | — | 0.112 |
| Numba (1T) | — | 37.001 | — | 0.150 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 154.140 | 200.509 | 354.649 | 0 | 0 |
    | Parakeet (parallel scan) | 32-core CPU | 173.520 | 0.000 | 173.520 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 320.281 | 0.000 | 320.281 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 275.948 | 0.000 | 275.948 | 0 | 0 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.615 | 10.678 | 1.033 | 0.446 |
| Parakeet (comprehension) | 1.616 | 10.641 | 0.889 | 0.443 |
| PyTorch (torch.compile) | 0.773 | — | 2.015 | — |
| JAX (jit) | 0.923 | — | 0.424 | — |
| Parakeet (loop, 1T) | Not run on this backend | 81.088 | — | 0.327 |
| NumPy (matmul + add.at) | — | 134.474 | — | 0.142 |
| Numba (parallel) | — | 10.449 | — | 2.263 |
| PyTorch (cdist + scatter) | — | 115.228 | — | 0.119 |
| scikit-learn (KMeans, 1 iter) | — | 27.970 | — | 0.049 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 444.028 | 578.762 | 1,022.790 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 441.045 | 438.205 | 879.251 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 433.495 | 0.000 | 433.495 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 431.255 | 0.000 | 431.255 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 244.136 | 0.000 | 244.136 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.54.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.652 | Not run on this backend | 0.540 | — |
| Parakeet (Biotite sequences to score) | 11.526 | 2.348 | 0.721 | 0.367 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.451 | — | 0.270 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.922 | — | 0.697 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.204 | — | 0.572 |
| Biopython (C PairwiseAligner) | — | 13.163 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.385 | — | 0.022 |
| parasail (C SIMD) | — | 9.740 | — | 0.010 |
| Numba (parallel) | — | 0.333 | — | 1.121 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only, CUDA) | A100 | 346.046 | 179.303 | 525.349 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 472.471 | 229.754 | 702.225 | 0 | 0 |
    | Parakeet (score-only, multicore) | 32-core CPU | 267.627 | 0.000 | 267.627 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 694.908 | 0.000 | 694.908 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 552.581 | 0.000 | 552.581 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 363.024 | 0.000 | 363.024 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.568 | Not run on this backend | 0.646 | — |
| Parakeet (list[str] to result) | 2.202 | 0.675 | 0.641 | 0.218 |
| Parakeet (pandas Arrow strings to result) | 2.231 | 0.670 | 0.375 | 0.212 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.310 | — | 0.426 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.616 | — | 0.171 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.745 | — | 0.162 |
| edlib (C++ Myers) | — | 6.315 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.768 | — | 0.005 |
| Numba (parallel) | — | 0.142 | — | 1.723 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 447.621 | 185.283 | 632.904 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 377.914 | 255.050 | 632.965 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 365.253 | 0.982 | 366.235 | 2 | 0 |
    | Parakeet (Myers, multicore) | 32-core CPU | 325.577 | 0.000 | 325.577 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 164.515 | 0.000 | 164.515 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 157.542 | 0.000 | 157.542 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 215.646 | 0.000 | 215.646 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 209.184 | 0.000 | 209.184 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.205 | Not run on this backend | 1.094 | — |
| PyTorch (torch.compile float32) | 0.870 | — | 3.183 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.506 | — | 0.887 |
| Parakeet (tiled, 1T) | Not run on this backend | 33.091 | — | 0.315 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.576 | — | 0.173 |
| RDKit (C++ BulkTanimoto) | — | 285.638 | — | 0.284 |
| Numba (parallel) | — | 1.404 | — | 0.697 |
| SciPy (cdist jaccard) | — | 7,780.603 | — | 7.784 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 378.120 | 710.605 | 1,088.726 | 0 | 0 |
    | Parakeet (tiled, multicore) | 32-core CPU | 883.555 | 0.000 | 883.555 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 280.765 | 0.000 | 280.765 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 112.865 | 0.000 | 112.865 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.577 | Not run on this backend | 5.448 | — |
| Parakeet (comprehension) | 0.640 | Not run on this backend | 5.197 | — |
| Parakeet (Biotite atoms to result) | 2.293 | Not run on this backend | 5.134 | — |
| PyTorch (batched SVD) | 2.092 | 6.438 | 0.917 | 0.009 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.408 | — | 2.464 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.441 | — | 2.195 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.424 | — | 1.570 |
| NumPy (batched SVD) | — | 24.820 | — | 0.028 |
| Biotite (batched f32) | — | 22.724 | — | 0.024 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.182 | — | 2.461 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 2,061.886 | 3,363.155 | 5,425.041 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,841.814 | 3,333.111 | 5,174.924 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,818.440 | 3,286.276 | 5,104.716 | 0 | 0 |
    | Parakeet (par.map, multicore) | 32-core CPU | 2,461.975 | 0.000 | 2,461.975 | 0 | 0 |
    | Parakeet (comprehension, multicore) | 32-core CPU | 2,193.499 | 0.000 | 2,193.499 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,555.839 | 0.000 | 1,555.839 | 0 | 0 |
    | Parakeet (Biotite structures to result) | 32-core CPU | 2,455.900 | 0.000 | 2,455.900 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.435 | Not run on this backend | 0.307 | — |
| PyTorch (scatter_add) | 0.971 | — | 0.027 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 3.866 | — | 0.211 |
| Parakeet (scatter, 1T) | Not run on this backend | 36.581 | — | 0.174 |
| Parakeet (naive loop, 1T) | Not run on this backend | 23.494 | — | 0.158 |
| NumPy (6× bincount) | — | 44.726 | — | 0.051 |
| Numba (1T) | — | 17.448 | — | 0.217 |
| Numba (parallel) | — | 11.835 | — | 1.730 |
| PyTorch (scatter) | — | 18.103 | — | 0.016 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 234.925 | 67.324 | 302.250 | 0 | 0 |
    | Parakeet (scatter, multicore) | 32-core CPU | 204.726 | 0.000 | 204.726 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 131.927 | 0.000 | 131.927 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 129.319 | 0.000 | 129.319 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.133 | 0.656 | 0.535 | 0.265 |
| Parakeet (par.parfor) | 0.126 | 0.443 | 0.391 | 0.207 |
| Parakeet (NumPy) | 0.307 | 1.017 | 2.003 | 1.062 |
| Parakeet (Biotite atoms to result) | 2.754 | Not run on this backend | 2.307 | — |
| PyTorch (torch.compile) | 0.174 | — | 1.901 | — |
| JAX (jit) | 0.192 | — | 0.425 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.132 | — | 0.207 |
| NumPy (broadcast) | — | 36.127 | — | 0.045 |
| Biotite (dihedral) | — | 38.022 | — | 0.039 |
| Numba (parallel) | — | 0.360 | — | 0.815 |
| PyTorch (vectorized) | — | 5.948 | — | 0.007 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 1.494 | — | 1.144 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 364.266 | 164.241 | 528.506 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 257.179 | 128.274 | 385.453 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,455.159 | 534.189 | 1,989.348 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,565.611 | 722.951 | 2,288.562 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 205.023 | 0.000 | 205.023 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 262.057 | 0.000 | 262.057 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,059.367 | 0.000 | 1,059.367 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 193.784 | 0.000 | 193.784 | 0 | 0 |
    | Parakeet (Biotite backbone to result) | 32-core CPU | 1,140.437 | 0.000 | 1,140.437 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.937 | Not run on this backend | 0.580 | — |
| Parakeet (filter_pairs) | 1.885 | Not run on this backend | 0.610 | — |
| Parakeet (Biotite atoms to result) | 4.130 | 2.147 | 0.506 | 0.263 |
| PyTorch (cdist + nonzero) | 1.069 | — | 0.045 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.697 | — | 0.760 |
| Parakeet (filtered comprehension) | Not run on this backend | 0.990 | — | 0.218 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.836 | — | 0.205 |
| Parakeet (loop, 1T) | Not run on this backend | 18.302 | — | 0.203 |
| SciPy (cKDTree.query_pairs) | — | 5.357 | — | 0.006 |
| Biotite (CellList) | — | 6.550 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 4.191 | — | 0.958 |
| SciPy (cdist full matrix) | — | 104.567 | — | 0.108 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 271.041 | 302.408 | 573.450 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 321.604 | 281.648 | 603.252 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 314.418 | 182.004 | 496.422 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 758.413 | 0.000 | 758.413 | 0 | 0 |
    | Parakeet (filtered comprehension) | 32-core CPU | 215.520 | 0.000 | 215.520 | 0 | 0 |
    | Parakeet (par.filter_pairs) | 32-core CPU | 202.669 | 0.000 | 202.669 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 184.172 | 0.000 | 184.172 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 258.269 | 0.000 | 258.269 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 168.947 | 65.850 | 0.968 | 0.451 |
| Parakeet (FASTQ text pairs to result) | 208.130 | 76.425 | 0.915 | 0.420 |
| Parakeet (read comprehension) | Not run on this backend | 71.130 | — | 0.538 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 427.418 | — | 0.798 |
| Numba (parallel rolling) | — | 586.058 | — | 3.162 |
| Biotite (KmerAlphabet) | — | 4,021.104 | — | 4.112 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 464.120 | 227.643 | 691.764 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 475.595 | 172.405 | 647.999 | 4 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 361.025 | 0.000 | 361.025 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 447.192 | 0.000 | 447.192 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 311.351 | 0.000 | 311.351 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 356.965 | 0.000 | 356.965 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.442 | Not run on this backend | 1.043 | — |
| Parakeet (list[str] to result) | 8.232 | 1.482 | 0.305 | 0.133 |
| Parakeet (packed, multicore) | Not run on this backend | 0.543 | — | 0.470 |
| Parakeet (packed, 1T) | Not run on this backend | 10.164 | — | 0.392 |
| Numba (same unitig scoring, parallel) | — | 0.448 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 659.786 | 362.870 | 1,022.655 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 186.744 | 105.570 | 292.314 | 0 | 0 |
    | Parakeet (packed, multicore) | 32-core CPU | 464.988 | 0.000 | 464.988 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 378.317 | 0.000 | 378.317 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 128.798 | 0.000 | 128.798 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.075 | Not run on this backend | 1.090 | — |
| Parakeet (list[str] to abundance) | 28.917 | 17.305 | 1.070 | 0.702 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 5.798 | — | 0.630 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 97.261 | — | 0.617 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 77.176 | — | 0.568 |
| Numba (parallel EC + EM) | — | 9.300 | — | 3.952 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to abundance) | A100 | 786.491 | 260.427 | 1,046.919 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 807.746 | 202.528 | 1,010.274 | 11 | 0 |
    | Parakeet (rolling EC + EM, multicore) | 32-core CPU | 621.519 | 0.000 | 621.519 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 517.510 | 0.000 | 517.510 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 480.133 | 0.000 | 480.133 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 682.414 | 0.000 | 682.414 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.088 | 1.548 | 2.733 | 1.121 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.527 | — | 1.426 |
| Parakeet (1T) | Not run on this backend | 21.792 | — | 0.024 |
| Numba (parallel, 32T) | — | 41.973 | — | 9.874 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,876.831 | — | 1.884 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,704.142 | 656.032 | 2,360.174 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,315.095 | 0.000 | 1,315.095 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,114.399 | 0.000 | 1,114.399 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.716 | 1.271 | 1.420 | 0.648 |
| Parakeet (pandas, dense keys) | 2.758 | 1.453 | 0.741 | 0.485 |
| Parakeet (SeriesGroupBy .agg) | 2.696 | 1.417 | 0.621 | 0.377 |
| Parakeet (pandas, dynamic keys) | 4.430 | 2.299 | 1.426 | 0.646 |
| Parakeet (direct pd.DataFrame) | 5.141 | 2.735 | 0.873 | 0.554 |
| pandas (eager) | — | 14.558 | — | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 956.673 | 198.790 | 1,155.463 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 545.522 | 186.631 | 732.153 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 610.887 | 0.867 | 611.754 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 866.176 | 542.668 | 1,408.844 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 798.678 | 56.958 | 855.636 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 453.808 | 0.000 | 453.808 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 481.150 | 0.000 | 481.150 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 372.781 | 0.000 | 372.781 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 640.750 | 0.000 | 640.750 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 548.642 | 0.000 | 548.642 | 0 | 0 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.985 | 2.989 | 1.684 | 0.914 |
| Parakeet (direct pd.DataFrame) | 6.896 | 3.335 | 1.218 | 0.918 |
| pandas (eager) | — | 27.191 | — | 0.029 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,071.529 | 582.141 | 1,653.670 | 10 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,078.506 | 111.232 | 1,189.738 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 906.478 | 0.000 | 906.478 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 910.982 | 0.000 | 910.982 | 0 | 0 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.514 | 1.933 | 1.232 | 0.602 |
| Parakeet (direct pd.DataFrame) | 10.033 | 3.360 | 1.124 | 0.590 |
| pandas (eager) | — | 8.324 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,000.797 | 207.665 | 1,208.462 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,098.243 | 2.552 | 1,100.795 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 594.632 | 0.000 | 594.632 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 581.678 | 0.000 | 581.678 | 0 | 0 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.564 | 1.290 | 0.513 | 0.167 |
| Parakeet (direct pd.DataFrame) | 3.522 | 1.907 | 0.217 | 0.165 |
| pandas (eager) | — | 4.815 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 404.432 | 98.734 | 503.166 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 206.654 | 0.384 | 207.038 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 162.552 | 0.000 | 162.552 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 161.043 | 0.000 | 161.043 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.414 | 1.884 | 1.034 | 0.507 |
| Parakeet (direct pd.Series) | 4.686 | 2.002 | 0.486 | 0.449 |
| pandas (eager) | — | 22.599 | — | 0.029 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 410.597 | 607.426 | 1,018.023 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 413.144 | 58.572 | 471.716 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 501.202 | 0.000 | 501.202 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 442.471 | 0.000 | 442.471 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.038 | 4.527 | 0.873 | 0.270 |
| Parakeet (direct pd.Series) | 8.421 | 4.657 | 0.542 | 0.270 |
| pandas (eager) | — | 33.838 | — | 0.037 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 333.824 | 514.970 | 848.793 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 437.876 | 81.792 | 519.669 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 262.798 | 0.000 | 262.798 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 260.343 | 0.000 | 260.343 | 0 | 0 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.652 | 0.863 | 0.374 | 0.201 |
| Parakeet (direct pd.Series Arrow) | 2.886 | 1.034 | 0.447 | 0.201 |
| pandas (eager, object str) | — | 18.072 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.460 | — | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 235.193 | 130.546 | 365.739 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 438.240 | 0.453 | 438.694 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 198.115 | 0.000 | 198.115 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 198.246 | 0.000 | 198.246 | 0 | 0 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.384 | 5.746 | 0.744 | 0.302 |
| Parakeet (direct pd.Series Float64) | 11.485 | 6.465 | 0.393 | 0.303 |
| pandas (eager) | — | 22.832 | — | 0.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 578.126 | 146.708 | 724.834 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 372.785 | 0.341 | 373.126 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 294.099 | 0.000 | 294.099 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 292.870 | 0.000 | 292.870 | 0 | 0 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.316 | 1.380 | 0.336 | 0.212 |
| Parakeet (direct pd.DataFrame) | 3.087 | 1.753 | 0.232 | 0.211 |
| pandas (eager) | — | 19.126 | — | 0.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 224.586 | 104.191 | 328.778 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 224.160 | 0.383 | 224.544 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 208.022 | 0.000 | 208.022 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 207.900 | 0.000 | 207.900 | 0 | 0 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.734 | 0.197 | 0.234 | 0.134 |
| Python class + NumPy (eager) | — | 2.720 | — | 0.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 156.932 | 70.183 | 227.115 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 132.098 | 0.000 | 132.098 | 0 | 0 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.143 | 1.871 | 0.200 | 0.111 |
| Parakeet (Alphabet LUT) | 3.194 | 0.576 | 0.188 | 0.109 |
| Parakeet (loop) | 2.624 | Not run on this backend | 0.198 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.235 | — | 0.148 |
| NumPy (broadcast) | — | 7.607 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 131.194 | 54.610 | 185.804 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 128.203 | 53.690 | 181.893 | 0 | 0 |
    | Parakeet (loop) | A100 | 127.944 | 64.526 | 192.470 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 107.708 | 0.000 | 107.708 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 107.622 | 0.000 | 107.622 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 146.804 | 0.000 | 146.804 | 0 | 0 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.926 | 0.288 | 1.544 | 0.882 |
| pandas (eager) | — | 0.360 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas inputs) | A100 | 1,117.433 | 398.378 | 1,515.811 | 13 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 879.928 | 0.000 | 879.928 | 0 | 0 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.977 | 0.552 | 0.273 | 0.157 |
| pandas (eager) | — | 1.339 | — | 0.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas inputs) | A100 | 207.446 | 59.383 | 266.829 | 1 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 155.215 | 0.000 | 155.215 | 0 | 0 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.237 | 1.004 | 0.326 | 0.155 |
| pandas (eager) | — | 5.388 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas input) | A100 | 214.930 | 103.912 | 318.842 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 151.817 | 0.000 | 151.817 | 0 | 0 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.400 | 0.758 | 0.527 | 0.383 |
| pandas (eager) | — | 3.076 | — | 0.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native categorical input) | A100 | 393.588 | 111.811 | 505.399 | 0 | 0 |
    | Parakeet (native categorical input) | 32-core CPU | 379.787 | 0.000 | 379.787 | 0 | 0 |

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
| Parakeet (NumPy broadcast) | 0.224 | 0.501 |
| Parakeet (comprehension) | 0.172 | 0.288 |
| Parakeet (par.* combinators) | 0.177 | 0.295 |
| Parakeet (par.map) | 0.173 | 0.291 |
| Parakeet (for loop) | 0.170 | 0.295 |
| Numba (parallel) | 5.999 | 0.870 |
| Faiss (IndexFlatL2) | 0.044 | 0.001 |
| SciPy (cKDTree) | 2.166 | 0.003 |
| scikit-learn (brute) | 2.917 | 0.010 |
| PyKeOps | 0.063 | 3.781 |
| PyTorch (cdist) | 60.773 | 0.044 |
| NumPy | 7.095 | 0.010 |
| JAX jit (blocked GEMM) | 1.309 | 0.100 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 400.048 | 0.000 | 400.048 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 286.912 | 0.000 | 286.912 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 293.505 | 0.000 | 293.505 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 289.101 | 0.000 | 289.101 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 293.925 | 0.000 | 293.925 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.961 | 0.845 |
| Parakeet (par.nn helpers) | 0.913 | 0.624 |
| Parakeet (comprehension) | 0.976 | 0.729 |
| Parakeet (par.* combinators) | 0.935 | 0.696 |
| Parakeet (for loop) | 0.446 | 0.205 |
| Numba (parallel) | 5.997 | 1.137 |
| PyKeOps | 0.160 | 3.769 |
| SciPy (cdist) | 1.293 | 0.004 |
| PyTorch (cdist) | 74.997 | 0.095 |
| NumPy | 7.826 | 0.009 |
| JAX jit (blocked GEMM) | 0.504 | 0.057 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 842.664 | 0.000 | 842.664 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 621.811 | 0.000 | 621.811 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 726.777 | 0.000 | 726.777 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 693.841 | 0.000 | 693.841 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 203.161 | 0.000 | 203.161 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.887 | 0.039 |
| Parakeet (comprehension) | 0.960 | 0.002 |
| Parakeet (par.* combinators) | 0.871 | 0.002 |
| Parakeet (par.map) | 0.857 | 0.001 |
| Parakeet (for loop) | 0.859 | 0.001 |
| Numba (parallel) | 4.345 | 0.007 |
| Faiss (IndexFlatL2) | 0.802 | 0.011 |
| SciPy (cKDTree) | 9.835 | 0.010 |
| scikit-learn (brute) | 97.017 | 0.136 |
| PyKeOps | 5.995 | 0.006 |
| PyTorch (cdist) | 84.995 | 0.082 |
| NumPy | 302.051 | 0.305 |
| JAX jit (blocked GEMM) | 3.226 | 0.065 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 36.167 | 0.000 | 36.167 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.137 | 0.005 |
| Parakeet (par.nn helpers) | 3.141 | 0.004 |
| Parakeet (comprehension) | 3.116 | 0.004 |
| Parakeet (par.* combinators) | 3.126 | 0.004 |
| Parakeet (for loop) | 3.975 | 0.005 |
| Numba (parallel) | 12.860 | 0.011 |
| PyKeOps | 11.892 | 0.012 |
| SciPy (cdist) | 75.001 | 0.080 |
| PyTorch (cdist) | 89.475 | 0.161 |
| NumPy | 322.154 | 0.325 |
| JAX jit (blocked GEMM) | 3.973 | 0.102 |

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
| Parakeet (NumPy broadcast) | 0.997 | 0.603 |
| Parakeet (par.nn helpers) | 1.046 | 0.599 |
| Parakeet (par.* combinators) | 0.988 | 0.741 |
| PyTorch SDPA | 132.622 | 0.499 |
| NumPy | 4.139 | 0.040 |
| JAX jit (causal SDPA) | 0.954 | 0.107 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 600.206 | 0.000 | 600.206 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 596.921 | 0.000 | 596.921 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 738.435 | 0.000 | 738.435 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.565 | 0.397 |
| Parakeet (par.nn helpers) | 1.577 | 0.396 |
| Parakeet (par.* combinators) | 1.588 | 0.511 |
| PyTorch (cross_entropy) | 0.121 | 0.011 |
| NumPy | 2.076 | 0.003 |
| JAX jit (blocked logsumexp) | 1.691 | 0.114 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 393.986 | 0.000 | 393.986 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 393.246 | 0.000 | 393.246 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 507.569 | 0.000 | 507.569 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.361 | 0.253 |
| Parakeet (comprehension) | 0.367 | 0.238 |
| Parakeet (NumPy broadcast) | 0.373 | 0.246 |
| Parakeet (for loop) | 0.357 | 0.241 |
| Numba (parallel) | 0.086 | 1.486 |
| Numba (serial) | 0.291 | 0.298 |
| PyTorch (scatter_add) | 0.502 | 0.001 |
| NumPy | 0.730 | 0.001 |
| JAX jit (segment sum) | 0.414 | 0.060 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 250.737 | 0.000 | 250.737 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 235.990 | 0.000 | 235.990 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 243.830 | 0.000 | 243.830 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 239.340 | 0.000 | 239.340 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.54.0 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`6a9ec5fffb9d`](https://github.com/iskandr/parakeet/commit/6a9ec5fffb9daea6b8d9a046546dd4c5020f49aa).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-40GB · GCP `a2-highgpu-1g` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.13.0+cu129, 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 physical cores · GCP `n2-standard-64` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.13.0+cpu | 0.12.1 |



### Backend failure & cross-backend parity audit

Parakeet and comparator arm failures (excluding expected baseline OOMs): **0**.

Cross-backend Parakeet coverage gaps (**121** arm(s) succeeded on one backend and failed or did not run on another):

| Stage | Workload | Parakeet arm | Succeeded on | Failed / missing on | Reason |
|---|---|---|---|---|---|
| `bio` | `bam_pileup_2m` | Parakeet (naive loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `bam_pileup_2m` | Parakeet (scatter, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `bam_pileup_2m` | Parakeet (scatter, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `bam_pileup_2m` | Parakeet (scatter_add) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `contact_map_4096` | Parakeet (cell list, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `contact_map_4096` | Parakeet (comprehension) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `contact_map_4096` | Parakeet (filter_pairs) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `contact_map_4096` | Parakeet (filtered comprehension) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `contact_map_4096` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `contact_map_4096` | Parakeet (par.filter_pairs) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `edit_distance_1000x256` | Parakeet (Myers 64-bit) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `edit_distance_1000x256` | Parakeet (Myers, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `edit_distance_1000x256` | Parakeet (Myers, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `edit_distance_1000x256` | Parakeet (naive DP, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `fastq_kmers_50k` | Parakeet (read comprehension) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `fastq_kmers_50k` | Parakeet (rolling loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `gotoh_align_200x128` | Parakeet (score-only, CUDA) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `gotoh_align_200x128` | Parakeet (score-only, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `gotoh_align_200x128` | Parakeet (traceback, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `gotoh_align_200x128` | Parakeet (traceback, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `kabsch_rmsd_2000x128` | Parakeet (Biotite atoms to result) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `kabsch_rmsd_2000x128` | Parakeet (Biotite structures to result) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `kabsch_rmsd_2000x128` | Parakeet (comprehension) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `kabsch_rmsd_2000x128` | Parakeet (comprehension, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `kabsch_rmsd_2000x128` | Parakeet (naive loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `kabsch_rmsd_2000x128` | Parakeet (par.map) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `kabsch_rmsd_2000x128` | Parakeet (par.map, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `patro_longread_rna` | Parakeet (packed input to result) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `patro_longread_rna` | Parakeet (packed, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `patro_longread_rna` | Parakeet (packed, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `ramachandran_500x256` | Parakeet (Biotite atoms to result) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `ramachandran_500x256` | Parakeet (Biotite backbone to result) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `ramachandran_500x256` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `rnaseq_quant_100k` | Parakeet (k-mer + EM, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `rnaseq_quant_100k` | Parakeet (packed input to abundance) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `rnaseq_quant_100k` | Parakeet (rolling EC + EM, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `rnaseq_quant_100k` | Parakeet (rolling EC + EM, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `tanimoto_256x8192` | Parakeet (naive loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `tanimoto_256x8192` | Parakeet (tiled) | A100 | 32-core CPU | not run / missing on this backend |
| `bio` | `tanimoto_256x8192` | Parakeet (tiled, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `bio` | `tanimoto_256x8192` | Parakeet (tiled, multicore) | 32-core CPU | A100 | not run / missing on this backend |
| `cuda_compilers` | `med_B32_T128_C256_L4` | parakeet_tf32_nvcc | A100 | 32-core CPU | not run / missing on this backend |
| `cuda_compilers` | `med_B32_T128_C256_L4` | parakeet_tf32_nvrtc | A100 | 32-core CPU | not run / missing on this backend |
| `cuda_compilers` | `med_B32_T128_C256_L4` | parakeet_tf32_ptx | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `bilateral_suite` | Parakeet (2D comprehension) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `bilateral_suite` | Parakeet (par.parfor) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `bilateral_suite_gpu` | Parakeet (2D comprehension) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `bilateral_suite_gpu` | Parakeet (par.parfor) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `dtw_1000x128` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `dtw_1000x128` | Parakeet (par.parfor) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `dtw_1000x128_gpu` | Parakeet (par.parfor) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `logreg_suite` | Parakeet (closed-form grad) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `logreg_suite` | Parakeet (fused 1-pass parfor) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `logreg_suite` | Parakeet (par.value_and_grad) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `logreg_suite_gpu` | Parakeet (closed-form grad) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `logreg_suite_gpu` | Parakeet (fused 1-pass parfor) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `logreg_suite_gpu` | Parakeet (par.value_and_grad) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `lorenz_suite` | Parakeet (NumPy vectorized) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `lorenz_suite` | Parakeet (par.parfor) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `lorenz_suite_gpu` | Parakeet (NumPy vectorized) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `lorenz_suite_gpu` | Parakeet (par.parfor) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `pagerank_100k` | Parakeet (comprehension) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `pagerank_100k` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `pagerank_100k` | Parakeet (par.parfor) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `pagerank_100k_gpu` | Parakeet (par.parfor) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `sinkhorn_suite` | Parakeet (NumPy precomputed C) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `sinkhorn_suite` | Parakeet (online parfor, O(N) mem) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `sinkhorn_suite_gpu` | Parakeet (NumPy precomputed C) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `sinkhorn_suite_gpu` | Parakeet (online parfor, O(N) mem) | A100 | 32-core CPU | not run / missing on this backend |
| `diverse` | `viterbi_2000x128` | Parakeet (par.parfor) | 32-core CPU | A100 | not run / missing on this backend |
| `diverse` | `viterbi_2000x128_gpu` | Parakeet (par.parfor) | A100 | 32-core CPU | not run / missing on this backend |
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
| `scientific` | `black_scholes_2m` | Parakeet (par operators) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `black_scholes_2m` | Parakeet (par.map) | A100 | 32-core CPU | not run / missing on this backend |
| `scientific` | `ema_scan_10m` | Parakeet (1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `ema_scan_10m` | Parakeet (SciPy lfilter) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `ema_scan_10m` | Parakeet (par.scan) | A100 | 32-core CPU | not run / missing on this backend |
| `scientific` | `ema_scan_10m` | Parakeet (parallel scan) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `jacobi_2d_1024` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `jacobi_2d_1024` | Parakeet (par operators) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `jacobi_2d_1024` | Parakeet (par.parfor) | A100 | 32-core CPU | not run / missing on this backend |
| `scientific` | `kmeans_200k` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `mandelbrot_1024` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `mandelbrot_1024` | Parakeet (par operators) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `mandelbrot_1024` | Parakeet (par.allpairs) | A100 | 32-core CPU | not run / missing on this backend |
| `scientific` | `nbody_4096` | Parakeet (loop, 1T) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `nbody_4096` | Parakeet (par operators) | 32-core CPU | A100 | not run / missing on this backend |
| `scientific` | `nbody_4096` | Parakeet (par.parfor) | A100 | 32-core CPU | not run / missing on this backend |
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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.54.0/benchmarks)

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

### Four matrix factors and one vector (width 1,024)

![Four matrix factors and one vector (width 1,024)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.152 | 0.434 | 0.859 | 0.308 |
| Parakeet (source order) | 0.150 | 0.451 | 0.352 | 0.128 |
| JAX jit (factored) | 0.133 | 0.393 | 0.206 | 0.149 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 548.311 | 296.964 | 845.275 | 0 | 0 |
    | Parakeet (source order) | A100 | 345.620 | 0.470 | 346.090 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 200.883 | 0.000 | 200.883 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 125.842 | 0.000 | 125.842 | 0 | 0 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.121 | 0.313 | 0.624 | 0.214 |
| Parakeet (source order) | 0.886 | 0.210 | 0.487 | 0.112 |
| JAX jit (factored) | 0.114 | 0.076 | 0.152 | 0.036 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 290.417 | 329.030 | 619.446 | 0 | 0 |
    | Parakeet (source order) | A100 | 226.081 | 256.756 | 482.836 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 211.146 | 0.000 | 211.146 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 110.725 | 0.000 | 110.725 | 0 | 0 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.119 | 0.268 | 0.633 | 0.146 |
| Parakeet (source order) | 0.719 | 0.365 | 0.543 | 0.131 |
| JAX jit (factored) | 0.103 | 0.266 | 0.139 | 0.049 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 299.106 | 328.844 | 627.950 | 0 | 0 |
    | Parakeet (source order) | A100 | 233.599 | 305.306 | 538.905 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 143.833 | 0.000 | 143.833 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 129.480 | 0.000 | 129.480 | 0 | 0 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.231 | 0.558 | 1.230 | 0.143 |
| Parakeet (separate projections) | 0.235 | 0.521 | 1.785 | 0.124 |
| JAX jit (factored) | 0.285 | 1.552 | 5.446 | 0.065 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 383.048 | 751.831 | 1,134.879 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 424.197 | 1,350.396 | 1,774.593 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 124.556 | 0.000 | 124.556 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 121.106 | 0.000 | 121.106 | 0 | 0 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.125 | Not run on this backend | 0.378 | — |
| Parakeet (NVRTC) | 0.124 | Not run on this backend | 0.113 | — |
| JAX jit | 0.171 | 0.183 | 0.100 | 0.012 |
| Parakeet (CPU) | Not run on this backend | 0.204 | — | 0.250 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 194.277 | 180.972 | 375.249 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 14.869 | 95.011 | 109.880 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 248.501 | 0.000 | 248.501 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.437 | 1.650 | 0.921 | 0.548 |
| JAX jit (sorted segment reductions) | 0.470 | 5.123 | 0.315 | 0.194 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 580.737 | 325.807 | 906.544 | 0 | 0 |
    | Parakeet | 32-core CPU | 445.148 | 0.000 | 445.148 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.329 | 1.325 | 0.387 | 0.280 |
| JAX jit (rolling hyperplane JVP) | 2.634 | 4.534 | 0.157 | 0.191 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 217.049 | 162.347 | 379.396 | 0 | 0 |
    | Parakeet | 32-core CPU | 276.919 | 0.000 | 276.919 | 0 | 0 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.452 | 1.343 | 0.614 | 0.515 |
| JAX jit (rolling hyperplanes) | 3.252 | 1.619 | 0.169 | 0.139 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 397.738 | 199.876 | 597.614 | 0 | 0 |
    | Parakeet | 32-core CPU | 413.316 | 0.000 | 413.316 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.006 | 0.320 | 0.568 | 0.419 |
| Parakeet (Arrow input) | 1.717 | 0.710 | 0.433 | 0.259 |
| pandas Categorical | — | 0.065 | — | 0.000 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 518.137 | 32.666 | 550.803 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 298.427 | 124.220 | 422.646 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 316.571 | 0.000 | 316.571 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 256.170 | 0.000 | 256.170 | 0 | 0 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.122 | 0.201 | 0.206 | 0.103 |
| JAX jit (static dictionary) | 0.110 | 0.115 | 0.200 | 0.132 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 134.689 | 68.410 | 203.099 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 100.934 | 0.000 | 100.934 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.213 | 0.539 | 0.433 | 0.305 |
| JAX jit (packed gather) | 0.124 | 0.270 | 0.099 | 0.050 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 351.000 | 68.593 | 419.594 | 0 | 0 |
    | Parakeet | 32-core CPU | 204.838 | 0.000 | 204.838 | 0 | 0 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

The A100 module comparison checks every parameter gradient with zero host uploads and zero host downloads. Split reductions and their scalar cotangents stay on the device rather than copying through host memory.

<!-- measurements torch_interop -->

### float16 dense product (512 × 384 × 256)

![float16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.492 | 1.473 | 2.527 | 0.295 |
| PyTorch matmul | 0.044 | 41.724 | 0.000 | 0.042 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 608.836 | 1,710.939 | 2,319.774 | 0 | 0 |
    | Parakeet | 32-core CPU | 293.104 | 0.000 | 293.104 | 0 | 0 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.514 | 0.609 | 1.764 | 0.563 |
| PyTorch matmul | 0.073 | 9.899 | 0.000 | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 617.633 | 1,138.987 | 1,756.620 | 0 | 0 |
    | Parakeet | 32-core CPU | 561.247 | 0.000 | 561.247 | 0 | 0 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.507 | 0.979 | 2.428 | 0.212 |
| PyTorch matmul | 0.042 | 5.975 | 0.000 | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 311.439 | 1,950.909 | 2,262.348 | 0 | 0 |
    | Parakeet | 32-core CPU | 210.192 | 0.000 | 210.192 | 0 | 0 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.498 | 1.279 | 1.604 | 0.410 |
| PyTorch matmul | 0.077 | 0.097 | 0.000 | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 339.171 | 1,257.708 | 1,596.879 | 0 | 0 |
    | Parakeet | 32-core CPU | 408.424 | 0.000 | 408.424 | 0 | 0 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.692 | 1.365 | 0.006 | 0.367 |
| PyTorch eager | 0.503 | 1.198 | 0.001 | 0.001 |
| torch.compile | 0.565 | 0.428 | 1.269 | 1.759 |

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
| Parakeet (native module) | 8.369 | 21.175 | 9.881 | 5.060 |
| PyTorch eager | 6.795 | 12.549 | 0.007 | 0.016 |
| torch.compile | 2.927 | 6.144 | 10.877 | 4.976 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 2,303.196 | 2,303.196 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.548 | 0.666 | 3.467 | 1.480 |
| PyTorch eager | 0.083 | 0.120 | 0.102 | 0.019 |
| torch.compile | 0.179 | 0.250 | 6.378 | 13.676 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,763.002 | 605.666 | 3,368.668 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 805.033 | 0.000 | 805.033 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.567 | 1.194 | 3.441 | 0.588 |
| xarray with CuPy | 0.694 | — | 0.375 | — |
| xarray with NumPy | — | 5.734 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 469.753 | 324.515 | 794.268 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 476.336 | 0.000 | 476.336 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.820 | 1.303 | 0.683 | 0.449 |
| xarray with CuPy | 1.023 | — | 0.153 | — |
| xarray with NumPy | — | 7.759 | — | 0.018 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 380.524 | 293.391 | 673.915 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 444.688 | 0.000 | 444.688 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.277 | 1.157 | 0.497 | 0.273 |
| CuPy sparse | 0.716 | — | 10.156 | — |
| SciPy sparse | — | 6.225 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 323.573 | 167.457 | 491.030 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 269.661 | 0.000 | 269.661 | 0 | 0 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.299 | 0.599 | 0.552 | 0.326 |
| CuPy | 2.171 | — | 7.080 | — |
| Parakeet (Arrow batch to result) | 2.200 | 1.306 | 0.003 | 0.003 |
| NumPy | — | 0.652 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 320.607 | 222.900 | 543.507 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 320.652 | 0.000 | 320.652 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.496 | 6.652 | 4.032 | 0.754 |
| CuPy | 1.168 | — | 1.204 | — |
| NumPy | — | 3.570 | — | 0.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 753.250 | 188.815 | 942.065 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 644.790 | 0.000 | 644.790 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.660 | 0.465 | 2.290 | 0.738 |
| CuPy | 1.106 | — | 1.912 | — |
| NumPy | — | 2.251 | — | 0.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,144.477 | 1,125.272 | 2,269.749 | 0 | 0 |
    | Parakeet | 32-core CPU | 635.701 | 0.000 | 635.701 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.384 | 0.495 | 0.773 | 0.676 |
| CuPy | 0.642 | — | 1.228 | — |
| NumPy | — | 0.671 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 448.750 | 317.587 | 766.336 | 0 | 0 |
    | Parakeet | 32-core CPU | 673.793 | 0.000 | 673.793 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.250 | 0.449 | 1.236 | 0.475 |
| CuPy | 0.417 | — | 0.348 | — |
| NumPy | — | 0.433 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,110.911 | 119.362 | 1,230.273 | 3 | 0 |
    | Parakeet | 32-core CPU | 472.222 | 0.000 | 472.222 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.409 | 0.784 | 1.002 | 0.800 |
| CuPy | 1.078 | — | 0.110 | — |
| NumPy | — | 1.274 | — | 0.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 572.594 | 422.170 | 994.764 | 5 | 0 |
    | Parakeet | 32-core CPU | 797.380 | 0.000 | 797.380 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.246 | 0.171 | 1.083 | 0.249 |
| CuPy | 0.158 | — | 0.289 | — |
| NumPy | — | 0.447 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 329.049 | 659.576 | 988.625 | 0 | 0 |
    | Parakeet | 32-core CPU | 246.673 | 0.000 | 246.673 | 0 | 0 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.361 | 0.030 | 0.235 | 0.116 |
| RDKit bulk (CPU) | 0.035 | 0.022 | 0.000 | 0.000 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 155.647 | 76.442 | 232.089 | 0 | 0 |
    | Parakeet | 32-core CPU | 115.154 | 0.000 | 115.154 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.461 | 7.733 | 0.013 | 0.008 |
| RDKit parse and bulk (CPU) | 7.522 | 4.899 | 0.008 | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.54.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.252 | 0.456 | 0.609 | 0.385 |
| JAX ragged_dot | 0.234 | 2.894 | 3.428 | 0.071 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 450.844 | 146.252 | 597.096 | 0 | 0 |
    | Parakeet | 32-core CPU | 283.601 | 0.000 | 283.601 | 0 | 0 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.232 | 0.234 | 0.247 | 0.153 |
| CuPy | 0.541 | — | 0.661 | — |
| NumPy | — | 1.480 | — | 0.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 177.589 | 65.469 | 243.058 | 0 | 0 |
    | Parakeet | 32-core CPU | 150.643 | 0.000 | 150.643 | 0 | 0 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.203 | 0.207 | 0.220 | 0.123 |
| CuPy | 0.317 | — | 0.202 | — |
| NumPy | — | 0.700 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 151.059 | 65.408 | 216.467 | 0 | 0 |
    | Parakeet | 32-core CPU | 120.869 | 0.000 | 120.869 | 0 | 0 |

<!-- end measurements -->
