# Release benchmarks

<a id="overview"></a>

Parakeet v1.54.1 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.54.1) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.405 | 426.682 | 1.336 | 1.051 |
| Parakeet (comprehension) | 31.265 | 453.019 | 0.358 | 0.748 |
| Parakeet (par.* combinators) | 31.223 | 427.182 | 0.992 | 0.740 |
| Parakeet (par.map) | 31.292 | 431.011 | 0.356 | 0.731 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.309 | — | 0.205 | — |
| torch.compile | 18.826 | — | 8.675 | — |
| torch.compile (broadcast) | 76.000 | — | 6.857 | — |
| JAX jit | 130.144 | — | 0.492 | — |
| JAX jit (blocked GEMM) | 26.205 | 542.130 | 2.695 | 0.648 |
| Faiss (IndexFlatL2) | 18.550 | 251.962 | 0.084 | 0.433 |
| PyKeOps | 42.973 | 1,320.677 | 0.177 | 5.334 |
| Numba (parallel) | — | 1,920.678 | — | 3.199 |
| SciPy (cKDTree) | — | 4,128.143 | — | 4.205 |
| scikit-learn (brute) | — | 4,923.981 | — | 4.869 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 637.182 | 637.380 | 1,274.562 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 321.253 | 1.300 | 322.553 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 316.552 | 638.754 | 955.306 | 0 | 0 |
    | Parakeet (par.map) | A100 | 318.832 | 1.315 | 320.147 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 424.385 | 0.000 | 424.385 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 301.253 | 0.000 | 301.253 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 304.674 | 0.000 | 304.674 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 298.157 | 0.000 | 298.157 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.538 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.634 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.598 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.702 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.392 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.676 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.413 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.735 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.118 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.886 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.662 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.902 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 64.040 | 851.970 | 2.148 | 1.746 |
| Parakeet (par.nn helpers) | 64.013 | 850.659 | 0.439 | 1.529 |
| Parakeet (comprehension) | 64.071 | 849.866 | 1.225 | 1.602 |
| Parakeet (par.* combinators) | 63.971 | 841.105 | 0.632 | 1.623 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 104.026 | — | 0.112 | — |
| torch.compile | 40.302 | — | 4.672 | — |
| torch.compile (broadcast) | 97.785 | — | 3.959 | — |
| JAX jit | 155.267 | — | 9.810 | — |
| JAX jit (blocked GEMM) | 55.645 | 2,522.585 | 2.373 | 2.970 |
| PyKeOps | 46.696 | 2,557.413 | 0.159 | 6.586 |
| Numba (parallel) | — | 2,839.359 | — | 4.029 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 555.671 | 1,506.712 | 2,062.384 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 369.379 | 1.080 | 370.459 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 475.556 | 682.153 | 1,157.709 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 561.071 | 1.078 | 562.149 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 893.217 | 0.000 | 893.217 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 644.638 | 0.000 | 644.638 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 752.357 | 0.000 | 752.357 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 727.331 | 0.000 | 727.331 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 18.306 | 416.279 | 4.691 | 1.080 |
| Parakeet (par.nn helpers) | 17.208 | 421.077 | 0.421 | 1.067 |
| Parakeet (par.* combinators) | 21.755 | 426.230 | 4.636 | 1.195 |
| CuPy | 129.187 | — | 5.758 | — |
| PyTorch SDPA | 13.015 | 31,467.057 | 0.021 | 32.598 |
| torch.compile | 13.120 | — | 0.137 | — |
| JAX jit | 26.368 | — | 4.419 | — |
| JAX jit (causal SDPA) | 26.397 | 3,103.685 | 0.686 | 2.682 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 448.492 | 4,215.210 | 4,663.701 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 395.384 | 3.487 | 398.870 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 537.355 | 4,071.790 | 4,609.146 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 648.510 | 0.000 | 648.510 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 635.674 | 0.000 | 635.674 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 783.699 | 0.000 | 783.699 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 14.033 | 9.184 | 0.547 | 0.267 |
| Parakeet (comprehension) | 13.428 | 7.863 | 0.372 | 0.256 |
| Parakeet (NumPy broadcast) | 13.440 | 7.437 | 0.328 | 0.267 |
| Parakeet (for loop) | 13.414 | 7.982 | 0.375 | 0.254 |
| CuPy | 26.396 | — | 1.056 | — |
| PyTorch (scatter_add) | 26.371 | 89.882 | 0.081 | 0.089 |
| torch.compile | 13.271 | — | 0.885 | — |
| JAX jit | 16.682 | — | 0.201 | — |
| JAX jit (segment sum) | 16.564 | 100.960 | 0.169 | 0.149 |
| Numba (parallel) | — | 13.223 | — | 1.450 |
| Numba (serial) | — | 54.490 | — | 0.575 |
| NumPy | — | 152.004 | — | 0.151 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 295.826 | 228.571 | 524.397 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 279.770 | 73.873 | 353.643 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 283.562 | 26.845 | 310.406 | 3 | 0 |
    | Parakeet (for loop) | A100 | 276.997 | 80.319 | 357.316 | 1 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 257.879 | 0.000 | 257.879 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 246.400 | 0.000 | 246.400 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 257.594 | 0.000 | 257.594 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 244.982 | 0.000 | 244.982 | 0 | 0 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 107.747 | Not run on this backend | 1.845 | — |
| Parakeet (BFS->DFS, CUDA) | 108.247 | Not run on this backend | 1.820 | — |
| XGBoost (CUDA hist, 1 tree) | 6.283 | — | 0.061 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 13.938 | — | 0.756 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.928 | — | 0.946 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 14.269 | — | 0.817 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 7.830 | — | 1.129 |
| scikit-learn (HistGB) | — | 164.029 | — | 0.197 |
| LightGBM (1 tree) | — | 3.923 | — | 0.695 |
| XGBoost (hist, 1 tree) | — | 2.356 | — | 0.347 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS, CUDA) | A100 | 868.838 | 261.007 | 1,129.846 | 0 | 0 |
    | Parakeet (BFS->DFS, CUDA) | A100 | 997.007 | 348.565 | 1,345.572 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 735.568 | 0.000 | 735.568 | 0 | 0 |
    | Parakeet (pure BFS, multicore) | 32-core CPU | 873.841 | 0.000 | 873.841 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 800.257 | 0.000 | 800.257 | 0 | 0 |
    | Parakeet (BFS->DFS, multicore) | 32-core CPU | 1,118.783 | 0.000 | 1,118.783 | 0 | 0 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 63.906 | Not run on this backend | 0.066 | — |
| Parakeet (BFS->DFS, CUDA) | 63.678 | Not run on this backend | 0.066 | — |
| XGBoost (CUDA hist, 1 tree) | 6.251 | — | 0.008 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.241 | — | 0.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.554 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.345 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.502 | — | 0.004 |
| scikit-learn (HistGB) | — | 161.353 | — | 0.161 |
| LightGBM (1 tree) | — | 5.276 | — | 0.094 |
| XGBoost (hist, 1 tree) | — | 2.154 | — | 0.117 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.883 | 763.309 | 2.982 | 1.173 |
| Parakeet (par.nn helpers) | 38.810 | 761.580 | 0.269 | 1.166 |
| Parakeet (par.* combinators) | 38.937 | 770.554 | 0.726 | 1.284 |
| CuPy | 76.722 | — | 0.712 | — |
| PyTorch (cross_entropy) | 21.869 | 817.961 | 0.025 | 0.906 |
| torch.compile | 13.158 | — | 2.129 | — |
| JAX jit | 17.498 | — | 5.789 | — |
| JAX jit (blocked logsumexp) | 25.461 | 1,035.849 | 2.211 | 1.149 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,508.436 | 419.512 | 2,927.948 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 225.890 | 0.831 | 226.721 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 268.704 | 414.045 | 682.750 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 408.508 | 0.000 | 408.508 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 403.331 | 0.000 | 403.331 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 523.124 | 0.000 | 523.124 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.620 | 20.293 | 0.453 | 0.131 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.123 | 23.478 | 8.494 | 7.010 | 7.2e-08 | 5.9e-08 | 115 |
| Parakeet par.nn.Module FP32 | 2.488 | 23.060 | 6.680 | 7.403 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.234 | Not run on this backend | 10.662 | — | 7.6e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.286 | Not run on this backend | 7.651 | — | 7.7e-05 | — | 110 |
| torch.compile FP32 | 4.178 | 11.412 | 15.839 | 19.722 | 5.2e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.287 | — | 5.373 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 4.413 | — | 9.616 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.294 | 14.944 | 57.759 | 0.603 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.801 | — | 19.335 | — | 7.1e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,263.038 | 3,051.356 | 8,314.394 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,581.231 | 1,924.862 | 6,506.093 | 20 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,260.601 | 8,233.408 | 10,494.009 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,731.455 | 4,749.664 | 7,481.119 | 50 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 6,960.512 | 0.000 | 6,960.512 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,349.198 | 0.000 | 7,349.198 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 15.108 | 89.808 | 0.468 | 0.111 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 9.624 | 131.397 | 11.926 | 11.021 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.303 | 129.392 | 8.234 | 11.196 | 1.6e-07 | 1.8e-07 | 192 |
| Parakeet NumPy functional TF32 | 5.611 | Not run on this backend | 14.019 | — | 7.8e-05 | — | 190 |
| Parakeet par.nn.Module TF32 | 5.931 | Not run on this backend | 8.795 | — | 7.8e-05 | — | 199 |
| torch.compile FP32 | 8.707 | 62.725 | 14.554 | 8.826 | 1.8e-07 | 1.2e-07 | — |
| torch.compile TF32 | 6.841 | — | 9.261 | — | 7.5e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 6.964 | — | 8.569 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.675 | 146.117 | 81.145 | 1.305 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.762 | — | 25.502 | — | 7.7e-05 (1 outlier leaf) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,068.322 | 4,517.530 | 11,585.852 | 0 | 1 |
    | Parakeet par.nn.Module FP32 | A100 | 6,110.360 | 1,827.079 | 7,937.440 | 26 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,655.194 | 10,058.127 | 13,713.321 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,311.851 | 5,200.265 | 8,512.116 | 71 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,841.603 | 0.000 | 10,841.603 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 11,010.208 | 0.000 | 11,010.208 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.809 | 486.794 | 0.484 | 0.630 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.229 | 469.865 | 13.469 | 14.547 | 1.8e-07 | 1.4e-07 | 304 |
| Parakeet par.nn.Module FP32 | 47.514 | 495.465 | 10.311 | 16.176 | 1.8e-07 | 1.4e-07 | 285 |
| Parakeet NumPy functional TF32 | 16.883 | Not run on this backend | 10.028 | — | 8.2e-05 (4 outlier leaves) | — | 264 |
| Parakeet par.nn.Module TF32 | 16.254 | Not run on this backend | 8.358 | — | 8.2e-05 (6 outlier leaves) | — | 278 |
| torch.compile FP32 | 45.532 | 317.731 | 18.381 | 11.761 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.949 | — | 13.933 | — | 8.1e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.532 | — | 11.158 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.450 | 615.068 | 81.484 | 1.646 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 19.911 | — | 27.858 | — | 8.1e-05 (4 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 8,512.701 | 4,353.474 | 12,866.176 | 0 | 1 |
    | Parakeet par.nn.Module FP32 | A100 | 7,475.955 | 2,379.007 | 9,854.962 | 26 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,448.644 | 5,112.298 | 9,560.942 | 0 | 5 |
    | Parakeet par.nn.Module TF32 | A100 | 4,714.397 | 3,227.813 | 7,942.209 | 71 | 5 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,972.128 | 0.000 | 13,972.128 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 15,555.047 | 0.000 | 15,555.047 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.54.1/parakeet/backends/cuda.py#L1107) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/nanogpt_bench.py#L848)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 15.402 | 0.471 |
| Parakeet TF32 PTX | 5.396 | 19.965 |
| Parakeet TF32 NVRTC | 5.639 | 11.999 |
| Parakeet TF32 nvcc | 5.740 | 17.504 |
| torch.compile FP32 | 8.682 | 14.710 |
| torch.compile TF32 | 7.100 | 9.699 |
| torch.compile SDPA TF32 | 7.234 | 9.048 |
| JAX jit FP32 | 11.510 | 81.534 |
| JAX jit TF32 | 5.787 | 25.727 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet TF32 PTX | A100 | 7,251.615 | 12,385.860 | 19,637.475 | 0 | 0 |
    | Parakeet TF32 NVRTC | A100 | 6,265.363 | 5,206.466 | 11,471.829 | 0 | 0 |
    | Parakeet TF32 nvcc | A100 | 6,331.586 | 10,854.775 | 17,186.361 | 0 | 0 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 19.640 | 1,562.119 | 0.664 | 2.466 |
| Parakeet (2D comprehension) | 15.803 | 1,468.447 | 0.437 | 1.691 |
| PyTorch (CUDA eager) | 377.238 | — | 0.424 | — |
| PyTorch (CUDA torch.compile) | 17.569 | — | 198.037 | — |
| JAX (CUDA jit) | 45.158 | — | 8.362 | — |
| Numba (parallel) | — | 1,154.591 | — | 2.079 |
| PyTorch (shifted stencil) | — | 18,246.559 | — | 18.546 |
| JAX (jit shifted stencil) | — | 4,321.726 | — | 4.073 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 466.108 | 164.683 | 630.792 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 255.656 | 162.590 | 418.246 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 938.668 | 0.000 | 938.668 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 227.743 | 0.000 | 227.743 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.043 | 487.757 | 2.751 | 1.377 |
| Parakeet (online parfor, O(N) mem) | 847.492 | 741.491 | 1.469 | 1.547 |
| PyTorch (CUDA eager) | 54.729 | — | 0.308 | — |
| PyTorch (CUDA torch.compile) | 17.215 | — | 25.537 | — |
| JAX (CUDA jit) | 14.312 | — | 5.174 | — |
| SciPy (cdist + logsumexp) | — | 26,636.403 | — | 26.688 |
| Numba (parallel online) | — | 1,196.726 | — | 2.621 |
| PyTorch (cdist + logsumexp) | — | 2,251.656 | — | 2.209 |
| JAX (jit + logsumexp) | — | 479.561 | — | 0.577 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,625.819 | 1,100.881 | 2,726.701 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 371.632 | 206.816 | 578.448 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 866.611 | 0.000 | 866.611 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 815.988 | 0.000 | 815.988 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.328 | 126.013 | 0.315 | 0.305 |
| Parakeet (NumPy vectorized) | 9.854 | 128.661 | 0.501 | 0.429 |
| PyTorch (CUDA eager) | 1,029.274 | — | 1.030 | — |
| JAX (CUDA jit) | 41.165 | — | 0.200 | — |
| NumPy (vectorized RK4) | — | 79,270.713 | — | 79.747 |
| Numba (parallel) | — | 734.458 | — | 1.200 |
| PyTorch (vectorized RK4) | — | 5,607.057 | — | 5.269 |
| JAX (jit + fori_loop) | — | 9,615.871 | — | 9.986 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 189.238 | 110.316 | 299.554 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 331.649 | 155.058 | 486.706 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 179.860 | 0.000 | 179.860 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 300.780 | 0.000 | 300.780 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 803.705 | 283.374 | 2.185 | 0.639 |
| Parakeet (par.value_and_grad) | 80.447 | 287.850 | 0.785 | 0.728 |
| Parakeet (closed-form grad) | 80.867 | 285.169 | 0.618 | 0.675 |
| PyTorch (CUDA autograd) | 42.173 | — | 0.111 | — |
| JAX (CUDA jit + value_and_grad) | 37.444 | — | 0.495 | — |
| NumPy (vectorized GD) | — | 1,004.305 | — | 1.020 |
| Numba (parallel) | — | 278.631 | — | 1.342 |
| PyTorch (autograd GD) | — | 565.796 | — | 0.575 |
| JAX (jit + value_and_grad) | — | 2,530.635 | — | 2.645 |
| scikit-learn (L-BFGS solver) | — | 293.560 | — | 0.298 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 917.127 | 379.054 | 1,296.180 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 401.591 | 294.765 | 696.357 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 340.352 | 188.310 | 528.662 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 354.155 | 0.000 | 354.155 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 436.744 | 0.000 | 436.744 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 384.405 | 0.000 | 384.405 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.384 | 8.655 | 0.357 | 0.464 |
| JAX (sorted segment sum) | 6.572 | — | 0.206 | — |
| Parakeet (comprehension) | Not run on this backend | 8.847 | — | 0.224 |
| Parakeet (loop, 1T) | Not run on this backend | 9.536 | — | 0.236 |
| SciPy (scipy.sparse CSR) | — | 63.643 | — | 0.068 |
| Numba (parallel) | — | 149.940 | — | 1.877 |
| PyTorch (sparse CSR mm) | — | 9.568 | — | 0.140 |
| JAX (jit segment_sum) | — | 154.126 | — | 0.255 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 253.693 | 90.796 | 344.489 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 346.270 | 0.000 | 346.270 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 212.899 | 0.000 | 212.899 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 225.284 | 0.000 | 225.284 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.684 | 1.982 | 0.594 | 0.185 |
| JAX (batched anti-diagonals) | 4.780 | — | 0.161 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.609 | — | 0.234 |
| Numba (parallel) | — | 1.724 | — | 0.740 |
| NumPy (anti-diagonal batched) | — | 564.409 | — | 0.565 |
| PyTorch (anti-diagonal batched) | — | 146.310 | — | 0.141 |
| JAX (vmap + lax.scan) | — | 97.009 | — | 0.349 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 315.442 | 273.488 | 588.931 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 181.281 | 0.000 | 181.281 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 179.101 | 0.000 | 179.101 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.178 | 0.924 | 0.754 | 0.254 |
| JAX (jit + lax.scan) | 3.661 | 46.005 | 0.166 | 0.193 |
| NumPy (batched vectorized) | — | 495.440 | — | 0.499 |
| Numba (parallel) | — | 1.588 | — | 1.067 |
| PyTorch (batched vectorized) | — | 48.358 | — | 0.048 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 365.002 | 382.557 | 747.559 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 250.971 | 0.000 | 250.971 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.188 | 6.419 | 0.466 | 2.094 |
| Parakeet (par.map) | 0.181 | Not run on this backend | 0.268 | — |
| Parakeet (comprehension) | 0.179 | 6.428 | 0.263 | 0.134 |
| PyTorch (torch.compile) | 0.181 | — | 3.994 | — |
| PyTorch (eager) | 0.760 | — | 0.053 | — |
| JAX (jit) | 0.238 | — | 0.191 | — |
| Parakeet (par operators) | Not run on this backend | 6.346 | — | 0.138 |
| Parakeet (loop, 1T) | Not run on this backend | 3.435 | — | 0.133 |
| NumPy (broadcast) | — | 126.599 | — | 0.156 |
| Numba (parallel) | — | 10.599 | — | 1.673 |
| Numba (1T) | — | 85.707 | — | 0.297 |
| PyTorch (CPU) | — | 393.979 | — | 0.411 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 346.521 | 107.881 | 454.402 | 0 | 0 |
    | Parakeet (par.map) | A100 | 166.279 | 98.020 | 264.298 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 161.916 | 97.188 | 259.105 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,975.205 | 0.000 | 1,975.205 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 125.862 | 0.000 | 125.862 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 129.164 | 0.000 | 129.164 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 127.513 | 0.000 | 127.513 | 0 | 0 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.185 | Not run on this backend | 0.235 | — |
| Parakeet (comprehension) | 0.186 | 3.630 | 0.275 | 0.129 |
| JAX (jit) | 4.385 | — | 0.099 | — |
| Parakeet (par operators) | Not run on this backend | 3.650 | — | 0.129 |
| Parakeet (loop, 1T) | Not run on this backend | 106.233 | — | 0.205 |
| NumPy (vectorized) | — | 1,381.497 | — | 1.449 |
| Numba (parallel) | — | 7.707 | — | 0.483 |
| Numba (1T) | — | 101.375 | — | 0.275 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 149.643 | 82.706 | 232.349 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 186.837 | 84.178 | 271.015 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 122.585 | 0.000 | 122.585 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 124.375 | 0.000 | 124.375 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 97.934 | 0.000 | 97.934 | 0 | 0 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.272 | Not run on this backend | 0.498 | — |
| Parakeet (NumPy) | 0.281 | 0.844 | 0.437 | 0.160 |
| Parakeet (comprehension) | 0.269 | 0.873 | 0.546 | 0.189 |
| PyTorch (torch.compile) | 0.570 | — | 1.143 | — |
| JAX (jit) | 0.453 | — | 2.085 | — |
| Parakeet (par operators) | Not run on this backend | 0.479 | — | 0.260 |
| Parakeet (loop, 1T) | Not run on this backend | 18.735 | — | 0.233 |
| NumPy (broadcast) | — | 867.023 | — | 0.864 |
| Numba (parallel) | — | 2.010 | — | 0.420 |
| PyTorch (broadcast) | — | 159.623 | — | 0.175 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 226.559 | 267.452 | 494.010 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 197.897 | 234.789 | 432.686 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 305.613 | 236.404 | 542.017 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 257.847 | 0.000 | 257.847 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 186.444 | 0.000 | 186.444 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 157.090 | 0.000 | 157.090 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 212.814 | 0.000 | 212.814 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.404 | 3.572 | 0.395 | 0.405 |
| Parakeet (par.parfor) | 0.376 | Not run on this backend | 0.351 | — |
| Parakeet (comprehension) | 0.391 | 3.771 | 0.363 | 0.384 |
| PyTorch (torch.compile) | 0.378 | — | 3.816 | — |
| JAX (jit) | 2.161 | — | 0.076 | — |
| Parakeet (par operators) | Not run on this backend | 3.630 | — | 0.385 |
| Parakeet (loop, 1T) | Not run on this backend | 6.205 | — | 0.432 |
| NumPy (slicing) | — | 33.725 | — | 0.036 |
| Numba (parallel) | — | 1.625 | — | 0.581 |
| PyTorch (conv2d) | — | 206.768 | — | 0.212 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 202.483 | 186.713 | 389.196 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 196.826 | 149.557 | 346.383 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 204.010 | 154.969 | 358.980 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 399.790 | 0.000 | 399.790 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 379.150 | 0.000 | 379.150 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 374.629 | 0.000 | 374.629 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 424.119 | 0.000 | 424.119 | 0 | 0 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.663 | Not run on this backend | 0.355 | — |
| JAX (associative_scan) | 1.172 | — | 1.079 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.715 | — | 0.412 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.866 | — | 0.416 |
| Parakeet (1T) | Not run on this backend | 28.302 | — | 0.311 |
| SciPy (lfilter) | — | 55.848 | — | 0.056 |
| Numba (1T) | — | 37.541 | — | 0.148 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 152.973 | 198.458 | 351.431 | 0 | 0 |
    | Parakeet (parallel scan) | 32-core CPU | 407.699 | 0.000 | 407.699 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 411.572 | 0.000 | 411.572 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 267.352 | 0.000 | 267.352 | 0 | 0 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.634 | 12.858 | 1.031 | 0.452 |
| Parakeet (comprehension) | 1.632 | 12.738 | 0.890 | 0.452 |
| PyTorch (torch.compile) | 0.777 | — | 2.011 | — |
| JAX (jit) | 0.919 | — | 0.503 | — |
| Parakeet (loop, 1T) | Not run on this backend | 82.345 | — | 0.330 |
| NumPy (matmul + add.at) | — | 141.983 | — | 0.142 |
| Numba (parallel) | — | 11.056 | — | 2.328 |
| PyTorch (cdist + scatter) | — | 173.779 | — | 0.132 |
| scikit-learn (KMeans, 1 iter) | — | 33.584 | — | 0.068 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 438.048 | 583.056 | 1,021.104 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 441.237 | 438.866 | 880.104 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 436.351 | 0.000 | 436.351 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 436.377 | 0.000 | 436.377 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 246.863 | 0.000 | 246.863 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.54.1/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.650 | Not run on this backend | 0.534 | — |
| Parakeet (Biotite sequences to score) | 11.548 | 2.377 | 0.716 | 0.380 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.550 | — | 0.287 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.943 | — | 0.742 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.201 | — | 0.590 |
| Biopython (C PairwiseAligner) | — | 13.266 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.811 | — | 0.023 |
| parasail (C SIMD) | — | 9.685 | — | 0.011 |
| Numba (parallel) | — | 0.342 | — | 1.202 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only, CUDA) | A100 | 341.193 | 178.158 | 519.351 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 464.172 | 233.617 | 697.789 | 0 | 0 |
    | Parakeet (score-only, multicore) | 32-core CPU | 284.332 | 0.000 | 284.332 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 738.897 | 0.000 | 738.897 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 570.274 | 0.000 | 570.274 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 375.151 | 0.000 | 375.151 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.568 | Not run on this backend | 0.643 | — |
| Parakeet (list[str] to result) | 2.201 | 0.776 | 0.635 | 0.229 |
| Parakeet (pandas Arrow strings to result) | 2.199 | 0.714 | 0.373 | 0.222 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.327 | — | 0.453 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.831 | — | 0.177 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.805 | — | 0.170 |
| edlib (C++ Myers) | — | 6.343 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.806 | — | 0.005 |
| Numba (parallel) | — | 0.142 | — | 1.912 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 446.296 | 184.174 | 630.470 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 372.439 | 253.934 | 626.373 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 362.534 | 1.133 | 363.667 | 2 | 0 |
    | Parakeet (Myers, multicore) | 32-core CPU | 344.236 | 0.000 | 344.236 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 170.979 | 0.000 | 170.979 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 165.351 | 0.000 | 165.351 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 225.686 | 0.000 | 225.686 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 219.270 | 0.000 | 219.270 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.206 | Not run on this backend | 1.083 | — |
| PyTorch (torch.compile float32) | 0.861 | — | 3.146 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.380 | — | 0.921 |
| Parakeet (tiled, 1T) | Not run on this backend | 33.031 | — | 0.326 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.523 | — | 0.177 |
| RDKit (C++ BulkTanimoto) | — | 290.615 | — | 0.289 |
| Numba (parallel) | — | 1.489 | — | 0.721 |
| SciPy (cdist jaccard) | — | 7,800.005 | — | 7.793 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 371.367 | 705.811 | 1,077.179 | 0 | 0 |
    | Parakeet (tiled, multicore) | 32-core CPU | 917.777 | 0.000 | 917.777 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 291.821 | 0.000 | 291.821 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 116.814 | 0.000 | 116.814 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.580 | Not run on this backend | 5.263 | — |
| Parakeet (comprehension) | 0.654 | Not run on this backend | 5.091 | — |
| Parakeet (Biotite atoms to result) | 2.298 | Not run on this backend | 5.067 | — |
| PyTorch (batched SVD) | 2.079 | 7.564 | 0.918 | 0.062 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.481 | — | 2.611 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.550 | — | 2.356 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.932 | — | 1.654 |
| NumPy (batched SVD) | — | 26.899 | — | 0.028 |
| Biotite (batched f32) | — | 25.905 | — | 0.026 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.327 | — | 2.635 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 2,016.475 | 3,223.895 | 5,240.369 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,811.244 | 3,256.918 | 5,068.162 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,820.938 | 3,215.938 | 5,036.877 | 0 | 0 |
    | Parakeet (par.map, multicore) | 32-core CPU | 2,608.250 | 0.000 | 2,608.250 | 0 | 0 |
    | Parakeet (comprehension, multicore) | 32-core CPU | 2,353.914 | 0.000 | 2,353.914 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,640.640 | 0.000 | 1,640.640 | 0 | 0 |
    | Parakeet (Biotite structures to result) | 32-core CPU | 2,629.432 | 0.000 | 2,629.432 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.442 | Not run on this backend | 0.310 | — |
| PyTorch (scatter_add) | 0.967 | — | 0.027 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 5.696 | — | 0.217 |
| Parakeet (scatter, 1T) | Not run on this backend | 41.162 | — | 0.182 |
| Parakeet (naive loop, 1T) | Not run on this backend | 26.854 | — | 0.163 |
| NumPy (6× bincount) | — | 55.397 | — | 0.060 |
| Numba (1T) | — | 21.719 | — | 0.233 |
| Numba (parallel) | — | 13.870 | — | 1.855 |
| PyTorch (scatter) | — | 21.212 | — | 0.018 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 237.246 | 67.696 | 304.942 | 0 | 0 |
    | Parakeet (scatter, multicore) | 32-core CPU | 209.202 | 0.000 | 209.202 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 137.603 | 0.000 | 137.603 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 133.598 | 0.000 | 133.598 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.130 | 0.737 | 0.529 | 0.274 |
| Parakeet (par.parfor) | 0.128 | 0.502 | 0.389 | 0.218 |
| Parakeet (NumPy) | 0.312 | 1.201 | 2.002 | 1.144 |
| Parakeet (Biotite atoms to result) | 2.732 | Not run on this backend | 2.287 | — |
| PyTorch (torch.compile) | 0.150 | — | 1.880 | — |
| JAX (jit) | 0.186 | — | 0.450 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.231 | — | 0.215 |
| NumPy (broadcast) | — | 43.713 | — | 0.050 |
| Biotite (dihedral) | — | 42.076 | — | 0.043 |
| Numba (parallel) | — | 0.371 | — | 0.855 |
| PyTorch (vectorized) | — | 8.042 | — | 0.010 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 1.638 | — | 1.174 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 361.822 | 161.199 | 523.021 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 254.654 | 128.404 | 383.058 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,453.800 | 534.071 | 1,987.871 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,559.745 | 708.109 | 2,267.854 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 215.858 | 0.000 | 215.858 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 271.178 | 0.000 | 271.178 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,140.774 | 0.000 | 1,140.774 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 201.923 | 0.000 | 201.923 | 0 | 0 |
    | Parakeet (Biotite backbone to result) | 32-core CPU | 1,169.645 | 0.000 | 1,169.645 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.980 | Not run on this backend | 0.575 | — |
| Parakeet (filter_pairs) | 1.879 | Not run on this backend | 0.601 | — |
| Parakeet (Biotite atoms to result) | 4.099 | 2.412 | 0.501 | 0.274 |
| PyTorch (cdist + nonzero) | 1.069 | — | 0.045 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.800 | — | 0.784 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.176 | — | 0.230 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.091 | — | 0.219 |
| Parakeet (loop, 1T) | Not run on this backend | 18.407 | — | 0.210 |
| SciPy (cKDTree.query_pairs) | — | 5.379 | — | 0.006 |
| Biotite (CellList) | — | 7.083 | — | 0.016 |
| Numba (parallel O(N^2)) | — | 4.192 | — | 1.006 |
| SciPy (cdist full matrix) | — | 108.933 | — | 0.119 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 269.145 | 299.642 | 568.787 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 317.951 | 276.167 | 594.118 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 310.784 | 180.383 | 491.167 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 781.643 | 0.000 | 781.643 | 0 | 0 |
    | Parakeet (filtered comprehension) | 32-core CPU | 228.079 | 0.000 | 228.079 | 0 | 0 |
    | Parakeet (par.filter_pairs) | 32-core CPU | 215.434 | 0.000 | 215.434 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 190.950 | 0.000 | 190.950 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 268.795 | 0.000 | 268.795 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 160.748 | 75.204 | 0.959 | 0.473 |
| Parakeet (FASTQ text pairs to result) | 203.710 | 91.852 | 0.911 | 0.462 |
| Parakeet (read comprehension) | Not run on this backend | 79.530 | — | 0.554 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 464.500 | — | 0.857 |
| Numba (parallel rolling) | — | 594.416 | — | 3.360 |
| Biotite (KmerAlphabet) | — | 4,655.259 | — | 4.789 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 460.624 | 227.687 | 688.311 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 477.858 | 170.371 | 648.229 | 4 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 375.422 | 0.000 | 375.422 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 451.616 | 0.000 | 451.616 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 322.192 | 0.000 | 322.192 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 370.583 | 0.000 | 370.583 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.445 | Not run on this backend | 1.040 | — |
| Parakeet (list[str] to result) | 8.288 | 1.708 | 0.305 | 0.138 |
| Parakeet (packed, multicore) | Not run on this backend | 0.583 | — | 0.489 |
| Parakeet (packed, 1T) | Not run on this backend | 10.066 | — | 0.404 |
| Numba (same unitig scoring, parallel) | — | 0.264 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 657.479 | 361.821 | 1,019.301 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 187.009 | 105.410 | 292.419 | 0 | 0 |
    | Parakeet (packed, multicore) | 32-core CPU | 484.262 | 0.000 | 484.262 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 390.415 | 0.000 | 390.415 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 134.042 | 0.000 | 134.042 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.013 | Not run on this backend | 1.051 | — |
| Parakeet (list[str] to abundance) | 28.767 | 21.084 | 1.073 | 0.727 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 6.983 | — | 0.658 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 122.490 | — | 0.657 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 89.576 | — | 0.580 |
| Numba (parallel EC + EM) | — | 10.209 | — | 4.214 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to abundance) | A100 | 775.408 | 233.641 | 1,009.048 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 809.297 | 202.699 | 1,011.996 | 11 | 0 |
    | Parakeet (rolling EC + EM, multicore) | 32-core CPU | 648.105 | 0.000 | 648.105 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 533.129 | 0.000 | 533.129 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 490.516 | 0.000 | 490.516 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 701.846 | 0.000 | 701.846 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.708 | 1.887 | 2.711 | 1.153 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.815 | — | 1.462 |
| Parakeet (1T) | Not run on this backend | 22.425 | — | 0.025 |
| Numba (parallel, 32T) | — | 42.020 | — | 10.169 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,877.807 | — | 1.884 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,681.693 | 654.904 | 2,336.597 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,345.741 | 0.000 | 1,345.741 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,146.097 | 0.000 | 1,146.097 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.764 | 1.098 | 1.425 | 0.591 |
| Parakeet (pandas, dense keys) | 2.777 | 1.238 | 0.741 | 0.501 |
| Parakeet (SeriesGroupBy .agg) | 2.729 | 1.247 | 0.554 | 0.388 |
| Parakeet (pandas, dynamic keys) | 4.476 | 1.992 | 1.348 | 0.675 |
| Parakeet (direct pd.DataFrame) | 5.108 | 2.540 | 0.878 | 0.579 |
| pandas (eager) | — | 16.147 | — | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 956.574 | 208.220 | 1,164.793 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 543.807 | 187.569 | 731.376 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 544.347 | 0.873 | 545.220 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 799.062 | 531.505 | 1,330.567 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 802.413 | 58.553 | 860.966 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 473.016 | 0.000 | 473.016 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 497.337 | 0.000 | 497.337 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 384.609 | 0.000 | 384.609 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 670.191 | 0.000 | 670.191 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 573.237 | 0.000 | 573.237 | 0 | 0 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.900 | 2.523 | 1.590 | 0.953 |
| Parakeet (direct pd.DataFrame) | 6.628 | 3.215 | 1.215 | 0.961 |
| pandas (eager) | — | 29.793 | — | 0.031 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,019.006 | 540.708 | 1,559.714 | 10 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,074.072 | 112.485 | 1,186.557 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 946.511 | 0.000 | 946.511 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 953.628 | 0.000 | 953.628 | 0 | 0 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.566 | 1.579 | 1.160 | 0.610 |
| Parakeet (direct pd.DataFrame) | 9.523 | 3.236 | 1.048 | 0.609 |
| pandas (eager) | — | 8.688 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 934.986 | 201.799 | 1,136.785 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,022.125 | 2.567 | 1,024.692 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 603.550 | 0.000 | 603.550 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 600.887 | 0.000 | 600.887 | 0 | 0 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.560 | 2.098 | 0.511 | 0.171 |
| Parakeet (direct pd.DataFrame) | 3.414 | 2.712 | 0.405 | 0.170 |
| pandas (eager) | — | 5.007 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 403.052 | 98.231 | 501.284 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 394.425 | 0.366 | 394.791 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 165.943 | 0.000 | 165.943 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 164.588 | 0.000 | 164.588 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.486 | 1.887 | 1.255 | 0.529 |
| Parakeet (direct pd.Series) | 4.675 | 2.044 | 0.697 | 0.459 |
| pandas (eager) | — | 24.399 | — | 0.031 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 629.906 | 608.667 | 1,238.573 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 622.172 | 60.153 | 682.324 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 522.767 | 0.000 | 522.767 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 452.460 | 0.000 | 452.460 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.146 | 4.457 | 1.078 | 0.274 |
| Parakeet (direct pd.Series) | 8.416 | 4.648 | 0.589 | 0.280 |
| pandas (eager) | — | 36.486 | — | 0.038 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 527.723 | 525.549 | 1,053.271 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 481.287 | 84.446 | 565.734 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 267.008 | 0.000 | 267.008 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 269.636 | 0.000 | 269.636 | 0 | 0 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.656 | 0.987 | 0.548 | 0.204 |
| Parakeet (direct pd.Series Arrow) | 2.905 | 1.170 | 0.402 | 0.205 |
| pandas (eager, object str) | — | 18.315 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 19.001 | — | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 409.554 | 131.046 | 540.600 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 392.540 | 0.438 | 392.978 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 200.602 | 0.000 | 200.602 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 202.057 | 0.000 | 202.057 | 0 | 0 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.498 | 4.792 | 0.698 | 0.310 |
| Parakeet (direct pd.Series Float64) | 10.351 | 5.638 | 0.387 | 0.308 |
| pandas (eager) | — | 23.706 | — | 0.026 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 534.051 | 145.361 | 679.412 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 368.233 | 0.337 | 368.570 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 302.523 | 0.000 | 302.523 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 298.800 | 0.000 | 298.800 | 0 | 0 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.289 | 1.732 | 0.332 | 0.215 |
| Parakeet (direct pd.DataFrame) | 3.135 | 1.955 | 0.230 | 0.217 |
| pandas (eager) | — | 20.249 | — | 0.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 221.118 | 103.799 | 324.917 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 222.144 | 0.396 | 222.540 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 210.805 | 0.000 | 210.805 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 213.150 | 0.000 | 213.150 | 0 | 0 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.818 | 0.191 | 0.234 | 0.138 |
| Python class + NumPy (eager) | — | 3.135 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 155.973 | 71.626 | 227.599 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 136.320 | 0.000 | 136.320 | 0 | 0 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.132 | 1.949 | 0.203 | 0.114 |
| Parakeet (Alphabet LUT) | 3.155 | 0.604 | 0.191 | 0.112 |
| Parakeet (loop) | 2.588 | Not run on this backend | 0.196 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.517 | — | 0.153 |
| NumPy (broadcast) | — | 7.910 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 133.053 | 54.742 | 187.794 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 129.419 | 54.896 | 184.315 | 0 | 0 |
    | Parakeet (loop) | A100 | 126.555 | 63.473 | 190.029 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 110.753 | 0.000 | 110.753 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 110.409 | 0.000 | 110.409 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 151.403 | 0.000 | 151.403 | 0 | 0 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.888 | 0.289 | 1.530 | 0.899 |
| pandas (eager) | — | 0.348 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas inputs) | A100 | 1,111.477 | 390.350 | 1,501.827 | 13 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 897.692 | 0.000 | 897.692 | 0 | 0 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.886 | 0.605 | 0.266 | 0.160 |
| pandas (eager) | — | 1.373 | — | 0.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas inputs) | A100 | 202.493 | 57.455 | 259.948 | 1 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 158.048 | 0.000 | 158.048 | 0 | 0 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.147 | 1.005 | 0.319 | 0.159 |
| pandas (eager) | — | 6.590 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas input) | A100 | 210.577 | 101.497 | 312.073 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 155.691 | 0.000 | 155.691 | 0 | 0 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.433 | 0.763 | 0.525 | 0.387 |
| pandas (eager) | — | 3.183 | — | 0.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native categorical input) | A100 | 391.301 | 112.442 | 503.743 | 0 | 0 |
    | Parakeet (native categorical input) | 32-core CPU | 384.090 | 0.000 | 384.090 | 0 | 0 |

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
| Parakeet (NumPy broadcast) | 0.285 | 0.532 |
| Parakeet (comprehension) | 0.239 | 0.303 |
| Parakeet (par.* combinators) | 0.211 | 0.305 |
| Parakeet (par.map) | 0.285 | 0.300 |
| Parakeet (for loop) | 0.235 | 0.306 |
| Numba (parallel) | 0.091 | 0.964 |
| Faiss (IndexFlatL2) | 0.051 | 0.001 |
| SciPy (cKDTree) | 2.441 | 0.004 |
| scikit-learn (brute) | 3.820 | 0.011 |
| PyKeOps | 0.068 | 4.069 |
| PyTorch (cdist) | 75.206 | 0.069 |
| NumPy | 7.152 | 0.009 |
| JAX jit (blocked GEMM) | 1.331 | 0.104 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 423.449 | 0.000 | 423.449 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 301.725 | 0.000 | 301.725 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 303.734 | 0.000 | 303.734 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 298.343 | 0.000 | 298.343 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 304.351 | 0.000 | 304.351 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.033 | 0.887 |
| Parakeet (par.nn helpers) | 1.005 | 0.651 |
| Parakeet (comprehension) | 1.121 | 0.744 |
| Parakeet (par.* combinators) | 1.004 | 0.725 |
| Parakeet (for loop) | 0.632 | 0.215 |
| Numba (parallel) | 0.229 | 1.199 |
| PyKeOps | 0.163 | 4.061 |
| SciPy (cdist) | 1.390 | 0.005 |
| PyTorch (cdist) | 86.011 | 0.111 |
| NumPy | 7.930 | 0.009 |
| JAX jit (blocked GEMM) | 0.598 | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 884.576 | 0.000 | 884.576 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 648.432 | 0.000 | 648.432 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 741.384 | 0.000 | 741.384 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 721.742 | 0.000 | 721.742 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 212.983 | 0.000 | 212.983 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.040 | 0.034 |
| Parakeet (comprehension) | 1.036 | 0.002 |
| Parakeet (par.* combinators) | 1.053 | 0.002 |
| Parakeet (par.map) | 1.041 | 0.002 |
| Parakeet (for loop) | 0.996 | 0.002 |
| Numba (parallel) | 3.451 | 0.003 |
| Faiss (IndexFlatL2) | 0.657 | 0.008 |
| SciPy (cKDTree) | 10.831 | 0.012 |
| scikit-learn (brute) | 107.166 | 0.109 |
| PyKeOps | 6.917 | 0.006 |
| PyTorch (cdist) | 86.160 | 0.096 |
| NumPy | 319.291 | 0.325 |
| JAX jit (blocked GEMM) | 3.656 | 0.065 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.830 | 0.000 | 30.830 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.492 | 0.005 |
| Parakeet (par.nn helpers) | 3.936 | 0.006 |
| Parakeet (comprehension) | 4.186 | 0.005 |
| Parakeet (par.* combinators) | 3.658 | 0.005 |
| Parakeet (for loop) | 4.426 | 0.005 |
| Numba (parallel) | 5.392 | 0.009 |
| PyKeOps | 4.771 | 0.006 |
| SciPy (cdist) | 79.997 | 0.078 |
| PyTorch (cdist) | 115.564 | 0.157 |
| NumPy | 349.051 | 0.358 |
| JAX jit (blocked GEMM) | 5.359 | 0.109 |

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
| Parakeet (NumPy broadcast) | 1.318 | 0.630 |
| Parakeet (par.nn helpers) | 1.387 | 0.620 |
| Parakeet (par.* combinators) | 1.151 | 0.761 |
| PyTorch SDPA | 164.993 | 0.487 |
| NumPy | 5.074 | 0.033 |
| JAX jit (causal SDPA) | 1.288 | 0.097 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 626.599 | 0.000 | 626.599 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 616.905 | 0.000 | 616.905 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 757.545 | 0.000 | 757.545 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.953 | 0.411 |
| Parakeet (par.nn helpers) | 1.633 | 0.408 |
| Parakeet (par.* combinators) | 1.699 | 0.537 |
| PyTorch (cross_entropy) | 0.151 | 0.005 |
| NumPy | 2.826 | 0.003 |
| JAX jit (blocked logsumexp) | 2.286 | 0.123 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 407.775 | 0.000 | 407.775 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 405.081 | 0.000 | 405.081 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 533.219 | 0.000 | 533.219 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.473 | 0.259 |
| Parakeet (comprehension) | 0.443 | 0.248 |
| Parakeet (NumPy broadcast) | 0.482 | 0.256 |
| Parakeet (for loop) | 0.451 | 0.247 |
| Numba (parallel) | 0.091 | 1.614 |
| Numba (serial) | 0.312 | 0.315 |
| PyTorch (scatter_add) | 0.517 | 0.001 |
| NumPy | 0.748 | 0.001 |
| JAX jit (segment sum) | 0.557 | 0.060 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 256.267 | 0.000 | 256.267 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 245.440 | 0.000 | 245.440 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 253.571 | 0.000 | 253.571 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 244.790 | 0.000 | 244.790 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.54.1 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`a84a236c4ae7`](https://github.com/iskandr/parakeet/commit/a84a236c4ae7517bb9b066861278ef2ae8aa6c0b).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.54.1/benchmarks)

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
| Parakeet (planned) | 0.144 | 0.444 | 0.853 | 0.317 |
| Parakeet (source order) | 0.151 | 0.479 | 0.352 | 0.136 |
| JAX jit (factored) | 0.177 | 0.552 | 0.188 | 0.129 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 542.158 | 296.950 | 839.108 | 0 | 0 |
    | Parakeet (source order) | A100 | 345.903 | 0.456 | 346.359 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 204.401 | 0.000 | 204.401 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 130.699 | 0.000 | 130.699 | 0 | 0 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.121 | 0.364 | 0.625 | 0.219 |
| Parakeet (source order) | 0.890 | 0.241 | 0.487 | 0.119 |
| JAX jit (factored) | 0.173 | 0.097 | 0.143 | 0.041 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 289.670 | 330.218 | 619.887 | 0 | 0 |
    | Parakeet (source order) | A100 | 224.486 | 257.913 | 482.399 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 215.629 | 0.000 | 215.629 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 117.277 | 0.000 | 117.277 | 0 | 0 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.123 | 0.414 | 0.629 | 0.154 |
| Parakeet (source order) | 0.721 | 0.389 | 0.545 | 0.139 |
| JAX jit (factored) | 0.173 | 0.298 | 0.153 | 0.054 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 295.476 | 328.679 | 624.154 | 0 | 0 |
    | Parakeet (source order) | A100 | 231.964 | 309.024 | 540.988 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 151.847 | 0.000 | 151.847 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 136.585 | 0.000 | 136.585 | 0 | 0 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.249 | 0.555 | 1.214 | 0.144 |
| Parakeet (separate projections) | 0.244 | 0.564 | 1.796 | 0.127 |
| JAX jit (factored) | 0.304 | 2.340 | 5.597 | 0.062 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 376.702 | 741.705 | 1,118.407 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 423.608 | 1,361.625 | 1,785.233 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 125.708 | 0.000 | 125.708 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 123.388 | 0.000 | 123.388 | 0 | 0 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.125 | Not run on this backend | 0.380 | — |
| Parakeet (NVRTC) | 0.126 | Not run on this backend | 0.112 | — |
| JAX jit | 0.201 | 0.257 | 0.102 | 0.013 |
| Parakeet (CPU) | Not run on this backend | 0.269 | — | 0.258 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 191.741 | 185.605 | 377.346 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 14.715 | 94.279 | 108.994 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 256.461 | 0.000 | 256.461 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.447 | 2.030 | 0.914 | 0.558 |
| JAX jit (sorted segment reductions) | 0.484 | 5.838 | 0.338 | 0.202 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 573.778 | 325.924 | 899.702 | 0 | 0 |
    | Parakeet | 32-core CPU | 450.698 | 0.000 | 450.698 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.623 | 1.865 | 0.386 | 0.286 |
| JAX jit (rolling hyperplane JVP) | 3.041 | 4.568 | 0.158 | 0.198 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 215.302 | 162.569 | 377.871 | 0 | 0 |
    | Parakeet | 32-core CPU | 282.016 | 0.000 | 282.016 | 0 | 0 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.637 | 1.953 | 0.603 | 0.531 |
| JAX jit (rolling hyperplanes) | 3.226 | 1.634 | 0.160 | 0.145 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 389.536 | 197.839 | 587.374 | 0 | 0 |
    | Parakeet | 32-core CPU | 423.652 | 0.000 | 423.652 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.014 | 0.372 | 0.564 | 0.435 |
| Parakeet (Arrow input) | 1.770 | 0.801 | 0.439 | 0.266 |
| pandas Categorical | — | 0.083 | — | 0.000 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 514.903 | 32.414 | 547.317 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 300.325 | 126.652 | 426.977 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 326.840 | 0.000 | 326.840 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 263.107 | 0.000 | 263.107 | 0 | 0 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.119 | 0.227 | 0.208 | 0.107 |
| JAX jit (static dictionary) | 0.102 | 0.139 | 0.207 | 0.142 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 135.241 | 69.463 | 204.704 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 105.614 | 0.000 | 105.614 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.200 | 0.575 | 0.417 | 0.317 |
| JAX jit (packed gather) | 0.129 | 0.317 | 0.097 | 0.054 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 338.934 | 64.663 | 403.597 | 0 | 0 |
    | Parakeet | 32-core CPU | 211.285 | 0.000 | 211.285 | 0 | 0 |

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
| Parakeet | 0.503 | 1.067 | 2.486 | 0.308 |
| PyTorch matmul | 0.044 | 42.998 | 0.000 | 0.044 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 593.342 | 1,687.499 | 2,280.841 | 0 | 0 |
    | Parakeet | 32-core CPU | 306.314 | 0.000 | 306.314 | 0 | 0 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.500 | 0.657 | 1.760 | 0.579 |
| PyTorch matmul | 0.070 | 9.973 | 0.000 | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 622.843 | 1,129.757 | 1,752.601 | 0 | 0 |
    | Parakeet | 32-core CPU | 576.934 | 0.000 | 576.934 | 0 | 0 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.514 | 0.936 | 2.423 | 0.218 |
| PyTorch matmul | 0.037 | 5.929 | 0.000 | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 308.899 | 1,947.340 | 2,256.238 | 0 | 0 |
    | Parakeet | 32-core CPU | 216.125 | 0.000 | 216.125 | 0 | 0 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.502 | 0.442 | 1.612 | 0.423 |
| PyTorch matmul | 0.071 | 0.186 | 0.000 | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 339.472 | 1,265.304 | 1,604.776 | 0 | 0 |
    | Parakeet | 32-core CPU | 421.367 | 0.000 | 421.367 | 0 | 0 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.737 | 1.412 | 0.006 | 0.376 |
| PyTorch eager | 0.506 | 1.399 | 0.001 | 0.001 |
| torch.compile | 0.583 | 0.459 | 1.244 | 1.853 |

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
| Parakeet (native module) | 8.463 | 22.247 | 9.456 | 5.152 |
| PyTorch eager | 6.569 | 14.743 | 0.007 | 0.027 |
| torch.compile | 2.893 | 7.532 | 10.847 | 5.540 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 1,490.478 | 1,490.478 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.532 | 0.612 | 3.422 | 1.497 |
| PyTorch eager | 0.076 | 23.881 | 0.101 | 0.049 |
| torch.compile | 0.192 | 23.976 | 6.383 | 15.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,718.896 | 607.527 | 3,326.423 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 732.433 | 0.000 | 732.433 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.576 | 1.265 | 3.407 | 0.617 |
| xarray with CuPy | 0.700 | — | 0.371 | — |
| xarray with NumPy | — | 6.570 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 463.333 | 324.224 | 787.557 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 498.370 | 0.000 | 498.370 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.809 | 1.286 | 0.680 | 0.461 |
| xarray with CuPy | 1.019 | — | 0.153 | — |
| xarray with NumPy | — | 8.360 | — | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 377.941 | 292.753 | 670.694 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 456.612 | 0.000 | 456.612 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.273 | 1.235 | 0.496 | 0.277 |
| CuPy sparse | 0.734 | — | 10.173 | — |
| SciPy sparse | — | 6.572 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 321.383 | 169.131 | 490.514 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 273.154 | 0.000 | 273.154 | 0 | 0 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.299 | 0.640 | 0.554 | 0.329 |
| CuPy | 2.190 | — | 7.045 | — |
| Parakeet (Arrow batch to result) | 2.191 | 1.325 | 0.003 | 0.002 |
| NumPy | — | 0.633 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 320.481 | 224.734 | 545.216 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 323.907 | 0.000 | 323.907 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.306 | 6.820 | 4.007 | 0.757 |
| CuPy | 1.167 | — | 1.202 | — |
| NumPy | — | 3.685 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 747.585 | 187.989 | 935.574 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 642.873 | 0.000 | 642.873 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.628 | 0.480 | 2.252 | 0.761 |
| CuPy | 1.113 | — | 1.903 | — |
| NumPy | — | 2.354 | — | 0.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,126.935 | 1,104.110 | 2,231.045 | 0 | 0 |
    | Parakeet | 32-core CPU | 650.445 | 0.000 | 650.445 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.385 | 0.578 | 0.771 | 0.843 |
| CuPy | 0.658 | — | 1.229 | — |
| NumPy | — | 0.683 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 446.990 | 317.965 | 764.956 | 0 | 0 |
    | Parakeet | 32-core CPU | 840.265 | 0.000 | 840.265 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.228 | 0.454 | 1.241 | 0.487 |
| CuPy | 0.390 | — | 0.342 | — |
| NumPy | — | 0.440 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,117.260 | 118.068 | 1,235.328 | 3 | 0 |
    | Parakeet | 32-core CPU | 484.865 | 0.000 | 484.865 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.390 | 0.810 | 0.998 | 0.826 |
| CuPy | 1.082 | — | 0.108 | — |
| NumPy | — | 1.233 | — | 0.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 572.619 | 417.558 | 990.177 | 5 | 0 |
    | Parakeet | 32-core CPU | 823.448 | 0.000 | 823.448 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.246 | 0.160 | 1.083 | 0.257 |
| CuPy | 0.150 | — | 0.285 | — |
| NumPy | — | 0.439 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 331.252 | 658.062 | 989.314 | 0 | 0 |
    | Parakeet | 32-core CPU | 254.538 | 0.000 | 254.538 | 0 | 0 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.352 | 0.030 | 0.236 | 0.123 |
| RDKit bulk (CPU) | 0.035 | 0.023 | 0.000 | 0.000 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 155.684 | 76.751 | 232.434 | 0 | 0 |
    | Parakeet | 32-core CPU | 122.022 | 0.000 | 122.022 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.418 | 7.959 | 0.013 | 0.009 |
| RDKit parse and bulk (CPU) | 7.522 | 4.966 | 0.008 | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.54.1/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.272 | 0.502 | 0.599 | 0.404 |
| JAX ragged_dot | 0.250 | 3.521 | 3.766 | 0.076 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 440.057 | 146.335 | 586.392 | 0 | 0 |
    | Parakeet | 32-core CPU | 297.160 | 0.000 | 297.160 | 0 | 0 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.253 | 0.266 | 0.248 | 0.158 |
| CuPy | 0.540 | — | 0.664 | — |
| NumPy | — | 1.509 | — | 0.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 177.555 | 66.026 | 243.581 | 0 | 0 |
    | Parakeet | 32-core CPU | 155.446 | 0.000 | 155.446 | 0 | 0 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.210 | 0.226 | 0.222 | 0.125 |
| CuPy | 0.312 | — | 0.206 | — |
| NumPy | — | 0.750 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 151.958 | 66.377 | 218.335 | 0 | 0 |
    | Parakeet | 32-core CPU | 122.816 | 0.000 | 122.816 | 0 | 0 |

<!-- end measurements -->
