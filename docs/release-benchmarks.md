# Release benchmarks

<a id="overview"></a>

Parakeet v2.3.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v2.3.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## Contents

| Category | Benchmarks |
|---|---|
| **Core array, ML &amp; attention** | [1. Exact 1-NN](#exact-1-nn-search) · [2. Gaussian / RBF](#gaussian-rbf-kernel-regression) · [3. Causal attention](#causal-self-attention) · [4. GBDT &amp; trees](#gbdt-histogram-split-and-decision-tree-training) · [5. Linear cross-entropy](#linear-cross-entropy) · [6. nanoGPT &amp; CUDA compilers](#end-to-end-nanogpt-training-nvidia-a100) · [22. PyTorch across compilers](#22-one-pytorch-function-across-compilers) |
| **Scientific, numerical &amp; graph** | [7. 2D bilateral filter](#2d-bilateral-image-filter) · [8. Sinkhorn OT](#sinkhorn-optimal-transport) · [9. Lorenz-63 RK4](#lorenz-63-rk4-chaotic-ode-ensemble) · [10. L2 logistic regression](#l2-regularized-logistic-regression) · [11. Sparse graph &amp; sequence DP](#sparse-graph-and-sequence-dynamic-programming) · [12. Scientific computing (Numba suite)](#scientific-computing-numba-benchmark-suite-32-core-cpu) · [19. N-D causal wavefronts](#19-n-dimensional-causal-wavefronts) |
| **Data-parallel, ragged &amp; irregular** | [17. Distributive index-network planning](#17-distributive-index-network-planning) · [18. Nested CSR log pooling](#18-nested-csr-log-pooling-and-gradient) · [25. Typed posting indexes](#25-typed-posting-indexes) · [27. Irregular histories, tokens &amp; grouped products](#27-irregular-histories-token-counts-and-grouped-products) |
| **Bioinformatics &amp; atomistic** | [13. Bioinformatics &amp; structural biology](#bioinformatics-and-structural-biology-32-core-cpu) · [21. Sub-byte sequence indexing](#21-sub-byte-sequence-indexing) · [24. Sparse products &amp; alignment coverage](#24-sparse-products-and-alignment-coverage) · [26. Periodic atomistic &amp; molecular](#26-periodic-atomistic-and-molecular-workloads) |
| **Tabular, pandas &amp; labeled arrays** | [14. Tabular / pandas &amp; idiomatic Python](#tabular-pandas-and-idiomatic-python-styles) · [20. Dictionary label comparisons](#20-dictionary-label-comparisons) · [23. Labeled climate arrays](#23-labeled-climate-arrays) · [28. JSON &amp; NDJSON parsing](#28-data-parallel-json-and-ndjson-parsing) |
| **Compile times &amp; methodology** | [15. Cold compile times](#cold-compile-times-first-call-vs-warmed-runtime) · [16. Unified suite, methodology &amp; raw data](#hardware-methodology-and-raw-data) · [Multi-GPU scaling (A100–B200)](#multi-gpu-architecture-scaling-a100-h100-h200-b200) |

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 77.3 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 9.154 | 113.292 | 1.669 | 1.392 |
| Parakeet (comprehension) | 9.940 | 114.253 | 0.162 | 0.398 |
| Parakeet (parallel primitives) | 9.987 | 110.870 | 0.610 | 0.398 |
| Parakeet (mapped kernel) | 9.999 | 112.695 | 0.152 | 0.382 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.186 | 411.891 | 0.193 | 0.366 |
| torch.compile | 5.032 | 217.328 | 8.960 | 15.535 |
| PyTorch (blocked GEMM) | 14.587 | 4,942.439 | 0.015 | 5.157 |
| torch.compile (broadcast) | 18.615 | — | 4.506 | — |
| JAX jit | 32.832 | — | 4.764 | — |
| JAX jit (blocked GEMM) | 8.245 | 176.744 | 2.781 | 0.366 |
| Faiss (IndexFlatL2) | 4.935 | 85.456 | 0.078 | 0.154 |
| PyKeOps | 13.505 | 329.155 | 0.139 | 7.391 |
| Numba (parallel) | — | 482.292 | — | 1.861 |
| SciPy (cKDTree) | — | 992.210 | — | 0.827 |
| scikit-learn (brute) | — | 1,812.968 | — | 1.813 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 430.595 | — | 1.381 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,144.209 | 489.019 | 1,633.228 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 143.192 | 1.749 | 144.940 | 4 | 0 |
    | Parakeet (parallel primitives) | A100 | 128.143 | 465.812 | 593.955 | 0 | 0 |
    | Parakeet (mapped kernel) | A100 | 132.858 | 1.799 | 134.657 | 4 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,110.877 | 0.000 | 1,110.877 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 281.756 | 0.000 | 281.756 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 269.900 | 0.000 | 269.900 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 265.218 | 0.000 | 265.218 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count (pairwise fold tiling ablation) {#scaling-exact-1-nn-with-reference-count}

This GPU-only compiler-pass ablation sweeps reference counts with queries (`1,024`) and feature width (`32`) fixed, toggling Parakeet's `pairwise fold tiling` pass on vs. off (`par.options(skip_transforms=("pairwise fold tiling",), blas=False, tensor_cores=False)`) while verifying exact neighbor indices. Even when untiled, vertical fusion eliminates the `O(Q × R)` distance matrix (`0–12 KiB` global scratch) but iterates serially per query; enabling `pairwise fold tiling` adds a `16 KiB/block` shared-memory score tile and compact per-tile summary buffers for a 10–100× speedup. For head-to-head external comparators (`Faiss`, `PyKeOps`, `torch.compile`, `JAX`, `CuPy`, `Numba`, `SciPy`, `scikit-learn`), see [Section 1](#exact-1-nn-search) above.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.611 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.678 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.688 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.750 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.269 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.725 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.454 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.774 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.152 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.082 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.628 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.014 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 12.410 | 50.566 | 0.892 | 1.404 |
| Parakeet (nn helpers) | 12.410 | 48.876 | 0.154 | 0.147 |
| Parakeet (comprehension) | 12.392 | 113.870 | 0.855 | 0.476 |
| Parakeet (parallel primitives) | 11.568 | 49.617 | 0.150 | 0.144 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.428 | 446.140 | 0.032 | 0.513 |
| torch.compile | 3.836 | 180.834 | 4.702 | 1.346 |
| PyTorch (blocked GEMM) | 13.107 | 3,323.023 | 0.024 | 3.398 |
| torch.compile (broadcast) | 9.912 | — | 5.286 | — |
| JAX jit | 20.750 | — | 1.825 | — |
| JAX jit (blocked GEMM) | 6.198 | 265.550 | 2.520 | 0.362 |
| PyKeOps | 11.086 | 283.289 | 0.117 | 5.901 |
| Numba (parallel) | — | 324.628 | — | 1.522 |
| SciPy (cdist) | — | 4,975.127 | — | 5.141 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 341.980 | — | 2.324 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 128.969 | 744.394 | 873.363 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 134.238 | 1.442 | 135.680 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 129.502 | 707.053 | 836.555 | 0 | 0 |
    | Parakeet (parallel primitives) | A100 | 131.006 | 1.428 | 132.434 | 3 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,326.033 | 0.000 | 1,326.033 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 94.885 | 0.000 | 94.885 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 344.395 | 0.000 | 344.395 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 91.486 | 0.000 | 91.486 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 5.017 | 71.056 | 0.273 | 0.397 |
| Parakeet (nn helpers) | 5.005 | 70.892 | 0.175 | 0.185 |
| Parakeet (parallel primitives) | 4.124 | 70.658 | 2.365 | 0.430 |
| CuPy | 37.511 | — | 1.119 | — |
| PyTorch SDPA | 3.389 | 8,267.540 | 0.016 | 8.784 |
| torch.compile | 3.448 | 7,928.380 | 0.134 | 8.560 |
| JAX jit | 6.596 | — | 2.552 | — |
| JAX jit (causal SDPA) | 6.652 | 605.617 | 0.671 | 0.535 |
| Numba (parallel) | — | 550.518 | — | 1.852 |
| NumPy | — | 3,750.769 | — | 4.112 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 158.668 | 102.133 | 260.801 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 158.716 | 3.892 | 162.608 | 3 | 0 |
    | Parakeet (parallel primitives) | A100 | 240.583 | 2,113.019 | 2,353.602 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 310.679 | 0.000 | 310.679 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 106.402 | 0.000 | 106.402 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 355.395 | 0.000 | 355.395 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel primitives) | 0.715 | 2.490 | 0.527 | 0.186 |
| Parakeet (comprehension) | 0.722 | 2.439 | 0.395 | 0.179 |
| Parakeet (array expressions) | 0.812 | 2.350 | 0.182 | 0.181 |
| Parakeet (for loop) | 0.835 | 2.510 | 0.289 | 0.179 |
| CuPy | 6.733 | — | 1.123 | — |
| PyTorch (scatter_add) | 10.654 | 37.923 | 0.066 | 0.038 |
| torch.compile | 5.377 | 38.221 | 0.815 | 0.969 |
| JAX jit | 6.838 | — | 0.419 | — |
| JAX jit (segment sum) | 8.627 | 42.063 | 0.412 | 0.099 |
| Numba (parallel) | — | 12.472 | — | 1.382 |
| Numba (serial) | — | 20.902 | — | 0.335 |
| NumPy | — | 59.397 | — | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | A100 | 182.297 | 335.537 | 517.834 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 169.477 | 217.517 | 386.994 | 1 | 0 |
    | Parakeet (array expressions) | A100 | 172.212 | 1.643 | 173.855 | 4 | 0 |
    | Parakeet (for loop) | A100 | 170.171 | 110.129 | 280.301 | 2 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 179.064 | 0.000 | 179.064 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 172.696 | 0.000 | 172.696 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 174.607 | 0.000 | 174.607 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 173.042 | 0.000 | 173.042 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 630.232 | 35.023 | 3.638 | 1.601 |
| Parakeet (BFS->DFS) | 631.678 | 36.120 | 2.810 | 0.944 |
| XGBoost (CUDA hist, 1 tree) | 8.241 | — | 0.054 | — |
| CatBoost (CUDA, 1 tree) | 1,214.734 | — | 0.361 | — |
| CatBoost (CPU, 1 tree) | — | 138.944 | — | 0.199 |
| scikit-learn (HistGB) | — | 382.459 | — | 0.449 |
| LightGBM (1 tree) | — | 7.910 | — | 0.766 |
| XGBoost (hist, 1 tree) | — | 2.965 | — | 0.376 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 2,130.432 | 188.797 | 2,319.229 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,397.031 | 359.026 | 1,756.057 | 7 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 1,423.258 | 0.000 | 1,423.258 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 900.935 | 0.000 | 900.935 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 356.147 | 14.220 | 0.417 | 0.018 |
| Parakeet (BFS->DFS) | 355.135 | 14.330 | 0.377 | 0.016 |
| XGBoost (CUDA hist, 1 tree) | 8.984 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,208.898 | — | 0.290 | — |
| CatBoost (CPU, 1 tree) | — | 131.851 | — | 0.144 |
| scikit-learn (HistGB) | — | 377.133 | — | 0.388 |
| LightGBM (1 tree) | — | 21.095 | — | 0.128 |
| XGBoost (hist, 1 tree) | — | 2.400 | — | 0.035 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 1.07 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 16.124 | 132.974 | 2.629 | 0.354 |
| Parakeet (nn helpers) | 13.437 | 132.599 | 0.133 | 0.218 |
| Parakeet (parallel primitives) | 12.532 | 131.537 | 0.618 | 0.376 |
| CuPy | 19.271 | — | 0.933 | — |
| PyTorch (cross_entropy) | 6.032 | 213.777 | 0.007 | 0.228 |
| torch.compile | 3.908 | 142.518 | 2.071 | 1.331 |
| JAX jit | 4.406 | — | 2.296 | — |
| JAX jit (blocked logsumexp) | 7.769 | 136.417 | 2.054 | 0.217 |
| Numba (parallel) | — | 933.221 | — | 1.573 |
| NumPy | — | 878.308 | — | 0.870 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,138.786 | 467.669 | 2,606.455 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 112.687 | 1.321 | 114.008 | 2 | 0 |
    | Parakeet (parallel primitives) | A100 | 147.490 | 450.452 | 597.942 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 206.124 | 0.000 | 206.124 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 82.701 | 0.000 | 82.701 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 240.017 | 0.000 | 240.017 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.505 | 11.924 | 0.529 | 0.298 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.529 | 13.632 | 8.987 | 3.329 | 7.2e-08 | 9.2e-08 | 162 |
| Parakeet par.nn.Module FP32 | 2.753 | 6.596 | 6.214 | 2.256 | 5.8e-08 | 7.6e-08 | 166 |
| Parakeet NumPy functional TF32 | 2.830 | Not run on this backend | 6.108 | — | 7.6e-05 | — | 162 |
| Parakeet par.nn.Module TF32 | 2.867 | Not run on this backend | 5.904 | — | 7.7e-05 | — | 166 |
| torch.compile FP32 | 4.369 | 8.683 | 16.907 | 20.347 | 3.8e-08 | 5.8e-08 | — |
| torch.compile TF32 | 5.224 | — | 6.217 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 4.546 | — | 10.586 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.292 | 14.437 | 58.271 | 0.553 | 9.7e-08 | 1e-07 | — |
| JAX jit TF32 | 1.943 | — | 18.471 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,531.502 | 3,066.776 | 8,598.278 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 3,309.613 | 2,704.466 | 6,014.078 | 17 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,854.682 | 3,024.607 | 5,879.289 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,973.378 | 2,731.359 | 5,704.737 | 21 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,269.311 | 0.000 | 3,269.311 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,203.286 | 0.000 | 2,203.286 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 23.001 | 66.603 | 0.036 | 0.100 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.341 | 66.589 | 5.076 | 2.869 | 1.6e-07 | 1.7e-07 | 285 |
| Parakeet par.nn.Module FP32 | 12.544 | 56.882 | 4.758 | 2.729 | 1.6e-07 | 2e-07 | 294 |
| Parakeet NumPy functional TF32 | 6.078 | Not run on this backend | 4.790 | — | 7.8e-05 | — | 293 |
| Parakeet par.nn.Module TF32 | 6.227 | Not run on this backend | 4.461 | — | 7.8e-05 | — | 302 |
| torch.compile FP32 | 10.032 | 45.562 | 13.024 | 7.996 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.123 | — | 10.185 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.485 | — | 10.688 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.224 | 116.332 | 87.561 | 0.817 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.813 | — | 27.667 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,439.122 | 259.197 | 4,698.319 | 36 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,359.860 | 63.845 | 4,423.704 | 39 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,683.222 | 761.265 | 4,444.488 | 37 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,565.263 | 564.502 | 4,129.765 | 43 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,715.423 | 0.000 | 2,715.423 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,603.756 | 0.000 | 2,603.756 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.261 | 385.210 | 0.070 | 0.626 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.725 | 369.509 | 6.294 | 3.706 | 1.8e-07 | 1.5e-07 | 395 |
| Parakeet par.nn.Module FP32 | 47.463 | 311.235 | 5.920 | 3.655 | 1.8e-07 | 1.4e-07 | 408 |
| Parakeet NumPy functional TF32 | 16.967 | Not run on this backend | 5.971 | — | 8.2e-05 (4 outlier leaves) | — | 413 |
| Parakeet par.nn.Module TF32 | 20.321 | Not run on this backend | 4.925 | — | 8.2e-05 (6 outlier leaves) | — | 426 |
| torch.compile FP32 | 45.929 | 246.424 | 17.577 | 10.601 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.903 | — | 15.760 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.422 | — | 12.447 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.300 | 511.854 | 80.501 | 1.448 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.637 | — | 28.906 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,543.859 | 65.015 | 5,608.875 | 39 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 5,333.096 | 64.623 | 5,397.719 | 39 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,497.600 | 943.978 | 5,441.579 | 41 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,574.137 | 889.836 | 4,463.973 | 44 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,234.587 | 0.000 | 3,234.587 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 3,181.086 | 0.000 | 3,181.086 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/kernel_emit_ptx.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/parakeet/backends/kernel_emit_ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v2.3.0/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pixel loop) | 5.164 | 69.635 | 1.393 | 1.822 |
| Parakeet (2D comprehension) | 5.293 | 72.161 | 0.369 | 0.437 |
| PyTorch (CUDA eager) | 98.959 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.440 | — | 3.642 | — |
| JAX (CUDA jit) | 13.255 | — | 11.877 | — |
| Numba (parallel) | — | 307.207 | — | 1.157 |
| PyTorch (shifted stencil) | — | 4,256.685 | — | 4.437 |
| PyTorch (torch.compile) | — | 1,333.106 | — | 15.573 |
| JAX (jit shifted stencil) | — | 927.849 | — | 1.245 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pixel loop) | A100 | 1,195.978 | 164.534 | 1,360.513 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 199.481 | 159.485 | 358.966 | 0 | 0 |
    | Parakeet (per-pixel loop) | 32-core CPU | 1,752.309 | 0.000 | 1,752.309 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 363.608 | 0.000 | 363.608 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (materialized cost matrix) | 3.484 | 18.143 | 2.285 | 0.480 |
| Parakeet (streaming O(N) memory) | 51.240 | 92.454 | 0.668 | 0.596 |
| PyTorch (CUDA eager) | 16.003 | — | 0.229 | — |
| PyTorch (CUDA torch.compile) | 3.352 | — | 0.691 | — |
| JAX (CUDA jit) | 5.213 | — | 0.438 | — |
| Numba (parallel online) | — | 309.007 | — | 1.691 |
| PyTorch (cdist + logsumexp) | — | 154.354 | — | 0.155 |
| PyTorch (torch.compile) | — | 56.112 | — | 1.050 |
| JAX (jit + logsumexp) | — | 77.493 | — | 0.205 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (materialized cost matrix) | A100 | 1,358.244 | 903.298 | 2,261.541 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | A100 | 334.106 | 274.839 | 608.945 | 0 | 0 |
    | Parakeet (materialized cost matrix) | 32-core CPU | 454.551 | 0.000 | 454.551 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | 32-core CPU | 502.457 | 0.000 | 502.457 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-trajectory loop) | 5.264 | 63.272 | 0.207 | 0.222 |
| Parakeet (array expressions) | 6.734 | 64.198 | 0.365 | 0.314 |
| PyTorch (CUDA eager) | 451.747 | — | 0.469 | — |
| PyTorch (CUDA torch.compile) | 20.396 | — | 1.508 | — |
| JAX (CUDA jit) | 14.215 | — | 0.252 | — |
| Numba (parallel) | — | 366.145 | — | 0.822 |
| PyTorch (vectorized RK4) | — | 4,632.531 | — | 4.877 |
| PyTorch (torch.compile) | — | 71.426 | — | 1.601 |
| JAX (jit + fori_loop) | — | 461.476 | — | 0.499 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-trajectory loop) | A100 | 105.188 | 91.228 | 196.416 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 190.536 | 161.018 | 351.554 | 0 | 0 |
    | Parakeet (per-trajectory loop) | 32-core CPU | 152.450 | 0.000 | 152.450 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 247.545 | 0.000 | 247.545 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused single-pass) | 7.905 | 40.931 | 0.689 | 0.299 |
| Parakeet (autodiff) | 28.009 | 42.055 | 0.615 | 1.118 |
| Parakeet (closed-form grad) | 27.308 | 40.657 | 0.455 | 0.322 |
| PyTorch (CUDA autograd) | 38.099 | — | 0.099 | — |
| PyTorch (CUDA torch.compile) | 13.206 | — | 3.345 | — |
| JAX (CUDA jit + value_and_grad) | 8.328 | — | 1.030 | — |
| NumPy (vectorized GD) | — | 200.319 | — | 0.187 |
| Numba (parallel) | — | 39.898 | — | 1.189 |
| PyTorch (autograd GD) | — | 94.127 | — | 0.105 |
| PyTorch (torch.compile) | — | 62.850 | — | 1.544 |
| JAX (jit + value_and_grad) | — | 346.784 | — | 0.445 |
| scikit-learn (L-BFGS solver) | — | 96.138 | — | 0.101 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused single-pass) | A100 | 271.361 | 382.997 | 654.358 | 0 | 0 |
    | Parakeet (autodiff) | A100 | 286.204 | 287.870 | 574.074 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 233.054 | 182.499 | 415.553 | 2 | 0 |
    | Parakeet (fused single-pass) | 32-core CPU | 254.640 | 0.000 | 254.640 | 0 | 0 |
    | Parakeet (autodiff) | 32-core CPU | 1,072.673 | 0.000 | 1,072.673 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 275.344 | 0.000 | 275.344 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-node loop) | 3.860 | 5.668 | 0.354 | 1.192 |
| Parakeet (comprehension) | 4.101 | 7.266 | 0.334 | 0.153 |
| JAX (sorted segment sum) | 7.896 | — | 0.211 | — |
| CuPy (CSR SpMV) | 6.449 | — | 9.700 | — |
| PyTorch (CUDA sparse CSR mm) | 3.231 | — | 0.011 | — |
| SciPy (scipy.sparse CSR) | — | 53.275 | — | 0.058 |
| Numba (parallel) | — | 150.007 | — | 1.235 |
| PyTorch (sparse CSR mm) | — | 10.203 | — | 0.139 |
| JAX (jit segment_sum) | — | 81.931 | — | 0.144 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-node loop) | A100 | 230.147 | 108.092 | 338.239 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 220.966 | 97.900 | 318.866 | 1 | 0 |
    | Parakeet (per-node loop) | 32-core CPU | 1,018.903 | 0.000 | 1,018.903 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 142.231 | 0.000 | 142.231 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pair DP) | 0.652 | 1.749 | 0.409 | 0.172 |
| JAX (batched anti-diagonals) | 4.906 | 62.985 | 0.140 | 0.136 |
| PyTorch (CUDA anti-diagonals) | 77.805 | — | 0.104 | — |
| PyTorch (CUDA torch.compile) | 10.123 | — | 1.807 | — |
| Numba (parallel) | — | 1.743 | — | 0.710 |
| NumPy (anti-diagonal batched) | — | 524.881 | — | 0.533 |
| PyTorch (anti-diagonal batched) | — | 124.550 | — | 0.128 |
| PyTorch (torch.compile) | — | 14.109 | — | 2.420 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pair DP) | A100 | 195.845 | 205.775 | 401.620 | 0 | 0 |
    | Parakeet (per-pair DP) | 32-core CPU | 167.257 | 0.000 | 167.257 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-sequence DP) | 1.196 | 0.457 | 0.506 | 0.209 |
| JAX (jit + lax.scan) | 3.735 | 26.820 | 0.320 | 0.111 |
| PyTorch (CUDA batched vectorized) | 15.261 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.367 | — | 1.302 | — |
| NumPy (batched vectorized) | — | 455.057 | — | 0.472 |
| Numba (parallel) | — | 1.860 | — | 1.048 |
| PyTorch (batched vectorized) | — | 39.965 | — | 0.040 |
| PyTorch (torch.compile) | — | 22.422 | — | 0.827 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-sequence DP) | A100 | 225.086 | 271.438 | 496.524 | 0 | 0 |
    | Parakeet (per-sequence DP) | 32-core CPU | 205.498 | 0.000 | 205.498 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 0.953 | 46.936 | 2.399 | 1.682 |
| Parakeet (comprehension) | 0.942 | 51.985 | 0.192 | 0.178 |
| Parakeet (elementwise map) | 0.945 | 47.356 | 0.192 | 0.164 |
| PyTorch (eager) | 7.535 | 581.799 | 0.079 | 0.615 |
| PyTorch (torch.compile) | 0.987 | 24.934 | 3.374 | 2.428 |
| JAX (jit) | 1.139 | 46.467 | 0.223 | 0.113 |
| NumPy (broadcast) | — | 1,789.556 | — | 1.831 |
| Numba (parallel) | — | 50.571 | — | 0.810 |
| Numba (1T) | — | 907.262 | — | 1.105 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,257.815 | 108.377 | 2,366.191 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 88.630 | 96.945 | 185.575 | 0 | 0 |
    | Parakeet (elementwise map) | A100 | 88.396 | 98.024 | 186.420 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,489.716 | 0.000 | 1,489.716 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 131.692 | 0.000 | 131.692 | 0 | 0 |
    | Parakeet (elementwise map) | 32-core CPU | 122.748 | 0.000 | 122.748 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (2D grid map) | 1.254 | 54.596 | 0.172 | 0.056 |
| Parakeet (comprehension) | 1.405 | 54.387 | 0.223 | 0.147 |
| PyTorch (eager) | 345.162 | 14,267.454 | 0.378 | 14.521 |
| PyTorch (torch.compile) | 58.967 | 3,609.065 | 0.734 | 4.354 |
| JAX (jit) | 61.756 | 1,602.730 | 0.166 | 1.635 |
| NumPy (vectorized) | — | 29,336.063 | — | 29.018 |
| Numba (parallel) | — | 126.908 | — | 0.592 |
| Numba (1T) | — | 1,657.086 | — | 1.820 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (2D grid map) | A100 | 82.329 | 83.917 | 166.245 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 133.356 | 83.547 | 216.903 | 0 | 0 |
    | Parakeet (2D grid map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 88.955 | 0.000 | 88.955 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-body loop) | 0.378 | 2.358 | 0.363 | 0.003 |
| Parakeet (array expressions) | 0.387 | 5.697 | 0.358 | 0.133 |
| Parakeet (comprehension) | 0.438 | 5.754 | 0.361 | 0.142 |
| PyTorch (eager) | 16.915 | 2,145.446 | 0.032 | 2.145 |
| PyTorch (torch.compile) | 1.902 | 41.435 | 7.617 | 3.725 |
| JAX (jit) | 2.119 | 3,874.705 | 0.229 | 3.938 |
| NumPy (broadcast) | — | 7,572.484 | — | 7.553 |
| Numba (parallel) | — | 16.334 | — | 0.424 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-body loop) | A100 | 137.413 | 219.025 | 356.437 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 138.291 | 213.124 | 351.415 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 155.753 | 198.903 | 354.656 | 0 | 0 |
    | Parakeet (per-body loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 124.974 | 0.000 | 124.974 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 134.205 | 0.000 | 134.205 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array slicing) | 1.962 | 2.972 | 0.362 | 0.206 |
| Parakeet (per-cell loop) | 2.127 | 2.919 | 0.317 | 0.188 |
| Parakeet (comprehension) | 2.176 | 6.523 | 0.328 | 0.197 |
| PyTorch (eager) | 8.255 | 251.364 | 0.008 | 0.261 |
| PyTorch (torch.compile) | 1.724 | 5.350 | 0.707 | 0.754 |
| JAX (jit) | 8.963 | 320.579 | 0.101 | 0.362 |
| NumPy (slicing) | — | 474.518 | — | 0.519 |
| Numba (parallel) | — | 5.356 | — | 0.432 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array slicing) | A100 | 161.027 | 192.862 | 353.889 | 0 | 0 |
    | Parakeet (per-cell loop) | A100 | 154.712 | 154.282 | 308.994 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 160.347 | 160.086 | 320.433 | 1 | 0 |
    | Parakeet (array slicing) | 32-core CPU | 196.701 | 0.000 | 196.701 | 0 | 0 |
    | Parakeet (per-cell loop) | 32-core CPU | 182.119 | 0.000 | 182.119 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 186.043 | 0.000 | 186.043 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (prefix scan) | 2.175 | 15.284 | 0.299 | 0.007 |
| Parakeet (SciPy lfilter) | 2.181 | 16.756 | 0.318 | 0.126 |
| PyTorch (parallel scan) | 2.104 | 44.950 | 0.080 | 0.039 |
| PyTorch (torch.compile) | 1.496 | 20.384 | 1.559 | 1.456 |
| JAX (associative_scan) | 3.802 | 84.764 | 1.782 | 0.301 |
| SciPy (lfilter) | — | 220.509 | — | 0.221 |
| Numba (1T) | — | 152.370 | — | 0.260 |
| Numba (parallel) | — | 102.772 | — | 1.285 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (prefix scan) | A100 | 91.559 | 200.690 | 292.249 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 107.510 | 203.353 | 310.863 | 0 | 0 |
    | Parakeet (prefix scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 112.522 | 0.000 | 112.522 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 2.881 | 27.219 | 0.748 | 0.290 |
| Parakeet (comprehension) | 2.890 | 28.341 | 0.784 | 0.279 |
| PyTorch (cdist + scatter) | 4.916 | 175.904 | 0.029 | 0.137 |
| PyTorch (torch.compile) | 2.063 | 133.023 | 1.953 | 1.693 |
| JAX (jit) | 4.958 | 40.941 | 0.600 | 0.094 |
| NumPy (matmul + add.at) | — | 705.679 | — | 0.711 |
| Numba (parallel) | — | 51.072 | — | 2.258 |
| scikit-learn (KMeans, 1 iter) | — | 155.143 | — | 0.172 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 318.278 | 415.813 | 734.091 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 318.220 | 453.383 | 771.603 | 7 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 259.127 | 0.000 | 259.127 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 247.520 | 0.000 | 247.520 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v2.3.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.810 | 0.375 | 0.491 | 0.261 |
| Parakeet (full traceback) | 36.292 | 0.742 | 0.775 | 0.399 |
| Parakeet (Biotite sequences to score) | 11.863 | 2.393 | 0.573 | 0.346 |
| CuPy RawKernel (Gotoh affine DP) | 4.970 | — | 0.106 | — |
| Biopython (C PairwiseAligner) | — | 13.280 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.518 | — | 0.023 |
| parasail (C SIMD) | — | 9.596 | — | 0.010 |
| Numba (parallel) | — | 0.329 | — | 1.038 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 289.307 | 185.331 | 474.638 | 0 | 0 |
    | Parakeet (full traceback) | A100 | 556.450 | 172.249 | 728.699 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 336.353 | 216.273 | 552.626 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 257.044 | 0.000 | 257.044 | 0 | 0 |
    | Parakeet (full traceback) | 32-core CPU | 393.418 | 0.000 | 393.418 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 340.703 | 0.000 | 340.703 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.596 | 0.269 | 0.564 | 1.794 |
| Parakeet (naive DP) | 23.511 | 3.268 | 0.337 | 0.146 |
| Parakeet (list[str] to result) | 2.160 | 0.772 | 0.605 | 0.251 |
| Parakeet (pandas Arrow strings to result) | 2.342 | 0.892 | 0.277 | 0.189 |
| CuPy RawKernel (Myers 64-bit) | 0.260 | — | 0.159 | — |
| edlib (C++ Myers) | — | 6.231 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.805 | — | 0.005 |
| Numba (parallel) | — | 5.999 | — | 1.648 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 206.089 | 187.624 | 393.713 | 0 | 0 |
    | Parakeet (naive DP) | A100 | 170.156 | 135.800 | 305.956 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 358.235 | 235.911 | 594.146 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 264.695 | 1.446 | 266.141 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 1,644.740 | 0.000 | 1,644.740 | 0 | 0 |
    | Parakeet (naive DP) | 32-core CPU | 140.155 | 0.000 | 140.155 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 247.532 | 0.000 | 247.532 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 184.660 | 0.000 | 184.660 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.224 | 0.498 | 0.707 | 0.306 |
| PyTorch (float32) | 0.889 | 8.277 | 0.138 | 0.011 |
| PyTorch (torch.compile float32) | 0.824 | 3.320 | 3.436 | 2.414 |
| JAX (jit float32) | 0.455 | 14.368 | 1.692 | 0.081 |
| RDKit (C++ BulkTanimoto) | — | 291.836 | — | 0.292 |
| Numba (parallel) | — | 0.910 | — | 0.698 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 158.911 | 540.740 | 699.651 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 301.701 | 0.000 | 301.701 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-structure map) | 0.634 | 0.322 | 3.040 | 1.752 |
| Parakeet (comprehension) | 0.762 | 0.286 | 3.248 | 0.711 |
| Parakeet (Biotite atoms to result) | 2.408 | 1.149 | 3.057 | 0.677 |
| PyTorch (batched SVD) | 2.405 | 8.244 | 0.891 | 0.011 |
| JAX (jit batched SVD) | 1.403 | 4.450 | 0.888 | 0.136 |
| NumPy (batched SVD) | — | 27.095 | — | 0.028 |
| Biotite (batched f32) | — | 25.671 | — | 0.026 |
| Numba (parallel) | — | 12.038 | — | 3.509 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-structure map) | A100 | 395.888 | 2,633.157 | 3,029.045 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 406.193 | 2,830.484 | 3,236.676 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 397.154 | 2,644.815 | 3,041.968 | 0 | 0 |
    | Parakeet (per-structure map) | 32-core CPU | 1,749.159 | 0.000 | 1,749.159 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 708.179 | 0.000 | 708.179 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 673.577 | 0.000 | 673.577 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel pileup) | 0.447 | 4.586 | 0.382 | 0.164 |
| PyTorch (scatter_add) | 0.304 | 21.189 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.426 | 31.485 | 0.065 | 0.070 |
| NumPy (6× bincount) | — | 55.252 | — | 0.061 |
| Numba (1T) | — | 20.880 | — | 0.234 |
| Numba (parallel) | — | 14.463 | — | 1.847 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel pileup) | A100 | 172.394 | 202.001 | 374.395 | 0 | 0 |
    | Parakeet (parallel pileup) | 32-core CPU | 153.004 | 0.000 | 153.004 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-chain loop) | 0.150 | 0.325 | 0.317 | 0.159 |
| Parakeet (comprehension) | 0.157 | 0.407 | 0.445 | 0.187 |
| Parakeet (array expressions) | 0.353 | 1.417 | 1.186 | 1.160 |
| Parakeet (Biotite atoms to result) | 2.805 | 1.466 | 1.924 | 0.975 |
| PyTorch (vectorized) | 0.482 | 279.253 | 0.007 | 0.184 |
| PyTorch (torch.compile) | 0.122 | 0.447 | 1.978 | 1.719 |
| JAX (jit) | 0.251 | 2.623 | 0.427 | 0.104 |
| NumPy (broadcast) | — | 43.057 | — | 0.050 |
| Biotite (dihedral) | — | 42.749 | — | 0.043 |
| Numba (parallel) | — | 0.363 | — | 0.816 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-chain loop) | A100 | 182.345 | 127.218 | 309.563 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 278.101 | 158.294 | 436.394 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 785.556 | 382.993 | 1,168.550 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,378.333 | 524.155 | 1,902.488 | 0 | 0 |
    | Parakeet (per-chain loop) | 32-core CPU | 155.142 | 0.000 | 155.142 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 182.919 | 0.000 | 182.919 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,152.926 | 0.000 | 1,152.926 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 968.817 | 0.000 | 968.817 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (cell list) | 2.279 | 0.428 | 1.490 | 0.374 |
| Parakeet (comprehension) | 1.992 | 0.642 | 0.328 | 0.116 |
| Parakeet (pair filter) | 1.941 | 1.802 | 0.438 | 0.105 |
| Parakeet (Biotite atoms to result) | 4.094 | 2.183 | 0.351 | 0.125 |
| PyTorch (cdist + nonzero) | 1.099 | 108.435 | 0.043 | 0.093 |
| JAX (jit pairwise + nonzero) | 6.735 | 232.382 | 1.293 | 0.629 |
| SciPy (cKDTree.query_pairs) | — | 5.578 | — | 0.006 |
| Biotite (CellList) | — | 7.446 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.250 | — | 1.034 |
| SciPy (cdist full matrix) | — | 112.452 | — | 0.113 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (cell list) | A100 | 497.179 | 976.785 | 1,473.965 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 158.482 | 162.021 | 320.503 | 1 | 0 |
    | Parakeet (pair filter) | A100 | 175.741 | 253.581 | 429.322 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 177.795 | 163.389 | 341.184 | 2 | 0 |
    | Parakeet (cell list) | 32-core CPU | 369.920 | 0.000 | 369.920 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 111.515 | 0.000 | 111.515 | 0 | 0 |
    | Parakeet (pair filter) | 32-core CPU | 101.029 | 0.000 | 101.029 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 120.206 | 0.000 | 120.206 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling hash) | 2.107 | 3.126 | 0.350 | 0.143 |
| Parakeet (read comprehension) | 3.246 | 3.962 | 0.502 | 0.162 |
| Parakeet (FASTQ text pairs to result) | 8.047 | 9.655 | 0.339 | 0.151 |
| CuPy RawKernel (rolling 21-mer) | 0.671 | — | 1.214 | — |
| Numba (parallel rolling) | — | 94.864 | — | 3.402 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling hash) | A100 | 172.752 | 169.793 | 342.545 | 2 | 0 |
    | Parakeet (read comprehension) | A100 | 220.326 | 271.228 | 491.554 | 3 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 191.879 | 131.374 | 323.252 | 3 | 0 |
    | Parakeet (rolling hash) | 32-core CPU | 136.680 | 0.000 | 136.680 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 154.284 | 0.000 | 154.284 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 137.882 | 0.000 | 137.882 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.442 | 0.525 | 0.848 | 0.364 |
| Parakeet (list[str] to result) | 8.367 | 1.574 | 0.240 | 0.165 |
| CuPy RawKernel (unitig scoring) | 3.291 | — | 0.223 | — |
| Numba (same unitig scoring, parallel) | — | 0.679 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 464.518 | 360.067 | 824.586 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 100.420 | 124.573 | 224.993 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 354.888 | 0.000 | 354.888 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 160.027 | 0.000 | 160.027 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 9.472 | 3.465 | 0.838 | 0.417 |
| Parakeet (k-mer + EM) | 13.339 | 21.246 | 0.669 | 0.404 |
| Parakeet (list[str] to abundance) | 27.712 | 18.837 | 0.868 | 0.493 |
| CuPy RawKernel (rolling EC + EM) | 5.001 | — | 1.159 | — |
| Numba (parallel EC + EM) | — | 10.521 | — | 3.983 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 584.843 | 226.421 | 811.265 | 2 | 0 |
    | Parakeet (k-mer + EM) | A100 | 436.656 | 152.157 | 588.813 | 3 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 634.480 | 181.494 | 815.975 | 10 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 409.375 | 0.000 | 409.375 | 0 | 0 |
    | Parakeet (k-mer + EM) | 32-core CPU | 372.553 | 0.000 | 372.553 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 468.171 | 0.000 | 468.171 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (staged pipeline) | 29.888 | 1.440 | 3.443 | 1.953 |
| Parakeet (joint pipeline) | 22.132 | 1.395 | 1.616 | 1.358 |
| CuPy RawKernel (partition + assemble + translate) | 8.553 | — | 0.428 | — |
| Numba (parallel, 32T) | — | 41.961 | — | 10.046 |
| isovar (openvax Python) | — | 8,316.115 | — | 8.297 |
| Python (pure reference) | — | 1,873.233 | — | 1.878 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (staged pipeline) | A100 | 2,160.865 | 834.653 | 2,995.518 | 0 | 0 |
    | Parakeet (joint pipeline) | A100 | 1,034.873 | 525.390 | 1,560.264 | 3 | 0 |
    | Parakeet (staged pipeline) | 32-core CPU | 1,798.903 | 0.000 | 1,798.903 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,346.864 | 0.000 | 1,346.864 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array scatter) | 0.492 | 2.050 | 0.480 | 0.996 |
| Parakeet (pandas, dense keys) | 0.665 | 2.052 | 0.419 | 0.341 |
| Parakeet (SeriesGroupBy .agg) | 0.665 | 2.038 | 0.168 | 0.196 |
| Parakeet (pandas, dynamic keys) | 2.282 | 3.793 | 0.758 | 0.378 |
| Parakeet (direct pd.DataFrame) | 21.133 | 4.638 | 0.411 | 0.263 |
| cuDF (GPU) | 9.879 | — | 0.120 | — |
| pandas (eager) | — | 146.167 | — | 0.152 |
| Polars | — | 19.295 | — | 0.039 |
| DuckDB | — | 6.388 | — | 0.012 |
| Numba (parallel) | — | 17.989 | — | 1.837 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array scatter) | A100 | 203.841 | 250.291 | 454.132 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 157.851 | 253.508 | 411.359 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 158.566 | 1.607 | 160.172 | 6 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 364.883 | 375.045 | 739.928 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 369.010 | 5.385 | 374.395 | 22 | 0 |
    | Parakeet (array scatter) | 32-core CPU | 855.703 | 0.000 | 855.703 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 334.599 | 0.000 | 334.599 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 190.392 | 0.000 | 190.392 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 368.441 | 0.000 | 368.441 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 253.568 | 0.000 | 253.568 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.598 | 6.721 | 1.884 | 1.464 |
| Parakeet (direct pd.DataFrame) | 30.297 | 7.812 | 1.329 | 0.008 |
| cuDF (GPU) | 7.925 | — | 0.016 | — |
| pandas (eager) | — | 199.005 | — | 0.203 |
| Polars | — | 23.065 | — | 0.023 |
| DuckDB | — | 6.049 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,500.341 | 352.524 | 1,852.865 | 13 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,264.108 | 7.385 | 1,271.493 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,443.234 | 0.000 | 1,443.234 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.494 | 2.598 | 0.756 | 0.313 |
| Parakeet (direct pd.DataFrame) | 12.656 | 4.746 | 0.477 | 0.298 |
| cuDF (GPU) | 18.228 | — | 0.054 | — |
| pandas (eager) | — | 58.136 | — | 0.069 |
| Polars | — | 20.296 | — | 0.047 |
| DuckDB | — | 4.723 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 438.937 | 295.665 | 734.602 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 441.175 | 5.152 | 446.327 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 303.465 | 0.000 | 303.465 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 284.184 | 0.000 | 284.184 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.331 | 4.253 | 0.192 | 0.132 |
| Parakeet (direct pd.DataFrame) | 22.233 | 4.825 | 0.149 | 0.005 |
| pandas (eager) | — | 40.791 | — | 0.048 |
| Polars | — | 20.688 | — | 0.022 |
| DuckDB | — | 40.186 | — | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 102.510 | 82.699 | 185.209 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 101.734 | 0.517 | 102.252 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 123.151 | 0.000 | 123.151 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.925 | 3.480 | 0.954 | 0.545 |
| Parakeet (direct pd.Series) | 35.001 | 4.356 | 0.678 | 0.540 |
| cuDF (GPU) | 9.928 | — | 0.076 | — |
| pandas (eager) | — | 204.576 | — | 0.208 |
| Polars | — | 102.391 | — | 0.139 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 563.706 | 375.256 | 938.962 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 558.212 | 4.501 | 562.713 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 535.385 | 0.000 | 535.385 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 530.370 | 0.000 | 530.370 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.018 | 8.992 | 1.129 | 0.493 |
| Parakeet (direct pd.Series) | 44.460 | 9.114 | 0.732 | 0.486 |
| cuDF (GPU) | 18.531 | — | 4.440 | — |
| pandas (eager) | — | 343.267 | — | 0.342 |
| Polars | — | 68.630 | — | 0.078 |
| Numba (1T) | — | 77.860 | — | 0.409 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 569.626 | 538.425 | 1,108.051 | 5 | 0 |
    | Parakeet (direct pd.Series) | A100 | 576.419 | 5.901 | 582.319 | 12 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 474.262 | 0.000 | 474.262 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 467.834 | 0.000 | 467.834 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.454 | 1.197 | 0.242 | 0.107 |
| Parakeet (direct pd.Series Arrow) | 10.636 | 1.446 | 0.144 | 0.090 |
| cuDF (GPU) | 2.378 | — | 0.008 | — |
| pandas (eager, object str) | — | 87.041 | — | 0.091 |
| pandas (eager, pyarrow str) | — | 89.654 | — | 0.099 |
| Polars | — | 102.510 | — | 0.113 |
| PyArrow (compute) | — | 83.541 | — | 0.086 |
| DuckDB | — | 80.049 | — | 0.080 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 119.947 | 115.145 | 235.092 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 126.032 | 0.819 | 126.851 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 102.932 | 0.000 | 102.932 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 86.223 | 0.000 | 86.223 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.706 | 8.402 | 0.577 | 0.173 |
| Parakeet (direct pd.Series Float64) | 19.928 | 13.133 | 0.252 | 0.137 |
| cuDF (GPU) | 8.654 | — | 0.021 | — |
| pandas (eager) | — | 293.007 | — | 0.307 |
| Polars | — | 64.370 | — | 0.085 |
| DuckDB | — | 106.269 | — | 0.136 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 204.009 | 362.183 | 566.192 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 203.851 | 2.473 | 206.323 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 159.756 | 0.000 | 159.756 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 120.014 | 0.000 | 120.014 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.604 | 7.613 | 0.352 | 0.151 |
| Parakeet (direct pd.DataFrame) | 18.367 | 8.074 | 0.216 | 0.141 |
| cuDF (GPU) | 11.648 | — | 0.609 | — |
| pandas (eager) | — | 223.097 | — | 0.226 |
| Polars | — | 272.880 | — | 0.288 |
| DuckDB | — | 9.997 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 186.942 | 157.668 | 344.609 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 188.398 | 0.881 | 189.278 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 139.993 | 0.000 | 139.993 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 129.904 | 0.000 | 129.904 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.223 | 0.525 | 0.187 | 0.126 |
| PyTorch (eager) | 0.753 | 30.056 | 0.046 | 0.072 |
| PyTorch (torch.compile) | 0.141 | 0.592 | 3.492 | 1.992 |
| JAX (jit) | 0.241 | 1.755 | 0.275 | 0.037 |
| Python class + NumPy (eager) | — | 80.302 | — | 0.079 |
| Numba (parallel) | — | 5.998 | — | 0.373 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 87.095 | 94.650 | 181.745 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 119.328 | 0.000 | 119.328 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.406 | 2.042 | 0.167 | 0.091 |
| Parakeet (Alphabet LUT) | 0.441 | 1.083 | 0.152 | 0.121 |
| Parakeet (loop) | 0.195 | 0.340 | 0.180 | 0.110 |
| PyTorch (eager) | 0.984 | 46.280 | 0.058 | 0.050 |
| PyTorch (torch.compile) | 0.187 | 9.466 | 0.426 | 0.739 |
| JAX (jit) | 0.160 | 50.350 | 0.165 | 0.062 |
| NumPy (broadcast) | — | 56.245 | — | 0.056 |
| Numba (parallel) | — | 5.994 | — | 0.345 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 80.684 | 81.088 | 161.772 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 71.395 | 77.109 | 148.505 | 0 | 0 |
    | Parakeet (loop) | A100 | 83.561 | 91.432 | 174.993 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 86.191 | 0.000 | 86.191 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 118.297 | 0.000 | 118.297 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 107.324 | 0.000 | 107.324 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.410 | 0.989 | 1.627 | 0.818 |
| Parakeet (native pandas inputs) | 4.657 | 1.163 | 0.006 | 0.001 |
| cuDF (GPU) | 24.851 | — | 0.028 | — |
| pandas (eager) | — | 3.108 | — | 0.004 |
| Polars | — | 6.728 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,290.845 | 303.002 | 1,593.848 | 14 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 812.026 | 0.000 | 812.026 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.018 | 0.093 | 0.235 | 0.126 |
| Parakeet (native pandas inputs) | 8.998 | 0.251 | 0.011 | 0.000 |
| cuDF (GPU) | 26.291 | — | 0.026 | — |
| pandas (eager) | — | 8.876 | — | 0.012 |
| Polars | — | 1.287 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 147.323 | 75.702 | 223.025 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 123.786 | 0.000 | 123.786 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.365 | 1.744 | 0.295 | 0.143 |
| Parakeet (native pandas input) | 22.599 | 2.589 | 0.033 | 0.003 |
| cuDF (GPU) | 4.203 | — | 0.006 | — |
| pandas (eager) | — | 63.081 | — | 0.100 |
| Polars | — | 3.514 | — | 0.005 |
| DuckDB | — | 11.391 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 105.011 | 183.349 | 288.360 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 138.301 | 0.000 | 138.301 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.618 | 0.151 | 0.609 | 0.314 |
| Parakeet (native categorical input) | 5.440 | 0.433 | 0.220 | 0.001 |
| cuDF (GPU) | 5.679 | — | 0.010 | — |
| pandas (eager) | — | 32.626 | — | 0.037 |
| Polars | — | 0.788 | — | 0.002 |
| DuckDB | — | 21.516 | — | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 456.267 | 131.737 | 588.005 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 192.692 | 1.107 | 193.799 | 5 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 310.630 | 0.000 | 310.630 | 0 | 0 |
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
| Parakeet (array expressions) | 0.157 | 1.112 |
| Parakeet (comprehension) | 0.160 | 0.265 |
| Parakeet (parallel primitives) | 0.155 | 0.268 |
| Parakeet (mapped kernel) | 0.156 | 0.261 |
| Parakeet (for loop) | 0.153 | 0.265 |
| Numba (parallel) | 5.999 | 0.729 |
| Faiss (IndexFlatL2) | 0.049 | 0.001 |
| SciPy (cKDTree) | 2.142 | 0.003 |
| scikit-learn (brute) | 2.701 | 0.011 |
| PyKeOps | 5.996 | 5.359 |
| NumPy | 7.198 | 0.009 |
| PyTorch (cdist) | 64.700 | 0.050 |
| torch.compile | 0.102 | 3.031 |
| PyTorch (blocked GEMM) | 53.450 | 0.044 |
| torch.compile (blocked GEMM) | 14.994 | 0.123 |
| JAX jit (blocked GEMM) | 0.283 | 0.074 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 976.136 | 0.000 | 976.136 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 262.475 | 0.000 | 262.475 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 266.118 | 0.000 | 266.118 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 257.632 | 0.000 | 257.632 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 262.172 | 0.000 | 262.172 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.374 | 1.179 |
| Parakeet (nn helpers) | 0.376 | 0.093 |
| Parakeet (comprehension) | 0.102 | 0.336 |
| Parakeet (parallel primitives) | 0.318 | 0.089 |
| Parakeet (for loop) | 0.334 | 0.179 |
| Numba (parallel) | 0.083 | 1.137 |
| PyKeOps | 0.228 | 5.391 |
| SciPy (cdist) | 1.355 | 0.004 |
| NumPy | 7.795 | 0.008 |
| PyTorch (cdist) | 77.506 | 0.080 |
| torch.compile | 0.108 | 0.968 |
| PyTorch (blocked GEMM) | 75.995 | 0.061 |
| torch.compile (blocked GEMM) | 20.996 | 0.147 |
| JAX jit (blocked GEMM) | 0.831 | 0.052 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 1,175.386 | 0.000 | 1,175.386 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 89.988 | 0.000 | 89.988 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 332.427 | 0.000 | 332.427 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 86.119 | 0.000 | 86.119 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 175.468 | 0.000 | 175.468 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.782 | 0.263 |
| Parakeet (comprehension) | 0.750 | 0.001 |
| Parakeet (parallel primitives) | 0.752 | 0.001 |
| Parakeet (mapped kernel) | 0.751 | 0.001 |
| Parakeet (for loop) | 0.765 | 0.001 |
| Numba (parallel) | 3.456 | 0.004 |
| Faiss (IndexFlatL2) | 0.613 | 0.006 |
| SciPy (cKDTree) | 10.042 | 0.014 |
| scikit-learn (brute) | 116.974 | 0.123 |
| PyKeOps | 2.344 | 5.371 |
| NumPy | 304.187 | 0.303 |
| PyTorch (cdist) | 79.979 | 0.051 |
| torch.compile | 38.997 | 0.882 |
| PyTorch (blocked GEMM) | 284.051 | 0.295 |
| torch.compile (blocked GEMM) | 0.955 | 0.828 |
| JAX jit (blocked GEMM) | 3.030 | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 258.496 | 0.000 | 258.496 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 1.564 | 0.003 |
| Parakeet (nn helpers) | 3.037 | 0.004 |
| Parakeet (comprehension) | 1.682 | 0.002 |
| Parakeet (parallel primitives) | 1.574 | 0.003 |
| Parakeet (for loop) | 3.697 | 0.005 |
| Numba (parallel) | 4.868 | 0.005 |
| PyKeOps | 4.596 | 5.391 |
| SciPy (cdist) | 73.246 | 0.074 |
| NumPy | 323.839 | 0.321 |
| PyTorch (cdist) | 90.054 | 0.148 |
| torch.compile | 17.596 | 1.016 |
| PyTorch (blocked GEMM) | 308.985 | 0.264 |
| torch.compile (blocked GEMM) | 1.179 | 1.114 |
| JAX jit (blocked GEMM) | 4.021 | 0.064 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.324 | 0.304 |
| Parakeet (nn helpers) | 0.337 | 0.382 |
| Parakeet (parallel primitives) | 0.374 | 0.339 |
| Numba (parallel) | 1.917 | 0.920 |
| NumPy | 5.182 | 0.042 |
| PyTorch SDPA | 140.394 | 0.288 |
| torch.compile | 147.115 | 0.238 |
| JAX jit (causal SDPA) | 1.039 | 0.073 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 296.429 | 0.000 | 296.429 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 378.170 | 0.000 | 378.170 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 334.932 | 0.000 | 334.932 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.694 | 0.221 |
| Parakeet (nn helpers) | 0.689 | 0.079 |
| Parakeet (parallel primitives) | 0.696 | 0.230 |
| Numba (parallel) | 11.998 | 0.571 |
| NumPy | 2.173 | 0.007 |
| PyTorch (cross_entropy) | 11.994 | 0.010 |
| torch.compile | 0.162 | 1.036 |
| JAX jit (blocked logsumexp) | 1.660 | 0.074 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 217.530 | 0.000 | 217.530 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 75.865 | 0.000 | 75.865 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 226.557 | 0.000 | 226.557 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parallel primitives) | 0.117 | 0.178 |
| Parakeet (comprehension) | 0.133 | 0.168 |
| Parakeet (array expressions) | 0.114 | 0.172 |
| Parakeet (for loop) | 0.048 | 0.172 |
| Numba (parallel) | 0.090 | 1.287 |
| Numba (serial) | 0.282 | 0.301 |
| NumPy | 0.744 | 0.001 |
| PyTorch (scatter_add) | 0.634 | 0.001 |
| torch.compile | 0.636 | 0.870 |
| JAX jit (segment sum) | 0.435 | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | 32-core CPU | 174.433 | 0.000 | 174.433 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 164.912 | 0.000 | 164.912 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 168.580 | 0.000 | 168.580 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 168.356 | 0.000 | 168.356 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v2.3.0 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine (sharded across three workers
on CPU and one worker on A100). Both hardware tiers run identical workload
shapes across all 85 registered workloads with symmetric device-agnostic
PyTorch (`eager` and `torch.compile`) and JAX (`jit`) comparators, alongside
Numba, Polars, DuckDB, PyArrow, CuPy RawKernels, cuDF, orjson, isovar, and
domain-specific libraries. Each arm runs five timed calls (with automatic
repeat capping when a single call exceeds 2 s), and pathological >50–100× slow
non-Parakeet stragglers are skipped at `suite` scale. A paired `PARAKEET_BLAS=0`
verification pass re-measures every Parakeet arm on the same machines.

In v1.55.0, oversized array, diverse, and FASTQ `suite` shapes were calibrated
toward ~5 ms best A100 latency while scientific, tree, tabular, and domain
suites were scaled up to `--scale suite` so both devices run realistic shapes.
All A100 stages run in a single unified CUDA 13 environment (`torch 2.16.0+cu132`,
`jax 0.12.2`, `cupy 14.3.0`, `cudf 26.12.00`).
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`e7a05a4b7490`](https://github.com/iskandr/parakeet/commit/e7a05a4b74903e250d1daa8c5d84c28292a29aae).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v2.3.0/benchmarks)

Run the registered suites on the indicated hardware with the following commands.

```bash
python -m benchmarks --device cuda --benchmarks all --scale suite --clean-cache --out-dir results/a100
python -m benchmarks --device cpu --threads 32 --benchmarks all --scale suite --clean-cache --out-dir results/cpu32
python -m benchmarks.gpu_pairwise_fold --output results/a100/pairwise.json
python -m benchmarks.release_comparison cpu results/cpu32/shape_reuse.json --scale release --all-tasks --threads 32 --repeats 11
```

Regenerate the figures and timing tables from the committed bundles with `python -m tools.render_release_benchmarks`.

### Multi-GPU architecture scaling (A100, H100, H200, B200) {#multi-gpu-architecture-scaling-a100-h100-h200-b200}

Identical unmodified Parakeet Python source was also measured on NVIDIA Hopper (`H100 80GB HBM3`, `H200 141GB HBM3e`, `sm_90a`) and Blackwell (`B200 180GB`, `sm_100a`) GPUs via Modal (`CUDA 12.9`, default `PARAKEET_BLAS=1` and pure-compiled `PARAKEET_BLAS=0`, `tests/test_cuda_hardware_agnostic.py` passing on all four GPUs) with zero architecture flags or user-code changes. On `sm_100a`, [`select_cuda_matrix_unit_backend`](https://github.com/iskandr/parakeet/blob/v2.3.0/parakeet/backends/kernel_lower_tiled.py) automatically promotes pipelined warp-specialized TMA + Lock-Free Split-K + hardware RTNE TF32 `tcgen05` + TMEM GEMMs and captures monolithic CUDA graphs for 1-CTA WS-TMA and non-cluster fallback kernels.

#### End-to-end nanoGPT training across GPU generations (TF32, median ms and first-call latency)

| Config &amp; GPU | Parakeet | Parakeet (`BLAS=0`) | Parakeet (`par.nn.Module`) | `torch.compile` | `torch.compile` SDPA | JAX `jit` |
|---|---:|---:|---:|---:|---:|---:|
| `small` · A100 (`sm_80`) | 2.50 (`4.74s`) | 2.25 (`4.38s`) | 2.89 (`4.90s`) | 4.37 (`6.19s`) | 4.62 (`10.63s`) | 1.88 (`18.44s`) |
| `small` · H100 (`sm_90a`) | 1.42 (`2.93s`) | 1.21 (`4.26s`) | 1.64 (`2.90s`) | 2.38 (`3.51s`) | 2.41 (`5.06s`) | 1.32 (`2.87s`) |
| `small` · H200 (`sm_90a`) | 1.93 (`3.56s`) | 1.57 (`5.07s`) | 2.15 (`3.58s`) | 3.29 (`4.44s`) | 3.23 (`6.38s`) | 2.19 (`3.54s`) |
| `small` · B200 (`sm_100a`) | 0.88 (`3.12s`) | 0.93 (`4.43s`) | 1.07 (`2.11s`) | 1.44 (`2.83s`) | 1.51 (`3.55s`) | 1.46 (`3.43s`) |
| `med` · A100 (`sm_80`) | 5.47 (`6.12s`) | 7.19 (`5.22s`) | 5.86 (`4.12s`) | 7.08 (`10.11s`) | 7.62 (`10.65s`) | 5.74 (`27.28s`) |
| `med` · H100 (`sm_90a`) | 2.77 (`3.75s`) | 3.54 (`3.85s`) | 3.10 (`2.86s`) | 3.81 (`5.38s`) | 3.83 (`5.69s`) | 3.48 (`4.55s`) |
| `med` · H200 (`sm_90a`) | 3.96 (`4.47s`) | 4.22 (`4.62s`) | 4.13 (`3.53s`) | 5.57 (`7.40s`) | 5.57 (`7.32s`) | 4.38 (`6.19s`) |
| `med` · B200 (`sm_100a`) | 2.13 (`2.95s`) | 2.71 (`2.67s`) | 2.28 (`2.19s`) | 2.38 (`3.97s`) | 3.11 (`4.73s`) | 4.18 (`6.26s`) |
| `large` · A100 (`sm_80`) | 17.47 (`5.50s`) | 25.69 (`5.04s`) | 19.43 (`5.47s`) | 16.29 (`17.18s`) | 17.36 (`12.67s`) | 20.75 (`30.81s`) |
| `large` · H100 (`sm_90a`) | 8.92 (`3.66s`) | 14.33 (`3.62s`) | 9.10 (`3.64s`) | 7.99 (`7.62s`) | 7.93 (`7.51s`) | 9.64 (`5.43s`) |
| `large` · H200 (`sm_90a`) | 8.80 (`4.16s`) | 14.29 (`4.26s`) | 8.96 (`4.14s`) | 7.86 (`9.99s`) | 7.93 (`9.43s`) | 8.47 (`6.58s`) |
| `large` · B200 (`sm_100a`) | 6.30 (`2.75s`) | 9.45 (`2.65s`) | 6.70 (`2.85s`) | 4.42 (`7.14s`) | 4.98 (`4.73s`) | 7.49 (`6.30s`) |

#### Cross-architecture Parakeet scaling (identical Python source, median ms)

| Workload | 32-core CPU | A100 (`sm_80`) | H100 (`sm_90a`) | H200 (`sm_90a`) | B200 (`sm_100a`) | B200 vs A100 |
|---|---:|---:|---:|---:|---:|---:|
| Exact 1-NN (`12k × 49k × 32`) | 111.70 | 9.59 | 4.63 | 4.49 | 3.35 | 2.87× |
| Gaussian RBF (`12k × 49k × 32`) | 49.11 | 12.36 | 6.12 | 6.16 | 7.12 | 1.73× |
| Causal Attention (`B8 H8 T1024 D64`) | 71.22 | 4.11 | 3.67 | 3.68 | 2.73 | 1.51× |
| Linear Cross-Entropy (`4096 × 256 × 8192`) | 138.76 | 13.65 | 6.93 | 7.10 | 7.28 | 1.87× |
| 2D Bilateral Filter (`3072², 13×13`) | 68.38 | 4.51 | 2.27 | 2.32 | 1.98 | 2.28× |
| Sinkhorn OT (`2048², 60 iters`) | 17.21 | 3.45 | 1.37 | 1.44 | 2.30 | 1.50× |
| Lorenz-63 RK4 (`1M × 500`) | 62.06 | 6.66 | 1.60 | 1.64 | 1.38 | 4.84× |
| L2 Logistic Regression (`100k × 128`, fused) | 39.71 | 7.85 | 5.75 | 5.69 | 5.88 | 1.34× |
| Ragged Grouped Products (`64 groups`) | 1.53 | 0.26 | 0.16 | 0.17 | 0.16 | 1.62× |
| JSON Structural Index (`~23 MB`) | 62.08 | 5.56 | 3.21 | 3.09 | 3.80 | 1.46× |
| NDJSON Columns (`~28 MB`) | 2.93 | 0.69 | 0.32 | 0.34 | 0.25 | 2.71× |
| Nested JSON Extract (`~23 MB`) | 64.85 | 7.29 | 4.74 | 5.48 | 4.77 | 1.53× |
| Isovar Assembly (`2k loci, 100k reads`) | 1.34 | 30.13 | 15.85 | 16.64 | 14.52 | 2.07× |

*Note on Modal H100/H200/B200 environment:* Modal containers used CUDA 12.9 (`torch 2.11.0+cu128`, `cupy 14.3.0`, `jax 0.12.2`); non-Parakeet `faiss-gpu-cu12` (`SIGABRT` on Hopper/Blackwell gVisor) and `torch-cdist` on `nn` (pre-2.15 TF32 `cdist` tolerance) failed inside that container while passing cleanly on GCP A100 (`torch 2.16.0+cu132`, 0 failures across all 85 workloads). All Parakeet arms passed with 0 failures on all five tiers. Full H100/H200/B200 bundles are included in `parakeet-v2.1.0-benchmarks.tar.gz` on the GitHub release.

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
| Parakeet (planned) | 0.171 | 0.581 | 2.299 | 1.767 |
| Parakeet (source order) | 0.175 | 0.605 | 0.180 | 0.078 |
| JAX jit (factored) | 0.191 | 1.903 | 0.173 | 0.053 |
| PyTorch (factored) | 0.102 | 0.179 | 0.069 | 0.002 |
| PyTorch (torch.compile) | 0.108 | 0.179 | 2.741 | 2.253 |
| Numba (factored) | — | 0.166 | — | 0.605 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,958.775 | 311.827 | 2,270.602 | 0 | 0 |
    | Parakeet (source order) | A100 | 171.361 | 0.925 | 172.286 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,602.023 | 0.000 | 1,602.023 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 73.559 | 0.000 | 73.559 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.129 | 0.029 | 0.497 | 0.183 |
| Parakeet (source order) | 3.453 | 0.097 | 0.385 | 0.108 |
| JAX jit (factored) | 0.121 | 0.225 | 0.152 | 0.041 |
| PyTorch (factored) | 0.067 | 0.095 | 0.028 | 0.001 |
| PyTorch (torch.compile) | 0.069 | 0.102 | 0.543 | 0.913 |
| Numba (parallel) | — | 0.040 | — | 0.641 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 133.222 | 356.123 | 489.345 | 0 | 0 |
    | Parakeet (source order) | A100 | 105.053 | 270.704 | 375.757 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 180.143 | 0.000 | 180.143 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 105.049 | 0.000 | 105.049 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.122 | 0.043 | 0.511 | 0.123 |
| Parakeet (source order) | 6.065 | 2.142 | 0.437 | 0.113 |
| JAX jit (factored) | 0.106 | 0.742 | 0.150 | 0.047 |
| PyTorch (factored) | 0.065 | 0.105 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.069 | 0.034 | 0.409 | 0.745 |
| Numba (parallel) | — | 0.031 | — | 0.824 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 136.473 | 367.487 | 503.960 | 0 | 0 |
    | Parakeet (source order) | A100 | 107.468 | 317.939 | 425.407 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 120.015 | 0.000 | 120.015 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 107.570 | 0.000 | 107.570 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.572 | 6.544 | 0.293 | 0.099 |
| Parakeet (separate projections) | 1.574 | 6.603 | 0.177 | 0.086 |
| JAX jit (factored) | 1.788 | 22.848 | 6.814 | 0.091 |
| PyTorch (factored) | 1.511 | 12.434 | 0.005 | 0.008 |
| PyTorch (torch.compile) | 1.550 | 12.305 | 0.675 | 0.803 |
| Numba (factored) | — | 13.330 | — | 0.480 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 141.938 | 3.751 | 145.690 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 152.801 | 9.872 | 162.673 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 82.808 | 0.000 | 82.808 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 72.863 | 0.000 | 72.863 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.167 | 0.493 | 0.156 | 0.135 |
| Parakeet (NVRTC) | 0.170 | Not run on this backend | 0.191 | — |
| JAX jit | 0.195 | 0.547 | 0.145 | 0.016 |
| PyTorch (eager) | 0.291 | 7.278 | 0.014 | 0.007 |
| PyTorch (torch.compile) | 0.106 | 0.503 | 0.556 | 0.828 |
| Numba (parallel) | — | 7.642 | — | 0.631 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 93.353 | 57.641 | 150.994 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 94.045 | 92.322 | 186.367 | 0 | 0 |
    | Parakeet | 32-core CPU | 130.997 | 0.000 | 130.997 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.638 | 1.289 | 1.456 | 1.202 |
| JAX jit (sorted segment reductions) | 1.216 | 33.999 | 0.381 | 0.264 |
| PyTorch (scatter_reduce + autograd) | 1.670 | 33.882 | 0.137 | 0.057 |
| Numba (parallel) | — | 7.283 | — | 1.519 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,154.410 | 273.100 | 1,427.511 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,059.482 | 0.000 | 1,059.482 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.096 | 3.899 | 0.332 | 0.004 |
| JAX jit (rolling hyperplane JVP) | 4.996 | 34.602 | 0.152 | 0.127 |
| PyTorch (rolling hyperplane JVP) | 239.507 | 185.367 | 0.239 | 0.182 |
| Numba (parallel wavefront JVP) | — | 8.946 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 163.303 | 154.509 | 317.812 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.936 | 2.536 | 0.361 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.826 | 10.738 | 0.172 | 0.122 |
| PyTorch (rolling hyperplanes) | 120.121 | 92.241 | 0.216 | 0.096 |
| Numba (parallel wavefront) | — | 4.285 | — | 1.014 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 139.116 | 193.824 | 332.940 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.278 | 0.295 | 1.389 | 1.045 |
| Parakeet (Arrow input) | 20.146 | 8.050 | 0.372 | 0.195 |
| cuDF (GPU Categorical) | 4.207 | — | 0.037 | — |
| pandas Categorical | — | 1.023 | — | 0.002 |
| PyArrow (compute) | — | 372.153 | — | 0.390 |
| Polars (Categorical) | — | 5.644 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,208.707 | 120.861 | 1,329.568 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 215.480 | 121.374 | 336.855 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 853.177 | 0.000 | 853.177 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 181.523 | 0.000 | 181.523 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.140 | 0.099 | 0.206 | 0.082 |
| JAX jit (static dictionary) | 0.196 | 0.457 | 0.080 | 0.042 |
| PyTorch (static dictionary) | 0.085 | 2.504 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.079 | 10.890 | 2.991 | 2.121 |
| Numba (parallel) | — | 0.086 | — | 0.495 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 140.803 | 61.571 | 202.373 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 80.119 | 0.000 | 80.119 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.393 | 2.315 | 1.170 | 0.962 |
| JAX jit (packed gather) | 0.389 | 9.167 | 0.104 | 0.066 |
| PyTorch (packed gather) | 1.639 | 89.307 | 0.090 | 0.086 |
| PyTorch (torch.compile) | 0.281 | 3.239 | 3.186 | 2.116 |
| Numba (parallel) | — | 2.511 | — | 0.526 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,087.222 | 60.253 | 1,147.475 | 0 | 0 |
    | Parakeet | 32-core CPU | 816.371 | 0.000 | 816.371 | 0 | 0 |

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
| Parakeet | 0.323 | 2.030 | 0.280 | 0.137 |
| PyTorch matmul | 0.056 | 3,129.450 | 0.157 | 3.315 |
| torch.compile | 0.128 | 3,205.484 | 0.130 | 3.377 |
| JAX (jit) | 0.139 | 2.133 | 1.322 | 0.030 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 87.149 | 0.113 | 87.262 | 0 | 0 |
    | Parakeet | 32-core CPU | 131.484 | 0.000 | 131.484 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.340 | 0.585 | 0.110 | 0.112 |
| PyTorch matmul | 0.098 | 110.974 | 0.001 | 0.111 |
| torch.compile | 0.119 | 111.975 | 0.161 | 0.226 |
| JAX (jit) | 0.113 | 0.966 | 0.982 | 0.027 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 93.604 | 0.110 | 93.714 | 0 | 0 |
    | Parakeet | 32-core CPU | 107.898 | 0.000 | 107.898 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.348 | 2.188 | 0.168 | 0.108 |
| PyTorch matmul | 0.051 | 3.433 | 0.131 | 0.012 |
| torch.compile | 0.107 | 4.168 | 0.125 | 0.091 |
| JAX (jit) | 0.137 | 1.306 | 1.296 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 21.471 | 0.098 | 21.568 | 0 | 0 |
    | Parakeet | 32-core CPU | 102.517 | 0.000 | 102.517 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.341 | 0.917 | 0.036 | 0.113 |
| PyTorch matmul | 0.093 | 0.324 | 0.001 | 0.002 |
| torch.compile | 0.112 | 0.356 | 0.154 | 0.107 |
| JAX (jit) | 0.112 | 0.555 | 1.275 | 0.024 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 26.668 | 0.101 | 26.769 | 0 | 0 |
    | Parakeet | 32-core CPU | 109.469 | 0.000 | 109.469 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.656 | 3.081 | 0.003 | 0.270 |
| PyTorch eager | 0.498 | 6.221 | 0.001 | 0.004 |
| torch.compile | 0.462 | 1.474 | 1.359 | 1.676 |
| JAX (jit value_and_grad) | 0.227 | 3.134 | 0.230 | 0.072 |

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
| Parakeet (native module) | 7.069 | 16.718 | 7.763 | 3.386 |
| PyTorch eager | 6.835 | 10.096 | 0.009 | 0.128 |
| torch.compile | 2.957 | 4.824 | 5.450 | 4.795 |
| JAX (jit value_and_grad) | 1.210 | 21.056 | 61.390 | 0.699 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 908.836 | 908.836 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.512 | 2.042 | 2.597 | 1.397 |
| PyTorch eager | 0.247 | 0.760 | 0.090 | 0.005 |
| torch.compile | 0.275 | 23.054 | 4.108 | 3.158 |
| JAX (jit) | 0.374 | 1.256 | 9.057 | 0.037 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,997.469 | 463.878 | 2,461.347 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,250.353 | 0.000 | 1,250.353 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.705 | 1.538 | 1.520 | 1.048 |
| Parakeet (resident arrays) | 0.292 | 1.098 | 0.126 | 0.145 |
| xarray with CuPy | 0.776 | — | 0.302 | — |
| JAX (jit) | 0.222 | 35.744 | 0.438 | 0.082 |
| PyTorch (eager) | 0.489 | 13.945 | 0.042 | 0.018 |
| PyTorch (torch.compile) | 0.167 | 8.987 | 3.913 | 2.324 |
| xarray with NumPy | — | 68.045 | — | 0.069 |
| Numba (parallel) | — | 9.307 | — | 0.859 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,149.734 | 329.965 | 1,479.699 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 117.600 | 0.793 | 118.393 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 899.463 | 0.000 | 899.463 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 140.731 | 0.000 | 140.731 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.833 | 0.777 | 0.774 | 0.279 |
| Parakeet (resident arrays) | 0.109 | 0.032 | 0.274 | 0.174 |
| xarray with CuPy | 1.393 | — | 0.163 | — |
| JAX (jit) | 0.121 | 1.228 | 0.271 | 0.037 |
| PyTorch (eager) | 0.156 | 53.995 | 0.076 | 0.054 |
| PyTorch (torch.compile) | 0.068 | 11.995 | 1.219 | 0.826 |
| xarray with NumPy | — | 28.456 | — | 0.042 |
| Numba (parallel) | — | 5.998 | — | 0.582 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 421.139 | 341.797 | 762.936 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 110.717 | 158.229 | 268.946 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 275.133 | 0.000 | 275.133 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 171.764 | 0.000 | 171.764 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.472 | 0.550 | 0.424 | 0.167 |
| CuPy sparse | 1.138 | — | 0.918 | — |
| PyTorch (sparse CSR) | 0.328 | 0.476 | 0.079 | 0.005 |
| JAX (jit segment_sum) | 1.054 | 28.248 | 0.113 | 0.201 |
| SciPy sparse | — | 44.359 | — | 0.046 |
| Numba (parallel) | — | 0.336 | — | 1.106 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 252.821 | 163.180 | 416.001 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 163.747 | 0.000 | 163.747 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.543 | 1.203 | 0.399 | 0.196 |
| CuPy | 2.274 | — | 1.862 | — |
| Parakeet (Arrow batch to result) | 7.216 | 4.506 | 0.011 | 0.005 |
| PyTorch (eager) | 1.152 | 2.193 | 0.124 | 0.005 |
| JAX (jit) | 0.270 | 2.193 | 0.402 | 0.163 |
| NumPy | — | 4.282 | — | 0.008 |
| Numba (parallel) | — | 3.437 | — | 1.384 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 169.015 | 221.797 | 390.812 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 191.158 | 0.000 | 191.158 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.511 | 0.767 | 7.033 | 1.450 |
| CuPy | 1.927 | — | 0.929 | — |
| PyTorch (unique + bincount) | 2.352 | 3.197 | 0.142 | 0.008 |
| JAX (jit sort + segment_sum) | 1.625 | 8.668 | 0.152 | 0.168 |
| NumPy | — | 35.315 | — | 0.042 |
| Numba (parallel) | — | 0.237 | — | 2.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,940.563 | 506.792 | 2,447.355 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 1,312.709 | 0.000 | 1,312.709 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.448 | 0.778 | 2.218 | 1.394 |
| CuPy | 1.088 | — | 1.777 | — |
| PyTorch (eager) | 0.689 | 20.976 | 0.187 | 0.035 |
| JAX (jit) | 7.233 | 16.814 | 1.791 | 0.767 |
| NumPy | — | 67.655 | — | 0.091 |
| Numba (parallel) | — | 23.940 | — | 1.777 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,706.371 | 471.770 | 2,178.141 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,242.836 | 0.000 | 1,242.836 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.412 | 0.413 | 1.673 | 0.241 |
| CuPy | 0.573 | — | 1.091 | — |
| PyTorch (autograd) | 1.070 | 1.151 | 0.107 | 0.004 |
| JAX (jit value_and_grad) | 0.144 | 0.569 | 0.247 | 0.076 |
| NumPy | — | 3.084 | — | 0.003 |
| Numba (parallel) | — | 23.992 | — | 1.442 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,305.135 | 359.142 | 1,664.277 | 0 | 0 |
    | Parakeet | 32-core CPU | 235.612 | 0.000 | 235.612 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.242 | 0.322 | 0.330 | 0.195 |
| CuPy | 0.340 | — | 0.341 | — |
| PyTorch (eager) | 0.242 | 0.541 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.076 | 11.976 | 4.030 | 2.407 |
| JAX (jit) | 0.123 | 0.497 | 0.091 | 0.051 |
| NumPy | — | 1.925 | — | 0.002 |
| Numba (parallel) | — | 11.970 | — | 0.665 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 170.640 | 151.732 | 322.372 | 2 | 0 |
    | Parakeet | 32-core CPU | 191.206 | 0.000 | 191.206 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.439 | 0.657 | 0.582 | 0.404 |
| CuPy | 0.992 | — | 0.002 | — |
| PyTorch (autograd) | 1.302 | 1.827 | 0.002 | 0.060 |
| JAX (jit value_and_grad) | 0.153 | 1.085 | 0.167 | 0.087 |
| NumPy | — | 5.657 | — | 0.008 |
| Numba (parallel) | — | 23.969 | — | 1.134 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 316.018 | 255.142 | 571.160 | 2 | 0 |
    | Parakeet | 32-core CPU | 398.995 | 0.000 | 398.995 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.220 | 0.217 | 0.368 | 0.146 |
| CuPy | 0.137 | — | 0.357 | — |
| PyTorch (eager) | 0.135 | 0.291 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.108 | 0.083 | 0.727 | 0.758 |
| JAX (jit) | 0.104 | 0.134 | 0.388 | 0.040 |
| NumPy | — | 1.601 | — | 0.002 |
| Numba (parallel) | — | 23.987 | — | 2.666 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 136.167 | 138.467 | 274.634 | 0 | 0 |
    | Parakeet | 32-core CPU | 141.644 | 0.000 | 141.644 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.107 | 0.027 | 0.215 | 0.108 |
| RDKit bulk (CPU) | 0.142 | 0.093 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.305 | 0.393 | 0.034 | 0.001 |
| PyTorch (torch.compile) | 0.059 | 0.079 | 0.806 | 1.011 |
| JAX (jit popcount) | 0.100 | 0.033 | 0.073 | 0.054 |
| Numba (parallel) | — | 0.016 | — | 0.534 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 105.456 | 104.965 | 210.421 | 0 | 0 |
    | Parakeet | 32-core CPU | 105.227 | 0.000 | 105.227 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.712 | 30.743 | 0.054 | 0.032 |
| RDKit parse and bulk (CPU) | 30.720 | 19.414 | 0.031 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.251 | 1.488 | 1.318 | 1.073 |
| JAX ragged_dot | 1.106 | 33.814 | 7.501 | 0.085 |
| PyTorch (grouped matmul) | 1.928 | 2.341 | 0.033 | 0.072 |
| Numba (parallel) | — | 2.885 | — | 0.694 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,143.374 | 150.804 | 1,294.177 | 0 | 0 |
    | Parakeet | 32-core CPU | 920.769 | 0.000 | 920.769 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.218 | 0.186 | 0.966 | 0.731 |
| CuPy | 0.594 | — | 0.660 | — |
| PyTorch (eager) | 0.455 | 9.660 | 0.111 | 0.010 |
| PyTorch (torch.compile) | 0.332 | 5.812 | 3.449 | 2.227 |
| JAX (jit) | 0.298 | 4.780 | 0.123 | 0.059 |
| NumPy | — | 14.678 | — | 0.017 |
| Numba (parallel) | — | 0.132 | — | 0.590 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 894.632 | 63.556 | 958.188 | 0 | 0 |
    | Parakeet | 32-core CPU | 725.996 | 0.000 | 725.996 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.208 | 0.065 | 0.156 | 0.092 |
| CuPy | 0.399 | — | 0.215 | — |
| PyTorch (eager) | 0.285 | 5.307 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.322 | 5.355 | 0.293 | 0.668 |
| JAX (jit) | 0.257 | 3.723 | 0.047 | 0.043 |
| NumPy | — | 6.008 | — | 0.007 |
| Numba (parallel) | — | 0.158 | — | 0.337 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 86.567 | 65.083 | 151.650 | 0 | 0 |
    | Parakeet | 32-core CPU | 89.294 | 0.000 | 89.294 | 0 | 0 |

<!-- end measurements -->

## 28. Data-parallel JSON and NDJSON parsing

Three byte-level parsing workloads express `simdjson` / `gpJSON`-style parallel parsing purely in Parakeet's general data-parallel operators with zero parser-specific intrinsics: associative [`par.scan`](operators.md#scan) ([`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan)) for backslash-escape runs, XOR quote parity, and `{}`/`[]` nesting depth, [`IndexFilter`](ir-reference.md#parakeet.syntax.ir.IndexFilter) compaction for structural token indexes, and [`par.parfor`](operators.md#parfor) ([`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap)) over line/record spans for parallel columnar NDJSON and nested JSON field extraction. Every arm is verified element-for-element against Python's `json.loads` (and `structural_index_numpy` on Stage 1), running the exact same Parakeet Python functions on both 32-core CPU and NVIDIA CUDA. [Workloads and references](https://github.com/iskandr/parakeet/blob/v2.3.0/benchmarks/json_parsing.py)

<!-- measurements json_parsing -->

### JSON structural indexing (22.6 MB, 300,000 nested objects)

![JSON structural indexing (22.6 MB, 300,000 nested objects)](assets/release/json_parsing-structural_index.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural scan) | 5.553 | 61.755 | 1.762 | 1.170 |
| CuPy (vectorized) | 10.790 | — | 1.186 | — |
| PyTorch (CUDA vectorized) | 114.132 | — | 0.251 | — |
| JAX (jit associative_scan) | 8.016 | 232.481 | 4.776 | 0.526 |
| NumPy (vectorized) | — | 606.215 | — | 0.604 |
| PyTorch (vectorized) | — | 491.857 | — | 0.483 |
| Numba (serial scan) | — | 91.531 | — | 0.525 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural scan) | A100 | 1,198.050 | 527.474 | 1,725.524 | 0 | 0 |
    | Parakeet (structural scan) | 32-core CPU | 971.011 | 0.000 | 971.011 | 0 | 0 |

### NDJSON log to typed columns (27.7 MB, 500,000 records)

![NDJSON log to typed columns (27.7 MB, 500,000 records)](assets/release/json_parsing-ndjson_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel line parse) | 0.682 | 3.090 | 1.181 | 0.858 |
| CuPy RawKernel (parallel line parse) | 0.811 | — | 0.080 | — |
| cuDF (GPU read_json) | 31.221 | — | 0.121 | — |
| Python (json.loads) | — | 1,523.479 | — | 1.521 |
| orjson (loads) | — | 445.655 | — | 0.448 |
| pandas (read_json) | — | 760.164 | — | 0.783 |
| PyArrow (read_json) | — | 28.200 | — | 0.039 |
| Polars (read_ndjson) | — | 18.266 | — | 0.037 |
| Numba (parallel) | — | 18.623 | — | 2.839 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel line parse) | A100 | 992.497 | 177.394 | 1,169.891 | 0 | 0 |
    | Parakeet (parallel line parse) | 32-core CPU | 849.926 | 0.000 | 849.926 | 0 | 0 |

### Nested JSON array extraction (22.6 MB, 300,000 records)

![Nested JSON array extraction (22.6 MB, 300,000 records)](assets/release/json_parsing-nested_json.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural index + parse) | 7.311 | 63.658 | 1.004 | 0.473 |
| Python (json.loads + extract) | 885.616 | 635.452 | 0.876 | 0.642 |
| orjson (loads + extract) | 633.831 | 464.644 | 0.635 | 0.462 |
| pandas (json_normalize) | — | 2,372.430 | — | 2.476 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural index + parse) | A100 | 717.375 | 259.900 | 977.275 | 6 | 0 |
    | Parakeet (structural index + parse) | 32-core CPU | 402.730 | 0.000 | 402.730 | 0 | 0 |

<!-- end measurements -->
