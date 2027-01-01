# Release benchmarks

<a id="overview"></a>

Parakeet v2.4.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v2.4.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 8.321 | 107.825 | 1.640 | 1.406 |
| Parakeet (comprehension) | 10.004 | 112.807 | 0.164 | 0.395 |
| Parakeet (parallel primitives) | 9.933 | 110.293 | 0.605 | 0.384 |
| Parakeet (mapped kernel) | 9.938 | 112.435 | 0.150 | 0.385 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.194 | 393.591 | 0.189 | 0.425 |
| torch.compile | 5.832 | 217.266 | 8.796 | 15.690 |
| PyTorch (blocked GEMM) | 14.525 | 4,873.698 | 0.015 | 4.869 |
| torch.compile (broadcast) | 18.630 | — | 4.492 | — |
| JAX jit | 32.712 | — | 4.809 | — |
| JAX jit (blocked GEMM) | 8.197 | 164.893 | 2.814 | 0.344 |
| Faiss (IndexFlatL2) | 4.971 | 103.333 | 0.077 | 0.182 |
| PyKeOps | 16.807 | 330.880 | 0.141 | 7.468 |
| Numba (parallel) | — | 477.066 | — | 1.865 |
| SciPy (cKDTree) | — | 828.624 | — | 1.107 |
| scikit-learn (brute) | — | 1,810.990 | — | 1.839 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 410.109 | — | 1.617 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,124.454 | 479.713 | 1,604.168 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 144.738 | 1.783 | 146.521 | 4 | 0 |
    | Parakeet (parallel primitives) | A100 | 127.804 | 460.919 | 588.723 | 0 | 0 |
    | Parakeet (mapped kernel) | A100 | 131.092 | 1.754 | 132.846 | 4 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,107.080 | 0.000 | 1,107.080 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 278.646 | 0.000 | 278.646 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 269.835 | 0.000 | 269.835 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 266.042 | 0.000 | 266.042 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count (pairwise fold tiling ablation) {#scaling-exact-1-nn-with-reference-count}

This GPU-only compiler-pass ablation sweeps reference counts with queries (`1,024`) and feature width (`32`) fixed, toggling Parakeet's `pairwise fold tiling` pass on vs. off (`par.options(skip_transforms=("pairwise fold tiling",), blas=False, tensor_cores=False)`) while verifying exact neighbor indices. Even when untiled, vertical fusion eliminates the `O(Q × R)` distance matrix (`0–12 KiB` global scratch) but iterates serially per query; enabling `pairwise fold tiling` adds a `16 KiB/block` shared-memory score tile and compact per-tile summary buffers for a 10–100× speedup. For head-to-head external comparators (`Faiss`, `PyKeOps`, `torch.compile`, `JAX`, `CuPy`, `Numba`, `SciPy`, `scikit-learn`), see [Section 1](#exact-1-nn-search) above.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 9.435 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.666 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 9.614 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.730 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.348 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.716 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.397 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.762 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.862 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.911 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.551 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.940 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 12.393 | 48.904 | 0.903 | 1.352 |
| Parakeet (nn helpers) | 11.432 | 48.351 | 0.155 | 0.147 |
| Parakeet (comprehension) | 11.426 | 110.708 | 0.844 | 0.453 |
| Parakeet (parallel primitives) | 11.420 | 49.324 | 0.149 | 0.142 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.437 | 414.255 | 0.032 | 0.467 |
| torch.compile | 3.804 | 179.027 | 4.636 | 1.391 |
| PyTorch (blocked GEMM) | 13.101 | 3,139.522 | 0.024 | 3.143 |
| torch.compile (broadcast) | 9.844 | — | 5.266 | — |
| JAX jit | 19.601 | — | 1.820 | — |
| JAX jit (blocked GEMM) | 6.154 | 252.098 | 2.497 | 0.356 |
| PyKeOps | 11.045 | 283.648 | 0.116 | 5.890 |
| Numba (parallel) | — | 322.317 | — | 1.563 |
| SciPy (cdist) | — | 4,983.545 | — | 5.054 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 346.239 | — | 1.451 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 128.297 | 755.544 | 883.840 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 136.225 | 1.413 | 137.638 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 128.861 | 698.179 | 827.039 | 0 | 0 |
    | Parakeet (parallel primitives) | A100 | 129.747 | 1.457 | 131.205 | 3 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,295.363 | 0.000 | 1,295.363 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 95.476 | 0.000 | 95.476 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 340.291 | 0.000 | 340.291 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 89.782 | 0.000 | 89.782 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 5.435 | 69.675 | 0.273 | 0.397 |
| Parakeet (nn helpers) | 5.385 | 69.465 | 0.175 | 0.179 |
| Parakeet (parallel primitives) | 4.135 | 70.528 | 2.349 | 0.431 |
| CuPy | 40.360 | — | 1.106 | — |
| PyTorch SDPA | 3.364 | 8,223.390 | 0.014 | 8.930 |
| torch.compile | 3.473 | 7,984.760 | 0.134 | 8.171 |
| JAX jit | 6.552 | — | 2.628 | — |
| JAX jit (causal SDPA) | 6.544 | 597.616 | 0.653 | 0.504 |
| Numba (parallel) | — | 549.501 | — | 1.841 |
| NumPy | — | 3,793.576 | — | 4.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 156.454 | 104.260 | 260.714 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 158.123 | 3.921 | 162.044 | 3 | 0 |
    | Parakeet (parallel primitives) | A100 | 240.411 | 2,097.214 | 2,337.626 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 315.014 | 0.000 | 315.014 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 105.311 | 0.000 | 105.311 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 352.457 | 0.000 | 352.457 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel primitives) | 0.709 | 2.151 | 0.518 | 0.184 |
| Parakeet (comprehension) | 0.713 | 2.022 | 0.389 | 0.176 |
| Parakeet (array expressions) | 0.824 | 2.148 | 0.181 | 0.180 |
| Parakeet (for loop) | 0.846 | 2.029 | 0.289 | 0.179 |
| CuPy | 6.729 | — | 1.097 | — |
| PyTorch (scatter_add) | 10.647 | 37.489 | 0.067 | 0.038 |
| torch.compile | 5.373 | 38.053 | 0.828 | 0.941 |
| JAX jit | 6.802 | — | 0.471 | — |
| JAX jit (segment sum) | 8.614 | 43.193 | 0.496 | 0.094 |
| Numba (parallel) | — | 5.214 | — | 1.374 |
| Numba (serial) | — | 19.836 | — | 0.331 |
| NumPy | — | 59.496 | — | 0.060 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | A100 | 179.434 | 329.980 | 509.414 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 167.127 | 214.231 | 381.358 | 1 | 0 |
    | Parakeet (array expressions) | A100 | 171.763 | 1.619 | 173.382 | 4 | 0 |
    | Parakeet (for loop) | A100 | 168.307 | 112.209 | 280.516 | 2 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 177.965 | 0.000 | 177.965 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 170.744 | 0.000 | 170.744 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 174.265 | 0.000 | 174.265 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 173.284 | 0.000 | 173.284 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 623.449 | 34.211 | 3.602 | 1.607 |
| Parakeet (BFS->DFS) | 625.179 | 35.448 | 2.805 | 0.948 |
| XGBoost (CUDA hist, 1 tree) | 7.792 | — | 0.054 | — |
| CatBoost (CUDA, 1 tree) | 1,214.145 | — | 0.353 | — |
| CatBoost (CPU, 1 tree) | — | 139.107 | — | 0.203 |
| scikit-learn (HistGB) | — | 383.730 | — | 0.441 |
| LightGBM (1 tree) | — | 8.752 | — | 0.638 |
| XGBoost (hist, 1 tree) | — | 3.160 | — | 0.374 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 2,112.113 | 187.982 | 2,300.095 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,389.425 | 358.795 | 1,748.220 | 7 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 1,429.656 | 0.000 | 1,429.656 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 904.840 | 0.000 | 904.840 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 351.938 | 13.776 | 0.413 | 0.018 |
| Parakeet (BFS->DFS) | 349.008 | 19.349 | 0.370 | 0.014 |
| XGBoost (CUDA hist, 1 tree) | 7.895 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,209.904 | — | 0.293 | — |
| CatBoost (CPU, 1 tree) | — | 135.730 | — | 0.149 |
| scikit-learn (HistGB) | — | 357.450 | — | 0.390 |
| LightGBM (1 tree) | — | 18.419 | — | 0.123 |
| XGBoost (hist, 1 tree) | — | 2.569 | — | 0.034 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 16.007 | 132.183 | 2.582 | 0.347 |
| Parakeet (nn helpers) | 15.483 | 132.970 | 0.133 | 0.216 |
| Parakeet (parallel primitives) | 15.151 | 131.377 | 0.632 | 0.368 |
| CuPy | 19.252 | — | 0.913 | — |
| PyTorch (cross_entropy) | 6.025 | 220.682 | 0.008 | 0.221 |
| torch.compile | 3.901 | 145.181 | 2.058 | 1.310 |
| JAX jit | 4.362 | — | 2.375 | — |
| JAX jit (blocked logsumexp) | 7.509 | 128.274 | 1.637 | 0.202 |
| Numba (parallel) | — | 557.261 | — | 1.390 |
| NumPy | — | 897.626 | — | 0.907 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,110.363 | 450.141 | 2,560.504 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 110.638 | 1.288 | 111.926 | 2 | 0 |
    | Parakeet (parallel primitives) | A100 | 144.520 | 465.988 | 610.508 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 205.171 | 0.000 | 205.171 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 80.496 | 0.000 | 80.496 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 231.558 | 0.000 | 231.558 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.522 | 12.094 | 0.521 | 0.556 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.457 | 13.412 | 8.673 | 3.316 | 7.2e-08 | 9.2e-08 | 162 |
| Parakeet par.nn.Module FP32 | 2.943 | 6.883 | 6.137 | 2.172 | 5.8e-08 | 7.6e-08 | 166 |
| Parakeet NumPy functional TF32 | 2.865 | Not run on this backend | 5.740 | — | 7.6e-05 | — | 162 |
| Parakeet par.nn.Module TF32 | 2.961 | Not run on this backend | 5.791 | — | 7.7e-05 | — | 166 |
| torch.compile FP32 | 4.227 | 9.129 | 16.657 | 20.663 | 6.8e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.314 | — | 6.080 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.403 | — | 10.408 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.307 | 16.215 | 58.289 | 0.563 | 1e-07 | 1e-07 | — |
| JAX jit TF32 | 1.841 | — | 18.430 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,480.518 | 2,823.699 | 8,304.217 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 3,251.543 | 2,690.506 | 5,942.049 | 17 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,796.860 | 2,718.869 | 5,515.729 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,908.753 | 2,690.406 | 5,599.159 | 21 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,258.721 | 0.000 | 3,258.721 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,122.734 | 0.000 | 2,122.734 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.874 | 66.142 | 0.037 | 0.099 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.723 | 77.277 | 4.974 | 2.943 | 1.5e-07 | 1.7e-07 | 285 |
| Parakeet par.nn.Module FP32 | 12.316 | 58.105 | 4.626 | 2.825 | 1.6e-07 | 2e-07 | 294 |
| Parakeet NumPy functional TF32 | 5.930 | Not run on this backend | 4.804 | — | 7.8e-05 | — | 293 |
| Parakeet par.nn.Module TF32 | 6.094 | Not run on this backend | 4.353 | — | 7.8e-05 | — | 302 |
| torch.compile FP32 | 10.633 | 48.339 | 12.953 | 9.366 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.012 | — | 9.908 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.401 | — | 10.351 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.670 | 115.824 | 86.755 | 0.828 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.739 | — | 27.269 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,355.125 | 249.085 | 4,604.210 | 36 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,232.195 | 63.397 | 4,295.592 | 39 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,620.897 | 839.986 | 4,460.883 | 37 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,451.350 | 572.659 | 4,024.009 | 43 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,798.270 | 0.000 | 2,798.270 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,696.241 | 0.000 | 2,696.241 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.022 | 395.708 | 0.070 | 0.650 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.334 | 377.373 | 6.095 | 3.751 | 1.7e-07 | 1.5e-07 | 395 |
| Parakeet par.nn.Module FP32 | 46.932 | 316.379 | 5.821 | 3.630 | 1.8e-07 | 1.4e-07 | 408 |
| Parakeet NumPy functional TF32 | 17.986 | Not run on this backend | 5.868 | — | 8.2e-05 (4 outlier leaves) | — | 413 |
| Parakeet par.nn.Module TF32 | 20.240 | Not run on this backend | 4.852 | — | 8.2e-05 (6 outlier leaves) | — | 426 |
| torch.compile FP32 | 45.374 | 250.830 | 17.267 | 10.646 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.771 | — | 15.454 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.173 | — | 12.188 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.501 | 511.942 | 79.507 | 1.444 | 2e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.573 | — | 28.870 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,373.041 | 64.029 | 5,437.070 | 39 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 5,242.876 | 64.098 | 5,306.974 | 39 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,386.995 | 962.828 | 5,349.823 | 41 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,511.689 | 882.146 | 4,393.834 | 44 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,256.687 | 0.000 | 3,256.687 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 3,206.535 | 0.000 | 3,206.535 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/kernel_emit_ptx.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/parakeet/backends/kernel_emit_ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v2.4.0/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pixel loop) | 4.510 | 69.751 | 1.380 | 1.812 |
| Parakeet (2D comprehension) | 5.283 | 72.114 | 0.369 | 0.418 |
| PyTorch (CUDA eager) | 98.799 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.643 | — | 3.625 | — |
| JAX (CUDA jit) | 13.223 | — | 11.741 | — |
| Numba (parallel) | — | 305.420 | — | 1.154 |
| PyTorch (shifted stencil) | — | 4,577.876 | — | 4.113 |
| PyTorch (torch.compile) | — | 1,216.258 | — | 15.812 |
| JAX (jit shifted stencil) | — | 903.171 | — | 1.244 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pixel loop) | A100 | 1,184.675 | 163.846 | 1,348.521 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 200.187 | 159.074 | 359.260 | 0 | 0 |
    | Parakeet (per-pixel loop) | 32-core CPU | 1,733.529 | 0.000 | 1,733.529 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 343.671 | 0.000 | 343.671 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (materialized cost matrix) | 3.450 | 17.076 | 2.220 | 0.479 |
| Parakeet (streaming O(N) memory) | 39.747 | 86.202 | 0.656 | 0.592 |
| PyTorch (CUDA eager) | 15.927 | — | 0.224 | — |
| PyTorch (CUDA torch.compile) | 3.262 | — | 0.679 | — |
| JAX (CUDA jit) | 5.079 | — | 0.454 | — |
| Numba (parallel online) | — | 300.464 | — | 1.629 |
| PyTorch (cdist + logsumexp) | — | 143.988 | — | 0.145 |
| PyTorch (torch.compile) | — | 55.151 | — | 1.063 |
| JAX (jit + logsumexp) | — | 74.522 | — | 0.199 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (materialized cost matrix) | A100 | 1,330.365 | 866.878 | 2,197.243 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | A100 | 326.719 | 270.685 | 597.404 | 0 | 0 |
    | Parakeet (materialized cost matrix) | 32-core CPU | 457.668 | 0.000 | 457.668 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | 32-core CPU | 505.965 | 0.000 | 505.965 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-trajectory loop) | 5.252 | 61.844 | 0.203 | 0.218 |
| Parakeet (array expressions) | 5.342 | 61.881 | 0.358 | 0.312 |
| PyTorch (CUDA eager) | 453.994 | — | 0.466 | — |
| PyTorch (CUDA torch.compile) | 20.040 | — | 1.212 | — |
| JAX (CUDA jit) | 13.837 | — | 0.236 | — |
| Numba (parallel) | — | 363.824 | — | 0.807 |
| PyTorch (vectorized RK4) | — | 4,381.744 | — | 4.428 |
| PyTorch (torch.compile) | — | 61.121 | — | 1.582 |
| JAX (jit + fori_loop) | — | 462.880 | — | 0.524 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-trajectory loop) | A100 | 104.016 | 89.540 | 193.556 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 186.907 | 158.974 | 345.881 | 0 | 0 |
    | Parakeet (per-trajectory loop) | 32-core CPU | 153.987 | 0.000 | 153.987 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 246.730 | 0.000 | 246.730 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused single-pass) | 8.079 | 32.309 | 0.953 | 0.283 |
| Parakeet (autodiff) | 31.523 | 35.285 | 0.615 | 1.117 |
| Parakeet (closed-form grad) | 27.243 | 33.937 | 0.448 | 0.309 |
| PyTorch (CUDA autograd) | 37.759 | — | 0.097 | — |
| PyTorch (CUDA torch.compile) | 13.237 | — | 3.340 | — |
| JAX (CUDA jit + value_and_grad) | 8.338 | — | 1.020 | — |
| NumPy (vectorized GD) | — | 178.101 | — | 0.204 |
| Numba (parallel) | — | 35.285 | — | 1.103 |
| PyTorch (autograd GD) | — | 92.858 | — | 0.098 |
| PyTorch (torch.compile) | — | 60.562 | — | 1.556 |
| JAX (jit + value_and_grad) | — | 363.978 | — | 0.466 |
| scikit-learn (L-BFGS solver) | — | 125.969 | — | 0.114 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused single-pass) | A100 | 534.454 | 382.645 | 917.099 | 0 | 0 |
    | Parakeet (autodiff) | A100 | 283.063 | 287.333 | 570.397 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 229.967 | 179.667 | 409.634 | 2 | 0 |
    | Parakeet (fused single-pass) | 32-core CPU | 247.269 | 0.000 | 247.269 | 0 | 0 |
    | Parakeet (autodiff) | 32-core CPU | 1,081.264 | 0.000 | 1,081.264 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 272.288 | 0.000 | 272.288 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-node loop) | 3.786 | 8.738 | 0.350 | 1.199 |
| Parakeet (comprehension) | 4.078 | 7.337 | 0.328 | 0.154 |
| JAX (sorted segment sum) | 7.864 | — | 0.211 | — |
| CuPy (CSR SpMV) | 6.455 | — | 9.639 | — |
| PyTorch (CUDA sparse CSR mm) | 3.197 | — | 0.011 | — |
| SciPy (scipy.sparse CSR) | — | 56.011 | — | 0.059 |
| Numba (parallel) | — | 149.990 | — | 1.260 |
| PyTorch (sparse CSR mm) | — | 8.964 | — | 0.015 |
| JAX (jit segment_sum) | — | 83.802 | — | 0.144 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-node loop) | A100 | 230.507 | 104.787 | 335.294 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 216.931 | 96.726 | 313.658 | 1 | 0 |
    | Parakeet (per-node loop) | 32-core CPU | 1,025.105 | 0.000 | 1,025.105 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 143.223 | 0.000 | 143.223 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pair DP) | 0.649 | 1.730 | 0.406 | 0.169 |
| JAX (batched anti-diagonals) | 4.621 | 60.516 | 0.143 | 0.133 |
| PyTorch (CUDA anti-diagonals) | 77.848 | — | 0.102 | — |
| PyTorch (CUDA torch.compile) | 9.951 | — | 1.789 | — |
| Numba (parallel) | — | 5.997 | — | 0.715 |
| NumPy (anti-diagonal batched) | — | 536.485 | — | 0.551 |
| PyTorch (anti-diagonal batched) | — | 118.141 | — | 0.169 |
| PyTorch (torch.compile) | — | 12.571 | — | 2.459 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pair DP) | A100 | 196.679 | 202.055 | 398.734 | 0 | 0 |
    | Parakeet (per-pair DP) | 32-core CPU | 163.796 | 0.000 | 163.796 | 0 | 0 |

### Batched HMM Viterbi (8,000 × 128 × 16)

![Batched HMM Viterbi (8,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-sequence DP) | 4.016 | 1.908 | 0.503 | 0.217 |
| JAX (jit + lax.scan) | 4.504 | 87.472 | 0.337 | 0.162 |
| PyTorch (CUDA batched vectorized) | 15.467 | — | 0.017 | — |
| PyTorch (CUDA torch.compile) | 16.363 | — | 1.284 | — |
| NumPy (batched vectorized) | — | 2,045.317 | — | 2.091 |
| Numba (parallel) | — | 6.144 | — | 1.061 |
| PyTorch (batched vectorized) | — | 90.830 | — | 0.157 |
| PyTorch (torch.compile) | — | 62.871 | — | 0.855 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-sequence DP) | A100 | 221.856 | 269.482 | 491.338 | 0 | 0 |
    | Parakeet (per-sequence DP) | 32-core CPU | 208.140 | 0.000 | 208.140 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 0.949 | 45.604 | 2.364 | 1.711 |
| Parakeet (comprehension) | 0.941 | 51.704 | 0.189 | 0.183 |
| Parakeet (elementwise map) | 0.942 | 46.267 | 0.191 | 0.165 |
| PyTorch (eager) | 7.531 | 581.729 | 0.078 | 0.636 |
| PyTorch (torch.compile) | 1.007 | 24.157 | 3.354 | 2.420 |
| JAX (jit) | 1.143 | 45.200 | 0.220 | 0.112 |
| NumPy (broadcast) | — | 1,852.756 | — | 1.842 |
| Numba (parallel) | — | 52.001 | — | 0.820 |
| Numba (1T) | — | 907.474 | — | 1.128 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,225.528 | 105.384 | 2,330.912 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 86.917 | 96.303 | 183.221 | 0 | 0 |
    | Parakeet (elementwise map) | A100 | 87.775 | 97.316 | 185.091 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,526.240 | 0.000 | 1,526.240 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 136.196 | 0.000 | 136.196 | 0 | 0 |
    | Parakeet (elementwise map) | 32-core CPU | 123.855 | 0.000 | 123.855 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (2D grid map) | 1.253 | 54.365 | 0.172 | 0.056 |
| Parakeet (comprehension) | 1.389 | 54.302 | 0.223 | 0.147 |
| PyTorch (eager) | 345.218 | 14,597.439 | 0.378 | 14.301 |
| PyTorch (torch.compile) | 58.929 | 3,671.075 | 0.741 | 4.458 |
| JAX (jit) | 61.680 | 1,617.754 | 0.158 | 1.632 |
| NumPy (vectorized) | — | 29,660.769 | — | 29.913 |
| Numba (parallel) | — | 127.095 | — | 0.596 |
| Numba (1T) | — | 1,655.855 | — | 1.818 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (2D grid map) | A100 | 81.922 | 84.099 | 166.022 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 133.247 | 83.795 | 217.042 | 0 | 0 |
    | Parakeet (2D grid map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 89.687 | 0.000 | 89.687 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-body loop) | 0.377 | 2.740 | 0.366 | 0.003 |
| Parakeet (array expressions) | 0.389 | 5.446 | 0.356 | 0.150 |
| Parakeet (comprehension) | 0.438 | 5.469 | 0.356 | 0.143 |
| PyTorch (eager) | 16.950 | 2,255.006 | 0.032 | 2.398 |
| PyTorch (torch.compile) | 1.895 | 42.742 | 7.549 | 3.788 |
| JAX (jit) | 2.096 | 4,055.890 | 0.222 | 4.126 |
| NumPy (broadcast) | — | 7,834.773 | — | 7.827 |
| Numba (parallel) | — | 16.188 | — | 0.444 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-body loop) | A100 | 135.763 | 224.142 | 359.906 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 137.510 | 212.126 | 349.636 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 155.101 | 194.673 | 349.774 | 0 | 0 |
    | Parakeet (per-body loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 141.712 | 0.000 | 141.712 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 135.414 | 0.000 | 135.414 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array slicing) | 1.961 | 2.693 | 0.360 | 0.211 |
| Parakeet (per-cell loop) | 2.130 | 2.669 | 0.317 | 0.188 |
| Parakeet (comprehension) | 2.172 | 2.407 | 0.325 | 0.194 |
| PyTorch (eager) | 8.287 | 248.356 | 0.009 | 0.256 |
| PyTorch (torch.compile) | 1.715 | 4.877 | 0.699 | 0.759 |
| JAX (jit) | 8.976 | 325.820 | 0.106 | 0.374 |
| NumPy (slicing) | — | 490.695 | — | 0.539 |
| Numba (parallel) | — | 5.010 | — | 0.428 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array slicing) | A100 | 159.852 | 192.295 | 352.147 | 0 | 0 |
    | Parakeet (per-cell loop) | A100 | 153.713 | 154.896 | 308.609 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 158.640 | 158.504 | 317.144 | 1 | 0 |
    | Parakeet (array slicing) | 32-core CPU | 202.498 | 0.000 | 202.498 | 0 | 0 |
    | Parakeet (per-cell loop) | 32-core CPU | 182.969 | 0.000 | 182.969 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 188.107 | 0.000 | 188.107 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (prefix scan) | 2.171 | 15.470 | 0.298 | 0.008 |
| Parakeet (SciPy lfilter) | 2.175 | 17.413 | 0.312 | 0.124 |
| PyTorch (parallel scan) | 2.109 | 46.136 | 0.079 | 0.073 |
| PyTorch (torch.compile) | 1.501 | 20.770 | 1.532 | 1.482 |
| JAX (associative_scan) | 3.789 | 89.185 | 1.767 | 0.631 |
| SciPy (lfilter) | — | 221.098 | — | 0.223 |
| Numba (1T) | — | 153.692 | — | 0.273 |
| Numba (parallel) | — | 102.670 | — | 1.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (prefix scan) | A100 | 91.933 | 199.391 | 291.324 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 105.366 | 199.530 | 304.896 | 0 | 0 |
    | Parakeet (prefix scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 112.524 | 0.000 | 112.524 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 2.881 | 25.050 | 0.744 | 0.285 |
| Parakeet (comprehension) | 2.873 | 26.471 | 0.773 | 0.278 |
| PyTorch (cdist + scatter) | 4.931 | 188.511 | 0.028 | 0.169 |
| PyTorch (torch.compile) | 2.077 | 131.019 | 1.991 | 1.718 |
| JAX (jit) | 4.922 | 42.833 | 0.615 | 0.093 |
| NumPy (matmul + add.at) | — | 686.821 | — | 0.682 |
| Numba (parallel) | — | 49.209 | — | 2.281 |
| scikit-learn (KMeans, 1 iter) | — | 156.353 | — | 0.173 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 318.293 | 412.032 | 730.325 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 314.568 | 445.790 | 760.358 | 7 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 255.176 | 0.000 | 255.176 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 248.161 | 0.000 | 248.161 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v2.4.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (800 × 128 bp)

![Affine-gap Gotoh scores (800 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 10.330 | 1.225 | 0.493 | 0.262 |
| Parakeet (full traceback) | 52.413 | 2.435 | 0.774 | 0.400 |
| Parakeet (Biotite sequences to score) | 20.049 | 8.500 | 0.572 | 0.353 |
| CuPy RawKernel (Gotoh affine DP) | 5.013 | — | 0.102 | — |
| Biopython (C PairwiseAligner) | — | 53.041 | — | 0.054 |
| Biotite (Cython align_optimal) | — | 90.805 | — | 0.093 |
| parasail (C SIMD) | — | 38.149 | — | 0.039 |
| Numba (parallel) | — | 1.152 | — | 1.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 298.963 | 177.182 | 476.145 | 0 | 0 |
    | Parakeet (full traceback) | A100 | 542.952 | 169.111 | 712.064 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 332.906 | 211.047 | 543.953 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 256.815 | 0.000 | 256.815 | 0 | 0 |
    | Parakeet (full traceback) | 32-core CPU | 393.206 | 0.000 | 393.206 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 340.280 | 0.000 | 340.280 | 0 | 0 |

### Edit distance (4,000 × 256 bp)

![Edit distance (4,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.714 | 0.636 | 0.552 | 1.742 |
| Parakeet (naive DP) | 22.806 | 10.254 | 0.332 | 0.150 |
| Parakeet (list[str] to result) | 3.939 | 2.314 | 0.605 | 0.247 |
| Parakeet (pandas Arrow strings to result) | 2.817 | 1.311 | 0.278 | 0.187 |
| CuPy RawKernel (Myers 64-bit) | 0.264 | — | 0.156 | — |
| edlib (C++ Myers) | — | 24.940 | — | 0.025 |
| rapidfuzz (C++ SIMD) | — | 19.119 | — | 0.019 |
| Numba (parallel) | — | 0.526 | — | 1.571 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 203.103 | 184.489 | 387.592 | 0 | 0 |
    | Parakeet (naive DP) | A100 | 170.067 | 130.774 | 300.840 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 358.528 | 233.918 | 592.446 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 264.036 | 1.470 | 265.506 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 1,596.951 | 0.000 | 1,596.951 | 0 | 0 |
    | Parakeet (naive DP) | 32-core CPU | 136.910 | 0.000 | 136.910 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 240.815 | 0.000 | 240.815 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 182.880 | 0.000 | 182.880 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (512 × 32,768)

![2048-bit Tanimoto 1-NN (512 × 32,768)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.873 | 3.552 | 0.699 | 0.304 |
| PyTorch (float32) | 5.497 | 94.017 | 0.136 | 0.098 |
| PyTorch (torch.compile float32) | 5.010 | 36.205 | 3.395 | 2.362 |
| JAX (jit float32) | 0.986 | 67.706 | 1.505 | 0.130 |
| RDKit (C++ BulkTanimoto) | — | 2,214.894 | — | 2.207 |
| Numba (parallel) | — | 15.562 | — | 0.911 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 156.607 | 534.295 | 690.902 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 297.638 | 0.000 | 297.638 | 0 | 0 |

### Batched Kabsch 3D RMSD (16,000 × 128 CA)

![Batched Kabsch 3D RMSD (16,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-structure map) | 2.102 | 2.031 | 3.013 | 1.703 |
| Parakeet (comprehension) | 3.756 | 2.453 | 3.269 | 0.694 |
| Parakeet (Biotite atoms to result) | 8.083 | 2.891 | 3.035 | 0.659 |
| PyTorch (batched SVD) | 11.189 | 212.617 | 0.969 | 0.096 |
| JAX (jit batched SVD) | 9.498 | 19.072 | 0.917 | 0.149 |
| NumPy (batched SVD) | — | 231.507 | — | 0.232 |
| Biotite (batched f32) | — | 215.821 | — | 0.217 |
| Numba (parallel) | — | 12.047 | — | 3.463 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-structure map) | A100 | 390.031 | 2,610.486 | 3,000.517 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 404.463 | 2,850.348 | 3,254.811 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 391.471 | 2,608.023 | 2,999.494 | 0 | 0 |
    | Parakeet (per-structure map) | 32-core CPU | 1,698.189 | 0.000 | 1,698.189 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 688.894 | 0.000 | 688.894 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 653.800 | 0.000 | 653.800 | 0 | 0 |

### 6-channel BAM pileup (8M reads)

![6-channel BAM pileup (8M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel pileup) | 1.179 | 13.671 | 0.377 | 0.174 |
| PyTorch (scatter_add) | 0.901 | 73.083 | 0.007 | 0.073 |
| JAX (jit scatter) | 1.078 | 110.575 | 0.063 | 0.140 |
| NumPy (6× bincount) | — | 280.413 | — | 0.286 |
| Numba (1T) | — | 83.486 | — | 0.292 |
| Numba (parallel) | — | 22.751 | — | 1.792 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel pileup) | A100 | 171.621 | 197.201 | 368.822 | 0 | 0 |
    | Parakeet (parallel pileup) | 32-core CPU | 150.547 | 0.000 | 150.547 | 0 | 0 |

### Backbone Ramachandran dihedrals (2,000 × 256)

![Backbone Ramachandran dihedrals (2,000 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-chain loop) | 0.155 | 1.172 | 0.311 | 0.158 |
| Parakeet (comprehension) | 0.165 | 1.508 | 0.435 | 0.183 |
| Parakeet (array expressions) | 0.975 | 2.545 | 1.191 | 1.146 |
| Parakeet (Biotite atoms to result) | 7.590 | 3.368 | 1.911 | 0.965 |
| PyTorch (vectorized) | 0.769 | 216.806 | 0.007 | 0.227 |
| PyTorch (torch.compile) | 0.249 | 17.962 | 1.940 | 1.626 |
| JAX (jit) | 0.755 | 19.974 | 0.343 | 0.106 |
| NumPy (broadcast) | — | 189.029 | — | 0.203 |
| Biotite (dihedral) | — | 170.185 | — | 0.178 |
| Numba (parallel) | — | 1.433 | — | 0.802 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-chain loop) | A100 | 178.592 | 125.322 | 303.914 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 269.752 | 157.018 | 426.770 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 792.020 | 381.446 | 1,173.466 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,365.819 | 517.984 | 1,883.803 | 0 | 0 |
    | Parakeet (per-chain loop) | 32-core CPU | 152.627 | 0.000 | 152.627 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 177.684 | 0.000 | 177.684 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,137.544 | 0.000 | 1,137.544 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 956.146 | 0.000 | 956.146 | 0 | 0 |

### C-alpha contact map (8,192 atoms, d < 8 Å)

![C-alpha contact map (8,192 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (cell list) | 2.485 | 0.821 | 1.463 | 0.371 |
| Parakeet (comprehension) | 3.361 | 2.938 | 0.324 | 0.114 |
| Parakeet (pair filter) | 3.204 | 5.119 | 0.432 | 0.106 |
| Parakeet (Biotite atoms to result) | 6.748 | 4.811 | 0.348 | 0.130 |
| PyTorch (cdist + nonzero) | 3.512 | 153.982 | 0.041 | 0.158 |
| JAX (jit pairwise + nonzero) | 23.890 | 860.518 | 1.249 | 0.940 |
| SciPy (cKDTree.query_pairs) | — | 9.863 | — | 0.012 |
| Biotite (CellList) | — | 27.464 | — | 0.032 |
| Numba (parallel O(N^2)) | — | 16.405 | — | 0.996 |
| SciPy (cdist full matrix) | — | 424.615 | — | 0.453 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (cell list) | A100 | 496.763 | 950.435 | 1,447.198 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 156.435 | 158.573 | 315.008 | 1 | 0 |
    | Parakeet (pair filter) | A100 | 174.148 | 247.985 | 422.134 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 176.290 | 159.748 | 336.038 | 2 | 0 |
    | Parakeet (cell list) | 32-core CPU | 366.073 | 0.000 | 366.073 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 109.266 | 0.000 | 109.266 | 0 | 0 |
    | Parakeet (pair filter) | 32-core CPU | 98.174 | 0.000 | 98.174 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 117.866 | 0.000 | 117.866 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling hash) | 1.862 | 3.079 | 0.346 | 0.141 |
| Parakeet (read comprehension) | 2.798 | 3.853 | 0.498 | 0.161 |
| Parakeet (FASTQ text pairs to result) | 7.818 | 7.984 | 0.336 | 0.148 |
| CuPy RawKernel (rolling 21-mer) | 0.675 | — | 1.193 | — |
| Numba (parallel rolling) | — | 91.318 | — | 3.216 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling hash) | A100 | 171.955 | 166.641 | 338.597 | 2 | 0 |
    | Parakeet (read comprehension) | A100 | 218.438 | 270.236 | 488.675 | 3 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 191.776 | 129.889 | 321.666 | 3 | 0 |
    | Parakeet (rolling hash) | 32-core CPU | 134.066 | 0.000 | 134.066 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 151.987 | 0.000 | 151.987 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 135.285 | 0.000 | 135.285 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.449 | 0.433 | 0.839 | 0.356 |
| Parakeet (list[str] to result) | 8.288 | 1.494 | 0.237 | 0.162 |
| CuPy RawKernel (unitig scoring) | 3.302 | — | 0.223 | — |
| Numba (same unitig scoring, parallel) | — | 10.991 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 457.110 | 359.005 | 816.115 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 99.556 | 122.579 | 222.136 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 349.570 | 0.000 | 349.570 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 156.246 | 0.000 | 156.246 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 9.327 | 3.302 | 0.826 | 0.404 |
| Parakeet (k-mer + EM) | 13.338 | 20.214 | 0.678 | 0.388 |
| Parakeet (list[str] to abundance) | 27.510 | 16.358 | 0.858 | 0.484 |
| CuPy RawKernel (rolling EC + EM) | 4.599 | — | 1.123 | — |
| Numba (parallel EC + EM) | — | 9.827 | — | 3.833 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 578.212 | 220.759 | 798.971 | 2 | 0 |
    | Parakeet (k-mer + EM) | A100 | 431.321 | 169.476 | 600.797 | 3 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 626.992 | 179.783 | 806.775 | 10 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 395.866 | 0.000 | 395.866 | 0 | 0 |
    | Parakeet (k-mer + EM) | 32-core CPU | 363.810 | 0.000 | 363.810 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 460.519 | 0.000 | 460.519 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (staged pipeline) | 29.676 | 1.412 | 3.436 | 1.962 |
| Parakeet (joint pipeline) | 21.259 | 1.180 | 1.597 | 1.353 |
| CuPy RawKernel (partition + assemble + translate) | 7.991 | — | 0.424 | — |
| Numba (parallel, 32T) | — | 42.010 | — | 10.071 |
| isovar (openvax Python) | — | 8,307.541 | — | 8.292 |
| Python (pure reference) | — | 1,871.367 | — | 1.887 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (staged pipeline) | A100 | 2,152.577 | 831.074 | 2,983.651 | 0 | 0 |
    | Parakeet (joint pipeline) | A100 | 1,019.848 | 522.742 | 1,542.590 | 3 | 0 |
    | Parakeet (staged pipeline) | 32-core CPU | 1,809.713 | 0.000 | 1,809.713 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,342.617 | 0.000 | 1,342.617 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 6,000,000-row Series from a 4,000,000-row Series. The reference checks all 2,000,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array scatter) | 0.490 | 1.133 | 0.475 | 1.004 |
| Parakeet (pandas, dense keys) | 0.664 | 1.836 | 0.415 | 0.342 |
| Parakeet (SeriesGroupBy .agg) | 0.660 | 1.862 | 0.169 | 0.199 |
| Parakeet (pandas, dynamic keys) | 2.297 | 3.479 | 0.817 | 0.380 |
| Parakeet (direct pd.DataFrame) | 21.385 | 4.349 | 0.409 | 0.263 |
| cuDF (GPU) | 9.771 | — | 0.120 | — |
| pandas (eager) | — | 144.434 | — | 0.158 |
| Polars | — | 18.856 | — | 0.039 |
| DuckDB | — | 6.341 | — | 0.011 |
| Numba (parallel) | — | 18.989 | — | 1.819 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array scatter) | A100 | 200.262 | 248.371 | 448.632 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 155.208 | 252.413 | 407.621 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 159.557 | 1.604 | 161.161 | 6 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 361.848 | 437.722 | 799.570 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 366.874 | 5.349 | 372.224 | 22 | 0 |
    | Parakeet (array scatter) | 32-core CPU | 863.282 | 0.000 | 863.282 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 334.317 | 0.000 | 334.317 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 193.087 | 0.000 | 193.087 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 370.845 | 0.000 | 370.845 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 252.835 | 0.000 | 252.835 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.581 | 7.947 | 1.859 | 1.475 |
| Parakeet (direct pd.DataFrame) | 30.160 | 6.848 | 1.321 | 0.007 |
| cuDF (GPU) | 7.816 | — | 0.016 | — |
| pandas (eager) | — | 200.493 | — | 0.203 |
| Polars | — | 22.644 | — | 0.024 |
| DuckDB | — | 6.940 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,477.744 | 349.450 | 1,827.194 | 13 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,256.692 | 7.341 | 1,264.033 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,457.174 | 0.000 | 1,457.174 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.526 | 2.277 | 0.769 | 0.318 |
| Parakeet (direct pd.DataFrame) | 12.334 | 4.647 | 0.469 | 0.293 |
| cuDF (GPU) | 17.465 | — | 0.053 | — |
| pandas (eager) | — | 61.731 | — | 0.067 |
| Polars | — | 22.191 | — | 0.050 |
| DuckDB | — | 4.732 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 435.473 | 312.126 | 747.599 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 434.706 | 5.121 | 439.828 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 306.951 | 0.000 | 306.951 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 280.981 | 0.000 | 280.981 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.328 | 3.882 | 0.189 | 0.132 |
| Parakeet (direct pd.DataFrame) | 22.527 | 4.767 | 0.150 | 0.005 |
| pandas (eager) | — | 39.629 | — | 0.047 |
| Polars | — | 20.621 | — | 0.029 |
| DuckDB | — | 37.280 | — | 0.061 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 100.761 | 81.797 | 182.557 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 102.248 | 0.485 | 102.733 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 124.479 | 0.000 | 124.479 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.932 | 3.212 | 0.977 | 0.548 |
| Parakeet (direct pd.Series) | 34.766 | 3.503 | 0.673 | 0.535 |
| cuDF (GPU) | 10.016 | — | 0.076 | — |
| pandas (eager) | — | 201.605 | — | 0.205 |
| Polars | — | 99.709 | — | 0.139 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 552.003 | 410.895 | 962.898 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 553.137 | 4.544 | 557.681 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 538.548 | 0.000 | 538.548 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 526.452 | 0.000 | 526.452 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.014 | 7.929 | 1.128 | 0.494 |
| Parakeet (direct pd.Series) | 44.154 | 8.168 | 0.729 | 0.483 |
| cuDF (GPU) | 18.289 | — | 4.392 | — |
| pandas (eager) | — | 336.481 | — | 0.339 |
| Polars | — | 67.912 | — | 0.078 |
| Numba (1T) | — | 78.708 | — | 0.391 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 565.301 | 541.608 | 1,106.909 | 5 | 0 |
    | Parakeet (direct pd.Series) | A100 | 572.120 | 5.873 | 577.994 | 12 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 476.896 | 0.000 | 476.896 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 466.194 | 0.000 | 466.194 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.457 | 1.117 | 0.241 | 0.108 |
| Parakeet (direct pd.Series Arrow) | 10.512 | 1.380 | 0.144 | 0.090 |
| cuDF (GPU) | 2.335 | — | 0.008 | — |
| pandas (eager, object str) | — | 87.364 | — | 0.092 |
| pandas (eager, pyarrow str) | — | 89.988 | — | 0.098 |
| Polars | — | 102.979 | — | 0.112 |
| PyArrow (compute) | — | 83.551 | — | 0.086 |
| DuckDB | — | 81.984 | — | 0.083 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 119.173 | 115.403 | 234.577 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 125.407 | 0.798 | 126.205 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 103.785 | 0.000 | 103.785 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 85.769 | 0.000 | 85.769 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.725 | 8.356 | 0.548 | 0.174 |
| Parakeet (direct pd.Series Float64) | 19.662 | 11.712 | 0.249 | 0.138 |
| cuDF (GPU) | 8.642 | — | 0.020 | — |
| pandas (eager) | — | 303.567 | — | 0.305 |
| Polars | — | 64.287 | — | 0.094 |
| DuckDB | — | 106.685 | — | 0.142 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 201.100 | 337.092 | 538.192 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 202.170 | 2.524 | 204.695 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 155.961 | 0.000 | 155.961 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 122.089 | 0.000 | 122.089 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.602 | 7.224 | 0.348 | 0.148 |
| Parakeet (direct pd.DataFrame) | 18.518 | 7.950 | 0.213 | 0.142 |
| cuDF (GPU) | 11.801 | — | 0.595 | — |
| pandas (eager) | — | 221.341 | — | 0.222 |
| Polars | — | 269.275 | — | 0.300 |
| DuckDB | — | 10.370 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 184.896 | 155.752 | 340.648 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 186.059 | 0.888 | 186.947 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 137.407 | 0.000 | 137.407 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 131.670 | 0.000 | 131.670 | 0 | 0 |

### @par.record Portfolio Class (20,000,000 positions)

![@par.record Portfolio Class (20,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.474 | 2.976 | 0.186 | 0.126 |
| PyTorch (eager) | 2.713 | 95.866 | 0.046 | 0.142 |
| PyTorch (torch.compile) | 0.403 | 2.948 | 3.482 | 2.015 |
| JAX (jit) | 0.532 | 5.274 | 0.454 | 0.042 |
| Python class + NumPy (eager) | — | 337.122 | — | 0.337 |
| Numba (parallel) | — | 7.558 | — | 0.377 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 86.195 | 94.126 | 180.322 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 117.087 | 0.000 | 117.087 | 0 | 0 |

### Idiomatic GC-Content (200,000,000 DNA bases)

![Idiomatic GC-Content (200,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.879 | 7.980 | 0.165 | 0.095 |
| Parakeet (Alphabet LUT) | 0.901 | 4.137 | 0.151 | 0.122 |
| Parakeet (loop) | 0.411 | 3.310 | 0.176 | 0.112 |
| PyTorch (eager) | 3.750 | 161.701 | 0.059 | 0.192 |
| PyTorch (torch.compile) | 0.379 | 35.891 | 0.413 | 0.768 |
| JAX (jit) | 0.336 | 188.966 | 0.252 | 0.159 |
| NumPy (broadcast) | — | 220.044 | — | 0.220 |
| Numba (parallel) | — | 5.993 | — | 0.353 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 79.473 | 80.399 | 159.872 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 71.287 | 75.666 | 146.953 | 0 | 0 |
    | Parakeet (loop) | A100 | 83.220 | 88.375 | 171.595 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 84.648 | 0.000 | 84.648 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 116.894 | 0.000 | 116.894 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 107.799 | 0.000 | 107.799 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.414 | 0.970 | 1.598 | 0.806 |
| Parakeet (native pandas inputs) | 4.698 | 1.154 | 0.006 | 0.001 |
| cuDF (GPU) | 24.556 | — | 0.028 | — |
| pandas (eager) | — | 3.174 | — | 0.005 |
| Polars | — | 6.470 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,261.474 | 302.697 | 1,564.171 | 14 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 800.261 | 0.000 | 800.261 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (4,000,000 and 6,000,000 rows)

![Outer alignment of default ranges (4,000,000 and 6,000,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 37.410 | 2.193 | 0.312 | 0.129 |
| Parakeet (native pandas inputs) | 63.790 | 2.456 | 0.094 | 0.003 |
| cuDF (GPU) | 54.847 | — | 0.056 | — |
| pandas (eager) | — | 141.706 | — | 0.147 |
| Polars | — | 18.746 | — | 0.043 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 146.163 | 74.282 | 220.445 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 123.302 | 0.000 | 123.302 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.365 | 3.108 | 0.298 | 0.147 |
| Parakeet (native pandas input) | 22.604 | 3.881 | 0.025 | 0.004 |
| cuDF (GPU) | 4.109 | — | 0.006 | — |
| pandas (eager) | — | 59.939 | — | 0.091 |
| Polars | — | 3.373 | — | 0.005 |
| DuckDB | — | 11.941 | — | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 104.379 | 187.537 | 291.915 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 142.365 | 0.000 | 142.365 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (20,000,000 rows)

![Dictionary-encoded indicator columns (20,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.715 | 0.777 | 0.603 | 0.329 |
| Parakeet (native categorical input) | 17.390 | 1.143 | 0.230 | 0.002 |
| cuDF (GPU) | 8.908 | — | 0.013 | — |
| pandas (eager) | — | 145.819 | — | 0.149 |
| Polars | — | 5.039 | — | 0.006 |
| DuckDB | — | 190.267 | — | 0.187 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 452.502 | 130.029 | 582.531 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 190.128 | 1.092 | 191.220 | 5 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 322.539 | 0.000 | 322.539 | 0 | 0 |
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
| Parakeet (array expressions) | 0.155 | 1.118 |
| Parakeet (comprehension) | 0.153 | 0.266 |
| Parakeet (parallel primitives) | 0.152 | 0.268 |
| Parakeet (mapped kernel) | 0.151 | 0.259 |
| Parakeet (for loop) | 0.155 | 0.266 |
| Numba (parallel) | 5.991 | 0.728 |
| Faiss (IndexFlatL2) | 0.049 | 0.001 |
| SciPy (cKDTree) | 2.250 | 0.003 |
| scikit-learn (brute) | 2.727 | 0.011 |
| PyKeOps | 5.015 | 5.376 |
| NumPy | 7.210 | 0.009 |
| PyTorch (cdist) | 58.879 | 0.053 |
| torch.compile | 14.990 | 3.047 |
| PyTorch (blocked GEMM) | 55.959 | 0.059 |
| torch.compile (blocked GEMM) | 14.993 | 0.121 |
| JAX jit (blocked GEMM) | 0.344 | 0.074 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 979.615 | 0.000 | 979.615 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 263.447 | 0.000 | 263.447 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 265.527 | 0.000 | 265.527 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 256.439 | 0.000 | 256.439 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 263.154 | 0.000 | 263.154 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.383 | 1.186 |
| Parakeet (nn helpers) | 0.375 | 0.098 |
| Parakeet (comprehension) | 0.150 | 0.336 |
| Parakeet (parallel primitives) | 0.379 | 0.090 |
| Parakeet (for loop) | 0.338 | 0.181 |
| Numba (parallel) | 6.000 | 1.150 |
| PyKeOps | 6.040 | 5.398 |
| SciPy (cdist) | 1.280 | 0.005 |
| NumPy | 7.726 | 0.008 |
| PyTorch (cdist) | 68.996 | 0.094 |
| torch.compile | 20.988 | 0.995 |
| PyTorch (blocked GEMM) | 71.999 | 0.073 |
| torch.compile (blocked GEMM) | 20.997 | 0.146 |
| JAX jit (blocked GEMM) | 0.579 | 0.053 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 1,181.469 | 0.000 | 1,181.469 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 94.239 | 0.000 | 94.239 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 332.715 | 0.000 | 332.715 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 86.481 | 0.000 | 86.481 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 177.504 | 0.000 | 177.504 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.744 | 0.265 |
| Parakeet (comprehension) | 0.755 | 0.002 |
| Parakeet (parallel primitives) | 0.774 | 0.001 |
| Parakeet (mapped kernel) | 0.757 | 0.002 |
| Parakeet (for loop) | 0.766 | 0.001 |
| Numba (parallel) | 10.457 | 0.007 |
| Faiss (IndexFlatL2) | 0.659 | 0.010 |
| SciPy (cKDTree) | 7.838 | 0.009 |
| scikit-learn (brute) | 113.463 | 0.129 |
| PyKeOps | 2.338 | 5.373 |
| NumPy | 309.904 | 0.312 |
| PyTorch (cdist) | 76.317 | 0.081 |
| torch.compile | 38.991 | 0.894 |
| PyTorch (blocked GEMM) | 270.386 | 0.280 |
| torch.compile (blocked GEMM) | 8.990 | 0.955 |
| JAX jit (blocked GEMM) | 3.372 | 0.063 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 260.884 | 0.000 | 260.884 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 1.557 | 0.003 |
| Parakeet (nn helpers) | 1.512 | 0.002 |
| Parakeet (comprehension) | 1.452 | 0.002 |
| Parakeet (parallel primitives) | 1.510 | 0.002 |
| Parakeet (for loop) | 3.168 | 0.004 |
| Numba (parallel) | 4.876 | 0.005 |
| PyKeOps | 4.627 | 5.401 |
| SciPy (cdist) | 72.162 | 0.081 |
| NumPy | 328.825 | 0.330 |
| PyTorch (cdist) | 72.718 | 0.140 |
| torch.compile | 3.330 | 0.975 |
| PyTorch (blocked GEMM) | 311.987 | 0.307 |
| torch.compile (blocked GEMM) | 1.182 | 0.992 |
| JAX jit (blocked GEMM) | 3.985 | 0.065 |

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
| Parakeet (array expressions) | 0.447 | 0.300 |
| Parakeet (nn helpers) | 0.527 | 0.421 |
| Parakeet (parallel primitives) | 0.324 | 0.342 |
| Numba (parallel) | 1.945 | 0.933 |
| NumPy | 5.322 | 0.014 |
| PyTorch SDPA | 128.146 | 0.336 |
| torch.compile | 109.409 | 0.324 |
| JAX jit (causal SDPA) | 1.050 | 0.069 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 292.261 | 0.000 | 292.261 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 416.608 | 0.000 | 416.608 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 337.944 | 0.000 | 337.944 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.690 | 0.198 |
| Parakeet (nn helpers) | 0.703 | 0.082 |
| Parakeet (parallel primitives) | 0.693 | 0.230 |
| Numba (parallel) | 23.999 | 0.579 |
| NumPy | 2.236 | 0.008 |
| PyTorch (cross_entropy) | 18.050 | 0.017 |
| torch.compile | 20.998 | 1.035 |
| JAX jit (blocked logsumexp) | 1.896 | 0.074 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 194.617 | 0.000 | 194.617 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 77.873 | 0.000 | 77.873 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 225.918 | 0.000 | 225.918 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parallel primitives) | 0.117 | 0.179 |
| Parakeet (comprehension) | 0.110 | 0.170 |
| Parakeet (array expressions) | 0.113 | 0.174 |
| Parakeet (for loop) | 0.123 | 0.175 |
| Numba (parallel) | 0.066 | 1.316 |
| Numba (serial) | 0.282 | 0.294 |
| NumPy | 0.730 | 0.001 |
| PyTorch (scatter_add) | 0.634 | 0.001 |
| torch.compile | 0.630 | 0.886 |
| JAX jit (segment sum) | 0.431 | 0.055 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | 32-core CPU | 175.469 | 0.000 | 175.469 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 166.390 | 0.000 | 166.390 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 170.572 | 0.000 | 170.572 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 171.849 | 0.000 | 171.849 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v2.4.0 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
suites were scaled up to `--scale suite` so both devices run realistic shapes;
in v2.4.0, remaining sub-millisecond `suite` workloads (`atomistic_inputs`,
`torch_interop`, `labeled_arrays`, `ragged_inputs`, `index_networks`, `bio`,
`pandas`, `columnar_inputs`, `dictionary_columns`, and `diverse.viterbi`) were
scaled into a compute-dominated regime across both devices.
All A100 stages run in a single unified CUDA 13 environment (`torch 2.16.0+cu132`,
`jax 0.12.2`, `cupy 14.3.0`, `cudf 26.12.00`).
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`1da9595dbd23`](https://github.com/iskandr/parakeet/commit/1da9595dbd23d8fcbf6c4738ae1efc944d8888bb).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v2.4.0/benchmarks)

Run the registered suites on the indicated hardware with the following commands.

```bash
python -m benchmarks --device cuda --benchmarks all --scale suite --clean-cache --out-dir results/a100
python -m benchmarks --device cpu --threads 32 --benchmarks all --scale suite --clean-cache --out-dir results/cpu32
python -m benchmarks.gpu_pairwise_fold --output results/a100/pairwise.json
python -m benchmarks.release_comparison cpu results/cpu32/shape_reuse.json --scale release --all-tasks --threads 32 --repeats 11
```

Regenerate the figures and timing tables from the committed bundles with `python -m tools.render_release_benchmarks`.

### Multi-GPU architecture scaling (A100, H100, H200, B200) {#multi-gpu-architecture-scaling-a100-h100-h200-b200}

Identical unmodified Parakeet Python source was also measured on NVIDIA Hopper (`H100 80GB HBM3`, `H200 141GB HBM3e`, `sm_90a`) and Blackwell (`B200 180GB`, `sm_100a`) GPUs via Modal (`CUDA 12.9`, default `PARAKEET_BLAS=1` and pure-compiled `PARAKEET_BLAS=0`, `tests/test_cuda_hardware_agnostic.py` passing on all four GPUs) with zero architecture flags or user-code changes. On `sm_100a`, [`select_cuda_matrix_unit_backend`](https://github.com/iskandr/parakeet/blob/v2.4.0/parakeet/backends/kernel_lower_tiled.py) automatically promotes pipelined warp-specialized TMA + Lock-Free Split-K + hardware RTNE TF32 `tcgen05` + TMEM GEMMs and captures monolithic CUDA graphs for 1-CTA WS-TMA and non-cluster fallback kernels.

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

### Four matrix factors and one vector (width 4,096)

![Four matrix factors and one vector (width 4,096)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.332 | 2.689 | 2.282 | 1.713 |
| Parakeet (source order) | 0.331 | 2.496 | 0.178 | 0.076 |
| JAX jit (factored) | 0.381 | 5.853 | 0.636 | 0.056 |
| PyTorch (factored) | 0.254 | 2.388 | 0.001 | 0.004 |
| PyTorch (torch.compile) | 0.245 | 2.488 | 2.737 | 2.218 |
| Numba (factored) | — | 2.503 | — | 0.586 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,937.919 | 315.932 | 2,253.851 | 0 | 0 |
    | Parakeet (source order) | A100 | 169.542 | 0.899 | 170.440 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,558.417 | 0.000 | 1,558.417 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 70.382 | 0.000 | 70.382 | 0 | 0 |

### Boolean reachability (2,048 × 1,024 × 1,536)

![Boolean reachability (2,048 × 1,024 × 1,536)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.115 | 0.034 | 0.474 | 0.178 |
| Parakeet (source order) | 16.454 | 0.094 | 0.386 | 0.106 |
| JAX jit (factored) | 0.120 | 0.599 | 0.173 | 0.049 |
| PyTorch (factored) | 0.069 | 0.138 | 0.024 | 0.020 |
| PyTorch (torch.compile) | 0.069 | 0.307 | 0.591 | 0.873 |
| Numba (parallel) | — | 0.089 | — | 0.614 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 130.243 | 337.060 | 467.303 | 0 | 0 |
    | Parakeet (source order) | A100 | 103.644 | 260.839 | 364.483 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 175.342 | 0.000 | 175.342 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 103.268 | 0.000 | 103.268 | 0 | 0 |

### Minimum bottleneck cost (2,048 × 1,024 × 1,536)

![Minimum bottleneck cost (2,048 × 1,024 × 1,536)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.115 | 0.051 | 0.504 | 0.125 |
| Parakeet (source order) | 23.913 | 18.197 | 0.441 | 0.124 |
| JAX jit (factored) | 0.121 | 1.291 | 0.157 | 0.045 |
| PyTorch (factored) | 0.066 | 0.132 | 0.030 | 0.001 |
| PyTorch (torch.compile) | 0.071 | 0.051 | 0.398 | 0.718 |
| Numba (parallel) | — | 0.035 | — | 0.803 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 136.365 | 360.920 | 497.285 | 0 | 0 |
    | Parakeet (source order) | A100 | 106.198 | 305.204 | 411.402 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 121.714 | 0.000 | 121.714 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 104.571 | 0.000 | 104.571 | 0 | 0 |

### Shared input projections (32,768 rows, widths 512 / 385 / 256)

![Shared input projections (32,768 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 2.873 | 13.196 | 0.319 | 0.100 |
| Parakeet (separate projections) | 2.938 | 13.571 | 0.175 | 0.090 |
| JAX jit (factored) | 2.654 | 44.878 | 7.095 | 0.089 |
| PyTorch (factored) | 2.265 | 22.370 | 0.005 | 0.022 |
| PyTorch (torch.compile) | 2.310 | 22.869 | 0.688 | 0.766 |
| Numba (factored) | — | 26.348 | — | 0.470 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 141.401 | 3.778 | 145.178 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 150.655 | 9.884 | 160.539 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 79.605 | 0.000 | 79.605 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 70.569 | 0.000 | 70.569 | 0 | 0 |

### Two projected moments (256 × 512 × 512)

![Two projected moments (256 × 512 × 512)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.644 | 6.572 | 0.153 | 0.138 |
| Parakeet (NVRTC) | 0.664 | Not run on this backend | 0.186 | — |
| JAX jit | 0.589 | 7.991 | 0.474 | 0.023 |
| PyTorch (eager) | 1.489 | 49.398 | 0.014 | 0.047 |
| PyTorch (torch.compile) | 0.425 | 15.493 | 0.630 | 0.791 |
| Numba (parallel) | — | 83.426 | — | 0.690 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 92.399 | 55.879 | 148.278 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 91.873 | 89.094 | 180.966 | 0 | 0 |
    | Parakeet | 32-core CPU | 128.211 | 0.000 | 128.211 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.631 | 1.288 | 1.443 | 1.198 |
| JAX jit (sorted segment reductions) | 1.217 | 33.263 | 0.375 | 0.264 |
| PyTorch (scatter_reduce + autograd) | 1.665 | 34.798 | 0.134 | 0.052 |
| Numba (parallel) | — | 7.056 | — | 1.536 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,144.098 | 271.189 | 1,415.286 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,057.648 | 0.000 | 1,057.648 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 5.885 | 3.669 | 0.328 | 0.004 |
| JAX jit (rolling hyperplane JVP) | 4.129 | 35.833 | 0.155 | 0.128 |
| PyTorch (rolling hyperplane JVP) | 239.768 | 181.205 | 0.240 | 0.179 |
| Numba (parallel wavefront JVP) | — | 6.830 | — | 0.007 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 160.855 | 153.699 | 314.554 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.286 | 2.484 | 0.355 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.695 | 10.917 | 0.181 | 0.122 |
| PyTorch (rolling hyperplanes) | 120.484 | 89.368 | 0.215 | 0.096 |
| Numba (parallel wavefront) | — | 3.378 | — | 1.043 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 135.863 | 192.160 | 328.023 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 64 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (64M rows)

![Dictionary equality from native host columns (64M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 27.116 | 1.341 | 1.426 | 1.044 |
| Parakeet (Arrow input) | 99.655 | 52.301 | 0.486 | 0.249 |
| cuDF (GPU Categorical) | 6.775 | — | 0.037 | — |
| pandas Categorical | — | 15.019 | — | 0.015 |
| PyArrow (compute) | — | 1,230.332 | — | 1.190 |
| Polars (Categorical) | — | 26.152 | — | 0.035 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,199.334 | 120.959 | 1,320.293 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 215.274 | 126.490 | 341.764 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 850.864 | 0.000 | 850.864 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 190.454 | 0.000 | 190.454 | 0 | 0 |

### Dictionary equality from resident integer codes (64M rows)

![Dictionary equality from resident integer codes (64M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.311 | 1.171 | 0.209 | 0.085 |
| JAX jit (static dictionary) | 0.317 | 8.880 | 0.082 | 0.050 |
| PyTorch (static dictionary) | 0.264 | 10.731 | 0.036 | 0.009 |
| PyTorch (torch.compile) | 0.186 | 24.207 | 2.972 | 2.181 |
| Numba (parallel) | — | 4.703 | — | 0.495 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 139.761 | 65.858 | 205.619 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 80.929 | 0.000 | 80.929 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.390 | 2.188 | 1.158 | 0.956 |
| JAX jit (packed gather) | 0.395 | 9.135 | 0.100 | 0.067 |
| PyTorch (packed gather) | 1.635 | 89.515 | 0.089 | 0.085 |
| PyTorch (torch.compile) | 0.283 | 2.348 | 3.152 | 2.081 |
| Numba (parallel) | — | 2.337 | — | 0.508 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,075.198 | 59.789 | 1,134.987 | 0 | 0 |
    | Parakeet | 32-core CPU | 807.505 | 0.000 | 807.505 | 0 | 0 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

The A100 module comparison checks every parameter gradient with zero host uploads and zero host downloads. Split reductions and their scalar cotangents stay on the device rather than copying through host memory.

<!-- measurements torch_interop -->

### float16 dense product (1280 × 1280 × 1280)

![float16 dense product (1280 × 1280 × 1280)](assets/release/torch_interop-dense_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.317 | 3.234 | 0.287 | 0.138 |
| PyTorch matmul | 0.053 | 2,122.246 | 0.153 | 2.096 |
| torch.compile | 0.105 | 2,069.145 | 0.127 | 2.183 |
| JAX (jit) | 0.145 | 2.579 | 1.298 | 0.030 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 86.845 | 0.113 | 86.959 | 0 | 0 |
    | Parakeet | 32-core CPU | 131.079 | 0.000 | 131.079 | 0 | 0 |

### float16 batched product (64 × 128 × 256 × 128)

![float16 batched product (64 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.334 | 0.666 | 0.101 | 0.112 |
| PyTorch matmul | 0.095 | 226.961 | 0.000 | 0.226 |
| torch.compile | 0.110 | 224.491 | 0.160 | 0.343 |
| JAX (jit) | 0.137 | 1.471 | 1.001 | 0.028 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 90.793 | 0.111 | 90.904 | 0 | 0 |
    | Parakeet | 32-core CPU | 107.727 | 0.000 | 107.727 | 0 | 0 |

### bfloat16 dense product (2048 × 2048 × 2048)

![bfloat16 dense product (2048 × 2048 × 2048)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.343 | 8.281 | 0.168 | 0.122 |
| PyTorch matmul | 0.166 | 19.404 | 0.131 | 0.027 |
| torch.compile | 0.223 | 19.765 | 0.123 | 0.101 |
| JAX (jit) | 0.251 | 6.346 | 1.270 | 0.028 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 21.073 | 0.117 | 21.189 | 0 | 0 |
    | Parakeet | 32-core CPU | 106.055 | 0.000 | 106.055 | 0 | 0 |

### bfloat16 batched product (64 × 256 × 256 × 256)

![bfloat16 batched product (64 × 256 × 256 × 256)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.342 | 1.501 | 0.035 | 0.114 |
| PyTorch matmul | 0.093 | 2.137 | 0.000 | 0.004 |
| torch.compile | 0.110 | 2.175 | 0.142 | 0.094 |
| JAX (jit) | 0.149 | 1.797 | 1.166 | 0.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 25.787 | 0.102 | 25.889 | 0 | 0 |
    | Parakeet | 32-core CPU | 109.515 | 0.000 | 109.515 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.660 | 3.718 | 0.003 | 0.271 |
| PyTorch eager | 0.493 | 1.663 | 0.001 | 0.002 |
| torch.compile | 0.460 | 1.449 | 1.333 | 1.638 |
| JAX (jit value_and_grad) | 0.227 | 2.929 | 0.203 | 0.071 |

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
| Parakeet (native module) | 7.545 | 10.615 | 7.607 | 3.361 |
| PyTorch eager | 6.935 | 10.851 | 0.008 | 0.011 |
| torch.compile | 2.869 | 4.969 | 5.329 | 4.861 |
| JAX (jit value_and_grad) | 1.214 | 19.601 | 59.565 | 0.696 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 928.258 | 928.258 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (8,192 × 1024 × 1024)

![PyTorch linear, tanh and mean (8,192 × 1024 × 1024)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 2.219 | 11.350 | 2.564 | 1.348 |
| PyTorch eager | 1.389 | 11.352 | 0.088 | 0.010 |
| torch.compile | 1.381 | 9.733 | 4.073 | 3.163 |
| JAX (jit) | 1.426 | 6.756 | 8.121 | 0.045 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,969.117 | 459.133 | 2,428.250 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,191.640 | 0.000 | 1,191.640 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (192 × 512 × 512)

![Weighted temperature differences (192 × 512 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.030 | 3.884 | 1.507 | 1.068 |
| Parakeet (resident arrays) | 0.619 | 3.438 | 0.123 | 0.150 |
| xarray with CuPy | 1.599 | — | 0.295 | — |
| JAX (jit) | 0.368 | 74.097 | 0.511 | 0.115 |
| PyTorch (eager) | 1.198 | 35.418 | 0.041 | 0.039 |
| PyTorch (torch.compile) | 0.205 | 2.767 | 3.865 | 2.250 |
| xarray with NumPy | — | 188.237 | — | 0.187 |
| Numba (parallel) | — | 17.781 | — | 0.872 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,137.438 | 329.617 | 1,467.054 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 114.313 | 0.742 | 115.056 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 916.636 | 0.000 | 916.636 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 143.233 | 0.000 | 143.233 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (512 × 512 × 384)

![Datetime range and 4 × 3 spatial means (512 × 512 × 384)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.908 | 2.526 | 0.772 | 0.281 |
| Parakeet (resident arrays) | 0.251 | 1.626 | 0.273 | 0.175 |
| xarray with CuPy | 1.941 | — | 0.168 | — |
| JAX (jit) | 0.572 | 52.234 | 0.538 | 0.070 |
| PyTorch (eager) | 1.725 | 56.042 | 0.075 | 0.054 |
| PyTorch (torch.compile) | 0.290 | 20.379 | 1.222 | 0.840 |
| xarray with NumPy | — | 633.429 | — | 0.649 |
| Numba (parallel) | — | 1.496 | — | 0.566 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 413.994 | 345.724 | 759.719 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 111.276 | 156.497 | 267.772 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 275.010 | 0.000 | 275.010 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 170.620 | 0.000 | 170.620 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 64 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (131,072 rows × 64 features)

![Row-normalized sparse product (131,072 rows × 64 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 2.691 | 4.164 | 0.411 | 0.173 |
| CuPy sparse | 6.236 | — | 0.878 | — |
| PyTorch (sparse CSR) | 1.256 | 8.185 | 0.080 | 0.014 |
| JAX (jit segment_sum) | 11.393 | 327.285 | 0.137 | 0.467 |
| SciPy sparse | — | 331.956 | — | 0.355 |
| Numba (parallel) | — | 4.694 | — | 1.119 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 245.765 | 155.408 | 401.173 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 164.355 | 0.000 | 164.355 | 0 | 0 |

### Aligned-base coverage (262,144 records × 524,288 positions)

![Aligned-base coverage (262,144 records × 524,288 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 1.964 | 3.609 | 0.401 | 0.200 |
| CuPy | 4.161 | — | 1.821 | — |
| Parakeet (Arrow batch to result) | 26.299 | 17.717 | 0.028 | 0.026 |
| PyTorch (eager) | 1.225 | 5.106 | 0.114 | 0.009 |
| JAX (jit) | 0.404 | 10.805 | 0.398 | 0.182 |
| NumPy | — | 23.239 | — | 0.032 |
| Numba (parallel) | — | 13.497 | — | 1.380 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 168.032 | 222.830 | 390.862 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 191.964 | 0.000 | 191.964 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.427 | 0.889 | 6.928 | 1.455 |
| CuPy | 1.896 | — | 0.917 | — |
| PyTorch (unique + bincount) | 2.357 | 3.940 | 0.141 | 0.008 |
| JAX (jit sort + segment_sum) | 1.570 | 7.972 | 0.149 | 0.179 |
| NumPy | — | 35.278 | — | 0.044 |
| Numba (parallel) | — | 0.239 | — | 2.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,915.084 | 505.528 | 2,420.612 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 1,313.629 | 0.000 | 1,313.629 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (4,096 atoms)

![Periodic neighbors (4,096 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.195 | 6.925 | 2.207 | 1.400 |
| CuPy | 6.334 | — | 1.768 | — |
| PyTorch (eager) | 6.319 | 336.391 | 0.185 | 0.339 |
| JAX (jit) | 8.003 | 344.841 | 2.099 | 0.888 |
| NumPy | — | 1,116.509 | — | 1.132 |
| Numba (parallel) | — | 29.946 | — | 1.730 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,678.704 | 487.907 | 2,166.611 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,242.792 | 0.000 | 1,242.792 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.430 | 0.581 | 1.700 | 0.236 |
| CuPy | 0.563 | — | 1.065 | — |
| PyTorch (autograd) | 1.133 | 2.714 | 0.114 | 0.006 |
| JAX (jit value_and_grad) | 0.177 | 1.651 | 0.220 | 0.141 |
| NumPy | — | 12.064 | — | 0.013 |
| Numba (parallel) | — | 23.990 | — | 1.387 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,331.944 | 358.978 | 1,690.921 | 0 | 0 |
    | Parakeet | 32-core CPU | 230.487 | 0.000 | 230.487 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.221 | 0.396 | 0.324 | 0.189 |
| CuPy | 0.340 | — | 0.333 | — |
| PyTorch (eager) | 0.247 | 1.399 | 0.011 | 0.002 |
| PyTorch (torch.compile) | 0.078 | 0.111 | 4.008 | 2.168 |
| JAX (jit) | 0.120 | 1.420 | 0.097 | 0.048 |
| NumPy | — | 7.837 | — | 0.009 |
| Numba (parallel) | — | 0.067 | — | 0.637 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 167.506 | 148.892 | 316.399 | 2 | 0 |
    | Parakeet | 32-core CPU | 185.283 | 0.000 | 185.283 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.477 | 1.294 | 0.571 | 0.361 |
| CuPy | 0.981 | — | 0.002 | — |
| PyTorch (autograd) | 1.607 | 4.040 | 0.002 | 0.005 |
| JAX (jit value_and_grad) | 0.194 | 2.963 | 0.200 | 0.081 |
| NumPy | — | 22.893 | — | 0.026 |
| Numba (parallel) | — | 0.142 | — | 0.837 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 308.929 | 251.988 | 560.917 | 2 | 0 |
    | Parakeet | 32-core CPU | 355.496 | 0.000 | 355.496 | 0 | 0 |

### Graph message passing (8,192 mols × 64 features)

![Graph message passing (8,192 mols × 64 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.214 | 4.891 | 0.371 | 0.135 |
| CuPy | 0.179 | — | 0.343 | — |
| PyTorch (eager) | 0.140 | 0.854 | 0.002 | 0.003 |
| PyTorch (torch.compile) | 0.121 | 0.975 | 0.705 | 0.727 |
| JAX (jit) | 0.232 | 2.785 | 1.675 | 0.056 |
| NumPy | — | 40.622 | — | 0.044 |
| Numba (parallel) | — | 91.303 | — | 2.906 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 139.353 | 137.191 | 276.543 | 0 | 0 |
    | Parakeet | 32-core CPU | 125.543 | 0.000 | 125.543 | 0 | 0 |

### Resident fingerprint query (65,536 molecules)

![Resident fingerprint query (65,536 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.107 | 0.040 | 0.211 | 0.105 |
| RDKit bulk (CPU) | 8.875 | 6.086 | 0.010 | 0.007 |
| PyTorch (LUT popcount) | 1.378 | 72.421 | 0.028 | 0.074 |
| PyTorch (torch.compile) | 0.107 | 2.866 | 0.877 | 0.980 |
| JAX (jit popcount) | 0.150 | 0.188 | 0.073 | 0.056 |
| Numba (parallel) | — | 5.999 | — | 0.530 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 104.509 | 102.218 | 206.726 | 0 | 0 |
    | Parakeet | 32-core CPU | 102.102 | 0.000 | 102.102 | 0 | 0 |

### SMILES to fingerprint similarities (1,024 molecules)

![SMILES to fingerprint similarities (1,024 molecules)](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.450 | 30.503 | 0.050 | 0.034 |
| RDKit parse and bulk (CPU) | 30.000 | 19.454 | 0.030 | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 128 variable-height matrices (`512 × 256` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (128 groups, 512 × 256 weights)

![Packed grouped products (128 groups, 512 × 256 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.831 | 5.129 | 1.301 | 1.074 |
| JAX ragged_dot | 10.471 | 250.473 | 7.926 | 0.270 |
| PyTorch (grouped matmul) | 4.311 | 5.540 | 0.032 | 0.015 |
| Numba (parallel) | — | 20.034 | — | 0.789 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,125.835 | 150.748 | 1,276.583 | 0 | 0 |
    | Parakeet | 32-core CPU | 930.466 | 0.000 | 930.466 | 0 | 0 |

### Windowed event sums (524,288 histories)

![Windowed event sums (524,288 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.548 | 2.414 | 0.943 | 0.751 |
| CuPy | 2.560 | — | 0.636 | — |
| PyTorch (eager) | 2.188 | 84.827 | 0.104 | 0.083 |
| PyTorch (torch.compile) | 1.775 | 55.560 | 3.416 | 2.305 |
| JAX (jit) | 1.172 | 56.643 | 0.430 | 0.102 |
| NumPy | — | 160.953 | — | 0.169 |
| Numba (parallel) | — | 2.298 | — | 0.586 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 874.741 | 60.286 | 935.027 | 0 | 0 |
    | Parakeet | 32-core CPU | 741.920 | 0.000 | 741.920 | 0 | 0 |

### Non-padding token counts (524,288 rows)

![Non-padding token counts (524,288 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.234 | 0.420 | 0.156 | 0.093 |
| CuPy | 1.603 | — | 0.211 | — |
| PyTorch (eager) | 1.486 | 55.061 | 0.009 | 0.055 |
| PyTorch (torch.compile) | 1.315 | 54.805 | 0.312 | 0.718 |
| JAX (jit) | 1.023 | 51.674 | 0.047 | 0.080 |
| NumPy | — | 71.752 | — | 0.071 |
| Numba (parallel) | — | 1.185 | — | 0.335 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 86.185 | 65.094 | 151.278 | 0 | 0 |
    | Parakeet | 32-core CPU | 89.077 | 0.000 | 89.077 | 0 | 0 |

<!-- end measurements -->

## 28. Data-parallel JSON and NDJSON parsing

Three byte-level parsing workloads express `simdjson` / `gpJSON`-style parallel parsing purely in Parakeet's general data-parallel operators with zero parser-specific intrinsics: associative [`par.scan`](operators.md#scan) ([`IndexScan`](ir-reference.md#parakeet.syntax.ir.IndexScan)) for backslash-escape runs, XOR quote parity, and `{}`/`[]` nesting depth, [`IndexFilter`](ir-reference.md#parakeet.syntax.ir.IndexFilter) compaction for structural token indexes, and [`par.parfor`](operators.md#parfor) ([`IndexMap`](ir-reference.md#parakeet.syntax.ir.IndexMap)) over line/record spans for parallel columnar NDJSON and nested JSON field extraction. Every arm is verified element-for-element against Python's `json.loads` (and `structural_index_numpy` on Stage 1), running the exact same Parakeet Python functions on both 32-core CPU and NVIDIA CUDA. [Workloads and references](https://github.com/iskandr/parakeet/blob/v2.4.0/benchmarks/json_parsing.py)

<!-- measurements json_parsing -->

### JSON structural indexing (22.6 MB, 300,000 nested objects)

![JSON structural indexing (22.6 MB, 300,000 nested objects)](assets/release/json_parsing-structural_index.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural scan) | 5.542 | 60.748 | 1.736 | 1.174 |
| CuPy (vectorized) | 10.793 | — | 1.165 | — |
| PyTorch (CUDA vectorized) | 113.982 | — | 0.249 | — |
| JAX (jit associative_scan) | 8.033 | 236.215 | 4.772 | 0.501 |
| NumPy (vectorized) | — | 609.027 | — | 0.620 |
| PyTorch (vectorized) | — | 485.563 | — | 0.480 |
| Numba (serial scan) | — | 92.339 | — | 0.528 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural scan) | A100 | 1,178.213 | 522.409 | 1,700.621 | 0 | 0 |
    | Parakeet (structural scan) | 32-core CPU | 947.730 | 0.000 | 947.730 | 0 | 0 |

### NDJSON log to typed columns (27.7 MB, 500,000 records)

![NDJSON log to typed columns (27.7 MB, 500,000 records)](assets/release/json_parsing-ndjson_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel line parse) | 0.680 | 2.616 | 1.172 | 0.864 |
| CuPy RawKernel (parallel line parse) | 0.812 | — | 0.080 | — |
| cuDF (GPU read_json) | 30.437 | — | 0.118 | — |
| Python (json.loads) | — | 1,533.829 | — | 1.534 |
| orjson (loads) | — | 447.308 | — | 0.446 |
| pandas (read_json) | — | 775.125 | — | 0.813 |
| PyArrow (read_json) | — | 27.866 | — | 0.035 |
| Polars (read_ndjson) | — | 18.630 | — | 0.031 |
| Numba (parallel) | — | 19.384 | — | 2.889 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel line parse) | A100 | 983.663 | 177.292 | 1,160.954 | 0 | 0 |
    | Parakeet (parallel line parse) | 32-core CPU | 855.545 | 0.000 | 855.545 | 0 | 0 |

### Nested JSON array extraction (22.6 MB, 300,000 records)

![Nested JSON array extraction (22.6 MB, 300,000 records)](assets/release/json_parsing-nested_json.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural index + parse) | 7.192 | 63.326 | 0.960 | 0.477 |
| Python (json.loads + extract) | 874.504 | 639.105 | 0.863 | 0.650 |
| orjson (loads + extract) | 629.143 | 475.109 | 0.625 | 0.469 |
| pandas (json_normalize) | — | 2,409.415 | — | 2.547 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural index + parse) | A100 | 693.976 | 240.420 | 934.396 | 6 | 0 |
    | Parakeet (structural index + parse) | 32-core CPU | 410.591 | 0.000 | 410.591 | 0 | 0 |

<!-- end measurements -->
