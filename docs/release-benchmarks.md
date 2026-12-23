# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.4 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.4) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 9.975 | 107.251 | 1.334 | 0.706 |
| Parakeet (comprehension) | 9.970 | 107.491 | 0.336 | 0.678 |
| Parakeet (par.* combinators) | 10.135 | 107.062 | 0.985 | 0.635 |
| Parakeet (par.map) | 10.065 | 108.266 | 0.337 | 0.639 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.114 | 342.302 | 0.189 | 0.386 |
| torch.compile | 4.946 | 214.083 | 8.870 | 16.309 |
| PyTorch (blocked GEMM) | 14.511 | 4,840.042 | 0.015 | 4.633 |
| torch.compile (broadcast) | 18.575 | — | 4.493 | — |
| JAX jit | 32.705 | — | 4.830 | — |
| JAX jit (blocked GEMM) | 8.221 | 162.028 | 2.207 | 0.342 |
| Faiss (IndexFlatL2) | 5.225 | 79.988 | 0.079 | 0.120 |
| PyKeOps | 14.083 | 327.788 | 0.149 | 5.893 |
| Numba (parallel) | — | 476.941 | — | 1.936 |
| SciPy (cKDTree) | — | 1,002.766 | — | 0.967 |
| scikit-learn (brute) | — | 1,781.047 | — | 1.808 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 373.806 | — | 1.485 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 636.185 | 659.343 | 1,295.528 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 319.959 | 1.322 | 321.281 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 315.116 | 655.166 | 970.282 | 0 | 0 |
    | Parakeet (par.map) | A100 | 320.946 | 1.294 | 322.240 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 489.478 | 0.000 | 489.478 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 570.271 | 0.000 | 570.271 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 526.716 | 0.000 | 526.716 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 531.117 | 0.000 | 531.117 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.717 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.641 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.624 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.698 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.350 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.673 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.355 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.722 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.214 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.898 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.508 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.921 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.347 | 92.810 | 1.921 | 0.923 |
| Parakeet (par.nn helpers) | 11.583 | 92.758 | 0.379 | 0.735 |
| Parakeet (comprehension) | 11.562 | 90.838 | 0.964 | 0.841 |
| Parakeet (par.* combinators) | 12.340 | 92.968 | 0.376 | 1.051 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.442 | 419.154 | 0.032 | 0.428 |
| torch.compile | 3.836 | 182.213 | 4.669 | 1.296 |
| PyTorch (blocked GEMM) | 13.111 | 3,138.533 | 0.024 | 3.165 |
| torch.compile (broadcast) | 9.866 | — | 5.273 | — |
| JAX jit | 20.739 | — | 1.770 | — |
| JAX jit (blocked GEMM) | 6.081 | 243.360 | 2.578 | 0.333 |
| PyKeOps | 11.073 | 415.426 | 0.116 | 5.935 |
| Numba (parallel) | — | 321.573 | — | 1.480 |
| SciPy (cdist) | — | 4,852.062 | — | 5.012 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 314.163 | — | 1.461 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 356.853 | 1,547.720 | 1,904.572 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 361.216 | 1.085 | 362.302 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 242.614 | 705.990 | 948.604 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 358.260 | 1.092 | 359.352 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 811.617 | 0.000 | 811.617 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 639.984 | 0.000 | 639.984 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 748.324 | 0.000 | 748.324 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 946.729 | 0.000 | 946.729 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.481 | 104.965 | 4.228 | 0.746 |
| Parakeet (par.nn helpers) | 5.469 | 104.930 | 0.287 | 0.731 |
| Parakeet (par.* combinators) | 5.436 | 105.086 | 4.189 | 0.889 |
| CuPy | 40.292 | — | 1.102 | — |
| PyTorch SDPA | 3.379 | 8,392.164 | 0.013 | 9.612 |
| torch.compile | 3.441 | 8,299.658 | 0.130 | 8.425 |
| JAX jit | 6.545 | — | 2.494 | — |
| JAX jit (causal SDPA) | 6.594 | 598.143 | 0.672 | 0.511 |
| Numba (parallel) | — | 550.035 | — | 2.067 |
| NumPy | — | 3,745.268 | — | 4.064 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 270.008 | 3,947.866 | 4,217.874 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 273.251 | 3.505 | 276.756 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 357.222 | 3,820.489 | 4,177.711 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 634.887 | 0.000 | 634.887 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 622.036 | 0.000 | 622.036 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 781.776 | 0.000 | 781.776 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 5.517 | 2.424 | 0.539 | 0.267 |
| Parakeet (comprehension) | 5.529 | 2.617 | 0.366 | 0.249 |
| Parakeet (NumPy broadcast) | 7.060 | 2.490 | 0.324 | 0.258 |
| Parakeet (for loop) | 7.034 | 2.547 | 0.372 | 0.252 |
| CuPy | 13.672 | — | 1.100 | — |
| PyTorch (scatter_add) | 10.632 | 38.060 | 0.067 | 0.039 |
| torch.compile | 5.424 | 38.338 | 0.832 | 0.948 |
| JAX jit | 6.804 | — | 0.403 | — |
| JAX jit (segment sum) | 8.651 | 43.715 | 0.498 | 0.094 |
| Numba (parallel) | — | 17.993 | — | 1.360 |
| Numba (serial) | — | 22.523 | — | 0.324 |
| NumPy | — | 60.453 | — | 0.062 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 293.782 | 234.455 | 528.237 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 275.628 | 79.918 | 355.545 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 282.810 | 29.582 | 312.392 | 3 | 0 |
    | Parakeet (for loop) | A100 | 272.807 | 87.108 | 359.915 | 1 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 261.122 | 0.000 | 261.122 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 244.692 | 0.000 | 244.692 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 253.381 | 0.000 | 253.381 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 246.685 | 0.000 | 246.685 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 690.877 | 47.787 | 2.454 | 1.002 |
| Parakeet (BFS->DFS) | 692.319 | 48.443 | 2.483 | 1.184 |
| XGBoost (CUDA hist, 1 tree) | 8.590 | — | 0.056 | — |
| CatBoost (CUDA, 1 tree) | 1,218.358 | — | 0.359 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 199.097 | — | 0.948 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 189.544 | — | 0.993 |
| CatBoost (CPU, 1 tree) | — | 143.712 | — | 0.206 |
| scikit-learn (HistGB) | — | 385.814 | — | 0.435 |
| LightGBM (1 tree) | — | 11.537 | — | 0.199 |
| XGBoost (hist, 1 tree) | — | 3.973 | — | 0.379 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 885.404 | 266.142 | 1,151.546 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,014.480 | 369.894 | 1,384.374 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 733.775 | 0.000 | 733.775 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 884.443 | 0.000 | 884.443 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 800.276 | 0.000 | 800.276 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 1,129.744 | 0.000 | 1,129.744 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 390.578 | 23.338 | 0.452 | 0.028 |
| Parakeet (BFS->DFS) | 389.319 | 22.809 | 0.411 | 0.025 |
| XGBoost (CUDA hist, 1 tree) | 8.060 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,211.447 | — | 0.289 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 103.469 | — | 0.111 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 110.949 | — | 0.109 |
| CatBoost (CPU, 1 tree) | — | 138.448 | — | 0.160 |
| scikit-learn (HistGB) | — | 363.026 | — | 0.383 |
| LightGBM (1 tree) | — | 25.595 | — | 0.138 |
| XGBoost (hist, 1 tree) | — | 3.185 | — | 0.048 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.516 | 184.813 | 2.958 | 0.589 |
| Parakeet (par.nn helpers) | 13.482 | 184.635 | 0.247 | 0.591 |
| Parakeet (par.* combinators) | 12.091 | 184.938 | 0.699 | 0.706 |
| CuPy | 19.250 | — | 0.914 | — |
| PyTorch (cross_entropy) | 6.026 | 212.587 | 0.007 | 0.434 |
| torch.compile | 3.471 | 145.159 | 2.054 | 1.289 |
| JAX jit | 4.368 | — | 2.252 | — |
| JAX jit (blocked logsumexp) | 7.552 | 128.125 | 1.657 | 0.203 |
| Numba (parallel) | — | 877.208 | — | 1.217 |
| NumPy | — | 867.508 | — | 0.895 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,517.518 | 420.804 | 2,938.322 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 228.288 | 0.853 | 229.141 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 268.996 | 413.330 | 682.326 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 401.980 | 0.000 | 401.980 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 404.018 | 0.000 | 404.018 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 518.832 | 0.000 | 518.832 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.541 | 15.661 | 0.536 | 0.198 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.203 | 20.866 | 10.402 | 7.127 | 4.7e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.584 | 21.502 | 7.007 | 7.093 | 4.5e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.430 | Not run on this backend | 11.088 | — | 7.6e-05 | — | 107 |
| Parakeet par.nn.Module TF32 | 2.627 | Not run on this backend | 8.075 | — | 7.7e-05 | — | 111 |
| torch.compile FP32 | 4.779 | 11.086 | 20.306 | 21.141 | 5e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.350 | — | 6.274 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 4.482 | — | 10.664 | — | 7.2e-05 | — | — |
| JAX jit FP32 | 2.476 | 22.144 | 61.634 | 0.553 | 1e-07 | 9.9e-08 | — |
| JAX jit TF32 | 1.912 | — | 18.574 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,854.455 | 3,179.562 | 10,034.017 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,727.510 | 2,097.775 | 6,825.284 | 20 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,363.136 | 8,527.365 | 10,890.501 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,940.619 | 4,953.362 | 7,893.981 | 50 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 7,076.768 | 0.000 | 7,076.768 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 7,040.530 | 0.000 | 7,040.530 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 22.789 | 74.021 | 0.036 | 0.114 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.921 | 110.319 | 9.643 | 10.281 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.632 | 115.712 | 8.136 | 11.126 | 1.6e-07 | 1.8e-07 | 193 |
| Parakeet NumPy functional TF32 | 5.971 | Not run on this backend | 8.590 | — | 7.8e-05 | — | 192 |
| Parakeet par.nn.Module TF32 | 6.255 | Not run on this backend | 5.915 | — | 7.8e-05 | — | 201 |
| torch.compile FP32 | 8.676 | 50.445 | 13.247 | 7.798 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.675 | — | 10.444 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 8.055 | — | 10.966 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.995 | 144.356 | 90.666 | 0.872 | 1.8e-07 | 1.7e-07 | — |
| JAX jit TF32 | 6.060 | — | 27.932 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 6,372.803 | 2,924.260 | 9,297.063 | 38 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 6,274.944 | 1,003.249 | 7,278.193 | 48 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,921.276 | 4,347.439 | 8,268.715 | 103 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,849.013 | 1,766.011 | 5,615.024 | 128 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,123.997 | 0.000 | 10,123.997 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 10,955.231 | 0.000 | 10,955.231 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.534 | 436.929 | 0.070 | 0.568 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 47.119 | 438.601 | 9.191 | 14.581 | 1.9e-07 | 1.4e-07 | 248 |
| Parakeet par.nn.Module FP32 | 47.435 | 450.240 | 9.013 | 15.692 | 2e-07 | 1.4e-07 | 262 |
| Parakeet NumPy functional TF32 | 17.460 | Not run on this backend | 5.831 | — | 8.2e-05 (4 outlier leaves) | — | 266 |
| Parakeet par.nn.Module TF32 | 20.339 | Not run on this backend | 5.734 | — | 8.2e-05 (6 outlier leaves) | — | 280 |
| torch.compile FP32 | 45.913 | 261.042 | 18.125 | 10.694 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 16.164 | — | 16.106 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.590 | — | 12.693 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.202 | 562.651 | 82.244 | 1.525 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 20.665 | — | 29.395 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 8,157.933 | 390.039 | 8,547.972 | 50 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 8,071.942 | 457.036 | 8,528.978 | 51 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 5,086.818 | 258.057 | 5,344.875 | 135 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 5,026.127 | 269.225 | 5,295.352 | 136 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,625.770 | 0.000 | 13,625.770 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 15,104.835 | 0.000 | 15,104.835 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.4/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.338 | 381.434 | 0.662 | 2.242 |
| Parakeet (2D comprehension) | 4.426 | 365.004 | 0.424 | 0.827 |
| PyTorch (CUDA eager) | 98.854 | — | 0.148 | — |
| PyTorch (CUDA torch.compile) | 28.430 | — | 3.806 | — |
| JAX (CUDA jit) | 13.197 | — | 11.796 | — |
| Numba (parallel) | — | 298.523 | — | 1.285 |
| PyTorch (shifted stencil) | — | 4,367.374 | — | 4.180 |
| PyTorch (torch.compile) | — | 1,495.970 | — | 18.141 |
| JAX (jit shifted stencil) | — | 1,059.301 | — | 1.352 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 470.124 | 169.430 | 639.555 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 252.389 | 163.768 | 416.158 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,777.202 | 0.000 | 1,777.202 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 460.284 | 0.000 | 460.284 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.610 | 126.301 | 2.742 | 1.024 |
| Parakeet (online parfor, O(N) mem) | 423.750 | 188.263 | 1.314 | 1.021 |
| PyTorch (CUDA eager) | 16.162 | — | 0.225 | — |
| PyTorch (CUDA torch.compile) | 3.390 | — | 0.680 | — |
| JAX (CUDA jit) | 5.136 | — | 0.423 | — |
| Numba (parallel online) | — | 306.083 | — | 1.696 |
| PyTorch (cdist + logsumexp) | — | 145.467 | — | 0.147 |
| PyTorch (torch.compile) | — | 62.486 | — | 1.180 |
| JAX (jit + logsumexp) | — | 122.359 | — | 0.257 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,571.735 | 1,152.772 | 2,724.507 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 620.185 | 208.205 | 828.390 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 895.715 | 0.000 | 895.715 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 830.503 | 0.000 | 830.503 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.537 | 62.349 | 0.292 | 0.250 |
| Parakeet (NumPy vectorized) | 6.648 | 62.650 | 0.499 | 0.371 |
| PyTorch (CUDA eager) | 453.601 | — | 0.466 | — |
| PyTorch (CUDA torch.compile) | 20.974 | — | 1.236 | — |
| JAX (CUDA jit) | 12.351 | — | 0.239 | — |
| Numba (parallel) | — | 364.849 | — | 0.824 |
| PyTorch (vectorized RK4) | — | 4,005.304 | — | 4.009 |
| PyTorch (torch.compile) | — | 51.795 | — | 1.618 |
| JAX (jit + fori_loop) | — | 1,045.120 | — | 1.114 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 185.997 | 97.506 | 283.503 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 328.207 | 159.492 | 487.700 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 183.499 | 0.000 | 183.499 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 305.943 | 0.000 | 305.943 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 8.018 | 62.337 | 0.786 | 0.435 |
| Parakeet (par.value_and_grad) | 30.965 | 64.215 | 0.730 | 0.906 |
| Parakeet (closed-form grad) | 27.748 | 62.033 | 0.562 | 0.449 |
| PyTorch (CUDA autograd) | 37.392 | — | 0.106 | — |
| PyTorch (CUDA torch.compile) | 13.164 | — | 3.290 | — |
| JAX (CUDA jit + value_and_grad) | 8.543 | — | 0.986 | — |
| NumPy (vectorized GD) | — | 190.359 | — | 0.194 |
| Numba (parallel) | — | 34.172 | — | 1.130 |
| PyTorch (autograd GD) | — | 76.711 | — | 0.079 |
| PyTorch (torch.compile) | — | 45.752 | — | 1.643 |
| JAX (jit + value_and_grad) | — | 487.977 | — | 0.622 |
| scikit-learn (L-BFGS solver) | — | 96.037 | — | 0.098 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 397.100 | 366.770 | 763.870 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 397.166 | 293.896 | 691.062 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 341.105 | 185.870 | 526.975 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 369.645 | 0.000 | 369.645 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 841.409 | 0.000 | 841.409 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 384.115 | 0.000 | 384.115 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.997 | 8.357 | 0.361 | 0.572 |
| Parakeet (comprehension) | 4.300 | 9.091 | 0.339 | 0.229 |
| JAX (sorted segment sum) | 7.863 | — | 0.209 | — |
| CuPy (CSR SpMV) | 6.501 | — | 9.637 | — |
| PyTorch (CUDA sparse CSR mm) | 3.323 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 8.656 | — | 0.248 |
| SciPy (scipy.sparse CSR) | — | 67.354 | — | 0.071 |
| Numba (parallel) | — | 4.370 | — | 1.313 |
| PyTorch (sparse CSR mm) | — | 10.417 | — | 0.031 |
| JAX (jit segment_sum) | — | 86.655 | — | 0.152 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 252.922 | 95.714 | 348.636 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 253.240 | 73.252 | 326.492 | 2 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 441.198 | 0.000 | 441.198 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 217.831 | 0.000 | 217.831 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 236.707 | 0.000 | 236.707 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.640 | 1.878 | 0.607 | 0.208 |
| JAX (batched anti-diagonals) | 4.606 | 99.533 | 0.134 | 0.175 |
| PyTorch (CUDA anti-diagonals) | 78.723 | — | 0.104 | — |
| PyTorch (CUDA torch.compile) | 10.438 | — | 1.782 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.666 | — | 0.233 |
| Numba (parallel) | — | 1.720 | — | 1.052 |
| NumPy (anti-diagonal batched) | — | 543.637 | — | 0.567 |
| PyTorch (anti-diagonal batched) | — | 138.595 | — | 0.175 |
| PyTorch (torch.compile) | — | 13.821 | — | 2.517 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 317.514 | 284.494 | 602.008 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 204.861 | 0.000 | 204.861 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 177.779 | 0.000 | 177.779 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.183 | 0.688 | 0.768 | 0.266 |
| JAX (jit + lax.scan) | 3.653 | 33.724 | 0.319 | 0.122 |
| PyTorch (CUDA batched vectorized) | 15.678 | — | 0.017 | — |
| PyTorch (CUDA torch.compile) | 16.668 | — | 1.298 | — |
| NumPy (batched vectorized) | — | 514.464 | — | 0.550 |
| Numba (parallel) | — | 1.585 | — | 1.133 |
| PyTorch (batched vectorized) | — | 51.114 | — | 0.049 |
| PyTorch (torch.compile) | — | 28.918 | — | 0.904 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 362.532 | 399.021 | 761.552 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 262.805 | 0.000 | 262.805 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.936 | 43.123 | 1.385 | 1.175 |
| Parakeet (comprehension) | 0.928 | 42.425 | 0.273 | 0.172 |
| Parakeet (par.map) | 0.932 | 43.247 | 0.293 | 0.170 |
| PyTorch (eager) | 7.516 | 673.700 | 0.077 | 0.709 |
| PyTorch (torch.compile) | 1.004 | 33.308 | 3.554 | 3.186 |
| JAX (jit) | 1.144 | 47.821 | 0.214 | 0.119 |
| Parakeet (loop, 1T) | Not run on this backend | 42.301 | — | 0.170 |
| NumPy (broadcast) | — | 1,850.958 | — | 1.871 |
| Numba (parallel) | — | 48.007 | — | 0.939 |
| Numba (1T) | — | 915.824 | — | 1.142 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,261.449 | 110.547 | 1,371.996 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 164.782 | 103.786 | 268.567 | 0 | 0 |
    | Parakeet (par.map) | A100 | 178.115 | 110.168 | 288.283 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,007.884 | 0.000 | 1,007.884 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 136.104 | 0.000 | 136.104 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 134.423 | 0.000 | 134.423 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 134.578 | 0.000 | 134.578 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.240 | 54.351 | 0.243 | 0.057 |
| Parakeet (comprehension) | 1.385 | 54.354 | 0.273 | 0.183 |
| PyTorch (eager) | 345.056 | 15,970.730 | 0.377 | 15.996 |
| PyTorch (torch.compile) | 58.935 | 5,115.760 | 0.730 | 6.027 |
| JAX (jit) | 61.726 | 1,919.996 | 0.158 | 2.108 |
| Parakeet (loop, 1T) | Not run on this backend | 1,717.790 | — | 1.837 |
| NumPy (vectorized) | — | 30,509.671 | — | 30.616 |
| Numba (parallel) | — | 129.792 | — | 0.918 |
| Numba (1T) | — | 1,663.363 | — | 1.837 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 148.631 | 89.711 | 238.341 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 180.208 | 87.730 | 267.938 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 126.636 | 0.000 | 126.636 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 102.483 | 0.000 | 102.483 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.368 | 2.357 | 0.449 | 0.003 |
| Parakeet (NumPy) | 0.379 | 5.660 | 0.424 | 0.168 |
| Parakeet (comprehension) | 0.526 | 5.703 | 0.516 | 0.180 |
| PyTorch (eager) | 18.387 | 2,673.698 | 0.033 | 2.578 |
| PyTorch (torch.compile) | 1.999 | 42.388 | 7.259 | 3.915 |
| JAX (jit) | 2.085 | 4,067.253 | 0.216 | 4.091 |
| Parakeet (loop, 1T) | Not run on this backend | 161.680 | — | 0.392 |
| NumPy (broadcast) | — | 7,741.156 | — | 7.697 |
| Numba (parallel) | — | 16.313 | — | 0.435 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 223.197 | 221.538 | 444.735 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 205.224 | 214.062 | 419.287 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 313.272 | 198.099 | 511.370 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 160.921 | 0.000 | 160.921 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 172.533 | 0.000 | 172.533 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 216.170 | 0.000 | 216.170 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.963 | 17.697 | 0.409 | 0.255 |
| Parakeet (par.parfor) | 2.109 | 17.803 | 0.363 | 0.243 |
| Parakeet (comprehension) | 2.159 | 17.605 | 0.372 | 0.252 |
| PyTorch (eager) | 8.264 | 271.102 | 0.009 | 0.272 |
| PyTorch (torch.compile) | 1.672 | 5.399 | 0.699 | 0.782 |
| JAX (jit) | 8.951 | 436.027 | 0.104 | 0.467 |
| Parakeet (loop, 1T) | Not run on this backend | 115.232 | — | 0.323 |
| NumPy (slicing) | — | 540.826 | — | 0.714 |
| Numba (parallel) | — | 6.913 | — | 0.441 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 205.371 | 196.769 | 402.140 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 198.263 | 158.751 | 357.014 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 202.684 | 163.067 | 365.751 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 235.520 | 0.000 | 235.520 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 222.542 | 0.000 | 222.542 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 231.317 | 0.000 | 231.317 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 211.960 | 0.000 | 211.960 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.158 | 16.899 | 0.360 | 0.009 |
| Parakeet (SciPy lfilter) | 67.006 | 18.260 | 0.374 | 0.155 |
| PyTorch (parallel scan) | 2.104 | 46.833 | 0.079 | 0.039 |
| PyTorch (torch.compile) | 1.496 | 21.097 | 1.516 | 1.566 |
| JAX (associative_scan) | 3.803 | 99.825 | 1.974 | 0.721 |
| Parakeet (1T) | Not run on this backend | 173.084 | — | 0.291 |
| SciPy (lfilter) | — | 224.165 | — | 0.223 |
| Numba (1T) | — | 156.494 | — | 0.279 |
| Numba (parallel) | — | 102.513 | — | 1.097 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 152.783 | 202.014 | 354.797 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 191.075 | 98.975 | 290.049 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 143.809 | 0.000 | 143.809 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 119.061 | 0.000 | 119.061 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 22.546 | 38.339 | 1.076 | 0.486 |
| Parakeet (comprehension) | 17.673 | 37.893 | 0.916 | 0.482 |
| PyTorch (cdist + scatter) | 4.221 | 197.214 | 0.027 | 0.162 |
| PyTorch (torch.compile) | 2.069 | 151.470 | 1.895 | 1.894 |
| JAX (jit) | 4.978 | 51.889 | 0.618 | 0.107 |
| Parakeet (loop, 1T) | Not run on this backend | 394.778 | — | 0.655 |
| NumPy (matmul + add.at) | — | 700.409 | — | 0.693 |
| Numba (parallel) | — | 51.101 | — | 2.397 |
| scikit-learn (KMeans, 1 iter) | — | 172.881 | — | 0.188 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 451.235 | 596.011 | 1,047.246 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 441.333 | 451.690 | 893.023 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 444.490 | 0.000 | 444.490 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 442.857 | 0.000 | 442.857 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 253.481 | 0.000 | 253.481 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.4/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.792 | 0.492 | 0.562 | 0.275 |
| Parakeet (Biotite sequences to score) | 14.721 | 2.382 | 0.772 | 0.384 |
| CuPy RawKernel (Gotoh affine DP) | 6.395 | — | 0.109 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.984 | — | 0.586 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.597 | — | 0.703 |
| Biopython (C PairwiseAligner) | — | 13.228 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.395 | — | 0.022 |
| parasail (C SIMD) | — | 9.599 | — | 0.010 |
| Numba (parallel) | — | 0.334 | — | 1.151 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 359.293 | 188.291 | 547.585 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 511.975 | 238.933 | 750.908 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 272.735 | 0.000 | 272.735 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 583.430 | 0.000 | 583.430 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 683.650 | 0.000 | 683.650 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 380.033 | 0.000 | 380.033 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.572 | 0.319 | 0.835 | 0.447 |
| Parakeet (list[str] to result) | 2.244 | 0.777 | 0.658 | 0.216 |
| Parakeet (pandas Arrow strings to result) | 2.253 | 0.789 | 0.377 | 0.215 |
| CuPy RawKernel (Myers 64-bit) | 0.261 | — | 0.171 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.710 | — | 0.175 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.770 | — | 0.168 |
| edlib (C++ Myers) | — | 6.237 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.772 | — | 0.005 |
| Numba (parallel) | — | 0.141 | — | 1.564 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 626.138 | 195.555 | 821.692 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 385.006 | 264.733 | 649.739 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 366.446 | 1.010 | 367.456 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 343.231 | 0.000 | 343.231 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 168.516 | 0.000 | 168.516 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 163.391 | 0.000 | 163.391 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 213.483 | 0.000 | 213.483 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 212.444 | 0.000 | 212.444 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.203 | 1.438 | 1.107 | 0.885 |
| PyTorch (float32) | 0.885 | 7.726 | 0.138 | 0.019 |
| PyTorch (torch.compile float32) | 0.836 | 3.147 | 3.153 | 3.005 |
| JAX (jit float32) | 0.423 | 11.517 | 1.649 | 0.075 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.839 | — | 0.315 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.497 | — | 0.173 |
| RDKit (C++ BulkTanimoto) | — | 287.618 | — | 0.287 |
| Numba (parallel) | — | 5.980 | — | 0.707 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 382.487 | 718.555 | 1,101.042 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 881.761 | 0.000 | 881.761 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 280.925 | 0.000 | 280.925 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 113.347 | 0.000 | 113.347 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.632 | 0.493 | 5.177 | 2.288 |
| Parakeet (comprehension) | 0.706 | 0.578 | 5.295 | 2.212 |
| Parakeet (Biotite atoms to result) | 2.348 | 1.241 | 5.688 | 2.298 |
| PyTorch (batched SVD) | 2.457 | 7.698 | 0.905 | 0.011 |
| JAX (jit batched SVD) | 1.447 | 3.582 | 0.901 | 0.137 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.291 | — | 1.592 |
| NumPy (batched SVD) | — | 25.052 | — | 0.028 |
| Biotite (batched f32) | — | 22.977 | — | 0.025 |
| Numba (parallel) | — | 0.314 | — | 3.329 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 1,763.473 | 3,392.521 | 5,155.994 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,832.824 | 3,441.238 | 5,274.062 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 2,219.463 | 3,439.751 | 5,659.213 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 2,285.666 | 0.000 | 2,285.666 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 2,209.572 | 0.000 | 2,209.572 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,577.451 | 0.000 | 1,577.451 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 2,292.723 | 0.000 | 2,292.723 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.444 | 5.370 | 0.319 | 0.221 |
| PyTorch (scatter_add) | 0.285 | 20.456 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.420 | 28.367 | 0.075 | 0.070 |
| Parakeet (scatter, 1T) | Not run on this backend | 38.097 | — | 0.177 |
| Parakeet (naive loop, 1T) | Not run on this backend | 25.315 | — | 0.158 |
| NumPy (6× bincount) | — | 48.020 | — | 0.053 |
| Numba (1T) | — | 18.882 | — | 0.221 |
| Numba (parallel) | — | 13.165 | — | 1.765 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 239.654 | 74.006 | 313.660 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 211.315 | 0.000 | 211.315 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 132.895 | 0.000 | 132.895 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 129.577 | 0.000 | 129.577 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.136 | 0.715 | 0.547 | 0.275 |
| Parakeet (par.parfor) | 0.135 | 0.504 | 0.402 | 0.208 |
| Parakeet (NumPy) | 0.322 | 1.165 | 1.690 | 0.856 |
| Parakeet (Biotite atoms to result) | 2.883 | 1.688 | 2.374 | 1.661 |
| PyTorch (vectorized) | 0.510 | 259.889 | 0.007 | 0.167 |
| PyTorch (torch.compile) | 0.120 | 0.412 | 1.970 | 1.602 |
| JAX (jit) | 0.204 | 2.514 | 0.411 | 0.096 |
| Parakeet (loop, 1T) | Not run on this backend | 11.209 | — | 0.207 |
| NumPy (broadcast) | — | 36.887 | — | 0.045 |
| Biotite (dihedral) | — | 37.681 | — | 0.039 |
| Numba (parallel) | — | 0.380 | — | 0.788 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 373.119 | 166.926 | 540.045 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 263.399 | 132.112 | 395.511 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,132.989 | 543.202 | 1,676.190 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,629.469 | 725.206 | 2,354.676 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 206.081 | 0.000 | 206.081 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 272.436 | 0.000 | 272.436 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 852.630 | 0.000 | 852.630 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 194.342 | 0.000 | 194.342 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,656.154 | 0.000 | 1,656.154 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.002 | 1.048 | 0.608 | 0.226 |
| Parakeet (filter_pairs) | 1.897 | 1.864 | 0.638 | 0.212 |
| Parakeet (Biotite atoms to result) | 4.156 | 2.228 | 0.523 | 0.272 |
| PyTorch (cdist + nonzero) | 1.091 | 105.505 | 0.045 | 0.106 |
| JAX (jit pairwise + nonzero) | 6.730 | 234.206 | 1.296 | 0.572 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.725 | — | 0.973 |
| Parakeet (loop, 1T) | Not run on this backend | 18.530 | — | 0.207 |
| SciPy (cKDTree.query_pairs) | — | 5.391 | — | 0.006 |
| Biotite (CellList) | — | 6.548 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.418 | — | 1.024 |
| SciPy (cdist full matrix) | — | 107.613 | — | 0.110 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 279.912 | 321.392 | 601.304 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 332.616 | 298.233 | 630.849 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 321.026 | 191.788 | 512.814 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 971.137 | 0.000 | 971.137 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 223.757 | 0.000 | 223.757 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 209.272 | 0.000 | 209.272 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 187.110 | 0.000 | 187.110 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 266.500 | 0.000 | 266.500 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 15.425 | 6.311 | 0.790 | 0.576 |
| Parakeet (FASTQ text pairs to result) | 24.179 | 11.081 | 0.744 | 0.576 |
| CuPy RawKernel (rolling 21-mer) | 0.685 | — | 1.374 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 7.156 | — | 0.651 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 41.970 | — | 0.576 |
| Numba (parallel rolling) | — | 91.517 | — | 2.764 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 517.643 | 247.810 | 765.453 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 524.251 | 187.513 | 711.765 | 4 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 565.619 | 0.000 | 565.619 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 640.500 | 0.000 | 640.500 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 517.131 | 0.000 | 517.131 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 562.252 | 0.000 | 562.252 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.488 | 0.637 | 1.516 | 0.490 |
| Parakeet (list[str] to result) | 8.536 | 1.645 | 0.311 | 0.136 |
| CuPy RawKernel (unitig scoring) | 3.342 | — | 0.229 | — |
| Parakeet (packed, 1T) | Not run on this backend | 9.983 | — | 0.411 |
| Numba (same unitig scoring, parallel) | — | 11.999 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 1,119.080 | 376.534 | 1,495.614 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 187.479 | 110.897 | 298.376 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 485.554 | 0.000 | 485.554 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 397.327 | 0.000 | 397.327 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 132.136 | 0.000 | 132.136 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 11.224 | 6.276 | 1.121 | 0.836 |
| Parakeet (list[str] to abundance) | 30.387 | 18.077 | 1.127 | 0.924 |
| CuPy RawKernel (rolling EC + EM) | 5.181 | — | 1.301 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 69.395 | — | 0.603 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 75.815 | — | 0.770 |
| Numba (parallel EC + EM) | — | 9.734 | — | 3.959 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 855.600 | 237.528 | 1,093.129 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 859.521 | 213.680 | 1,073.201 | 11 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 826.169 | 0.000 | 826.169 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 523.727 | 0.000 | 523.727 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 685.991 | 0.000 | 685.991 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 898.441 | 0.000 | 898.441 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.251 | 1.723 | 2.826 | 1.034 |
| CuPy RawKernel (partition + assemble + translate) | 9.418 | — | 0.429 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.927 | — | 1.506 |
| Parakeet (1T) | Not run on this backend | 23.270 | — | 0.026 |
| Numba (parallel, 32T) | — | 41.986 | — | 10.016 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,879.633 | — | 1.907 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,737.734 | 677.060 | 2,414.794 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,391.147 | 0.000 | 1,391.147 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,027.722 | 0.000 | 1,027.722 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 5.882 | 3.608 | 0.705 | 0.533 |
| Parakeet (pandas, dense keys) | 5.839 | 4.382 | 0.569 | 0.495 |
| Parakeet (SeriesGroupBy .agg) | 5.801 | 4.463 | 0.379 | 0.385 |
| Parakeet (pandas, dynamic keys) | 11.027 | 6.970 | 1.276 | 0.757 |
| Parakeet (direct pd.DataFrame) | 30.027 | 7.564 | 0.801 | 0.694 |
| cuDF (GPU) | 11.827 | — | 0.233 | — |
| pandas (eager) | — | 158.396 | — | 0.165 |
| Polars | — | 21.001 | — | 0.040 |
| DuckDB | — | 6.933 | — | 0.011 |
| Numba (parallel) | — | 18.007 | — | 2.100 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 482.693 | 203.769 | 686.461 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 363.728 | 193.584 | 557.312 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 366.567 | 0.908 | 367.475 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 695.059 | 558.253 | 1,253.312 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 690.199 | 69.406 | 759.604 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 422.565 | 0.000 | 422.565 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 487.148 | 0.000 | 487.148 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 377.863 | 0.000 | 377.863 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 737.916 | 0.000 | 737.916 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 682.071 | 0.000 | 682.071 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.326 | 10.163 | 1.771 | 1.999 |
| Parakeet (direct pd.DataFrame) | 37.164 | 11.326 | 1.061 | 1.227 |
| cuDF (GPU) | 7.943 | — | 0.015 | — |
| pandas (eager) | — | 222.380 | — | 0.219 |
| Polars | — | 22.691 | — | 0.027 |
| DuckDB | — | 7.713 | — | 0.009 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,133.752 | 604.880 | 1,738.631 | 10 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 886.916 | 115.789 | 1,002.705 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,977.977 | 0.000 | 1,977.977 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 1,208.377 | 0.000 | 1,208.377 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 35.586 | 7.227 | 1.151 | 0.783 |
| Parakeet (direct pd.DataFrame) | 52.342 | 9.563 | 0.943 | 0.762 |
| cuDF (GPU) | 18.148 | — | 0.054 | — |
| pandas (eager) | — | 69.115 | — | 0.074 |
| Polars | — | 24.843 | — | 0.055 |
| DuckDB | — | 6.455 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 821.063 | 221.503 | 1,042.565 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 818.476 | 2.544 | 821.020 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 763.254 | 0.000 | 763.254 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 742.629 | 0.000 | 742.629 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.470 | 9.881 | 0.311 | 0.178 |
| Parakeet (direct pd.DataFrame) | 22.234 | 10.812 | 0.258 | 0.176 |
| pandas (eager) | — | 43.153 | — | 0.049 |
| Polars | — | 21.411 | — | 0.030 |
| DuckDB | — | 36.328 | — | 0.052 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 206.786 | 97.194 | 303.980 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 208.599 | 0.354 | 208.953 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 165.496 | 0.000 | 165.496 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 163.220 | 0.000 | 163.220 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.880 | 15.132 | 1.044 | 0.488 |
| Parakeet (direct pd.Series) | 40.446 | 15.566 | 0.594 | 0.482 |
| cuDF (GPU) | 10.169 | — | 0.076 | — |
| pandas (eager) | — | 213.833 | — | 0.214 |
| Polars | — | 105.204 | — | 0.141 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 416.921 | 585.425 | 1,002.347 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 424.486 | 60.114 | 484.599 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 455.015 | 0.000 | 455.015 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 450.211 | 0.000 | 450.211 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 46.275 | 37.106 | 1.206 | 0.337 |
| Parakeet (direct pd.Series) | 78.540 | 37.101 | 0.626 | 0.331 |
| cuDF (GPU) | 18.906 | — | 8.361 | — |
| pandas (eager) | — | 345.294 | — | 0.346 |
| Polars | — | 69.428 | — | 0.079 |
| Numba (1T) | — | 84.438 | — | 0.271 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 592.676 | 517.705 | 1,110.381 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 345.333 | 84.985 | 430.318 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 267.525 | 0.000 | 267.525 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 262.428 | 0.000 | 262.428 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.541 | 2.088 | 0.371 | 0.213 |
| Parakeet (direct pd.Series Arrow) | 10.906 | 2.257 | 0.259 | 0.213 |
| cuDF (GPU) | 2.374 | — | 0.008 | — |
| pandas (eager, object str) | — | 92.383 | — | 0.093 |
| pandas (eager, pyarrow str) | — | 92.697 | — | 0.100 |
| Polars | — | 104.776 | — | 0.114 |
| PyArrow (compute) | — | 84.293 | — | 0.087 |
| DuckDB | — | 86.267 | — | 0.084 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 235.070 | 129.711 | 364.781 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 240.816 | 0.434 | 241.250 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 208.201 | 0.000 | 208.201 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 207.873 | 0.000 | 207.873 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 53.673 | 49.796 | 0.801 | 0.703 |
| Parakeet (direct pd.Series Float64) | 64.802 | 58.707 | 0.657 | 0.699 |
| cuDF (GPU) | 8.617 | — | 0.020 | — |
| pandas (eager) | — | 318.752 | — | 0.346 |
| Polars | — | 75.015 | — | 0.103 |
| DuckDB | — | 119.879 | — | 0.157 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 528.398 | 190.265 | 718.663 | 2 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 524.254 | 29.674 | 553.928 | 7 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 645.603 | 0.000 | 645.603 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 631.819 | 0.000 | 631.819 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.960 | 8.725 | 0.349 | 0.229 |
| Parakeet (direct pd.DataFrame) | 24.783 | 9.302 | 0.258 | 0.225 |
| cuDF (GPU) | 11.749 | — | 0.609 | — |
| pandas (eager) | — | 232.474 | — | 0.235 |
| Polars | — | 282.307 | — | 0.300 |
| DuckDB | — | 10.027 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 226.961 | 112.471 | 339.433 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 225.451 | 0.411 | 225.861 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 217.161 | 0.000 | 217.161 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 213.355 | 0.000 | 213.355 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.127 | 0.839 | 0.233 | 0.142 |
| PyTorch (eager) | 0.753 | 30.650 | 0.048 | 0.070 |
| PyTorch (torch.compile) | 0.140 | 0.336 | 3.502 | 3.080 |
| JAX (jit) | 0.252 | 1.574 | 0.278 | 0.041 |
| Python class + NumPy (eager) | — | 82.277 | — | 0.082 |
| Numba (parallel) | — | 5.996 | — | 0.539 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 155.753 | 72.515 | 228.268 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 138.090 | 0.000 | 138.090 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 4.188 | 8.665 | 0.204 | 0.128 |
| Parakeet (Alphabet LUT) | 4.437 | 2.116 | 0.204 | 0.117 |
| Parakeet (loop) | 2.165 | 0.499 | 0.207 | 0.158 |
| PyTorch (eager) | 0.983 | 49.044 | 0.060 | 0.049 |
| PyTorch (torch.compile) | 0.187 | 9.035 | 0.433 | 0.803 |
| JAX (jit) | 0.170 | 57.686 | 0.166 | 0.070 |
| NumPy (broadcast) | — | 59.138 | — | 0.058 |
| Numba (parallel) | — | 0.185 | — | 0.376 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 132.450 | 64.588 | 197.037 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 134.603 | 61.861 | 196.463 | 0 | 0 |
    | Parakeet (loop) | A100 | 132.438 | 70.168 | 202.606 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 113.878 | 0.000 | 113.878 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 113.248 | 0.000 | 113.248 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 155.008 | 0.000 | 155.008 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.377 | 4.526 | 1.515 | 1.175 |
| Parakeet (native pandas inputs) | 6.711 | 4.712 | 0.009 | 0.005 |
| cuDF (GPU) | 23.913 | — | 0.027 | — |
| pandas (eager) | — | 3.118 | — | 0.005 |
| Polars | — | 7.738 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,056.771 | 427.336 | 1,484.107 | 13 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,166.912 | 0.000 | 1,166.912 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.150 | 0.618 | 0.283 | 0.163 |
| Parakeet (native pandas inputs) | 9.560 | 0.881 | 0.012 | 0.001 |
| cuDF (GPU) | 26.584 | — | 0.026 | — |
| pandas (eager) | — | 9.907 | — | 0.013 |
| Polars | — | 1.408 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 208.894 | 61.449 | 270.343 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 159.804 | 0.000 | 159.804 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.863 | 2.518 | 0.331 | 0.165 |
| Parakeet (native pandas input) | 24.106 | 3.113 | 0.027 | 0.004 |
| cuDF (GPU) | 4.101 | — | 0.006 | — |
| pandas (eager) | — | 65.859 | — | 0.097 |
| Polars | — | 3.520 | — | 0.005 |
| DuckDB | — | 12.874 | — | 0.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 217.100 | 106.093 | 323.193 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 159.363 | 0.000 | 159.363 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.573 | 0.648 | 0.538 | 0.400 |
| Parakeet (native categorical input) | 5.376 | 0.863 | 0.021 | 0.002 |
| cuDF (GPU) | 5.510 | — | 0.010 | — |
| pandas (eager) | — | 34.277 | — | 0.038 |
| Polars | — | 0.885 | — | 0.002 |
| DuckDB | — | 23.287 | — | 0.023 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 399.980 | 116.141 | 516.121 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 396.149 | 0.000 | 396.149 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.257 | 0.525 |
| Parakeet (comprehension) | 0.264 | 0.302 |
| Parakeet (par.* combinators) | 0.226 | 0.308 |
| Parakeet (par.map) | 0.256 | 0.300 |
| Parakeet (for loop) | 0.246 | 0.306 |
| Numba (parallel) | 0.088 | 0.774 |
| Faiss (IndexFlatL2) | 0.050 | 0.001 |
| SciPy (cKDTree) | 2.404 | 0.004 |
| scikit-learn (brute) | 3.907 | 0.012 |
| PyKeOps | 0.079 | 5.574 |
| NumPy | 7.241 | 0.009 |
| PyTorch (cdist) | 76.240 | 0.067 |
| torch.compile | 0.108 | 4.142 |
| PyTorch (blocked GEMM) | 73.927 | 0.063 |
| torch.compile (blocked GEMM) | 0.119 | 0.128 |
| JAX jit (blocked GEMM) | 0.328 | 0.081 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 419.077 | 0.000 | 419.077 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 300.328 | 0.000 | 300.328 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 306.080 | 0.000 | 306.080 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 297.961 | 0.000 | 297.961 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 304.865 | 0.000 | 304.865 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.131 | 0.728 |
| Parakeet (par.nn helpers) | 1.125 | 0.644 |
| Parakeet (comprehension) | 1.007 | 0.751 |
| Parakeet (par.* combinators) | 1.051 | 0.716 |
| Parakeet (for loop) | 0.618 | 0.214 |
| Numba (parallel) | 0.203 | 1.207 |
| PyKeOps | 0.177 | 5.630 |
| SciPy (cdist) | 1.372 | 0.004 |
| NumPy | 7.788 | 0.008 |
| PyTorch (cdist) | 90.000 | 0.096 |
| torch.compile | 20.991 | 1.089 |
| PyTorch (blocked GEMM) | 87.990 | 0.095 |
| torch.compile (blocked GEMM) | 20.991 | 0.152 |
| JAX jit (blocked GEMM) | 0.616 | 0.057 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 724.799 | 0.000 | 724.799 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 641.708 | 0.000 | 641.708 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 748.321 | 0.000 | 748.321 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 713.454 | 0.000 | 713.454 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 211.435 | 0.000 | 211.435 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.986 | 0.033 |
| Parakeet (comprehension) | 0.997 | 0.002 |
| Parakeet (par.* combinators) | 1.008 | 0.003 |
| Parakeet (par.map) | 0.902 | 0.002 |
| Parakeet (for loop) | 0.898 | 0.002 |
| Numba (parallel) | 3.703 | 0.007 |
| Faiss (IndexFlatL2) | 0.845 | 0.010 |
| SciPy (cKDTree) | 9.902 | 0.012 |
| scikit-learn (brute) | 109.873 | 0.145 |
| PyKeOps | 2.397 | 5.613 |
| NumPy | 317.312 | 0.319 |
| PyTorch (cdist) | 94.488 | 0.062 |
| torch.compile | 0.906 | 0.916 |
| PyTorch (blocked GEMM) | 339.053 | 0.327 |
| torch.compile (blocked GEMM) | 1.082 | 0.988 |
| JAX jit (blocked GEMM) | 3.291 | 0.063 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.970 | 0.000 | 30.970 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.309 | 0.004 |
| Parakeet (par.nn helpers) | 3.461 | 0.004 |
| Parakeet (comprehension) | 3.210 | 0.004 |
| Parakeet (par.* combinators) | 3.351 | 0.004 |
| Parakeet (for loop) | 3.578 | 0.005 |
| Numba (parallel) | 4.861 | 0.010 |
| PyKeOps | 4.920 | 5.667 |
| SciPy (cdist) | 78.370 | 0.084 |
| NumPy | 330.134 | 0.330 |
| PyTorch (cdist) | 112.975 | 0.160 |
| torch.compile | 45.050 | 1.133 |
| PyTorch (blocked GEMM) | 389.024 | 0.393 |
| torch.compile (blocked GEMM) | 143.996 | 1.235 |
| JAX jit (blocked GEMM) | 5.582 | 0.067 |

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
| Parakeet (NumPy broadcast) | 1.266 | 0.615 |
| Parakeet (par.nn helpers) | 1.263 | 0.924 |
| Parakeet (par.* combinators) | 1.050 | 0.764 |
| Numba (parallel) | 6.008 | 0.972 |
| NumPy | 6.180 | 0.024 |
| PyTorch SDPA | 319.748 | 0.267 |
| torch.compile | 129.524 | 0.221 |
| JAX jit (causal SDPA) | 1.352 | 0.071 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 612.797 | 0.000 | 612.797 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 921.406 | 0.000 | 921.406 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 761.392 | 0.000 | 761.392 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.831 | 0.414 |
| Parakeet (par.nn helpers) | 1.622 | 0.407 |
| Parakeet (par.* combinators) | 1.719 | 0.526 |
| Numba (parallel) | 28.988 | 0.603 |
| NumPy | 2.515 | 0.012 |
| PyTorch (cross_entropy) | 11.995 | 0.029 |
| torch.compile | 0.236 | 1.121 |
| JAX jit (blocked logsumexp) | 2.116 | 0.078 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 410.388 | 0.000 | 410.388 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 404.011 | 0.000 | 404.011 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 522.737 | 0.000 | 522.737 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.216 | 0.264 |
| Parakeet (comprehension) | 0.216 | 0.250 |
| Parakeet (NumPy broadcast) | 0.233 | 0.257 |
| Parakeet (for loop) | 0.204 | 0.250 |
| Numba (parallel) | 0.116 | 1.380 |
| Numba (serial) | 0.314 | 0.318 |
| NumPy | 0.748 | 0.001 |
| PyTorch (scatter_add) | 0.635 | 0.001 |
| torch.compile | 0.648 | 0.939 |
| JAX jit (segment sum) | 0.440 | 0.058 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 261.447 | 0.000 | 261.447 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 247.839 | 0.000 | 247.839 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 254.934 | 0.000 | 254.934 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 248.597 | 0.000 | 248.597 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.4 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`23337e029780`](https://github.com/iskandr/parakeet/commit/23337e0297806c9a9818bc8b858acda67eb3bc2e).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.4/benchmarks)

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
| Parakeet (planned) | 0.165 | 0.517 | 0.896 | 0.907 |
| Parakeet (source order) | 0.166 | 0.526 | 0.360 | 0.130 |
| JAX jit (factored) | 0.196 | 1.628 | 0.323 | 0.051 |
| PyTorch (factored) | 0.103 | 0.195 | 0.071 | 0.002 |
| PyTorch (torch.compile) | 0.109 | 0.196 | 3.006 | 3.180 |
| Numba (factored) | — | 11.986 | — | 1.087 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 562.020 | 319.145 | 881.165 | 0 | 0 |
    | Parakeet (source order) | A100 | 353.316 | 0.475 | 353.790 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 791.012 | 0.000 | 791.012 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 127.507 | 0.000 | 127.507 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.120 | 0.092 | 0.654 | 0.242 |
| Parakeet (source order) | 3.441 | 0.225 | 0.511 | 0.120 |
| JAX jit (factored) | 0.120 | 0.200 | 0.168 | 0.041 |
| PyTorch (factored) | 0.070 | 0.092 | 0.029 | 0.002 |
| PyTorch (torch.compile) | 0.070 | 0.100 | 0.553 | 0.891 |
| Numba (parallel) | — | 0.040 | — | 0.640 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 297.417 | 351.333 | 648.750 | 0 | 0 |
    | Parakeet (source order) | A100 | 229.128 | 275.102 | 504.230 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 240.771 | 0.000 | 240.771 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 117.834 | 0.000 | 117.834 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.112 | 0.229 | 1.684 | 1.663 |
| Parakeet (source order) | 5.731 | 2.109 | 0.564 | 0.140 |
| JAX jit (factored) | 0.106 | 0.712 | 0.167 | 0.045 |
| PyTorch (factored) | 0.067 | 0.116 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.069 | 0.037 | 0.423 | 0.740 |
| Numba (parallel) | — | 0.029 | — | 0.836 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,327.632 | 350.752 | 1,678.384 | 0 | 0 |
    | Parakeet (source order) | A100 | 236.817 | 317.825 | 554.642 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,660.142 | 0.000 | 1,660.142 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 136.587 | 0.000 | 136.587 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.564 | 8.899 | 1.337 | 0.415 |
| Parakeet (separate projections) | 1.567 | 6.164 | 1.891 | 0.141 |
| JAX jit (factored) | 1.624 | 22.571 | 7.132 | 0.090 |
| PyTorch (factored) | 1.336 | 13.242 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.231 | 13.108 | 0.668 | 0.767 |
| Numba (factored) | — | 22.846 | — | 0.502 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 380.730 | 814.716 | 1,195.446 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 432.611 | 1,446.689 | 1,879.300 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 401.706 | 0.000 | 401.706 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 130.098 | 0.000 | 130.098 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.181 | Not run on this backend | 0.341 | — |
| Parakeet (NVRTC) | 0.188 | Not run on this backend | 0.117 | — |
| JAX jit | 0.176 | 0.501 | 0.144 | 0.016 |
| PyTorch (eager) | 0.294 | 7.709 | 0.014 | 0.008 |
| PyTorch (torch.compile) | 0.107 | 0.539 | 0.562 | 0.813 |
| Parakeet (CPU) | Not run on this backend | 0.612 | — | 0.266 |
| Numba (parallel) | — | 6.070 | — | 0.641 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 196.537 | 141.561 | 338.098 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 16.151 | 98.545 | 114.696 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 263.136 | 0.000 | 263.136 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.951 | 20.615 | 0.919 | 0.625 |
| JAX jit (sorted segment reductions) | 1.240 | 46.289 | 0.380 | 0.283 |
| PyTorch (scatter_reduce + autograd) | 1.662 | 39.477 | 0.133 | 0.054 |
| Numba (parallel) | — | 8.057 | — | 1.604 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 573.744 | 330.275 | 904.019 | 0 | 0 |
    | Parakeet | 32-core CPU | 454.629 | 0.000 | 454.629 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.351 | 4.777 | 0.387 | 0.006 |
| JAX jit (rolling hyperplane JVP) | 4.929 | 52.757 | 0.155 | 0.161 |
| PyTorch (rolling hyperplane JVP) | 237.931 | 189.039 | 0.238 | 0.193 |
| Numba (parallel wavefront JVP) | — | 11.862 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 214.811 | 159.167 | 373.978 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.086 | 3.428 | 0.576 | 0.004 |
| JAX jit (rolling hyperplanes) | 5.724 | 16.941 | 0.164 | 0.125 |
| PyTorch (rolling hyperplanes) | 119.336 | 94.677 | 0.215 | 0.099 |
| Numba (parallel wavefront) | — | 5.914 | — | 0.995 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 360.459 | 198.679 | 559.138 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.202 | 0.411 | 0.622 | 0.432 |
| Parakeet (Arrow input) | 19.121 | 8.149 | 0.460 | 0.271 |
| cuDF (GPU Categorical) | 4.125 | — | 0.036 | — |
| pandas Categorical | — | 1.071 | — | 0.004 |
| PyArrow (compute) | — | 374.157 | — | 0.389 |
| Polars (Categorical) | — | 6.080 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 459.445 | 125.425 | 584.870 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 301.691 | 123.269 | 424.960 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 325.749 | 0.000 | 325.749 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 257.647 | 0.000 | 257.647 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.128 | 0.502 | 0.207 | 0.107 |
| JAX jit (static dictionary) | 0.146 | 0.516 | 0.080 | 0.044 |
| PyTorch (static dictionary) | 0.085 | 3.194 | 0.035 | 0.004 |
| PyTorch (torch.compile) | 0.078 | 5.039 | 2.905 | 3.149 |
| Numba (parallel) | — | 0.059 | — | 0.511 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 135.097 | 69.193 | 204.290 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 104.360 | 0.000 | 104.360 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.376 | 3.987 | 0.422 | 0.342 |
| JAX jit (packed gather) | 0.396 | 9.281 | 0.103 | 0.069 |
| PyTorch (packed gather) | 1.634 | 91.515 | 0.088 | 0.088 |
| PyTorch (torch.compile) | 0.281 | 2.326 | 3.128 | 2.963 |
| Numba (parallel) | — | 2.127 | — | 0.710 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 341.651 | 68.650 | 410.301 | 0 | 0 |
    | Parakeet | 32-core CPU | 226.599 | 0.000 | 226.599 | 0 | 0 |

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
| Parakeet | 0.320 | 2.405 | 2.589 | 0.754 |
| PyTorch matmul | 0.056 | 2,820.444 | 0.159 | 2.679 |
| torch.compile | 0.126 | 2,858.517 | 0.135 | 2.923 |
| JAX (jit) | 0.146 | 1.904 | 1.335 | 0.029 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 605.187 | 1,790.558 | 2,395.745 | 0 | 0 |
    | Parakeet | 32-core CPU | 749.214 | 0.000 | 749.214 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.328 | 0.883 | 2.444 | 0.570 |
| PyTorch matmul | 0.096 | 111.445 | 0.001 | 0.111 |
| torch.compile | 0.110 | 113.178 | 0.163 | 0.225 |
| JAX (jit) | 0.094 | 0.903 | 0.938 | 0.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 633.297 | 1,794.659 | 2,427.956 | 0 | 0 |
    | Parakeet | 32-core CPU | 566.773 | 0.000 | 566.773 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.331 | 2.502 | 2.493 | 0.216 |
| PyTorch matmul | 0.050 | 3.101 | 0.130 | 0.010 |
| torch.compile | 0.102 | 3.035 | 0.125 | 0.090 |
| JAX (jit) | 0.132 | 1.173 | 1.387 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 319.032 | 2,027.042 | 2,346.075 | 0 | 0 |
    | Parakeet | 32-core CPU | 212.039 | 0.000 | 212.039 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.321 | 0.785 | 2.384 | 0.413 |
| PyTorch matmul | 0.092 | 0.328 | 0.001 | 0.002 |
| torch.compile | 0.106 | 0.363 | 0.154 | 0.106 |
| JAX (jit) | 0.096 | 0.533 | 0.985 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 342.836 | 2,031.924 | 2,374.760 | 0 | 0 |
    | Parakeet | 32-core CPU | 409.494 | 0.000 | 409.494 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.851 | 3.951 | 0.003 | 0.374 |
| PyTorch eager | 0.498 | 5.671 | 0.001 | 0.004 |
| torch.compile | 0.443 | 1.544 | 1.411 | 1.602 |
| JAX (jit value_and_grad) | 0.235 | 3.003 | 0.206 | 0.070 |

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
| Parakeet (native module) | 7.454 | 20.857 | 10.013 | 5.112 |
| PyTorch eager | 7.046 | 10.405 | 0.008 | 0.011 |
| torch.compile | 2.892 | 4.598 | 5.504 | 3.548 |
| JAX (jit value_and_grad) | 1.216 | 20.279 | 62.208 | 0.653 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 1,583.108 | 1,583.108 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.494 | 2.807 | 2.422 | 0.746 |
| PyTorch eager | 0.250 | 0.736 | 0.083 | 0.005 |
| torch.compile | 0.274 | 0.863 | 4.158 | 4.038 |
| JAX (jit) | 0.410 | 1.286 | 9.136 | 0.035 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,692.845 | 631.086 | 2,323.931 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 637.240 | 0.000 | 637.240 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.683 | 6.221 | 0.826 | 0.617 |
| Parakeet (resident arrays) | 0.283 | 5.565 | 0.254 | 0.363 |
| xarray with CuPy | 0.777 | — | 0.295 | — |
| JAX (jit) | 0.191 | 39.485 | 0.444 | 0.089 |
| PyTorch (eager) | 0.489 | 14.414 | 0.041 | 0.019 |
| PyTorch (torch.compile) | 0.141 | 0.734 | 3.851 | 3.271 |
| xarray with NumPy | — | 72.159 | — | 0.072 |
| Numba (parallel) | — | 2.971 | — | 0.888 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 468.574 | 327.570 | 796.144 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 249.525 | 0.406 | 249.932 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 495.524 | 0.000 | 495.524 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 355.413 | 0.000 | 355.413 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.866 | 2.104 | 0.684 | 0.581 |
| Parakeet (resident arrays) | 0.190 | 0.209 | 0.339 | 0.211 |
| xarray with CuPy | 1.337 | — | 0.162 | — |
| JAX (jit) | 0.099 | 1.600 | 0.275 | 0.039 |
| PyTorch (eager) | 0.137 | 0.730 | 0.077 | 0.002 |
| PyTorch (torch.compile) | 0.059 | 0.856 | 1.208 | 0.837 |
| xarray with NumPy | — | 28.991 | — | 0.043 |
| Numba (parallel) | — | 5.999 | — | 0.585 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 379.556 | 294.886 | 674.442 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 184.562 | 150.978 | 335.540 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 574.528 | 0.000 | 574.528 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 209.878 | 0.000 | 209.878 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.522 | 3.414 | 0.516 | 0.281 |
| CuPy sparse | 1.121 | — | 5.886 | — |
| PyTorch (sparse CSR) | 0.325 | 0.447 | 0.080 | 0.006 |
| JAX (jit segment_sum) | 1.063 | 27.332 | 0.130 | 0.094 |
| SciPy sparse | — | 46.340 | — | 0.047 |
| Numba (parallel) | — | 11.995 | — | 1.145 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 340.923 | 168.758 | 509.681 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 274.381 | 0.000 | 274.381 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.484 | 1.714 | 0.573 | 0.331 |
| CuPy | 2.248 | — | 1.987 | — |
| Parakeet (Arrow batch to result) | 7.056 | 4.944 | 0.010 | 0.006 |
| PyTorch (eager) | 1.162 | 2.643 | 0.118 | 0.006 |
| JAX (jit) | 0.258 | 2.313 | 0.391 | 0.164 |
| NumPy | — | 4.377 | — | 0.008 |
| Numba (parallel) | — | 17.515 | — | 1.407 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 329.151 | 234.482 | 563.634 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 323.659 | 0.000 | 323.659 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.700 | 5.101 | 4.465 | 1.022 |
| CuPy | 2.029 | — | 1.093 | — |
| PyTorch (unique + bincount) | 2.335 | 3.837 | 0.142 | 0.010 |
| JAX (jit sort + segment_sum) | 1.627 | 8.705 | 0.139 | 0.094 |
| NumPy | — | 36.245 | — | 0.038 |
| Numba (parallel) | — | 0.306 | — | 2.265 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 795.635 | 255.572 | 1,051.207 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 897.602 | 0.000 | 897.602 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.274 | 1.390 | 2.242 | 1.064 |
| CuPy | 1.063 | — | 6.447 | — |
| PyTorch (eager) | 0.681 | 17.626 | 0.185 | 0.018 |
| JAX (jit) | 8.972 | 13.768 | 1.749 | 0.648 |
| NumPy | — | 62.764 | — | 0.068 |
| Numba (parallel) | — | 0.375 | — | 1.694 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,104.492 | 1,113.926 | 2,218.418 | 0 | 0 |
    | Parakeet | 32-core CPU | 955.838 | 0.000 | 955.838 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.388 | 1.270 | 0.775 | 0.698 |
| CuPy | 0.545 | — | 1.170 | — |
| PyTorch (autograd) | 1.065 | 1.069 | 0.107 | 0.009 |
| JAX (jit value_and_grad) | 0.217 | 0.519 | 0.232 | 0.072 |
| NumPy | — | 2.952 | — | 0.003 |
| Numba (parallel) | — | 0.064 | — | 1.354 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 445.267 | 322.535 | 767.802 | 0 | 0 |
    | Parakeet | 32-core CPU | 693.493 | 0.000 | 693.493 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.221 | 0.867 | 1.536 | 0.491 |
| CuPy | 0.329 | — | 0.333 | — |
| PyTorch (eager) | 0.241 | 0.577 | 0.013 | 0.001 |
| PyTorch (torch.compile) | 0.072 | 11.995 | 3.950 | 3.236 |
| JAX (jit) | 0.164 | 0.469 | 0.091 | 0.044 |
| NumPy | — | 1.923 | — | 0.002 |
| Numba (parallel) | — | 0.045 | — | 0.632 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,417.921 | 112.247 | 1,530.169 | 2 | 0 |
    | Parakeet | 32-core CPU | 487.958 | 0.000 | 487.958 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.416 | 1.796 | 0.881 | 0.738 |
| CuPy | 0.953 | — | 0.002 | — |
| PyTorch (autograd) | 1.300 | 60.089 | 0.002 | 0.120 |
| JAX (jit value_and_grad) | 0.228 | 1.121 | 0.158 | 0.078 |
| NumPy | — | 5.488 | — | 0.006 |
| Numba (parallel) | — | 0.086 | — | 1.103 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 592.090 | 281.286 | 873.376 | 5 | 0 |
    | Parakeet | 32-core CPU | 734.287 | 0.000 | 734.287 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.215 | 0.381 | 1.135 | 0.229 |
| CuPy | 0.130 | — | 0.328 | — |
| PyTorch (eager) | 0.104 | 0.293 | 0.002 | 0.001 |
| PyTorch (torch.compile) | 0.105 | 0.082 | 0.712 | 0.707 |
| JAX (jit) | 0.107 | 0.132 | 0.408 | 0.035 |
| NumPy | — | 1.602 | — | 0.002 |
| Numba (parallel) | — | 23.989 | — | 2.571 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 328.257 | 685.361 | 1,013.618 | 0 | 0 |
    | Parakeet | 32-core CPU | 226.581 | 0.000 | 226.581 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.354 | 0.046 | 0.249 | 0.132 |
| RDKit bulk (CPU) | 0.136 | 0.092 | 0.000 | 0.001 |
| PyTorch (LUT popcount) | 0.300 | 0.379 | 0.033 | 0.001 |
| PyTorch (torch.compile) | 0.057 | 0.079 | 0.813 | 0.960 |
| JAX (jit popcount) | 0.124 | 0.042 | 0.072 | 0.065 |
| Numba (parallel) | — | 0.014 | — | 0.540 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 167.933 | 78.117 | 246.050 | 0 | 0 |
    | Parakeet | 32-core CPU | 130.358 | 0.000 | 130.358 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.599 | 30.138 | 0.049 | 0.037 |
| RDKit parse and bulk (CPU) | 30.283 | 19.509 | 0.030 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.4/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.238 | 2.073 | 0.609 | 0.420 |
| JAX ragged_dot | 1.108 | 35.545 | 7.348 | 0.091 |
| PyTorch (grouped matmul) | 1.857 | 2.613 | 0.032 | 0.022 |
| Numba (parallel) | — | 2.806 | — | 0.807 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 443.196 | 152.495 | 595.691 | 0 | 0 |
    | Parakeet | 32-core CPU | 291.571 | 0.000 | 291.571 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.207 | 0.318 | 0.380 | 0.161 |
| CuPy | 0.663 | — | 0.663 | — |
| PyTorch (eager) | 0.454 | 9.176 | 0.113 | 0.011 |
| PyTorch (torch.compile) | 0.328 | 5.783 | 3.468 | 3.447 |
| JAX (jit) | 0.292 | 5.141 | 0.122 | 0.066 |
| NumPy | — | 18.058 | — | 0.021 |
| Numba (parallel) | — | 0.131 | — | 0.598 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 307.818 | 67.772 | 375.590 | 0 | 0 |
    | Parakeet | 32-core CPU | 157.375 | 0.000 | 157.375 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.193 | 0.211 | 0.225 | 0.124 |
| CuPy | 0.390 | — | 0.224 | — |
| PyTorch (eager) | 0.285 | 5.391 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.314 | 5.410 | 0.303 | 0.694 |
| JAX (jit) | 0.251 | 4.173 | 0.050 | 0.047 |
| NumPy | — | 6.832 | — | 0.008 |
| Numba (parallel) | — | 0.159 | — | 0.341 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 151.273 | 70.778 | 222.050 | 0 | 0 |
    | Parakeet | 32-core CPU | 122.103 | 0.000 | 122.103 | 0 | 0 |

<!-- end measurements -->
