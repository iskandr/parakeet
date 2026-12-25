# Release benchmarks

<a id="overview"></a>

Parakeet v1.55.13 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.55.13) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 8.454 | 112.015 | 1.628 | 1.182 |
| Parakeet (comprehension) | 9.985 | 109.429 | 0.209 | 0.412 |
| Parakeet (par.* combinators) | 9.997 | 109.051 | 0.666 | 0.447 |
| Parakeet (par.map) | 9.998 | 107.607 | 0.212 | 0.410 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.015 | 439.196 | 0.191 | 0.470 |
| torch.compile | 5.855 | 213.276 | 9.007 | 15.616 |
| PyTorch (blocked GEMM) | 14.512 | 4,779.243 | 0.016 | 4.670 |
| torch.compile (broadcast) | 18.544 | — | 4.506 | — |
| JAX jit | 32.701 | — | 4.835 | — |
| JAX jit (blocked GEMM) | 8.233 | 164.651 | 2.171 | 0.341 |
| Faiss (IndexFlatL2) | 4.785 | 82.897 | 0.078 | 0.154 |
| PyKeOps | 16.296 | 331.176 | 0.151 | 7.816 |
| Numba (parallel) | — | 481.532 | — | 1.868 |
| SciPy (cKDTree) | — | 929.769 | — | 0.957 |
| scikit-learn (brute) | — | 1,823.870 | — | 1.859 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 392.864 | — | 1.366 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 1,135.158 | 455.668 | 1,590.826 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 192.121 | 1.486 | 193.607 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 203.001 | 448.280 | 651.282 | 0 | 0 |
    | Parakeet (par.map) | A100 | 196.070 | 1.505 | 197.575 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 929.422 | 0.000 | 929.422 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 301.903 | 0.000 | 301.903 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 330.241 | 0.000 | 330.241 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 299.464 | 0.000 | 299.464 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.544 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.638 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.592 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.707 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.362 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.707 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.394 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.788 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.928 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.114 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.609 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.000 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 12.361 | 93.282 | 0.945 | 1.857 |
| Parakeet (par.nn helpers) | 11.572 | 92.843 | 0.209 | 0.226 |
| Parakeet (comprehension) | 11.550 | 92.603 | 0.898 | 0.378 |
| Parakeet (par.* combinators) | 11.558 | 93.106 | 0.204 | 0.226 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.448 | 425.305 | 0.032 | 0.404 |
| torch.compile | 3.839 | 179.402 | 4.673 | 1.325 |
| PyTorch (blocked GEMM) | 13.124 | 3,105.404 | 0.024 | 3.045 |
| torch.compile (broadcast) | 9.836 | — | 5.308 | — |
| JAX jit | 20.780 | — | 1.762 | — |
| JAX jit (blocked GEMM) | 6.148 | 258.920 | 2.565 | 0.367 |
| PyKeOps | 12.559 | 282.725 | 0.119 | 5.839 |
| Numba (parallel) | — | 322.593 | — | 1.489 |
| SciPy (cdist) | — | 4,811.881 | — | 5.045 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 333.183 | — | 2.335 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 186.245 | 741.892 | 928.137 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 191.636 | 1.197 | 192.833 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 181.911 | 700.731 | 882.643 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 186.735 | 1.197 | 187.932 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 1,725.206 | 0.000 | 1,725.206 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 131.522 | 0.000 | 131.522 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 283.541 | 0.000 | 283.541 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 131.542 | 0.000 | 131.542 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64 · 8 × 16 × 2,048 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 5.477 | 107.130 | 2.237 | 0.372 |
| Parakeet (par.nn helpers) | 5.498 | 106.829 | 0.210 | 0.254 |
| Parakeet (par.* combinators) | 5.459 | 108.157 | 2.267 | 0.423 |
| CuPy | 40.394 | — | 1.116 | — |
| PyTorch SDPA | 3.352 | 8,058.225 | 0.013 | 9.636 |
| torch.compile | 3.436 | 7,844.339 | 0.134 | 8.712 |
| JAX jit | 6.557 | — | 2.599 | — |
| JAX jit (causal SDPA) | 6.601 | 593.516 | 0.664 | 0.507 |
| Numba (parallel) | — | 791.447 | — | 2.243 |
| NumPy | — | 3,779.058 | — | 4.262 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 193.091 | 2,033.300 | 2,226.391 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 196.161 | 3.576 | 199.737 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 277.430 | 1,979.400 | 2,256.829 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 255.363 | 0.000 | 255.363 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 143.205 | 0.000 | 143.205 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 307.048 | 0.000 | 307.048 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

16,000,000 · 16,000,000 · 16,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 0.804 | 2.462 | 0.569 | 0.201 |
| Parakeet (comprehension) | 0.779 | 2.393 | 0.442 | 0.192 |
| Parakeet (NumPy broadcast) | 0.784 | 2.230 | 0.229 | 0.203 |
| Parakeet (for loop) | 0.791 | 2.365 | 0.338 | 0.193 |
| CuPy | 13.682 | — | 1.129 | — |
| PyTorch (scatter_add) | 10.627 | 37.703 | 0.067 | 0.038 |
| torch.compile | 5.378 | 37.098 | 0.833 | 0.974 |
| JAX jit | 6.824 | — | 0.415 | — |
| JAX jit (segment sum) | 8.662 | 42.447 | 0.486 | 0.099 |
| Numba (parallel) | — | 5.624 | — | 1.377 |
| Numba (serial) | — | 20.195 | — | 0.331 |
| NumPy | — | 60.430 | — | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 232.589 | 329.424 | 562.013 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 221.382 | 214.767 | 436.149 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 221.911 | 1.350 | 223.261 | 4 | 0 |
    | Parakeet (for loop) | A100 | 217.006 | 115.017 | 332.024 | 2 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 196.246 | 0.000 | 196.246 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 187.331 | 0.000 | 187.331 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 198.666 | 0.000 | 198.666 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 188.102 | 0.000 | 188.102 | 0 | 0 |

### Single-tree training on balanced data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 629.838 | 49.246 | 3.430 | 0.879 |
| Parakeet (BFS->DFS) | 633.340 | 45.553 | 2.959 | 0.958 |
| XGBoost (CUDA hist, 1 tree) | 7.859 | — | 0.054 | — |
| CatBoost (CUDA, 1 tree) | 1,215.234 | — | 0.358 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 214.699 | — | 1.397 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 207.172 | — | 1.035 |
| CatBoost (CPU, 1 tree) | — | 142.407 | — | 0.208 |
| scikit-learn (HistGB) | — | 385.834 | — | 0.439 |
| LightGBM (1 tree) | — | 13.660 | — | 0.850 |
| XGBoost (hist, 1 tree) | — | 4.141 | — | 0.376 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 1,973.053 | 186.733 | 2,159.786 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,541.548 | 356.066 | 1,897.614 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 1,166.357 | 0.000 | 1,166.357 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 754.619 | 0.000 | 754.619 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 812.440 | 0.000 | 812.440 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 906.442 | 0.000 | 906.442 | 0 | 0 |

### Single-tree training on skewed data

250,000 rows × 32 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 356.171 | 22.744 | 0.422 | 0.027 |
| Parakeet (BFS->DFS) | 354.621 | 23.392 | 0.378 | 0.028 |
| XGBoost (CUDA hist, 1 tree) | 8.004 | — | 0.010 | — |
| CatBoost (CUDA, 1 tree) | 1,209.526 | — | 0.291 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 99.781 | — | 0.098 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 105.975 | — | 0.105 |
| CatBoost (CPU, 1 tree) | — | 136.916 | — | 0.158 |
| scikit-learn (HistGB) | — | 375.242 | — | 0.330 |
| LightGBM (1 tree) | — | 24.436 | — | 0.126 |
| XGBoost (hist, 1 tree) | — | 3.165 | — | 0.046 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 15.586 | 185.597 | 2.765 | 0.471 |
| Parakeet (par.nn helpers) | 15.508 | 185.517 | 0.179 | 0.469 |
| Parakeet (par.* combinators) | 13.220 | 185.575 | 0.607 | 0.407 |
| CuPy | 19.285 | — | 0.929 | — |
| PyTorch (cross_entropy) | 6.019 | 219.262 | 0.007 | 0.221 |
| torch.compile | 3.782 | 142.272 | 2.082 | 1.347 |
| JAX jit | 4.354 | — | 2.258 | — |
| JAX jit (blocked logsumexp) | 7.574 | 131.070 | 1.650 | 0.204 |
| Numba (parallel) | — | 618.442 | — | 1.501 |
| NumPy | — | 876.757 | — | 0.918 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,345.684 | 399.762 | 2,745.446 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 158.547 | 1.405 | 159.952 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 191.210 | 398.407 | 589.617 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 284.264 | 0.000 | 284.264 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 281.270 | 0.000 | 281.270 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 219.504 | 0.000 | 219.504 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.450 | 16.565 | 0.527 | 0.049 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.298 | 18.780 | 7.768 | 3.506 | 7.2e-08 | 5.9e-08 | 108 |
| Parakeet par.nn.Module FP32 | 2.842 | 20.061 | 4.969 | 2.092 | 5.8e-08 | 6.6e-08 | 139 |
| Parakeet NumPy functional TF32 | 2.619 | Not run on this backend | 4.736 | — | 7.6e-05 | — | 108 |
| Parakeet par.nn.Module TF32 | 2.916 | Not run on this backend | 5.049 | — | 7.7e-05 | — | 139 |
| torch.compile FP32 | 4.397 | 11.026 | 16.953 | 19.555 | 4.7e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.418 | — | 6.185 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 4.533 | — | 10.518 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.340 | 14.384 | 59.047 | 0.546 | 9.7e-08 | 1e-07 | — |
| JAX jit TF32 | 1.857 | — | 18.383 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,786.872 | 2,641.672 | 7,428.543 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 3,605.000 | 1,185.744 | 4,790.743 | 13 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,210.488 | 2,329.237 | 4,539.725 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,514.165 | 2,363.071 | 4,877.235 | 15 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,456.778 | 0.000 | 3,456.778 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 2,039.830 | 0.000 | 2,039.830 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.863 | 78.739 | 0.036 | 0.115 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.715 | 101.125 | 6.061 | 3.032 | 1.6e-07 | 1.8e-07 | 186 |
| Parakeet par.nn.Module FP32 | 11.961 | 103.762 | 5.731 | 3.353 | 1.4e-07 | 1.8e-07 | 211 |
| Parakeet NumPy functional TF32 | 5.685 | Not run on this backend | 6.055 | — | 7.8e-05 | — | 194 |
| Parakeet par.nn.Module TF32 | 5.719 | Not run on this backend | 4.295 | — | 7.8e-05 | — | 219 |
| torch.compile FP32 | 10.607 | 49.457 | 12.956 | 8.412 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.131 | — | 10.017 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.507 | — | 10.549 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.642 | 144.405 | 87.838 | 0.868 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.712 | — | 27.051 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,566.368 | 1,152.165 | 5,718.532 | 27 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 5,148.539 | 274.286 | 5,422.825 | 34 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,464.296 | 2,280.209 | 5,744.505 | 29 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,527.158 | 473.972 | 4,001.130 | 39 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,858.806 | 0.000 | 2,858.806 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 3,188.710 | 0.000 | 3,188.710 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.110 | 391.281 | 0.070 | 0.624 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 45.824 | 398.711 | 6.539 | 3.935 | 1.7e-07 | 1.4e-07 | 250 |
| Parakeet par.nn.Module FP32 | 46.565 | 400.248 | 6.524 | 4.686 | 1.8e-07 | 1.4e-07 | 279 |
| Parakeet NumPy functional TF32 | 16.860 | Not run on this backend | 5.613 | — | 8.2e-05 (4 outlier leaves) | — | 268 |
| Parakeet par.nn.Module TF32 | 18.068 | Not run on this backend | 5.665 | — | 8.2e-05 (6 outlier leaves) | — | 297 |
| torch.compile FP32 | 45.593 | 240.024 | 17.552 | 10.631 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.860 | — | 15.647 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.174 | — | 12.295 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.112 | 554.270 | 80.527 | 1.480 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.494 | — | 28.861 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,836.885 | 69.428 | 5,906.313 | 34 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 5,984.391 | 69.891 | 6,054.282 | 37 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,392.782 | 742.103 | 5,134.884 | 37 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 4,516.671 | 718.884 | 5,235.555 | 41 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,408.203 | 0.000 | 3,408.203 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 4,095.676 | 0.000 | 4,095.676 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.55.13/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/nanogpt_bench.py#L848)

Routine releases run with **NVRTC** (`parakeet.config.cuda_compiler = "nvrtc"`), which combines the fastest cold CUDA compilation with matched warmed throughput and full kernel generality. The three-way backend sweep (`nvrtc`, `nvcc`, and direct `ptx`) remains available on demand via `python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.118 | 381.250 | 1.156 | 2.063 |
| Parakeet (2D comprehension) | 5.294 | 365.852 | 0.496 | 0.671 |
| PyTorch (CUDA eager) | 99.033 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.482 | — | 3.833 | — |
| JAX (CUDA jit) | 13.403 | — | 11.852 | — |
| Numba (parallel) | — | 310.616 | — | 1.178 |
| PyTorch (shifted stencil) | — | 4,283.805 | — | 4.041 |
| PyTorch (torch.compile) | — | 1,306.993 | — | 15.867 |
| JAX (jit shifted stencil) | — | 908.525 | — | 1.227 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 970.491 | 167.336 | 1,137.827 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 329.341 | 158.499 | 487.841 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 1,679.146 | 0.000 | 1,679.146 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 220.239 | 0.000 | 220.239 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 6.704 | 125.407 | 2.142 | 0.627 |
| Parakeet (online parfor, O(N) mem) | 423.705 | 195.445 | 0.989 | 0.735 |
| PyTorch (CUDA eager) | 15.971 | — | 0.226 | — |
| PyTorch (CUDA torch.compile) | 3.332 | — | 0.726 | — |
| JAX (CUDA jit) | 5.133 | — | 0.681 | — |
| Numba (parallel online) | — | 306.800 | — | 1.637 |
| PyTorch (cdist + logsumexp) | — | 151.555 | — | 0.150 |
| PyTorch (torch.compile) | — | 55.540 | — | 1.059 |
| JAX (jit + logsumexp) | — | 76.161 | — | 0.202 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,400.978 | 722.569 | 2,123.547 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 317.037 | 204.110 | 521.146 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 499.727 | 0.000 | 499.727 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 541.532 | 0.000 | 541.532 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 1 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1,000,000 × 500)

![Batched RK4 Lorenz ODE (1,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.629 | 62.563 | 0.240 | 0.249 |
| Parakeet (NumPy vectorized) | 6.718 | 75.353 | 0.408 | 0.383 |
| PyTorch (CUDA eager) | 455.922 | — | 0.475 | — |
| PyTorch (CUDA torch.compile) | 20.578 | — | 1.245 | — |
| JAX (CUDA jit) | 10.944 | — | 0.242 | — |
| Numba (parallel) | — | 365.397 | — | 0.814 |
| PyTorch (vectorized RK4) | — | 4,635.117 | — | 4.840 |
| PyTorch (torch.compile) | — | 70.122 | — | 1.583 |
| JAX (jit + fori_loop) | — | 432.777 | — | 0.509 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 140.829 | 89.915 | 230.744 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 239.903 | 156.232 | 396.135 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 178.980 | 0.000 | 178.980 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 306.571 | 0.000 | 306.571 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100,000 × 128, 50 steps)

![L2 Logistic Regression (100,000 × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 8.037 | 44.913 | 0.730 | 0.317 |
| Parakeet (par.value_and_grad) | 30.642 | 44.717 | 0.656 | 1.596 |
| Parakeet (closed-form grad) | 27.284 | 45.328 | 0.498 | 0.346 |
| PyTorch (CUDA autograd) | 37.499 | — | 0.098 | — |
| PyTorch (CUDA torch.compile) | 13.276 | — | 3.330 | — |
| JAX (CUDA jit + value_and_grad) | 8.323 | — | 1.023 | — |
| NumPy (vectorized GD) | — | 190.455 | — | 0.196 |
| Numba (parallel) | — | 37.175 | — | 1.065 |
| PyTorch (autograd GD) | — | 94.211 | — | 0.100 |
| PyTorch (torch.compile) | — | 63.336 | — | 1.520 |
| JAX (jit + value_and_grad) | — | 352.129 | — | 0.449 |
| scikit-learn (L-BFGS solver) | — | 96.228 | — | 0.096 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 323.504 | 381.936 | 705.439 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 326.555 | 290.414 | 616.970 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 283.089 | 179.412 | 462.502 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 270.242 | 0.000 | 270.242 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 1,546.065 | 0.000 | 1,546.065 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 295.841 | 0.000 | 295.841 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.788 | 7.050 | 0.379 | 0.931 |
| Parakeet (comprehension) | 4.021 | 7.936 | 0.365 | 0.177 |
| JAX (sorted segment sum) | 7.922 | — | 0.213 | — |
| CuPy (CSR SpMV) | 6.611 | — | 9.724 | — |
| PyTorch (CUDA sparse CSR mm) | 3.254 | — | 0.011 | — |
| Parakeet (loop, 1T) | Not run on this backend | 7.082 | — | 0.200 |
| SciPy (scipy.sparse CSR) | — | 53.199 | — | 0.058 |
| Numba (parallel) | — | 6.667 | — | 1.219 |
| PyTorch (sparse CSR mm) | — | 11.692 | — | 0.139 |
| JAX (jit segment_sum) | — | 84.126 | — | 0.146 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 262.889 | 103.773 | 366.662 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 257.245 | 95.526 | 352.771 | 1 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 810.998 | 0.000 | 810.998 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 167.806 | 0.000 | 167.806 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 190.905 | 0.000 | 190.905 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.642 | 2.213 | 0.493 | 0.480 |
| JAX (batched anti-diagonals) | 4.701 | 61.614 | 0.136 | 0.136 |
| PyTorch (CUDA anti-diagonals) | 78.040 | — | 0.105 | — |
| PyTorch (CUDA torch.compile) | 9.966 | — | 1.801 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.435 | — | 0.226 |
| Numba (parallel) | — | 1.748 | — | 0.708 |
| NumPy (anti-diagonal batched) | — | 519.948 | — | 0.523 |
| PyTorch (anti-diagonal batched) | — | 124.692 | — | 0.124 |
| PyTorch (torch.compile) | — | 13.587 | — | 2.446 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 283.872 | 203.731 | 487.603 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 476.406 | 0.000 | 476.406 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 171.513 | 0.000 | 171.513 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.185 | 0.640 | 0.562 | 0.253 |
| JAX (jit + lax.scan) | 3.723 | 26.201 | 0.346 | 0.110 |
| PyTorch (CUDA batched vectorized) | 15.191 | — | 0.016 | — |
| PyTorch (CUDA torch.compile) | 16.396 | — | 1.330 | — |
| NumPy (batched vectorized) | — | 466.050 | — | 0.484 |
| Numba (parallel) | — | 1.544 | — | 1.062 |
| PyTorch (batched vectorized) | — | 38.182 | — | 0.037 |
| PyTorch (torch.compile) | — | 22.553 | — | 0.817 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 301.055 | 254.287 | 555.342 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 250.018 | 0.000 | 250.018 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20,000,000 float64)

![Black-Scholes Option Pricing (20,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.938 | 57.301 | 1.969 | 1.499 |
| Parakeet (comprehension) | 0.935 | 44.201 | 0.232 | 0.174 |
| Parakeet (par.map) | 0.938 | 42.310 | 0.235 | 0.161 |
| PyTorch (eager) | 7.527 | 576.658 | 0.081 | 0.631 |
| PyTorch (torch.compile) | 1.004 | 22.962 | 3.626 | 2.162 |
| JAX (jit) | 1.129 | 46.837 | 0.224 | 0.119 |
| Parakeet (loop, 1T) | Not run on this backend | 42.597 | — | 0.161 |
| NumPy (broadcast) | — | 1,764.187 | — | 1.774 |
| Numba (parallel) | — | 51.992 | — | 0.827 |
| Numba (1T) | — | 908.854 | — | 1.102 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 1,853.147 | 103.059 | 1,956.206 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 131.555 | 95.763 | 227.318 | 0 | 0 |
    | Parakeet (par.map) | A100 | 134.261 | 96.811 | 231.071 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,324.299 | 0.000 | 1,324.299 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 123.241 | 0.000 | 123.241 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 125.923 | 0.000 | 125.923 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 125.058 | 0.000 | 125.058 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 1.259 | 54.170 | 0.218 | 0.056 |
| Parakeet (comprehension) | 1.392 | 54.226 | 0.271 | 0.176 |
| PyTorch (eager) | 345.186 | 14,625.360 | 0.378 | 14.277 |
| PyTorch (torch.compile) | 58.996 | 3,715.259 | 0.741 | 4.469 |
| JAX (jit) | 61.839 | 1,600.995 | 0.160 | 1.626 |
| Parakeet (loop, 1T) | Not run on this backend | 1,709.363 | — | 1.823 |
| NumPy (vectorized) | — | 28,974.736 | — | 29.073 |
| Numba (parallel) | — | 126.641 | — | 0.831 |
| Numba (1T) | — | 1,656.490 | — | 1.819 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 127.740 | 85.655 | 213.395 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 182.211 | 83.011 | 265.222 | 0 | 0 |
    | Parakeet (par.allpairs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 119.953 | 0.000 | 119.953 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 95.325 | 0.000 | 95.325 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.370 | 2.375 | 0.379 | 0.003 |
| Parakeet (NumPy) | 0.382 | 5.950 | 0.378 | 0.164 |
| Parakeet (comprehension) | 0.429 | 5.564 | 0.400 | 0.176 |
| PyTorch (eager) | 16.938 | 2,182.466 | 0.031 | 2.273 |
| PyTorch (torch.compile) | 1.901 | 70.981 | 7.314 | 3.772 |
| JAX (jit) | 2.090 | 4,005.197 | 0.222 | 4.066 |
| Parakeet (loop, 1T) | Not run on this backend | 175.365 | — | 0.386 |
| NumPy (broadcast) | — | 7,486.967 | — | 7.494 |
| Numba (parallel) | — | 16.241 | — | 0.423 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 158.552 | 215.569 | 374.122 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 162.268 | 210.623 | 372.891 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 201.760 | 193.235 | 394.995 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 156.288 | 0.000 | 156.288 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 168.323 | 0.000 | 168.323 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 208.122 | 0.000 | 208.122 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.956 | 7.043 | 0.398 | 0.234 |
| Parakeet (par.parfor) | 2.122 | 6.993 | 0.351 | 0.223 |
| Parakeet (comprehension) | 2.170 | 7.074 | 0.358 | 0.225 |
| PyTorch (eager) | 8.283 | 252.668 | 0.009 | 0.253 |
| PyTorch (torch.compile) | 1.641 | 5.063 | 0.710 | 0.745 |
| JAX (jit) | 8.711 | 317.446 | 0.100 | 0.358 |
| Parakeet (loop, 1T) | Not run on this backend | 60.879 | — | 0.268 |
| NumPy (slicing) | — | 461.045 | — | 0.503 |
| Numba (parallel) | — | 5.162 | — | 0.421 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 198.717 | 192.759 | 391.476 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 192.624 | 152.562 | 345.187 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 195.398 | 156.446 | 351.844 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 224.201 | 0.000 | 224.201 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 207.592 | 0.000 | 207.592 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 215.874 | 0.000 | 215.874 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 202.106 | 0.000 | 202.106 | 0 | 0 |

### Exponential Moving Average Scan (40,000,000 float32)

![Exponential Moving Average Scan (40,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.173 | 16.045 | 0.340 | 0.008 |
| Parakeet (SciPy lfilter) | 63.902 | 17.125 | 0.426 | 0.150 |
| PyTorch (parallel scan) | 2.106 | 45.457 | 0.081 | 0.037 |
| PyTorch (torch.compile) | 1.828 | 20.124 | 1.856 | 1.472 |
| JAX (associative_scan) | 3.785 | 87.303 | 1.792 | 0.612 |
| Parakeet (1T) | Not run on this backend | 168.253 | — | 0.280 |
| SciPy (lfilter) | — | 220.172 | — | 0.221 |
| Numba (1T) | — | 151.691 | — | 0.268 |
| Numba (parallel) | — | 103.424 | — | 0.993 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 135.173 | 199.115 | 334.288 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 146.506 | 199.879 | 346.385 | 0 | 0 |
    | Parakeet (par.scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 140.494 | 0.000 | 140.494 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 114.194 | 0.000 | 114.194 | 0 | 0 |

### K-Means Lloyd Step (1,000,000 × 32, K = 64)

![K-Means Lloyd Step (1,000,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 2.924 | 31.032 | 0.737 | 0.291 |
| Parakeet (comprehension) | 2.932 | 33.390 | 0.851 | 0.287 |
| PyTorch (cdist + scatter) | 4.931 | 174.520 | 0.028 | 0.152 |
| PyTorch (torch.compile) | 2.060 | 169.002 | 1.974 | 1.705 |
| JAX (jit) | 4.956 | 45.481 | 0.589 | 0.094 |
| Parakeet (loop, 1T) | Not run on this backend | 417.418 | — | 0.627 |
| NumPy (matmul + add.at) | — | 677.583 | — | 0.683 |
| Numba (parallel) | — | 50.853 | — | 2.275 |
| scikit-learn (KMeans, 1 iter) | — | 155.473 | — | 0.173 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 404.466 | 322.468 | 726.934 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 395.329 | 446.073 | 841.402 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 260.040 | 0.000 | 260.040 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 254.169 | 0.000 | 254.169 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 201.091 | 0.000 | 201.091 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.55.13/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 9.755 | 0.465 | 0.534 | 0.284 |
| Parakeet (Biotite sequences to score) | 14.106 | 2.368 | 0.676 | 0.398 |
| CuPy RawKernel (Gotoh affine DP) | 6.409 | — | 0.112 | — |
| Parakeet (traceback, multicore) | Not run on this backend | 0.927 | — | 0.736 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.849 | — | 0.586 |
| Biopython (C PairwiseAligner) | — | 13.179 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.410 | — | 0.023 |
| parasail (C SIMD) | — | 9.938 | — | 0.010 |
| Numba (parallel) | — | 0.333 | — | 1.184 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 336.530 | 182.992 | 519.522 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 462.170 | 193.222 | 655.392 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 281.647 | 0.000 | 281.647 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 733.027 | 0.000 | 733.027 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 566.631 | 0.000 | 566.631 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 393.185 | 0.000 | 393.185 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.578 | 0.286 | 0.600 | 0.878 |
| Parakeet (list[str] to result) | 2.279 | 0.771 | 0.556 | 0.216 |
| Parakeet (pandas Arrow strings to result) | 2.355 | 0.736 | 0.331 | 0.214 |
| CuPy RawKernel (Myers 64-bit) | 0.262 | — | 0.163 | — |
| Parakeet (Myers, 1T) | Not run on this backend | 4.639 | — | 0.181 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.742 | — | 0.171 |
| edlib (C++ Myers) | — | 6.219 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.786 | — | 0.005 |
| Numba (parallel) | — | 0.140 | — | 1.633 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 391.112 | 195.865 | 586.977 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 336.459 | 210.782 | 547.241 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 320.456 | 1.290 | 321.746 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 768.572 | 0.000 | 768.572 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 175.347 | 0.000 | 175.347 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 167.024 | 0.000 | 167.024 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 213.519 | 0.000 | 213.519 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 211.266 | 0.000 | 211.266 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.226 | 1.825 | 0.977 | 0.950 |
| PyTorch (float32) | 0.891 | 8.069 | 0.140 | 0.009 |
| PyTorch (torch.compile float32) | 0.824 | 3.051 | 3.123 | 2.125 |
| JAX (jit float32) | 0.407 | 11.558 | 1.569 | 0.076 |
| Parakeet (tiled, 1T) | Not run on this backend | 13.174 | — | 0.343 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.095 | — | 0.145 |
| RDKit (C++ BulkTanimoto) | — | 289.175 | — | 0.291 |
| Numba (parallel) | — | 5.981 | — | 0.697 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 409.519 | 561.001 | 970.521 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 946.463 | 0.000 | 946.463 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 328.289 | 0.000 | 328.289 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 119.945 | 0.000 | 119.945 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.621 | 0.453 | 3.107 | 1.355 |
| Parakeet (comprehension) | 0.661 | 0.434 | 3.208 | 1.280 |
| Parakeet (Biotite atoms to result) | 2.346 | 1.171 | 3.016 | 1.332 |
| PyTorch (batched SVD) | 2.447 | 7.682 | 0.895 | 0.010 |
| JAX (jit batched SVD) | 1.438 | 3.792 | 0.883 | 0.134 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.791 | — | 2.316 |
| NumPy (batched SVD) | — | 26.947 | — | 0.028 |
| Biotite (batched f32) | — | 25.211 | — | 0.025 |
| Numba (parallel) | — | 0.301 | — | 3.452 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 794.670 | 2,297.109 | 3,091.779 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 805.893 | 2,387.221 | 3,193.114 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 862.628 | 2,131.169 | 2,993.797 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 1,352.654 | 0.000 | 1,352.654 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 1,278.131 | 0.000 | 1,278.131 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 2,301.024 | 0.000 | 2,301.024 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,326.565 | 0.000 | 1,326.565 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.458 | 4.500 | 0.393 | 0.192 |
| PyTorch (scatter_add) | 0.289 | 20.515 | 0.006 | 0.018 |
| JAX (jit scatter) | 0.432 | 29.712 | 0.073 | 0.069 |
| Parakeet (scatter, 1T) | Not run on this backend | 41.248 | — | 0.178 |
| Parakeet (naive loop, 1T) | Not run on this backend | 26.265 | — | 0.160 |
| NumPy (6× bincount) | — | 50.695 | — | 0.056 |
| Numba (1T) | — | 20.793 | — | 0.233 |
| Numba (parallel) | — | 13.609 | — | 1.821 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 190.768 | 196.669 | 387.437 | 0 | 0 |
    | Parakeet (scatter_add) | 32-core CPU | 183.167 | 0.000 | 183.167 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 134.281 | 0.000 | 134.281 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 130.998 | 0.000 | 130.998 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.155 | 0.632 | 0.461 | 0.277 |
| Parakeet (par.parfor) | 0.143 | 0.475 | 0.334 | 0.213 |
| Parakeet (NumPy) | 0.318 | 1.011 | 1.492 | 0.686 |
| Parakeet (Biotite atoms to result) | 2.756 | 2.206 | 1.659 | 1.427 |
| PyTorch (vectorized) | 0.516 | 267.009 | 0.007 | 0.231 |
| PyTorch (torch.compile) | 0.130 | 17.988 | 1.911 | 1.665 |
| JAX (jit) | 0.238 | 2.636 | 0.415 | 0.097 |
| Parakeet (loop, 1T) | Not run on this backend | 11.190 | — | 0.209 |
| NumPy (broadcast) | — | 40.710 | — | 0.048 |
| Biotite (dihedral) | — | 41.740 | — | 0.042 |
| Numba (parallel) | — | 0.385 | — | 0.813 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 296.502 | 157.554 | 454.056 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 203.197 | 123.737 | 326.934 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,095.288 | 383.324 | 1,478.612 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,122.740 | 517.883 | 1,640.624 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 210.917 | 0.000 | 210.917 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 274.500 | 0.000 | 274.500 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 683.242 | 0.000 | 683.242 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 196.056 | 0.000 | 196.056 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 1,421.806 | 0.000 | 1,421.806 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.008 | 1.010 | 0.484 | 0.129 |
| Parakeet (filter_pairs) | 1.923 | 2.135 | 0.486 | 0.126 |
| Parakeet (Biotite atoms to result) | 4.186 | 2.203 | 0.407 | 0.160 |
| PyTorch (cdist + nonzero) | 1.110 | 99.277 | 0.044 | 0.090 |
| JAX (jit pairwise + nonzero) | 6.779 | 232.654 | 1.268 | 0.590 |
| Parakeet (cell list, multicore) | Not run on this backend | 0.683 | — | 0.347 |
| Parakeet (loop, 1T) | Not run on this backend | 18.435 | — | 0.210 |
| SciPy (cKDTree.query_pairs) | — | 5.386 | — | 0.006 |
| Biotite (CellList) | — | 6.838 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 4.120 | — | 1.035 |
| SciPy (cdist full matrix) | — | 108.151 | — | 0.110 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 207.950 | 270.628 | 478.578 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 227.571 | 252.230 | 479.801 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 236.157 | 160.920 | 397.077 | 2 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 344.687 | 0.000 | 344.687 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 126.989 | 0.000 | 126.989 | 0 | 0 |
    | Parakeet (filter_pairs) | 32-core CPU | 122.734 | 0.000 | 122.734 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 190.074 | 0.000 | 190.074 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 154.143 | 0.000 | 154.143 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 12.853 | 5.094 | 0.547 | 0.166 |
| Parakeet (FASTQ text pairs to result) | 20.674 | 9.377 | 0.432 | 0.176 |
| CuPy RawKernel (rolling 21-mer) | 0.688 | — | 1.223 | — |
| Parakeet (read comprehension, multicore) | Not run on this backend | 6.487 | — | 0.198 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 58.409 | — | 0.300 |
| Numba (parallel rolling) | — | 91.317 | — | 2.860 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 256.637 | 268.734 | 525.371 | 1 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 266.941 | 135.317 | 402.258 | 5 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 157.664 | 0.000 | 157.664 | 0 | 0 |
    | Parakeet (read comprehension, multicore) | 32-core CPU | 187.598 | 0.000 | 187.598 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 234.241 | 0.000 | 234.241 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 162.796 | 0.000 | 162.796 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.436 | 0.586 | 0.942 | 0.493 |
| Parakeet (list[str] to result) | 8.299 | 1.706 | 0.294 | 0.218 |
| CuPy RawKernel (unitig scoring) | 3.300 | — | 0.225 | — |
| Parakeet (packed, 1T) | Not run on this backend | 10.835 | — | 0.420 |
| Numba (same unitig scoring, parallel) | — | 0.576 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 580.723 | 340.600 | 921.323 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 157.325 | 122.301 | 279.626 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 488.435 | 0.000 | 488.435 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 404.901 | 0.000 | 404.901 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 214.214 | 0.000 | 214.214 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 11.027 | 5.840 | 1.068 | 0.417 |
| Parakeet (list[str] to abundance) | 30.105 | 19.256 | 0.937 | 0.485 |
| CuPy RawKernel (rolling EC + EM) | 4.861 | — | 1.153 | — |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 67.629 | — | 0.447 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 76.021 | — | 0.494 |
| Numba (parallel EC + EM) | — | 9.924 | — | 4.467 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 750.699 | 288.338 | 1,039.037 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 724.398 | 159.369 | 883.767 | 11 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 407.736 | 0.000 | 407.736 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 376.465 | 0.000 | 376.465 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 411.615 | 0.000 | 411.615 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 459.188 | 0.000 | 459.188 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.875 | 1.621 | 2.894 | 0.894 |
| CuPy RawKernel (partition + assemble + translate) | 9.162 | — | 0.424 | — |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.463 | — | 1.857 |
| Parakeet (1T) | Not run on this backend | 22.227 | — | 0.025 |
| Numba (parallel, 32T) | — | 42.001 | — | 9.640 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,873.909 | — | 1.887 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,991.696 | 517.030 | 2,508.726 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,743.498 | 0.000 | 1,743.498 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 887.671 | 0.000 | 887.671 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion and host-to-device transfer at the JIT boundary. The prepacked `parakeet.pandas`, `@par.record`, and `Alphabet` variants start with converted arrays pre-staged on the selected device via `par.to_device`, matching the GPU-resident cuDF, PyTorch, and JAX comparators. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 768,000-row Series from a 512,000-row Series. The reference checks all 256,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)

![Filter + GroupBy 4-Agg (5,000,000 rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 0.717 | 2.426 | 0.760 | 0.842 |
| Parakeet (pandas, dense keys) | 0.772 | 3.082 | 0.571 | 0.375 |
| Parakeet (SeriesGroupBy .agg) | 0.780 | 3.105 | 0.259 | 0.263 |
| Parakeet (pandas, dynamic keys) | 2.628 | 5.293 | 0.986 | 0.450 |
| Parakeet (direct pd.DataFrame) | 21.503 | 6.258 | 0.456 | 0.259 |
| cuDF (GPU) | 9.766 | — | 0.120 | — |
| pandas (eager) | — | 145.742 | — | 0.149 |
| Polars | — | 19.299 | — | 0.042 |
| DuckDB | — | 7.734 | — | 0.011 |
| Numba (parallel) | — | 18.990 | — | 1.887 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 417.708 | 327.004 | 744.713 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 249.853 | 313.637 | 563.489 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 249.633 | 1.482 | 251.115 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 566.782 | 402.060 | 968.842 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 416.549 | 4.206 | 420.756 | 24 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 733.108 | 0.000 | 733.108 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 368.658 | 0.000 | 368.658 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 256.904 | 0.000 | 256.904 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 439.748 | 0.000 | 439.748 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 249.428 | 0.000 | 249.428 | 0 | 0 |

### Multi-Key GroupBy (5,000,000 rows, 512 groups)

![Multi-Key GroupBy (5,000,000 rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.702 | 7.921 | 2.253 | 1.546 |
| Parakeet (direct pd.DataFrame) | 30.235 | 9.229 | 1.947 | 0.844 |
| cuDF (GPU) | 7.835 | — | 0.016 | — |
| pandas (eager) | — | 199.677 | — | 0.207 |
| Polars | — | 22.234 | — | 0.029 |
| DuckDB | — | 6.419 | — | 0.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,894.059 | 330.304 | 2,224.363 | 12 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,885.770 | 5.694 | 1,891.464 | 34 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,527.749 | 0.000 | 1,527.749 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 829.068 | 0.000 | 829.068 | 0 | 0 |

### Left Join + Sort + Top-50 (2,000,000 rows, string col)

![Left Join + Sort + Top-50 (2,000,000 rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.305 | 5.170 | 0.776 | 0.312 |
| Parakeet (direct pd.DataFrame) | 20.111 | 8.346 | 0.556 | 0.297 |
| cuDF (GPU) | 17.761 | — | 0.053 | — |
| pandas (eager) | — | 60.002 | — | 0.068 |
| Polars | — | 21.058 | — | 0.045 |
| DuckDB | — | 6.312 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 497.888 | 233.549 | 731.437 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 500.340 | 3.326 | 503.666 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 297.052 | 0.000 | 297.052 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 280.133 | 0.000 | 280.133 | 0 | 0 |

### merge_asof Backward Join (2,000,000 × 2,000,000)

![merge_asof Backward Join (2,000,000 × 2,000,000)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.526 | 11.314 | 0.262 | 0.174 |
| Parakeet (direct pd.DataFrame) | 22.265 | 10.302 | 0.215 | 0.173 |
| pandas (eager) | — | 40.243 | — | 0.047 |
| Polars | — | 19.977 | — | 0.029 |
| DuckDB | — | 33.609 | — | 0.052 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 167.682 | 88.048 | 255.729 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 167.245 | 0.436 | 167.681 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 161.006 | 0.000 | 161.006 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 160.481 | 0.000 | 160.481 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5,000,000 rows)

![Time-Series Rolling + EWM + Returns (5,000,000 rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.844 | 3.649 | 0.606 | 0.327 |
| Parakeet (direct pd.Series) | 34.859 | 3.793 | 0.436 | 0.319 |
| cuDF (GPU) | 9.836 | — | 0.076 | — |
| pandas (eager) | — | 203.038 | — | 0.202 |
| Polars | — | 101.203 | — | 0.137 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 324.234 | 273.163 | 597.397 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 323.916 | 2.608 | 326.524 | 7 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 317.094 | 0.000 | 317.094 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 309.895 | 0.000 | 309.895 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5,000,000 rows)

![EWM(span=19) Mean/Std + Expanding (5,000,000 rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.032 | 11.257 | 0.693 | 0.330 |
| Parakeet (direct pd.Series) | 43.286 | 11.453 | 0.400 | 0.316 |
| cuDF (GPU) | 18.346 | — | 4.423 | — |
| pandas (eager) | — | 338.170 | — | 0.334 |
| Polars | — | 67.640 | — | 0.078 |
| Numba (1T) | — | 78.055 | — | 0.262 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 246.902 | 432.211 | 679.113 | 1 | 0 |
    | Parakeet (direct pd.Series) | A100 | 253.279 | 2.820 | 256.099 | 6 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 307.518 | 0.000 | 307.518 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 298.323 | 0.000 | 298.323 | 0 | 0 |

### String .str Pipeline (1,000,000 rows, 4 ops)

![String .str Pipeline (1,000,000 rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.417 | 1.450 | 0.302 | 0.122 |
| Parakeet (direct pd.Series Arrow) | 10.570 | 1.847 | 0.204 | 0.128 |
| cuDF (GPU) | 2.390 | — | 0.008 | — |
| pandas (eager, object str) | — | 90.173 | — | 0.092 |
| pandas (eager, pyarrow str) | — | 90.441 | — | 0.101 |
| Polars | — | 102.850 | — | 0.112 |
| PyArrow (compute) | — | 84.013 | — | 0.086 |
| DuckDB | — | 79.583 | — | 0.081 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 181.726 | 114.536 | 296.263 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 186.219 | 0.545 | 186.763 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 118.041 | 0.000 | 118.041 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 123.783 | 0.000 | 123.783 | 0 | 0 |

### Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)

![Clean + Clip + Between + Rank (2,000,000 rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 39.561 | 27.598 | 0.688 | 0.234 |
| Parakeet (direct pd.Series Float64) | 56.124 | 30.649 | 0.413 | 0.234 |
| cuDF (GPU) | 9.037 | — | 0.020 | — |
| pandas (eager) | — | 298.294 | — | 0.305 |
| Polars | — | 62.290 | — | 0.084 |
| DuckDB | — | 111.121 | — | 0.151 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 316.407 | 308.193 | 624.600 | 3 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 311.947 | 2.259 | 314.206 | 12 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 198.336 | 0.000 | 198.336 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 192.950 | 0.000 | 192.950 | 0 | 0 |

### cut Binning + GroupBy (5,000,000 rows, 10 bins)

![cut Binning + GroupBy (5,000,000 rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.599 | 7.481 | 0.395 | 0.180 |
| Parakeet (direct pd.DataFrame) | 18.284 | 8.173 | 0.261 | 0.176 |
| cuDF (GPU) | 12.136 | — | 0.606 | — |
| pandas (eager) | — | 221.344 | — | 0.224 |
| Polars | — | 269.635 | — | 0.282 |
| DuckDB | — | 9.303 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 233.337 | 155.609 | 388.947 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 234.535 | 0.695 | 235.230 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 169.480 | 0.000 | 169.480 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 165.067 | 0.000 | 165.067 | 0 | 0 |

### @par.record Portfolio Class (5,000,000 positions)

![@par.record Portfolio Class (5,000,000 positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.218 | 0.671 | 0.216 | 0.139 |
| PyTorch (eager) | 0.756 | 28.137 | 0.047 | 0.061 |
| PyTorch (torch.compile) | 0.140 | 0.552 | 3.473 | 1.990 |
| JAX (jit) | 0.251 | 1.670 | 0.273 | 0.037 |
| Python class + NumPy (eager) | — | 80.108 | — | 0.079 |
| Numba (parallel) | — | 6.018 | — | 0.381 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 118.436 | 93.859 | 212.295 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 135.769 | 0.000 | 135.769 | 0 | 0 |

### Idiomatic GC-Content (50,000,000 DNA bases)

![Idiomatic GC-Content (50,000,000 DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.380 | 2.072 | 0.193 | 0.106 |
| Parakeet (Alphabet LUT) | 0.412 | 1.094 | 0.187 | 0.141 |
| Parakeet (loop) | 0.193 | 0.456 | 0.202 | 0.150 |
| PyTorch (eager) | 0.992 | 43.460 | 0.059 | 0.044 |
| PyTorch (torch.compile) | 0.186 | 9.112 | 0.434 | 0.731 |
| JAX (jit) | 0.177 | 46.379 | 0.181 | 0.061 |
| NumPy (broadcast) | — | 54.844 | — | 0.055 |
| Numba (parallel) | — | 0.183 | — | 0.662 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 109.077 | 80.651 | 189.727 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 108.180 | 75.489 | 183.668 | 0 | 0 |
    | Parakeet (loop) | A100 | 111.032 | 87.664 | 198.696 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 103.235 | 0.000 | 103.235 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 139.170 | 0.000 | 139.170 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 148.052 | 0.000 | 148.052 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.214 | 3.349 | 2.159 | 0.820 |
| Parakeet (native pandas inputs) | 6.367 | 3.572 | 0.009 | 0.004 |
| cuDF (GPU) | 22.346 | — | 0.026 | — |
| pandas (eager) | — | 3.052 | — | 0.004 |
| Polars | — | 6.556 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,828.290 | 296.758 | 2,125.047 | 15 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 813.357 | 0.000 | 813.357 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (512,000 and 768,000 rows)

![Outer alignment of default ranges (512,000 and 768,000 rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.146 | 0.364 | 0.278 | 0.158 |
| Parakeet (native pandas inputs) | 9.133 | 0.610 | 0.011 | 0.001 |
| cuDF (GPU) | 26.342 | — | 0.027 | — |
| pandas (eager) | — | 8.618 | — | 0.012 |
| Polars | — | 1.314 | — | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 210.827 | 53.504 | 264.331 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 155.420 | 0.000 | 155.420 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5,000,000 rows)

![Static query and column arithmetic (5,000,000 rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.414 | 2.093 | 0.339 | 0.111 |
| Parakeet (native pandas input) | 22.693 | 2.679 | 0.033 | 0.003 |
| cuDF (GPU) | 4.112 | — | 0.006 | — |
| pandas (eager) | — | 59.943 | — | 0.091 |
| Polars | — | 3.105 | — | 0.004 |
| DuckDB | — | 10.766 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 169.487 | 163.028 | 332.516 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 106.096 | 0.000 | 106.096 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (5,000,000 rows)

![Dictionary-encoded indicator columns (5,000,000 rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.601 | 0.402 | 0.752 | 0.344 |
| Parakeet (native categorical input) | 5.354 | 0.650 | 0.021 | 0.001 |
| cuDF (GPU) | 5.864 | — | 0.010 | — |
| pandas (eager) | — | 32.771 | — | 0.038 |
| Polars | — | 0.737 | — | 0.002 |
| DuckDB | — | 18.527 | — | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 603.197 | 127.609 | 730.806 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 340.637 | 0.000 | 340.637 | 0 | 0 |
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
| Parakeet (NumPy broadcast) | 0.272 | 0.932 |
| Parakeet (comprehension) | 0.185 | 0.294 |
| Parakeet (par.* combinators) | 0.180 | 0.299 |
| Parakeet (par.map) | 0.197 | 0.292 |
| Parakeet (for loop) | 0.193 | 0.300 |
| Numba (parallel) | 0.083 | 0.712 |
| Faiss (IndexFlatL2) | 0.051 | 0.001 |
| SciPy (cKDTree) | 2.173 | 0.003 |
| scikit-learn (brute) | 3.218 | 0.011 |
| PyKeOps | 0.082 | 5.312 |
| NumPy | 7.202 | 0.009 |
| PyTorch (cdist) | 72.308 | 0.056 |
| torch.compile | 14.994 | 3.003 |
| PyTorch (blocked GEMM) | 63.764 | 0.066 |
| torch.compile (blocked GEMM) | 0.118 | 0.108 |
| JAX jit (blocked GEMM) | 0.299 | 0.075 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 828.105 | 0.000 | 828.105 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 292.597 | 0.000 | 292.597 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 297.187 | 0.000 | 297.187 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 290.288 | 0.000 | 290.288 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 298.131 | 0.000 | 298.131 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.946 | 1.596 |
| Parakeet (par.nn helpers) | 0.959 | 0.131 |
| Parakeet (comprehension) | 0.962 | 0.280 |
| Parakeet (par.* combinators) | 0.962 | 0.129 |
| Parakeet (for loop) | 0.583 | 0.209 |
| Numba (parallel) | 6.009 | 1.131 |
| PyKeOps | 6.671 | 5.341 |
| SciPy (cdist) | 1.297 | 0.004 |
| NumPy | 7.897 | 0.008 |
| PyTorch (cdist) | 83.994 | 0.095 |
| torch.compile | 0.118 | 0.974 |
| PyTorch (blocked GEMM) | 79.976 | 0.075 |
| torch.compile (blocked GEMM) | 0.149 | 0.147 |
| JAX jit (blocked GEMM) | 0.571 | 0.053 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 1,592.884 | 0.000 | 1,592.884 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 128.224 | 0.000 | 128.224 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 277.420 | 0.000 | 277.420 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 127.066 | 0.000 | 127.066 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 206.344 | 0.000 | 206.344 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.915 | 0.033 |
| Parakeet (comprehension) | 0.860 | 0.001 |
| Parakeet (par.* combinators) | 0.865 | 0.001 |
| Parakeet (par.map) | 0.859 | 0.002 |
| Parakeet (for loop) | 0.854 | 0.001 |
| Numba (parallel) | 3.440 | 0.003 |
| Faiss (IndexFlatL2) | 0.654 | 0.007 |
| SciPy (cKDTree) | 9.042 | 0.011 |
| scikit-learn (brute) | 122.896 | 0.108 |
| PyKeOps | 2.339 | 5.303 |
| NumPy | 301.518 | 0.308 |
| PyTorch (cdist) | 88.988 | 0.069 |
| torch.compile | 0.639 | 0.835 |
| PyTorch (blocked GEMM) | 312.957 | 0.304 |
| torch.compile (blocked GEMM) | 119.995 | 0.941 |
| JAX jit (blocked GEMM) | 2.957 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.458 | 0.000 | 30.458 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.169 | 0.004 |
| Parakeet (par.nn helpers) | 3.143 | 0.004 |
| Parakeet (comprehension) | 3.133 | 0.004 |
| Parakeet (par.* combinators) | 3.128 | 0.004 |
| Parakeet (for loop) | 3.339 | 0.004 |
| Numba (parallel) | 4.832 | 0.010 |
| PyKeOps | 4.594 | 5.322 |
| SciPy (cdist) | 71.797 | 0.073 |
| NumPy | 324.321 | 0.323 |
| PyTorch (cdist) | 108.340 | 0.130 |
| torch.compile | 14.557 | 1.002 |
| PyTorch (blocked GEMM) | 350.989 | 0.289 |
| torch.compile (blocked GEMM) | 143.983 | 1.098 |
| JAX jit (blocked GEMM) | 4.179 | 0.067 |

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
| Parakeet (NumPy broadcast) | 0.799 | 0.268 |
| Parakeet (par.nn helpers) | 1.196 | 0.423 |
| Parakeet (par.* combinators) | 0.725 | 0.296 |
| Numba (parallel) | 5.996 | 0.927 |
| NumPy | 6.010 | 0.030 |
| PyTorch SDPA | 187.433 | 0.339 |
| torch.compile | 163.728 | 0.325 |
| JAX jit (causal SDPA) | 1.095 | 0.067 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 265.151 | 0.000 | 265.151 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 420.760 | 0.000 | 420.760 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 293.143 | 0.000 | 293.143 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.586 | 0.278 |
| Parakeet (par.nn helpers) | 1.870 | 0.280 |
| Parakeet (par.* combinators) | 1.742 | 0.216 |
| Numba (parallel) | 26.105 | 0.577 |
| NumPy | 2.440 | 0.010 |
| PyTorch (cross_entropy) | 11.997 | 0.022 |
| torch.compile | 0.188 | 1.027 |
| JAX jit (blocked logsumexp) | 1.826 | 0.073 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 275.116 | 0.000 | 275.116 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 277.007 | 0.000 | 277.007 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 213.390 | 0.000 | 213.390 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.182 | 0.195 |
| Parakeet (comprehension) | 0.184 | 0.185 |
| Parakeet (NumPy broadcast) | 0.176 | 0.188 |
| Parakeet (for loop) | 0.167 | 0.183 |
| Numba (parallel) | 0.130 | 1.267 |
| Numba (serial) | 0.277 | 0.290 |
| NumPy | 0.733 | 0.001 |
| PyTorch (scatter_add) | 0.632 | 0.001 |
| torch.compile | 0.628 | 0.856 |
| JAX jit (segment sum) | 0.426 | 0.054 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 192.881 | 0.000 | 192.881 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 182.969 | 0.000 | 182.969 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 185.963 | 0.000 | 185.963 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 181.631 | 0.000 | 181.631 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.55.13 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`28b666511754`](https://github.com/iskandr/parakeet/commit/28b6665117541276f1d5d1fd49b0a97ed9b6a948).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.55.13/benchmarks)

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
| Parakeet (planned) | 0.165 | 0.490 | 1.342 | 1.399 |
| Parakeet (source order) | 0.166 | 0.494 | 0.225 | 0.110 |
| JAX jit (factored) | 0.216 | 1.505 | 0.296 | 0.127 |
| PyTorch (factored) | 0.102 | 0.205 | 0.069 | 0.002 |
| PyTorch (torch.compile) | 0.108 | 0.220 | 3.038 | 2.245 |
| Numba (factored) | — | 11.989 | — | 1.015 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,014.759 | 313.200 | 1,327.959 | 0 | 0 |
    | Parakeet (source order) | A100 | 218.368 | 0.586 | 218.954 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,287.355 | 0.000 | 1,287.355 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 107.538 | 0.000 | 107.538 | 0 | 0 |

### Boolean reachability (1,024 × 512 × 768)

![Boolean reachability (1,024 × 512 × 768)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.109 | 0.090 | 0.531 | 0.657 |
| Parakeet (source order) | 3.447 | 0.190 | 0.427 | 0.116 |
| JAX jit (factored) | 0.124 | 0.194 | 0.151 | 0.039 |
| PyTorch (factored) | 0.069 | 0.089 | 0.028 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.100 | 0.543 | 0.854 |
| Numba (parallel) | — | 0.038 | — | 0.612 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 183.359 | 343.055 | 526.414 | 0 | 0 |
    | Parakeet (source order) | A100 | 153.523 | 266.616 | 420.139 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 654.730 | 0.000 | 654.730 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 114.022 | 0.000 | 114.022 | 0 | 0 |

### Minimum bottleneck cost (1,024 × 512 × 768)

![Minimum bottleneck cost (1,024 × 512 × 768)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.111 | 0.253 | 1.492 | 1.581 |
| Parakeet (source order) | 5.715 | 2.105 | 0.478 | 0.136 |
| JAX jit (factored) | 0.105 | 0.673 | 0.142 | 0.040 |
| PyTorch (factored) | 0.066 | 0.103 | 0.036 | 0.001 |
| PyTorch (torch.compile) | 0.072 | 0.035 | 0.410 | 0.695 |
| Numba (parallel) | — | 0.027 | — | 0.823 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,140.692 | 345.537 | 1,486.229 | 0 | 0 |
    | Parakeet (source order) | A100 | 155.758 | 312.499 | 468.256 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,579.498 | 0.000 | 1,579.498 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 132.600 | 0.000 | 132.600 | 0 | 0 |

### Shared input projections (16,384 rows, widths 512 / 385 / 256)

![Shared input projections (16,384 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 1.567 | 5.939 | 0.326 | 0.352 |
| Parakeet (separate projections) | 1.568 | 6.009 | 0.221 | 0.119 |
| JAX jit (factored) | 1.776 | 23.823 | 6.846 | 0.082 |
| PyTorch (factored) | 1.512 | 12.050 | 0.004 | 0.008 |
| PyTorch (torch.compile) | 1.557 | 12.026 | 0.661 | 0.738 |
| Numba (factored) | — | 21.661 | — | 0.482 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 175.845 | 3.504 | 179.350 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 200.192 | 9.106 | 209.298 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 341.095 | 0.000 | 341.095 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 108.228 | 0.000 | 108.228 | 0 | 0 |

### Two projected moments (128 × 256 × 256)

![Two projected moments (128 × 256 × 256)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.157 | Not run on this backend | 0.282 | — |
| Parakeet (NVRTC) | 0.162 | Not run on this backend | 0.108 | — |
| JAX jit | 0.183 | 0.477 | 0.141 | 0.015 |
| PyTorch (eager) | 0.294 | 7.606 | 0.014 | 0.008 |
| PyTorch (torch.compile) | 0.107 | 0.523 | 0.559 | 0.777 |
| Parakeet (CPU) | Not run on this backend | 0.568 | — | 0.238 |
| Numba (parallel) | — | 6.338 | — | 0.614 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 134.998 | 143.922 | 278.920 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 14.997 | 89.901 | 104.898 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 235.879 | 0.000 | 235.879 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.996 | 18.014 | 1.424 | 1.023 |
| JAX jit (sorted segment reductions) | 1.254 | 33.338 | 0.398 | 0.265 |
| PyTorch (scatter_reduce + autograd) | 1.669 | 36.618 | 0.135 | 0.123 |
| Numba (parallel) | — | 7.378 | — | 1.519 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,044.467 | 364.051 | 1,408.518 | 0 | 0 |
    | Parakeet | 32-core CPU | 860.341 | 0.000 | 860.341 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.499 | 4.324 | 0.359 | 0.006 |
| JAX jit (rolling hyperplane JVP) | 4.347 | 55.494 | 0.149 | 0.161 |
| PyTorch (rolling hyperplane JVP) | 239.287 | 192.216 | 0.241 | 0.193 |
| Numba (parallel wavefront JVP) | — | 11.406 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 193.226 | 154.065 | 347.291 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.625 | 2.907 | 0.387 | 0.003 |
| JAX jit (rolling hyperplanes) | 5.660 | 16.848 | 0.169 | 0.128 |
| PyTorch (rolling hyperplanes) | 121.109 | 96.082 | 0.239 | 0.100 |
| Numba (parallel wavefront) | — | 6.173 | — | 1.042 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 172.817 | 197.869 | 370.687 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all 16 million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (16M rows)

![Dictionary equality from native host columns (16M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 7.035 | 0.256 | 1.169 | 0.795 |
| Parakeet (Arrow input) | 19.465 | 5.984 | 0.447 | 0.194 |
| cuDF (GPU Categorical) | 4.162 | — | 0.037 | — |
| pandas Categorical | — | 1.079 | — | 0.003 |
| PyArrow (compute) | — | 371.418 | — | 0.387 |
| Polars (Categorical) | — | 5.443 | — | 0.012 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,012.012 | 117.675 | 1,129.687 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 294.849 | 117.250 | 412.099 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 690.305 | 0.000 | 690.305 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 181.324 | 0.000 | 181.324 | 0 | 0 |

### Dictionary equality from resident integer codes (16M rows)

![Dictionary equality from resident integer codes (16M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.136 | 0.517 | 0.352 | 0.104 |
| JAX jit (static dictionary) | 0.158 | 0.450 | 0.079 | 0.044 |
| PyTorch (static dictionary) | 0.085 | 2.768 | 0.036 | 0.004 |
| PyTorch (torch.compile) | 0.079 | 5.127 | 2.960 | 2.103 |
| Numba (parallel) | — | 0.081 | — | 0.487 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 288.997 | 60.499 | 349.496 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 102.344 | 0.000 | 102.344 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (16,777,216 indices from 33M symbols)

![2-bit gather (16,777,216 indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.349 | 3.553 | 0.984 | 0.745 |
| JAX jit (packed gather) | 0.373 | 8.851 | 0.102 | 0.064 |
| PyTorch (packed gather) | 1.633 | 89.666 | 0.089 | 0.088 |
| PyTorch (torch.compile) | 0.280 | 8.993 | 3.183 | 2.015 |
| Numba (parallel) | — | 1.748 | — | 0.682 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 912.668 | 58.848 | 971.516 | 0 | 0 |
    | Parakeet | 32-core CPU | 634.912 | 0.000 | 634.912 | 0 | 0 |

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
| Parakeet | 0.317 | 3.004 | 0.337 | 0.276 |
| PyTorch matmul | 0.056 | 3,132.042 | 0.157 | 3.030 |
| torch.compile | 0.129 | 3,182.825 | 0.131 | 3.254 |
| JAX (jit) | 0.176 | 1.727 | 1.271 | 0.030 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 141.573 | 2.392 | 143.965 | 0 | 0 |
    | Parakeet | 32-core CPU | 271.878 | 0.000 | 271.878 | 0 | 0 |

### float16 batched product (32 × 128 × 256 × 128)

![float16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.318 | 0.663 | 0.165 | 0.195 |
| PyTorch matmul | 0.095 | 112.067 | 0.001 | 0.111 |
| torch.compile | 0.113 | 112.078 | 0.159 | 0.225 |
| JAX (jit) | 0.135 | 0.851 | 1.164 | 0.026 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 146.630 | 2.409 | 149.039 | 0 | 0 |
    | Parakeet | 32-core CPU | 191.330 | 0.000 | 191.330 | 0 | 0 |

### bfloat16 dense product (1024 × 1024 × 1024)

![bfloat16 dense product (1024 × 1024 × 1024)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.337 | 2.259 | 0.170 | 0.198 |
| PyTorch matmul | 0.050 | 2.603 | 0.133 | 0.010 |
| torch.compile | 0.107 | 2.746 | 0.124 | 0.086 |
| JAX (jit) | 0.152 | 1.100 | 1.300 | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 19.031 | 2.333 | 21.364 | 0 | 0 |
    | Parakeet | 32-core CPU | 194.233 | 0.000 | 194.233 | 0 | 0 |

### bfloat16 batched product (32 × 128 × 256 × 128)

![bfloat16 batched product (32 × 128 × 256 × 128)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.326 | 0.509 | 0.034 | 0.144 |
| PyTorch matmul | 0.092 | 0.320 | 0.001 | 0.001 |
| torch.compile | 0.110 | 0.354 | 0.151 | 0.101 |
| JAX (jit) | 0.123 | 0.442 | 1.239 | 0.021 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 23.260 | 2.355 | 25.615 | 0 | 0 |
    | Parakeet | 32-core CPU | 141.641 | 0.000 | 141.641 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.627 | 3.322 | 0.003 | 0.806 |
| PyTorch eager | 0.489 | 5.469 | 0.001 | 0.003 |
| torch.compile | 0.447 | 1.432 | 1.351 | 1.560 |
| JAX (jit value_and_grad) | 0.218 | 2.534 | 0.203 | 0.070 |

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
| Parakeet (native module) | 7.010 | 17.779 | 6.559 | 2.801 |
| PyTorch eager | 6.832 | 9.871 | 0.008 | 0.011 |
| torch.compile | 2.872 | 4.173 | 5.402 | 3.524 |
| JAX (jit value_and_grad) | 1.229 | 18.089 | 60.630 | 0.624 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 811.163 | 811.163 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (4,096 × 512 × 512)

![PyTorch linear, tanh and mean (4,096 × 512 × 512)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.496 | 2.456 | 2.651 | 1.618 |
| PyTorch eager | 0.251 | 0.728 | 0.089 | 0.005 |
| torch.compile | 0.275 | 0.844 | 4.119 | 2.843 |
| JAX (jit) | 0.387 | 1.006 | 8.941 | 0.034 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,090.734 | 458.690 | 2,549.425 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,508.959 | 0.000 | 1,508.959 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. A companion `Parakeet (resident arrays)` arm runs the same raw array computation without xarray metadata wrapping alongside JAX and PyTorch. All arms check the output dtype and numerical values against a float64 reference (and xarray arms also check output dimension labels).

<!-- measurements labeled_arrays -->

### Weighted temperature differences (96 × 384 × 512)

![Weighted temperature differences (96 × 384 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.659 | 1.551 | 1.324 | 0.848 |
| Parakeet (resident arrays) | 0.284 | 1.294 | 0.166 | 0.181 |
| xarray with CuPy | 0.768 | — | 0.302 | — |
| JAX (jit) | 0.217 | 39.509 | 0.441 | 0.089 |
| PyTorch (eager) | 0.485 | 14.211 | 0.042 | 0.019 |
| PyTorch (torch.compile) | 0.130 | 0.645 | 4.129 | 2.346 |
| xarray with NumPy | — | 73.279 | — | 0.072 |
| Numba (parallel) | — | 2.873 | — | 0.885 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 972.167 | 322.576 | 1,294.743 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 161.743 | 0.544 | 162.287 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 724.832 | 0.000 | 724.832 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 178.169 | 0.000 | 178.169 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (192 × 256 × 192)

![Datetime range and 4 × 3 spatial means (192 × 256 × 192)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.852 | 2.099 | 0.911 | 0.324 |
| Parakeet (resident arrays) | 0.193 | 0.176 | 0.298 | 0.211 |
| xarray with CuPy | 1.458 | — | 0.161 | — |
| JAX (jit) | 0.117 | 1.676 | 0.280 | 0.041 |
| PyTorch (eager) | 0.141 | 0.767 | 0.077 | 0.003 |
| PyTorch (torch.compile) | 0.061 | 0.858 | 1.219 | 0.851 |
| xarray with NumPy | — | 29.737 | — | 0.043 |
| Numba (parallel) | — | 0.024 | — | 0.587 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 523.108 | 378.356 | 901.464 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 153.574 | 140.577 | 294.151 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 319.685 | 0.000 | 319.685 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 210.043 | 0.000 | 210.043 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (32,768 rows × 32 features)

![Row-normalized sparse product (32,768 rows × 32 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.464 | 0.643 | 0.551 | 0.281 |
| CuPy sparse | 1.124 | — | 0.913 | — |
| PyTorch (sparse CSR) | 0.326 | 0.452 | 0.079 | 0.004 |
| JAX (jit segment_sum) | 1.054 | 35.905 | 0.119 | 0.101 |
| SciPy sparse | — | 46.548 | — | 0.046 |
| Numba (parallel) | — | 0.386 | — | 1.011 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 400.217 | 143.746 | 543.962 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 277.704 | 0.000 | 277.704 | 0 | 0 |

### Aligned-base coverage (65,536 records × 131,072 positions)

![Aligned-base coverage (65,536 records × 131,072 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.586 | 1.810 | 0.479 | 0.248 |
| CuPy | 2.283 | — | 1.848 | — |
| Parakeet (Arrow batch to result) | 6.800 | 4.972 | 0.010 | 0.006 |
| PyTorch (eager) | 1.143 | 2.744 | 0.118 | 0.011 |
| JAX (jit) | 0.254 | 3.157 | 0.396 | 0.176 |
| NumPy | — | 4.708 | — | 0.008 |
| Numba (parallel) | — | 4.280 | — | 1.575 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 246.350 | 222.875 | 469.225 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 241.344 | 0.000 | 241.344 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 262,144 key-value pairs, answers 131,072 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 8.352 | 3.666 | 5.176 | 0.981 |
| CuPy | 1.871 | — | 0.931 | — |
| PyTorch (unique + bincount) | 2.353 | 4.149 | 0.143 | 0.009 |
| JAX (jit sort + segment_sum) | 1.714 | 7.873 | 0.140 | 0.086 |
| NumPy | — | 34.475 | — | 0.039 |
| Numba (parallel) | — | 0.239 | — | 2.076 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,397.593 | 336.288 | 1,733.880 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 871.017 | 0.000 | 871.017 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (1,000 atoms)

![Periodic neighbors (1,000 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.403 | 1.084 | 1.970 | 1.707 |
| CuPy | 1.079 | — | 1.761 | — |
| PyTorch (eager) | 0.672 | 17.092 | 0.187 | 0.018 |
| JAX (jit) | 7.107 | 16.467 | 1.809 | 0.683 |
| NumPy | — | 62.442 | — | 0.068 |
| Numba (parallel) | — | 0.370 | — | 1.685 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,489.912 | 457.428 | 1,947.340 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,600.820 | 0.000 | 1,600.820 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.372 | 1.246 | 0.947 | 0.793 |
| CuPy | 0.553 | — | 1.083 | — |
| PyTorch (autograd) | 1.148 | 1.063 | 0.114 | 0.004 |
| JAX (jit value_and_grad) | 0.159 | 0.469 | 0.246 | 0.072 |
| NumPy | — | 2.950 | — | 0.003 |
| Numba (parallel) | — | 0.064 | — | 1.374 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 479.612 | 460.446 | 940.058 | 0 | 0 |
    | Parakeet | 32-core CPU | 788.865 | 0.000 | 788.865 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.230 | 0.755 | 1.442 | 0.224 |
| CuPy | 0.340 | — | 0.342 | — |
| PyTorch (eager) | 0.251 | 0.576 | 0.014 | 0.001 |
| PyTorch (torch.compile) | 0.073 | 11.997 | 4.001 | 2.314 |
| JAX (jit) | 0.106 | 0.417 | 0.098 | 0.045 |
| NumPy | — | 1.957 | — | 0.002 |
| Numba (parallel) | — | 0.039 | — | 0.652 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,280.475 | 155.375 | 1,435.851 | 2 | 0 |
    | Parakeet | 32-core CPU | 221.583 | 0.000 | 221.583 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.420 | 1.489 | 0.716 | 0.387 |
| CuPy | 0.983 | — | 0.002 | — |
| PyTorch (autograd) | 1.322 | 1.823 | 0.003 | 0.121 |
| JAX (jit value_and_grad) | 0.165 | 1.016 | 0.158 | 0.079 |
| NumPy | — | 5.483 | — | 0.006 |
| Numba (parallel) | — | 23.985 | — | 1.191 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 375.142 | 333.118 | 708.260 | 5 | 0 |
    | Parakeet | 32-core CPU | 383.281 | 0.000 | 383.281 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.214 | 0.363 | 0.419 | 0.169 |
| CuPy | 0.130 | — | 0.353 | — |
| PyTorch (eager) | 0.103 | 0.286 | 0.002 | 0.076 |
| PyTorch (torch.compile) | 0.104 | 0.077 | 0.715 | 0.716 |
| JAX (jit) | 0.105 | 0.131 | 0.400 | 0.035 |
| NumPy | — | 1.543 | — | 0.002 |
| Numba (parallel) | — | 23.996 | — | 2.634 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 192.171 | 134.688 | 326.859 | 0 | 0 |
    | Parakeet | 32-core CPU | 165.911 | 0.000 | 165.911 | 0 | 0 |

### Resident fingerprint query (1,024 molecules)

![Resident fingerprint query (1,024 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.102 | 0.027 | 0.265 | 0.134 |
| RDKit bulk (CPU) | 0.143 | 0.093 | 0.000 | 0.000 |
| PyTorch (LUT popcount) | 0.305 | 0.379 | 0.033 | 0.001 |
| PyTorch (torch.compile) | 0.057 | 0.076 | 0.808 | 0.967 |
| JAX (jit popcount) | 0.119 | 0.032 | 0.071 | 0.051 |
| Numba (parallel) | — | 5.998 | — | 0.528 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 148.264 | 114.125 | 262.388 | 0 | 0 |
    | Parakeet | 32-core CPU | 132.378 | 0.000 | 132.378 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.336 | 29.970 | 0.050 | 0.036 |
| RDKit parse and bulk (CPU) | 30.500 | 19.165 | 0.077 | 0.019 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 64 variable-height matrices (`256 × 128` weights), including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.55.13/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (64 groups, 256 × 128 weights)

![Packed grouped products (64 groups, 256 × 128 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.254 | 1.987 | 1.137 | 0.851 |
| JAX ragged_dot | 1.081 | 35.538 | 7.164 | 0.092 |
| PyTorch (grouped matmul) | 1.865 | 2.548 | 0.032 | 0.016 |
| Numba (parallel) | — | 2.845 | — | 0.827 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 976.163 | 148.093 | 1,124.256 | 0 | 0 |
    | Parakeet | 32-core CPU | 719.672 | 0.000 | 719.672 | 0 | 0 |

### Windowed event sums (65,536 histories)

![Windowed event sums (65,536 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.227 | 0.290 | 0.215 | 0.159 |
| CuPy | 0.594 | — | 0.658 | — |
| PyTorch (eager) | 0.458 | 9.482 | 0.112 | 0.010 |
| PyTorch (torch.compile) | 0.332 | 5.877 | 3.425 | 2.550 |
| JAX (jit) | 0.354 | 4.987 | 0.123 | 0.065 |
| NumPy | — | 19.648 | — | 0.020 |
| Numba (parallel) | — | 0.133 | — | 0.623 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 152.125 | 58.265 | 210.391 | 0 | 0 |
    | Parakeet | 32-core CPU | 156.273 | 0.000 | 156.273 | 0 | 0 |

### Non-padding token counts (65,536 rows)

![Non-padding token counts (65,536 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.202 | 0.182 | 0.316 | 0.126 |
| CuPy | 0.402 | — | 0.215 | — |
| PyTorch (eager) | 0.285 | 5.488 | 0.014 | 0.006 |
| PyTorch (torch.compile) | 0.316 | 5.762 | 0.295 | 0.739 |
| JAX (jit) | 0.312 | 4.024 | 0.047 | 0.046 |
| NumPy | — | 8.004 | — | 0.008 |
| Numba (parallel) | — | 0.158 | — | 0.350 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 247.199 | 64.537 | 311.736 | 0 | 0 |
    | Parakeet | 32-core CPU | 123.561 | 0.000 | 123.561 | 0 | 0 |

<!-- end measurements -->
