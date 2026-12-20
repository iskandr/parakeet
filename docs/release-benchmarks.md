# Release benchmarks

<a id="overview"></a>

Parakeet v1.54.2 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.54.2) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.504 | 423.986 | 1.627 | 1.013 |
| Parakeet (comprehension) | 31.378 | 417.071 | 0.607 | 0.716 |
| Parakeet (par.* combinators) | 31.497 | 420.646 | 1.874 | 0.717 |
| Parakeet (par.map) | 31.356 | 423.662 | 0.670 | 0.713 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.382 | — | 0.211 | — |
| torch.compile | 18.784 | — | 8.773 | — |
| torch.compile (broadcast) | 75.334 | — | 6.876 | — |
| JAX jit | 130.331 | — | 0.497 | — |
| JAX jit (blocked GEMM) | 26.162 | 507.134 | 2.562 | 0.589 |
| Faiss (IndexFlatL2) | 19.194 | 198.361 | 0.085 | 0.353 |
| PyKeOps | 43.093 | 1,309.954 | 0.178 | 5.073 |
| Numba (parallel) | — | 1,906.966 | — | 3.150 |
| SciPy (cKDTree) | — | 3,597.559 | — | 4.120 |
| scikit-learn (brute) | — | 4,441.979 | — | 4.613 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 908.024 | 651.240 | 1,559.264 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 570.278 | 1.336 | 571.614 | 4 | 0 |
    | Parakeet (par.* combinators) | A100 | 1,094.493 | 741.950 | 1,836.442 | 0 | 0 |
    | Parakeet (par.map) | A100 | 632.881 | 1.289 | 634.170 | 4 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 403.569 | 0.000 | 403.569 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 293.269 | 0.000 | 293.269 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 299.208 | 0.000 | 299.208 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 292.106 | 0.000 | 292.106 | 0 | 0 |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 8.655 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.727 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.686 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.858 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.505 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.887 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.506 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.979 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.247 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.132 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.695 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.976 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 64.095 | 845.393 | 2.285 | 1.664 |
| Parakeet (par.nn helpers) | 64.103 | 849.091 | 0.865 | 1.475 |
| Parakeet (comprehension) | 64.062 | 845.736 | 1.316 | 1.571 |
| Parakeet (par.* combinators) | 64.086 | 831.993 | 0.918 | 1.531 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 104.035 | — | 0.112 | — |
| torch.compile | 40.441 | — | 4.716 | — |
| torch.compile (broadcast) | 97.090 | — | 4.007 | — |
| JAX jit | 155.379 | — | 9.868 | — |
| JAX jit (blocked GEMM) | 55.705 | 2,928.313 | 2.282 | 2.601 |
| PyKeOps | 46.866 | 2,515.603 | 0.160 | 6.316 |
| Numba (parallel) | — | 2,821.996 | — | 3.969 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 664.758 | 1,534.361 | 2,199.118 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 794.492 | 1.089 | 795.581 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 555.928 | 691.983 | 1,247.910 | 0 | 0 |
    | Parakeet (par.* combinators) | A100 | 847.556 | 1.109 | 848.665 | 3 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 813.989 | 0.000 | 813.989 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 628.025 | 0.000 | 628.025 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 725.482 | 0.000 | 725.482 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 696.178 | 0.000 | 696.178 | 0 | 0 |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 22.046 | 401.572 | 5.212 | 1.020 |
| Parakeet (par.nn helpers) | 17.283 | 401.453 | 0.613 | 1.031 |
| Parakeet (par.* combinators) | 21.834 | 399.981 | 4.684 | 1.163 |
| CuPy | 129.165 | — | 5.905 | — |
| PyTorch SDPA | 12.600 | 28,804.690 | 0.021 | 30.822 |
| torch.compile | 12.728 | — | 0.141 | — |
| JAX jit | 26.467 | — | 4.541 | — |
| JAX jit (causal SDPA) | 26.566 | 3,035.091 | 0.691 | 2.597 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 898.769 | 4,286.454 | 5,185.223 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 586.618 | 3.672 | 590.290 | 3 | 0 |
    | Parakeet (par.* combinators) | A100 | 406.127 | 4,250.689 | 4,656.817 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 614.512 | 0.000 | 614.512 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 613.570 | 0.000 | 613.570 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 758.703 | 0.000 | 758.703 | 0 | 0 |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/release_comparison.py#L611) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 17.011 | 7.345 | 0.551 | 0.261 |
| Parakeet (comprehension) | 13.433 | 7.230 | 0.374 | 0.247 |
| Parakeet (NumPy broadcast) | 13.423 | 7.019 | 0.333 | 0.254 |
| Parakeet (for loop) | 13.444 | 7.219 | 0.378 | 0.249 |
| CuPy | 26.485 | — | 1.071 | — |
| PyTorch (scatter_add) | 26.431 | 87.211 | 0.082 | 0.088 |
| torch.compile | 13.307 | — | 0.904 | — |
| JAX jit | 16.758 | — | 0.199 | — |
| JAX jit (segment sum) | 16.609 | 93.521 | 0.174 | 0.145 |
| Numba (parallel) | — | 17.067 | — | 1.361 |
| Numba (serial) | — | 53.081 | — | 0.657 |
| NumPy | — | 146.963 | — | 0.148 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | A100 | 299.241 | 229.532 | 528.772 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 281.602 | 74.723 | 356.326 | 1 | 0 |
    | Parakeet (NumPy broadcast) | A100 | 287.255 | 27.250 | 314.505 | 3 | 0 |
    | Parakeet (for loop) | A100 | 278.141 | 81.570 | 359.711 | 1 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 251.855 | 0.000 | 251.855 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 238.533 | 0.000 | 238.533 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 245.186 | 0.000 | 245.186 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 239.676 | 0.000 | 239.676 | 0 | 0 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 114.113 | Not run on this backend | 1.927 | — |
| Parakeet (BFS->DFS, CUDA) | 114.142 | Not run on this backend | 1.965 | — |
| XGBoost (CUDA hist, 1 tree) | 7.904 | — | 0.065 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 13.175 | — | 0.735 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.950 | — | 0.927 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.387 | — | 0.806 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 7.791 | — | 1.110 |
| scikit-learn (HistGB) | — | 163.264 | — | 0.195 |
| LightGBM (1 tree) | — | 3.692 | — | 0.706 |
| XGBoost (hist, 1 tree) | — | 2.216 | — | 0.337 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS, CUDA) | A100 | 927.005 | 268.673 | 1,195.678 | 0 | 0 |
    | Parakeet (BFS->DFS, CUDA) | A100 | 1,069.180 | 369.558 | 1,438.738 | 7 | 0 |
    | Parakeet (pure BFS, 1T) | 32-core CPU | 716.322 | 0.000 | 716.322 | 0 | 0 |
    | Parakeet (pure BFS, multicore) | 32-core CPU | 856.899 | 0.000 | 856.899 | 0 | 0 |
    | Parakeet (BFS->DFS, 1T) | 32-core CPU | 789.203 | 0.000 | 789.203 | 0 | 0 |
    | Parakeet (BFS->DFS, multicore) | 32-core CPU | 1,100.264 | 0.000 | 1,100.264 | 0 | 0 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 66.253 | Not run on this backend | 0.067 | — |
| Parakeet (BFS->DFS, CUDA) | 65.905 | Not run on this backend | 0.068 | — |
| XGBoost (CUDA hist, 1 tree) | 7.820 | — | 0.008 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.272 | — | 0.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.537 | — | 0.005 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.286 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.596 | — | 0.005 |
| scikit-learn (HistGB) | — | 161.858 | — | 0.161 |
| LightGBM (1 tree) | — | 4.736 | — | 0.018 |
| XGBoost (hist, 1 tree) | — | 1.996 | — | 0.010 |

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

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.889 | 758.353 | 3.059 | 1.350 |
| Parakeet (par.nn helpers) | 38.962 | 759.591 | 0.274 | 1.156 |
| Parakeet (par.* combinators) | 39.112 | 760.657 | 0.735 | 1.273 |
| CuPy | 76.715 | — | 0.745 | — |
| PyTorch (cross_entropy) | 24.100 | 811.252 | 0.025 | 0.810 |
| torch.compile | 12.735 | — | 2.157 | — |
| JAX jit | 17.133 | — | 5.816 | — |
| JAX jit (blocked logsumexp) | 25.585 | 961.222 | 2.227 | 1.071 |
| NumPy | — | Memory limit | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | A100 | 2,576.978 | 428.427 | 3,005.405 | 0 | 0 |
    | Parakeet (par.nn helpers) | A100 | 230.472 | 0.831 | 231.303 | 2 | 0 |
    | Parakeet (par.* combinators) | A100 | 273.846 | 418.138 | 691.985 | 1 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 395.356 | 0.000 | 395.356 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 396.439 | 0.000 | 396.439 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 509.033 | 0.000 | 509.033 | 0 | 0 |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/nanogpt_bench.py#L352) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.729 | 14.082 | 0.494 | 0.118 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.157 | 21.199 | 8.888 | 6.745 | 7.2e-08 | 5.9e-08 | 115 |
| Parakeet par.nn.Module FP32 | 2.613 | 22.074 | 7.045 | 7.036 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.435 | Not run on this backend | 10.638 | — | 7.6e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.338 | Not run on this backend | 8.018 | — | 7.7e-05 | — | 109 |
| torch.compile FP32 | 4.605 | 10.477 | 16.573 | 18.415 | 5.9e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.755 | — | 9.696 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.922 | — | 10.313 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.343 | 12.951 | 62.680 | 0.584 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.871 | — | 20.037 | — | 7.1e-05 | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,615.372 | 3,082.840 | 8,698.212 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | A100 | 4,881.617 | 1,979.485 | 6,861.102 | 20 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,393.824 | 8,065.530 | 10,459.354 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 2,938.687 | 4,899.498 | 7,838.185 | 50 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 6,694.526 | 0.000 | 6,694.526 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 6,983.647 | 0.000 | 6,983.647 | 0 | 0 |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 17.531 | 68.876 | 0.488 | 0.096 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.156 | 107.881 | 12.666 | 10.481 | 1.6e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.120 | 110.461 | 8.769 | 10.749 | 1.5e-07 | 1.8e-07 | 192 |
| Parakeet NumPy functional TF32 | 6.057 | Not run on this backend | 14.770 | — | 7.8e-05 | — | 190 |
| Parakeet par.nn.Module TF32 | 6.263 | Not run on this backend | 9.159 | — | 7.8e-05 | — | 199 |
| torch.compile FP32 | 8.809 | 49.559 | 15.163 | 8.731 | 1.7e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.670 | — | 9.320 | — | 7.6e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.906 | — | 9.679 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.819 | 142.369 | 84.432 | 1.219 | 1.5e-07 | 1.7e-07 | — |
| JAX jit TF32 | 6.320 | — | 26.878 | — | 7.9e-05 (2 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 7,508.208 | 4,802.271 | 12,310.479 | 0 | 1 |
    | Parakeet par.nn.Module FP32 | A100 | 6,540.086 | 1,917.012 | 8,457.098 | 26 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,874.035 | 10,575.339 | 14,449.375 | 0 | 0 |
    | Parakeet par.nn.Module TF32 | A100 | 3,515.300 | 5,342.019 | 8,857.319 | 71 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 10,305.840 | 0.000 | 10,305.840 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 10,557.313 | 0.000 | 10,557.313 | 0 | 0 |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 55.078 | 390.190 | 0.513 | 0.639 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.698 | 427.882 | 14.548 | 13.845 | 1.8e-07 | 1.4e-07 | 304 |
| Parakeet par.nn.Module FP32 | 48.472 | 451.202 | 10.927 | 15.406 | 1.7e-07 | 1.4e-07 | 285 |
| Parakeet NumPy functional TF32 | 17.409 | Not run on this backend | 10.014 | — | 8.2e-05 (4 outlier leaves) | — | 264 |
| Parakeet par.nn.Module TF32 | 17.971 | Not run on this backend | 8.911 | — | 8.2e-05 (6 outlier leaves) | — | 278 |
| torch.compile FP32 | 46.041 | 253.917 | 19.250 | 11.736 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 16.276 | — | 14.762 | — | 8.2e-05 (4 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.734 | — | 11.729 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.854 | 584.242 | 84.918 | 1.520 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 19.433 | — | 28.478 | — | 8.1e-05 (4 outlier leaves) | — | — |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 9,064.059 | 4,840.527 | 13,904.586 | 0 | 1 |
    | Parakeet par.nn.Module FP32 | A100 | 7,987.427 | 2,453.621 | 10,441.049 | 26 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,759.586 | 4,764.182 | 9,523.768 | 0 | 6 |
    | Parakeet par.nn.Module TF32 | A100 | 4,684.597 | 3,416.082 | 8,100.679 | 71 | 4 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 13,353.077 | 0.000 | 13,353.077 | 0 | 0 |
    | Parakeet par.nn.Module FP32 | 32-core CPU | 14,840.505 | 0.000 | 14,840.505 | 0 | 0 |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.54.2/parakeet/backends/cuda.py#L1128) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/nanogpt_bench.py#L848)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 15.471 | 0.483 |
| Parakeet TF32 PTX | 5.411 | 20.033 |
| Parakeet TF32 NVRTC | 5.545 | 11.654 |
| Parakeet TF32 nvcc | 5.758 | 17.278 |
| torch.compile FP32 | 8.672 | 14.825 |
| torch.compile TF32 | 6.950 | 9.689 |
| torch.compile SDPA TF32 | 7.178 | 9.081 |
| JAX jit FP32 | 11.732 | 82.958 |
| JAX jit TF32 | 5.798 | 26.097 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet TF32 PTX | A100 | 7,387.958 | 12,314.930 | 19,702.888 | 0 | 0 |
    | Parakeet TF32 NVRTC | A100 | 6,343.271 | 4,765.803 | 11,109.074 | 0 | 0 |
    | Parakeet TF32 nvcc | A100 | 6,430.582 | 10,528.502 | 16,959.084 | 0 | 0 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 19.764 | 1,559.030 | 0.678 | 2.482 |
| Parakeet (2D comprehension) | 15.799 | 1,496.341 | 0.439 | 1.709 |
| PyTorch (CUDA eager) | 377.221 | — | 0.425 | — |
| PyTorch (CUDA torch.compile) | 17.771 | — | 199.218 | — |
| JAX (CUDA jit) | 47.562 | — | 8.386 | — |
| Numba (parallel) | — | 1,240.930 | — | 2.091 |
| PyTorch (shifted stencil) | — | 16,572.687 | — | 15.791 |
| JAX (jit shifted stencil) | — | 4,109.622 | — | 3.689 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 476.174 | 168.413 | 644.588 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 258.233 | 161.949 | 420.182 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 931.591 | 0.000 | 931.591 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 227.348 | 0.000 | 227.348 | 0 | 0 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.121 | 502.702 | 2.771 | 1.352 |
| Parakeet (online parfor, O(N) mem) | 848.154 | 790.101 | 1.468 | 1.578 |
| PyTorch (CUDA eager) | 54.657 | — | 0.307 | — |
| PyTorch (CUDA torch.compile) | 17.244 | — | 25.743 | — |
| JAX (CUDA jit) | 14.336 | — | 5.187 | — |
| SciPy (cdist + logsumexp) | — | 25,586.615 | — | 25.962 |
| Numba (parallel online) | — | 1,207.389 | — | 2.518 |
| PyTorch (cdist + logsumexp) | — | 2,158.051 | — | 2.185 |
| JAX (jit + logsumexp) | — | 367.704 | — | 0.419 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy precomputed C) | A100 | 1,630.900 | 1,115.082 | 2,745.982 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | A100 | 372.485 | 208.856 | 581.341 | 0 | 0 |
    | Parakeet (NumPy precomputed C) | 32-core CPU | 850.596 | 0.000 | 850.596 | 0 | 0 |
    | Parakeet (online parfor, O(N) mem) | 32-core CPU | 802.105 | 0.000 | 802.105 | 0 | 0 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.745 | 128.453 | 0.301 | 0.307 |
| Parakeet (NumPy vectorized) | 9.908 | 129.388 | 0.504 | 0.430 |
| PyTorch (CUDA eager) | 1,028.656 | — | 1.029 | — |
| JAX (CUDA jit) | 41.230 | — | 0.211 | — |
| NumPy (vectorized RK4) | — | 73,952.882 | — | 73.396 |
| Numba (parallel) | — | 740.287 | — | 1.206 |
| PyTorch (vectorized RK4) | — | 8,238.757 | — | 8.115 |
| JAX (jit + fori_loop) | — | 8,219.104 | — | 8.282 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 190.113 | 98.174 | 288.287 | 0 | 0 |
    | Parakeet (NumPy vectorized) | A100 | 331.797 | 157.517 | 489.314 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 177.119 | 0.000 | 177.119 | 0 | 0 |
    | Parakeet (NumPy vectorized) | 32-core CPU | 295.803 | 0.000 | 295.803 | 0 | 0 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/diverse_algorithms.py#L372) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 31.888 | 214.518 | 1.327 | 0.573 |
| Parakeet (par.value_and_grad) | 80.951 | 218.829 | 0.794 | 0.651 |
| Parakeet (closed-form grad) | 81.475 | 226.977 | 0.618 | 0.590 |
| PyTorch (CUDA autograd) | 42.126 | — | 0.108 | — |
| JAX (CUDA jit + value_and_grad) | 37.538 | — | 0.475 | — |
| NumPy (vectorized GD) | — | 601.346 | — | 0.626 |
| Numba (parallel) | — | 228.896 | — | 1.235 |
| PyTorch (autograd GD) | — | 412.890 | — | 0.422 |
| JAX (jit + value_and_grad) | — | 1,978.576 | — | 2.058 |
| scikit-learn (L-BFGS solver) | — | 274.884 | — | 0.313 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused 1-pass parfor) | A100 | 909.921 | 369.776 | 1,279.698 | 0 | 0 |
    | Parakeet (par.value_and_grad) | A100 | 403.129 | 300.844 | 703.972 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 341.598 | 187.208 | 528.806 | 2 | 0 |
    | Parakeet (fused 1-pass parfor) | 32-core CPU | 348.980 | 0.000 | 348.980 | 0 | 0 |
    | Parakeet (par.value_and_grad) | 32-core CPU | 423.421 | 0.000 | 423.421 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 373.239 | 0.000 | 373.239 | 0 | 0 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/diverse_suite.py#L200) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.466 | 9.706 | 0.360 | 0.449 |
| JAX (sorted segment sum) | 6.612 | — | 0.209 | — |
| Parakeet (comprehension) | Not run on this backend | 8.758 | — | 0.217 |
| Parakeet (loop, 1T) | Not run on this backend | 8.934 | — | 0.231 |
| SciPy (scipy.sparse CSR) | — | 57.571 | — | 0.062 |
| Numba (parallel) | — | 4.340 | — | 1.631 |
| PyTorch (sparse CSR mm) | — | 10.236 | — | 0.015 |
| JAX (jit segment_sum) | — | 147.318 | — | 0.248 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 256.105 | 90.944 | 347.049 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 336.523 | 0.000 | 336.523 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 206.862 | 0.000 | 206.862 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 220.131 | 0.000 | 220.131 | 0 | 0 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.692 | 1.967 | 0.595 | 0.182 |
| JAX (batched anti-diagonals) | 4.735 | — | 0.165 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.637 | — | 0.228 |
| Numba (parallel) | — | 2.000 | — | 0.713 |
| NumPy (anti-diagonal batched) | — | 561.910 | — | 0.569 |
| PyTorch (anti-diagonal batched) | — | 129.500 | — | 0.122 |
| JAX (vmap + lax.scan) | — | 88.546 | — | 0.336 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 313.434 | 275.853 | 589.287 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 178.060 | 0.000 | 178.060 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 173.477 | 0.000 | 173.477 | 0 | 0 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.194 | 0.614 | 0.756 | 0.247 |
| JAX (jit + lax.scan) | 3.639 | 41.662 | 0.158 | 0.187 |
| NumPy (batched vectorized) | — | 482.312 | — | 0.482 |
| Numba (parallel) | — | 2.300 | — | 1.038 |
| PyTorch (batched vectorized) | — | 45.081 | — | 0.045 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 365.704 | 383.671 | 749.375 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 244.917 | 0.000 | 244.917 | 0 | 0 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/scientific_suite.py#L56) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.185 | 6.368 | 0.515 | 2.014 |
| Parakeet (par.map) | 0.181 | Not run on this backend | 0.279 | — |
| Parakeet (comprehension) | 0.183 | 3.370 | 0.275 | 0.131 |
| PyTorch (torch.compile) | 0.181 | — | 4.354 | — |
| PyTorch (eager) | 0.759 | — | 0.055 | — |
| JAX (jit) | 0.245 | — | 0.207 | — |
| Parakeet (par operators) | Not run on this backend | 3.300 | — | 0.133 |
| Parakeet (loop, 1T) | Not run on this backend | 3.370 | — | 0.131 |
| NumPy (broadcast) | — | 116.395 | — | 0.142 |
| Numba (parallel) | — | 5.998 | — | 1.618 |
| Numba (1T) | — | 85.325 | — | 0.291 |
| PyTorch (CPU) | — | 361.941 | — | 0.385 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 380.458 | 122.710 | 503.169 | 0 | 0 |
    | Parakeet (par.map) | A100 | 174.887 | 100.714 | 275.601 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 170.958 | 100.495 | 271.453 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,899.976 | 0.000 | 1,899.976 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 122.845 | 0.000 | 122.845 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 127.088 | 0.000 | 127.088 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 125.460 | 0.000 | 125.460 | 0 | 0 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.177 | Not run on this backend | 0.246 | — |
| Parakeet (comprehension) | 0.187 | 3.619 | 0.284 | 0.125 |
| JAX (jit) | 4.414 | — | 0.102 | — |
| Parakeet (par operators) | Not run on this backend | 3.618 | — | 0.124 |
| Parakeet (loop, 1T) | Not run on this backend | 106.029 | — | 0.203 |
| NumPy (vectorized) | — | 1,258.432 | — | 1.254 |
| Numba (parallel) | — | 7.635 | — | 0.469 |
| Numba (1T) | — | 101.323 | — | 0.266 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.allpairs) | A100 | 157.275 | 85.829 | 243.105 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 193.874 | 86.640 | 280.513 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 118.174 | 0.000 | 118.174 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 119.651 | 0.000 | 119.651 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 95.558 | 0.000 | 95.558 | 0 | 0 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.270 | Not run on this backend | 0.520 | — |
| Parakeet (NumPy) | 0.272 | 0.779 | 0.452 | 0.154 |
| Parakeet (comprehension) | 0.267 | 0.752 | 0.564 | 0.277 |
| PyTorch (torch.compile) | 0.566 | — | 1.215 | — |
| JAX (jit) | 0.508 | — | 2.179 | — |
| Parakeet (par operators) | Not run on this backend | 0.426 | — | 0.257 |
| Parakeet (loop, 1T) | Not run on this backend | 18.369 | — | 0.262 |
| NumPy (broadcast) | — | 847.216 | — | 0.850 |
| Numba (parallel) | — | 1.924 | — | 0.420 |
| PyTorch (broadcast) | — | 165.740 | — | 0.158 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.parfor) | A100 | 238.361 | 276.708 | 515.068 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 207.222 | 240.638 | 447.861 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 317.367 | 241.672 | 559.040 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 254.928 | 0.000 | 254.928 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 274.417 | 0.000 | 274.417 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 152.138 | 0.000 | 152.138 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 242.134 | 0.000 | 242.134 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.410 | 3.533 | 0.415 | 0.430 |
| Parakeet (par.parfor) | 0.377 | Not run on this backend | 0.360 | — |
| Parakeet (comprehension) | 0.379 | 3.552 | 0.372 | 0.385 |
| PyTorch (torch.compile) | 0.351 | — | 3.867 | — |
| JAX (jit) | 2.220 | — | 0.092 | — |
| Parakeet (par operators) | Not run on this backend | 3.553 | — | 0.380 |
| Parakeet (loop, 1T) | Not run on this backend | 6.321 | — | 0.544 |
| NumPy (slicing) | — | 40.340 | — | 0.042 |
| Numba (parallel) | — | 1.584 | — | 0.565 |
| PyTorch (conv2d) | — | 186.381 | — | 0.179 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 216.143 | 192.693 | 408.836 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 201.540 | 154.250 | 355.789 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 210.675 | 156.695 | 367.370 | 1 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 424.759 | 0.000 | 424.759 | 0 | 0 |
    | Parakeet (par operators) | 32-core CPU | 375.027 | 0.000 | 375.027 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 380.149 | 0.000 | 380.149 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 535.832 | 0.000 | 535.832 | 0 | 0 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.665 | Not run on this backend | 0.367 | — |
| JAX (associative_scan) | 1.188 | — | 1.078 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.510 | — | 0.454 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.624 | — | 0.152 |
| Parakeet (1T) | Not run on this backend | 27.594 | — | 0.422 |
| SciPy (lfilter) | — | 54.726 | — | 0.056 |
| Numba (1T) | — | 37.291 | — | 0.146 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.scan) | A100 | 159.336 | 204.000 | 363.337 | 0 | 0 |
    | Parakeet (parallel scan) | 32-core CPU | 449.888 | 0.000 | 449.888 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 147.540 | 0.000 | 147.540 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 380.004 | 0.000 | 380.004 | 0 | 0 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.606 | 12.177 | 1.065 | 0.445 |
| Parakeet (comprehension) | 1.670 | 12.430 | 0.930 | 0.443 |
| PyTorch (torch.compile) | 0.786 | — | 2.100 | — |
| JAX (jit) | 0.937 | — | 0.476 | — |
| Parakeet (loop, 1T) | Not run on this backend | 81.349 | — | 0.327 |
| NumPy (matmul + add.at) | — | 132.225 | — | 0.135 |
| Numba (parallel) | — | 27.632 | — | 2.288 |
| PyTorch (cdist + scatter) | — | 127.562 | — | 0.086 |
| scikit-learn (KMeans, 1 iter) | — | 30.382 | — | 0.053 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy) | A100 | 458.418 | 596.823 | 1,055.241 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 465.283 | 454.573 | 919.856 | 7 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 431.302 | 0.000 | 431.302 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 429.324 | 0.000 | 429.324 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 244.367 | 0.000 | 244.367 | 0 | 0 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/bio_gallery.py#L152) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/patro_longread_rna.py#L329) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.54.2/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/bio_head_to_head.py#L157) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.798 | Not run on this backend | 0.559 | — |
| Parakeet (Biotite sequences to score) | 12.275 | 2.391 | 0.742 | 0.373 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.464 | — | 0.271 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.960 | — | 0.698 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.060 | — | 0.574 |
| Biopython (C PairwiseAligner) | — | 13.190 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.418 | — | 0.023 |
| parasail (C SIMD) | — | 9.654 | — | 0.010 |
| Numba (parallel) | — | 0.335 | — | 1.160 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only, CUDA) | A100 | 359.850 | 184.369 | 544.220 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 488.889 | 234.678 | 723.567 | 0 | 0 |
    | Parakeet (score-only, multicore) | 32-core CPU | 269.071 | 0.000 | 269.071 | 0 | 0 |
    | Parakeet (traceback, multicore) | 32-core CPU | 695.706 | 0.000 | 695.706 | 0 | 0 |
    | Parakeet (traceback, 1T) | 32-core CPU | 554.437 | 0.000 | 554.437 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 368.601 | 0.000 | 368.601 | 0 | 0 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.571 | Not run on this backend | 0.694 | — |
| Parakeet (list[str] to result) | 2.383 | 0.742 | 0.662 | 0.216 |
| Parakeet (pandas Arrow strings to result) | 2.283 | 0.703 | 0.391 | 0.213 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.317 | — | 0.431 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.824 | — | 0.172 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.766 | — | 0.165 |
| edlib (C++ Myers) | — | 6.252 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.775 | — | 0.005 |
| Numba (parallel) | — | 0.135 | — | 1.715 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 490.521 | 189.711 | 680.232 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 391.552 | 261.436 | 652.988 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 380.604 | 1.011 | 381.615 | 2 | 0 |
    | Parakeet (Myers, multicore) | 32-core CPU | 326.215 | 0.000 | 326.215 | 0 | 0 |
    | Parakeet (Myers, 1T) | 32-core CPU | 165.591 | 0.000 | 165.591 | 0 | 0 |
    | Parakeet (naive DP, multicore) | 32-core CPU | 160.172 | 0.000 | 160.172 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 213.405 | 0.000 | 213.405 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 210.595 | 0.000 | 210.595 | 0 | 0 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.204 | Not run on this backend | 1.119 | — |
| PyTorch (torch.compile float32) | 0.859 | — | 3.273 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.341 | — | 0.901 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.916 | — | 0.316 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.517 | — | 0.174 |
| RDKit (C++ BulkTanimoto) | — | 282.423 | — | 0.283 |
| Numba (parallel) | — | 1.394 | — | 0.684 |
| SciPy (cdist jaccard) | — | 7,781.731 | — | 7.795 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 389.598 | 723.096 | 1,112.694 | 0 | 0 |
    | Parakeet (tiled, multicore) | 32-core CPU | 896.828 | 0.000 | 896.828 | 0 | 0 |
    | Parakeet (tiled, 1T) | 32-core CPU | 281.453 | 0.000 | 281.453 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 113.884 | 0.000 | 113.884 | 0 | 0 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.581 | Not run on this backend | 5.733 | — |
| Parakeet (comprehension) | 0.649 | Not run on this backend | 5.568 | — |
| Parakeet (Biotite atoms to result) | 2.393 | Not run on this backend | 5.554 | — |
| PyTorch (batched SVD) | 2.124 | 6.326 | 0.948 | 0.009 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.417 | — | 2.426 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.448 | — | 2.188 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.918 | — | 1.576 |
| NumPy (batched SVD) | — | 24.304 | — | 0.027 |
| Biotite (batched f32) | — | 22.618 | — | 0.024 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.193 | — | 2.464 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.map) | A100 | 2,186.140 | 3,523.683 | 5,709.823 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 1,894.639 | 3,650.217 | 5,544.856 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,907.773 | 3,616.468 | 5,524.242 | 0 | 0 |
    | Parakeet (par.map, multicore) | 32-core CPU | 2,423.796 | 0.000 | 2,423.796 | 0 | 0 |
    | Parakeet (comprehension, multicore) | 32-core CPU | 2,185.607 | 0.000 | 2,185.607 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 1,562.585 | 0.000 | 1,562.585 | 0 | 0 |
    | Parakeet (Biotite structures to result) | 32-core CPU | 2,459.334 | 0.000 | 2,459.334 | 0 | 0 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.437 | Not run on this backend | 0.318 | — |
| PyTorch (scatter_add) | 0.968 | — | 0.027 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 4.506 | — | 0.212 |
| Parakeet (scatter, 1T) | Not run on this backend | 40.331 | — | 0.176 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.351 | — | 0.159 |
| NumPy (6× bincount) | — | 46.592 | — | 0.052 |
| Numba (1T) | — | 19.102 | — | 0.220 |
| Numba (parallel) | — | 12.606 | — | 1.739 |
| PyTorch (scatter) | — | 19.242 | — | 0.017 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (scatter_add) | A100 | 243.074 | 69.353 | 312.428 | 0 | 0 |
    | Parakeet (scatter, multicore) | 32-core CPU | 204.520 | 0.000 | 204.520 | 0 | 0 |
    | Parakeet (scatter, 1T) | 32-core CPU | 132.593 | 0.000 | 132.593 | 0 | 0 |
    | Parakeet (naive loop, 1T) | 32-core CPU | 130.746 | 0.000 | 130.746 | 0 | 0 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.136 | 0.674 | 0.548 | 0.265 |
| Parakeet (par.parfor) | 0.128 | 0.460 | 0.402 | 0.222 |
| Parakeet (NumPy) | 0.314 | 1.089 | 2.080 | 1.056 |
| Parakeet (Biotite atoms to result) | 2.889 | Not run on this backend | 2.360 | — |
| PyTorch (torch.compile) | 0.162 | — | 1.995 | — |
| JAX (jit) | 0.218 | — | 0.442 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.172 | — | 0.210 |
| NumPy (broadcast) | — | 38.031 | — | 0.048 |
| Biotite (dihedral) | — | 37.626 | — | 0.040 |
| Numba (parallel) | — | 0.356 | — | 0.812 |
| PyTorch (vectorized) | — | 7.406 | — | 0.009 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 1.591 | — | 1.152 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 374.918 | 165.489 | 540.407 | 0 | 0 |
    | Parakeet (par.parfor) | A100 | 264.659 | 131.127 | 395.786 | 0 | 0 |
    | Parakeet (NumPy) | A100 | 1,517.242 | 548.138 | 2,065.380 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,602.243 | 737.883 | 2,340.126 | 0 | 0 |
    | Parakeet (par.parfor) | 32-core CPU | 220.025 | 0.000 | 220.025 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 262.177 | 0.000 | 262.177 | 0 | 0 |
    | Parakeet (NumPy) | 32-core CPU | 1,053.583 | 0.000 | 1,053.583 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 197.489 | 0.000 | 197.489 | 0 | 0 |
    | Parakeet (Biotite backbone to result) | 32-core CPU | 1,148.278 | 0.000 | 1,148.278 | 0 | 0 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.971 | Not run on this backend | 0.595 | — |
| Parakeet (filter_pairs) | 1.902 | Not run on this backend | 0.629 | — |
| Parakeet (Biotite atoms to result) | 4.363 | 2.206 | 0.524 | 0.263 |
| PyTorch (cdist + nonzero) | 1.074 | — | 0.047 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.784 | — | 0.768 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.021 | — | 0.221 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.851 | — | 0.209 |
| Parakeet (loop, 1T) | Not run on this backend | 18.398 | — | 0.206 |
| SciPy (cKDTree.query_pairs) | — | 5.366 | — | 0.005 |
| Biotite (CellList) | — | 6.547 | — | 0.015 |
| Numba (parallel O(N^2)) | — | 4.199 | — | 0.959 |
| SciPy (cdist full matrix) | — | 104.588 | — | 0.115 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (comprehension) | A100 | 278.660 | 309.567 | 588.227 | 0 | 0 |
    | Parakeet (filter_pairs) | A100 | 336.066 | 285.897 | 621.963 | 1 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 326.409 | 187.626 | 514.035 | 1 | 0 |
    | Parakeet (cell list, multicore) | 32-core CPU | 766.390 | 0.000 | 766.390 | 0 | 0 |
    | Parakeet (filtered comprehension) | 32-core CPU | 218.522 | 0.000 | 218.522 | 0 | 0 |
    | Parakeet (par.filter_pairs) | 32-core CPU | 205.935 | 0.000 | 205.935 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 186.517 | 0.000 | 186.517 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 258.147 | 0.000 | 258.147 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 174.809 | 73.676 | 1.003 | 0.453 |
| Parakeet (FASTQ text pairs to result) | 219.723 | 84.365 | 0.957 | 0.436 |
| Parakeet (read comprehension) | Not run on this backend | 79.147 | — | 0.554 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 429.221 | — | 0.817 |
| Numba (parallel rolling) | — | 584.922 | — | 3.181 |
| Biotite (KmerAlphabet) | — | 4,051.658 | — | 4.161 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling parfor) | A100 | 487.433 | 236.137 | 723.570 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 497.017 | 177.909 | 674.926 | 4 | 0 |
    | Parakeet (rolling parfor) | 32-core CPU | 363.008 | 0.000 | 363.008 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 444.473 | 0.000 | 444.473 | 0 | 0 |
    | Parakeet (rolling loop, 1T) | 32-core CPU | 312.852 | 0.000 | 312.852 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 361.721 | 0.000 | 361.721 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.667 | Not run on this backend | 1.090 | — |
| Parakeet (list[str] to result) | 8.974 | 1.624 | 0.320 | 0.134 |
| Parakeet (packed, multicore) | Not run on this backend | 0.582 | — | 0.468 |
| Parakeet (packed, 1T) | Not run on this backend | 10.121 | — | 0.396 |
| Numba (same unitig scoring, parallel) | — | 0.584 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 682.902 | 385.977 | 1,068.879 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 196.727 | 109.778 | 306.505 | 0 | 0 |
    | Parakeet (packed, multicore) | 32-core CPU | 463.677 | 0.000 | 463.677 | 0 | 0 |
    | Parakeet (packed, 1T) | 32-core CPU | 381.491 | 0.000 | 381.491 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 130.192 | 0.000 | 130.192 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.894 | Not run on this backend | 1.137 | — |
| Parakeet (list[str] to abundance) | 32.469 | 18.370 | 1.126 | 0.705 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 6.684 | — | 0.637 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 117.405 | — | 0.637 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 78.626 | — | 0.568 |
| Numba (parallel EC + EM) | — | 9.793 | — | 3.977 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to abundance) | A100 | 816.813 | 276.286 | 1,093.099 | 1 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 852.260 | 208.699 | 1,060.959 | 11 | 0 |
    | Parakeet (rolling EC + EM, multicore) | 32-core CPU | 628.063 | 0.000 | 628.063 | 0 | 0 |
    | Parakeet (k-mer + EM, multicore) | 32-core CPU | 517.301 | 0.000 | 517.301 | 0 | 0 |
    | Parakeet (rolling EC + EM, 1T) | 32-core CPU | 482.383 | 0.000 | 482.383 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 680.411 | 0.000 | 680.411 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 24.020 | 1.791 | 2.852 | 1.111 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.722 | — | 1.432 |
| Parakeet (1T) | Not run on this backend | 21.585 | — | 0.024 |
| Numba (parallel, 32T) | — | 42.005 | — | 9.863 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,876.068 | — | 1.883 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (joint pipeline) | A100 | 1,776.201 | 684.144 | 2,460.345 | 0 | 0 |
    | Parakeet (par.parfor, 32T) | 32-core CPU | 1,318.421 | 0.000 | 1,318.421 | 0 | 0 |
    | Parakeet (1T) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,105.367 | 0.000 | 1,105.367 | 0 | 0 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/pandas_suite.py#L288)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.872 | 1.163 | 1.569 | 0.573 |
| Parakeet (pandas, dense keys) | 2.929 | 1.447 | 0.749 | 0.487 |
| Parakeet (SeriesGroupBy .agg) | 3.072 | 1.203 | 0.517 | 0.380 |
| Parakeet (pandas, dynamic keys) | 4.765 | 2.001 | 1.356 | 0.654 |
| Parakeet (direct pd.DataFrame) | 5.704 | 2.382 | 0.875 | 0.555 |
| pandas (eager) | — | 14.433 | — | 0.022 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy + scatter) | A100 | 1,095.732 | 202.559 | 1,298.291 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 546.331 | 192.605 | 738.937 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 506.157 | 0.942 | 507.100 | 7 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 798.002 | 540.163 | 1,338.165 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 797.612 | 59.426 | 857.037 | 22 | 0 |
    | Parakeet (NumPy + scatter) | 32-core CPU | 462.736 | 0.000 | 462.736 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 483.085 | 0.000 | 483.085 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 376.090 | 0.000 | 376.090 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 648.807 | 0.000 | 648.807 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 549.592 | 0.000 | 549.592 | 0 | 0 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.672 | 2.632 | 1.816 | 0.928 |
| Parakeet (direct pd.DataFrame) | 7.577 | 3.079 | 1.366 | 0.928 |
| pandas (eager) | — | 27.924 | — | 0.029 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,209.327 | 574.341 | 1,783.667 | 10 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,215.698 | 121.071 | 1,336.769 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 921.990 | 0.000 | 921.990 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 920.984 | 0.000 | 920.984 | 0 | 0 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.851 | 1.507 | 1.172 | 0.600 |
| Parakeet (direct pd.DataFrame) | 11.429 | 2.935 | 1.099 | 0.596 |
| pandas (eager) | — | 8.541 | — | 0.013 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 932.815 | 213.935 | 1,146.750 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,071.977 | 2.661 | 1,074.637 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 593.119 | 0.000 | 593.119 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 587.951 | 0.000 | 587.951 | 0 | 0 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.736 | 1.326 | 0.511 | 0.166 |
| Parakeet (direct pd.DataFrame) | 3.850 | 1.930 | 0.224 | 0.165 |
| pandas (eager) | — | 4.875 | — | 0.006 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 400.993 | 100.000 | 500.992 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 212.492 | 0.367 | 212.859 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 161.639 | 0.000 | 161.639 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 161.049 | 0.000 | 161.049 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.774 | 1.837 | 1.069 | 0.515 |
| Parakeet (direct pd.Series) | 5.109 | 2.067 | 0.511 | 0.447 |
| pandas (eager) | — | 22.270 | — | 0.031 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 435.029 | 617.492 | 1,052.521 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 432.915 | 62.828 | 495.743 | 4 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 509.893 | 0.000 | 509.893 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 440.705 | 0.000 | 440.705 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.670 | 4.325 | 0.905 | 0.269 |
| Parakeet (direct pd.Series) | 8.947 | 4.714 | 0.658 | 0.269 |
| pandas (eager) | — | 34.911 | — | 0.037 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 345.713 | 532.091 | 877.804 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 548.680 | 85.399 | 634.079 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 261.880 | 0.000 | 261.880 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 259.171 | 0.000 | 259.171 | 0 | 0 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.932 | 0.882 | 0.567 | 0.200 |
| Parakeet (direct pd.Series Arrow) | 3.179 | 0.951 | 0.297 | 0.201 |
| pandas (eager, object str) | — | 17.973 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.399 | — | 0.020 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 423.351 | 135.071 | 558.422 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 288.183 | 0.433 | 288.616 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 197.351 | 0.000 | 197.351 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 197.407 | 0.000 | 197.407 | 0 | 0 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.005 | 5.121 | 0.559 | 0.305 |
| Parakeet (direct pd.Series Float64) | 12.051 | 5.453 | 0.406 | 0.303 |
| pandas (eager) | — | 23.168 | — | 0.026 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 388.375 | 151.003 | 539.379 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 386.022 | 0.338 | 386.360 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 297.316 | 0.000 | 297.316 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 293.106 | 0.000 | 293.106 | 0 | 0 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.342 | 1.172 | 0.346 | 0.211 |
| Parakeet (direct pd.DataFrame) | 3.678 | 1.833 | 0.247 | 0.211 |
| pandas (eager) | — | 19.443 | — | 0.025 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 230.860 | 106.957 | 337.817 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 238.333 | 0.397 | 238.731 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 207.893 | 0.000 | 207.893 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 207.744 | 0.000 | 207.744 | 0 | 0 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 3.030 | 0.167 | 0.238 | 0.134 |
| Python class + NumPy (eager) | — | 2.738 | — | 0.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (@par.record class) | A100 | 157.965 | 72.677 | 230.641 | 0 | 0 |
    | Parakeet (@par.record class) | 32-core CPU | 132.665 | 0.000 | 132.665 | 0 | 0 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.463 | 2.046 | 0.210 | 0.112 |
| Parakeet (Alphabet LUT) | 3.339 | 0.757 | 0.198 | 0.109 |
| Parakeet (loop) | 2.837 | Not run on this backend | 0.209 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.280 | — | 0.147 |
| NumPy (broadcast) | — | 7.274 | — | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 136.072 | 58.041 | 194.113 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 135.361 | 56.215 | 191.577 | 0 | 0 |
    | Parakeet (loop) | A100 | 136.031 | 66.622 | 202.653 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 109.068 | 0.000 | 109.068 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 107.829 | 0.000 | 107.829 | 0 | 0 |
    | Parakeet (loop, 1T) | 32-core CPU | 145.706 | 0.000 | 145.706 | 0 | 0 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 3.029 | 0.290 | 1.651 | 0.894 |
| pandas (eager) | — | 0.362 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas inputs) | A100 | 1,212.141 | 408.817 | 1,620.958 | 13 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 892.366 | 0.000 | 892.366 | 0 | 0 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.010 | 0.469 | 0.277 | 0.158 |
| pandas (eager) | — | 1.363 | — | 0.003 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas inputs) | A100 | 210.745 | 59.945 | 270.691 | 1 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 156.216 | 0.000 | 156.216 | 0 | 0 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.534 | 1.015 | 0.333 | 0.155 |
| pandas (eager) | — | 5.594 | — | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native pandas input) | A100 | 218.778 | 106.606 | 325.384 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 152.096 | 0.000 | 152.096 | 0 | 0 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.487 | 0.772 | 0.546 | 0.383 |
| pandas (eager) | — | 3.441 | — | 0.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native categorical input) | A100 | 407.354 | 116.907 | 524.262 | 0 | 0 |
    | Parakeet (native categorical input) | 32-core CPU | 379.795 | 0.000 | 379.795 | 0 | 0 |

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
| Parakeet (NumPy broadcast) | 0.215 | 0.512 |
| Parakeet (comprehension) | 0.191 | 0.292 |
| Parakeet (par.* combinators) | 0.227 | 0.298 |
| Parakeet (par.map) | 0.232 | 0.291 |
| Parakeet (for loop) | 0.196 | 0.297 |
| Numba (parallel) | 0.042 | 0.888 |
| Faiss (IndexFlatL2) | 0.049 | 0.001 |
| SciPy (cKDTree) | 2.359 | 0.003 |
| scikit-learn (brute) | 3.445 | 0.010 |
| PyKeOps | 0.066 | 3.784 |
| PyTorch (cdist) | 67.925 | 0.065 |
| NumPy | 7.496 | 0.009 |
| JAX jit (blocked GEMM) | 1.330 | 0.103 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 409.142 | 0.000 | 409.142 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 290.034 | 0.000 | 290.034 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 296.659 | 0.000 | 296.659 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 288.924 | 0.000 | 288.924 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 295.773 | 0.000 | 295.773 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.055 | 0.839 |
| Parakeet (par.nn helpers) | 0.977 | 0.627 |
| Parakeet (comprehension) | 1.037 | 0.733 |
| Parakeet (par.* combinators) | 1.009 | 0.696 |
| Parakeet (for loop) | 0.588 | 0.207 |
| Numba (parallel) | 5.996 | 1.129 |
| PyKeOps | 5.999 | 3.856 |
| SciPy (cdist) | 1.295 | 0.004 |
| PyTorch (cdist) | 76.014 | 0.105 |
| NumPy | 8.089 | 0.009 |
| JAX jit (blocked GEMM) | 0.529 | 0.053 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 836.818 | 0.000 | 836.818 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 624.748 | 0.000 | 624.748 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 730.902 | 0.000 | 730.902 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 693.441 | 0.000 | 693.441 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 204.778 | 0.000 | 204.778 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.896 | 0.033 |
| Parakeet (comprehension) | 0.885 | 0.002 |
| Parakeet (par.* combinators) | 0.877 | 0.002 |
| Parakeet (par.map) | 0.875 | 0.001 |
| Parakeet (for loop) | 0.904 | 0.002 |
| Numba (parallel) | 3.395 | 0.004 |
| Faiss (IndexFlatL2) | 0.658 | 0.009 |
| SciPy (cKDTree) | 9.943 | 0.011 |
| scikit-learn (brute) | 104.306 | 0.108 |
| PyKeOps | 5.993 | 0.011 |
| PyTorch (cdist) | 92.576 | 0.060 |
| NumPy | 310.914 | 0.318 |
| JAX jit (blocked GEMM) | 3.259 | 0.062 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 30.567 | 0.000 | 30.567 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (par.map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.227 | 0.004 |
| Parakeet (par.nn helpers) | 3.224 | 0.004 |
| Parakeet (comprehension) | 3.255 | 0.004 |
| Parakeet (par.* combinators) | 3.226 | 0.004 |
| Parakeet (for loop) | 4.180 | 0.005 |
| Numba (parallel) | 11.986 | 0.010 |
| PyKeOps | 4.614 | 0.006 |
| SciPy (cdist) | 73.554 | 0.076 |
| PyTorch (cdist) | 100.272 | 0.150 |
| NumPy | 332.013 | 0.333 |
| JAX jit (blocked GEMM) | 4.115 | 0.104 |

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
| Parakeet (NumPy broadcast) | 1.346 | 0.603 |
| Parakeet (par.nn helpers) | 1.073 | 0.596 |
| Parakeet (par.* combinators) | 1.320 | 0.746 |
| PyTorch SDPA | 147.087 | 0.551 |
| NumPy | 26.999 | 0.059 |
| JAX jit (causal SDPA) | 0.952 | 0.106 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 599.722 | 0.000 | 599.722 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 593.074 | 0.000 | 593.074 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 742.990 | 0.000 | 742.990 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.686 | 0.401 |
| Parakeet (par.nn helpers) | 1.628 | 0.400 |
| Parakeet (par.* combinators) | 1.661 | 0.515 |
| PyTorch (cross_entropy) | 0.148 | 0.006 |
| NumPy | 5.997 | 0.013 |
| JAX jit (blocked logsumexp) | 2.025 | 0.141 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (NumPy broadcast) | 32-core CPU | 396.932 | 0.000 | 396.932 | 0 | 0 |
    | Parakeet (par.nn helpers) | 32-core CPU | 397.022 | 0.000 | 397.022 | 0 | 0 |
    | Parakeet (par.* combinators) | 32-core CPU | 511.947 | 0.000 | 511.947 | 0 | 0 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.460 | 0.251 |
| Parakeet (comprehension) | 0.457 | 0.237 |
| Parakeet (NumPy broadcast) | 0.459 | 0.247 |
| Parakeet (for loop) | 0.466 | 0.240 |
| Numba (parallel) | 0.144 | 1.506 |
| Numba (serial) | 0.295 | 0.301 |
| PyTorch (scatter_add) | 0.518 | 0.001 |
| NumPy | 0.731 | 0.001 |
| JAX jit (segment sum) | 0.424 | 0.059 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (par.* combinators) | 32-core CPU | 249.160 | 0.000 | 249.160 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 235.109 | 0.000 | 235.109 | 0 | 0 |
    | Parakeet (NumPy broadcast) | 32-core CPU | 244.686 | 0.000 | 244.686 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 237.558 | 0.000 | 237.558 | 0 | 0 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.54.2 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`63cce173fd49`](https://github.com/iskandr/parakeet/commit/63cce173fd49bf75d5d6c3f45b60198ab9cd0c78).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.54.2/benchmarks)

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
| Parakeet (planned) | 0.153 | 0.451 | 0.914 | 0.310 |
| Parakeet (source order) | 0.146 | 0.450 | 0.393 | 0.127 |
| JAX jit (factored) | 0.132 | 0.759 | 0.205 | 0.133 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 588.621 | 310.831 | 899.452 | 0 | 0 |
    | Parakeet (source order) | A100 | 386.279 | 0.500 | 386.779 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 200.970 | 0.000 | 200.970 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 124.142 | 0.000 | 124.142 | 0 | 0 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.143 | 0.390 | 0.660 | 0.210 |
| Parakeet (source order) | 0.900 | 0.209 | 0.505 | 0.116 |
| JAX jit (factored) | 0.139 | 0.118 | 0.150 | 0.040 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 311.575 | 343.252 | 654.827 | 0 | 0 |
    | Parakeet (source order) | A100 | 236.703 | 263.279 | 499.982 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 207.287 | 0.000 | 207.287 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 114.215 | 0.000 | 114.215 | 0 | 0 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.127 | 0.312 | 0.654 | 0.147 |
| Parakeet (source order) | 0.724 | 0.365 | 0.561 | 0.133 |
| JAX jit (factored) | 0.170 | 0.282 | 0.126 | 0.053 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 311.976 | 336.340 | 648.316 | 0 | 0 |
    | Parakeet (source order) | A100 | 244.741 | 311.972 | 556.713 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 144.934 | 0.000 | 144.934 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 131.209 | 0.000 | 131.209 | 0 | 0 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.253 | 0.551 | 1.268 | 0.129 |
| Parakeet (separate projections) | 0.240 | 0.559 | 1.896 | 0.128 |
| JAX jit (factored) | 0.317 | 3.949 | 6.170 | 0.064 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 392.448 | 771.219 | 1,163.667 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 448.521 | 1,436.323 | 1,884.844 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 125.623 | 0.000 | 125.623 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 125.238 | 0.000 | 125.238 | 0 | 0 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.128 | Not run on this backend | 0.393 | — |
| Parakeet (NVRTC) | 0.132 | Not run on this backend | 0.115 | — |
| JAX jit | 0.225 | 0.222 | 0.110 | 0.013 |
| Parakeet (CPU) | Not run on this backend | 0.247 | — | 0.254 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (PTX) | A100 | 206.576 | 183.224 | 389.800 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 15.005 | 97.403 | 112.408 | 0 | 0 |
    | Parakeet (CPU) | 32-core CPU | 252.255 | 0.000 | 252.255 | 0 | 0 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.469 | 2.067 | 0.980 | 0.553 |
| JAX jit (sorted segment reductions) | 0.596 | 5.309 | 0.351 | 0.198 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 627.631 | 337.288 | 964.919 | 0 | 0 |
    | Parakeet | 32-core CPU | 446.343 | 0.000 | 446.343 | 0 | 0 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.531 | 1.664 | 0.400 | 0.282 |
| JAX jit (rolling hyperplane JVP) | 2.921 | 4.565 | 0.163 | 0.194 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 225.512 | 165.920 | 391.432 | 0 | 0 |
    | Parakeet | 32-core CPU | 279.351 | 0.000 | 279.351 | 0 | 0 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.595 | 1.670 | 0.650 | 0.516 |
| JAX jit (rolling hyperplanes) | 3.320 | 1.621 | 0.171 | 0.141 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 429.998 | 203.493 | 633.490 | 0 | 0 |
    | Parakeet | 32-core CPU | 413.080 | 0.000 | 413.080 | 0 | 0 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.003 | 0.280 | 0.639 | 0.419 |
| Parakeet (Arrow input) | 1.856 | 0.792 | 0.456 | 0.258 |
| pandas Categorical | — | 0.064 | — | 0.000 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 586.472 | 34.291 | 620.763 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 313.364 | 129.493 | 442.857 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 315.280 | 0.000 | 315.280 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 254.949 | 0.000 | 254.949 | 0 | 0 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.130 | 0.251 | 0.216 | 0.105 |
| JAX jit (static dictionary) | 0.141 | 0.088 | 0.220 | 0.132 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 141.144 | 72.309 | 213.453 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 103.377 | 0.000 | 103.377 | 0 | 0 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.220 | 0.538 | 0.462 | 0.313 |
| JAX jit (packed gather) | 0.131 | 0.272 | 0.105 | 0.051 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 371.646 | 75.521 | 447.167 | 0 | 0 |
    | Parakeet | 32-core CPU | 209.175 | 0.000 | 209.175 | 0 | 0 |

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
| Parakeet | 0.483 | 0.919 | 2.603 | 0.296 |
| PyTorch matmul | 0.046 | 42.949 | 0.000 | 0.043 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 624.589 | 1,766.201 | 2,390.790 | 0 | 0 |
    | Parakeet | 32-core CPU | 293.869 | 0.000 | 293.869 | 0 | 0 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.504 | 0.644 | 1.844 | 0.562 |
| PyTorch matmul | 0.071 | 9.907 | 0.000 | 0.010 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 652.333 | 1,184.028 | 1,836.360 | 0 | 0 |
    | Parakeet | 32-core CPU | 560.131 | 0.000 | 560.131 | 0 | 0 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.498 | 1.108 | 2.525 | 0.213 |
| PyTorch matmul | 0.038 | 0.553 | 0.000 | 0.008 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 322.155 | 2,030.286 | 2,352.441 | 0 | 0 |
    | Parakeet | 32-core CPU | 210.639 | 0.000 | 210.639 | 0 | 0 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.506 | 0.445 | 1.671 | 0.409 |
| PyTorch matmul | 0.079 | 0.118 | 0.000 | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 352.517 | 1,311.592 | 1,664.110 | 0 | 0 |
    | Parakeet | 32-core CPU | 407.615 | 0.000 | 407.615 | 0 | 0 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 5.157 | 1.392 | 0.006 | 0.368 |
| PyTorch eager | 0.483 | 1.819 | 0.001 | 0.002 |
| torch.compile | 0.580 | 0.475 | 1.348 | 1.794 |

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
| Parakeet (native module) | 10.129 | 19.364 | 9.911 | 5.062 |
| PyTorch eager | 7.212 | 11.825 | 0.008 | 0.018 |
| torch.compile | 2.967 | 7.598 | 11.426 | 5.043 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 1,569.251 | 1,569.251 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.528 | 0.674 | 3.627 | 0.895 |
| PyTorch eager | 0.072 | 0.135 | 0.106 | 0.028 |
| torch.compile | 0.182 | 0.262 | 6.714 | 14.476 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,902.001 | 624.338 | 3,526.339 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 561.430 | 0.000 | 561.430 | 0 | 0 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.564 | 1.180 | 3.560 | 0.596 |
| xarray with CuPy | 0.695 | — | 0.384 | — |
| xarray with NumPy | — | 5.472 | — | 0.007 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 499.022 | 330.481 | 829.503 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 481.573 | 0.000 | 481.573 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.795 | 1.105 | 0.689 | 0.455 |
| xarray with CuPy | 1.017 | — | 0.154 | — |
| xarray with NumPy | — | 7.899 | — | 0.018 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 387.826 | 292.076 | 679.901 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 450.752 | 0.000 | 450.752 | 0 | 0 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.275 | 1.008 | 0.506 | 0.269 |
| CuPy sparse | 0.721 | — | 10.473 | — |
| SciPy sparse | — | 6.325 | — | 0.007 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 331.805 | 168.450 | 500.255 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 265.082 | 0.000 | 265.082 | 0 | 0 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.312 | 0.431 | 0.581 | 0.324 |
| CuPy | 2.239 | — | 7.318 | — |
| Parakeet (Arrow batch to result) | 2.245 | 1.277 | 0.003 | 0.001 |
| NumPy | — | 0.643 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 337.683 | 234.419 | 572.101 | 1 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 318.724 | 0.000 | 318.724 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.936 | 5.562 | 4.164 | 0.733 |
| CuPy | 1.174 | — | 1.246 | — |
| NumPy | — | 3.647 | — | 0.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 785.011 | 193.035 | 978.046 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 622.779 | 0.000 | 622.779 | 0 | 0 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.659 | 0.369 | 2.352 | 0.740 |
| CuPy | 1.135 | — | 1.980 | — |
| NumPy | — | 3.424 | — | 0.004 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,193.243 | 1,137.379 | 2,330.622 | 0 | 0 |
    | Parakeet | 32-core CPU | 636.678 | 0.000 | 636.678 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.391 | 0.389 | 0.799 | 0.681 |
| CuPy | 0.650 | — | 1.278 | — |
| NumPy | — | 0.679 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 465.316 | 326.429 | 791.744 | 0 | 0 |
    | Parakeet | 32-core CPU | 678.797 | 0.000 | 678.797 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.264 | 0.441 | 1.295 | 0.478 |
| CuPy | 0.399 | — | 0.357 | — |
| NumPy | — | 0.441 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,167.601 | 121.988 | 1,289.589 | 3 | 0 |
    | Parakeet | 32-core CPU | 475.469 | 0.000 | 475.469 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.399 | 0.808 | 1.038 | 0.803 |
| CuPy | 1.099 | — | 0.113 | — |
| NumPy | — | 1.267 | — | 0.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 601.949 | 428.421 | 1,030.370 | 5 | 0 |
    | Parakeet | 32-core CPU | 800.837 | 0.000 | 800.837 | 0 | 0 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.251 | 0.170 | 1.121 | 0.250 |
| CuPy | 0.163 | — | 0.298 | — |
| NumPy | — | 0.429 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 341.863 | 679.732 | 1,021.595 | 0 | 0 |
    | Parakeet | 32-core CPU | 247.881 | 0.000 | 247.881 | 0 | 0 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.346 | 0.037 | 0.244 | 0.117 |
| RDKit bulk (CPU) | 0.035 | 0.023 | 0.000 | 0.000 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 161.677 | 79.128 | 240.805 | 0 | 0 |
    | Parakeet | 32-core CPU | 115.516 | 0.000 | 115.516 | 0 | 0 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.987 | 7.664 | 0.013 | 0.008 |
| RDKit parse and bulk (CPU) | 7.579 | 4.897 | 0.008 | 0.005 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.54.2/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.281 | 0.337 | 0.634 | 0.388 |
| JAX ragged_dot | 0.239 | 2.833 | 3.957 | 0.069 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 471.318 | 149.828 | 621.146 | 0 | 0 |
    | Parakeet | 32-core CPU | 285.625 | 0.000 | 285.625 | 0 | 0 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.245 | 0.196 | 0.257 | 0.153 |
| CuPy | 0.546 | — | 0.696 | — |
| NumPy | — | 1.484 | — | 0.002 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 183.986 | 68.620 | 252.606 | 0 | 0 |
    | Parakeet | 32-core CPU | 151.107 | 0.000 | 151.107 | 0 | 0 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.216 | 0.170 | 0.229 | 0.122 |
| CuPy | 0.353 | — | 0.211 | — |
| NumPy | — | 0.693 | — | 0.001 |

??? note "Compilation during the first call"

    These times are included in the first call. Overlapping work counts once.
    Kernel hits reuse loaded CUDA functions. Binary hits reuse files from the CUDA disk cache.

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 157.903 | 67.675 | 225.577 | 0 | 0 |
    | Parakeet | 32-core CPU | 120.179 | 0.000 | 120.179 | 0 | 0 |

<!-- end measurements -->
