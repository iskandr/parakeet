# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.30 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.30) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.564 | 457.118 | 1.001 | 1.109 |
| Parakeet (comprehension) | 29.543 | 456.478 | 0.279 | 0.781 |
| Parakeet (par.* combinators) | 31.446 | 412.997 | 0.722 | 0.713 |
| Parakeet (par.map) | 29.553 | 455.078 | 0.281 | 0.745 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.304 | — | 0.217 | — |
| torch.compile | 17.322 | — | 4.947 | — |
| torch.compile (broadcast) | 73.852 | — | 6.713 | — |
| JAX jit | 130.073 | — | 0.338 | — |
| JAX jit (blocked GEMM) | 24.752 | 745.761 | 2.015 | 0.866 |
| Faiss (IndexFlatL2) | 18.291 | 107.633 | 0.088 | 0.116 |
| PyKeOps | 42.623 | 952.107 | 0.157 | 5.468 |
| Numba (parallel) | — | 1,195.443 | — | 2.128 |
| SciPy (cKDTree) | — | 2,193.579 | — | 2.515 |
| scikit-learn (brute) | — | 7,480.897 | — | 7.491 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

The scaling sweep keeps queries and feature width fixed and verifies the exact neighbor indices. The raw A100 results also record kernel launches, transfers and temporary-buffer sizes.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.839 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.432 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.900 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.490 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.280 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.674 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.241 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.700 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 112.054 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.001 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.013 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.823 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.397 | 2,425.853 | 1.885 | 2.861 |
| Parakeet (par.nn helpers) | 68.516 | 2,424.273 | 0.335 | 2.637 |
| Parakeet (comprehension) | 68.406 | 2,425.077 | 0.980 | 2.660 |
| Parakeet (par.* combinators) | 68.374 | 2,422.861 | 0.336 | 2.632 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.663 | — | 0.089 | — |
| torch.compile | 34.385 | — | 3.483 | — |
| torch.compile (broadcast) | 91.080 | — | 2.993 | — |
| JAX jit | 148.823 | — | 7.776 | — |
| JAX jit (blocked GEMM) | 48.985 | 2,881.312 | 1.282 | 3.513 |
| PyKeOps | 46.476 | 1,849.497 | 0.136 | 6.212 |
| Numba (parallel) | — | 1,873.504 | — | 3.035 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.060 | 355.300 | 2.792 | 0.960 |
| Parakeet (par.nn helpers) | 19.938 | 354.899 | 0.245 | 0.946 |
| Parakeet (par.* combinators) | 14.865 | 379.263 | 2.652 | 1.043 |
| CuPy | 123.191 | — | 4.263 | — |
| PyTorch SDPA | 12.470 | 80,831.264 | 0.055 | 84.279 |
| torch.compile | 12.505 | — | 0.104 | — |
| JAX jit | 22.315 | — | 2.983 | — |
| JAX jit (causal SDPA) | 22.403 | 1,158.104 | 0.505 | 1.185 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.645 | 3.664 | 0.404 | 0.231 |
| Parakeet (comprehension) | 13.328 | 3.469 | 0.344 | 0.231 |
| Parakeet (NumPy broadcast) | 13.338 | 3.492 | 0.263 | 0.221 |
| Parakeet (for loop) | 13.327 | 3.597 | 0.297 | 0.218 |
| CuPy | 26.329 | — | 0.815 | — |
| PyTorch (scatter_add) | 26.354 | 48.533 | 0.065 | 0.049 |
| torch.compile | 13.214 | — | 0.863 | — |
| JAX jit | 13.157 | — | 0.155 | — |
| JAX jit (segment sum) | 25.364 | 53.137 | 0.144 | 0.120 |
| Numba (parallel) | — | 3.319 | — | 1.886 |
| Numba (serial) | — | 31.546 | — | 0.280 |
| NumPy | — | 90.127 | — | 0.091 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 109.946 | Not run on this backend | 1.349 | — |
| Parakeet (BFS->DFS, CUDA) | 119.736 | Not run on this backend | 1.155 | — |
| XGBoost (CUDA hist, 1 tree) | 5.499 | — | 0.067 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 12.501 | — | 0.706 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 8.230 | — | 0.820 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.574 | — | 0.659 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 8.274 | — | 0.941 |
| scikit-learn (HistGB) | — | 35.360 | — | 0.072 |
| LightGBM (1 tree) | — | 3.661 | — | 0.023 |
| XGBoost (hist, 1 tree) | — | 2.483 | — | 0.011 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 66.753 | Not run on this backend | 0.074 | — |
| Parakeet (BFS->DFS, CUDA) | 72.122 | Not run on this backend | 0.074 | — |
| XGBoost (CUDA hist, 1 tree) | 6.682 | — | 0.024 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 5.267 | — | 0.006 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.323 | — | 0.005 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 5.518 | — | 0.006 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.368 | — | 0.004 |
| scikit-learn (HistGB) | — | 37.189 | — | 0.058 |
| LightGBM (1 tree) | — | 5.468 | — | 0.023 |
| XGBoost (hist, 1 tree) | — | 2.070 | — | 0.009 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.499 | 1,111.756 | 1.622 | 1.298 |
| Parakeet (par.nn helpers) | 37.495 | 1,171.150 | 0.232 | 1.311 |
| Parakeet (par.* combinators) | 37.377 | 1,168.650 | 0.533 | 1.349 |
| CuPy | 74.996 | — | 0.566 | — |
| PyTorch (cross_entropy) | 21.468 | 570.562 | 0.022 | 0.617 |
| torch.compile | 11.678 | — | 1.658 | — |
| JAX jit | 15.568 | — | 4.588 | — |
| JAX jit (blocked logsumexp) | 21.419 | 929.436 | 0.716 | 0.995 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.384 | 25.261 | 0.420 | 0.114 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.263 | 17.919 | 8.148 | 7.247 | 4.9e-08 | 6.6e-08 | 131 |
| Parakeet par.nn.Module FP32 | 2.285 | 18.542 | 4.365 | 5.449 | 4.4e-08 | 7.4e-08 | 110 |
| Parakeet NumPy functional TF32 | 2.372 | Not run on this backend | 9.652 | — | 7.5e-05 | — | 123 |
| Parakeet par.nn.Module TF32 | 2.154 | Not run on this backend | 6.166 | — | 7.5e-05 | — | 112 |
| torch.compile FP32 | 2.446 | 33.146 | 11.191 | 22.186 | 6.1e-08 | 6.4e-08 | — |
| torch.compile TF32 | 2.522 | — | 3.987 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.629 | — | 7.158 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.462 | 19.617 | 15.013 | 0.849 | 1.2e-07 | 1e-07 | — |
| JAX jit TF32 | 1.953 | — | 5.132 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.200 | 176.597 | 0.024 | 0.363 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.823 | 185.755 | 8.168 | 9.313 | 1.5e-07 | 2.1e-07 | 209 |
| Parakeet par.nn.Module FP32 | 12.146 | 171.259 | 5.630 | 8.482 | 1.6e-07 | 2.3e-07 | 191 |
| Parakeet NumPy functional TF32 | 6.875 | Not run on this backend | 8.149 | — | 7.9e-05 | — | 221 |
| Parakeet par.nn.Module TF32 | 6.621 | Not run on this backend | 6.331 | — | 7.9e-05 | — | 203 |
| torch.compile FP32 | 8.540 | 120.805 | 8.613 | 8.225 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.984 | — | 6.588 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.049 | — | 7.544 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.757 | 171.108 | 23.838 | 0.845 | 1.7e-07 | 1.8e-07 | — |
| JAX jit TF32 | 5.392 | — | 6.768 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.103 | 599.495 | 0.055 | 1.329 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 56.420 | 705.041 | 7.417 | 12.695 | 1.8e-07 | 1.6e-07 | 285 |
| Parakeet par.nn.Module FP32 | 54.779 | 701.872 | 7.341 | 12.256 | 1.7e-07 | 1.6e-07 | 260 |
| Parakeet NumPy functional TF32 | 23.617 | Not run on this backend | 8.253 | — | 8.1e-05 (4 outlier leaves) | — | 309 |
| Parakeet par.nn.Module TF32 | 22.829 | Not run on this backend | 7.179 | — | 8.2e-05 (5 outlier leaves) | — | 284 |
| torch.compile FP32 | 44.600 | 605.930 | 11.053 | 11.363 | 1.8e-07 | 1e-07 | — |
| torch.compile TF32 | 14.964 | — | 9.157 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 16.106 | — | 8.402 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.819 | 679.153 | 24.545 | 1.532 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.629 | — | 7.596 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.30/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.165 | 0.466 |
| Parakeet TF32 PTX | 6.167 | 13.741 |
| Parakeet TF32 NVRTC | 6.821 | 11.885 |
| Parakeet TF32 nvcc | 7.516 | 11.548 |
| torch.compile FP32 | 10.072 | 1.529 |
| torch.compile TF32 | 3.734 | 0.516 |
| torch.compile SDPA TF32 | 3.833 | 0.476 |
| JAX jit FP32 | 10.904 | 22.170 |
| JAX jit TF32 | 5.812 | 6.638 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.702 | 1,537.696 | 0.510 | 2.600 |
| Parakeet (2D comprehension) | 24.652 | 1,484.853 | 0.276 | 1.648 |
| PyTorch (CUDA eager) | 301.738 | — | 0.349 | — |
| PyTorch (CUDA torch.compile) | 16.269 | — | 73.877 | — |
| JAX (CUDA jit) | 20.659 | — | 4.263 | — |
| Numba (parallel) | — | 749.042 | — | 1.325 |
| PyTorch (shifted stencil) | — | 10,931.189 | — | 10.782 |
| JAX (jit shifted stencil) | — | 1,402.954 | — | 1.977 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 27.839 | 1,087.493 | 1.996 | 1.697 |
| Parakeet (online parfor, O(N) mem) | 848.820 | 1,650.060 | 1.290 | 2.202 |
| PyTorch (CUDA eager) | 46.689 | — | 0.238 | — |
| PyTorch (CUDA torch.compile) | 16.367 | — | 18.542 | — |
| JAX (CUDA jit) | 12.522 | — | 4.177 | — |
| SciPy (cdist + logsumexp) | — | 10,154.689 | — | 10.182 |
| Numba (parallel online) | — | 815.872 | — | 2.211 |
| PyTorch (cdist + logsumexp) | — | 1,881.912 | — | 1.877 |
| JAX (jit + logsumexp) | — | 644.473 | — | 0.872 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.790 | 508.178 | 0.233 | 0.645 |
| Parakeet (NumPy vectorized) | 10.401 | 524.251 | 0.483 | 0.840 |
| PyTorch (CUDA eager) | 870.415 | — | 0.871 | — |
| JAX (CUDA jit) | 34.472 | — | 0.150 | — |
| NumPy (vectorized RK4) | — | 23,498.876 | — | 24.198 |
| Numba (parallel) | — | 510.558 | — | 1.029 |
| PyTorch (vectorized RK4) | — | 6,147.747 | — | 5.224 |
| JAX (jit + fori_loop) | — | 3,790.676 | — | 3.750 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 812.422 | 128.932 | 1.369 | 0.456 |
| Parakeet (par.value_and_grad) | 67.668 | 631.895 | 0.707 | 0.899 |
| Parakeet (closed-form grad) | 67.868 | 608.377 | 0.595 | 0.816 |
| PyTorch (CUDA autograd) | 35.328 | — | 0.124 | — |
| JAX (CUDA jit + value_and_grad) | 31.265 | — | 0.340 | — |
| NumPy (vectorized GD) | — | 628.245 | — | 0.630 |
| Numba (parallel) | — | 96.665 | — | 1.075 |
| PyTorch (autograd GD) | — | 4,518.165 | — | 3.738 |
| JAX (jit + value_and_grad) | — | 2,127.834 | — | 2.260 |
| scikit-learn (L-BFGS solver) | — | 226.158 | — | 0.194 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.220 | 15.322 | 0.279 | 0.519 |
| JAX (sorted segment sum) | 6.538 | — | 0.148 | — |
| Parakeet (comprehension) | Not run on this backend | 15.101 | — | 0.215 |
| Parakeet (loop, 1T) | Not run on this backend | 15.471 | — | 0.238 |
| SciPy (scipy.sparse CSR) | — | 38.727 | — | 0.040 |
| Numba (parallel) | — | 13.622 | — | 0.683 |
| PyTorch (sparse CSR mm) | — | 15.936 | — | 0.034 |
| JAX (jit segment_sum) | — | 131.414 | — | 0.301 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.220 | 1.506 | 0.311 | 0.191 |
| JAX (batched anti-diagonals) | 3.673 | — | 0.120 | — |
| Parakeet (loop, 1T) | Not run on this backend | 29.226 | — | 0.210 |
| Numba (parallel) | — | 0.955 | — | 0.760 |
| NumPy (anti-diagonal batched) | — | 906.269 | — | 0.907 |
| PyTorch (anti-diagonal batched) | — | 109.747 | — | 0.113 |
| JAX (vmap + lax.scan) | — | 42.021 | — | 0.285 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.391 | 1.759 | 0.360 | 0.214 |
| JAX (jit + lax.scan) | 3.603 | 34.566 | 0.118 | 0.181 |
| NumPy (batched vectorized) | — | 346.677 | — | 0.360 |
| Numba (parallel) | — | 1.017 | — | 1.249 |
| PyTorch (batched vectorized) | — | 39.243 | — | 0.050 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.496 | 2.982 | 0.420 | 1.414 |
| Parakeet (par.map) | 0.481 | Not run on this backend | 0.241 | — |
| Parakeet (comprehension) | 0.492 | 3.131 | 0.223 | 0.149 |
| PyTorch (torch.compile) | 0.128 | — | 2.292 | — |
| PyTorch (eager) | 0.660 | — | 0.054 | — |
| JAX (jit) | 0.282 | — | 0.148 | — |
| Parakeet (par operators) | Not run on this backend | 3.180 | — | 0.159 |
| Parakeet (loop, 1T) | Not run on this backend | 3.252 | — | 0.154 |
| NumPy (broadcast) | — | 55.151 | — | 0.069 |
| Numba (parallel) | — | 1.438 | — | 0.658 |
| Numba (1T) | — | 70.782 | — | 0.242 |
| PyTorch (CPU) | — | 800.363 | — | 0.864 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.159 | Not run on this backend | 0.197 | — |
| Parakeet (comprehension) | 0.162 | 2.997 | 0.222 | 0.144 |
| JAX (jit) | 4.258 | — | 0.098 | — |
| Parakeet (par operators) | Not run on this backend | 3.013 | — | 0.148 |
| Parakeet (loop, 1T) | Not run on this backend | 74.833 | — | 0.200 |
| NumPy (vectorized) | — | 792.527 | — | 0.567 |
| Numba (parallel) | — | 4.982 | — | 0.427 |
| Numba (1T) | — | 68.053 | — | 0.204 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.381 | Not run on this backend | 0.414 | — |
| Parakeet (NumPy) | 0.383 | 0.795 | 0.396 | 0.170 |
| Parakeet (comprehension) | 0.381 | 0.755 | 0.409 | 0.178 |
| PyTorch (torch.compile) | 0.482 | — | 0.990 | — |
| JAX (jit) | 0.451 | — | 1.694 | — |
| Parakeet (par operators) | Not run on this backend | 0.750 | — | 0.170 |
| Parakeet (loop, 1T) | Not run on this backend | 12.872 | — | 0.233 |
| NumPy (broadcast) | — | 694.096 | — | 0.694 |
| Numba (parallel) | — | 1.379 | — | 0.364 |
| PyTorch (broadcast) | — | 226.886 | — | 0.224 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.483 | 5.374 | 0.323 | 0.267 |
| Parakeet (par.parfor) | 0.460 | Not run on this backend | 0.259 | — |
| Parakeet (comprehension) | 0.644 | 10.914 | 0.365 | 0.267 |
| PyTorch (torch.compile) | 0.278 | — | 2.609 | — |
| JAX (jit) | 2.074 | — | 0.061 | — |
| Parakeet (par operators) | Not run on this backend | 9.046 | — | 0.227 |
| Parakeet (loop, 1T) | Not run on this backend | 12.169 | — | 0.208 |
| NumPy (slicing) | — | 19.786 | — | 0.020 |
| Numba (parallel) | — | 1.188 | — | 0.330 |
| PyTorch (conv2d) | — | 153.917 | — | 0.158 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.431 | Not run on this backend | 0.371 | — |
| JAX (associative_scan) | 0.784 | — | 1.277 | — |
| Parakeet (parallel scan) | Not run on this backend | 11.446 | — | 0.287 |
| Parakeet (SciPy lfilter) | Not run on this backend | 9.162 | — | 0.170 |
| Parakeet (1T) | Not run on this backend | 25.112 | — | 0.159 |
| SciPy (lfilter) | — | 51.613 | — | 0.054 |
| Numba (1T) | — | 18.606 | — | 0.109 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.569 | 10.134 | 0.740 | 0.404 |
| Parakeet (comprehension) | 1.461 | 10.034 | 0.625 | 0.397 |
| PyTorch (torch.compile) | 0.395 | — | 1.651 | — |
| JAX (jit) | 0.932 | — | 0.405 | — |
| Parakeet (loop, 1T) | Not run on this backend | 105.376 | — | 0.371 |
| NumPy (matmul + add.at) | — | 95.612 | — | 0.095 |
| Numba (parallel) | — | 6.668 | — | 2.179 |
| PyTorch (cdist + scatter) | — | 180.861 | — | 0.162 |
| scikit-learn (KMeans, 1 iter) | — | 37.711 | — | 0.067 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.30/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.479 | Not run on this backend | 0.421 | — |
| Parakeet (Biotite sequences to score) | 16.701 | 2.552 | 0.574 | 0.411 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.528 | — | 0.243 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.771 | — | 0.377 |
| Parakeet (traceback, 1T) | Not run on this backend | 11.640 | — | 0.426 |
| Biopython (C PairwiseAligner) | — | 13.201 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 18.000 | — | 0.019 |
| parasail (C SIMD) | — | 8.459 | — | 0.009 |
| Numba (parallel) | — | 0.274 | — | 1.012 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.872 | Not run on this backend | 0.687 | — |
| Parakeet (list[str] to result) | 4.006 | 1.227 | 0.513 | 0.240 |
| Parakeet (pandas Arrow strings to result) | 3.826 | 1.037 | 0.294 | 0.244 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.488 | — | 0.534 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.120 | — | 0.206 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.890 | — | 0.180 |
| edlib (C++ Myers) | — | 5.228 | — | 0.005 |
| rapidfuzz (C++ SIMD) | — | 4.015 | — | 0.004 |
| Numba (parallel) | — | 0.118 | — | 1.655 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.295 | Not run on this backend | 1.356 | — |
| PyTorch (torch.compile float32) | 0.747 | — | 1.958 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 20.195 | — | 1.640 |
| Parakeet (tiled, 1T) | Not run on this backend | 21.432 | — | 0.405 |
| Parakeet (naive loop, 1T) | Not run on this backend | 15.476 | — | 0.151 |
| RDKit (C++ BulkTanimoto) | — | 231.269 | — | 0.229 |
| Numba (parallel) | — | 0.580 | — | 0.571 |
| SciPy (cdist jaccard) | — | 6,589.197 | — | 6.588 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.780 | Not run on this backend | 3.827 | — |
| Parakeet (comprehension) | 1.153 | Not run on this backend | 3.926 | — |
| Parakeet (Biotite atoms to result) | 1.644 | Not run on this backend | 3.776 | — |
| PyTorch (batched SVD) | 1.558 | 4.892 | 0.668 | 0.015 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.655 | — | 2.143 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.601 | — | 1.951 |
| Parakeet (naive loop, 1T) | Not run on this backend | 7.921 | — | 1.600 |
| NumPy (batched SVD) | — | 20.169 | — | 0.021 |
| Biotite (batched f32) | — | 18.652 | — | 0.019 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.213 | — | 2.092 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.351 | Not run on this backend | 0.237 | — |
| PyTorch (scatter_add) | 0.827 | — | 0.028 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 14.216 | — | 0.230 |
| Parakeet (scatter, 1T) | Not run on this backend | 13.273 | — | 0.163 |
| Parakeet (naive loop, 1T) | Not run on this backend | 15.890 | — | 0.161 |
| NumPy (6× bincount) | — | 23.207 | — | 0.025 |
| Numba (1T) | — | 5.988 | — | 0.180 |
| Numba (parallel) | — | 42.304 | — | 1.734 |
| PyTorch (scatter) | — | 17.922 | — | 0.016 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.115 | 1.622 | 0.531 | 0.294 |
| Parakeet (par.parfor) | 0.109 | 0.815 | 0.320 | 0.201 |
| Parakeet (NumPy) | 0.346 | 4.490 | 1.276 | 1.137 |
| Parakeet (Biotite atoms to result) | 1.574 | Not run on this backend | 5.206 | — |
| PyTorch (torch.compile) | 0.076 | — | 1.370 | — |
| JAX (jit) | 0.239 | — | 0.334 | — |
| Parakeet (loop, 1T) | Not run on this backend | 9.164 | — | 0.194 |
| NumPy (broadcast) | — | 21.916 | — | 0.026 |
| Biotite (dihedral) | — | 26.858 | — | 0.027 |
| Numba (parallel) | — | 0.243 | — | 0.657 |
| PyTorch (vectorized) | — | 10.499 | — | 0.012 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 5.203 | — | 4.780 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.482 | Not run on this backend | 0.383 | — |
| Parakeet (filter_pairs) | 2.909 | Not run on this backend | 0.448 | — |
| Parakeet (Biotite atoms to result) | 5.153 | 2.559 | 0.346 | 0.240 |
| PyTorch (cdist + nonzero) | 0.836 | — | 0.035 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.146 | — | 0.636 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.437 | — | 0.212 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.037 | — | 0.208 |
| Parakeet (loop, 1T) | Not run on this backend | 15.136 | — | 0.203 |
| SciPy (cKDTree.query_pairs) | — | 4.537 | — | 0.005 |
| Biotite (CellList) | — | 5.990 | — | 0.007 |
| Numba (parallel O(N^2)) | — | 1.253 | — | 0.867 |
| SciPy (cdist full matrix) | — | 80.116 | — | 0.083 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 105.190 | 98.953 | 0.631 | 0.420 |
| Parakeet (FASTQ text pairs to result) | 149.330 | 93.283 | 0.670 | 0.415 |
| Parakeet (read comprehension) | Not run on this backend | 95.945 | — | 0.479 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 148.446 | — | 0.440 |
| Numba (parallel rolling) | — | 428.479 | — | 3.183 |
| Biotite (KmerAlphabet) | — | 4,902.310 | — | 8.274 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.855 | Not run on this backend | 0.760 | — |
| Parakeet (list[str] to result) | 7.527 | 2.583 | 0.245 | 0.147 |
| Parakeet (packed, multicore) | Not run on this backend | 0.716 | — | 0.450 |
| Parakeet (packed, 1T) | Not run on this backend | 7.317 | — | 0.370 |
| Numba (same unitig scoring, parallel) | — | 0.234 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 13.023 | Not run on this backend | 0.787 | — |
| Parakeet (list[str] to abundance) | 52.299 | 45.105 | 1.011 | 0.627 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 7.975 | — | 0.543 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 112.948 | — | 0.553 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 66.573 | — | 0.478 |
| Numba (parallel EC + EM) | — | 8.856 | — | 3.534 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.461 | 3.182 | 1.992 | 0.807 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 2.281 | — | 1.314 |
| Parakeet (1T) | Not run on this backend | 21.166 | — | 0.025 |
| Numba (parallel, 32T) | — | 8.650 | — | 9.354 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,463.340 | — | 1.469 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.355 | 1.258 | 0.705 | 0.545 |
| Parakeet (pandas, dense keys) | 1.382 | 1.810 | 0.448 | 0.759 |
| Parakeet (SeriesGroupBy .agg) | 1.408 | 1.861 | 0.306 | 0.422 |
| Parakeet (pandas, dynamic keys) | 9.194 | 2.582 | 0.791 | 0.814 |
| Parakeet (direct pd.DataFrame) | 9.513 | 16.665 | 0.564 | 0.801 |
| pandas (eager) | — | 14.852 | — | 0.022 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 47.328 | 42.007 | 0.923 | 1.090 |
| Parakeet (direct pd.DataFrame) | 46.112 | 43.943 | 0.783 | 1.070 |
| pandas (eager) | — | 31.034 | — | 0.026 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 15.489 | 14.039 | 0.750 | 0.844 |
| Parakeet (direct pd.DataFrame) | 17.870 | 16.943 | 0.480 | 0.561 |
| pandas (eager) | — | 6.122 | — | 0.009 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.178 | 1.258 | 0.314 | 0.276 |
| Parakeet (direct pd.DataFrame) | 1.817 | 2.042 | 0.202 | 0.215 |
| pandas (eager) | — | 3.673 | — | 0.005 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.550 | 1.677 | 0.509 | 0.658 |
| Parakeet (direct pd.Series) | 7.930 | 1.941 | 0.375 | 0.419 |
| pandas (eager) | — | 17.439 | — | 0.027 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.218 | 4.316 | 0.504 | 0.418 |
| Parakeet (direct pd.Series) | 11.577 | 4.498 | 0.344 | 0.278 |
| pandas (eager) | — | 30.741 | — | 0.023 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.308 | 1.315 | 0.299 | 0.343 |
| Parakeet (direct pd.Series Arrow) | 1.542 | 1.616 | 0.200 | 0.206 |
| pandas (eager, object str) | — | 14.419 | — | 0.017 |
| pandas (eager, pyarrow str) | — | 14.641 | — | 0.017 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.210 | 7.918 | 0.389 | 0.489 |
| Parakeet (direct pd.Series Float64) | 7.953 | 8.973 | 0.407 | 0.301 |
| pandas (eager) | — | 22.061 | — | 0.024 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.069 | 1.849 | 0.255 | 0.220 |
| Parakeet (direct pd.DataFrame) | 1.771 | 2.522 | 0.189 | 0.201 |
| pandas (eager) | — | 19.267 | — | 0.025 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.003 | 0.231 | 0.188 | 0.182 |
| Python class + NumPy (eager) | — | 1.049 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.626 | 1.831 | 0.165 | 0.132 |
| Parakeet (Alphabet LUT) | 1.709 | 0.736 | 0.161 | 0.135 |
| Parakeet (loop) | 1.158 | Not run on this backend | 0.166 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.368 | — | 0.147 |
| NumPy (broadcast) | — | 10.101 | — | 0.011 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 14.830 | 1.129 | 0.951 | 0.979 |
| pandas (eager) | — | 0.335 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.147 | 0.786 | 0.216 | 0.180 |
| pandas (eager) | — | 0.686 | — | 0.001 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.535 | 1.587 | 0.246 | 0.234 |
| pandas (eager) | — | 3.095 | — | 0.006 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.145 | 1.515 | 0.275 | 0.301 |
| pandas (eager) | — | 2.504 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.304 | 0.563 |
| Parakeet (comprehension) | 0.308 | 0.278 |
| Parakeet (par.* combinators) | 0.291 | 0.285 |
| Parakeet (par.map) | 0.294 | 0.279 |
| Parakeet (for loop) | 0.302 | 0.283 |
| Numba (parallel) | 0.030 | 0.729 |
| Faiss (IndexFlatL2) | 0.043 | 0.003 |
| SciPy (cKDTree) | 4.848 | 0.006 |
| scikit-learn (brute) | 0.771 | 0.014 |
| PyKeOps | 0.052 | 4.369 |
| PyTorch (cdist) | 136.344 | 0.173 |
| NumPy | 6.374 | 0.010 |
| JAX jit (blocked GEMM) | 1.308 | 0.138 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.010 | 0.284 |
| Parakeet (par.nn helpers) | 1.024 | 0.210 |
| Parakeet (comprehension) | 1.019 | 0.232 |
| Parakeet (par.* combinators) | 1.018 | 0.210 |
| Parakeet (for loop) | 0.769 | 0.216 |
| Numba (parallel) | 0.090 | 1.096 |
| PyKeOps | 0.135 | 4.483 |
| SciPy (cdist) | 0.730 | 0.008 |
| PyTorch (cdist) | 136.537 | 0.151 |
| NumPy | 6.992 | 0.007 |
| JAX jit (blocked GEMM) | 0.905 | 0.074 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.236 | 0.002 |
| Parakeet (comprehension) | 1.262 | 0.003 |
| Parakeet (par.* combinators) | 1.124 | 0.002 |
| Parakeet (par.map) | 1.225 | 0.002 |
| Parakeet (for loop) | 1.140 | 0.002 |
| Numba (parallel) | 2.090 | 0.003 |
| Faiss (IndexFlatL2) | 0.577 | 0.007 |
| SciPy (cKDTree) | 8.828 | 0.012 |
| scikit-learn (brute) | 13.481 | 0.016 |
| PyKeOps | 1.708 | 0.006 |
| PyTorch (cdist) | 147.899 | 0.166 |
| NumPy | 184.144 | 0.195 |
| JAX jit (blocked GEMM) | 5.107 | 0.074 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.849 | 0.007 |
| Parakeet (par.nn helpers) | 4.869 | 0.005 |
| Parakeet (comprehension) | 4.800 | 0.006 |
| Parakeet (par.* combinators) | 4.828 | 0.005 |
| Parakeet (for loop) | 4.756 | 0.006 |
| Numba (parallel) | 3.264 | 0.004 |
| PyKeOps | 3.375 | 0.005 |
| SciPy (cdist) | 59.494 | 0.057 |
| PyTorch (cdist) | 152.595 | 0.171 |
| NumPy | 202.366 | 0.202 |
| JAX jit (blocked GEMM) | 8.295 | 0.082 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.931 | 0.589 |
| Parakeet (par.nn helpers) | 0.944 | 0.575 |
| Parakeet (par.* combinators) | 0.908 | 0.642 |
| PyTorch SDPA | 433.389 | 0.404 |
| NumPy | 5.550 | 0.060 |
| JAX jit (causal SDPA) | 2.292 | 0.080 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.078 | 0.266 |
| Parakeet (par.nn helpers) | 1.058 | 0.270 |
| Parakeet (par.* combinators) | 0.942 | 0.301 |
| PyTorch (cross_entropy) | 0.313 | 0.005 |
| NumPy | 1.856 | 0.002 |
| JAX jit (blocked logsumexp) | 2.567 | 0.100 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.494 | 0.225 |
| Parakeet (comprehension) | 0.426 | 0.230 |
| Parakeet (NumPy broadcast) | 0.505 | 0.217 |
| Parakeet (for loop) | 0.508 | 0.220 |
| Numba (parallel) | 0.114 | 1.886 |
| Numba (serial) | 0.205 | 0.257 |
| PyTorch (scatter_add) | 0.359 | 0.001 |
| NumPy | 0.619 | 0.001 |
| JAX jit (segment sum) | 0.599 | 0.075 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.30 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`22bc47e3bb44`](https://github.com/iskandr/parakeet/commit/22bc47e3bb44f7967228721c0f12e83ea4135f54).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-80GB | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |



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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.30/benchmarks)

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
| Parakeet (planned) | 0.135 | 0.302 | 0.696 | 0.406 |
| Parakeet (source order) | 0.125 | 0.317 | 0.281 | 0.131 |
| JAX jit (factored) | 0.196 | 0.428 | 0.176 | 0.076 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.078 | 0.346 | 0.483 | 0.144 |
| Parakeet (source order) | 0.821 | 0.281 | 0.360 | 0.126 |
| JAX jit (factored) | 0.166 | 0.123 | 0.158 | 0.039 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.082 | 0.218 | 0.477 | 0.160 |
| Parakeet (source order) | 0.899 | 0.517 | 0.386 | 0.152 |
| JAX jit (factored) | 0.171 | 0.330 | 0.123 | 0.049 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.200 | 0.530 | 0.917 | 0.146 |
| Parakeet (separate projections) | 0.200 | 0.531 | 1.280 | 0.139 |
| JAX jit (factored) | 0.347 | 1.925 | 3.578 | 0.045 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.078 | Not run on this backend | 0.197 | — |
| Parakeet (NVRTC) | 0.078 | Not run on this backend | 0.080 | — |
| JAX jit | 0.169 | 0.573 | 0.081 | 0.011 |
| Parakeet (CPU) | Not run on this backend | 0.266 | — | 0.294 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.287 | 2.534 | 0.749 | 0.615 |
| JAX jit (sorted segment reductions) | 0.585 | 4.043 | 0.352 | 0.291 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.402 | 1.713 | 0.306 | 0.265 |
| JAX jit (rolling hyperplane JVP) | 3.192 | 4.120 | 0.162 | 0.179 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.466 | 1.650 | 0.522 | 0.588 |
| JAX jit (rolling hyperplanes) | 2.811 | 1.363 | 0.185 | 0.210 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.835 | 0.997 | 0.420 | 0.420 |
| Parakeet (Arrow input) | 4.689 | 6.152 | 0.268 | 0.158 |
| pandas Categorical | — | 0.031 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.075 | 1.828 | 0.184 | 0.125 |
| JAX jit (static dictionary) | 0.207 | 0.223 | 0.074 | 0.073 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.106 | 0.733 | 0.370 | 0.417 |
| JAX jit (packed gather) | 0.180 | 0.555 | 0.095 | 0.070 |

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
| Parakeet | 0.256 | 0.819 | 1.905 | 0.200 |
| PyTorch matmul | 0.026 | 31.107 | 0.179 | 0.031 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.265 | 0.447 | 1.281 | 0.206 |
| PyTorch matmul | 0.029 | 5.762 | 0.001 | 0.006 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.265 | 0.809 | 1.759 | 0.188 |
| PyTorch matmul | 0.022 | 0.052 | 0.131 | 0.003 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.264 | 0.341 | 1.168 | 0.188 |
| PyTorch matmul | 0.028 | 0.043 | 0.001 | 0.004 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.996 | 1.827 | 0.005 | 0.323 |
| PyTorch eager | 0.216 | 8.535 | 0.003 | 0.004 |
| torch.compile | 0.227 | 0.356 | 1.134 | 1.599 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.353 | 108.366 | 5.597 | 7.545 |
| PyTorch eager | 3.445 | 24.150 | 0.004 | 0.026 |
| torch.compile | 1.611 | 23.360 | 3.393 | 3.112 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.310 | 3.062 | 2.188 | 0.694 |
| PyTorch eager | 0.047 | 0.224 | 0.084 | 0.025 |
| torch.compile | 0.060 | 0.166 | 2.831 | 3.295 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.340 | 1.942 | 2.672 | 0.665 |
| xarray with CuPy | 0.400 | — | 0.208 | — |
| xarray with NumPy | — | 2.818 | — | 0.006 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.827 | 1.388 | 0.536 | 1.308 |
| xarray with CuPy | 0.635 | — | 0.109 | — |
| xarray with NumPy | — | 6.927 | — | 0.011 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.195 | 1.889 | 0.373 | 0.244 |
| CuPy sparse | 0.386 | — | 7.369 | — |
| SciPy sparse | — | 5.066 | — | 0.007 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.326 | 1.042 | 0.412 | 0.275 |
| CuPy | 1.038 | — | 5.159 | — |
| Parakeet (Arrow batch to result) | 1.488 | 1.752 | 0.003 | 0.002 |
| NumPy | — | 0.359 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.190 | 10.722 | 3.078 | 0.739 |
| CuPy | 0.659 | — | 0.961 | — |
| NumPy | — | 3.217 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.068 | 0.547 | 1.459 | 0.797 |
| CuPy | 0.511 | — | 1.536 | — |
| NumPy | — | 5.680 | — | 0.005 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.282 | 0.693 | 0.563 | 0.511 |
| CuPy | 0.269 | — | 0.956 | — |
| NumPy | — | 0.493 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.117 | 0.626 | 1.109 | 0.408 |
| CuPy | 0.163 | — | 0.250 | — |
| NumPy | — | 0.329 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.288 | 1.142 | 0.694 | 0.664 |
| CuPy | 0.460 | — | 0.079 | — |
| NumPy | — | 0.946 | — | 0.001 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.114 | 0.296 | 0.786 | 0.209 |
| CuPy | 0.065 | — | 0.225 | — |
| NumPy | — | 0.262 | — | 0.000 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.171 | 0.107 | 0.192 | 0.134 |
| RDKit bulk (CPU) | 0.021 | 0.018 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.222 | 6.154 | 0.008 | 0.007 |
| RDKit parse and bulk (CPU) | 3.994 | 3.288 | 0.004 | 0.003 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.30/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.126 | 0.583 | 0.520 | 0.468 |
| JAX ragged_dot | 0.265 | 3.875 | 2.558 | 0.112 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.130 | 0.324 | 0.203 | 0.160 |
| CuPy | 0.232 | — | 0.544 | — |
| NumPy | — | 1.243 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.101 | 0.286 | 0.187 | 0.142 |
| CuPy | 0.141 | — | 0.161 | — |
| NumPy | — | 0.782 | — | 0.001 |

<!-- end measurements -->
