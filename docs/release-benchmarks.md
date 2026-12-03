# Release benchmarks

<a id="overview"></a>

Parakeet v1.43.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.43.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.711 | 481.639 | 0.822 | 1.614 |
| Parakeet (comprehension) | 29.521 | 435.256 | 0.726 | 0.966 |
| Parakeet (par.* combinators) | 31.526 | 356.970 | 0.550 | 0.743 |
| Parakeet (par.map) | 29.513 | 417.707 | 0.291 | 0.793 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.259 | — | 0.194 | — |
| torch.compile | 17.346 | — | 4.767 | — |
| torch.compile (broadcast) | 73.566 | — | 6.671 | — |
| JAX jit | 130.176 | — | 0.326 | — |
| JAX jit (blocked GEMM) | 24.595 | 688.049 | 2.020 | 0.929 |
| Faiss (IndexFlatL2) | 16.050 | 1,661.052 | 0.086 | 2.062 |
| PyKeOps | 42.586 | 1,213.574 | 0.156 | 7.563 |
| Numba (parallel) | — | 1,608.507 | — | 2.777 |
| SciPy (cKDTree) | — | 2,730.969 | — | 3.083 |
| scikit-learn (brute) | — | 10,172.870 | — | 10.254 |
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
| Parakeet (NumPy style) · untiled | 6.472 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.216 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.477 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.222 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.205 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.260 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.208 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.254 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.227 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.503 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.246 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.396 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.131 | 1,766.162 | 1.831 | 2.209 |
| Parakeet (par.nn helpers) | 68.218 | 1,773.456 | 0.328 | 2.035 |
| Parakeet (comprehension) | 67.868 | 1,791.809 | 0.978 | 2.098 |
| Parakeet (par.* combinators) | 68.157 | 1,802.669 | 0.327 | 2.096 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.601 | — | 0.093 | — |
| torch.compile | 34.334 | — | 3.510 | — |
| torch.compile (broadcast) | 90.797 | — | 2.975 | — |
| JAX jit | 148.462 | — | 7.737 | — |
| JAX jit (blocked GEMM) | 48.864 | 4,146.762 | 1.295 | 6.630 |
| PyKeOps | 46.378 | 2,426.673 | 0.133 | 8.896 |
| Numba (parallel) | — | 2,379.875 | — | 4.285 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.529 | 379.594 | 2.425 | 0.863 |
| Parakeet (par.nn helpers) | 19.469 | 399.106 | 0.246 | 0.831 |
| Parakeet (par.* combinators) | 19.720 | 412.368 | 0.302 | 1.081 |
| CuPy | 122.833 | — | 4.249 | — |
| PyTorch SDPA | 12.449 | 102,126.425 | 0.057 | 115.121 |
| torch.compile | 12.482 | — | 0.101 | — |
| JAX jit | 22.304 | — | 2.971 | — |
| JAX jit (causal SDPA) | 22.263 | 1,903.004 | 0.493 | 1.990 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.757 | 22.737 | 0.406 | 0.312 |
| Parakeet (comprehension) | 13.455 | 27.323 | 0.354 | 0.323 |
| Parakeet (NumPy broadcast) | 13.442 | 29.168 | 0.268 | 0.329 |
| Parakeet (for loop) | 13.441 | 27.762 | 0.312 | 0.321 |
| CuPy | 26.324 | — | 0.780 | — |
| PyTorch (scatter_add) | 26.326 | 67.869 | 0.064 | 0.123 |
| torch.compile | 13.199 | — | 0.858 | — |
| JAX jit | 13.057 | — | 0.153 | — |
| JAX jit (segment sum) | 25.280 | 63.922 | 0.141 | 0.148 |
| Numba (parallel) | — | 28.422 | — | 2.327 |
| Numba (serial) | — | 43.449 | — | 0.728 |
| NumPy | — | 123.078 | — | 0.123 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 90.080 | Not run on this backend | 1.846 | — |
| Parakeet (BFS->DFS, CUDA) | 91.074 | Not run on this backend | 1.607 | — |
| XGBoost (CUDA hist, 1 tree) | 6.958 | — | 0.141 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 12.956 | — | 0.598 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 9.668 | — | 0.858 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 14.100 | — | 0.732 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 9.698 | — | 0.990 |
| scikit-learn (HistGB) | — | 103.221 | — | 0.126 |
| LightGBM (1 tree) | — | 19.669 | — | 0.045 |
| XGBoost (hist, 1 tree) | — | 8.996 | — | 0.020 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 51.272 | Not run on this backend | 0.052 | — |
| Parakeet (BFS->DFS, CUDA) | 51.173 | Not run on this backend | 0.051 | — |
| XGBoost (CUDA hist, 1 tree) | 6.980 | — | 0.010 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 5.182 | — | 0.006 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.541 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 5.508 | — | 0.006 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.593 | — | 0.004 |
| scikit-learn (HistGB) | — | 83.246 | — | 0.099 |
| LightGBM (1 tree) | — | 19.401 | — | 0.040 |
| XGBoost (hist, 1 tree) | — | 9.159 | — | 0.019 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.567 | 2,248.003 | 1.385 | 2.482 |
| Parakeet (par.nn helpers) | 37.594 | 2,232.253 | 0.241 | 2.312 |
| Parakeet (par.* combinators) | 37.497 | 2,141.020 | 0.532 | 2.312 |
| CuPy | 74.782 | — | 0.553 | — |
| PyTorch (cross_entropy) | 19.343 | 748.235 | 0.022 | 0.805 |
| torch.compile | 11.612 | — | 1.644 | — |
| JAX jit | 14.285 | — | 4.190 | — |
| JAX jit (blocked logsumexp) | 21.352 | 1,796.002 | 0.705 | 1.723 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.727 | 96.807 | 0.445 | 0.180 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 76.119 | 45.071 | 9.123 | 9.265 | 1.1e-07 | 9.2e-08 | 72 |
| Parakeet par.nn.Module FP32 | 79.962 | 57.068 | 7.035 | 9.507 | 7.7e-08 | 1.2e-07 | 86 |
| Parakeet NumPy functional TF32 | 75.749 | Not run on this backend | 9.011 | — | 7.7e-05 | — | 95 |
| Parakeet par.nn.Module TF32 | 78.435 | Not run on this backend | 9.495 | — | 7.6e-05 | — | 94 |
| torch.compile FP32 | 2.560 | 76.208 | 11.055 | 25.448 | 6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.518 | — | 3.990 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.624 | — | 7.060 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.380 | 28.242 | 14.812 | 1.217 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.086 | — | 5.013 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.136 | 423.008 | 0.022 | 0.608 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 169.488 | 380.359 | 11.265 | 18.552 | 2.2e-07 | 2e-07 | 126 |
| Parakeet par.nn.Module FP32 | 174.972 | 439.065 | 7.234 | 17.774 | 2.4e-07 | 2.2e-07 | 148 |
| Parakeet NumPy functional TF32 | 147.732 | Not run on this backend | 18.650 | — | 7.9e-05 | — | 142 |
| Parakeet par.nn.Module TF32 | 152.267 | Not run on this backend | 9.332 | — | 7.8e-05 | — | 164 |
| torch.compile FP32 | 8.604 | 290.603 | 9.198 | 12.465 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.022 | — | 6.563 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.080 | — | 6.875 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.414 | 257.916 | 23.849 | 1.292 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.881 | — | 6.612 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.687 | 1,628.070 | 0.065 | 1.883 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 318.702 | 2,040.120 | 9.799 | 34.497 | 2.4e-07 | 1.3e-07 | 183 |
| Parakeet par.nn.Module FP32 | 319.189 | 1,969.873 | 9.078 | 33.795 | 2.5e-07 | 1.2e-07 | 215 |
| Parakeet NumPy functional TF32 | 247.388 | Not run on this backend | 6.404 | — | 8.1e-05 (4 outlier leaves) | — | 195 |
| Parakeet par.nn.Module TF32 | 249.069 | Not run on this backend | 6.692 | — | 8.2e-05 (3 outlier leaves) | — | 227 |
| torch.compile FP32 | 44.098 | 1,058.625 | 11.056 | 17.484 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.216 | — | 8.979 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.785 | — | 8.118 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.504 | 1,139.232 | 24.306 | 2.595 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.922 | — | 7.276 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.43.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.989 | 0.527 |
| Parakeet TF32 PTX | 148.972 | 26.451 |
| Parakeet TF32 NVRTC | 151.415 | 21.718 |
| Parakeet TF32 nvcc | 156.662 | 21.974 |
| torch.compile FP32 | 8.279 | 10.945 |
| torch.compile TF32 | 4.004 | 6.380 |
| torch.compile SDPA TF32 | 4.038 | 6.639 |
| JAX jit FP32 | 11.173 | 24.664 |
| JAX jit TF32 | 5.282 | 6.986 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.918 | 1,298.454 | 0.480 | 2.808 |
| Parakeet (2D comprehension) | 24.966 | 1,064.449 | 0.331 | 1.286 |
| PyTorch (CUDA eager) | 301.861 | — | 0.400 | — |
| PyTorch (CUDA torch.compile) | 18.483 | — | 99.486 | — |
| JAX (CUDA jit) | 19.938 | — | 6.022 | — |
| Numba (parallel) | — | 999.963 | — | 1.802 |
| PyTorch (shifted stencil) | — | 16,290.423 | — | 16.455 |
| JAX (jit shifted stencil) | — | 2,500.385 | — | 3.397 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.808 | 768.516 | 2.346 | 1.363 |
| Parakeet (online parfor, O(N) mem) | 862.940 | 1,254.847 | 1.311 | 1.770 |
| PyTorch (CUDA eager) | 46.389 | — | 0.277 | — |
| PyTorch (CUDA torch.compile) | 16.136 | — | 26.028 | — |
| JAX (CUDA jit) | 12.455 | — | 3.494 | — |
| SciPy (cdist + logsumexp) | — | 23,654.781 | — | 22.949 |
| Numba (parallel online) | — | 1,304.489 | — | 3.091 |
| PyTorch (cdist + logsumexp) | — | 3,107.355 | — | 3.121 |
| JAX (jit + logsumexp) | — | 2,059.187 | — | 2.323 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.441 | 636.856 | 0.283 | 0.823 |
| Parakeet (NumPy vectorized) | 9.598 | 642.457 | 0.457 | 1.001 |
| PyTorch (CUDA eager) | 871.773 | — | 0.872 | — |
| JAX (CUDA jit) | 34.713 | — | 0.192 | — |
| NumPy (vectorized RK4) | — | 28,484.518 | — | 31.779 |
| Numba (parallel) | — | 599.210 | — | 1.347 |
| PyTorch (vectorized RK4) | — | 51,850.497 | — | 52.217 |
| JAX (jit + fori_loop) | — | 5,392.096 | — | 5.687 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 744.613 | 958.625 | 1.409 | 1.375 |
| Parakeet (par.value_and_grad) | 71.334 | 2,514.005 | 0.881 | 3.287 |
| Parakeet (closed-form grad) | 69.311 | 2,301.318 | 0.758 | 2.663 |
| PyTorch (CUDA autograd) | 35.085 | — | 0.137 | — |
| JAX (CUDA jit + value_and_grad) | 31.258 | — | 0.381 | — |
| NumPy (vectorized GD) | — | 2,004.122 | — | 2.276 |
| Numba (parallel) | — | 974.740 | — | 2.390 |
| PyTorch (autograd GD) | — | 8,472.632 | — | 7.556 |
| JAX (jit + value_and_grad) | — | 4,827.279 | — | 4.761 |
| scikit-learn (L-BFGS solver) | — | 532.627 | — | 0.538 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.450 | 34.625 | 0.336 | 0.991 |
| JAX (sorted segment sum) | 6.763 | — | 0.171 | — |
| Parakeet (comprehension) | Not run on this backend | 20.108 | — | 0.463 |
| Parakeet (loop, 1T) | Not run on this backend | 20.699 | — | 0.350 |
| SciPy (scipy.sparse CSR) | — | 56.020 | — | 0.061 |
| Numba (parallel) | — | 23.297 | — | 1.216 |
| PyTorch (sparse CSR mm) | — | 74.496 | — | 0.141 |
| JAX (jit segment_sum) | — | 163.152 | — | 0.433 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.554 | 1.760 | 0.344 | 0.255 |
| JAX (batched anti-diagonals) | 4.619 | — | 0.178 | — |
| Parakeet (loop, 1T) | Not run on this backend | 31.430 | — | 0.309 |
| Numba (parallel) | — | 1.748 | — | 1.209 |
| NumPy (anti-diagonal batched) | — | 1,094.232 | — | 1.053 |
| PyTorch (anti-diagonal batched) | — | 692.991 | — | 0.744 |
| JAX (vmap + lax.scan) | — | 53.735 | — | 0.430 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.241 | 2.755 | 0.393 | 0.323 |
| JAX (jit + lax.scan) | 3.054 | 35.342 | 0.156 | 0.236 |
| NumPy (batched vectorized) | — | 403.369 | — | 0.409 |
| Numba (parallel) | — | 2.896 | — | 1.737 |
| PyTorch (batched vectorized) | — | 180.069 | — | 0.155 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.254 | 4.077 | 0.369 | 2.070 |
| Parakeet (par.map) | 0.248 | Not run on this backend | 0.280 | — |
| Parakeet (comprehension) | 0.254 | 4.357 | 0.266 | 0.225 |
| PyTorch (torch.compile) | 0.143 | — | 3.150 | — |
| PyTorch (eager) | 0.667 | — | 0.075 | — |
| JAX (jit) | 0.328 | — | 0.179 | — |
| Parakeet (par operators) | Not run on this backend | 4.219 | — | 0.225 |
| Parakeet (loop, 1T) | Not run on this backend | 4.437 | — | 0.231 |
| NumPy (broadcast) | — | 107.076 | — | 0.143 |
| Numba (parallel) | — | 3.687 | — | 1.010 |
| Numba (1T) | — | 92.325 | — | 0.354 |
| PyTorch (CPU) | — | 1,091.042 | — | 1.216 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.176 | Not run on this backend | 0.291 | — |
| Parakeet (comprehension) | 0.179 | 3.634 | 0.295 | 0.203 |
| JAX (jit) | 4.281 | — | 0.144 | — |
| Parakeet (par operators) | Not run on this backend | 3.568 | — | 0.221 |
| Parakeet (loop, 1T) | Not run on this backend | 92.251 | — | 0.271 |
| NumPy (vectorized) | — | 696.269 | — | 0.730 |
| Numba (parallel) | — | 7.012 | — | 0.626 |
| Numba (1T) | — | 88.816 | — | 0.287 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.421 | Not run on this backend | 0.536 | — |
| Parakeet (NumPy) | 0.432 | 1.113 | 0.483 | 0.245 |
| Parakeet (comprehension) | 0.428 | 1.305 | 0.497 | 0.300 |
| PyTorch (torch.compile) | 0.492 | — | 1.264 | — |
| JAX (jit) | 0.510 | — | 1.600 | — |
| Parakeet (par operators) | Not run on this backend | 1.294 | — | 0.282 |
| Parakeet (loop, 1T) | Not run on this backend | 19.838 | — | 0.324 |
| NumPy (broadcast) | — | 1,006.109 | — | 1.039 |
| Numba (parallel) | — | 2.438 | — | 0.521 |
| PyTorch (broadcast) | — | 298.801 | — | 0.296 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.955 | 15.646 | 0.513 | 0.447 |
| Parakeet (par.parfor) | 0.571 | Not run on this backend | 0.318 | — |
| Parakeet (comprehension) | 0.895 | 15.254 | 0.334 | 0.395 |
| PyTorch (torch.compile) | 0.293 | — | 4.437 | — |
| JAX (jit) | 2.143 | — | 0.097 | — |
| Parakeet (par operators) | Not run on this backend | 11.824 | — | 0.321 |
| Parakeet (loop, 1T) | Not run on this backend | 20.701 | — | 0.301 |
| NumPy (slicing) | — | 27.725 | — | 0.027 |
| Numba (parallel) | — | 8.001 | — | 0.680 |
| PyTorch (conv2d) | — | 79.995 | — | 0.078 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.491 | Not run on this backend | 0.269 | — |
| JAX (associative_scan) | 0.885 | — | 1.473 | — |
| Parakeet (parallel scan) | Not run on this backend | 15.608 | — | 0.238 |
| Parakeet (SciPy lfilter) | Not run on this backend | 12.417 | — | 0.249 |
| Parakeet (1T) | Not run on this backend | 31.071 | — | 0.226 |
| SciPy (lfilter) | — | 237.314 | — | 0.066 |
| Numba (1T) | — | 25.305 | — | 0.151 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.155 | 13.426 | 0.907 | 0.524 |
| Parakeet (comprehension) | 4.167 | 14.316 | 0.892 | 0.534 |
| PyTorch (torch.compile) | 0.473 | — | 2.291 | — |
| JAX (jit) | 0.887 | — | 0.529 | — |
| Parakeet (loop, 1T) | Not run on this backend | 89.769 | — | 0.454 |
| NumPy (matmul + add.at) | — | 127.012 | — | 0.137 |
| Numba (parallel) | — | 10.741 | — | 3.184 |
| PyTorch (cdist + scatter) | — | 259.771 | — | 0.271 |
| scikit-learn (KMeans, 1 iter) | — | 56.816 | — | 0.083 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.796 | Not run on this backend | 0.541 | — |
| Parakeet (Biotite sequences to score) | 11.656 | 3.222 | 0.824 | 0.372 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.836 | — | 0.281 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.098 | — | 0.453 |
| Parakeet (traceback, 1T) | Not run on this backend | 12.171 | — | 0.351 |
| Biopython (C PairwiseAligner) | — | 14.140 | — | 0.015 |
| Biotite (Cython align_optimal) | — | 21.219 | — | 0.022 |
| parasail (C SIMD) | — | 9.324 | — | 0.009 |
| Numba (parallel) | — | 0.803 | — | 1.168 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.649 | Not run on this backend | 0.573 | — |
| Parakeet (list[str] to result) | 1.573 | 1.586 | 0.579 | 0.226 |
| Parakeet (pandas Arrow strings to result) | 1.445 | 1.378 | 0.376 | 0.225 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.644 | — | 0.512 |
| Parakeet (Myers, 1T) | Not run on this backend | 3.854 | — | 0.199 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.387 | — | 0.244 |
| edlib (C++ Myers) | — | 5.991 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.833 | — | 0.004 |
| Numba (parallel) | — | 0.568 | — | 2.122 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.308 | Not run on this backend | 1.526 | — |
| PyTorch (torch.compile float32) | 0.668 | — | 4.416 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 21.665 | — | 2.110 |
| Parakeet (tiled, 1T) | Not run on this backend | 22.660 | — | 0.448 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.333 | — | 0.205 |
| RDKit (C++ BulkTanimoto) | — | 284.899 | — | 0.292 |
| Numba (parallel) | — | 1.255 | — | 0.687 |
| SciPy (cdist jaccard) | — | 7,077.548 | — | 7.401 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.838 | Not run on this backend | 4.374 | — |
| Parakeet (comprehension) | 0.903 | Not run on this backend | 4.200 | — |
| Parakeet (Biotite atoms to result) | 1.520 | Not run on this backend | 3.977 | — |
| PyTorch (batched SVD) | 1.565 | 10.077 | 0.789 | 0.022 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.851 | — | 2.207 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.761 | — | 2.684 |
| Parakeet (naive loop, 1T) | Not run on this backend | 9.058 | — | 2.159 |
| NumPy (batched SVD) | — | 21.138 | — | 0.022 |
| Biotite (batched f32) | — | 19.188 | — | 0.020 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.711 | — | 2.183 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.422 | Not run on this backend | 0.313 | — |
| PyTorch (scatter_add) | 0.784 | — | 0.051 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 12.078 | — | 0.275 |
| Parakeet (scatter, 1T) | Not run on this backend | 12.897 | — | 0.167 |
| Parakeet (naive loop, 1T) | Not run on this backend | 17.263 | — | 0.190 |
| NumPy (6× bincount) | — | 24.651 | — | 0.026 |
| Numba (1T) | — | 6.544 | — | 0.208 |
| Numba (parallel) | — | 48.545 | — | 1.946 |
| PyTorch (scatter) | — | 21.404 | — | 0.018 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.248 | 1.853 | 0.612 | 0.341 |
| Parakeet (par.parfor) | 0.244 | 1.052 | 0.396 | 0.270 |
| Parakeet (NumPy) | 0.376 | 5.243 | 1.494 | 1.000 |
| Parakeet (Biotite atoms to result) | 1.567 | Not run on this backend | 4.968 | — |
| PyTorch (torch.compile) | 0.105 | — | 2.102 | — |
| JAX (jit) | 0.307 | — | 0.530 | — |
| Parakeet (loop, 1T) | Not run on this backend | 9.148 | — | 0.219 |
| NumPy (broadcast) | — | 23.549 | — | 0.028 |
| Biotite (dihedral) | — | 28.526 | — | 0.029 |
| Numba (parallel) | — | 0.944 | — | 0.739 |
| PyTorch (vectorized) | — | 18.930 | — | 0.021 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 5.645 | — | 3.982 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.056 | Not run on this backend | 0.458 | — |
| Parakeet (filter_pairs) | 1.260 | Not run on this backend | 0.547 | — |
| Parakeet (Biotite atoms to result) | 3.236 | 2.686 | 0.474 | 0.286 |
| PyTorch (cdist + nonzero) | 0.867 | — | 0.032 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.335 | — | 0.721 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.710 | — | 0.245 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.164 | — | 0.238 |
| Parakeet (loop, 1T) | Not run on this backend | 16.193 | — | 0.237 |
| SciPy (cKDTree.query_pairs) | — | 4.753 | — | 0.005 |
| Biotite (CellList) | — | 6.264 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 2.510 | — | 1.256 |
| SciPy (cdist full matrix) | — | 84.070 | — | 0.087 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 104.395 | 125.634 | 0.731 | 0.495 |
| Parakeet (FASTQ text pairs to result) | 168.221 | 100.686 | 0.755 | 0.444 |
| Parakeet (read comprehension) | Not run on this backend | 116.154 | — | 0.623 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 170.494 | — | 0.506 |
| Numba (parallel rolling) | — | 461.860 | — | 3.209 |
| Biotite (KmerAlphabet) | — | 5,702.213 | — | 8.589 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 4.902 | Not run on this backend | 0.912 | — |
| Parakeet (list[str] to result) | 6.315 | 4.972 | 0.286 | 0.218 |
| Parakeet (packed, multicore) | Not run on this backend | 1.321 | — | 0.553 |
| Parakeet (packed, 1T) | Not run on this backend | 9.619 | — | 0.588 |
| Numba (same unitig scoring, parallel) | — | 1.060 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 8.473 | Not run on this backend | 0.902 | — |
| Parakeet (list[str] to abundance) | 55.545 | 43.036 | 0.975 | 0.657 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 8.440 | — | 0.652 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 120.031 | — | 0.575 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 65.969 | — | 0.526 |
| Numba (parallel EC + EM) | — | 24.488 | — | 3.679 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 17.902 | 3.793 | 2.151 | 0.854 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 2.748 | — | 1.247 |
| Parakeet (1T) | Not run on this backend | 20.570 | — | 0.023 |
| Numba (parallel, 32T) | — | 7.841 | — | 9.639 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,492.455 | — | 1.489 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.157 | 1.422 | 0.695 | 0.466 |
| Parakeet (pandas, dense keys) | 1.252 | 1.682 | 0.485 | 0.724 |
| Parakeet (SeriesGroupBy .agg) | 1.298 | 1.834 | 0.358 | 0.401 |
| Parakeet (pandas, dynamic keys) | 1.663 | 10.312 | 1.157 | 0.788 |
| Parakeet (direct pd.DataFrame) | 2.095 | 9.680 | 0.853 | 0.761 |
| pandas (eager) | — | 17.942 | — | 0.026 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.641 | 19.834 | 1.578 | 1.110 |
| Parakeet (direct pd.DataFrame) | 3.258 | 22.050 | 1.405 | 1.063 |
| pandas (eager) | — | 29.633 | — | 0.029 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.998 | 10.965 | 0.803 | 1.476 |
| Parakeet (direct pd.DataFrame) | 14.420 | 13.035 | 0.665 | 0.564 |
| pandas (eager) | — | 6.236 | — | 0.009 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.096 | 1.772 | 0.344 | 0.265 |
| Parakeet (direct pd.DataFrame) | 1.843 | 2.466 | 0.241 | 0.202 |
| pandas (eager) | — | 3.727 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.481 | 1.856 | 0.367 | 0.418 |
| Parakeet (direct pd.Series) | 7.511 | 1.848 | 0.275 | 0.231 |
| pandas (eager) | — | 17.379 | — | 0.027 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 15.915 | 5.119 | 0.692 | 0.424 |
| Parakeet (direct pd.Series) | 15.163 | 5.180 | 0.461 | 0.299 |
| pandas (eager) | — | 21.170 | — | 0.025 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.022 | 1.352 | 0.407 | 0.336 |
| Parakeet (direct pd.Series Arrow) | 1.293 | 1.737 | 0.260 | 0.228 |
| pandas (eager, object str) | — | 14.503 | — | 0.017 |
| pandas (eager, pyarrow str) | — | 14.720 | — | 0.018 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.938 | 8.555 | 0.473 | 0.488 |
| Parakeet (direct pd.Series Float64) | 12.177 | 9.713 | 0.376 | 0.296 |
| pandas (eager) | — | 22.158 | — | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.170 | 2.296 | 0.303 | 0.267 |
| Parakeet (direct pd.DataFrame) | 1.419 | 2.794 | 0.217 | 0.231 |
| pandas (eager) | — | 19.278 | — | 0.023 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.848 | 0.300 | 0.244 | 0.215 |
| Python class + NumPy (eager) | — | 1.102 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.347 | 1.896 | 0.220 | 0.152 |
| Parakeet (Alphabet LUT) | 1.355 | 0.851 | 0.225 | 0.149 |
| Parakeet (loop) | 0.938 | Not run on this backend | 0.220 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.269 | — | 0.160 |
| NumPy (broadcast) | — | 10.604 | — | 0.009 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.789 | 1.468 | 1.600 | 1.003 |
| pandas (eager) | — | 0.332 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.881 | 0.803 | 0.314 | 0.183 |
| pandas (eager) | — | 0.692 | — | 0.001 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.432 | 1.531 | 0.324 | 0.227 |
| pandas (eager) | — | 3.243 | — | 0.008 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.987 | 1.455 | 0.350 | 0.605 |
| pandas (eager) | — | 2.513 | — | 0.005 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.501 | 0.503 |
| Parakeet (comprehension) | 0.530 | 0.394 |
| Parakeet (par.* combinators) | 0.491 | 0.410 |
| Parakeet (par.map) | 0.463 | 0.388 |
| Parakeet (for loop) | 0.379 | 0.392 |
| Numba (parallel) | 0.416 | 1.162 |
| Faiss (IndexFlatL2) | 0.455 | 0.004 |
| SciPy (cKDTree) | 7.799 | 0.015 |
| scikit-learn (brute) | 1.187 | 0.019 |
| PyKeOps | 0.563 | 6.852 |
| PyTorch (cdist) | 226.773 | 0.241 |
| NumPy | 9.475 | 0.022 |
| JAX jit (blocked GEMM) | 0.804 | 0.232 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.267 | 0.425 |
| Parakeet (par.nn helpers) | 1.147 | 0.284 |
| Parakeet (comprehension) | 1.261 | 0.320 |
| Parakeet (par.* combinators) | 1.114 | 0.279 |
| Parakeet (for loop) | 2.091 | 0.328 |
| Numba (parallel) | 0.514 | 1.901 |
| PyKeOps | 0.872 | 6.669 |
| SciPy (cdist) | 1.424 | 0.008 |
| PyTorch (cdist) | 220.970 | 0.273 |
| NumPy | 10.151 | 0.012 |
| JAX jit (blocked GEMM) | 1.462 | 0.094 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.666 | 0.002 |
| Parakeet (comprehension) | 1.407 | 0.002 |
| Parakeet (par.* combinators) | 1.430 | 0.002 |
| Parakeet (par.map) | 1.487 | 0.002 |
| Parakeet (for loop) | 1.616 | 0.002 |
| Numba (parallel) | 3.663 | 0.004 |
| Faiss (IndexFlatL2) | 1.878 | 0.002 |
| SciPy (cKDTree) | 12.874 | 0.020 |
| scikit-learn (brute) | 19.639 | 0.019 |
| PyKeOps | 3.364 | 6.265 |
| PyTorch (cdist) | 226.383 | 0.211 |
| NumPy | 262.778 | 0.265 |
| JAX jit (blocked GEMM) | 4.984 | 0.134 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.046 | 0.005 |
| Parakeet (par.nn helpers) | 3.913 | 0.004 |
| Parakeet (comprehension) | 4.120 | 0.004 |
| Parakeet (par.* combinators) | 3.940 | 0.004 |
| Parakeet (for loop) | 9.779 | 0.329 |
| Numba (parallel) | 4.972 | 0.005 |
| PyKeOps | 5.279 | 6.175 |
| SciPy (cdist) | 76.322 | 0.079 |
| PyTorch (cdist) | 233.200 | 0.253 |
| NumPy | 287.477 | 0.296 |
| JAX jit (blocked GEMM) | 9.995 | 0.159 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.637 | 0.489 |
| Parakeet (par.nn helpers) | 2.013 | 0.480 |
| Parakeet (par.* combinators) | 1.896 | 0.592 |
| PyTorch SDPA | 549.638 | 0.531 |
| NumPy | 7.281 | 0.017 |
| JAX jit (causal SDPA) | 3.096 | 0.109 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.933 | 0.346 |
| Parakeet (par.nn helpers) | 2.580 | 0.325 |
| Parakeet (par.* combinators) | 1.778 | 0.364 |
| PyTorch (cross_entropy) | 1.740 | 0.005 |
| NumPy | 3.974 | 0.004 |
| JAX jit (blocked logsumexp) | 3.604 | 0.154 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.678 | 0.321 |
| Parakeet (comprehension) | 0.605 | 0.319 |
| Parakeet (NumPy broadcast) | 0.576 | 0.309 |
| Parakeet (for loop) | 0.731 | 0.295 |
| Numba (parallel) | 0.702 | 2.713 |
| Numba (serial) | 0.298 | 0.398 |
| PyTorch (scatter_add) | 0.465 | 0.001 |
| NumPy | 0.711 | 0.001 |
| JAX jit (segment sum) | 0.942 | 0.128 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.43.0 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`b07d82e1a724`](https://github.com/iskandr/parakeet/commit/b07d82e1a724f382a9c0f10f566d8b60b9fcfaff).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.43.0/benchmarks)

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
| Parakeet (planned) | 0.181 | 0.713 | 0.858 | 0.745 |
| Parakeet (source order) | 0.178 | 0.735 | 0.032 | 0.024 |
| JAX jit (factored) | 0.296 | 0.836 | 0.246 | 0.150 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.148 | 0.709 | 0.562 | 0.259 |
| Parakeet (source order) | 0.725 | 0.410 | 0.466 | 0.257 |
| JAX jit (factored) | 0.277 | 0.240 | 0.194 | 0.083 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.144 | 0.448 | 0.567 | 0.249 |
| Parakeet (source order) | 0.803 | 1.015 | 0.485 | 0.234 |
| JAX jit (factored) | 0.347 | 0.517 | 0.134 | 0.072 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.314 | 1.095 | 0.973 | 0.230 |
| Parakeet (separate projections) | 0.245 | 1.154 | 1.304 | 0.226 |
| JAX jit (factored) | 0.483 | 3.196 | 4.993 | 0.073 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.152 | Not run on this backend | 0.251 | — |
| Parakeet (NVRTC) | 0.156 | Not run on this backend | 0.093 | — |
| JAX jit | 0.298 | 0.407 | 0.096 | 0.018 |
| Parakeet (CPU) | Not run on this backend | 0.242 | — | 0.318 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.332 | 3.150 | 0.732 | 0.733 |
| JAX jit (sorted segment reductions) | 0.615 | 6.026 | 0.493 | 0.501 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.087 | 2.299 | 0.441 | 0.412 |
| JAX jit (rolling hyperplane JVP) | 2.779 | 8.847 | 0.215 | 0.347 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.235 | 1.895 | 0.516 | 0.652 |
| JAX jit (rolling hyperplanes) | 3.010 | 5.024 | 0.268 | 0.372 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.713 | 2.237 | 0.417 | 0.534 |
| Parakeet (Arrow input) | 4.012 | 10.164 | 0.278 | 0.260 |
| pandas Categorical | — | 0.074 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.186 | 2.407 | 0.234 | 0.211 |
| JAX jit (static dictionary) | 0.307 | 0.357 | 0.140 | 0.115 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.229 | 1.002 | 0.361 | 0.476 |
| JAX jit (packed gather) | 0.334 | 1.156 | 0.129 | 0.143 |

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
| Parakeet | 0.439 | 1.405 | 1.888 | 0.327 |
| PyTorch matmul | 0.047 | 102.172 | 0.266 | 0.074 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.467 | 2.887 | 1.231 | 0.354 |
| PyTorch matmul | 0.083 | 8.581 | 0.001 | 0.009 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.478 | 1.088 | 1.877 | 0.294 |
| PyTorch matmul | 0.033 | 85.589 | 0.177 | 0.077 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.449 | 1.724 | 1.194 | 0.341 |
| PyTorch matmul | 0.081 | 10.502 | 0.001 | 0.011 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.407 | 16.911 | 0.003 | 0.638 |
| PyTorch eager | 0.490 | 11.487 | 0.001 | 0.010 |
| torch.compile | 0.538 | 3.022 | 1.689 | 2.691 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.423 | 65.576 | 9.443 | 8.345 |
| PyTorch eager | 5.813 | 107.059 | 0.007 | 0.103 |
| torch.compile | 2.602 | 52.378 | 9.902 | 8.022 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.444 | 2.952 | 3.140 | 0.982 |
| PyTorch eager | 0.073 | 1.642 | 0.139 | 0.018 |
| torch.compile | 0.146 | 1.699 | 5.297 | 22.536 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.425 | 2.192 | 2.634 | 0.859 |
| xarray with CuPy | 0.669 | — | 0.378 | — |
| xarray with NumPy | — | 3.971 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.871 | 2.047 | 0.657 | 1.857 |
| xarray with CuPy | 0.763 | — | 0.120 | — |
| xarray with NumPy | — | 10.129 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.256 | 2.149 | 0.471 | 0.341 |
| CuPy sparse | 0.647 | — | 9.304 | — |
| SciPy sparse | — | 7.132 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.471 | 2.117 | 0.493 | 0.371 |
| CuPy | 1.956 | — | 6.016 | — |
| Parakeet (Arrow batch to result) | 2.048 | 2.725 | 0.003 | 0.003 |
| NumPy | — | 0.550 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 9.453 | 23.116 | 3.086 | 0.852 |
| CuPy | 0.981 | — | 1.197 | — |
| NumPy | — | 6.862 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.744 | 0.889 | 1.745 | 0.915 |
| CuPy | 0.896 | — | 1.900 | — |
| NumPy | — | 8.390 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.342 | 1.117 | 0.942 | 0.654 |
| CuPy | 0.439 | — | 1.052 | — |
| NumPy | — | 0.762 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.250 | 0.733 | 2.096 | 0.483 |
| CuPy | 0.310 | — | 0.269 | — |
| NumPy | — | 0.477 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.396 | 1.885 | 0.825 | 0.745 |
| CuPy | 0.912 | — | 0.093 | — |
| NumPy | — | 1.557 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.300 | 0.604 | 0.744 | 0.304 |
| CuPy | 0.144 | — | 0.347 | — |
| NumPy | — | 0.381 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.320 | 0.180 | 0.244 | 0.201 |
| RDKit bulk (CPU) | 0.025 | 0.029 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.547 | 9.497 | 0.010 | 0.011 |
| RDKit parse and bulk (CPU) | 5.239 | 6.047 | 0.006 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.262 | 0.993 | 0.474 | 0.491 |
| JAX ragged_dot | 0.346 | 5.591 | 3.576 | 0.169 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.256 | 0.636 | 0.245 | 0.231 |
| CuPy | 0.389 | — | 0.633 | — |
| NumPy | — | 1.831 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.258 | 0.432 | 0.224 | 0.195 |
| CuPy | 0.234 | — | 0.168 | — |
| NumPy | — | 0.978 | — | 0.001 |

<!-- end measurements -->
