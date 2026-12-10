# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.8 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.8) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.633 | 485.504 | 1.295 | 1.498 |
| Parakeet (comprehension) | 29.644 | 480.403 | 0.355 | 0.870 |
| Parakeet (par.* combinators) | 31.555 | 408.535 | 0.926 | 0.866 |
| Parakeet (par.map) | 29.623 | 498.006 | 0.342 | 0.901 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.490 | — | 0.309 | — |
| torch.compile | 17.491 | — | 7.293 | — |
| torch.compile (broadcast) | 73.856 | — | 7.035 | — |
| JAX jit | 130.792 | — | 0.410 | — |
| JAX jit (blocked GEMM) | 24.670 | 726.423 | 2.735 | 0.863 |
| Faiss (IndexFlatL2) | 16.713 | 1,135.691 | 0.117 | 1.257 |
| PyKeOps | 43.028 | 1,214.184 | 0.190 | 7.871 |
| Numba (parallel) | — | 1,709.872 | — | 3.093 |
| SciPy (cKDTree) | — | 2,943.072 | — | 3.059 |
| scikit-learn (brute) | — | 10,525.746 | — | 10.739 |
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
| Parakeet (NumPy style) · untiled | 9.086 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.506 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 9.113 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.551 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.436 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.601 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.510 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.622 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 112.656 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.867 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.414 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.837 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.304 | 1,765.509 | 2.314 | 2.250 |
| Parakeet (par.nn helpers) | 68.447 | 1,842.314 | 0.380 | 2.052 |
| Parakeet (comprehension) | 68.404 | 1,836.757 | 1.179 | 2.055 |
| Parakeet (par.* combinators) | 68.299 | 1,783.754 | 0.380 | 2.021 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.786 | — | 0.092 | — |
| torch.compile | 34.662 | — | 4.622 | — |
| torch.compile (broadcast) | 91.420 | — | 3.891 | — |
| JAX jit | 148.761 | — | 6.585 | — |
| JAX jit (blocked GEMM) | 48.805 | 5,621.933 | 1.638 | 6.788 |
| PyKeOps | 46.526 | 2,582.087 | 0.163 | 9.061 |
| Numba (parallel) | — | 2,361.811 | — | 4.215 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 23.492 | 447.646 | 3.258 | 0.883 |
| Parakeet (par.nn helpers) | 19.986 | 478.480 | 0.307 | 0.928 |
| Parakeet (par.* combinators) | 14.725 | 467.258 | 3.151 | 1.123 |
| CuPy | 123.041 | — | 6.072 | — |
| PyTorch SDPA | 12.707 | 112,239.473 | 0.090 | 112.028 |
| torch.compile | 12.851 | — | 0.150 | — |
| JAX jit | 22.348 | — | 3.323 | — |
| JAX jit (causal SDPA) | 22.424 | 2,312.399 | 0.633 | 2.207 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.886 | 16.523 | 0.510 | 0.324 |
| Parakeet (comprehension) | 13.450 | 18.528 | 0.454 | 0.316 |
| Parakeet (NumPy broadcast) | 13.410 | 16.550 | 0.376 | 0.327 |
| Parakeet (for loop) | 13.412 | 19.993 | 0.376 | 0.315 |
| CuPy | 26.356 | — | 1.084 | — |
| PyTorch (scatter_add) | 26.354 | 65.317 | 0.081 | 0.071 |
| torch.compile | 13.244 | — | 1.227 | — |
| JAX jit | 15.119 | — | 0.192 | — |
| JAX jit (segment sum) | 25.332 | 70.341 | 0.180 | 0.155 |
| Numba (parallel) | — | 9.502 | — | 2.692 |
| Numba (serial) | — | 45.802 | — | 0.435 |
| NumPy | — | 120.428 | — | 0.117 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 116.339 | Not run on this backend | 1.749 | — |
| Parakeet (BFS->DFS, CUDA) | 124.800 | Not run on this backend | 1.496 | — |
| XGBoost (CUDA hist, 1 tree) | 11.953 | — | 0.099 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 25.800 | — | 0.958 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 14.472 | — | 1.136 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 23.980 | — | 0.923 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.903 | — | 1.266 |
| scikit-learn (HistGB) | — | 72.015 | — | 0.122 |
| LightGBM (1 tree) | — | 5.208 | — | 0.038 |
| XGBoost (hist, 1 tree) | — | 3.670 | — | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 76.166 | Not run on this backend | 0.088 | — |
| Parakeet (BFS->DFS, CUDA) | 83.822 | Not run on this backend | 0.086 | — |
| XGBoost (CUDA hist, 1 tree) | 10.728 | — | 0.018 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.125 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.414 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.789 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.610 | — | 0.007 |
| scikit-learn (HistGB) | — | 57.175 | — | 0.070 |
| LightGBM (1 tree) | — | 7.045 | — | 0.029 |
| XGBoost (hist, 1 tree) | — | 2.958 | — | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.607 | 2,393.001 | 2.575 | 2.674 |
| Parakeet (par.nn helpers) | 37.603 | 2,275.932 | 0.273 | 2.677 |
| Parakeet (par.* combinators) | 37.492 | 2,210.366 | 0.677 | 2.672 |
| CuPy | 74.994 | — | 0.741 | — |
| PyTorch (cross_entropy) | 19.499 | 930.605 | 0.022 | 0.955 |
| torch.compile | 12.254 | — | 2.385 | — |
| JAX jit | 16.249 | — | 4.746 | — |
| JAX jit (blocked logsumexp) | 21.403 | 1,930.188 | 0.944 | 1.962 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.791 | 40.414 | 0.641 | 0.180 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.591 | 35.281 | 12.144 | 7.413 | 6.3e-08 | 9.2e-08 | 123 |
| Parakeet par.nn.Module FP32 | 2.527 | 47.700 | 5.917 | 7.317 | 7.9e-08 | 9e-08 | 98 |
| Parakeet NumPy functional TF32 | 2.389 | Not run on this backend | 8.398 | — | 7.3e-05 | — | 109 |
| Parakeet par.nn.Module TF32 | 2.330 | Not run on this backend | 5.324 | — | 7.3e-05 | — | 98 |
| torch.compile FP32 | 3.887 | 59.201 | 14.672 | 26.203 | 7.2e-08 | 1e-07 | — |
| torch.compile TF32 | 4.192 | — | 6.101 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 3.991 | — | 9.780 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 3.066 | 31.924 | 20.109 | 1.332 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.586 | — | 6.832 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 18.931 | 231.064 | 0.051 | 0.518 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.675 | 621.518 | 11.130 | 16.155 | 2.1e-07 | 1.9e-07 | 202 |
| Parakeet par.nn.Module FP32 | 13.845 | 503.106 | 7.928 | 13.698 | 2e-07 | 2e-07 | 183 |
| Parakeet NumPy functional TF32 | 6.907 | Not run on this backend | 7.807 | — | 7.9e-05 (1 outlier leaf) | — | 202 |
| Parakeet par.nn.Module TF32 | 6.600 | Not run on this backend | 5.514 | — | 7.8e-05 | — | 183 |
| torch.compile FP32 | 9.157 | 156.649 | 13.444 | 13.100 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 6.431 | — | 9.962 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 6.816 | — | 10.302 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.461 | 254.028 | 33.404 | 1.278 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.724 | — | 8.649 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.899 | 1,057.147 | 0.085 | 1.691 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 56.584 | 2,101.183 | 10.663 | 25.860 | 1.7e-07 | 1.2e-07 | 295 |
| Parakeet par.nn.Module FP32 | 55.051 | 2,114.884 | 10.620 | 26.116 | 1.9e-07 | 1.2e-07 | 268 |
| Parakeet NumPy functional TF32 | 24.727 | Not run on this backend | 7.462 | — | 8.1e-05 (5 outlier leaves) | — | 289 |
| Parakeet par.nn.Module TF32 | 24.705 | Not run on this backend | 7.011 | — | 8.2e-05 (4 outlier leaves) | — | 262 |
| torch.compile FP32 | 44.446 | 792.822 | 16.647 | 17.510 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.288 | — | 13.887 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 16.009 | — | 12.549 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 48.488 | 1,111.070 | 34.715 | 2.493 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 22.613 | — | 9.963 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.8/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 15.114 | 0.646 |
| Parakeet TF32 PTX | 6.274 | 20.434 |
| Parakeet TF32 NVRTC | 7.482 | 16.214 |
| Parakeet TF32 nvcc | 7.070 | 15.392 |
| torch.compile FP32 | 10.158 | 2.107 |
| torch.compile TF32 | 6.322 | 0.827 |
| torch.compile SDPA TF32 | 6.322 | 0.760 |
| JAX jit FP32 | 12.783 | 31.433 |
| JAX jit TF32 | 6.651 | 8.666 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.390 | 1,293.324 | 0.635 | 3.000 |
| Parakeet (2D comprehension) | 24.442 | 1,123.373 | 0.376 | 1.339 |
| PyTorch (CUDA eager) | 301.695 | — | 0.370 | — |
| PyTorch (CUDA torch.compile) | 16.229 | — | 100.963 | — |
| JAX (CUDA jit) | 22.944 | — | 5.941 | — |
| Numba (parallel) | — | 1,099.894 | — | 1.973 |
| PyTorch (shifted stencil) | — | 16,759.033 | — | 15.092 |
| JAX (jit shifted stencil) | — | 2,352.848 | — | 3.701 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.935 | 987.653 | 2.630 | 1.734 |
| Parakeet (online parfor, O(N) mem) | 854.554 | 1,187.542 | 1.356 | 1.784 |
| PyTorch (CUDA eager) | 46.156 | — | 0.301 | — |
| PyTorch (CUDA torch.compile) | 18.075 | — | 29.787 | — |
| JAX (CUDA jit) | 12.332 | — | 4.161 | — |
| SciPy (cdist + logsumexp) | — | 25,734.250 | — | 24.620 |
| Numba (parallel online) | — | 1,164.182 | — | 3.551 |
| PyTorch (cdist + logsumexp) | — | 2,962.392 | — | 3.220 |
| JAX (jit + logsumexp) | — | 1,428.433 | — | 1.808 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.184 | 684.395 | 0.328 | 0.883 |
| Parakeet (NumPy vectorized) | 10.188 | 706.801 | 0.656 | 1.236 |
| PyTorch (CUDA eager) | 870.279 | — | 0.871 | — |
| JAX (CUDA jit) | 34.877 | — | 0.208 | — |
| NumPy (vectorized RK4) | — | 34,957.168 | — | 34.650 |
| Numba (parallel) | — | 626.278 | — | 1.183 |
| PyTorch (vectorized RK4) | — | 10,485.559 | — | 9.390 |
| JAX (jit + fori_loop) | — | 5,374.494 | — | 5.271 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 817.716 | 860.714 | 1.560 | 1.330 |
| Parakeet (par.value_and_grad) | 68.043 | 2,826.167 | 0.928 | 3.082 |
| Parakeet (closed-form grad) | 68.322 | 2,717.233 | 0.870 | 2.841 |
| PyTorch (CUDA autograd) | 35.153 | — | 0.217 | — |
| JAX (CUDA jit + value_and_grad) | 31.485 | — | 0.476 | — |
| NumPy (vectorized GD) | — | 2,473.408 | — | 2.394 |
| Numba (parallel) | — | 156.976 | — | 1.745 |
| PyTorch (autograd GD) | — | 5,816.049 | — | 6.065 |
| JAX (jit + value_and_grad) | — | 5,170.016 | — | 5.045 |
| scikit-learn (L-BFGS solver) | — | 664.174 | — | 0.701 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.362 | 22.876 | 0.416 | 0.740 |
| JAX (sorted segment sum) | 6.693 | — | 0.219 | — |
| Parakeet (comprehension) | Not run on this backend | 18.089 | — | 0.294 |
| Parakeet (loop, 1T) | Not run on this backend | 20.276 | — | 0.336 |
| SciPy (scipy.sparse CSR) | — | 54.985 | — | 0.058 |
| Numba (parallel) | — | 16.327 | — | 1.089 |
| PyTorch (sparse CSR mm) | — | 21.914 | — | 0.036 |
| JAX (jit segment_sum) | — | 163.560 | — | 0.416 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.461 | 1.736 | 0.473 | 0.319 |
| JAX (batched anti-diagonals) | 6.866 | — | 0.191 | — |
| Parakeet (loop, 1T) | Not run on this backend | 31.546 | — | 0.317 |
| Numba (parallel) | — | 0.908 | — | 1.201 |
| NumPy (anti-diagonal batched) | — | 1,073.288 | — | 1.074 |
| PyTorch (anti-diagonal batched) | — | 188.109 | — | 0.194 |
| JAX (vmap + lax.scan) | — | 73.016 | — | 0.460 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.210 | 2.700 | 0.464 | 0.315 |
| JAX (jit + lax.scan) | 3.147 | 37.095 | 0.176 | 0.257 |
| NumPy (batched vectorized) | — | 404.365 | — | 0.422 |
| Numba (parallel) | — | 1.962 | — | 1.832 |
| PyTorch (batched vectorized) | — | 80.427 | — | 0.092 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.252 | 3.935 | 0.555 | 2.269 |
| Parakeet (par.map) | 0.248 | Not run on this backend | 0.315 | — |
| Parakeet (comprehension) | 0.242 | 3.982 | 0.293 | 0.200 |
| PyTorch (torch.compile) | 0.146 | — | 3.258 | — |
| PyTorch (eager) | 0.666 | — | 0.073 | — |
| JAX (jit) | 0.444 | — | 0.200 | — |
| Parakeet (par operators) | Not run on this backend | 3.739 | — | 0.234 |
| Parakeet (loop, 1T) | Not run on this backend | 3.917 | — | 0.201 |
| NumPy (broadcast) | — | 116.067 | — | 0.144 |
| Numba (parallel) | — | 2.141 | — | 1.007 |
| Numba (1T) | — | 91.855 | — | 0.355 |
| PyTorch (CPU) | — | 1,174.220 | — | 1.294 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.181 | Not run on this backend | 0.257 | — |
| Parakeet (comprehension) | 0.184 | 3.583 | 0.284 | 0.192 |
| JAX (jit) | 4.308 | — | 0.141 | — |
| Parakeet (par operators) | Not run on this backend | 3.615 | — | 0.227 |
| Parakeet (loop, 1T) | Not run on this backend | 90.962 | — | 0.257 |
| NumPy (vectorized) | — | 1,063.205 | — | 0.731 |
| Numba (parallel) | — | 6.445 | — | 0.618 |
| Numba (1T) | — | 86.160 | — | 0.301 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.411 | Not run on this backend | 0.535 | — |
| Parakeet (NumPy) | 0.411 | 1.150 | 0.521 | 0.238 |
| Parakeet (comprehension) | 0.412 | 1.099 | 0.540 | 0.249 |
| PyTorch (torch.compile) | 0.501 | — | 1.484 | — |
| JAX (jit) | 0.540 | — | 1.895 | — |
| Parakeet (par operators) | Not run on this backend | 1.141 | — | 0.240 |
| Parakeet (loop, 1T) | Not run on this backend | 21.408 | — | 0.311 |
| NumPy (broadcast) | — | 990.956 | — | 0.997 |
| Numba (parallel) | — | 2.017 | — | 0.539 |
| PyTorch (broadcast) | — | 348.771 | — | 0.343 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.517 | 8.936 | 0.431 | 0.360 |
| Parakeet (par.parfor) | 0.518 | Not run on this backend | 0.343 | — |
| Parakeet (comprehension) | 0.702 | 19.442 | 0.478 | 0.372 |
| PyTorch (torch.compile) | 0.329 | — | 5.090 | — |
| JAX (jit) | 2.181 | — | 0.088 | — |
| Parakeet (par operators) | Not run on this backend | 12.236 | — | 0.306 |
| Parakeet (loop, 1T) | Not run on this backend | 17.800 | — | 0.281 |
| NumPy (slicing) | — | 25.606 | — | 0.027 |
| Numba (parallel) | — | 2.116 | — | 0.534 |
| PyTorch (conv2d) | — | 46.947 | — | 0.092 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.298 | Not run on this backend | 0.475 | — |
| JAX (associative_scan) | 0.893 | — | 1.703 | — |
| Parakeet (parallel scan) | Not run on this backend | 18.137 | — | 0.272 |
| Parakeet (SciPy lfilter) | Not run on this backend | 13.736 | — | 0.531 |
| Parakeet (1T) | Not run on this backend | 31.316 | — | 0.221 |
| SciPy (lfilter) | — | 64.044 | — | 0.068 |
| Numba (1T) | — | 22.453 | — | 0.170 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.562 | 13.922 | 0.957 | 0.552 |
| Parakeet (comprehension) | 1.724 | 13.841 | 0.856 | 0.554 |
| PyTorch (torch.compile) | 0.504 | — | 2.434 | — |
| JAX (jit) | 0.902 | — | 0.592 | — |
| Parakeet (loop, 1T) | Not run on this backend | 86.270 | — | 0.413 |
| NumPy (matmul + add.at) | — | 141.990 | — | 0.134 |
| Numba (parallel) | — | 9.682 | — | 3.344 |
| PyTorch (cdist + scatter) | — | 260.536 | — | 0.292 |
| scikit-learn (KMeans, 1 iter) | — | 57.232 | — | 0.116 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.8/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.438 | Not run on this backend | 0.616 | — |
| Parakeet (Biotite sequences to score) | 16.192 | 4.250 | 0.865 | 0.585 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.079 | — | 0.373 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.452 | — | 0.598 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.048 | — | 0.647 |
| Biopython (C PairwiseAligner) | — | 17.334 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 25.076 | — | 0.027 |
| parasail (C SIMD) | — | 13.031 | — | 0.013 |
| Numba (parallel) | — | 0.372 | — | 1.326 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.960 | Not run on this backend | 0.975 | — |
| Parakeet (list[str] to result) | 4.937 | 2.154 | 0.713 | 0.351 |
| Parakeet (pandas Arrow strings to result) | 5.171 | 1.531 | 0.428 | 0.348 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.690 | — | 0.805 |
| Parakeet (Myers, 1T) | Not run on this backend | 5.026 | — | 0.301 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.919 | — | 0.277 |
| edlib (C++ Myers) | — | 7.494 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 4.983 | — | 0.005 |
| Numba (parallel) | — | 0.149 | — | 2.545 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.327 | Not run on this backend | 1.783 | — |
| PyTorch (torch.compile float32) | 0.781 | — | 2.932 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 24.701 | — | 2.634 |
| Parakeet (tiled, 1T) | Not run on this backend | 56.875 | — | 0.474 |
| Parakeet (naive loop, 1T) | Not run on this backend | 59.758 | — | 0.244 |
| RDKit (C++ BulkTanimoto) | — | 320.034 | — | 0.324 |
| Numba (parallel) | — | 1.802 | — | 0.863 |
| SciPy (cdist jaccard) | — | 8,092.834 | — | 8.333 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.884 | Not run on this backend | 5.131 | — |
| Parakeet (comprehension) | 0.927 | Not run on this backend | 5.214 | — |
| Parakeet (Biotite atoms to result) | 1.822 | Not run on this backend | 5.191 | — |
| PyTorch (batched SVD) | 1.914 | 7.302 | 0.894 | 0.054 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.107 | — | 3.527 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.912 | — | 2.716 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.170 | — | 2.424 |
| NumPy (batched SVD) | — | 36.261 | — | 0.035 |
| Biotite (batched f32) | — | 27.131 | — | 0.028 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.124 | — | 2.891 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.422 | Not run on this backend | 0.315 | — |
| PyTorch (scatter_add) | 0.904 | — | 0.032 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 32.464 | — | 0.331 |
| Parakeet (scatter, 1T) | Not run on this backend | 29.508 | — | 0.245 |
| Parakeet (naive loop, 1T) | Not run on this backend | 20.112 | — | 0.220 |
| NumPy (6× bincount) | — | 34.497 | — | 0.044 |
| Numba (1T) | — | 7.616 | — | 0.256 |
| Numba (parallel) | — | 79.493 | — | 3.365 |
| PyTorch (scatter) | — | 33.309 | — | 0.026 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.208 | 2.163 | 0.745 | 0.393 |
| Parakeet (par.parfor) | 0.190 | 1.120 | 0.445 | 0.292 |
| Parakeet (NumPy) | 0.385 | 6.479 | 1.619 | 1.491 |
| Parakeet (Biotite atoms to result) | 1.675 | Not run on this backend | 4.792 | — |
| PyTorch (torch.compile) | 0.112 | — | 2.140 | — |
| JAX (jit) | 0.302 | — | 0.468 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.347 | — | 0.280 |
| NumPy (broadcast) | — | 35.550 | — | 0.043 |
| Biotite (dihedral) | — | 43.139 | — | 0.048 |
| Numba (parallel) | — | 0.463 | — | 0.969 |
| PyTorch (vectorized) | — | 15.323 | — | 0.036 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 7.530 | — | 4.372 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 4.078 | Not run on this backend | 0.487 | — |
| Parakeet (filter_pairs) | 3.517 | Not run on this backend | 0.574 | — |
| Parakeet (Biotite atoms to result) | 5.691 | 4.112 | 0.437 | 0.340 |
| PyTorch (cdist + nonzero) | 0.919 | — | 0.045 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.473 | — | 0.899 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.976 | — | 0.317 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.604 | — | 0.270 |
| Parakeet (loop, 1T) | Not run on this backend | 19.476 | — | 0.288 |
| SciPy (cKDTree.query_pairs) | — | 6.042 | — | 0.007 |
| Biotite (CellList) | — | 8.050 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 1.621 | — | 1.364 |
| SciPy (cdist full matrix) | — | 113.397 | — | 0.116 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 89.083 | 202.205 | 0.732 | 0.649 |
| Parakeet (FASTQ text pairs to result) | 168.069 | 188.167 | 0.863 | 0.611 |
| Parakeet (read comprehension) | Not run on this backend | 196.733 | — | 0.710 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 561.649 | — | 0.994 |
| Numba (parallel rolling) | — | 529.288 | — | 4.082 |
| Biotite (KmerAlphabet) | — | 6,092.163 | — | 8.510 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.914 | Not run on this backend | 1.431 | — |
| Parakeet (list[str] to result) | 8.167 | 3.760 | 0.306 | 0.205 |
| Parakeet (packed, multicore) | Not run on this backend | 0.951 | — | 0.716 |
| Parakeet (packed, 1T) | Not run on this backend | 9.431 | — | 0.541 |
| Numba (same unitig scoring, parallel) | — | 0.335 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 18.212 | Not run on this backend | 1.072 | — |
| Parakeet (list[str] to abundance) | 69.235 | 56.621 | 1.568 | 0.891 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 10.370 | — | 0.797 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 142.771 | — | 0.797 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 76.829 | — | 0.693 |
| Numba (parallel EC + EM) | — | 11.284 | — | 4.815 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.883 | 4.208 | 2.498 | 1.086 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.694 | — | 1.981 |
| Parakeet (1T) | Not run on this backend | 27.278 | — | 0.032 |
| Numba (parallel, 32T) | — | 12.158 | — | 13.700 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,091.905 | — | 2.089 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.354 | 1.659 | 0.894 | 0.718 |
| Parakeet (pandas, dense keys) | 1.364 | 2.003 | 0.541 | 1.021 |
| Parakeet (SeriesGroupBy .agg) | 1.381 | 2.076 | 0.371 | 0.546 |
| Parakeet (pandas, dynamic keys) | 11.496 | 2.995 | 1.086 | 1.061 |
| Parakeet (direct pd.DataFrame) | 12.112 | 13.446 | 0.716 | 1.095 |
| pandas (eager) | — | 20.848 | — | 0.035 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 60.442 | 68.939 | 1.264 | 1.557 |
| Parakeet (direct pd.DataFrame) | 59.140 | 76.831 | 1.089 | 1.496 |
| pandas (eager) | — | 49.134 | — | 0.048 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 22.790 | 23.166 | 0.872 | 1.245 |
| Parakeet (direct pd.DataFrame) | 28.036 | 24.705 | 0.714 | 0.851 |
| pandas (eager) | — | 8.045 | — | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.194 | 1.624 | 0.422 | 0.376 |
| Parakeet (direct pd.DataFrame) | 1.943 | 2.911 | 0.268 | 0.292 |
| pandas (eager) | — | 5.010 | — | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.853 | 1.896 | 0.376 | 0.568 |
| Parakeet (direct pd.Series) | 8.784 | 2.069 | 0.254 | 0.301 |
| pandas (eager) | — | 21.087 | — | 0.034 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.658 | 5.783 | 0.656 | 0.572 |
| Parakeet (direct pd.Series) | 15.366 | 6.051 | 0.454 | 0.376 |
| pandas (eager) | — | 40.925 | — | 0.036 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.319 | 1.859 | 0.392 | 0.462 |
| Parakeet (direct pd.Series Arrow) | 1.477 | 2.143 | 0.259 | 0.297 |
| pandas (eager, object str) | — | 17.949 | — | 0.021 |
| pandas (eager, pyarrow str) | — | 18.225 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.089 | 10.902 | 0.518 | 0.681 |
| Parakeet (direct pd.Series Float64) | 10.915 | 12.798 | 0.447 | 0.394 |
| pandas (eager) | — | 28.269 | — | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.288 | 2.706 | 0.313 | 0.365 |
| Parakeet (direct pd.DataFrame) | 1.770 | 3.348 | 0.235 | 0.319 |
| pandas (eager) | — | 25.597 | — | 0.031 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.079 | 0.325 | 0.246 | 0.237 |
| Python class + NumPy (eager) | — | 1.544 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.613 | 2.216 | 0.215 | 0.196 |
| Parakeet (Alphabet LUT) | 1.854 | 1.032 | 0.212 | 0.186 |
| Parakeet (loop) | 1.146 | Not run on this backend | 0.220 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.549 | — | 0.277 |
| NumPy (broadcast) | — | 13.137 | — | 0.015 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 18.733 | 1.687 | 1.288 | 1.419 |
| pandas (eager) | — | 0.428 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.119 | 0.898 | 0.293 | 0.255 |
| pandas (eager) | — | 0.955 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.547 | 2.040 | 0.322 | 0.319 |
| pandas (eager) | — | 4.402 | — | 0.015 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.064 | 1.895 | 0.362 | 0.439 |
| pandas (eager) | — | 6.290 | — | 0.009 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.375 | 0.784 |
| Parakeet (comprehension) | 0.393 | 0.385 |
| Parakeet (par.* combinators) | 0.343 | 0.391 |
| Parakeet (par.map) | 0.374 | 0.380 |
| Parakeet (for loop) | 0.395 | 0.383 |
| Numba (parallel) | 0.048 | 1.105 |
| Faiss (IndexFlatL2) | 0.064 | 0.004 |
| SciPy (cKDTree) | 8.792 | 0.010 |
| scikit-learn (brute) | 1.112 | 0.030 |
| PyKeOps | 0.086 | 6.464 |
| PyTorch (cdist) | 226.804 | 0.295 |
| NumPy | 9.401 | 0.015 |
| JAX jit (blocked GEMM) | 0.596 | 0.204 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.001 | 0.372 |
| Parakeet (par.nn helpers) | 0.971 | 0.256 |
| Parakeet (comprehension) | 0.978 | 0.289 |
| Parakeet (par.* combinators) | 1.047 | 0.249 |
| Parakeet (for loop) | 0.883 | 0.277 |
| Numba (parallel) | 0.125 | 1.893 |
| PyKeOps | 0.232 | 6.481 |
| SciPy (cdist) | 1.598 | 0.011 |
| PyTorch (cdist) | 229.330 | 0.240 |
| NumPy | 10.402 | 0.012 |
| JAX jit (blocked GEMM) | 1.103 | 0.126 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.455 | 0.007 |
| Parakeet (comprehension) | 1.387 | 0.003 |
| Parakeet (par.* combinators) | 1.262 | 0.003 |
| Parakeet (par.map) | 1.366 | 0.003 |
| Parakeet (for loop) | 1.232 | 0.003 |
| Numba (parallel) | 2.967 | 0.004 |
| Faiss (IndexFlatL2) | 0.875 | 0.005 |
| SciPy (cKDTree) | 14.793 | 0.017 |
| scikit-learn (brute) | 18.210 | 0.021 |
| PyKeOps | 2.184 | 0.005 |
| PyTorch (cdist) | 234.404 | 0.248 |
| NumPy | 266.913 | 0.277 |
| JAX jit (blocked GEMM) | 5.355 | 0.097 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.988 | 0.006 |
| Parakeet (par.nn helpers) | 3.773 | 0.005 |
| Parakeet (comprehension) | 3.939 | 0.005 |
| Parakeet (par.* combinators) | 3.909 | 0.006 |
| Parakeet (for loop) | 4.019 | 0.006 |
| Numba (parallel) | 4.282 | 0.005 |
| PyKeOps | 4.415 | 0.007 |
| SciPy (cdist) | 78.579 | 0.086 |
| PyTorch (cdist) | 237.936 | 0.202 |
| NumPy | 301.109 | 0.294 |
| JAX jit (blocked GEMM) | 15.763 | 0.130 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.052 | 0.528 |
| Parakeet (par.nn helpers) | 1.893 | 0.429 |
| Parakeet (par.* combinators) | 1.939 | 0.622 |
| PyTorch SDPA | 762.160 | 0.635 |
| NumPy | 8.584 | 0.025 |
| JAX jit (causal SDPA) | 4.185 | 0.190 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.124 | 0.348 |
| Parakeet (par.nn helpers) | 1.775 | 0.334 |
| Parakeet (par.* combinators) | 1.902 | 0.404 |
| PyTorch (cross_entropy) | 0.930 | 0.014 |
| NumPy | 5.017 | 0.006 |
| JAX jit (blocked logsumexp) | 5.521 | 0.179 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.595 | 0.345 |
| Parakeet (comprehension) | 0.597 | 0.339 |
| Parakeet (NumPy broadcast) | 0.576 | 0.340 |
| Parakeet (for loop) | 0.663 | 0.335 |
| Numba (parallel) | 0.190 | 3.602 |
| Numba (serial) | 0.305 | 0.416 |
| PyTorch (scatter_add) | 0.608 | 0.001 |
| NumPy | 0.799 | 0.001 |
| JAX jit (segment sum) | 1.138 | 0.112 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.8 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`9896c6dc0c3a`](https://github.com/iskandr/parakeet/commit/9896c6dc0c3ac5f4e5919fbdd1a19dcf409c7906).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.8/benchmarks)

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
| Parakeet (planned) | 0.162 | 0.530 | 0.867 | 0.558 |
| Parakeet (source order) | 0.162 | 0.524 | 0.350 | 0.178 |
| JAX jit (factored) | 0.282 | 0.759 | 0.239 | 0.291 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.110 | 0.355 | 0.604 | 0.207 |
| Parakeet (source order) | 0.855 | 0.258 | 0.467 | 0.171 |
| JAX jit (factored) | 0.316 | 0.302 | 0.210 | 0.087 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.118 | 0.307 | 0.605 | 0.210 |
| Parakeet (source order) | 0.945 | 0.797 | 0.498 | 0.193 |
| JAX jit (factored) | 0.287 | 0.580 | 0.175 | 0.063 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.246 | 0.972 | 1.210 | 0.197 |
| Parakeet (separate projections) | 0.235 | 0.983 | 1.672 | 0.183 |
| JAX jit (factored) | 0.444 | 2.971 | 5.248 | 0.062 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.118 | Not run on this backend | 0.244 | — |
| Parakeet (NVRTC) | 0.121 | Not run on this backend | 0.100 | — |
| JAX jit | 0.297 | 0.511 | 0.094 | 0.015 |
| Parakeet (CPU) | Not run on this backend | 0.211 | — | 0.239 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.360 | 3.431 | 0.903 | 0.795 |
| JAX jit (sorted segment reductions) | 0.576 | 5.007 | 0.441 | 0.463 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.454 | 1.901 | 0.405 | 0.292 |
| JAX jit (rolling hyperplane JVP) | 3.299 | 8.303 | 0.210 | 0.332 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.519 | 1.397 | 0.683 | 0.675 |
| JAX jit (rolling hyperplanes) | 3.744 | 3.791 | 0.252 | 0.351 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.818 | 1.440 | 0.551 | 0.567 |
| Parakeet (Arrow input) | 4.480 | 7.927 | 0.343 | 0.209 |
| pandas Categorical | — | 0.050 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.114 | 2.051 | 0.236 | 0.176 |
| JAX jit (static dictionary) | 0.232 | 0.406 | 0.098 | 0.090 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.181 | 0.795 | 0.499 | 0.553 |
| JAX jit (packed gather) | 0.259 | 0.682 | 0.121 | 0.112 |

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
| Parakeet | 0.401 | 1.391 | 2.379 | 0.256 |
| PyTorch matmul | 0.042 | 77.851 | 0.230 | 0.074 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.396 | 2.486 | 1.521 | 0.269 |
| PyTorch matmul | 0.069 | 7.763 | 0.001 | 0.009 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.427 | 1.252 | 2.488 | 0.247 |
| PyTorch matmul | 0.032 | 79.569 | 0.184 | 0.080 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.402 | 1.606 | 1.564 | 0.278 |
| PyTorch matmul | 0.068 | 9.120 | 0.001 | 0.010 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.303 | 11.073 | 0.005 | 0.486 |
| PyTorch eager | 0.465 | 12.226 | 0.001 | 0.006 |
| torch.compile | 0.461 | 0.644 | 1.760 | 2.534 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 13.056 | 164.929 | 12.604 | 10.342 |
| PyTorch eager | 6.693 | 41.799 | 0.015 | 0.043 |
| torch.compile | 2.536 | 29.529 | 5.055 | 5.218 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.452 | 1.757 | 2.926 | 0.882 |
| PyTorch eager | 0.066 | 0.394 | 0.133 | 0.024 |
| torch.compile | 0.121 | 0.227 | 3.821 | 5.958 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.484 | 2.340 | 3.315 | 0.873 |
| xarray with CuPy | 0.611 | — | 0.294 | — |
| xarray with NumPy | — | 3.539 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.736 | 2.210 | 0.691 | 1.920 |
| xarray with CuPy | 0.827 | — | 0.145 | — |
| xarray with NumPy | — | 9.677 | — | 0.019 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.247 | 2.815 | 0.491 | 0.361 |
| CuPy sparse | 0.626 | — | 10.404 | — |
| SciPy sparse | — | 7.588 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.391 | 1.864 | 0.519 | 0.389 |
| CuPy | 1.895 | — | 7.348 | — |
| Parakeet (Arrow batch to result) | 1.888 | 2.575 | 0.003 | 0.002 |
| NumPy | — | 0.560 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 15.829 | 15.778 | 3.948 | 1.047 |
| CuPy | 0.977 | — | 1.347 | — |
| NumPy | — | 3.891 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.252 | 0.747 | 1.754 | 1.160 |
| CuPy | 0.918 | — | 2.202 | — |
| NumPy | — | 9.440 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.386 | 1.064 | 0.667 | 0.616 |
| CuPy | 0.525 | — | 1.242 | — |
| NumPy | — | 0.774 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.188 | 0.969 | 1.608 | 0.495 |
| CuPy | 0.315 | — | 0.336 | — |
| NumPy | — | 0.517 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.431 | 1.852 | 0.912 | 0.871 |
| CuPy | 0.917 | — | 0.107 | — |
| NumPy | — | 1.372 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.195 | 0.548 | 1.005 | 0.289 |
| CuPy | 0.131 | — | 0.316 | — |
| NumPy | — | 0.416 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.267 | 0.214 | 0.241 | 0.187 |
| RDKit bulk (CPU) | 0.030 | 0.032 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.817 | 10.113 | 0.010 | 0.010 |
| RDKit parse and bulk (CPU) | 5.675 | 6.637 | 0.006 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.8/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.211 | 0.763 | 0.660 | 0.625 |
| JAX ragged_dot | 0.426 | 5.791 | 3.792 | 0.159 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.186 | 0.356 | 0.264 | 0.220 |
| CuPy | 0.455 | — | 0.749 | — |
| NumPy | — | 1.679 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.181 | 0.303 | 0.236 | 0.189 |
| CuPy | 0.277 | — | 0.231 | — |
| NumPy | — | 0.988 | — | 0.002 |

<!-- end measurements -->
