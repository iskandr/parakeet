# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.11 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.11) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.656 | 418.726 | 1.154 | 1.235 |
| Parakeet (comprehension) | 29.654 | 425.451 | 0.300 | 0.792 |
| Parakeet (par.* combinators) | 31.582 | 383.705 | 0.815 | 0.731 |
| Parakeet (par.map) | 29.762 | 422.753 | 0.310 | 0.847 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.331 | — | 0.329 | — |
| torch.compile | 18.562 | — | 6.105 | — |
| torch.compile (broadcast) | 75.470 | — | 6.855 | — |
| JAX jit | 130.358 | — | 0.373 | — |
| JAX jit (blocked GEMM) | 24.823 | 603.920 | 2.668 | 0.782 |
| Faiss (IndexFlatL2) | 18.101 | 1,236.886 | 0.093 | 1.362 |
| PyKeOps | 42.824 | 1,202.616 | 0.173 | 7.477 |
| Numba (parallel) | — | 1,647.549 | — | 2.830 |
| SciPy (cKDTree) | — | 2,716.088 | — | 3.041 |
| scikit-learn (brute) | — | 10,412.191 | — | 10.580 |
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
| Parakeet (NumPy style) · untiled | 7.429 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.520 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.523 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.549 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.330 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.787 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.436 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.749 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.740 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.222 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.886 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.871 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.996 | 1,754.279 | 2.046 | 2.135 |
| Parakeet (par.nn helpers) | 68.584 | 1,752.119 | 0.337 | 2.036 |
| Parakeet (comprehension) | 68.362 | 1,742.468 | 1.030 | 2.033 |
| Parakeet (par.* combinators) | 68.873 | 1,830.371 | 0.342 | 2.068 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.877 | — | 0.089 | — |
| torch.compile | 34.984 | — | 4.179 | — |
| torch.compile (broadcast) | 92.628 | — | 3.446 | — |
| JAX jit | 148.431 | — | 8.001 | — |
| JAX jit (blocked GEMM) | 49.016 | 4,031.793 | 1.836 | 5.000 |
| PyKeOps | 46.511 | 2,345.018 | 0.144 | 7.828 |
| Numba (parallel) | — | 2,306.864 | — | 3.942 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.906 | 359.330 | 2.922 | 1.046 |
| Parakeet (par.nn helpers) | 19.862 | 361.456 | 0.255 | 1.029 |
| Parakeet (par.* combinators) | 17.745 | 349.131 | 2.929 | 1.130 |
| CuPy | 122.782 | — | 5.409 | — |
| PyTorch SDPA | 13.016 | 94,670.692 | 0.068 | 98.550 |
| torch.compile | 13.072 | — | 0.123 | — |
| JAX jit | 22.494 | — | 3.397 | — |
| JAX jit (causal SDPA) | 22.524 | 1,800.830 | 0.574 | 1.821 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.440 | 20.589 | 0.443 | 0.293 |
| Parakeet (comprehension) | 13.362 | 25.563 | 0.376 | 0.320 |
| Parakeet (NumPy broadcast) | 13.383 | 26.482 | 0.288 | 0.312 |
| Parakeet (for loop) | 13.385 | 26.753 | 0.319 | 0.308 |
| CuPy | 26.363 | — | 0.974 | — |
| PyTorch (scatter_add) | 26.355 | 92.936 | 0.068 | 0.103 |
| torch.compile | 13.243 | — | 1.017 | — |
| JAX jit | 16.041 | — | 0.172 | — |
| JAX jit (segment sum) | 16.611 | 62.354 | 0.144 | 0.142 |
| Numba (parallel) | — | 20.501 | — | 2.304 |
| Numba (serial) | — | 65.105 | — | 0.411 |
| NumPy | — | 151.929 | — | 0.156 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 112.672 | Not run on this backend | 1.498 | — |
| Parakeet (BFS->DFS, CUDA) | 119.068 | Not run on this backend | 1.284 | — |
| XGBoost (CUDA hist, 1 tree) | 12.949 | — | 0.084 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 25.663 | — | 1.001 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 13.389 | — | 1.141 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 25.416 | — | 0.933 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 12.351 | — | 1.272 |
| scikit-learn (HistGB) | — | 72.914 | — | 0.106 |
| LightGBM (1 tree) | — | 4.666 | — | 0.035 |
| XGBoost (hist, 1 tree) | — | 2.960 | — | 0.020 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 70.475 | Not run on this backend | 0.076 | — |
| Parakeet (BFS->DFS, CUDA) | 77.460 | Not run on this backend | 0.079 | — |
| XGBoost (CUDA hist, 1 tree) | 5.859 | — | 0.038 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.588 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.967 | — | 0.008 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.415 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.774 | — | 0.007 |
| scikit-learn (HistGB) | — | 56.452 | — | 0.069 |
| LightGBM (1 tree) | — | 6.068 | — | 0.028 |
| XGBoost (hist, 1 tree) | — | 2.996 | — | 0.041 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.842 | 2,082.758 | 2.116 | 2.356 |
| Parakeet (par.nn helpers) | 37.554 | 2,032.401 | 0.274 | 2.271 |
| Parakeet (par.* combinators) | 37.477 | 2,080.022 | 0.586 | 2.271 |
| CuPy | 74.862 | — | 0.652 | — |
| PyTorch (cross_entropy) | 19.431 | 707.397 | 0.022 | 0.783 |
| torch.compile | 12.530 | — | 1.955 | — |
| JAX jit | 16.607 | — | 4.913 | — |
| JAX jit (blocked logsumexp) | 21.499 | 1,605.921 | 0.936 | 1.723 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.497 | 30.113 | 0.472 | 0.149 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.377 | 34.115 | 9.191 | 7.933 | 5.6e-08 | 9.9e-08 | 123 |
| Parakeet par.nn.Module FP32 | 2.245 | 51.608 | 4.981 | 7.698 | 6.5e-08 | 1e-07 | 98 |
| Parakeet NumPy functional TF32 | 2.272 | Not run on this backend | 8.014 | — | 7.2e-05 | — | 109 |
| Parakeet par.nn.Module TF32 | 2.196 | Not run on this backend | 4.795 | — | 7.3e-05 | — | 98 |
| torch.compile FP32 | 3.170 | 60.234 | 13.623 | 25.591 | 6.1e-08 | 1e-07 | — |
| torch.compile TF32 | 3.220 | — | 4.891 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 3.370 | — | 8.319 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.347 | 34.695 | 20.602 | 1.397 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.660 | — | 6.513 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 16.088 | 228.058 | 0.028 | 0.509 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.168 | 447.110 | 9.114 | 15.819 | 2.1e-07 | 2e-07 | 202 |
| Parakeet par.nn.Module FP32 | 14.983 | 328.572 | 6.567 | 14.656 | 2.1e-07 | 1.7e-07 | 183 |
| Parakeet NumPy functional TF32 | 6.777 | Not run on this backend | 6.891 | — | 7.8e-05 | — | 202 |
| Parakeet par.nn.Module TF32 | 6.253 | Not run on this backend | 4.792 | — | 7.9e-05 (1 outlier leaf) | — | 183 |
| torch.compile FP32 | 8.316 | 160.175 | 10.545 | 13.846 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.106 | — | 8.224 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.332 | — | 8.636 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.624 | 293.588 | 29.614 | 1.426 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.241 | — | 9.199 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.831 | 1,108.502 | 0.101 | 1.879 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 54.359 | 1,762.780 | 9.143 | 28.001 | 1.7e-07 | 1.1e-07 | 295 |
| Parakeet par.nn.Module FP32 | 57.036 | 1,515.374 | 8.813 | 26.575 | 1.7e-07 | 1.1e-07 | 268 |
| Parakeet NumPy functional TF32 | 23.680 | Not run on this backend | 6.568 | — | 8.2e-05 (5 outlier leaves) | — | 289 |
| Parakeet par.nn.Module TF32 | 24.022 | Not run on this backend | 6.273 | — | 8.2e-05 (4 outlier leaves) | — | 262 |
| torch.compile FP32 | 44.377 | 809.804 | 13.762 | 17.387 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.457 | — | 11.340 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.517 | — | 10.121 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.514 | 1,144.851 | 32.394 | 2.544 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 18.260 | — | 9.253 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.11/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.929 | 0.502 |
| Parakeet TF32 PTX | 5.978 | 16.339 |
| Parakeet TF32 NVRTC | 7.211 | 12.562 |
| Parakeet TF32 nvcc | 6.107 | 12.343 |
| torch.compile FP32 | 9.992 | 1.799 |
| torch.compile TF32 | 5.099 | 0.605 |
| torch.compile SDPA TF32 | 5.274 | 0.578 |
| JAX jit FP32 | 10.647 | 30.778 |
| JAX jit TF32 | 5.152 | 8.411 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 30.518 | 1,239.139 | 0.536 | 2.606 |
| Parakeet (2D comprehension) | 24.666 | 1,031.639 | 0.320 | 1.240 |
| PyTorch (CUDA eager) | 301.465 | — | 0.364 | — |
| PyTorch (CUDA torch.compile) | 19.838 | — | 109.061 | — |
| JAX (CUDA jit) | 21.960 | — | 6.032 | — |
| Numba (parallel) | — | 1,030.606 | — | 1.837 |
| PyTorch (shifted stencil) | — | 15,769.084 | — | 16.573 |
| JAX (jit shifted stencil) | — | 2,215.269 | — | 3.178 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.353 | 978.719 | 2.337 | 1.714 |
| Parakeet (online parfor, O(N) mem) | 849.382 | 1,135.549 | 1.293 | 1.731 |
| PyTorch (CUDA eager) | 46.193 | — | 0.245 | — |
| PyTorch (CUDA torch.compile) | 16.072 | — | 23.303 | — |
| JAX (CUDA jit) | 12.199 | — | 4.243 | — |
| SciPy (cdist + logsumexp) | — | 23,342.183 | — | 22.522 |
| Numba (parallel online) | — | 1,152.271 | — | 3.663 |
| PyTorch (cdist + logsumexp) | — | 2,798.756 | — | 2.792 |
| JAX (jit + logsumexp) | — | 1,851.994 | — | 1.655 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.747 | 671.899 | 0.255 | 0.895 |
| Parakeet (NumPy vectorized) | 10.596 | 751.344 | 0.536 | 1.183 |
| PyTorch (CUDA eager) | 869.754 | — | 0.870 | — |
| JAX (CUDA jit) | 34.463 | — | 0.202 | — |
| NumPy (vectorized RK4) | — | 27,622.293 | — | 31.088 |
| Numba (parallel) | — | 630.167 | — | 1.409 |
| PyTorch (vectorized RK4) | — | 11,295.237 | — | 9.848 |
| JAX (jit + fori_loop) | — | 5,348.616 | — | 5.206 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 813.421 | 990.389 | 1.434 | 1.450 |
| Parakeet (par.value_and_grad) | 69.216 | 2,864.489 | 0.778 | 3.479 |
| Parakeet (closed-form grad) | 67.973 | 3,083.481 | 0.663 | 3.141 |
| PyTorch (CUDA autograd) | 34.943 | — | 0.132 | — |
| JAX (CUDA jit + value_and_grad) | 31.217 | — | 0.517 | — |
| NumPy (vectorized GD) | — | 2,484.818 | — | 2.791 |
| Numba (parallel) | — | 128.495 | — | 1.633 |
| PyTorch (autograd GD) | — | 8,307.132 | — | 6.645 |
| JAX (jit + value_and_grad) | — | 5,295.228 | — | 5.511 |
| scikit-learn (L-BFGS solver) | — | 899.037 | — | 0.767 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.269 | 18.256 | 0.326 | 0.646 |
| JAX (sorted segment sum) | 6.593 | — | 0.212 | — |
| Parakeet (comprehension) | Not run on this backend | 15.389 | — | 0.273 |
| Parakeet (loop, 1T) | Not run on this backend | 18.761 | — | 0.307 |
| SciPy (scipy.sparse CSR) | — | 53.094 | — | 0.054 |
| Numba (parallel) | — | 15.511 | — | 0.910 |
| PyTorch (sparse CSR mm) | — | 20.802 | — | 0.039 |
| JAX (jit segment_sum) | — | 137.159 | — | 0.370 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.159 | 1.565 | 0.360 | 0.294 |
| JAX (batched anti-diagonals) | 3.741 | — | 0.139 | — |
| Parakeet (loop, 1T) | Not run on this backend | 29.231 | — | 0.281 |
| Numba (parallel) | — | 0.898 | — | 1.092 |
| NumPy (anti-diagonal batched) | — | 1,047.353 | — | 1.092 |
| PyTorch (anti-diagonal batched) | — | 183.320 | — | 0.168 |
| JAX (vmap + lax.scan) | — | 60.262 | — | 0.418 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.283 | 2.700 | 0.387 | 0.313 |
| JAX (jit + lax.scan) | 2.923 | 35.932 | 0.143 | 0.253 |
| NumPy (batched vectorized) | — | 392.744 | — | 0.440 |
| Numba (parallel) | — | 1.922 | — | 1.695 |
| PyTorch (batched vectorized) | — | 62.421 | — | 0.071 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.220 | 4.093 | 0.457 | 1.964 |
| Parakeet (par.map) | 0.207 | Not run on this backend | 0.267 | — |
| Parakeet (comprehension) | 0.210 | 4.184 | 0.251 | 0.213 |
| PyTorch (torch.compile) | 0.134 | — | 2.756 | — |
| PyTorch (eager) | 0.660 | — | 0.066 | — |
| JAX (jit) | 0.275 | — | 0.169 | — |
| Parakeet (par operators) | Not run on this backend | 3.742 | — | 0.232 |
| Parakeet (loop, 1T) | Not run on this backend | 4.190 | — | 0.212 |
| NumPy (broadcast) | — | 125.049 | — | 0.148 |
| Numba (parallel) | — | 1.947 | — | 1.009 |
| Numba (1T) | — | 90.924 | — | 0.337 |
| PyTorch (CPU) | — | 1,199.855 | — | 1.252 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.181 | Not run on this backend | 0.259 | — |
| Parakeet (comprehension) | 0.177 | 3.697 | 0.302 | 0.194 |
| JAX (jit) | 4.490 | — | 0.136 | — |
| Parakeet (par operators) | Not run on this backend | 3.571 | — | 0.203 |
| Parakeet (loop, 1T) | Not run on this backend | 96.157 | — | 0.262 |
| NumPy (vectorized) | — | 1,114.091 | — | 0.834 |
| Numba (parallel) | — | 6.301 | — | 0.634 |
| Numba (1T) | — | 89.277 | — | 0.297 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.402 | Not run on this backend | 0.561 | — |
| Parakeet (NumPy) | 0.397 | 1.225 | 0.488 | 0.230 |
| Parakeet (comprehension) | 0.394 | 1.120 | 0.469 | 0.255 |
| PyTorch (torch.compile) | 0.480 | — | 1.157 | — |
| JAX (jit) | 0.458 | — | 1.802 | — |
| Parakeet (par operators) | Not run on this backend | 1.158 | — | 0.246 |
| Parakeet (loop, 1T) | Not run on this backend | 19.711 | — | 0.322 |
| NumPy (broadcast) | — | 1,025.175 | — | 1.023 |
| Numba (parallel) | — | 1.879 | — | 0.575 |
| PyTorch (broadcast) | — | 313.609 | — | 0.309 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.493 | 14.155 | 0.365 | 0.365 |
| Parakeet (par.parfor) | 0.491 | Not run on this backend | 0.287 | — |
| Parakeet (comprehension) | 0.669 | 26.076 | 0.406 | 0.362 |
| PyTorch (torch.compile) | 0.285 | — | 3.662 | — |
| JAX (jit) | 2.091 | — | 0.100 | — |
| Parakeet (par operators) | Not run on this backend | 18.193 | — | 0.319 |
| Parakeet (loop, 1T) | Not run on this backend | 17.973 | — | 0.289 |
| NumPy (slicing) | — | 27.017 | — | 0.030 |
| Numba (parallel) | — | 2.374 | — | 0.555 |
| PyTorch (conv2d) | — | 45.374 | — | 0.060 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.447 | Not run on this backend | 0.539 | — |
| JAX (associative_scan) | 0.793 | — | 1.525 | — |
| Parakeet (parallel scan) | Not run on this backend | 15.109 | — | 0.278 |
| Parakeet (SciPy lfilter) | Not run on this backend | 14.820 | — | 0.404 |
| Parakeet (1T) | Not run on this backend | 32.175 | — | 0.204 |
| SciPy (lfilter) | — | 67.309 | — | 0.065 |
| Numba (1T) | — | 25.826 | — | 0.168 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.507 | 13.229 | 0.878 | 0.543 |
| Parakeet (comprehension) | 1.514 | 13.326 | 0.759 | 0.506 |
| PyTorch (torch.compile) | 0.465 | — | 2.122 | — |
| JAX (jit) | 1.038 | — | 0.465 | — |
| Parakeet (loop, 1T) | Not run on this backend | 82.909 | — | 0.426 |
| NumPy (matmul + add.at) | — | 136.811 | — | 0.135 |
| Numba (parallel) | — | 9.283 | — | 3.268 |
| PyTorch (cdist + scatter) | — | 258.848 | — | 0.269 |
| scikit-learn (KMeans, 1 iter) | — | 53.985 | — | 0.098 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.11/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.446 | Not run on this backend | 0.510 | — |
| Parakeet (Biotite sequences to score) | 16.255 | 3.561 | 0.708 | 0.521 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.885 | — | 0.349 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.332 | — | 0.580 |
| Parakeet (traceback, 1T) | Not run on this backend | 19.526 | — | 0.612 |
| Biopython (C PairwiseAligner) | — | 16.565 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 24.518 | — | 0.028 |
| parasail (C SIMD) | — | 13.024 | — | 0.013 |
| Numba (parallel) | — | 0.395 | — | 1.383 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.914 | Not run on this backend | 0.828 | — |
| Parakeet (list[str] to result) | 5.196 | 1.905 | 0.605 | 0.352 |
| Parakeet (pandas Arrow strings to result) | 4.809 | 1.428 | 0.370 | 0.340 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.671 | — | 0.710 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.890 | — | 0.271 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.996 | — | 0.248 |
| edlib (C++ Myers) | — | 7.326 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.937 | — | 0.005 |
| Numba (parallel) | — | 0.141 | — | 2.524 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.310 | Not run on this backend | 1.576 | — |
| PyTorch (torch.compile float32) | 0.758 | — | 2.440 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 27.251 | — | 1.966 |
| Parakeet (tiled, 1T) | Not run on this backend | 56.805 | — | 0.450 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.892 | — | 0.225 |
| RDKit (C++ BulkTanimoto) | — | 315.556 | — | 0.311 |
| Numba (parallel) | — | 8.051 | — | 0.867 |
| SciPy (cdist jaccard) | — | 8,000.582 | — | 8.152 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.859 | Not run on this backend | 4.381 | — |
| Parakeet (comprehension) | 1.166 | Not run on this backend | 4.493 | — |
| Parakeet (Biotite atoms to result) | 1.692 | Not run on this backend | 4.112 | — |
| PyTorch (batched SVD) | 1.785 | 7.553 | 0.747 | 0.029 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.128 | — | 2.952 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.998 | — | 3.089 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.404 | — | 2.374 |
| NumPy (batched SVD) | — | 27.781 | — | 0.028 |
| Biotite (batched f32) | — | 27.850 | — | 0.028 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.065 | — | 3.167 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.386 | Not run on this backend | 0.264 | — |
| PyTorch (scatter_add) | 0.845 | — | 0.025 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 30.111 | — | 0.339 |
| Parakeet (scatter, 1T) | Not run on this backend | 30.579 | — | 0.235 |
| Parakeet (naive loop, 1T) | Not run on this backend | 20.300 | — | 0.232 |
| NumPy (6× bincount) | — | 37.206 | — | 0.049 |
| Numba (1T) | — | 8.042 | — | 0.272 |
| Numba (parallel) | — | 81.150 | — | 3.454 |
| PyTorch (scatter) | — | 31.468 | — | 0.029 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.167 | 1.985 | 0.609 | 0.406 |
| Parakeet (par.parfor) | 0.153 | 1.045 | 0.369 | 0.285 |
| Parakeet (NumPy) | 0.356 | 7.748 | 1.385 | 1.516 |
| Parakeet (Biotite atoms to result) | 1.602 | Not run on this backend | 4.413 | — |
| PyTorch (torch.compile) | 0.092 | — | 1.697 | — |
| JAX (jit) | 0.233 | — | 0.405 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.698 | — | 0.315 |
| NumPy (broadcast) | — | 33.936 | — | 0.042 |
| Biotite (dihedral) | — | 45.361 | — | 0.042 |
| Numba (parallel) | — | 0.529 | — | 1.015 |
| PyTorch (vectorized) | — | 14.716 | — | 0.020 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 8.470 | — | 4.425 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.670 | Not run on this backend | 0.439 | — |
| Parakeet (filter_pairs) | 3.587 | Not run on this backend | 0.498 | — |
| Parakeet (Biotite atoms to result) | 6.236 | 3.804 | 0.426 | 0.345 |
| PyTorch (cdist + nonzero) | 0.888 | — | 0.038 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.604 | — | 0.887 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.116 | — | 0.305 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.904 | — | 0.288 |
| Parakeet (loop, 1T) | Not run on this backend | 18.281 | — | 0.278 |
| SciPy (cKDTree.query_pairs) | — | 5.850 | — | 0.006 |
| Biotite (CellList) | — | 8.176 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.440 | — | 1.399 |
| SciPy (cdist full matrix) | — | 110.365 | — | 0.117 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 123.223 | 172.192 | 0.722 | 0.611 |
| Parakeet (FASTQ text pairs to result) | 193.931 | 170.989 | 0.726 | 0.624 |
| Parakeet (read comprehension) | Not run on this backend | 161.268 | — | 0.707 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 582.883 | — | 0.986 |
| Numba (parallel rolling) | — | 541.233 | — | 4.271 |
| Biotite (KmerAlphabet) | — | 6,216.225 | — | 10.802 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.757 | Not run on this backend | 0.864 | — |
| Parakeet (list[str] to result) | 7.712 | 3.291 | 0.265 | 0.217 |
| Parakeet (packed, multicore) | Not run on this backend | 1.064 | — | 1.183 |
| Parakeet (packed, 1T) | Not run on this backend | 10.079 | — | 0.556 |
| Numba (same unitig scoring, parallel) | — | 0.298 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 17.440 | Not run on this backend | 0.972 | — |
| Parakeet (list[str] to abundance) | 56.483 | 58.917 | 1.321 | 0.957 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.761 | — | 0.763 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 143.123 | — | 0.773 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 76.362 | — | 0.691 |
| Numba (parallel EC + EM) | — | 12.083 | — | 5.190 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 22.053 | 3.691 | 2.310 | 1.167 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 2.764 | — | 1.969 |
| Parakeet (1T) | Not run on this backend | 25.051 | — | 0.030 |
| Numba (parallel, 32T) | — | 10.892 | — | 13.631 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,210.222 | — | 2.166 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.331 | 1.746 | 0.910 | 0.768 |
| Parakeet (pandas, dense keys) | 1.345 | 2.195 | 0.456 | 1.114 |
| Parakeet (SeriesGroupBy .agg) | 1.362 | 1.970 | 0.315 | 0.590 |
| Parakeet (pandas, dynamic keys) | 11.941 | 14.051 | 0.889 | 1.110 |
| Parakeet (direct pd.DataFrame) | 11.244 | 16.184 | 0.611 | 1.132 |
| pandas (eager) | — | 24.048 | — | 0.040 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 56.787 | 77.231 | 1.090 | 1.571 |
| Parakeet (direct pd.DataFrame) | 57.609 | 80.611 | 0.904 | 1.620 |
| pandas (eager) | — | 51.394 | — | 0.052 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 19.940 | 23.202 | 0.715 | 1.311 |
| Parakeet (direct pd.DataFrame) | 24.618 | 24.850 | 0.526 | 0.891 |
| pandas (eager) | — | 9.092 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.212 | 1.717 | 0.355 | 0.407 |
| Parakeet (direct pd.DataFrame) | 1.854 | 2.762 | 0.230 | 0.329 |
| pandas (eager) | — | 5.394 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.681 | 2.291 | 0.590 | 0.940 |
| Parakeet (direct pd.Series) | 7.052 | 2.870 | 0.433 | 0.713 |
| pandas (eager) | — | 23.353 | — | 0.042 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.972 | 5.662 | 0.599 | 0.581 |
| Parakeet (direct pd.Series) | 14.350 | 5.820 | 0.400 | 0.386 |
| pandas (eager) | — | 42.289 | — | 0.040 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.131 | 1.702 | 0.344 | 0.523 |
| Parakeet (direct pd.Series Arrow) | 1.308 | 2.208 | 0.230 | 0.290 |
| pandas (eager, object str) | — | 18.261 | — | 0.027 |
| pandas (eager, pyarrow str) | — | 18.599 | — | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.822 | 9.748 | 0.442 | 0.676 |
| Parakeet (direct pd.Series Float64) | 12.538 | 11.068 | 0.339 | 0.383 |
| pandas (eager) | — | 28.500 | — | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.269 | 2.508 | 0.267 | 0.368 |
| Parakeet (direct pd.DataFrame) | 1.673 | 3.171 | 0.205 | 0.320 |
| pandas (eager) | — | 21.792 | — | 0.032 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.968 | 0.251 | 0.210 | 0.234 |
| Python class + NumPy (eager) | — | 1.411 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.584 | 2.293 | 0.175 | 0.189 |
| Parakeet (Alphabet LUT) | 1.655 | 0.956 | 0.173 | 0.181 |
| Parakeet (loop) | 1.157 | Not run on this backend | 0.191 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.421 | — | 0.211 |
| NumPy (broadcast) | — | 5.720 | — | 0.007 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 17.813 | 1.521 | 1.108 | 1.364 |
| pandas (eager) | — | 0.448 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.117 | 0.770 | 0.243 | 0.257 |
| pandas (eager) | — | 1.133 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.490 | 1.726 | 0.277 | 0.334 |
| pandas (eager) | — | 4.794 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.131 | 1.728 | 0.308 | 0.441 |
| pandas (eager) | — | 5.906 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.334 | 0.777 |
| Parakeet (comprehension) | 0.370 | 0.389 |
| Parakeet (par.* combinators) | 0.350 | 0.410 |
| Parakeet (par.map) | 0.397 | 0.399 |
| Parakeet (for loop) | 0.327 | 0.393 |
| Numba (parallel) | 0.048 | 1.129 |
| Faiss (IndexFlatL2) | 0.066 | 0.004 |
| SciPy (cKDTree) | 8.947 | 0.017 |
| scikit-learn (brute) | 1.162 | 0.018 |
| PyKeOps | 0.107 | 6.503 |
| PyTorch (cdist) | 229.413 | 0.274 |
| NumPy | 10.073 | 0.016 |
| JAX jit (blocked GEMM) | 0.616 | 0.230 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.988 | 0.409 |
| Parakeet (par.nn helpers) | 0.991 | 0.274 |
| Parakeet (comprehension) | 0.999 | 0.303 |
| Parakeet (par.* combinators) | 1.010 | 0.266 |
| Parakeet (for loop) | 0.871 | 0.296 |
| Numba (parallel) | 0.122 | 1.918 |
| PyKeOps | 0.202 | 6.503 |
| SciPy (cdist) | 1.464 | 0.008 |
| PyTorch (cdist) | 241.861 | 0.219 |
| NumPy | 10.379 | 0.011 |
| JAX jit (blocked GEMM) | 1.200 | 0.096 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.505 | 0.003 |
| Parakeet (comprehension) | 1.464 | 0.002 |
| Parakeet (par.* combinators) | 1.387 | 0.002 |
| Parakeet (par.map) | 1.524 | 0.002 |
| Parakeet (for loop) | 1.351 | 0.002 |
| Numba (parallel) | 3.189 | 0.004 |
| Faiss (IndexFlatL2) | 1.258 | 0.012 |
| SciPy (cKDTree) | 15.338 | 0.017 |
| scikit-learn (brute) | 20.778 | 0.022 |
| PyKeOps | 2.224 | 0.005 |
| PyTorch (cdist) | 237.464 | 0.267 |
| NumPy | 260.869 | 0.279 |
| JAX jit (blocked GEMM) | 5.130 | 0.093 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.832 | 0.005 |
| Parakeet (par.nn helpers) | 3.916 | 0.005 |
| Parakeet (comprehension) | 3.763 | 0.004 |
| Parakeet (par.* combinators) | 3.797 | 0.005 |
| Parakeet (for loop) | 3.880 | 0.005 |
| Numba (parallel) | 4.240 | 0.005 |
| PyKeOps | 4.603 | 0.006 |
| SciPy (cdist) | 77.915 | 0.078 |
| PyTorch (cdist) | 227.860 | 0.330 |
| NumPy | 283.858 | 0.295 |
| JAX jit (blocked GEMM) | 11.358 | 0.118 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.538 | 0.732 |
| Parakeet (par.nn helpers) | 1.431 | 0.741 |
| Parakeet (par.* combinators) | 1.547 | 0.885 |
| PyTorch SDPA | 622.957 | 1.102 |
| NumPy | 7.707 | 0.093 |
| JAX jit (causal SDPA) | 3.151 | 0.103 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.265 | 0.331 |
| Parakeet (par.nn helpers) | 1.195 | 0.333 |
| Parakeet (par.* combinators) | 1.358 | 0.373 |
| PyTorch (cross_entropy) | 0.489 | 0.024 |
| NumPy | 4.278 | 0.004 |
| JAX jit (blocked logsumexp) | 4.480 | 0.201 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.538 | 0.368 |
| Parakeet (comprehension) | 0.569 | 0.328 |
| Parakeet (NumPy broadcast) | 0.544 | 0.313 |
| Parakeet (for loop) | 0.534 | 0.306 |
| Numba (parallel) | 0.160 | 2.661 |
| Numba (serial) | 0.273 | 0.390 |
| PyTorch (scatter_add) | 0.482 | 0.001 |
| NumPy | 0.717 | 0.001 |
| JAX jit (segment sum) | 0.982 | 0.101 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.11 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`70ef4517f5aa`](https://github.com/iskandr/parakeet/commit/70ef4517f5aa7c2acf1ce76325793f907a090e58).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.11/benchmarks)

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
| Parakeet (planned) | 0.149 | 0.479 | 0.790 | 0.587 |
| Parakeet (source order) | 0.142 | 0.516 | 0.302 | 0.177 |
| JAX jit (factored) | 0.182 | 0.490 | 0.193 | 0.110 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.092 | 0.549 | 0.540 | 0.199 |
| Parakeet (source order) | 0.839 | 0.345 | 0.399 | 0.176 |
| JAX jit (factored) | 0.153 | 0.158 | 0.182 | 0.086 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.102 | 0.365 | 0.529 | 0.214 |
| Parakeet (source order) | 0.915 | 0.685 | 0.433 | 0.193 |
| JAX jit (factored) | 0.182 | 0.407 | 0.142 | 0.072 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.220 | 1.020 | 1.095 | 0.199 |
| Parakeet (separate projections) | 0.218 | 1.104 | 1.447 | 0.192 |
| JAX jit (factored) | 0.308 | 3.371 | 4.243 | 0.062 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.096 | Not run on this backend | 0.207 | — |
| Parakeet (NVRTC) | 0.109 | Not run on this backend | 0.084 | — |
| JAX jit | 0.241 | 0.551 | 0.082 | 0.018 |
| Parakeet (CPU) | Not run on this backend | 0.176 | — | 0.256 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.318 | 3.027 | 0.786 | 0.784 |
| JAX jit (sorted segment reductions) | 0.483 | 4.903 | 0.395 | 0.449 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.393 | 1.750 | 0.366 | 0.306 |
| JAX jit (rolling hyperplane JVP) | 3.141 | 7.922 | 0.165 | 0.307 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.485 | 1.624 | 0.604 | 0.680 |
| JAX jit (rolling hyperplanes) | 2.788 | 3.809 | 0.227 | 0.308 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.820 | 1.403 | 0.481 | 0.731 |
| Parakeet (Arrow input) | 4.933 | 10.063 | 0.279 | 0.244 |
| pandas Categorical | — | 0.083 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.093 | 2.281 | 0.201 | 0.197 |
| JAX jit (static dictionary) | 0.173 | 0.278 | 0.078 | 0.109 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.153 | 0.832 | 0.421 | 0.647 |
| JAX jit (packed gather) | 0.168 | 0.821 | 0.098 | 0.141 |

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
| Parakeet | 0.355 | 2.087 | 2.134 | 0.308 |
| PyTorch matmul | 0.033 | 76.634 | 0.179 | 0.096 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.359 | 2.740 | 1.438 | 0.300 |
| PyTorch matmul | 0.051 | 7.431 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.366 | 3.660 | 1.994 | 0.300 |
| PyTorch matmul | 0.025 | 75.601 | 0.142 | 0.075 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.367 | 1.028 | 1.317 | 0.280 |
| PyTorch matmul | 0.054 | 8.762 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.265 | 11.180 | 0.005 | 0.498 |
| PyTorch eager | 0.399 | 21.934 | 0.001 | 0.028 |
| torch.compile | 0.482 | 0.560 | 1.332 | 2.839 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 14.546 | 176.258 | 10.307 | 10.652 |
| PyTorch eager | 5.390 | 46.197 | 0.010 | 0.154 |
| torch.compile | 2.121 | 26.977 | 4.135 | 5.359 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.403 | 1.664 | 2.407 | 1.244 |
| PyTorch eager | 0.054 | 24.990 | 0.085 | 0.064 |
| torch.compile | 0.096 | 0.293 | 3.167 | 6.467 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.412 | 2.552 | 2.927 | 0.892 |
| xarray with CuPy | 0.516 | — | 0.232 | — |
| xarray with NumPy | — | 4.417 | — | 0.011 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.247 | 2.579 | 0.588 | 1.941 |
| xarray with CuPy | 0.762 | — | 0.126 | — |
| xarray with NumPy | — | 10.256 | — | 0.020 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.237 | 2.598 | 0.432 | 0.353 |
| CuPy sparse | 0.525 | — | 9.178 | — |
| SciPy sparse | — | 7.724 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.362 | 1.653 | 0.461 | 0.404 |
| CuPy | 1.536 | — | 6.074 | — |
| Parakeet (Arrow batch to result) | 1.688 | 2.218 | 0.003 | 0.002 |
| NumPy | — | 0.533 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 11.914 | 17.826 | 3.402 | 1.063 |
| CuPy | 0.839 | — | 1.089 | — |
| NumPy | — | 3.962 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.974 | 0.658 | 1.474 | 1.129 |
| CuPy | 0.780 | — | 1.791 | — |
| NumPy | — | 9.742 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.356 | 1.924 | 0.607 | 0.606 |
| CuPy | 0.431 | — | 1.104 | — |
| NumPy | — | 0.972 | — | 0.003 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.171 | 0.988 | 1.276 | 0.513 |
| CuPy | 0.270 | — | 0.298 | — |
| NumPy | — | 0.544 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.378 | 1.889 | 0.767 | 0.933 |
| CuPy | 0.717 | — | 0.095 | — |
| NumPy | — | 1.440 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.168 | 0.512 | 0.890 | 0.321 |
| CuPy | 0.112 | — | 0.262 | — |
| NumPy | — | 0.414 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.258 | 0.208 | 0.209 | 0.192 |
| RDKit bulk (CPU) | 0.027 | 0.032 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.333 | 9.405 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 5.340 | 5.751 | 0.005 | 0.007 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.11/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.179 | 0.789 | 0.556 | 0.682 |
| JAX ragged_dot | 0.355 | 5.817 | 3.133 | 0.164 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.163 | 0.440 | 0.233 | 0.227 |
| CuPy | 0.357 | — | 0.648 | — |
| NumPy | — | 1.650 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.148 | 0.226 | 0.220 | 0.189 |
| CuPy | 0.228 | — | 0.179 | — |
| NumPy | — | 0.990 | — | 0.001 |

<!-- end measurements -->
