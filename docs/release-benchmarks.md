# Release benchmarks

<a id="overview"></a>

Parakeet v1.41.1 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.41.1) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.452 | 415.488 | 0.670 | 1.103 |
| Parakeet (comprehension) | 29.449 | 426.949 | 0.586 | 0.771 |
| Parakeet (par.* combinators) | 31.432 | 363.694 | 0.587 | 0.804 |
| Parakeet (par.map) | 29.447 | 421.985 | 0.234 | 0.794 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.204 | — | 0.224 | — |
| torch.compile | 19.126 | — | 5.251 | — |
| torch.compile (broadcast) | 78.806 | — | 6.843 | — |
| JAX jit | 129.955 | — | 0.314 | — |
| JAX jit (blocked GEMM) | 24.794 | 668.392 | 2.130 | 0.999 |
| Faiss (IndexFlatL2) | 17.540 | 1,341.333 | 0.088 | 1.440 |
| PyKeOps | 42.724 | 1,232.046 | 0.149 | 7.420 |
| Numba (parallel) | — | 1,567.863 | — | 2.836 |
| SciPy (cKDTree) | — | 12,516.594 | — | 12.176 |
| scikit-learn (brute) | — | 9,632.357 | — | 9.790 |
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
| Parakeet (NumPy style) · untiled | 0.399 | — | 4,096.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.171 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 0.499 | — | 4,108.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.174 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 1.021 | — | 16,384.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.240 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 1.137 | — | 16,396.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.242 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 3.502 | — | 65,536.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.464 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.943 | — | 40,903.5 | 0.0 |
| Parakeet (combinators) · tiled | 0.459 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.066 | 1,194.630 | 1.884 | 1.662 |
| Parakeet (par.nn helpers) | 67.990 | 1,220.762 | 0.332 | 1.510 |
| Parakeet (comprehension) | 67.648 | 1,686.708 | 0.995 | 1.978 |
| Parakeet (par.* combinators) | 68.099 | 1,205.898 | 0.328 | 1.493 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.766 | — | 0.093 | — |
| torch.compile | 37.150 | — | 3.758 | — |
| torch.compile (broadcast) | 97.439 | — | 3.188 | — |
| JAX jit | 149.512 | — | 7.049 | — |
| JAX jit (blocked GEMM) | 50.334 | 4,441.312 | 1.381 | 5.098 |
| PyKeOps | 46.544 | 2,249.107 | 0.137 | 8.438 |
| Numba (parallel) | — | 2,274.892 | — | 3.865 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.548 | 2,593.291 | 2.542 | 2.870 |
| Parakeet (par.nn helpers) | 19.537 | 2,582.581 | 0.260 | 2.866 |
| Parakeet (par.* combinators) | 19.925 | 46,125.474 | 0.311 | 47.642 |
| CuPy | 125.230 | — | 4.747 | — |
| PyTorch SDPA | 13.886 | 90,449.155 | 0.066 | 92.607 |
| torch.compile | 14.034 | — | 0.105 | — |
| JAX jit | 23.528 | — | 3.049 | — |
| JAX jit (causal SDPA) | 23.501 | 1,844.113 | 0.513 | 1.899 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 11.523 | 11.573 | 0.416 | 0.268 |
| Parakeet (comprehension) | 11.521 | 13.306 | 0.371 | 0.276 |
| Parakeet (NumPy broadcast) | 11.522 | 8.539 | 0.269 | 0.262 |
| Parakeet (for loop) | 11.520 | 10.393 | 0.314 | 0.273 |
| CuPy | 22.698 | — | 0.865 | — |
| PyTorch (scatter_add) | 22.727 | 57.923 | 0.062 | 0.072 |
| torch.compile | 11.387 | — | 0.917 | — |
| JAX jit | 12.256 | — | 0.153 | — |
| JAX jit (segment sum) | 21.485 | 59.087 | 0.142 | 0.143 |
| Numba (parallel) | — | 10.530 | — | 2.124 |
| Numba (serial) | — | 38.668 | — | 0.396 |
| NumPy | — | 105.302 | — | 0.105 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 90.301 | Not run on this backend | 1.678 | — |
| Parakeet (BFS->DFS, CUDA) | 91.376 | Not run on this backend | 1.406 | — |
| XGBoost (CUDA hist, 1 tree) | 7.053 | — | 0.085 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 23.830 | — | 0.770 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 12.361 | — | 0.815 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 23.277 | — | 0.888 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 12.432 | — | 0.939 |
| scikit-learn (HistGB) | — | 119.723 | — | 0.148 |
| LightGBM (1 tree) | — | 23.228 | — | 0.055 |
| XGBoost (hist, 1 tree) | — | 11.252 | — | 0.026 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 52.685 | Not run on this backend | 0.052 | — |
| Parakeet (BFS->DFS, CUDA) | 52.630 | Not run on this backend | 0.053 | — |
| XGBoost (CUDA hist, 1 tree) | 6.990 | — | 0.010 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.582 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.587 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.169 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.381 | — | 0.007 |
| scikit-learn (HistGB) | — | 99.135 | — | 0.121 |
| LightGBM (1 tree) | — | 21.601 | — | 0.045 |
| XGBoost (hist, 1 tree) | — | 10.422 | — | 0.022 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.882 | 1,769.846 | 1.484 | 2.146 |
| Parakeet (par.nn helpers) | 37.880 | 1,750.341 | 0.236 | 1.936 |
| Parakeet (par.* combinators) | 37.797 | 1,805.893 | 0.562 | 2.015 |
| CuPy | 76.586 | — | 0.609 | — |
| PyTorch (cross_entropy) | 20.776 | 728.784 | 0.021 | 0.787 |
| torch.compile | 13.644 | — | 1.796 | — |
| JAX jit | 16.086 | — | 4.315 | — |
| JAX jit (blocked logsumexp) | 23.099 | 1,743.408 | 0.760 | 2.011 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.540 | 118.328 | 0.553 | 0.198 | 0 | 0 | — |
| Parakeet functional FP32 | 3.332 | 38.499 | 9.495 | 6.500 | 1.1e-07 | 9.9e-08 | 72 |
| Parakeet functional TF32 | 3.128 | Not run on this backend | 12.217 | — | 7.7e-05 | — | 95 |
| Parakeet nn.Module TF32 | 3.880 | Not run on this backend | 15.147 | — | 7.5e-05 | — | 95 |
| torch.compile FP32 | 3.099 | 85.678 | 13.851 | 25.419 | 6e-08 | 1e-07 | — |
| torch.compile TF32 | 3.247 | — | 5.073 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 3.451 | — | 8.538 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.522 | 30.997 | 20.302 | 1.297 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.929 | — | 6.689 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | Not run on this backend | 49.905 | — | 7.306 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 18.373 | 411.379 | 0.057 | 0.631 | 0 | 0 | — |
| Parakeet functional FP32 | 21.912 | 402.845 | 12.535 | 12.239 | 2.4e-07 | 1.8e-07 | 126 |
| Parakeet functional TF32 | 8.946 | Not run on this backend | 16.942 | — | 7.9e-05 | — | 142 |
| Parakeet nn.Module TF32 | 9.998 | Not run on this backend | 11.577 | — | 7.9e-05 | — | 169 |
| torch.compile FP32 | 8.383 | 291.521 | 10.987 | 12.596 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.158 | — | 8.310 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.400 | — | 8.792 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.914 | 264.504 | 27.614 | 1.286 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.308 | — | 8.728 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | Not run on this backend | 435.335 | — | 12.645 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.782 | 1,411.803 | 0.083 | 1.857 | 0 | 0 | — |
| Parakeet functional FP32 | 91.263 | 1,807.856 | 12.008 | 22.248 | 2.4e-07 | 1.2e-07 | 183 |
| Parakeet functional TF32 | 27.346 | Not run on this backend | 7.025 | — | 8.2e-05 (4 outlier leaves) | — | 195 |
| Parakeet nn.Module TF32 | 29.729 | Not run on this backend | 10.028 | — | 8.2e-05 (3 outlier leaves) | — | 234 |
| torch.compile FP32 | 44.264 | 1,167.588 | 15.481 | 18.574 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.592 | — | 11.821 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.414 | — | 10.370 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.373 | 1,199.365 | 32.769 | 2.526 | 2.1e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.201 | — | 9.876 | — | 8.1e-05 (5 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | Not run on this backend | 2,039.371 | — | 22.622 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.41.1/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.951 | 0.628 |
| Parakeet TF32 PTX | 10.683 | 30.012 |
| Parakeet TF32 NVRTC | 8.416 | 23.777 |
| Parakeet TF32 nvcc | 8.808 | 23.003 |
| torch.compile FP32 | 8.340 | 13.716 |
| torch.compile TF32 | 5.368 | 8.230 |
| torch.compile SDPA TF32 | 5.386 | 7.961 |
| JAX jit FP32 | 11.170 | 32.671 |
| JAX jit TF32 | 5.703 | 8.689 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.865 | 1,455.295 | 0.408 | 3.437 |
| Parakeet (2D comprehension) | 24.970 | 1,223.099 | 0.286 | 1.510 |
| PyTorch (CUDA eager) | 301.824 | — | 0.379 | — |
| PyTorch (CUDA torch.compile) | 16.464 | — | 78.059 | — |
| JAX (CUDA jit) | 21.815 | — | 4.223 | — |
| Numba (parallel) | — | 1,109.237 | — | 2.122 |
| PyTorch (shifted stencil) | — | 15,790.140 | — | 15.354 |
| JAX (jit shifted stencil) | — | 2,287.719 | — | 3.345 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.912 | 759.434 | 1.655 | 1.269 |
| Parakeet (online parfor, O(N) mem) | 879.169 | 853.988 | 1.188 | 1.156 |
| PyTorch (CUDA eager) | 46.445 | — | 0.246 | — |
| PyTorch (CUDA torch.compile) | 16.018 | — | 18.421 | — |
| JAX (CUDA jit) | 12.534 | — | 4.309 | — |
| SciPy (cdist + logsumexp) | — | 22,273.529 | — | 23.008 |
| Numba (parallel online) | — | 1,079.656 | — | 3.135 |
| PyTorch (cdist + logsumexp) | — | 3,034.178 | — | 3.092 |
| JAX (jit + logsumexp) | — | 1,803.672 | — | 1.961 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.431 | 647.793 | 0.241 | 0.836 |
| Parakeet (NumPy vectorized) | 11.710 | 656.975 | 0.391 | 1.026 |
| PyTorch (CUDA eager) | 870.919 | — | 0.871 | — |
| JAX (CUDA jit) | 34.711 | — | 0.184 | — |
| NumPy (vectorized RK4) | — | 29,391.742 | — | 27.728 |
| Numba (parallel) | — | 608.327 | — | 1.269 |
| PyTorch (vectorized RK4) | — | 39,006.660 | — | 37.460 |
| JAX (jit + fori_loop) | — | 5,157.306 | — | 6.536 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 20,918.506 | 865.357 | 22.469 | 1.230 |
| Parakeet (par.value_and_grad) | 70.160 | 2,318.667 | 0.674 | 2.920 |
| Parakeet (closed-form grad) | 68.762 | 2,658.263 | 0.690 | 2.765 |
| PyTorch (CUDA autograd) | 35.059 | — | 0.096 | — |
| JAX (CUDA jit + value_and_grad) | 31.212 | — | 0.349 | — |
| NumPy (vectorized GD) | — | 2,092.707 | — | 2.213 |
| Numba (parallel) | — | 954.711 | — | 2.128 |
| PyTorch (autograd GD) | — | 5,922.113 | — | 8.617 |
| JAX (jit + value_and_grad) | — | 4,937.463 | — | 5.295 |
| scikit-learn (L-BFGS solver) | — | 568.677 | — | 0.530 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.339 | 27.803 | 0.295 | 0.917 |
| JAX (sorted segment sum) | 6.536 | — | 0.145 | — |
| Parakeet (comprehension) | Not run on this backend | 23.829 | — | 0.488 |
| Parakeet (loop, 1T) | Not run on this backend | 26.622 | — | 0.419 |
| SciPy (scipy.sparse CSR) | — | 60.755 | — | 0.081 |
| Numba (parallel) | — | 29.857 | — | 1.190 |
| PyTorch (sparse CSR mm) | — | 79.817 | — | 0.096 |
| JAX (jit segment_sum) | — | 173.179 | — | 0.446 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.446 | 1.599 | 0.298 | 0.248 |
| JAX (batched anti-diagonals) | 3.814 | — | 0.131 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.415 | — | 0.247 |
| Numba (parallel) | — | 1.587 | — | 1.084 |
| NumPy (anti-diagonal batched) | — | 1,055.082 | — | 1.060 |
| PyTorch (anti-diagonal batched) | — | 624.889 | — | 0.698 |
| JAX (vmap + lax.scan) | — | 57.233 | — | 0.406 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.147 | 3.004 | 0.332 | 0.278 |
| JAX (jit + lax.scan) | 2.927 | 35.254 | 0.127 | 0.236 |
| NumPy (batched vectorized) | — | 387.200 | — | 0.409 |
| Numba (parallel) | — | 2.963 | — | 1.697 |
| PyTorch (batched vectorized) | — | 142.606 | — | 0.134 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.316 | 3.847 | 0.295 | 1.941 |
| Parakeet (par.map) | 0.299 | Not run on this backend | 0.234 | — |
| Parakeet (comprehension) | 0.341 | 4.017 | 0.226 | 0.208 |
| PyTorch (torch.compile) | 0.129 | — | 2.258 | — |
| PyTorch (eager) | 0.657 | — | 0.051 | — |
| JAX (jit) | 0.271 | — | 0.145 | — |
| Parakeet (par operators) | Not run on this backend | 3.940 | — | 0.223 |
| Parakeet (loop, 1T) | Not run on this backend | 3.937 | — | 0.198 |
| NumPy (broadcast) | — | 105.750 | — | 0.139 |
| Numba (parallel) | — | 2.739 | — | 0.961 |
| Numba (1T) | — | 88.928 | — | 0.330 |
| PyTorch (CPU) | — | 976.386 | — | 1.063 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.132 | Not run on this backend | 0.222 | — |
| Parakeet (comprehension) | 0.133 | 3.520 | 0.246 | 0.190 |
| JAX (jit) | 4.246 | — | 0.108 | — |
| Parakeet (par operators) | Not run on this backend | 3.546 | — | 0.206 |
| Parakeet (loop, 1T) | Not run on this backend | 90.897 | — | 0.259 |
| NumPy (vectorized) | — | 627.069 | — | 0.654 |
| Numba (parallel) | — | 6.929 | — | 0.600 |
| Numba (1T) | — | 84.212 | — | 0.276 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.377 | Not run on this backend | 0.468 | — |
| Parakeet (NumPy) | 2.301 | 21.468 | 1.584 | 0.582 |
| Parakeet (comprehension) | 9.189 | 3.800 | 1.618 | 0.275 |
| PyTorch (torch.compile) | 0.396 | — | 0.974 | — |
| JAX (jit) | 0.422 | — | 1.572 | — |
| Parakeet (par operators) | Not run on this backend | 1.260 | — | 0.252 |
| Parakeet (loop, 1T) | Not run on this backend | 20.861 | — | 0.288 |
| NumPy (broadcast) | — | 1,038.835 | — | 1.095 |
| Numba (parallel) | — | 2.535 | — | 0.573 |
| PyTorch (broadcast) | — | 300.633 | — | 0.296 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.910 | 12.795 | 0.450 | 0.413 |
| Parakeet (par.parfor) | 0.505 | Not run on this backend | 0.271 | — |
| Parakeet (comprehension) | 0.826 | 14.476 | 0.292 | 0.369 |
| PyTorch (torch.compile) | 0.279 | — | 2.714 | — |
| JAX (jit) | 2.107 | — | 0.077 | — |
| Parakeet (par operators) | Not run on this backend | 10.742 | — | 0.299 |
| Parakeet (loop, 1T) | Not run on this backend | 62.018 | — | 0.329 |
| NumPy (slicing) | — | 69.151 | — | 0.059 |
| Numba (parallel) | — | 8.090 | — | 0.705 |
| PyTorch (conv2d) | — | 64.748 | — | 0.077 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.420 | Not run on this backend | 0.233 | — |
| JAX (associative_scan) | 0.812 | — | 1.273 | — |
| Parakeet (parallel scan) | Not run on this backend | 13.214 | — | 0.260 |
| Parakeet (SciPy lfilter) | Not run on this backend | 13.768 | — | 0.245 |
| Parakeet (1T) | Not run on this backend | 31.323 | — | 0.221 |
| SciPy (lfilter) | — | 66.648 | — | 0.066 |
| Numba (1T) | — | 24.375 | — | 0.157 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.017 | 13.426 | 0.686 | 0.516 |
| Parakeet (comprehension) | 4.041 | 13.896 | 0.589 | 0.525 |
| PyTorch (torch.compile) | 0.365 | — | 1.635 | — |
| JAX (jit) | 0.836 | — | 0.378 | — |
| Parakeet (loop, 1T) | Not run on this backend | 312.603 | — | 0.543 |
| NumPy (matmul + add.at) | — | 124.682 | — | 0.127 |
| Numba (parallel) | — | 10.874 | — | 3.338 |
| PyTorch (cdist + scatter) | — | 228.975 | — | 0.259 |
| scikit-learn (KMeans, 1 iter) | — | 56.041 | — | 0.103 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.41.1/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.029 | Not run on this backend | 0.427 | — |
| Parakeet (Biotite sequences to score) | 26.452 | 3.751 | 0.644 | 0.467 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.288 | — | 0.335 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.608 | — | 0.534 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.431 | — | 0.486 |
| Biopython (C PairwiseAligner) | — | 14.458 | — | 0.016 |
| Biotite (Cython align_optimal) | — | 22.739 | — | 0.025 |
| parasail (C SIMD) | — | 12.535 | — | 0.012 |
| Numba (parallel) | — | 1.049 | — | 1.201 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.648 | Not run on this backend | 0.617 | — |
| Parakeet (list[str] to result) | 45.176 | 2.282 | 0.561 | 0.267 |
| Parakeet (pandas Arrow strings to result) | 45.403 | 1.245 | 0.372 | 0.249 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.823 | — | 0.714 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.162 | — | 0.215 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.905 | — | 0.243 |
| edlib (C++ Myers) | — | 6.796 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.691 | — | 0.005 |
| Numba (parallel) | — | 0.658 | — | 2.557 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 3.896 | Not run on this backend | 1.494 | — |
| PyTorch (torch.compile float32) | 0.656 | — | 4.299 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 17.336 | — | 2.624 |
| Parakeet (tiled, 1T) | Not run on this backend | 50.573 | — | 0.418 |
| Parakeet (naive loop, 1T) | Not run on this backend | 56.180 | — | 0.239 |
| RDKit (C++ BulkTanimoto) | — | 352.643 | — | 0.351 |
| Numba (parallel) | — | 2.500 | — | 0.763 |
| SciPy (cdist jaccard) | — | 7,408.476 | — | 7.494 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.905 | Not run on this backend | 3.962 | — |
| Parakeet (comprehension) | 0.958 | Not run on this backend | 4.092 | — |
| Parakeet (Biotite atoms to result) | 1.745 | Not run on this backend | 4.109 | — |
| PyTorch (batched SVD) | 1.712 | 12.053 | 0.927 | 0.024 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.006 | — | 3.721 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.953 | — | 2.551 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.638 | — | 1.654 |
| NumPy (batched SVD) | — | 25.850 | — | 0.026 |
| Biotite (batched f32) | — | 25.615 | — | 0.026 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.133 | — | 2.434 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.410 | Not run on this backend | 0.321 | — |
| PyTorch (scatter_add) | 0.805 | — | 0.050 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 17.526 | — | 0.302 |
| Parakeet (scatter, 1T) | Not run on this backend | 18.432 | — | 0.212 |
| Parakeet (naive loop, 1T) | Not run on this backend | 20.591 | — | 0.210 |
| NumPy (6× bincount) | — | 42.248 | — | 0.047 |
| Numba (1T) | — | 8.449 | — | 0.242 |
| Numba (parallel) | — | 45.268 | — | 3.328 |
| PyTorch (scatter) | — | 26.291 | — | 0.024 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.215 | 2.462 | 0.578 | 0.373 |
| Parakeet (par.parfor) | 0.221 | 1.328 | 0.372 | 0.256 |
| Parakeet (NumPy) | 0.341 | 6.377 | 1.498 | 1.075 |
| Parakeet (Biotite atoms to result) | 1.474 | Not run on this backend | 6.155 | — |
| PyTorch (torch.compile) | 0.112 | — | 2.148 | — |
| JAX (jit) | 0.358 | — | 0.551 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.703 | — | 0.253 |
| NumPy (broadcast) | — | 37.577 | — | 0.043 |
| Biotite (dihedral) | — | 41.711 | — | 0.044 |
| Numba (parallel) | — | 1.044 | — | 0.901 |
| PyTorch (vectorized) | — | 22.604 | — | 0.025 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 7.349 | — | 5.143 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.005 | Not run on this backend | 0.446 | — |
| Parakeet (filter_pairs) | 1.217 | Not run on this backend | 0.528 | — |
| Parakeet (Biotite atoms to result) | 3.016 | 3.665 | 0.426 | 0.312 |
| PyTorch (cdist + nonzero) | 0.848 | — | 0.030 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.480 | — | 0.754 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.983 | — | 0.274 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.865 | — | 0.260 |
| Parakeet (loop, 1T) | Not run on this backend | 14.614 | — | 0.257 |
| SciPy (cKDTree.query_pairs) | — | 5.587 | — | 0.006 |
| Biotite (CellList) | — | 7.971 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 2.700 | — | 1.241 |
| SciPy (cdist full matrix) | — | 108.287 | — | 0.107 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 94.348 | 161.511 | 0.658 | 0.565 |
| Parakeet (FASTQ text pairs to result) | 158.822 | 147.778 | 0.754 | 0.553 |
| Parakeet (read comprehension) | Not run on this backend | 161.265 | — | 0.637 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 550.266 | — | 0.899 |
| Numba (parallel rolling) | — | 600.103 | — | 4.139 |
| Biotite (KmerAlphabet) | — | 6,023.992 | — | 9.153 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 4.925 | Not run on this backend | 0.923 | — |
| Parakeet (list[str] to result) | 6.418 | 4.477 | 0.303 | 0.191 |
| Parakeet (packed, multicore) | Not run on this backend | 1.349 | — | 0.551 |
| Parakeet (packed, 1T) | Not run on this backend | 8.986 | — | 0.495 |
| Numba (same unitig scoring, parallel) | — | 1.100 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 8.283 | Not run on this backend | 0.963 | — |
| Parakeet (list[str] to abundance) | 53.963 | 54.480 | 1.009 | 0.823 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.479 | — | 0.698 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 137.520 | — | 0.676 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 71.844 | — | 0.620 |
| Numba (parallel EC + EM) | — | 31.606 | — | 4.577 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 17.441 | 3.932 | 1.933 | 1.053 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.567 | — | 1.536 |
| Parakeet (1T) | Not run on this backend | 24.413 | — | 0.027 |
| Numba (parallel, 32T) | — | 8.515 | — | 11.794 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,928.091 | — | 1.926 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.143 | 1.661 | 0.730 | 0.547 |
| Parakeet (pandas, dense keys) | 1.613 | 3.248 | 0.614 | 0.912 |
| Parakeet (SeriesGroupBy .agg) | 1.712 | 3.151 | 0.456 | 0.577 |
| Parakeet (pandas, dynamic keys) | 24.410 | 42.716 | 1.013 | 0.754 |
| Parakeet (direct pd.DataFrame) | 27.727 | 51.701 | 0.723 | 0.733 |
| pandas (eager) | — | 22.207 | — | 0.026 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 61.041 | 72.100 | 0.957 | 0.661 |
| Parakeet (direct pd.DataFrame) | 67.854 | 106.065 | 0.765 | 0.704 |
| pandas (eager) | — | 33.471 | — | 0.039 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.101 | 13.612 | 0.878 | 0.966 |
| Parakeet (direct pd.DataFrame) | 16.486 | 18.718 | 0.737 | 0.657 |
| pandas (eager) | — | 8.285 | — | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.234 | 2.568 | 0.363 | 0.319 |
| Parakeet (direct pd.DataFrame) | 10.941 | 6.867 | 0.267 | 0.247 |
| pandas (eager) | — | 4.762 | — | 0.007 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.903 | 1.988 | 0.417 | 0.506 |
| Parakeet (direct pd.Series) | 11.719 | 4.160 | 0.307 | 0.285 |
| pandas (eager) | — | 21.291 | — | 0.033 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 16.915 | 6.192 | 0.738 | 0.510 |
| Parakeet (direct pd.Series) | 19.122 | 8.413 | 0.476 | 0.357 |
| pandas (eager) | — | 25.899 | — | 0.030 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.035 | 1.856 | 0.403 | 0.411 |
| Parakeet (direct pd.Series Arrow) | 1.290 | 2.205 | 0.268 | 0.270 |
| pandas (eager, object str) | — | 17.027 | — | 0.021 |
| pandas (eager, pyarrow str) | — | 17.549 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.449 | 10.834 | 0.493 | 0.556 |
| Parakeet (direct pd.Series Float64) | 12.215 | 12.217 | 0.395 | 0.349 |
| pandas (eager) | — | 25.764 | — | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.393 | 4.281 | 0.348 | 0.344 |
| Parakeet (direct pd.DataFrame) | 5.729 | 8.415 | 0.270 | 0.328 |
| pandas (eager) | — | 24.249 | — | 0.030 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.823 | 0.357 | 0.264 | 0.207 |
| Python class + NumPy (eager) | — | 1.731 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.330 | 2.355 | 0.250 | 0.168 |
| Parakeet (Alphabet LUT) | 1.387 | 1.022 | 0.220 | 0.172 |
| Parakeet (loop) | 0.918 | Not run on this backend | 0.230 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.500 | — | 0.196 |
| NumPy (broadcast) | — | 13.048 | — | 0.013 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.818 | 1.912 | 1.388 | 0.962 |
| pandas (eager) | — | 0.390 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.567 | 1.783 | 0.305 | 0.234 |
| pandas (eager) | — | 0.932 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 4.091 | 4.718 | 0.315 | 0.290 |
| pandas (eager) | — | 5.490 | — | 0.014 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.975 | 1.618 | 0.340 | 0.359 |
| pandas (eager) | — | 5.492 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.474 | 0.475 |
| Parakeet (comprehension) | 0.622 | 0.928 |
| Parakeet (par.* combinators) | 0.535 | 0.363 |
| Parakeet (par.map) | 0.548 | 0.412 |
| Parakeet (for loop) | 1.087 | 0.470 |
| Numba (parallel) | 0.440 | 1.195 |
| Faiss (IndexFlatL2) | 0.688 | 0.004 |
| SciPy (cKDTree) | 9.647 | 0.014 |
| scikit-learn (brute) | 1.127 | 0.019 |
| PyKeOps | 0.564 | 6.219 |
| PyTorch (cdist) | 175.935 | 0.249 |
| NumPy | 8.862 | 0.019 |
| JAX jit (blocked GEMM) | 0.694 | 0.466 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.660 | 0.562 |
| Parakeet (par.nn helpers) | 1.576 | 0.399 |
| Parakeet (comprehension) | 1.309 | 0.279 |
| Parakeet (par.* combinators) | 1.546 | 0.382 |
| Parakeet (for loop) | 2.078 | 0.300 |
| Numba (parallel) | 0.517 | 1.697 |
| PyKeOps | 1.044 | 6.233 |
| SciPy (cdist) | 1.461 | 0.009 |
| PyTorch (cdist) | 174.946 | 0.224 |
| NumPy | 9.705 | 0.012 |
| JAX jit (blocked GEMM) | 1.476 | 0.106 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.683 | 0.003 |
| Parakeet (comprehension) | 1.512 | 0.002 |
| Parakeet (par.* combinators) | 1.422 | 0.002 |
| Parakeet (par.map) | 1.619 | 0.002 |
| Parakeet (for loop) | 1.694 | 0.002 |
| Numba (parallel) | 3.841 | 0.004 |
| Faiss (IndexFlatL2) | 1.866 | 0.002 |
| SciPy (cKDTree) | 12.671 | 0.017 |
| scikit-learn (brute) | 17.407 | 0.018 |
| PyKeOps | 4.220 | 6.267 |
| PyTorch (cdist) | 203.745 | 0.257 |
| NumPy | 254.212 | 0.268 |
| JAX jit (blocked GEMM) | 5.623 | 0.097 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 32.754 | 0.039 |
| Parakeet (par.nn helpers) | 32.139 | 0.040 |
| Parakeet (comprehension) | 4.170 | 0.004 |
| Parakeet (par.* combinators) | 36.019 | 0.032 |
| Parakeet (for loop) | 9.343 | 0.010 |
| Numba (parallel) | 5.154 | 0.005 |
| PyKeOps | 5.539 | 6.010 |
| SciPy (cdist) | 91.400 | 0.079 |
| PyTorch (cdist) | 228.868 | 0.227 |
| NumPy | 348.579 | 0.289 |
| JAX jit (blocked GEMM) | 13.737 | 0.140 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.552 | 0.291 |
| Parakeet (par.nn helpers) | 2.439 | 0.315 |
| Parakeet (par.* combinators) | 7.819 | 0.426 |
| PyTorch SDPA | 601.875 | 0.587 |
| NumPy | 7.865 | 0.017 |
| JAX jit (causal SDPA) | 3.420 | 0.103 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.386 | 0.299 |
| Parakeet (par.nn helpers) | 2.484 | 0.294 |
| Parakeet (par.* combinators) | 2.301 | 0.325 |
| PyTorch (cross_entropy) | 2.376 | 0.013 |
| NumPy | 4.004 | 0.005 |
| JAX jit (blocked logsumexp) | 3.831 | 0.173 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.761 | 0.279 |
| Parakeet (comprehension) | 0.528 | 0.284 |
| Parakeet (NumPy broadcast) | 0.663 | 0.262 |
| Parakeet (for loop) | 0.638 | 0.258 |
| Numba (parallel) | 0.897 | 2.115 |
| Numba (serial) | 0.251 | 0.679 |
| PyTorch (scatter_add) | 0.451 | 0.011 |
| NumPy | 0.678 | 0.001 |
| JAX jit (segment sum) | 0.967 | 0.112 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.41.1 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`43b57d069aaf`](https://github.com/iskandr/parakeet/commit/43b57d069aaf20a6ae5ef5e5a797e52b1301a084).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |



### Backend failure & cross-backend parity audit

Parakeet and comparator arm failures (excluding expected baseline OOMs): **0**.

Cross-backend Parakeet coverage gaps (**124** arm(s) succeeded on one backend and failed or did not run on another):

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
| `nanogpt` | `large_B32_T256_C384_L6` | parakeet_nn_module_fp32 | 32-core CPU | A100 | not run / missing on this backend |
| `nanogpt` | `large_B32_T256_C384_L6` | parakeet_nn_module_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `med_B32_T128_C256_L4` | parakeet_batched_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `med_B32_T128_C256_L4` | parakeet_nn_module_fp32 | 32-core CPU | A100 | not run / missing on this backend |
| `nanogpt` | `med_B32_T128_C256_L4` | parakeet_nn_module_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `small_B16_T64_C128_L2` | parakeet_batched_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `small_B16_T64_C128_L2` | parakeet_nn_module_fp32 | 32-core CPU | A100 | not run / missing on this backend |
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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.41.1/benchmarks)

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
| Parakeet (planned) | 0.136 | 0.501 | 0.800 | 0.744 |
| Parakeet (source order) | 0.136 | 6.280 | 0.024 | 0.232 |
| JAX jit (factored) | 0.316 | 0.495 | 0.244 | 0.109 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.136 | 0.459 | 0.531 | 0.187 |
| Parakeet (source order) | 0.700 | 0.296 | 0.424 | 0.201 |
| JAX jit (factored) | 0.285 | 0.166 | 0.145 | 0.076 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.124 | 0.438 | 0.516 | 0.210 |
| Parakeet (source order) | 0.785 | 0.659 | 0.463 | 0.186 |
| JAX jit (factored) | 0.277 | 0.361 | 0.172 | 0.066 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.236 | 1.101 | 0.712 | 0.184 |
| Parakeet (separate projections) | 0.221 | 1.072 | 0.940 | 0.012 |
| JAX jit (factored) | 0.413 | 3.449 | 5.247 | 0.061 |

### Typed recurrent projection (6 steps, 256 × 64)

![Typed recurrent projection (6 steps, 256 × 64)](assets/release/index_networks-typed_recurrence.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native) | 0.155 | 2.456 | 0.605 | 0.254 |
| StableHLO (JAX PJRT) | 0.497 | 0.481 | 1.068 | 0.075 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.127 | Not run on this backend | 0.222 | — |
| Parakeet (NVRTC) | 0.125 | Not run on this backend | 0.085 | — |
| JAX jit | 0.346 | 0.833 | 0.095 | 0.020 |
| Parakeet (CPU) | Not run on this backend | 0.169 | — | 0.253 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.303 | 3.133 | 0.717 | 0.625 |
| JAX jit (sorted segment reductions) | 0.529 | 5.524 | 0.484 | 0.448 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.086 | 2.556 | 0.435 | 0.327 |
| JAX jit (rolling hyperplane JVP) | 2.829 | 8.617 | 0.218 | 0.303 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.213 | 1.787 | 0.507 | 0.514 |
| JAX jit (rolling hyperplanes) | 3.163 | 4.250 | 0.271 | 0.355 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.715 | 1.287 | 0.417 | 0.459 |
| Parakeet (Arrow input) | 4.014 | 7.278 | 0.283 | 0.290 |
| pandas Categorical | — | 0.046 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.148 | 1.679 | 0.248 | 0.226 |
| JAX jit (static dictionary) | 0.271 | 0.303 | 0.167 | 0.086 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.245 | 0.944 | 0.350 | 0.475 |
| JAX jit (packed gather) | 0.321 | 0.976 | 0.119 | 0.113 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

In v1.41.1 the A100 module comparison checked every parameter gradient with zero host uploads and zero host downloads. An earlier candidate copied a split reduction and its scalar cotangent through host memory. Both now stay on the device. The measured launch count increased from 125 to 127.

<!-- measurements torch_interop -->

### float16 dense product (512 × 384 × 256)

![float16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.427 | 1.586 | 0.993 | 0.257 |
| PyTorch matmul | 0.048 | 66.721 | 0.209 | 0.066 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.416 | 3.270 | 0.719 | 0.520 |
| PyTorch matmul | 0.084 | 9.644 | 0.001 | 0.010 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.431 | 1.102 | 0.833 | 0.238 |
| PyTorch matmul | 0.034 | 68.306 | 0.163 | 0.068 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.415 | 0.941 | 0.657 | 0.429 |
| PyTorch matmul | 0.080 | 8.253 | 0.001 | 0.008 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.557 | 14.622 | 0.003 | 0.468 |
| PyTorch eager | 0.517 | 9.533 | 0.001 | 0.009 |
| torch.compile | 0.550 | 3.436 | 1.724 | 2.374 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 9.370 | 68.305 | 11.002 | 6.781 |
| PyTorch eager | 5.798 | 99.290 | 0.007 | 0.110 |
| torch.compile | 2.480 | 61.332 | 10.168 | 7.194 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.440 | 1.495 | 2.627 | 0.626 |
| PyTorch eager | 0.074 | 1.587 | 0.146 | 0.020 |
| torch.compile | 0.156 | 1.737 | 5.310 | 17.513 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.443 | 2.153 | 2.827 | 0.738 |
| xarray with CuPy | 0.619 | — | 0.355 | — |
| xarray with NumPy | — | 3.506 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.937 | 2.128 | 0.677 | 1.788 |
| xarray with CuPy | 0.841 | — | 0.130 | — |
| xarray with NumPy | — | 10.048 | — | 0.020 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.215 | 1.988 | 0.421 | 0.353 |
| CuPy sparse | 0.601 | — | 8.383 | — |
| SciPy sparse | — | 8.423 | — | 0.015 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.415 | 1.583 | 0.474 | 0.385 |
| CuPy | 1.598 | — | 5.993 | — |
| Parakeet (Arrow batch to result) | 1.607 | 2.556 | 0.002 | 0.002 |
| NumPy | — | 0.551 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 8.930 | 25.122 | 2.504 | 0.894 |
| CuPy | 0.878 | — | 1.124 | — |
| NumPy | — | 6.094 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.712 | 0.845 | 1.416 | 0.963 |
| CuPy | 0.877 | — | 1.739 | — |
| NumPy | — | 9.764 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.357 | 1.095 | 0.926 | 0.592 |
| CuPy | 0.529 | — | 1.109 | — |
| NumPy | — | 0.799 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.248 | 0.733 | 1.462 | 0.495 |
| CuPy | 0.312 | — | 0.317 | — |
| NumPy | — | 0.505 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.378 | 2.202 | 0.834 | 0.730 |
| CuPy | 0.894 | — | 0.093 | — |
| NumPy | — | 1.718 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.222 | 0.509 | 0.324 | 0.296 |
| CuPy | 0.132 | — | 0.371 | — |
| NumPy | — | 0.420 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.227 | 0.226 | 0.246 | 0.195 |
| RDKit bulk (CPU) | 0.025 | 0.033 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.204 | 10.158 | 0.009 | 0.011 |
| RDKit parse and bulk (CPU) | 4.873 | 6.004 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.41.1/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.214 | 1.069 | 0.458 | 0.534 |
| JAX ragged_dot | 0.342 | 5.898 | 3.427 | 0.173 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.199 | 0.567 | 0.253 | 0.247 |
| CuPy | 0.376 | — | 0.641 | — |
| NumPy | — | 1.740 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.236 | 0.434 | 0.233 | 0.213 |
| CuPy | 0.233 | — | 0.177 | — |
| NumPy | — | 1.054 | — | 0.001 |

<!-- end measurements -->
