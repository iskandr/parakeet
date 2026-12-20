# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.42 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.53.42) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.422 | 438.156 | 1.733 | 1.002 |
| Parakeet (comprehension) | 31.376 | 430.530 | 0.531 | 0.732 |
| Parakeet (par.* combinators) | 31.344 | 433.871 | 0.987 | 0.735 |
| Parakeet (par.map) | 31.356 | 433.176 | 0.359 | 0.717 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.302 | — | 0.204 | — |
| torch.compile | 19.044 | — | 8.685 | — |
| torch.compile (broadcast) | 75.940 | — | 6.871 | — |
| JAX jit | 130.775 | — | 0.493 | — |
| JAX jit (blocked GEMM) | 26.149 | 496.284 | 2.648 | 0.582 |
| Faiss (IndexFlatL2) | 19.140 | 243.772 | 0.085 | 0.374 |
| PyKeOps | 43.215 | 1,306.139 | 0.176 | 5.057 |
| Numba (parallel) | — | 1,906.345 | — | 3.185 |
| SciPy (cKDTree) | — | 3,694.261 | — | 4.136 |
| scikit-learn (brute) | — | 3,903.996 | — | 3.905 |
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
| Parakeet (NumPy style) · untiled | 9.409 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.637 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 9.538 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.733 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.372 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.686 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.415 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.757 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.909 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.951 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.783 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.935 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 66.783 | 839.991 | 2.539 | 1.650 |
| Parakeet (par.nn helpers) | 66.750 | 840.769 | 0.709 | 1.464 |
| Parakeet (comprehension) | 66.777 | 839.969 | 1.555 | 1.566 |
| Parakeet (par.* combinators) | 66.789 | 829.240 | 0.600 | 1.523 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 104.071 | — | 0.112 | — |
| torch.compile | 40.524 | — | 4.676 | — |
| torch.compile (broadcast) | 98.026 | — | 3.965 | — |
| JAX jit | 155.761 | — | 9.951 | — |
| JAX jit (blocked GEMM) | 55.741 | 2,544.271 | 2.367 | 2.578 |
| PyKeOps | 47.150 | 2,475.788 | 0.161 | 6.267 |
| Numba (parallel) | — | 2,824.935 | — | 3.958 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 22.104 | 396.686 | 4.723 | 1.105 |
| Parakeet (par.nn helpers) | 17.244 | 396.435 | 0.555 | 1.007 |
| Parakeet (par.* combinators) | 21.641 | 395.107 | 4.723 | 1.153 |
| CuPy | 129.504 | — | 5.732 | — |
| PyTorch SDPA | 13.184 | 24,070.271 | 0.021 | 26.690 |
| torch.compile | 13.150 | — | 0.140 | — |
| JAX jit | 26.474 | — | 4.503 | — |
| JAX jit (causal SDPA) | 26.507 | 2,722.036 | 0.687 | 2.402 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 17.176 | 4.637 | 0.540 | 0.257 |
| Parakeet (comprehension) | 13.403 | 4.612 | 0.364 | 0.241 |
| Parakeet (NumPy broadcast) | 13.411 | 4.638 | 0.330 | 0.249 |
| Parakeet (for loop) | 13.420 | 4.746 | 0.381 | 0.246 |
| CuPy | 26.394 | — | 1.045 | — |
| PyTorch (scatter_add) | 26.390 | 84.587 | 0.081 | 0.085 |
| torch.compile | 13.277 | — | 0.886 | — |
| JAX jit | 16.816 | — | 0.199 | — |
| JAX jit (segment sum) | 16.649 | 89.093 | 0.169 | 0.135 |
| Numba (parallel) | — | 4.360 | — | 1.289 |
| Numba (serial) | — | 52.762 | — | 0.520 |
| NumPy | — | 137.598 | — | 0.138 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 108.332 | Not run on this backend | 1.830 | — |
| Parakeet (BFS->DFS, CUDA) | 109.312 | Not run on this backend | 1.805 | — |
| XGBoost (CUDA hist, 1 tree) | 6.551 | — | 0.063 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 14.371 | — | 0.727 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.164 | — | 0.914 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 14.460 | — | 0.801 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 7.109 | — | 1.103 |
| scikit-learn (HistGB) | — | 162.027 | — | 0.195 |
| LightGBM (1 tree) | — | 2.499 | — | 0.390 |
| XGBoost (hist, 1 tree) | — | 1.911 | — | 0.346 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 64.659 | Not run on this backend | 0.067 | — |
| Parakeet (BFS->DFS, CUDA) | 64.307 | Not run on this backend | 0.066 | — |
| XGBoost (CUDA hist, 1 tree) | 6.313 | — | 0.007 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.309 | — | 0.007 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.189 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.560 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.160 | — | 0.004 |
| scikit-learn (HistGB) | — | 158.057 | — | 0.162 |
| LightGBM (1 tree) | — | 3.870 | — | 0.016 |
| XGBoost (hist, 1 tree) | — | 1.748 | — | 0.009 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.906 | 747.936 | 2.855 | 1.144 |
| Parakeet (par.nn helpers) | 38.935 | 749.419 | 0.268 | 1.145 |
| Parakeet (par.* combinators) | 39.069 | 748.491 | 0.720 | 1.258 |
| CuPy | 76.849 | — | 0.718 | — |
| PyTorch (cross_entropy) | 21.882 | 793.525 | 0.025 | 1.076 |
| torch.compile | 13.190 | — | 2.148 | — |
| JAX jit | 17.721 | — | 5.789 | — |
| JAX jit (blocked logsumexp) | 25.627 | 885.490 | 2.275 | 1.211 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.884 | 12.144 | 0.461 | 0.178 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.168 | 16.672 | 11.018 | 6.685 | 7.2e-08 | 5.9e-08 | 115 |
| Parakeet par.nn.Module FP32 | 2.647 | 17.624 | 6.801 | 6.980 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.222 | Not run on this backend | 10.099 | — | 7.6e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.331 | Not run on this backend | 7.829 | — | 7.7e-05 | — | 110 |
| torch.compile FP32 | 4.277 | 8.163 | 16.448 | 17.815 | 7.5e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.329 | — | 5.440 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 4.461 | — | 9.784 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.235 | 12.772 | 58.181 | 0.575 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.802 | — | 19.397 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 16.026 | 65.175 | 0.464 | 0.092 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.922 | 87.885 | 11.463 | 10.286 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 12.372 | 90.695 | 8.433 | 10.562 | 1.6e-07 | 1.8e-07 | 192 |
| Parakeet NumPy functional TF32 | 5.585 | Not run on this backend | 14.102 | — | 7.8e-05 | — | 190 |
| Parakeet par.nn.Module TF32 | 6.032 | Not run on this backend | 9.231 | — | 7.8e-05 | — | 199 |
| torch.compile FP32 | 8.637 | 45.465 | 14.352 | 8.263 | 1.8e-07 | 1.2e-07 | — |
| torch.compile TF32 | 6.846 | — | 9.263 | — | 7.5e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.103 | — | 9.086 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.526 | 115.504 | 79.036 | 1.149 | 1.8e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.752 | — | 25.652 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.615 | 418.165 | 0.475 | 0.606 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 47.504 | 372.590 | 13.891 | 13.793 | 1.7e-07 | 1.4e-07 | 280 |
| Parakeet par.nn.Module FP32 | 48.904 | 374.840 | 10.631 | 15.076 | 1.7e-07 | 1.4e-07 | 261 |
| Parakeet NumPy functional TF32 | 16.844 | Not run on this backend | 9.533 | — | 8.2e-05 (4 outlier leaves) | — | 264 |
| Parakeet par.nn.Module TF32 | 20.526 | Not run on this backend | 8.294 | — | 8.2e-05 (6 outlier leaves) | — | 278 |
| torch.compile FP32 | 45.361 | 246.940 | 18.468 | 11.073 | 1.7e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.894 | — | 13.989 | — | 8.2e-05 (4 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.459 | — | 11.187 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.114 | 522.393 | 81.348 | 1.455 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 18.898 | — | 27.892 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.42/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 15.457 | 0.468 |
| Parakeet TF32 PTX | 5.429 | 20.285 |
| Parakeet TF32 NVRTC | 5.637 | 11.319 |
| Parakeet TF32 nvcc | 5.763 | 17.170 |
| torch.compile FP32 | 8.685 | 14.848 |
| torch.compile TF32 | 7.021 | 10.255 |
| torch.compile SDPA TF32 | 7.132 | 9.022 |
| JAX jit FP32 | 11.796 | 82.636 |
| JAX jit TF32 | 5.824 | 25.437 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 16.773 | 1,564.879 | 0.658 | 2.372 |
| Parakeet (2D comprehension) | 15.771 | 1,498.181 | 0.436 | 1.706 |
| PyTorch (CUDA eager) | 377.184 | — | 0.424 | — |
| PyTorch (CUDA torch.compile) | 17.706 | — | 197.780 | — |
| JAX (CUDA jit) | 45.279 | — | 8.315 | — |
| Numba (parallel) | — | 1,181.472 | — | 2.109 |
| PyTorch (shifted stencil) | — | 19,986.955 | — | 17.835 |
| JAX (jit shifted stencil) | — | 4,442.746 | — | 4.014 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.096 | 532.099 | 2.723 | 1.402 |
| Parakeet (online parfor, O(N) mem) | 854.865 | 769.547 | 1.449 | 1.624 |
| PyTorch (CUDA eager) | 54.536 | — | 0.304 | — |
| PyTorch (CUDA torch.compile) | 17.216 | — | 26.390 | — |
| JAX (CUDA jit) | 14.216 | — | 5.197 | — |
| SciPy (cdist + logsumexp) | — | 27,001.188 | — | 26.926 |
| Numba (parallel online) | — | 1,216.084 | — | 2.590 |
| PyTorch (cdist + logsumexp) | — | 2,367.436 | — | 2.463 |
| JAX (jit + logsumexp) | — | 482.263 | — | 0.539 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.749 | 128.871 | 0.301 | 0.318 |
| Parakeet (NumPy vectorized) | 9.861 | 132.584 | 0.983 | 0.440 |
| PyTorch (CUDA eager) | 1,028.432 | — | 1.029 | — |
| JAX (CUDA jit) | 41.120 | — | 0.214 | — |
| NumPy (vectorized RK4) | — | 82,648.027 | — | 82.784 |
| Numba (parallel) | — | 746.839 | — | 1.211 |
| PyTorch (vectorized RK4) | — | 5,932.215 | — | 6.040 |
| JAX (jit + fori_loop) | — | 9,662.198 | — | 8.732 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 808.091 | 296.426 | 1.667 | 0.638 |
| Parakeet (par.value_and_grad) | 81.148 | 284.951 | 0.781 | 0.723 |
| Parakeet (closed-form grad) | 81.767 | 274.706 | 0.615 | 0.672 |
| PyTorch (CUDA autograd) | 42.067 | — | 0.108 | — |
| JAX (CUDA jit + value_and_grad) | 37.452 | — | 0.507 | — |
| NumPy (vectorized GD) | — | 1,000.863 | — | 0.914 |
| Numba (parallel) | — | 286.101 | — | 1.340 |
| PyTorch (autograd GD) | — | 583.861 | — | 0.609 |
| JAX (jit + value_and_grad) | — | 2,474.546 | — | 2.592 |
| scikit-learn (L-BFGS solver) | — | 362.669 | — | 0.351 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.392 | 8.306 | 0.357 | 0.470 |
| JAX (sorted segment sum) | 6.631 | — | 0.202 | — |
| Parakeet (comprehension) | Not run on this backend | 8.792 | — | 0.227 |
| Parakeet (loop, 1T) | Not run on this backend | 9.190 | — | 0.237 |
| SciPy (scipy.sparse CSR) | — | 68.059 | — | 0.067 |
| Numba (parallel) | — | 150.023 | — | 1.896 |
| PyTorch (sparse CSR mm) | — | 11.057 | — | 0.139 |
| JAX (jit segment_sum) | — | 157.647 | — | 0.266 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.693 | 1.975 | 0.592 | 0.186 |
| JAX (batched anti-diagonals) | 4.700 | — | 0.156 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.670 | — | 0.233 |
| Numba (parallel) | — | 1.745 | — | 0.731 |
| NumPy (anti-diagonal batched) | — | 580.207 | — | 0.605 |
| PyTorch (anti-diagonal batched) | — | 141.876 | — | 0.144 |
| JAX (vmap + lax.scan) | — | 89.337 | — | 0.349 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.190 | 0.733 | 0.753 | 0.251 |
| JAX (jit + lax.scan) | 3.630 | 44.770 | 0.167 | 0.193 |
| NumPy (batched vectorized) | — | 508.003 | — | 0.496 |
| Numba (parallel) | — | 1.741 | — | 1.058 |
| PyTorch (batched vectorized) | — | 49.519 | — | 0.055 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.183 | 6.347 | 0.466 | 2.023 |
| Parakeet (par.map) | 0.181 | Not run on this backend | 0.270 | — |
| Parakeet (comprehension) | 0.184 | 3.311 | 0.264 | 0.130 |
| PyTorch (torch.compile) | 0.188 | — | 3.998 | — |
| PyTorch (eager) | 0.762 | — | 0.052 | — |
| JAX (jit) | 0.287 | — | 0.193 | — |
| Parakeet (par operators) | Not run on this backend | 3.283 | — | 0.131 |
| Parakeet (loop, 1T) | Not run on this backend | 6.294 | — | 0.130 |
| NumPy (broadcast) | — | 114.652 | — | 0.140 |
| Numba (parallel) | — | 7.996 | — | 1.582 |
| Numba (1T) | — | 85.313 | — | 0.292 |
| PyTorch (CPU) | — | 333.026 | — | 0.340 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.183 | Not run on this backend | 0.236 | — |
| Parakeet (comprehension) | 0.190 | 3.565 | 0.276 | 0.124 |
| JAX (jit) | 4.449 | — | 0.085 | — |
| Parakeet (par operators) | Not run on this backend | 3.569 | — | 0.124 |
| Parakeet (loop, 1T) | Not run on this backend | 105.958 | — | 0.203 |
| NumPy (vectorized) | — | 1,262.452 | — | 1.264 |
| Numba (parallel) | — | 7.572 | — | 0.476 |
| Numba (1T) | — | 101.161 | — | 0.266 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.278 | Not run on this backend | 0.499 | — |
| Parakeet (NumPy) | 0.269 | 0.694 | 0.438 | 0.172 |
| Parakeet (comprehension) | 0.270 | 0.698 | 0.545 | 0.254 |
| PyTorch (torch.compile) | 0.568 | — | 1.147 | — |
| JAX (jit) | 0.473 | — | 2.076 | — |
| Parakeet (par operators) | Not run on this backend | 0.394 | — | 0.404 |
| Parakeet (loop, 1T) | Not run on this backend | 18.831 | — | 0.270 |
| NumPy (broadcast) | — | 843.889 | — | 0.845 |
| Numba (parallel) | — | 1.981 | — | 0.404 |
| PyTorch (broadcast) | — | 133.819 | — | 0.130 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.411 | 2.558 | 0.397 | 0.233 |
| Parakeet (par.parfor) | 0.383 | Not run on this backend | 0.349 | — |
| Parakeet (comprehension) | 0.387 | 2.499 | 0.360 | 0.467 |
| PyTorch (torch.compile) | 0.385 | — | 3.765 | — |
| JAX (jit) | 2.156 | — | 0.078 | — |
| Parakeet (par operators) | Not run on this backend | 2.488 | — | 0.242 |
| Parakeet (loop, 1T) | Not run on this backend | 6.393 | — | 0.403 |
| NumPy (slicing) | — | 37.557 | — | 0.038 |
| Numba (parallel) | — | 1.202 | — | 0.682 |
| PyTorch (conv2d) | — | 151.760 | — | 0.150 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.659 | Not run on this backend | 0.356 | — |
| JAX (associative_scan) | 1.165 | — | 1.020 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.568 | — | 0.256 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.572 | — | 0.373 |
| Parakeet (1T) | Not run on this backend | 27.591 | — | 0.337 |
| SciPy (lfilter) | — | 110.290 | — | 0.112 |
| Numba (1T) | — | 36.858 | — | 0.148 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.649 | 10.098 | 1.023 | 0.604 |
| Parakeet (comprehension) | 1.649 | 10.038 | 0.887 | 0.441 |
| PyTorch (torch.compile) | 0.781 | — | 2.084 | — |
| JAX (jit) | 0.907 | — | 0.435 | — |
| Parakeet (loop, 1T) | Not run on this backend | 77.484 | — | 0.323 |
| NumPy (matmul + add.at) | — | 133.333 | — | 0.137 |
| Numba (parallel) | — | 10.248 | — | 2.252 |
| PyTorch (cdist + scatter) | — | 139.958 | — | 0.101 |
| scikit-learn (KMeans, 1 iter) | — | 28.089 | — | 0.058 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.42/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.782 | Not run on this backend | 0.537 | — |
| Parakeet (Biotite sequences to score) | 11.724 | 2.317 | 0.735 | 0.370 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.450 | — | 0.270 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.916 | — | 0.693 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.148 | — | 0.570 |
| Biopython (C PairwiseAligner) | — | 13.192 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.334 | — | 0.023 |
| parasail (C SIMD) | — | 9.535 | — | 0.010 |
| Numba (parallel) | — | 0.330 | — | 1.127 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.568 | Not run on this backend | 0.647 | — |
| Parakeet (list[str] to result) | 2.294 | 0.660 | 0.637 | 0.219 |
| Parakeet (pandas Arrow strings to result) | 2.240 | 0.631 | 0.378 | 0.211 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.290 | — | 0.424 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.673 | — | 0.169 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.749 | — | 0.163 |
| edlib (C++ Myers) | — | 6.235 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.786 | — | 0.005 |
| Numba (parallel) | — | 0.134 | — | 1.739 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.201 | Not run on this backend | 1.086 | — |
| PyTorch (torch.compile float32) | 0.875 | — | 3.123 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.292 | — | 0.894 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.789 | — | 0.314 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.520 | — | 0.173 |
| RDKit (C++ BulkTanimoto) | — | 284.605 | — | 0.286 |
| Numba (parallel) | — | 1.419 | — | 0.681 |
| SciPy (cdist jaccard) | — | 7,776.034 | — | 7.780 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.595 | Not run on this backend | 5.302 | — |
| Parakeet (comprehension) | 0.647 | Not run on this backend | 5.112 | — |
| Parakeet (Biotite atoms to result) | 2.326 | Not run on this backend | 5.057 | — |
| PyTorch (batched SVD) | 2.079 | 6.138 | 0.913 | 0.009 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.384 | — | 2.458 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.415 | — | 2.171 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.932 | — | 1.585 |
| NumPy (batched SVD) | — | 24.051 | — | 0.028 |
| Biotite (batched f32) | — | 22.594 | — | 0.024 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.182 | — | 2.476 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.436 | Not run on this backend | 0.307 | — |
| PyTorch (scatter_add) | 0.968 | — | 0.024 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 3.648 | — | 0.210 |
| Parakeet (scatter, 1T) | Not run on this backend | 35.419 | — | 0.176 |
| Parakeet (naive loop, 1T) | Not run on this backend | 23.071 | — | 0.157 |
| NumPy (6× bincount) | — | 42.316 | — | 0.049 |
| Numba (1T) | — | 17.065 | — | 0.218 |
| Numba (parallel) | — | 11.308 | — | 1.727 |
| PyTorch (scatter) | — | 17.975 | — | 0.016 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.138 | 1.026 | 0.528 | 0.262 |
| Parakeet (par.parfor) | 0.129 | 0.743 | 0.389 | 0.206 |
| Parakeet (NumPy) | 0.318 | 1.548 | 1.988 | 1.056 |
| Parakeet (Biotite atoms to result) | 2.737 | Not run on this backend | 2.289 | — |
| PyTorch (torch.compile) | 0.149 | — | 1.999 | — |
| JAX (jit) | 0.196 | — | 0.422 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.168 | — | 0.206 |
| NumPy (broadcast) | — | 35.507 | — | 0.044 |
| Biotite (dihedral) | — | 37.338 | — | 0.038 |
| Numba (parallel) | — | 0.354 | — | 0.807 |
| PyTorch (vectorized) | — | 5.452 | — | 0.007 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 2.030 | — | 1.151 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.972 | Not run on this backend | 0.578 | — |
| Parakeet (filter_pairs) | 1.895 | Not run on this backend | 0.608 | — |
| Parakeet (Biotite atoms to result) | 4.147 | 2.154 | 0.505 | 0.261 |
| PyTorch (cdist + nonzero) | 1.069 | — | 0.045 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.682 | — | 0.765 |
| Parakeet (filtered comprehension) | Not run on this backend | 0.983 | — | 0.218 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.790 | — | 0.204 |
| Parakeet (loop, 1T) | Not run on this backend | 18.404 | — | 0.203 |
| SciPy (cKDTree.query_pairs) | — | 5.349 | — | 0.005 |
| Biotite (CellList) | — | 6.519 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 4.132 | — | 0.941 |
| SciPy (cdist full matrix) | — | 103.249 | — | 0.106 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 167.155 | 65.470 | 0.967 | 0.443 |
| Parakeet (FASTQ text pairs to result) | 203.331 | 76.541 | 0.907 | 0.415 |
| Parakeet (read comprehension) | Not run on this backend | 70.743 | — | 0.530 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 414.991 | — | 0.797 |
| Numba (parallel rolling) | — | 583.596 | — | 3.128 |
| Biotite (KmerAlphabet) | — | 3,902.984 | — | 4.007 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.487 | Not run on this backend | 1.043 | — |
| Parakeet (list[str] to result) | 8.291 | 1.442 | 0.305 | 0.132 |
| Parakeet (packed, multicore) | Not run on this backend | 0.531 | — | 0.468 |
| Parakeet (packed, 1T) | Not run on this backend | 10.141 | — | 0.391 |
| Numba (same unitig scoring, parallel) | — | 0.440 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.024 | Not run on this backend | 1.053 | — |
| Parakeet (list[str] to abundance) | 28.175 | 16.787 | 1.072 | 0.662 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 5.662 | — | 0.632 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 95.794 | — | 0.612 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 78.524 | — | 0.558 |
| Numba (parallel EC + EM) | — | 9.141 | — | 3.927 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.141 | 1.476 | 2.727 | 1.106 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.495 | — | 1.422 |
| Parakeet (1T) | Not run on this backend | 21.436 | — | 0.024 |
| Numba (parallel, 32T) | — | 41.996 | — | 9.872 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,982.722 | — | 1.992 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.625 | 1.423 | 1.423 | 0.579 |
| Parakeet (pandas, dense keys) | 2.742 | 1.478 | 0.744 | 0.496 |
| Parakeet (SeriesGroupBy .agg) | 2.750 | 1.499 | 0.559 | 0.382 |
| Parakeet (pandas, dynamic keys) | 4.440 | 2.797 | 1.351 | 0.657 |
| Parakeet (direct pd.DataFrame) | 5.013 | 2.861 | 0.873 | 0.555 |
| pandas (eager) | — | 15.023 | — | 0.022 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.905 | 3.333 | 1.678 | 0.935 |
| Parakeet (direct pd.DataFrame) | 6.570 | 4.127 | 1.210 | 0.932 |
| pandas (eager) | — | 28.793 | — | 0.029 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.301 | 2.026 | 1.235 | 0.604 |
| Parakeet (direct pd.DataFrame) | 9.536 | 3.482 | 1.101 | 0.593 |
| pandas (eager) | — | 8.373 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.553 | 1.336 | 0.411 | 0.167 |
| Parakeet (direct pd.DataFrame) | 3.437 | 1.981 | 0.344 | 0.166 |
| pandas (eager) | — | 4.965 | — | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.473 | 1.933 | 1.160 | 0.513 |
| Parakeet (direct pd.Series) | 4.737 | 2.130 | 0.493 | 0.451 |
| pandas (eager) | — | 23.477 | — | 0.031 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.096 | 4.664 | 1.076 | 0.272 |
| Parakeet (direct pd.Series) | 8.220 | 4.899 | 0.582 | 0.272 |
| pandas (eager) | — | 35.580 | — | 0.037 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.652 | 0.801 | 0.589 | 0.202 |
| Parakeet (direct pd.Series Arrow) | 2.916 | 1.015 | 0.395 | 0.201 |
| pandas (eager, object str) | — | 18.066 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.514 | — | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.938 | 6.013 | 0.532 | 0.305 |
| Parakeet (direct pd.Series Float64) | 9.580 | 6.829 | 0.387 | 0.305 |
| pandas (eager) | — | 22.997 | — | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.308 | 1.311 | 0.334 | 0.211 |
| Parakeet (direct pd.DataFrame) | 3.124 | 1.729 | 0.231 | 0.210 |
| pandas (eager) | — | 19.618 | — | 0.025 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.748 | 0.197 | 0.229 | 0.136 |
| Python class + NumPy (eager) | — | 2.916 | — | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.117 | 1.964 | 0.197 | 0.111 |
| Parakeet (Alphabet LUT) | 3.193 | 0.600 | 0.188 | 0.110 |
| Parakeet (loop) | 2.644 | Not run on this backend | 0.198 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.516 | — | 0.148 |
| NumPy (broadcast) | — | 7.562 | — | 0.008 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.903 | 0.295 | 1.528 | 0.895 |
| pandas (eager) | — | 0.360 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.891 | 0.580 | 0.268 | 0.158 |
| pandas (eager) | — | 1.415 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.145 | 1.162 | 0.318 | 0.155 |
| pandas (eager) | — | 5.991 | — | 0.010 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.438 | 0.788 | 0.528 | 0.384 |
| pandas (eager) | — | 3.043 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.178 | 0.499 |
| Parakeet (comprehension) | 0.173 | 0.288 |
| Parakeet (par.* combinators) | 0.174 | 0.294 |
| Parakeet (par.map) | 0.174 | 0.289 |
| Parakeet (for loop) | 0.169 | 0.295 |
| Numba (parallel) | 0.075 | 0.865 |
| Faiss (IndexFlatL2) | 0.046 | 0.001 |
| SciPy (cKDTree) | 2.222 | 0.003 |
| scikit-learn (brute) | 2.826 | 0.010 |
| PyKeOps | 0.060 | 3.771 |
| PyTorch (cdist) | 56.216 | 0.049 |
| NumPy | 7.191 | 0.009 |
| JAX jit (blocked GEMM) | 1.311 | 0.100 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.950 | 0.835 |
| Parakeet (par.nn helpers) | 1.008 | 0.631 |
| Parakeet (comprehension) | 0.962 | 0.730 |
| Parakeet (par.* combinators) | 0.943 | 0.693 |
| Parakeet (for loop) | 0.443 | 0.204 |
| Numba (parallel) | 0.082 | 1.120 |
| PyKeOps | 0.162 | 3.771 |
| SciPy (cdist) | 1.208 | 0.004 |
| PyTorch (cdist) | 74.991 | 0.081 |
| NumPy | 7.803 | 0.008 |
| JAX jit (blocked GEMM) | 0.486 | 0.051 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.841 | 0.031 |
| Parakeet (comprehension) | 0.836 | 0.002 |
| Parakeet (par.* combinators) | 0.838 | 0.002 |
| Parakeet (par.map) | 0.837 | 0.001 |
| Parakeet (for loop) | 0.837 | 0.002 |
| Numba (parallel) | 3.416 | 0.007 |
| Faiss (IndexFlatL2) | 0.668 | 0.006 |
| SciPy (cKDTree) | 10.080 | 0.011 |
| scikit-learn (brute) | 118.616 | 0.098 |
| PyKeOps | 6.997 | 0.006 |
| PyTorch (cdist) | 77.524 | 0.064 |
| NumPy | 300.053 | 0.300 |
| JAX jit (blocked GEMM) | 3.253 | 0.062 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.118 | 0.004 |
| Parakeet (par.nn helpers) | 3.129 | 0.004 |
| Parakeet (comprehension) | 3.112 | 0.004 |
| Parakeet (par.* combinators) | 3.129 | 0.004 |
| Parakeet (for loop) | 3.303 | 0.004 |
| Numba (parallel) | 4.822 | 0.010 |
| PyKeOps | 4.578 | 0.006 |
| SciPy (cdist) | 74.956 | 0.074 |
| PyTorch (cdist) | 101.119 | 0.145 |
| NumPy | 317.009 | 0.321 |
| JAX jit (blocked GEMM) | 4.099 | 0.101 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.003 | 0.602 |
| Parakeet (par.nn helpers) | 0.904 | 0.593 |
| Parakeet (par.* combinators) | 0.837 | 0.741 |
| PyTorch SDPA | 117.706 | 0.500 |
| NumPy | 26.998 | 0.071 |
| JAX jit (causal SDPA) | 0.891 | 0.103 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.583 | 0.397 |
| Parakeet (par.nn helpers) | 1.575 | 0.395 |
| Parakeet (par.* combinators) | 1.600 | 0.507 |
| PyTorch (cross_entropy) | 11.999 | 0.014 |
| NumPy | 8.987 | 0.015 |
| JAX jit (blocked logsumexp) | 1.787 | 0.117 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.359 | 0.250 |
| Parakeet (comprehension) | 0.359 | 0.236 |
| Parakeet (NumPy broadcast) | 0.366 | 0.245 |
| Parakeet (for loop) | 0.372 | 0.238 |
| Numba (parallel) | 17.999 | 1.611 |
| Numba (serial) | 0.296 | 0.295 |
| PyTorch (scatter_add) | 0.515 | 0.001 |
| NumPy | 0.743 | 0.001 |
| JAX jit (segment sum) | 0.415 | 0.064 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.42 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`42209b863063`](https://github.com/iskandr/parakeet/commit/42209b863063ce238cd6836611c36856b7607d04).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.42/benchmarks)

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
| Parakeet (planned) | 0.150 | 0.451 | 0.850 | 0.314 |
| Parakeet (source order) | 0.146 | 0.452 | 0.352 | 0.126 |
| JAX jit (factored) | 0.193 | 0.420 | 0.198 | 0.132 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.122 | 0.318 | 0.624 | 0.208 |
| Parakeet (source order) | 0.884 | 0.179 | 0.486 | 0.111 |
| JAX jit (factored) | 0.167 | 0.076 | 0.153 | 0.035 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.123 | 0.255 | 0.629 | 0.145 |
| Parakeet (source order) | 0.717 | 0.314 | 0.543 | 0.130 |
| JAX jit (factored) | 0.166 | 0.237 | 0.152 | 0.048 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.232 | 0.513 | 1.212 | 0.124 |
| Parakeet (separate projections) | 0.228 | 0.521 | 1.782 | 0.121 |
| JAX jit (factored) | 0.267 | 1.602 | 6.382 | 0.063 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.120 | Not run on this backend | 0.379 | — |
| Parakeet (NVRTC) | 0.124 | Not run on this backend | 0.111 | — |
| JAX jit | 0.164 | 0.162 | 0.100 | 0.012 |
| Parakeet (CPU) | Not run on this backend | 0.204 | — | 0.250 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.431 | 1.659 | 0.913 | 0.544 |
| JAX jit (sorted segment reductions) | 0.479 | 4.926 | 0.321 | 0.193 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.309 | 1.310 | 0.386 | 0.280 |
| JAX jit (rolling hyperplane JVP) | 2.606 | 4.525 | 0.146 | 0.190 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.447 | 1.176 | 0.603 | 0.512 |
| JAX jit (rolling hyperplanes) | 3.242 | 1.626 | 0.152 | 0.137 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.997 | 0.321 | 0.558 | 0.424 |
| Parakeet (Arrow input) | 1.729 | 0.762 | 0.434 | 0.260 |
| pandas Categorical | — | 0.063 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.122 | 0.253 | 0.205 | 0.105 |
| JAX jit (static dictionary) | 0.105 | 0.108 | 0.210 | 0.134 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.211 | 0.506 | 0.430 | 0.303 |
| JAX jit (packed gather) | 0.128 | 0.173 | 0.097 | 0.050 |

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
| Parakeet | 0.499 | 0.808 | 2.481 | 0.296 |
| PyTorch matmul | 0.045 | 41.774 | 0.000 | 0.042 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.509 | 0.606 | 1.752 | 0.561 |
| PyTorch matmul | 0.073 | 9.934 | 0.000 | 0.011 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.505 | 1.416 | 2.405 | 0.216 |
| PyTorch matmul | 0.038 | 5.988 | 0.000 | 0.014 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.501 | 0.553 | 1.589 | 0.412 |
| PyTorch matmul | 0.073 | 0.194 | 0.000 | 0.001 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.896 | 1.658 | 0.006 | 0.367 |
| PyTorch eager | 0.499 | 1.605 | 0.001 | 0.002 |
| torch.compile | 0.596 | 0.497 | 1.486 | 1.795 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.641 | 22.632 | 9.711 | 5.126 |
| PyTorch eager | 6.573 | 15.526 | 0.007 | 0.018 |
| torch.compile | 2.964 | 8.342 | 11.065 | 5.448 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.521 | 0.662 | 3.368 | 1.510 |
| PyTorch eager | 0.075 | 0.160 | 0.099 | 0.015 |
| torch.compile | 0.196 | 0.265 | 6.131 | 14.249 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.583 | 1.257 | 3.392 | 0.604 |
| xarray with CuPy | 0.710 | — | 0.368 | — |
| xarray with NumPy | — | 5.533 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.831 | 1.163 | 0.674 | 0.462 |
| xarray with CuPy | 1.034 | — | 0.151 | — |
| xarray with NumPy | — | 7.985 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.278 | 1.232 | 0.489 | 0.272 |
| CuPy sparse | 0.726 | — | 10.120 | — |
| SciPy sparse | — | 6.348 | — | 0.008 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.315 | 0.583 | 0.554 | 0.329 |
| CuPy | 2.208 | — | 7.007 | — |
| Parakeet (Arrow batch to result) | 2.205 | 1.330 | 0.003 | 0.002 |
| NumPy | — | 0.649 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.343 | 7.253 | 3.955 | 0.745 |
| CuPy | 1.169 | — | 1.185 | — |
| NumPy | — | 3.738 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.637 | 0.473 | 2.233 | 0.745 |
| CuPy | 1.115 | — | 1.900 | — |
| NumPy | — | 3.496 | — | 0.004 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.381 | 0.589 | 0.767 | 0.685 |
| CuPy | 0.652 | — | 1.214 | — |
| NumPy | — | 0.672 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.251 | 0.483 | 1.260 | 0.495 |
| CuPy | 0.383 | — | 0.336 | — |
| NumPy | — | 0.436 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.405 | 0.871 | 0.993 | 0.808 |
| CuPy | 1.104 | — | 0.107 | — |
| NumPy | — | 1.262 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.285 | 0.164 | 1.074 | 0.254 |
| CuPy | 0.155 | — | 0.286 | — |
| NumPy | — | 0.519 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.358 | 0.032 | 0.235 | 0.121 |
| RDKit bulk (CPU) | 0.035 | 0.022 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.396 | 7.697 | 0.013 | 0.009 |
| RDKit parse and bulk (CPU) | 7.491 | 4.950 | 0.008 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.42/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.252 | 0.474 | 0.590 | 0.603 |
| JAX ragged_dot | 0.239 | 3.021 | 3.348 | 0.074 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.228 | 0.261 | 0.247 | 0.154 |
| CuPy | 0.529 | — | 0.657 | — |
| NumPy | — | 1.617 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.206 | 0.228 | 0.219 | 0.123 |
| CuPy | 0.319 | — | 0.200 | — |
| NumPy | — | 0.710 | — | 0.001 |

<!-- end measurements -->
