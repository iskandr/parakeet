# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.4 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.4) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.520 | 472.858 | 1.271 | 1.415 |
| Parakeet (comprehension) | 29.603 | 439.977 | 0.347 | 1.200 |
| Parakeet (par.* combinators) | 31.451 | 381.571 | 0.931 | 0.812 |
| Parakeet (par.map) | 29.611 | 521.467 | 0.339 | 0.889 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.404 | — | 0.204 | — |
| torch.compile | 18.322 | — | 6.961 | — |
| torch.compile (broadcast) | 73.635 | — | 7.348 | — |
| JAX jit | 130.646 | — | 0.405 | — |
| JAX jit (blocked GEMM) | 27.344 | 1,300.959 | 2.903 | 1.382 |
| Faiss (IndexFlatL2) | 18.393 | 1,935.411 | 0.114 | 2.020 |
| PyKeOps | 42.722 | 1,307.042 | 0.192 | 8.857 |
| Numba (parallel) | — | 1,657.897 | — | 3.288 |
| SciPy (cKDTree) | — | 3,803.306 | — | 3.239 |
| scikit-learn (brute) | — | 10,295.023 | — | 10.402 |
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
| Parakeet (NumPy style) · untiled | 7.458 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.532 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.508 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.571 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.251 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.617 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.256 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.604 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.347 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.839 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.331 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.748 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.256 | 2,117.421 | 2.214 | 2.451 |
| Parakeet (par.nn helpers) | 68.236 | 2,169.683 | 0.374 | 2.377 |
| Parakeet (comprehension) | 68.147 | 2,049.374 | 1.149 | 2.339 |
| Parakeet (par.* combinators) | 68.267 | 2,015.627 | 0.373 | 2.419 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.749 | — | 0.108 | — |
| torch.compile | 35.079 | — | 4.881 | — |
| torch.compile (broadcast) | 91.349 | — | 3.985 | — |
| JAX jit | 148.922 | — | 7.064 | — |
| JAX jit (blocked GEMM) | 49.873 | 5,296.074 | 2.141 | 6.042 |
| PyKeOps | 46.578 | 2,383.287 | 0.165 | 8.720 |
| Numba (parallel) | — | 2,370.402 | — | 4.417 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.238 | 441.793 | 3.218 | 0.903 |
| Parakeet (par.nn helpers) | 20.012 | 452.134 | 0.302 | 0.931 |
| Parakeet (par.* combinators) | 17.890 | 438.359 | 3.157 | 1.048 |
| CuPy | 122.953 | — | 6.154 | — |
| PyTorch SDPA | 12.922 | 109,802.972 | 0.025 | 113.953 |
| torch.compile | 12.962 | — | 0.161 | — |
| JAX jit | 22.978 | — | 3.617 | — |
| JAX jit (causal SDPA) | 22.944 | 2,128.554 | 0.659 | 1.996 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.686 | 26.852 | 0.514 | 0.318 |
| Parakeet (comprehension) | 13.399 | 26.631 | 0.445 | 0.324 |
| Parakeet (NumPy broadcast) | 13.401 | 24.715 | 0.335 | 0.310 |
| Parakeet (for loop) | 13.396 | 27.797 | 0.383 | 0.316 |
| CuPy | 26.370 | — | 1.106 | — |
| PyTorch (scatter_add) | 26.497 | 79.766 | 0.091 | 0.098 |
| torch.compile | 13.306 | — | 1.349 | — |
| JAX jit | 16.355 | — | 0.198 | — |
| JAX jit (segment sum) | 25.315 | 69.042 | 0.176 | 0.152 |
| Numba (parallel) | — | 20.619 | — | 2.687 |
| Numba (serial) | — | 52.438 | — | 0.415 |
| NumPy | — | 143.019 | — | 0.143 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 115.140 | Not run on this backend | 1.704 | — |
| Parakeet (BFS->DFS, CUDA) | 123.298 | Not run on this backend | 1.461 | — |
| XGBoost (CUDA hist, 1 tree) | 10.983 | — | 0.085 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 24.565 | — | 0.882 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 12.185 | — | 1.043 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 23.123 | — | 0.868 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.710 | — | 1.187 |
| scikit-learn (HistGB) | — | 72.558 | — | 0.102 |
| LightGBM (1 tree) | — | 4.311 | — | 0.033 |
| XGBoost (hist, 1 tree) | — | 3.139 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 72.999 | Not run on this backend | 0.084 | — |
| Parakeet (BFS->DFS, CUDA) | 80.814 | Not run on this backend | 0.084 | — |
| XGBoost (CUDA hist, 1 tree) | 9.386 | — | 0.013 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.272 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.437 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.911 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.167 | — | 0.006 |
| scikit-learn (HistGB) | — | 52.978 | — | 0.068 |
| LightGBM (1 tree) | — | 6.089 | — | 0.025 |
| XGBoost (hist, 1 tree) | — | 2.851 | — | 0.057 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.503 | 2,456.571 | 2.491 | 2.690 |
| Parakeet (par.nn helpers) | 37.587 | 2,490.272 | 0.269 | 2.748 |
| Parakeet (par.* combinators) | 37.364 | 2,497.911 | 0.677 | 2.751 |
| CuPy | 74.827 | — | 0.759 | — |
| PyTorch (cross_entropy) | 21.524 | 849.735 | 0.023 | 0.983 |
| torch.compile | 12.417 | — | 2.680 | — |
| JAX jit | 16.447 | — | 4.822 | — |
| JAX jit (blocked logsumexp) | 21.615 | 1,826.437 | 0.883 | 2.026 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.075 | 36.784 | 0.623 | 0.145 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.682 | 35.752 | 12.515 | 7.155 | 5.9e-08 | 9.2e-08 | 123 |
| Parakeet par.nn.Module FP32 | 2.522 | 35.559 | 6.251 | 6.692 | 8e-08 | 9e-08 | 98 |
| Parakeet NumPy functional TF32 | 2.274 | Not run on this backend | 8.469 | — | 7.2e-05 | — | 109 |
| Parakeet par.nn.Module TF32 | 2.332 | Not run on this backend | 5.469 | — | 7.3e-05 | — | 98 |
| torch.compile FP32 | 3.868 | 41.084 | 15.738 | 24.464 | 4.8e-08 | 1e-07 | — |
| torch.compile TF32 | 3.857 | — | 6.218 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 3.900 | — | 9.838 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.714 | 29.522 | 20.176 | 1.212 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.160 | — | 6.518 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 18.343 | 210.161 | 0.048 | 0.475 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.893 | 557.146 | 10.238 | 13.904 | 2.2e-07 | 1.9e-07 | 202 |
| Parakeet par.nn.Module FP32 | 13.985 | 507.331 | 7.669 | 12.721 | 2e-07 | 2e-07 | 183 |
| Parakeet NumPy functional TF32 | 6.805 | Not run on this backend | 7.549 | — | 7.9e-05 | — | 202 |
| Parakeet par.nn.Module TF32 | 6.575 | Not run on this backend | 5.610 | — | 7.9e-05 (1 outlier leaf) | — | 183 |
| torch.compile FP32 | 8.424 | 178.993 | 13.230 | 12.676 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 6.675 | — | 10.074 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 6.619 | — | 10.315 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.488 | 277.483 | 32.809 | 1.268 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.659 | — | 8.579 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.945 | 985.720 | 0.087 | 1.636 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 54.105 | 2,112.525 | 10.910 | 24.579 | 1.8e-07 | 1.2e-07 | 295 |
| Parakeet par.nn.Module FP32 | 55.978 | 1,823.441 | 10.812 | 24.487 | 1.8e-07 | 1.2e-07 | 268 |
| Parakeet NumPy functional TF32 | 26.597 | Not run on this backend | 7.515 | — | 8.2e-05 (5 outlier leaves) | — | 289 |
| Parakeet par.nn.Module TF32 | 24.768 | Not run on this backend | 6.763 | — | 8.1e-05 (4 outlier leaves) | — | 262 |
| torch.compile FP32 | 44.188 | 799.312 | 16.876 | 16.336 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.102 | — | 13.892 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.541 | — | 12.169 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 47.235 | 1,210.969 | 34.452 | 2.461 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.899 | — | 9.679 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.4/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 14.117 | 0.665 |
| Parakeet TF32 PTX | 6.305 | 20.551 |
| Parakeet TF32 NVRTC | 6.300 | 15.795 |
| Parakeet TF32 nvcc | 6.901 | 15.554 |
| torch.compile FP32 | 10.177 | 2.090 |
| torch.compile TF32 | 6.235 | 0.861 |
| torch.compile SDPA TF32 | 6.528 | 0.776 |
| JAX jit FP32 | 12.837 | 32.755 |
| JAX jit TF32 | 5.848 | 8.622 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.139 | 1,275.504 | 0.634 | 2.831 |
| Parakeet (2D comprehension) | 24.454 | 1,103.237 | 0.350 | 1.304 |
| PyTorch (CUDA eager) | 301.700 | — | 0.390 | — |
| PyTorch (CUDA torch.compile) | 16.281 | — | 100.212 | — |
| JAX (CUDA jit) | 27.141 | — | 6.035 | — |
| Numba (parallel) | — | 1,033.883 | — | 1.838 |
| PyTorch (shifted stencil) | — | 17,335.072 | — | 15.423 |
| JAX (jit shifted stencil) | — | 2,411.094 | — | 3.158 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.529 | 1,173.873 | 2.624 | 1.838 |
| Parakeet (online parfor, O(N) mem) | 846.851 | 1,342.161 | 1.357 | 1.971 |
| PyTorch (CUDA eager) | 46.351 | — | 0.277 | — |
| PyTorch (CUDA torch.compile) | 16.116 | — | 30.254 | — |
| JAX (CUDA jit) | 12.488 | — | 3.858 | — |
| SciPy (cdist + logsumexp) | — | 22,687.534 | — | 22.151 |
| Numba (parallel online) | — | 1,026.057 | — | 2.850 |
| PyTorch (cdist + logsumexp) | — | 2,862.053 | — | 2.843 |
| JAX (jit + logsumexp) | — | 2,132.800 | — | 2.185 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.781 | 624.601 | 0.310 | 0.806 |
| Parakeet (NumPy vectorized) | 10.364 | 655.313 | 0.640 | 1.078 |
| PyTorch (CUDA eager) | 869.986 | — | 0.871 | — |
| JAX (CUDA jit) | 34.636 | — | 0.222 | — |
| NumPy (vectorized RK4) | — | 29,128.519 | — | 41.715 |
| Numba (parallel) | — | 613.252 | — | 1.155 |
| PyTorch (vectorized RK4) | — | 10,166.479 | — | 8.709 |
| JAX (jit + fori_loop) | — | 4,821.189 | — | 5.191 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 812.892 | 1,061.279 | 1.558 | 1.443 |
| Parakeet (par.value_and_grad) | 67.991 | 3,491.837 | 0.893 | 3.791 |
| Parakeet (closed-form grad) | 67.808 | 3,129.230 | 0.752 | 3.463 |
| PyTorch (CUDA autograd) | 35.175 | — | 0.227 | — |
| JAX (CUDA jit + value_and_grad) | 31.703 | — | 0.448 | — |
| NumPy (vectorized GD) | — | 3,140.103 | — | 2.888 |
| Numba (parallel) | — | 131.904 | — | 1.621 |
| PyTorch (autograd GD) | — | 6,962.302 | — | 6.375 |
| JAX (jit + value_and_grad) | — | 4,981.228 | — | 5.406 |
| scikit-learn (L-BFGS solver) | — | 770.189 | — | 0.729 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.431 | 21.333 | 0.367 | 0.673 |
| JAX (sorted segment sum) | 6.665 | — | 0.199 | — |
| Parakeet (comprehension) | Not run on this backend | 18.371 | — | 0.286 |
| Parakeet (loop, 1T) | Not run on this backend | 24.358 | — | 0.317 |
| SciPy (scipy.sparse CSR) | — | 53.982 | — | 0.059 |
| Numba (parallel) | — | 15.933 | — | 1.006 |
| PyTorch (sparse CSR mm) | — | 20.131 | — | 0.043 |
| JAX (jit segment_sum) | — | 157.994 | — | 0.399 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.612 | 1.644 | 0.415 | 0.265 |
| JAX (batched anti-diagonals) | 5.166 | — | 0.180 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.095 | — | 0.269 |
| Numba (parallel) | — | 0.903 | — | 1.065 |
| NumPy (anti-diagonal batched) | — | 1,039.246 | — | 1.053 |
| PyTorch (anti-diagonal batched) | — | 175.949 | — | 0.184 |
| JAX (vmap + lax.scan) | — | 60.117 | — | 0.410 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.316 | 2.501 | 0.467 | 0.292 |
| JAX (jit + lax.scan) | 3.921 | 36.838 | 0.170 | 0.237 |
| NumPy (batched vectorized) | — | 375.040 | — | 0.381 |
| Numba (parallel) | — | 2.290 | — | 1.800 |
| PyTorch (batched vectorized) | — | 60.182 | — | 0.075 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.249 | 3.663 | 0.547 | 1.667 |
| Parakeet (par.map) | 0.250 | Not run on this backend | 0.307 | — |
| Parakeet (comprehension) | 0.249 | 3.766 | 0.284 | 0.190 |
| PyTorch (torch.compile) | 0.144 | — | 3.317 | — |
| PyTorch (eager) | 0.668 | — | 0.071 | — |
| JAX (jit) | 0.390 | — | 0.202 | — |
| Parakeet (par operators) | Not run on this backend | 3.625 | — | 0.205 |
| Parakeet (loop, 1T) | Not run on this backend | 3.676 | — | 0.195 |
| NumPy (broadcast) | — | 108.392 | — | 0.131 |
| Numba (parallel) | — | 1.940 | — | 0.862 |
| Numba (1T) | — | 87.276 | — | 0.324 |
| PyTorch (CPU) | — | 1,057.374 | — | 1.056 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.181 | Not run on this backend | 0.258 | — |
| Parakeet (comprehension) | 0.185 | 3.586 | 0.292 | 0.194 |
| JAX (jit) | 4.314 | — | 0.138 | — |
| Parakeet (par operators) | Not run on this backend | 3.510 | — | 0.190 |
| Parakeet (loop, 1T) | Not run on this backend | 89.091 | — | 0.259 |
| NumPy (vectorized) | — | 938.248 | — | 0.712 |
| Numba (parallel) | — | 6.185 | — | 0.599 |
| Numba (1T) | — | 84.441 | — | 0.280 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.418 | Not run on this backend | 0.532 | — |
| Parakeet (NumPy) | 0.412 | 1.073 | 0.526 | 0.214 |
| Parakeet (comprehension) | 0.411 | 1.090 | 0.534 | 0.234 |
| PyTorch (torch.compile) | 0.502 | — | 1.454 | — |
| JAX (jit) | 0.516 | — | 1.792 | — |
| Parakeet (par operators) | Not run on this backend | 1.178 | — | 0.219 |
| Parakeet (loop, 1T) | Not run on this backend | 18.952 | — | 0.300 |
| NumPy (broadcast) | — | 942.368 | — | 0.959 |
| Numba (parallel) | — | 1.821 | — | 0.520 |
| PyTorch (broadcast) | — | 308.780 | — | 0.287 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.510 | 8.160 | 0.425 | 0.335 |
| Parakeet (par.parfor) | 0.513 | Not run on this backend | 0.338 | — |
| Parakeet (comprehension) | 0.698 | 16.251 | 0.470 | 0.345 |
| PyTorch (torch.compile) | 0.336 | — | 5.187 | — |
| JAX (jit) | 2.250 | — | 0.086 | — |
| Parakeet (par operators) | Not run on this backend | 10.914 | — | 0.288 |
| Parakeet (loop, 1T) | Not run on this backend | 16.512 | — | 0.271 |
| NumPy (slicing) | — | 22.962 | — | 0.029 |
| Numba (parallel) | — | 2.121 | — | 0.513 |
| PyTorch (conv2d) | — | 52.224 | — | 0.068 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.355 | Not run on this backend | 0.480 | — |
| JAX (associative_scan) | 0.886 | — | 1.935 | — |
| Parakeet (parallel scan) | Not run on this backend | 15.126 | — | 0.274 |
| Parakeet (SciPy lfilter) | Not run on this backend | 13.726 | — | 0.316 |
| Parakeet (1T) | Not run on this backend | 31.219 | — | 0.200 |
| SciPy (lfilter) | — | 64.335 | — | 0.065 |
| Numba (1T) | — | 25.012 | — | 0.151 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.553 | 12.638 | 0.957 | 0.506 |
| Parakeet (comprehension) | 1.573 | 13.172 | 0.833 | 0.493 |
| PyTorch (torch.compile) | 0.477 | — | 2.476 | — |
| JAX (jit) | 0.923 | — | 0.503 | — |
| Parakeet (loop, 1T) | Not run on this backend | 83.760 | — | 0.394 |
| NumPy (matmul + add.at) | — | 140.621 | — | 0.135 |
| Numba (parallel) | — | 8.888 | — | 2.966 |
| PyTorch (cdist + scatter) | — | 221.280 | — | 0.220 |
| scikit-learn (KMeans, 1 iter) | — | 60.918 | — | 0.085 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.4/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.415 | Not run on this backend | 0.621 | — |
| Parakeet (Biotite sequences to score) | 16.119 | 4.074 | 0.884 | 0.482 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.913 | — | 0.350 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.281 | — | 0.523 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.786 | — | 0.462 |
| Biopython (C PairwiseAligner) | — | 15.183 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 28.804 | — | 0.026 |
| parasail (C SIMD) | — | 12.745 | — | 0.013 |
| Numba (parallel) | — | 0.368 | — | 1.256 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.963 | Not run on this backend | 1.031 | — |
| Parakeet (list[str] to result) | 4.781 | 1.815 | 0.690 | 0.335 |
| Parakeet (pandas Arrow strings to result) | 4.658 | 1.524 | 0.407 | 0.325 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.618 | — | 0.677 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.732 | — | 0.271 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.730 | — | 0.257 |
| edlib (C++ Myers) | — | 7.192 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.909 | — | 0.005 |
| Numba (parallel) | — | 0.137 | — | 2.352 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.328 | Not run on this backend | 1.799 | — |
| PyTorch (torch.compile float32) | 0.783 | — | 3.145 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 26.991 | — | 1.982 |
| Parakeet (tiled, 1T) | Not run on this backend | 54.666 | — | 0.435 |
| Parakeet (naive loop, 1T) | Not run on this backend | 53.056 | — | 0.213 |
| RDKit (C++ BulkTanimoto) | — | 304.319 | — | 0.296 |
| Numba (parallel) | — | 1.788 | — | 0.786 |
| SciPy (cdist jaccard) | — | 7,555.493 | — | 7.771 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.883 | Not run on this backend | 4.954 | — |
| Parakeet (comprehension) | 0.980 | Not run on this backend | 5.071 | — |
| Parakeet (Biotite atoms to result) | 1.792 | Not run on this backend | 5.534 | — |
| PyTorch (batched SVD) | 1.929 | 7.064 | 0.920 | 0.031 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.943 | — | 2.754 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.892 | — | 2.562 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.039 | — | 2.022 |
| NumPy (batched SVD) | — | 26.335 | — | 0.027 |
| Biotite (batched f32) | — | 25.977 | — | 0.026 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.548 | — | 2.696 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.421 | Not run on this backend | 0.323 | — |
| PyTorch (scatter_add) | 0.924 | — | 0.038 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 28.430 | — | 0.302 |
| Parakeet (scatter, 1T) | Not run on this backend | 30.242 | — | 0.216 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.781 | — | 0.214 |
| NumPy (6× bincount) | — | 35.321 | — | 0.041 |
| Numba (1T) | — | 7.314 | — | 0.261 |
| Numba (parallel) | — | 67.610 | — | 3.060 |
| PyTorch (scatter) | — | 27.245 | — | 0.024 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.201 | 2.025 | 0.776 | 0.381 |
| Parakeet (par.parfor) | 0.191 | 0.983 | 0.432 | 0.270 |
| Parakeet (NumPy) | 0.386 | 6.285 | 1.638 | 1.210 |
| Parakeet (Biotite atoms to result) | 1.740 | Not run on this backend | 4.982 | — |
| PyTorch (torch.compile) | 0.116 | — | 2.117 | — |
| JAX (jit) | 0.349 | — | 0.512 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.080 | — | 0.465 |
| NumPy (broadcast) | — | 33.298 | — | 0.042 |
| Biotite (dihedral) | — | 42.056 | — | 0.043 |
| Numba (parallel) | — | 0.378 | — | 0.929 |
| PyTorch (vectorized) | — | 14.472 | — | 0.015 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.654 | — | 3.818 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.955 | Not run on this backend | 0.508 | — |
| Parakeet (filter_pairs) | 3.489 | Not run on this backend | 0.581 | — |
| Parakeet (Biotite atoms to result) | 5.598 | 3.190 | 0.444 | 0.309 |
| PyTorch (cdist + nonzero) | 0.915 | — | 0.049 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.282 | — | 0.810 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.647 | — | 0.278 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.392 | — | 0.269 |
| Parakeet (loop, 1T) | Not run on this backend | 18.154 | — | 0.265 |
| SciPy (cKDTree.query_pairs) | — | 5.788 | — | 0.006 |
| Biotite (CellList) | — | 7.805 | — | 0.013 |
| Numba (parallel O(N^2)) | — | 1.413 | — | 1.232 |
| SciPy (cdist full matrix) | — | 104.499 | — | 0.109 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 92.868 | 176.222 | 0.734 | 0.605 |
| Parakeet (FASTQ text pairs to result) | 172.256 | 193.137 | 1.170 | 0.565 |
| Parakeet (read comprehension) | Not run on this backend | 194.281 | — | 0.686 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 552.037 | — | 0.948 |
| Numba (parallel rolling) | — | 523.476 | — | 4.035 |
| Biotite (KmerAlphabet) | — | 5,202.902 | — | 8.277 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.890 | Not run on this backend | 1.056 | — |
| Parakeet (list[str] to result) | 7.595 | 3.698 | 0.309 | 0.193 |
| Parakeet (packed, multicore) | Not run on this backend | 0.914 | — | 0.607 |
| Parakeet (packed, 1T) | Not run on this backend | 9.322 | — | 0.510 |
| Numba (same unitig scoring, parallel) | — | 0.303 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 18.566 | Not run on this backend | 1.066 | — |
| Parakeet (list[str] to abundance) | 70.110 | 56.373 | 1.623 | 0.862 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 8.707 | — | 0.722 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 135.044 | — | 0.703 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 71.384 | — | 0.633 |
| Numba (parallel EC + EM) | — | 11.201 | — | 4.592 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 22.939 | 4.341 | 2.543 | 1.092 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.277 | — | 1.813 |
| Parakeet (1T) | Not run on this backend | 24.367 | — | 0.031 |
| Numba (parallel, 32T) | — | 12.179 | — | 12.673 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,169.374 | — | 2.183 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.287 | 1.773 | 0.903 | 0.713 |
| Parakeet (pandas, dense keys) | 1.303 | 2.068 | 0.526 | 0.952 |
| Parakeet (SeriesGroupBy .agg) | 1.297 | 2.143 | 0.352 | 0.610 |
| Parakeet (pandas, dynamic keys) | 11.182 | 19.897 | 1.077 | 1.093 |
| Parakeet (direct pd.DataFrame) | 12.168 | 19.695 | 0.703 | 1.071 |
| pandas (eager) | — | 25.465 | — | 0.037 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 25.091 | 33.091 | 1.272 | 1.385 |
| Parakeet (direct pd.DataFrame) | 26.203 | 30.195 | 1.007 | 1.367 |
| pandas (eager) | — | 45.256 | — | 0.043 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 23.041 | 22.595 | 0.730 | 1.074 |
| Parakeet (direct pd.DataFrame) | 27.763 | 24.268 | 0.604 | 0.757 |
| pandas (eager) | — | 8.034 | — | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.066 | 1.780 | 0.339 | 0.319 |
| Parakeet (direct pd.DataFrame) | 1.816 | 2.588 | 0.232 | 0.266 |
| pandas (eager) | — | 4.835 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.468 | 1.971 | 0.366 | 0.541 |
| Parakeet (direct pd.Series) | 8.660 | 2.191 | 0.243 | 0.277 |
| pandas (eager) | — | 22.654 | — | 0.041 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.081 | 5.719 | 0.682 | 0.578 |
| Parakeet (direct pd.Series) | 14.156 | 6.162 | 0.445 | 0.360 |
| pandas (eager) | — | 41.221 | — | 0.041 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.428 | 1.699 | 0.399 | 0.550 |
| Parakeet (direct pd.Series Arrow) | 1.296 | 2.287 | 0.264 | 0.293 |
| pandas (eager, object str) | — | 17.818 | — | 0.025 |
| pandas (eager, pyarrow str) | — | 18.295 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.523 | 11.548 | 0.511 | 0.619 |
| Parakeet (direct pd.Series Float64) | 13.200 | 14.500 | 0.391 | 0.379 |
| pandas (eager) | — | 26.823 | — | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.252 | 2.687 | 0.320 | 0.344 |
| Parakeet (direct pd.DataFrame) | 1.812 | 3.407 | 0.233 | 0.331 |
| pandas (eager) | — | 20.967 | — | 0.029 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.408 | 0.259 | 0.248 | 0.225 |
| Python class + NumPy (eager) | — | 1.355 | — | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.633 | 2.171 | 0.216 | 0.181 |
| Parakeet (Alphabet LUT) | 1.785 | 0.988 | 0.227 | 0.186 |
| Parakeet (loop) | 1.181 | Not run on this backend | 0.220 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.470 | — | 0.223 |
| NumPy (broadcast) | — | 5.822 | — | 0.006 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 19.148 | 1.790 | 1.479 | 1.329 |
| pandas (eager) | — | 0.401 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.021 | 0.865 | 0.289 | 0.248 |
| pandas (eager) | — | 0.956 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.524 | 1.717 | 0.326 | 0.292 |
| pandas (eager) | — | 4.251 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.977 | 1.754 | 0.362 | 0.389 |
| pandas (eager) | — | 5.697 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.428 | 0.749 |
| Parakeet (comprehension) | 0.420 | 0.375 |
| Parakeet (par.* combinators) | 0.352 | 0.380 |
| Parakeet (par.map) | 0.420 | 0.364 |
| Parakeet (for loop) | 0.367 | 0.379 |
| Numba (parallel) | 0.053 | 1.028 |
| Faiss (IndexFlatL2) | 0.064 | 0.003 |
| SciPy (cKDTree) | 8.561 | 0.010 |
| scikit-learn (brute) | 1.199 | 0.020 |
| PyKeOps | 0.087 | 6.220 |
| PyTorch (cdist) | 231.911 | 0.259 |
| NumPy | 9.335 | 0.012 |
| JAX jit (blocked GEMM) | 0.533 | 0.210 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.970 | 0.369 |
| Parakeet (par.nn helpers) | 0.967 | 0.266 |
| Parakeet (comprehension) | 0.984 | 0.315 |
| Parakeet (par.* combinators) | 0.981 | 0.251 |
| Parakeet (for loop) | 0.935 | 0.274 |
| Numba (parallel) | 0.125 | 1.867 |
| PyKeOps | 0.221 | 6.065 |
| SciPy (cdist) | 1.650 | 0.009 |
| PyTorch (cdist) | 232.498 | 0.249 |
| NumPy | 10.061 | 0.012 |
| JAX jit (blocked GEMM) | 1.504 | 0.105 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.469 | 0.004 |
| Parakeet (comprehension) | 1.361 | 0.002 |
| Parakeet (par.* combinators) | 1.158 | 0.002 |
| Parakeet (par.map) | 1.273 | 0.002 |
| Parakeet (for loop) | 1.150 | 0.002 |
| Numba (parallel) | 2.845 | 0.003 |
| Faiss (IndexFlatL2) | 1.109 | 0.008 |
| SciPy (cKDTree) | 13.794 | 0.016 |
| scikit-learn (brute) | 18.284 | 0.019 |
| PyKeOps | 2.187 | 0.006 |
| PyTorch (cdist) | 238.339 | 0.236 |
| NumPy | 265.500 | 0.273 |
| JAX jit (blocked GEMM) | 6.520 | 0.119 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.887 | 0.006 |
| Parakeet (par.nn helpers) | 3.884 | 0.005 |
| Parakeet (comprehension) | 3.700 | 0.005 |
| Parakeet (par.* combinators) | 3.619 | 0.005 |
| Parakeet (for loop) | 3.846 | 0.005 |
| Numba (parallel) | 4.088 | 0.005 |
| PyKeOps | 4.336 | 0.007 |
| SciPy (cdist) | 80.967 | 0.081 |
| PyTorch (cdist) | 253.885 | 0.331 |
| NumPy | 285.033 | 0.331 |
| JAX jit (blocked GEMM) | 11.989 | 0.116 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.791 | 0.447 |
| Parakeet (par.nn helpers) | 1.640 | 0.445 |
| Parakeet (par.* combinators) | 1.893 | 0.550 |
| PyTorch SDPA | 586.846 | 0.626 |
| NumPy | 6.656 | 0.028 |
| JAX jit (causal SDPA) | 3.555 | 0.096 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.322 | 0.309 |
| Parakeet (par.nn helpers) | 1.285 | 0.345 |
| Parakeet (par.* combinators) | 1.331 | 0.358 |
| PyTorch (cross_entropy) | 0.531 | 0.012 |
| NumPy | 4.009 | 0.005 |
| JAX jit (blocked logsumexp) | 3.770 | 0.144 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.492 | 0.317 |
| Parakeet (comprehension) | 0.459 | 0.310 |
| Parakeet (NumPy broadcast) | 0.493 | 0.297 |
| Parakeet (for loop) | 0.508 | 0.294 |
| Numba (parallel) | 0.176 | 2.671 |
| Numba (serial) | 0.295 | 0.374 |
| PyTorch (scatter_add) | 0.538 | 0.001 |
| NumPy | 0.755 | 0.001 |
| JAX jit (segment sum) | 0.890 | 0.111 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.4 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`6c5584d386e9`](https://github.com/iskandr/parakeet/commit/6c5584d386e99662441396ef91109680f0307ff5).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.4/benchmarks)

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
| Parakeet (planned) | 0.184 | 0.913 | 0.891 | 0.542 |
| Parakeet (source order) | 0.163 | 0.678 | 0.351 | 0.179 |
| JAX jit (factored) | 0.278 | 0.476 | 0.233 | 0.110 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.112 | 0.440 | 0.598 | 0.192 |
| Parakeet (source order) | 0.855 | 0.481 | 0.465 | 0.181 |
| JAX jit (factored) | 0.303 | 0.183 | 0.259 | 0.092 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.115 | 0.363 | 0.603 | 0.219 |
| Parakeet (source order) | 0.931 | 0.778 | 0.487 | 0.197 |
| JAX jit (factored) | 0.313 | 0.378 | 0.160 | 0.067 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.255 | 1.169 | 1.228 | 0.197 |
| Parakeet (separate projections) | 0.237 | 1.218 | 1.703 | 0.199 |
| JAX jit (factored) | 0.443 | 3.338 | 5.270 | 0.068 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.126 | Not run on this backend | 0.253 | — |
| Parakeet (NVRTC) | 0.126 | Not run on this backend | 0.108 | — |
| JAX jit | 0.344 | 0.579 | 0.099 | 0.018 |
| Parakeet (CPU) | Not run on this backend | 0.152 | — | 0.238 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.356 | 3.510 | 0.905 | 0.786 |
| JAX jit (sorted segment reductions) | 0.602 | 5.513 | 0.490 | 0.440 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.444 | 2.203 | 0.396 | 0.288 |
| JAX jit (rolling hyperplane JVP) | 3.331 | 7.456 | 0.243 | 0.318 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.512 | 1.676 | 0.673 | 0.670 |
| JAX jit (rolling hyperplanes) | 3.556 | 3.743 | 0.284 | 0.326 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.758 | 1.732 | 0.558 | 0.576 |
| Parakeet (Arrow input) | 4.449 | 9.923 | 0.348 | 0.224 |
| pandas Categorical | — | 0.084 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.115 | 2.295 | 0.238 | 0.177 |
| JAX jit (static dictionary) | 0.294 | 0.479 | 0.107 | 0.118 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.198 | 0.935 | 0.491 | 0.567 |
| JAX jit (packed gather) | 0.318 | 0.821 | 0.127 | 0.113 |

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
| Parakeet | 0.411 | 2.943 | 2.373 | 0.247 |
| PyTorch matmul | 0.046 | 70.925 | 0.215 | 0.076 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.409 | 2.236 | 1.533 | 0.252 |
| PyTorch matmul | 0.074 | 7.216 | 0.001 | 0.009 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.420 | 0.966 | 2.354 | 0.239 |
| PyTorch matmul | 0.034 | 77.138 | 0.172 | 0.076 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.420 | 1.117 | 1.556 | 0.248 |
| PyTorch matmul | 0.073 | 8.532 | 0.001 | 0.013 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.298 | 9.824 | 0.006 | 0.423 |
| PyTorch eager | 0.499 | 9.954 | 0.002 | 0.005 |
| torch.compile | 0.473 | 0.450 | 1.743 | 2.169 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 13.304 | 104.969 | 11.242 | 9.514 |
| PyTorch eager | 5.919 | 47.017 | 0.008 | 0.043 |
| torch.compile | 2.576 | 32.159 | 5.016 | 5.146 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.456 | 1.616 | 2.962 | 0.873 |
| PyTorch eager | 0.067 | 0.344 | 0.104 | 0.034 |
| torch.compile | 0.127 | 0.243 | 4.125 | 4.880 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.473 | 2.262 | 3.329 | 0.853 |
| xarray with CuPy | 0.592 | — | 0.292 | — |
| xarray with NumPy | — | 3.566 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.766 | 2.547 | 0.695 | 1.821 |
| xarray with CuPy | 0.797 | — | 0.149 | — |
| xarray with NumPy | — | 9.450 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.247 | 2.800 | 0.473 | 0.335 |
| CuPy sparse | 0.618 | — | 10.719 | — |
| SciPy sparse | — | 7.141 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.392 | 1.573 | 0.525 | 0.368 |
| CuPy | 1.843 | — | 7.249 | — |
| Parakeet (Arrow batch to result) | 1.795 | 1.865 | 0.004 | 0.002 |
| NumPy | — | 0.488 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 17.689 | 16.226 | 3.808 | 0.980 |
| CuPy | 0.976 | — | 1.401 | — |
| NumPy | — | 3.864 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.171 | 0.647 | 1.758 | 1.039 |
| CuPy | 0.895 | — | 2.148 | — |
| NumPy | — | 9.169 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.391 | 1.167 | 0.659 | 0.617 |
| CuPy | 0.529 | — | 1.315 | — |
| NumPy | — | 0.744 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.197 | 0.963 | 1.626 | 0.475 |
| CuPy | 0.312 | — | 0.341 | — |
| NumPy | — | 0.495 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.397 | 1.575 | 0.858 | 0.808 |
| CuPy | 0.947 | — | 0.109 | — |
| NumPy | — | 1.346 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.200 | 0.590 | 1.017 | 0.288 |
| CuPy | 0.128 | — | 0.320 | — |
| NumPy | — | 0.423 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.290 | 0.119 | 0.252 | 0.168 |
| RDKit bulk (CPU) | 0.031 | 0.027 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 10.638 | 8.963 | 0.012 | 0.009 |
| RDKit parse and bulk (CPU) | 5.830 | 5.480 | 0.006 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.4/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.204 | 0.852 | 0.664 | 0.606 |
| JAX ragged_dot | 0.378 | 6.204 | 3.742 | 0.146 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.195 | 0.493 | 0.263 | 0.222 |
| CuPy | 0.434 | — | 0.780 | — |
| NumPy | — | 1.637 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.181 | 0.316 | 0.244 | 0.181 |
| CuPy | 0.268 | — | 0.218 | — |
| NumPy | — | 0.986 | — | 0.001 |

<!-- end measurements -->
