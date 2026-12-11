# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.14 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.14) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.700 | 445.395 | 1.029 | 1.214 |
| Parakeet (comprehension) | 29.676 | 418.295 | 0.284 | 0.800 |
| Parakeet (par.* combinators) | 31.611 | 369.379 | 0.754 | 0.717 |
| Parakeet (par.map) | 29.671 | 402.757 | 0.276 | 0.761 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 41.377 | — | 0.201 | — |
| torch.compile | 19.490 | — | 5.277 | — |
| torch.compile (broadcast) | 79.904 | — | 6.830 | — |
| JAX jit | 130.885 | — | 0.311 | — |
| JAX jit (blocked GEMM) | 24.701 | 541.763 | 2.173 | 0.909 |
| Faiss (IndexFlatL2) | 18.062 | 143.975 | 0.086 | 0.148 |
| PyKeOps | 43.040 | 1,236.023 | 0.152 | 6.996 |
| Numba (parallel) | — | 1,607.507 | — | 2.623 |
| SciPy (cKDTree) | — | 3,782.330 | — | 3.849 |
| scikit-learn (brute) | — | 8,219.528 | — | 8.585 |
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
| Parakeet (NumPy style) · untiled | 7.434 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.453 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.444 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.517 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.263 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.583 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.485 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.562 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 112.702 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.895 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.411 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.791 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.628 | 1,736.733 | 1.979 | 2.156 |
| Parakeet (par.nn helpers) | 68.699 | 1,813.627 | 0.319 | 1.927 |
| Parakeet (comprehension) | 68.561 | 1,729.544 | 0.984 | 1.980 |
| Parakeet (par.* combinators) | 68.582 | 1,750.706 | 0.314 | 1.926 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 87.473 | — | 0.088 | — |
| torch.compile | 37.134 | — | 3.700 | — |
| torch.compile (broadcast) | 98.992 | — | 3.150 | — |
| JAX jit | 150.559 | — | 7.027 | — |
| JAX jit (blocked GEMM) | 49.256 | 4,532.974 | 1.312 | 4.496 |
| PyKeOps | 46.891 | 2,367.169 | 0.139 | 7.897 |
| Numba (parallel) | — | 2,613.070 | — | 3.886 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.107 | 353.010 | 2.812 | 0.996 |
| Parakeet (par.nn helpers) | 20.125 | 355.747 | 0.237 | 0.954 |
| Parakeet (par.* combinators) | 14.907 | 332.833 | 2.661 | 1.029 |
| CuPy | 126.146 | — | 4.685 | — |
| PyTorch SDPA | 14.186 | 57,669.894 | 0.062 | 512.050 |
| torch.compile | 14.179 | — | 0.109 | — |
| JAX jit | 24.146 | — | 3.035 | — |
| JAX jit (causal SDPA) | 24.098 | 2,177.741 | 0.508 | 2.136 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.364 | 6.130 | 0.418 | 0.275 |
| Parakeet (comprehension) | 13.352 | 5.855 | 0.352 | 0.359 |
| Parakeet (NumPy broadcast) | 13.370 | 5.640 | 0.283 | 0.266 |
| Parakeet (for loop) | 13.358 | 5.496 | 0.305 | 0.257 |
| CuPy | 26.378 | — | 0.886 | — |
| PyTorch (scatter_add) | 26.340 | 95.354 | 0.062 | 0.107 |
| torch.compile | 13.210 | — | 0.904 | — |
| JAX jit | 12.959 | — | 0.155 | — |
| JAX jit (segment sum) | 25.194 | 72.509 | 0.144 | 0.134 |
| Numba (parallel) | — | 19.082 | — | 1.961 |
| Numba (serial) | — | 52.682 | — | 0.354 |
| NumPy | — | 150.468 | — | 0.156 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 108.296 | Not run on this backend | 1.305 | — |
| Parakeet (BFS->DFS, CUDA) | 117.247 | Not run on this backend | 1.210 | — |
| XGBoost (CUDA hist, 1 tree) | 4.410 | — | 0.080 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 13.015 | — | 0.770 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.693 | — | 0.905 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.217 | — | 0.735 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 7.579 | — | 1.029 |
| scikit-learn (HistGB) | — | 46.827 | — | 0.070 |
| LightGBM (1 tree) | — | 3.027 | — | 0.030 |
| XGBoost (hist, 1 tree) | — | 2.171 | — | 0.013 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 67.606 | Not run on this backend | 0.069 | — |
| Parakeet (BFS->DFS, CUDA) | 73.271 | Not run on this backend | 0.075 | — |
| XGBoost (CUDA hist, 1 tree) | 4.389 | — | 0.005 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.015 | — | 0.007 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.405 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.135 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.426 | — | 0.005 |
| scikit-learn (HistGB) | — | 43.717 | — | 0.052 |
| LightGBM (1 tree) | — | 5.270 | — | 0.018 |
| XGBoost (hist, 1 tree) | — | 2.175 | — | 0.008 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.984 | 1,299.885 | 1.749 | 1.536 |
| Parakeet (par.nn helpers) | 38.022 | 1,318.824 | 0.221 | 1.417 |
| Parakeet (par.* combinators) | 37.915 | 1,323.480 | 0.549 | 1.614 |
| CuPy | 78.270 | — | 0.596 | — |
| PyTorch (cross_entropy) | 20.703 | 452.697 | 0.020 | 0.640 |
| torch.compile | 13.922 | — | 1.765 | — |
| JAX jit | 16.278 | — | 4.404 | — |
| JAX jit (blocked logsumexp) | 22.679 | 1,088.461 | 0.689 | 1.467 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 5.645 | 21.482 | 0.460 | 0.096 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 1.953 | 18.845 | 8.419 | 7.234 | 4.9e-08 | 5.9e-08 | 123 |
| Parakeet par.nn.Module FP32 | 2.093 | 17.828 | 4.722 | 6.805 | 4.4e-08 | 6.3e-08 | 100 |
| Parakeet NumPy functional TF32 | 2.042 | Not run on this backend | 9.400 | — | 7.5e-05 | — | 113 |
| Parakeet par.nn.Module TF32 | 1.891 | Not run on this backend | 6.079 | — | 7.5e-05 | — | 102 |
| torch.compile FP32 | 2.882 | 23.091 | 11.304 | 20.522 | 5.8e-08 | 5.8e-08 | — |
| torch.compile TF32 | 2.939 | — | 4.471 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 3.015 | — | 7.766 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 1.994 | 19.440 | 16.605 | 0.732 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.589 | — | 5.481 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.441 | 84.349 | 0.025 | 0.210 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.446 | 182.098 | 7.703 | 13.010 | 2e-07 | 1.9e-07 | 204 |
| Parakeet par.nn.Module FP32 | 11.261 | 168.958 | 6.034 | 11.424 | 2.1e-07 | 1.8e-07 | 185 |
| Parakeet NumPy functional TF32 | 5.340 | Not run on this backend | 8.891 | — | 7.9e-05 | — | 208 |
| Parakeet par.nn.Module TF32 | 6.491 | Not run on this backend | 6.201 | — | 7.9e-05 | — | 189 |
| torch.compile FP32 | 8.344 | 54.964 | 9.389 | 8.880 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 4.789 | — | 7.212 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 4.850 | — | 7.848 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.473 | 140.709 | 26.526 | 0.934 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 4.838 | — | 7.038 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.134 | 479.748 | 0.055 | 0.707 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 56.714 | 724.489 | 8.362 | 20.643 | 1.8e-07 | 1.4e-07 | 297 |
| Parakeet par.nn.Module FP32 | 53.004 | 691.087 | 8.046 | 20.370 | 1.8e-07 | 1.3e-07 | 270 |
| Parakeet NumPy functional TF32 | 20.930 | Not run on this backend | 8.529 | — | 8.1e-05 (4 outlier leaves) | — | 297 |
| Parakeet par.nn.Module TF32 | 19.973 | Not run on this backend | 7.826 | — | 8.2e-05 (5 outlier leaves) | — | 270 |
| torch.compile FP32 | 44.408 | 305.125 | 11.880 | 12.012 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 14.767 | — | 9.860 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.899 | — | 8.835 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.210 | 498.177 | 29.863 | 1.527 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 16.814 | — | 7.857 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.14/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 10.955 | 0.440 |
| Parakeet TF32 PTX | 5.339 | 16.458 |
| Parakeet TF32 NVRTC | 5.458 | 13.028 |
| Parakeet TF32 nvcc | 6.338 | 12.214 |
| torch.compile FP32 | 8.324 | 1.555 |
| torch.compile TF32 | 4.537 | 0.544 |
| torch.compile SDPA TF32 | 4.674 | 0.494 |
| JAX jit FP32 | 9.626 | 25.752 |
| JAX jit TF32 | 4.566 | 6.995 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.465 | 1,181.988 | 0.504 | 2.474 |
| Parakeet (2D comprehension) | 24.768 | 1,109.619 | 0.279 | 1.293 |
| PyTorch (CUDA eager) | 305.626 | — | 0.347 | — |
| PyTorch (CUDA torch.compile) | 16.521 | — | 102.047 | — |
| JAX (CUDA jit) | 24.573 | — | 4.407 | — |
| Numba (parallel) | — | 1,099.698 | — | 1.977 |
| PyTorch (shifted stencil) | — | 9,140.444 | — | 9.431 |
| JAX (jit shifted stencil) | — | 3,015.955 | — | 3.459 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.520 | 807.578 | 2.282 | 1.451 |
| Parakeet (online parfor, O(N) mem) | 855.099 | 1,508.908 | 1.265 | 1.954 |
| PyTorch (CUDA eager) | 47.235 | — | 0.252 | — |
| PyTorch (CUDA torch.compile) | 16.317 | — | 21.388 | — |
| JAX (CUDA jit) | 11.524 | — | 3.838 | — |
| SciPy (cdist + logsumexp) | — | 26,221.480 | — | 26.129 |
| Numba (parallel online) | — | 1,152.153 | — | 2.811 |
| PyTorch (cdist + logsumexp) | — | 1,773.680 | — | 1.788 |
| JAX (jit + logsumexp) | — | 440.518 | — | 0.579 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.757 | 723.596 | 0.239 | 0.883 |
| Parakeet (NumPy vectorized) | 10.395 | 723.587 | 0.505 | 1.121 |
| PyTorch (CUDA eager) | 861.231 | — | 0.862 | — |
| JAX (CUDA jit) | 34.521 | — | 0.180 | — |
| NumPy (vectorized RK4) | — | 84,205.873 | — | 90.521 |
| Numba (parallel) | — | 709.267 | — | 1.180 |
| PyTorch (vectorized RK4) | — | 7,851.537 | — | 7.388 |
| JAX (jit + fori_loop) | — | 8,304.897 | — | 8.724 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 818.000 | 235.193 | 1.406 | 0.603 |
| Parakeet (par.value_and_grad) | 67.841 | 996.190 | 0.735 | 1.258 |
| Parakeet (closed-form grad) | 67.952 | 1,000.418 | 0.611 | 1.228 |
| PyTorch (CUDA autograd) | 35.431 | — | 0.123 | — |
| JAX (CUDA jit + value_and_grad) | 30.370 | — | 0.363 | — |
| NumPy (vectorized GD) | — | 722.810 | — | 0.624 |
| Numba (parallel) | — | 219.205 | — | 1.375 |
| PyTorch (autograd GD) | — | 403.725 | — | 0.490 |
| JAX (jit + value_and_grad) | — | 2,315.119 | — | 2.599 |
| scikit-learn (L-BFGS solver) | — | 226.416 | — | 0.236 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.987 | 9.490 | 0.290 | 0.625 |
| JAX (sorted segment sum) | 6.571 | — | 0.155 | — |
| Parakeet (comprehension) | Not run on this backend | 8.632 | — | 0.244 |
| Parakeet (loop, 1T) | Not run on this backend | 8.468 | — | 0.260 |
| SciPy (scipy.sparse CSR) | — | 52.495 | — | 0.052 |
| Numba (parallel) | — | 6.188 | — | 0.943 |
| PyTorch (sparse CSR mm) | — | 10.082 | — | 0.030 |
| JAX (jit segment_sum) | — | 144.820 | — | 0.300 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.078 | 1.978 | 0.325 | 0.260 |
| JAX (batched anti-diagonals) | 3.757 | — | 0.117 | — |
| Parakeet (loop, 1T) | Not run on this backend | 51.839 | — | 0.258 |
| Numba (parallel) | — | 1.617 | — | 0.779 |
| NumPy (anti-diagonal batched) | — | 547.561 | — | 0.549 |
| PyTorch (anti-diagonal batched) | — | 121.231 | — | 0.130 |
| JAX (vmap + lax.scan) | — | 87.173 | — | 0.352 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.251 | 2.385 | 0.361 | 0.245 |
| JAX (jit + lax.scan) | 2.947 | 37.020 | 0.120 | 0.202 |
| NumPy (batched vectorized) | — | 440.156 | — | 0.452 |
| Numba (parallel) | — | 1.517 | — | 1.153 |
| PyTorch (batched vectorized) | — | 53.932 | — | 0.048 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.433 | 3.404 | 0.418 | 1.754 |
| Parakeet (par.map) | 0.421 | Not run on this backend | 0.241 | — |
| Parakeet (comprehension) | 0.396 | 3.404 | 0.225 | 0.176 |
| PyTorch (torch.compile) | 0.113 | — | 2.386 | — |
| PyTorch (eager) | 0.613 | — | 0.048 | — |
| JAX (jit) | 0.240 | — | 0.147 | — |
| Parakeet (par operators) | Not run on this backend | 3.435 | — | 0.184 |
| Parakeet (loop, 1T) | Not run on this backend | 3.611 | — | 0.175 |
| NumPy (broadcast) | — | 126.795 | — | 0.141 |
| Numba (parallel) | — | 1.830 | — | 0.833 |
| Numba (1T) | — | 83.102 | — | 0.291 |
| PyTorch (CPU) | — | 533.895 | — | 0.680 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.140 | Not run on this backend | 0.201 | — |
| Parakeet (comprehension) | 0.143 | 3.760 | 0.228 | 0.163 |
| JAX (jit) | 3.437 | — | 0.098 | — |
| Parakeet (par operators) | Not run on this backend | 3.767 | — | 0.169 |
| Parakeet (loop, 1T) | Not run on this backend | 103.003 | — | 0.238 |
| NumPy (vectorized) | — | 1,538.746 | — | 1.402 |
| Numba (parallel) | — | 7.433 | — | 0.454 |
| Numba (1T) | — | 98.081 | — | 0.263 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.327 | Not run on this backend | 0.427 | — |
| Parakeet (NumPy) | 0.328 | 0.746 | 0.413 | 0.189 |
| Parakeet (comprehension) | 0.328 | 0.765 | 0.420 | 0.201 |
| PyTorch (torch.compile) | 0.424 | — | 1.055 | — |
| JAX (jit) | 0.370 | — | 1.614 | — |
| Parakeet (par operators) | Not run on this backend | 0.765 | — | 0.198 |
| Parakeet (loop, 1T) | Not run on this backend | 17.189 | — | 0.260 |
| NumPy (broadcast) | — | 893.576 | — | 0.897 |
| Numba (parallel) | — | 1.843 | — | 0.404 |
| PyTorch (broadcast) | — | 163.997 | — | 0.172 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.410 | 3.709 | 0.333 | 0.315 |
| Parakeet (par.parfor) | 0.407 | Not run on this backend | 0.266 | — |
| Parakeet (comprehension) | 0.561 | 7.764 | 0.376 | 0.301 |
| PyTorch (torch.compile) | 0.234 | — | 3.167 | — |
| JAX (jit) | 1.704 | — | 0.068 | — |
| Parakeet (par operators) | Not run on this backend | 4.492 | — | 0.253 |
| Parakeet (loop, 1T) | Not run on this backend | 18.819 | — | 0.238 |
| NumPy (slicing) | — | 33.054 | — | 0.038 |
| Numba (parallel) | — | 1.380 | — | 0.416 |
| PyTorch (conv2d) | — | 158.763 | — | 0.178 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.199 | Not run on this backend | 0.382 | — |
| JAX (associative_scan) | 0.679 | — | 1.411 | — |
| Parakeet (parallel scan) | Not run on this backend | 3.736 | — | 0.215 |
| Parakeet (SciPy lfilter) | Not run on this backend | 4.019 | — | 0.358 |
| Parakeet (1T) | Not run on this backend | 33.308 | — | 0.183 |
| SciPy (lfilter) | — | 55.729 | — | 0.056 |
| Numba (1T) | — | 29.458 | — | 0.137 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.203 | 9.053 | 0.752 | 0.456 |
| Parakeet (comprehension) | 1.236 | 8.942 | 0.662 | 0.469 |
| PyTorch (torch.compile) | 0.407 | — | 1.754 | — |
| JAX (jit) | 0.809 | — | 0.418 | — |
| Parakeet (loop, 1T) | Not run on this backend | 73.210 | — | 0.348 |
| NumPy (matmul + add.at) | — | 146.687 | — | 0.150 |
| Numba (parallel) | — | 9.412 | — | 2.327 |
| PyTorch (cdist + scatter) | — | 130.915 | — | 0.135 |
| scikit-learn (KMeans, 1 iter) | — | 49.523 | — | 0.083 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.14/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.404 | Not run on this backend | 0.452 | — |
| Parakeet (Biotite sequences to score) | 14.970 | 2.647 | 0.618 | 0.358 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.590 | — | 0.279 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.930 | — | 0.425 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.561 | — | 0.544 |
| Biopython (C PairwiseAligner) | — | 12.734 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 21.769 | — | 0.023 |
| parasail (C SIMD) | — | 9.744 | — | 0.010 |
| Numba (parallel) | — | 0.316 | — | 1.042 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.779 | Not run on this backend | 0.721 | — |
| Parakeet (list[str] to result) | 4.005 | 1.094 | 0.555 | 0.254 |
| Parakeet (pandas Arrow strings to result) | 3.734 | 0.891 | 0.313 | 0.250 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.418 | — | 0.602 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.570 | — | 0.224 |
| Parakeet (naive DP, multicore) | Not run on this backend | 5.424 | — | 0.212 |
| edlib (C++ Myers) | — | 6.734 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 5.253 | — | 0.005 |
| Numba (parallel) | — | 0.133 | — | 1.890 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.265 | Not run on this backend | 1.452 | — |
| PyTorch (torch.compile float32) | 0.633 | — | 2.169 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 4.624 | — | 1.532 |
| Parakeet (tiled, 1T) | Not run on this backend | 25.762 | — | 0.430 |
| Parakeet (naive loop, 1T) | Not run on this backend | 22.882 | — | 0.173 |
| RDKit (C++ BulkTanimoto) | — | 290.074 | — | 0.293 |
| Numba (parallel) | — | 0.857 | — | 0.684 |
| SciPy (cdist jaccard) | — | 7,619.442 | — | 7.596 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.688 | Not run on this backend | 3.942 | — |
| Parakeet (comprehension) | 0.964 | Not run on this backend | 4.049 | — |
| Parakeet (Biotite atoms to result) | 1.503 | Not run on this backend | 3.847 | — |
| PyTorch (batched SVD) | 1.485 | 6.382 | 0.723 | 0.019 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.610 | — | 2.463 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.492 | — | 2.237 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.151 | — | 1.810 |
| NumPy (batched SVD) | — | 27.158 | — | 0.029 |
| Biotite (batched f32) | — | 22.245 | — | 0.026 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.269 | — | 2.427 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.326 | Not run on this backend | 0.244 | — |
| PyTorch (scatter_add) | 0.735 | — | 0.028 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 43.436 | — | 0.289 |
| Parakeet (scatter, 1T) | Not run on this backend | 41.042 | — | 0.202 |
| Parakeet (naive loop, 1T) | Not run on this backend | 30.253 | — | 0.193 |
| NumPy (6× bincount) | — | 49.992 | — | 0.056 |
| Numba (1T) | — | 19.599 | — | 0.238 |
| Numba (parallel) | — | 12.985 | — | 1.756 |
| PyTorch (scatter) | — | 21.857 | — | 0.018 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.143 | 1.289 | 0.562 | 0.339 |
| Parakeet (par.parfor) | 0.134 | 0.794 | 0.339 | 0.244 |
| Parakeet (NumPy) | 0.302 | 3.693 | 1.296 | 1.730 |
| Parakeet (Biotite atoms to result) | 1.435 | Not run on this backend | 4.150 | — |
| PyTorch (torch.compile) | 0.073 | — | 1.490 | — |
| JAX (jit) | 0.186 | — | 0.358 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.786 | — | 0.229 |
| NumPy (broadcast) | — | 39.307 | — | 0.041 |
| Biotite (dihedral) | — | 38.143 | — | 0.041 |
| Numba (parallel) | — | 0.388 | — | 0.814 |
| PyTorch (vectorized) | — | 6.611 | — | 0.010 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 4.421 | — | 5.773 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.129 | Not run on this backend | 0.391 | — |
| Parakeet (filter_pairs) | 2.753 | Not run on this backend | 0.462 | — |
| Parakeet (Biotite atoms to result) | 4.696 | 2.328 | 0.354 | 0.275 |
| PyTorch (cdist + nonzero) | 0.818 | — | 0.041 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.999 | — | 0.730 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.165 | — | 0.242 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.193 | — | 0.229 |
| Parakeet (loop, 1T) | Not run on this backend | 23.099 | — | 0.236 |
| SciPy (cKDTree.query_pairs) | — | 5.151 | — | 0.005 |
| Biotite (CellList) | — | 7.431 | — | 0.013 |
| Numba (parallel O(N^2)) | — | 1.825 | — | 0.965 |
| SciPy (cdist full matrix) | — | 113.714 | — | 0.111 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 79.499 | 78.297 | 0.620 | 0.468 |
| Parakeet (FASTQ text pairs to result) | 132.430 | 104.273 | 0.623 | 0.462 |
| Parakeet (read comprehension) | Not run on this backend | 82.252 | — | 0.536 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 490.195 | — | 0.827 |
| Numba (parallel rolling) | — | 550.631 | — | 3.471 |
| Biotite (KmerAlphabet) | — | 4,482.766 | — | 4.465 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 4.723 | Not run on this backend | 0.787 | — |
| Parakeet (list[str] to result) | 6.418 | 2.246 | 0.242 | 0.164 |
| Parakeet (packed, multicore) | Not run on this backend | 0.620 | — | 0.502 |
| Parakeet (packed, 1T) | Not run on this backend | 9.462 | — | 0.416 |
| Numba (same unitig scoring, parallel) | — | 0.545 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.228 | Not run on this backend | 0.825 | — |
| Parakeet (list[str] to abundance) | 47.613 | 45.033 | 1.060 | 0.717 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 5.617 | — | 0.636 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 74.113 | — | 0.596 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 70.771 | — | 0.558 |
| Numba (parallel EC + EM) | — | 11.531 | — | 4.086 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 18.240 | 2.157 | 1.936 | 0.926 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.848 | — | 1.487 |
| Parakeet (1T) | Not run on this backend | 24.534 | — | 0.027 |
| Numba (parallel, 32T) | — | 4.791 | — | 10.317 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,838.869 | — | 1.847 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.147 | 0.920 | 0.665 | 0.615 |
| Parakeet (pandas, dense keys) | 1.151 | 1.179 | 0.419 | 0.908 |
| Parakeet (SeriesGroupBy .agg) | 1.151 | 1.049 | 0.284 | 0.486 |
| Parakeet (pandas, dynamic keys) | 9.339 | 4.035 | 0.802 | 0.903 |
| Parakeet (direct pd.DataFrame) | 9.818 | 4.864 | 0.560 | 0.893 |
| pandas (eager) | — | 19.392 | — | 0.027 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 44.931 | 25.236 | 0.976 | 1.253 |
| Parakeet (direct pd.DataFrame) | 45.929 | 22.535 | 0.840 | 1.208 |
| pandas (eager) | — | 33.256 | — | 0.029 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.924 | 10.462 | 0.633 | 1.021 |
| Parakeet (direct pd.DataFrame) | 15.967 | 12.377 | 0.485 | 0.686 |
| pandas (eager) | — | 8.047 | — | 0.011 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.906 | 1.251 | 0.325 | 0.315 |
| Parakeet (direct pd.DataFrame) | 1.675 | 1.969 | 0.210 | 0.231 |
| pandas (eager) | — | 4.826 | — | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.145 | 1.903 | 0.557 | 0.747 |
| Parakeet (direct pd.Series) | 6.332 | 1.987 | 0.392 | 0.531 |
| pandas (eager) | — | 21.821 | — | 0.028 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.817 | 5.126 | 0.523 | 0.454 |
| Parakeet (direct pd.Series) | 10.965 | 4.515 | 0.359 | 0.323 |
| pandas (eager) | — | 35.631 | — | 0.027 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.962 | 0.962 | 0.312 | 0.404 |
| Parakeet (direct pd.Series Arrow) | 1.160 | 1.226 | 0.203 | 0.242 |
| pandas (eager, object str) | — | 17.214 | — | 0.021 |
| pandas (eager, pyarrow str) | — | 17.604 | — | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.569 | 5.187 | 0.402 | 0.557 |
| Parakeet (direct pd.Series Float64) | 7.185 | 5.953 | 0.309 | 0.317 |
| pandas (eager) | — | 21.609 | — | 0.024 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.086 | 1.590 | 0.250 | 0.291 |
| Parakeet (direct pd.DataFrame) | 1.476 | 1.970 | 0.183 | 0.260 |
| pandas (eager) | — | 18.025 | — | 0.026 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.071 | 0.177 | 0.194 | 0.190 |
| Python class + NumPy (eager) | — | 2.727 | — | 0.006 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.469 | 1.891 | 0.166 | 0.146 |
| Parakeet (Alphabet LUT) | 1.438 | 0.640 | 0.163 | 0.142 |
| Parakeet (loop) | 1.014 | Not run on this backend | 0.173 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.255 | — | 0.181 |
| NumPy (broadcast) | — | 7.753 | — | 0.009 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 15.861 | 1.291 | 0.969 | 1.123 |
| pandas (eager) | — | 0.330 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.904 | 0.525 | 0.227 | 0.201 |
| pandas (eager) | — | 1.232 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.347 | 1.098 | 0.256 | 0.254 |
| pandas (eager) | — | 5.256 | — | 0.009 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.973 | 1.018 | 0.285 | 0.345 |
| pandas (eager) | — | 2.966 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.348 | 0.635 |
| Parakeet (comprehension) | 0.289 | 0.320 |
| Parakeet (par.* combinators) | 0.238 | 0.325 |
| Parakeet (par.map) | 0.242 | 0.317 |
| Parakeet (for loop) | 0.309 | 0.326 |
| Numba (parallel) | 0.080 | 0.834 |
| Faiss (IndexFlatL2) | 0.045 | 0.002 |
| SciPy (cKDTree) | 4.454 | 0.006 |
| scikit-learn (brute) | 1.255 | 0.013 |
| PyKeOps | 0.100 | 5.413 |
| PyTorch (cdist) | 112.916 | 0.142 |
| NumPy | 7.288 | 0.018 |
| JAX jit (blocked GEMM) | 1.264 | 0.137 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.855 | 0.303 |
| Parakeet (par.nn helpers) | 0.884 | 0.214 |
| Parakeet (comprehension) | 0.859 | 0.243 |
| Parakeet (par.* combinators) | 0.861 | 0.213 |
| Parakeet (for loop) | 0.805 | 0.228 |
| Numba (parallel) | 0.088 | 1.245 |
| PyKeOps | 0.149 | 5.607 |
| SciPy (cdist) | 1.259 | 0.006 |
| PyTorch (cdist) | 155.916 | 0.147 |
| NumPy | 8.447 | 0.010 |
| JAX jit (blocked GEMM) | 1.078 | 0.077 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.300 | 0.004 |
| Parakeet (comprehension) | 1.162 | 0.002 |
| Parakeet (par.* combinators) | 1.325 | 0.002 |
| Parakeet (par.map) | 1.434 | 0.002 |
| Parakeet (for loop) | 1.991 | 0.002 |
| Numba (parallel) | 12.926 | 0.010 |
| Faiss (IndexFlatL2) | 9.000 | 0.016 |
| SciPy (cKDTree) | 15.616 | 0.017 |
| scikit-learn (brute) | 20.027 | 0.020 |
| PyKeOps | 6.664 | 0.012 |
| PyTorch (cdist) | 195.745 | 0.135 |
| NumPy | 418.753 | 0.494 |
| JAX jit (blocked GEMM) | 4.467 | 0.069 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.943 | 0.005 |
| Parakeet (par.nn helpers) | 3.848 | 0.005 |
| Parakeet (comprehension) | 3.971 | 0.006 |
| Parakeet (par.* combinators) | 3.639 | 0.005 |
| Parakeet (for loop) | 3.365 | 0.004 |
| Numba (parallel) | 4.738 | 0.010 |
| PyKeOps | 4.567 | 0.015 |
| SciPy (cdist) | 107.248 | 0.108 |
| PyTorch (cdist) | 137.769 | 0.187 |
| NumPy | 439.204 | 0.441 |
| JAX jit (blocked GEMM) | 10.867 | 0.109 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.114 | 0.631 |
| Parakeet (par.nn helpers) | 1.017 | 0.627 |
| Parakeet (par.* combinators) | 0.995 | 0.724 |
| PyTorch SDPA | 792.399 | 244.127 |
| NumPy | 4.940 | 0.054 |
| JAX jit (causal SDPA) | 2.010 | 0.132 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.942 | 0.282 |
| Parakeet (par.nn helpers) | 0.969 | 0.278 |
| Parakeet (par.* combinators) | 0.879 | 0.324 |
| PyTorch (cross_entropy) | 0.331 | 0.016 |
| NumPy | 2.220 | 0.012 |
| JAX jit (blocked logsumexp) | 2.386 | 0.120 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.278 | 0.270 |
| Parakeet (comprehension) | 0.328 | 0.285 |
| Parakeet (NumPy broadcast) | 0.234 | 0.273 |
| Parakeet (for loop) | 0.249 | 0.254 |
| Numba (parallel) | 0.118 | 1.835 |
| Numba (serial) | 0.275 | 0.299 |
| PyTorch (scatter_add) | 0.560 | 0.002 |
| NumPy | 0.699 | 0.001 |
| JAX jit (segment sum) | 0.635 | 0.070 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.14 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`38d756e165a9`](https://github.com/iskandr/parakeet/commit/38d756e165a9a53bd6c1b9fe42ea813ba0677c9e).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.14/benchmarks)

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
| Parakeet (planned) | 0.133 | 0.404 | 0.705 | 0.442 |
| Parakeet (source order) | 0.125 | 0.411 | 0.281 | 0.143 |
| JAX jit (factored) | 0.179 | 0.638 | 0.163 | 0.076 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.084 | 0.263 | 0.479 | 0.157 |
| Parakeet (source order) | 0.688 | 0.236 | 0.373 | 0.139 |
| JAX jit (factored) | 0.156 | 0.094 | 0.169 | 0.041 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.090 | 0.288 | 0.483 | 0.172 |
| Parakeet (source order) | 0.751 | 0.406 | 0.401 | 0.156 |
| JAX jit (factored) | 0.141 | 0.310 | 0.107 | 0.050 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.186 | 0.501 | 0.973 | 0.153 |
| Parakeet (separate projections) | 0.185 | 0.503 | 1.351 | 0.150 |
| JAX jit (factored) | 0.269 | 1.782 | 3.636 | 0.046 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.093 | Not run on this backend | 0.191 | — |
| Parakeet (NVRTC) | 0.095 | Not run on this backend | 0.081 | — |
| JAX jit | 0.161 | 0.521 | 0.079 | 0.013 |
| Parakeet (CPU) | Not run on this backend | 0.261 | — | 0.277 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.257 | 1.947 | 0.725 | 0.655 |
| JAX jit (sorted segment reductions) | 0.436 | 4.988 | 0.294 | 0.246 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.958 | 1.203 | 0.319 | 0.301 |
| JAX jit (rolling hyperplane JVP) | 2.513 | 4.247 | 0.125 | 0.199 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.215 | 1.165 | 0.513 | 0.637 |
| JAX jit (rolling hyperplanes) | 2.750 | 1.613 | 0.163 | 0.185 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.736 | 0.759 | 0.422 | 0.472 |
| Parakeet (Arrow input) | 4.564 | 5.987 | 0.255 | 0.179 |
| pandas Categorical | — | 0.062 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.083 | 0.685 | 0.186 | 0.139 |
| JAX jit (static dictionary) | 0.117 | 0.155 | 0.067 | 0.080 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.134 | 0.410 | 0.376 | 0.437 |
| JAX jit (packed gather) | 0.168 | 0.446 | 0.086 | 0.085 |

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
| Parakeet | 0.330 | 0.881 | 2.001 | 0.252 |
| PyTorch matmul | 0.029 | 40.563 | 0.157 | 0.040 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.311 | 0.598 | 1.357 | 0.251 |
| PyTorch matmul | 0.047 | 9.496 | 0.001 | 0.010 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.324 | 0.871 | 1.884 | 0.224 |
| PyTorch matmul | 0.023 | 5.760 | 0.122 | 0.019 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.336 | 0.400 | 1.234 | 0.204 |
| PyTorch matmul | 0.046 | 0.243 | 0.000 | 0.002 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.289 | 1.910 | 0.004 | 0.350 |
| PyTorch eager | 0.325 | 4.975 | 0.001 | 0.003 |
| torch.compile | 0.330 | 0.413 | 1.194 | 1.814 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 6.779 | 82.739 | 7.290 | 8.050 |
| PyTorch eager | 4.380 | 24.838 | 0.005 | 0.129 |
| torch.compile | 1.870 | 13.595 | 3.707 | 3.743 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.370 | 1.786 | 2.228 | 0.765 |
| PyTorch eager | 0.049 | 23.885 | 0.078 | 0.044 |
| torch.compile | 0.086 | 0.141 | 2.924 | 3.937 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.385 | 1.118 | 2.705 | 0.713 |
| xarray with CuPy | 0.484 | — | 0.228 | — |
| xarray with NumPy | — | 5.556 | — | 0.012 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.881 | 1.259 | 0.556 | 1.595 |
| xarray with CuPy | 0.707 | — | 0.116 | — |
| xarray with NumPy | — | 7.748 | — | 0.012 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.194 | 1.514 | 0.382 | 0.279 |
| CuPy sparse | 0.458 | — | 8.183 | — |
| SciPy sparse | — | 6.018 | — | 0.008 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.298 | 1.029 | 0.426 | 0.312 |
| CuPy | 1.387 | — | 5.590 | — |
| Parakeet (Arrow batch to result) | 1.531 | 1.682 | 0.003 | 0.002 |
| NumPy | — | 0.587 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 10.512 | 7.351 | 3.048 | 0.871 |
| CuPy | 0.754 | — | 1.020 | — |
| NumPy | — | 3.458 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.498 | 0.462 | 1.383 | 0.947 |
| CuPy | 0.679 | — | 1.624 | — |
| NumPy | — | 5.527 | — | 0.005 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.319 | 0.682 | 0.522 | 0.564 |
| CuPy | 0.377 | — | 1.006 | — |
| NumPy | — | 0.635 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.149 | 0.516 | 1.129 | 0.457 |
| CuPy | 0.227 | — | 0.268 | — |
| NumPy | — | 0.492 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.314 | 1.215 | 0.700 | 0.748 |
| CuPy | 0.650 | — | 0.086 | — |
| NumPy | — | 1.254 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.146 | 0.263 | 0.815 | 0.232 |
| CuPy | 0.095 | — | 0.239 | — |
| NumPy | — | 0.419 | — | 0.000 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.234 | 0.163 | 0.192 | 0.150 |
| RDKit bulk (CPU) | 0.024 | 0.031 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.237 | 7.508 | 0.009 | 0.008 |
| RDKit parse and bulk (CPU) | 4.930 | 4.609 | 0.005 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.14/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.159 | 0.507 | 0.509 | 0.525 |
| JAX ragged_dot | 0.240 | 3.553 | 2.525 | 0.103 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.141 | 0.308 | 0.209 | 0.192 |
| CuPy | 0.314 | — | 0.579 | — |
| NumPy | — | 1.437 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.130 | 0.218 | 0.189 | 0.152 |
| CuPy | 0.188 | — | 0.170 | — |
| NumPy | — | 0.692 | — | 0.001 |

<!-- end measurements -->
