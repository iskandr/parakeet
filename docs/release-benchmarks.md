# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.39 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.53.39) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.424 | 433.228 | 1.879 | 1.028 |
| Parakeet (comprehension) | 31.352 | 430.978 | 0.377 | 0.722 |
| Parakeet (par.* combinators) | 31.351 | 431.245 | 1.258 | 0.735 |
| Parakeet (par.map) | 31.358 | 434.095 | 0.576 | 0.728 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.460 | — | 0.206 | — |
| torch.compile | 18.901 | — | 8.896 | — |
| torch.compile (broadcast) | 75.339 | — | 6.869 | — |
| JAX jit | 130.382 | — | 0.488 | — |
| JAX jit (blocked GEMM) | 26.233 | 507.200 | 2.704 | 0.591 |
| Faiss (IndexFlatL2) | 18.179 | 200.337 | 0.087 | 0.345 |
| PyKeOps | 43.065 | 1,309.011 | 0.186 | 5.142 |
| Numba (parallel) | — | 1,905.076 | — | 3.105 |
| SciPy (cKDTree) | — | 3,836.309 | — | 3.962 |
| scikit-learn (brute) | — | 4,718.009 | — | 4.672 |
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
| Parakeet (NumPy style) · untiled | 7.937 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.654 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.977 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.729 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.503 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.810 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.542 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.860 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.314 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.124 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.870 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.975 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 66.622 | 844.994 | 2.775 | 1.759 |
| Parakeet (par.nn helpers) | 66.611 | 844.944 | 0.611 | 1.476 |
| Parakeet (comprehension) | 66.567 | 843.699 | 1.572 | 1.574 |
| Parakeet (par.* combinators) | 66.597 | 835.134 | 0.695 | 1.537 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 104.115 | — | 0.112 | — |
| torch.compile | 40.450 | — | 4.753 | — |
| torch.compile (broadcast) | 97.075 | — | 3.999 | — |
| JAX jit | 155.401 | — | 9.961 | — |
| JAX jit (blocked GEMM) | 55.785 | 2,647.280 | 2.357 | 2.631 |
| PyKeOps | 46.939 | 2,524.605 | 0.162 | 6.318 |
| Numba (parallel) | — | 2,829.015 | — | 3.966 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 17.332 | 401.693 | 4.779 | 1.024 |
| Parakeet (par.nn helpers) | 17.267 | 403.815 | 0.483 | 1.025 |
| Parakeet (par.* combinators) | 17.072 | 398.483 | 4.838 | 1.161 |
| CuPy | 129.187 | — | 5.793 | — |
| PyTorch SDPA | 12.676 | 28,077.804 | 0.022 | 31.814 |
| torch.compile | 12.752 | — | 0.141 | — |
| JAX jit | 26.625 | — | 4.593 | — |
| JAX jit (causal SDPA) | 26.568 | 2,978.356 | 0.704 | 2.595 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.508 | 7.709 | 0.551 | 0.259 |
| Parakeet (comprehension) | 13.456 | 7.031 | 0.373 | 0.245 |
| Parakeet (NumPy broadcast) | 13.532 | 7.022 | 0.341 | 0.254 |
| Parakeet (for loop) | 13.468 | 7.102 | 0.380 | 0.247 |
| CuPy | 26.447 | — | 1.076 | — |
| PyTorch (scatter_add) | 26.442 | 87.938 | 0.081 | 0.088 |
| torch.compile | 13.315 | — | 0.900 | — |
| JAX jit | 16.999 | — | 0.206 | — |
| JAX jit (segment sum) | 16.751 | 95.495 | 0.172 | 0.146 |
| Numba (parallel) | — | 23.000 | — | 1.341 |
| Numba (serial) | — | 53.480 | — | 0.560 |
| NumPy | — | 146.943 | — | 0.147 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 108.409 | Not run on this backend | 1.859 | — |
| Parakeet (BFS->DFS, CUDA) | 109.279 | Not run on this backend | 1.837 | — |
| XGBoost (CUDA hist, 1 tree) | 7.212 | — | 0.069 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 13.103 | — | 0.732 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.663 | — | 0.928 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.287 | — | 0.821 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 7.591 | — | 1.127 |
| scikit-learn (HistGB) | — | 164.778 | — | 0.196 |
| LightGBM (1 tree) | — | 3.659 | — | 0.697 |
| XGBoost (hist, 1 tree) | — | 2.152 | — | 0.347 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 64.655 | Not run on this backend | 0.067 | — |
| Parakeet (BFS->DFS, CUDA) | 64.626 | Not run on this backend | 0.066 | — |
| XGBoost (CUDA hist, 1 tree) | 6.858 | — | 0.008 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.322 | — | 0.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.510 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.309 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.477 | — | 0.004 |
| scikit-learn (HistGB) | — | 160.871 | — | 0.165 |
| LightGBM (1 tree) | — | 4.868 | — | 0.018 |
| XGBoost (hist, 1 tree) | — | 2.013 | — | 0.013 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.848 | 738.760 | 2.977 | 1.137 |
| Parakeet (par.nn helpers) | 38.922 | 736.828 | 0.279 | 1.134 |
| Parakeet (par.* combinators) | 39.048 | 738.412 | 0.735 | 1.250 |
| CuPy | 76.745 | — | 0.733 | — |
| PyTorch (cross_entropy) | 21.893 | 795.402 | 0.025 | 0.874 |
| torch.compile | 12.783 | — | 2.173 | — |
| JAX jit | 17.211 | — | 5.909 | — |
| JAX jit (blocked logsumexp) | 25.698 | 968.476 | 2.394 | 1.036 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.468 | 14.433 | 0.464 | 0.107 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.157 | 20.955 | 9.483 | 6.845 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.478 | 21.809 | 6.669 | 7.080 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.235 | Not run on this backend | 11.278 | — | 7.7e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.310 | Not run on this backend | 7.530 | — | 7.6e-05 | — | 110 |
| torch.compile FP32 | 4.098 | 10.356 | 15.876 | 18.578 | 4.8e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.380 | — | 5.405 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 4.349 | — | 9.805 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.277 | 17.871 | 59.086 | 0.572 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.814 | — | 19.627 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 19.665 | 68.577 | 0.035 | 0.102 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 10.986 | 104.849 | 9.878 | 10.428 | 1.5e-07 | 1.8e-07 | 175 |
| Parakeet par.nn.Module FP32 | 12.833 | 109.786 | 7.601 | 10.717 | 1.6e-07 | 1.8e-07 | 183 |
| Parakeet NumPy functional TF32 | 5.835 | Not run on this backend | 7.620 | — | 7.8e-05 | — | 180 |
| Parakeet par.nn.Module TF32 | 6.169 | Not run on this backend | 5.749 | — | 7.8e-05 | — | 188 |
| torch.compile FP32 | 8.676 | 49.768 | 12.513 | 8.289 | 1.7e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.009 | — | 9.739 | — | 7.6e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.165 | — | 8.793 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.274 | 139.020 | 83.115 | 1.197 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.805 | — | 25.989 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 55.129 | 397.547 | 0.070 | 0.626 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 49.202 | 416.527 | 9.080 | 13.845 | 1.8e-07 | 1.4e-07 | 237 |
| Parakeet par.nn.Module FP32 | 50.373 | 416.406 | 9.642 | 15.357 | 1.8e-07 | 1.4e-07 | 249 |
| Parakeet NumPy functional TF32 | 16.181 | Not run on this backend | 5.645 | — | 8.2e-05 (4 outlier leaves) | — | 240 |
| Parakeet par.nn.Module TF32 | 16.638 | Not run on this backend | 5.562 | — | 8.2e-05 (6 outlier leaves) | — | 253 |
| torch.compile FP32 | 46.004 | 237.994 | 15.694 | 11.333 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 16.102 | — | 14.934 | — | 8.1e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.674 | — | 11.962 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.820 | 567.958 | 81.239 | 1.491 | 2.2e-07 | 1.6e-07 | — |
| JAX jit TF32 | 21.293 | — | 27.858 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.39/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 16.088 | 0.493 |
| Parakeet TF32 PTX | 5.496 | 21.673 |
| Parakeet TF32 NVRTC | 5.648 | 14.365 |
| Parakeet TF32 nvcc | 5.880 | 20.586 |
| torch.compile FP32 | 8.834 | 14.975 |
| torch.compile TF32 | 7.495 | 10.045 |
| torch.compile SDPA TF32 | 7.816 | 9.412 |
| JAX jit FP32 | 12.090 | 84.327 |
| JAX jit TF32 | 6.096 | 26.360 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 19.799 | 1,553.299 | 0.683 | 2.352 |
| Parakeet (2D comprehension) | 15.924 | 1,484.279 | 0.443 | 1.710 |
| PyTorch (CUDA eager) | 377.217 | — | 0.425 | — |
| PyTorch (CUDA torch.compile) | 17.699 | — | 204.185 | — |
| JAX (CUDA jit) | 45.039 | — | 8.500 | — |
| Numba (parallel) | — | 1,252.519 | — | 2.108 |
| PyTorch (shifted stencil) | — | 16,621.839 | — | 16.048 |
| JAX (jit shifted stencil) | — | 4,000.752 | — | 3.778 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.266 | 491.929 | 2.795 | 1.388 |
| Parakeet (online parfor, O(N) mem) | 849.424 | 768.210 | 1.440 | 1.585 |
| PyTorch (CUDA eager) | 54.663 | — | 0.310 | — |
| PyTorch (CUDA torch.compile) | 17.391 | — | 26.988 | — |
| JAX (CUDA jit) | 14.402 | — | 5.267 | — |
| SciPy (cdist + logsumexp) | — | 25,992.417 | — | 26.004 |
| Numba (parallel online) | — | 1,211.531 | — | 2.523 |
| PyTorch (cdist + logsumexp) | — | 2,092.790 | — | 2.125 |
| JAX (jit + logsumexp) | — | 362.186 | — | 0.433 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.812 | 125.938 | 0.304 | 0.304 |
| Parakeet (NumPy vectorized) | 9.967 | 130.784 | 1.033 | 0.426 |
| PyTorch (CUDA eager) | 1,029.336 | — | 1.030 | — |
| JAX (CUDA jit) | 41.289 | — | 0.210 | — |
| NumPy (vectorized RK4) | — | 75,606.312 | — | 76.124 |
| Numba (parallel) | — | 736.591 | — | 1.194 |
| PyTorch (vectorized RK4) | — | 7,858.277 | — | 7.725 |
| JAX (jit + fori_loop) | — | 9,153.596 | — | 8.844 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 804.017 | 229.302 | 1.668 | 0.567 |
| Parakeet (par.value_and_grad) | 81.125 | 226.610 | 0.807 | 0.688 |
| Parakeet (closed-form grad) | 81.744 | 216.640 | 0.630 | 0.628 |
| PyTorch (CUDA autograd) | 42.141 | — | 0.110 | — |
| JAX (CUDA jit + value_and_grad) | 37.642 | — | 0.478 | — |
| NumPy (vectorized GD) | — | 609.737 | — | 0.617 |
| Numba (parallel) | — | 223.078 | — | 1.248 |
| PyTorch (autograd GD) | — | 417.206 | — | 0.418 |
| JAX (jit + value_and_grad) | — | 1,960.457 | — | 2.065 |
| scikit-learn (L-BFGS solver) | — | 246.997 | — | 0.248 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.418 | 9.118 | 0.373 | 0.462 |
| JAX (sorted segment sum) | 6.634 | — | 0.210 | — |
| Parakeet (comprehension) | Not run on this backend | 9.743 | — | 0.221 |
| Parakeet (loop, 1T) | Not run on this backend | 9.857 | — | 0.233 |
| SciPy (scipy.sparse CSR) | — | 56.801 | — | 0.064 |
| Numba (parallel) | — | 8.623 | — | 1.654 |
| PyTorch (sparse CSR mm) | — | 11.797 | — | 0.018 |
| JAX (jit segment_sum) | — | 146.538 | — | 0.242 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.709 | 1.882 | 0.602 | 0.178 |
| JAX (batched anti-diagonals) | 5.160 | — | 0.167 | — |
| Parakeet (loop, 1T) | Not run on this backend | 54.062 | — | 0.230 |
| Numba (parallel) | — | 1.749 | — | 0.706 |
| NumPy (anti-diagonal batched) | — | 587.830 | — | 0.579 |
| PyTorch (anti-diagonal batched) | — | 119.716 | — | 0.120 |
| JAX (vmap + lax.scan) | — | 94.708 | — | 0.344 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.183 | 0.599 | 0.766 | 0.246 |
| JAX (jit + lax.scan) | 3.728 | 40.911 | 0.162 | 0.186 |
| NumPy (batched vectorized) | — | 473.833 | — | 0.491 |
| Numba (parallel) | — | 1.709 | — | 1.037 |
| PyTorch (batched vectorized) | — | 44.393 | — | 0.043 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.192 | 6.365 | 0.479 | 2.011 |
| Parakeet (par.map) | 0.185 | Not run on this backend | 0.271 | — |
| Parakeet (comprehension) | 0.182 | 6.311 | 0.265 | 0.132 |
| PyTorch (torch.compile) | 0.191 | — | 4.048 | — |
| PyTorch (eager) | 0.762 | — | 0.052 | — |
| JAX (jit) | 0.271 | — | 0.199 | — |
| Parakeet (par operators) | Not run on this backend | 3.297 | — | 0.131 |
| Parakeet (loop, 1T) | Not run on this backend | 3.363 | — | 0.132 |
| NumPy (broadcast) | — | 119.922 | — | 0.139 |
| Numba (parallel) | — | 6.878 | — | 1.596 |
| Numba (1T) | — | 85.631 | — | 0.296 |
| PyTorch (CPU) | — | 353.431 | — | 0.390 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.186 | Not run on this backend | 0.237 | — |
| Parakeet (comprehension) | 0.183 | 3.612 | 0.276 | 0.126 |
| JAX (jit) | 4.425 | — | 0.103 | — |
| Parakeet (par operators) | Not run on this backend | 3.633 | — | 0.127 |
| Parakeet (loop, 1T) | Not run on this backend | 105.981 | — | 0.203 |
| NumPy (vectorized) | — | 1,254.491 | — | 1.258 |
| Numba (parallel) | — | 7.556 | — | 0.474 |
| Numba (1T) | — | 101.400 | — | 0.268 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.274 | Not run on this backend | 0.502 | — |
| Parakeet (NumPy) | 0.273 | 0.799 | 0.442 | 0.158 |
| Parakeet (comprehension) | 0.273 | 0.775 | 0.554 | 0.228 |
| PyTorch (torch.compile) | 0.580 | — | 1.163 | — |
| JAX (jit) | 0.456 | — | 2.083 | — |
| Parakeet (par operators) | Not run on this backend | 0.410 | — | 0.425 |
| Parakeet (loop, 1T) | Not run on this backend | 21.104 | — | 0.339 |
| NumPy (broadcast) | — | 841.897 | — | 0.842 |
| Numba (parallel) | — | 1.986 | — | 0.415 |
| PyTorch (broadcast) | — | 163.642 | — | 0.151 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.412 | 3.524 | 0.398 | 0.229 |
| Parakeet (par.parfor) | 0.381 | Not run on this backend | 0.351 | — |
| Parakeet (comprehension) | 0.386 | 3.538 | 0.365 | 0.460 |
| PyTorch (torch.compile) | 0.387 | — | 3.712 | — |
| JAX (jit) | 2.167 | — | 0.084 | — |
| Parakeet (par operators) | Not run on this backend | 3.510 | — | 0.260 |
| Parakeet (loop, 1T) | Not run on this backend | 6.244 | — | 0.386 |
| NumPy (slicing) | — | 34.277 | — | 0.036 |
| Numba (parallel) | — | 1.517 | — | 0.573 |
| PyTorch (conv2d) | — | 183.968 | — | 0.184 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.662 | Not run on this backend | 0.357 | — |
| JAX (associative_scan) | 1.123 | — | 1.021 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.508 | — | 0.437 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.621 | — | 0.422 |
| Parakeet (1T) | Not run on this backend | 28.115 | — | 0.322 |
| SciPy (lfilter) | — | 111.022 | — | 0.112 |
| Numba (1T) | — | 37.297 | — | 0.151 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.605 | 11.896 | 1.106 | 0.457 |
| Parakeet (comprehension) | 1.643 | 12.128 | 0.902 | 0.462 |
| PyTorch (torch.compile) | 0.794 | — | 2.039 | — |
| JAX (jit) | 0.910 | — | 0.439 | — |
| Parakeet (loop, 1T) | Not run on this backend | 78.078 | — | 0.327 |
| NumPy (matmul + add.at) | — | 133.410 | — | 0.135 |
| Numba (parallel) | — | 10.304 | — | 2.284 |
| PyTorch (cdist + scatter) | — | 135.692 | — | 0.092 |
| scikit-learn (KMeans, 1 iter) | — | 30.200 | — | 0.063 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.39/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.661 | Not run on this backend | 0.535 | — |
| Parakeet (Biotite sequences to score) | 11.826 | 2.356 | 0.729 | 0.378 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.462 | — | 0.271 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.953 | — | 0.711 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.162 | — | 0.569 |
| Biopython (C PairwiseAligner) | — | 13.265 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.347 | — | 0.023 |
| parasail (C SIMD) | — | 9.656 | — | 0.010 |
| Numba (parallel) | — | 0.333 | — | 1.147 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.579 | Not run on this backend | 0.680 | — |
| Parakeet (list[str] to result) | 2.226 | 0.739 | 0.652 | 0.227 |
| Parakeet (pandas Arrow strings to result) | 2.212 | 0.696 | 0.378 | 0.221 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.305 | — | 0.445 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.691 | — | 0.172 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.051 | — | 0.165 |
| edlib (C++ Myers) | — | 6.241 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.785 | — | 0.005 |
| Numba (parallel) | — | 0.140 | — | 1.771 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.207 | Not run on this backend | 1.101 | — |
| PyTorch (torch.compile float32) | 0.875 | — | 3.141 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.353 | — | 0.906 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.849 | — | 0.314 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.479 | — | 0.173 |
| RDKit (C++ BulkTanimoto) | — | 285.954 | — | 0.283 |
| Numba (parallel) | — | 1.380 | — | 0.683 |
| SciPy (cdist jaccard) | — | 7,767.219 | — | 7.773 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.585 | Not run on this backend | 5.486 | — |
| Parakeet (comprehension) | 0.650 | Not run on this backend | 5.298 | — |
| Parakeet (Biotite atoms to result) | 2.298 | Not run on this backend | 5.263 | — |
| PyTorch (batched SVD) | 2.122 | 6.645 | 0.918 | 0.011 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.470 | — | 2.660 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.468 | — | 2.382 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.831 | — | 1.629 |
| NumPy (batched SVD) | — | 24.684 | — | 0.028 |
| Biotite (batched f32) | — | 22.512 | — | 0.025 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.200 | — | 2.464 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.438 | Not run on this backend | 0.306 | — |
| PyTorch (scatter_add) | 0.985 | — | 0.031 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 4.361 | — | 0.212 |
| Parakeet (scatter, 1T) | Not run on this backend | 38.716 | — | 0.346 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.477 | — | 0.158 |
| NumPy (6× bincount) | — | 48.762 | — | 0.052 |
| Numba (1T) | — | 19.664 | — | 0.224 |
| Numba (parallel) | — | 12.533 | — | 1.743 |
| PyTorch (scatter) | — | 19.558 | — | 0.018 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.136 | 1.074 | 0.529 | 0.269 |
| Parakeet (par.parfor) | 0.132 | 0.794 | 0.736 | 0.213 |
| Parakeet (NumPy) | 0.314 | 1.651 | 1.690 | 0.844 |
| Parakeet (Biotite atoms to result) | 2.704 | Not run on this backend | 2.302 | — |
| PyTorch (torch.compile) | 0.150 | — | 2.017 | — |
| JAX (jit) | 0.194 | — | 0.432 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.167 | — | 0.207 |
| NumPy (broadcast) | — | 36.492 | — | 0.045 |
| Biotite (dihedral) | — | 37.471 | — | 0.039 |
| Numba (parallel) | — | 0.357 | — | 1.037 |
| PyTorch (vectorized) | — | 7.322 | — | 0.009 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 2.163 | — | 1.169 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.938 | Not run on this backend | 0.583 | — |
| Parakeet (filter_pairs) | 1.908 | Not run on this backend | 0.622 | — |
| Parakeet (Biotite atoms to result) | 4.174 | 2.193 | 0.513 | 0.265 |
| PyTorch (cdist + nonzero) | 1.066 | — | 0.045 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.750 | — | 0.762 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.029 | — | 0.224 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.877 | — | 0.206 |
| Parakeet (loop, 1T) | Not run on this backend | 18.476 | — | 0.204 |
| SciPy (cKDTree.query_pairs) | — | 5.356 | — | 0.006 |
| Biotite (CellList) | — | 6.528 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 4.170 | — | 0.950 |
| SciPy (cdist full matrix) | — | 104.533 | — | 0.107 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 166.996 | 71.684 | 0.974 | 0.455 |
| Parakeet (FASTQ text pairs to result) | 204.157 | 81.270 | 0.916 | 0.432 |
| Parakeet (read comprehension) | Not run on this backend | 75.967 | — | 0.538 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 426.660 | — | 0.814 |
| Numba (parallel rolling) | — | 588.847 | — | 3.372 |
| Biotite (KmerAlphabet) | — | 4,067.614 | — | 4.181 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.436 | Not run on this backend | 1.060 | — |
| Parakeet (list[str] to result) | 8.331 | 1.687 | 0.306 | 0.135 |
| Parakeet (packed, multicore) | Not run on this backend | 0.549 | — | 0.472 |
| Parakeet (packed, 1T) | Not run on this backend | 10.154 | — | 0.395 |
| Numba (same unitig scoring, parallel) | — | 0.579 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.553 | Not run on this backend | 1.082 | — |
| Parakeet (list[str] to abundance) | 30.073 | 18.035 | 1.085 | 0.670 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 6.749 | — | 0.633 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 117.005 | — | 0.638 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 79.335 | — | 0.567 |
| Numba (parallel EC + EM) | — | 9.750 | — | 3.708 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.080 | 1.739 | 2.756 | 1.117 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.743 | — | 1.432 |
| Parakeet (1T) | Not run on this backend | 21.815 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.974 | — | 9.906 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,888.183 | — | 1.892 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.693 | 1.183 | 1.420 | 0.582 |
| Parakeet (pandas, dense keys) | 2.759 | 1.378 | 0.742 | 0.740 |
| Parakeet (SeriesGroupBy .agg) | 2.734 | 1.338 | 0.559 | 0.382 |
| Parakeet (pandas, dynamic keys) | 4.497 | 2.154 | 1.350 | 0.671 |
| Parakeet (direct pd.DataFrame) | 5.052 | 2.666 | 0.975 | 0.561 |
| pandas (eager) | — | 15.713 | — | 0.023 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.125 | 2.659 | 1.809 | 0.937 |
| Parakeet (direct pd.DataFrame) | 6.982 | 3.344 | 1.361 | 0.944 |
| pandas (eager) | — | 29.680 | — | 0.031 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.632 | 1.612 | 1.183 | 0.598 |
| Parakeet (direct pd.DataFrame) | 10.278 | 3.071 | 1.102 | 0.591 |
| pandas (eager) | — | 8.410 | — | 0.014 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.581 | 1.255 | 0.513 | 0.167 |
| Parakeet (direct pd.DataFrame) | 3.540 | 2.016 | 0.407 | 0.167 |
| pandas (eager) | — | 4.973 | — | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.517 | 1.833 | 1.167 | 0.455 |
| Parakeet (direct pd.Series) | 4.862 | 1.991 | 0.714 | 0.449 |
| pandas (eager) | — | 22.453 | — | 0.031 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.243 | 4.464 | 1.084 | 0.266 |
| Parakeet (direct pd.Series) | 8.386 | 4.518 | 0.582 | 0.273 |
| pandas (eager) | — | 34.899 | — | 0.037 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.630 | 0.734 | 0.507 | 0.199 |
| Parakeet (direct pd.Series Arrow) | 2.930 | 0.933 | 0.246 | 0.201 |
| pandas (eager, object str) | — | 18.114 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.646 | — | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.989 | 4.817 | 0.537 | 0.304 |
| Parakeet (direct pd.Series Float64) | 10.606 | 5.810 | 0.391 | 0.473 |
| pandas (eager) | — | 22.926 | — | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.276 | 1.172 | 0.336 | 0.210 |
| Parakeet (direct pd.DataFrame) | 3.125 | 1.566 | 0.234 | 0.209 |
| pandas (eager) | — | 19.218 | — | 0.025 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.692 | 0.216 | 0.228 | 0.135 |
| Python class + NumPy (eager) | — | 2.993 | — | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.098 | 1.986 | 0.198 | 0.110 |
| Parakeet (Alphabet LUT) | 3.168 | 0.772 | 0.193 | 0.110 |
| Parakeet (loop) | 2.590 | Not run on this backend | 0.198 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.248 | — | 0.148 |
| NumPy (broadcast) | — | 7.319 | — | 0.008 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.897 | 0.283 | 1.585 | 0.890 |
| pandas (eager) | — | 0.359 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.951 | 0.496 | 0.267 | 0.155 |
| pandas (eager) | — | 1.321 | — | 0.003 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.157 | 1.020 | 0.323 | 0.155 |
| pandas (eager) | — | 6.038 | — | 0.010 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.442 | 0.672 | 0.532 | 0.380 |
| pandas (eager) | — | 3.134 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.218 | 0.520 |
| Parakeet (comprehension) | 0.194 | 0.307 |
| Parakeet (par.* combinators) | 0.193 | 0.305 |
| Parakeet (par.map) | 0.189 | 0.304 |
| Parakeet (for loop) | 0.190 | 0.312 |
| Numba (parallel) | 0.088 | 0.879 |
| Faiss (IndexFlatL2) | 0.049 | 0.001 |
| SciPy (cKDTree) | 2.267 | 0.003 |
| scikit-learn (brute) | 3.435 | 0.010 |
| PyKeOps | 0.065 | 3.808 |
| PyTorch (cdist) | 68.604 | 0.076 |
| NumPy | 7.257 | 0.009 |
| JAX jit (blocked GEMM) | 1.320 | 0.102 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.088 | 0.820 |
| Parakeet (par.nn helpers) | 1.020 | 0.628 |
| Parakeet (comprehension) | 1.022 | 0.730 |
| Parakeet (par.* combinators) | 1.062 | 0.700 |
| Parakeet (for loop) | 0.592 | 0.207 |
| Numba (parallel) | 6.001 | 1.131 |
| PyKeOps | 0.164 | 3.826 |
| SciPy (cdist) | 1.345 | 0.004 |
| PyTorch (cdist) | 77.992 | 0.096 |
| NumPy | 7.761 | 0.008 |
| JAX jit (blocked GEMM) | 0.549 | 0.054 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.997 | 0.033 |
| Parakeet (comprehension) | 1.020 | 0.002 |
| Parakeet (par.* combinators) | 0.894 | 0.002 |
| Parakeet (par.map) | 0.896 | 0.001 |
| Parakeet (for loop) | 0.891 | 0.001 |
| Numba (parallel) | 3.455 | 0.007 |
| Faiss (IndexFlatL2) | 0.634 | 0.007 |
| SciPy (cKDTree) | 9.064 | 0.012 |
| scikit-learn (brute) | 106.063 | 0.097 |
| PyKeOps | 7.001 | 0.006 |
| PyTorch (cdist) | 85.235 | 0.090 |
| NumPy | 299.975 | 0.298 |
| JAX jit (blocked GEMM) | 3.303 | 0.066 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.213 | 0.004 |
| Parakeet (par.nn helpers) | 3.262 | 0.004 |
| Parakeet (comprehension) | 3.249 | 0.004 |
| Parakeet (par.* combinators) | 3.274 | 0.004 |
| Parakeet (for loop) | 3.407 | 0.005 |
| Numba (parallel) | 12.055 | 0.010 |
| PyKeOps | 4.580 | 0.011 |
| SciPy (cdist) | 76.161 | 0.076 |
| PyTorch (cdist) | 109.120 | 0.156 |
| NumPy | 321.162 | 0.316 |
| JAX jit (blocked GEMM) | 4.103 | 0.116 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.155 | 0.604 |
| Parakeet (par.nn helpers) | 1.472 | 0.601 |
| Parakeet (par.* combinators) | 1.282 | 0.748 |
| PyTorch SDPA | 149.991 | 0.401 |
| NumPy | 26.999 | 0.045 |
| JAX jit (causal SDPA) | 0.875 | 0.110 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.648 | 0.400 |
| Parakeet (par.nn helpers) | 1.666 | 0.401 |
| Parakeet (par.* combinators) | 1.661 | 0.519 |
| PyTorch (cross_entropy) | 0.164 | 0.011 |
| NumPy | 2.381 | 0.003 |
| JAX jit (blocked logsumexp) | 2.164 | 0.119 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.460 | 0.251 |
| Parakeet (comprehension) | 0.467 | 0.238 |
| Parakeet (NumPy broadcast) | 0.464 | 0.246 |
| Parakeet (for loop) | 0.457 | 0.239 |
| Numba (parallel) | 0.088 | 1.458 |
| Numba (serial) | 0.295 | 0.297 |
| PyTorch (scatter_add) | 0.521 | 0.001 |
| NumPy | 0.725 | 0.001 |
| JAX jit (segment sum) | 0.418 | 0.063 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.39 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`0d707557fc86`](https://github.com/iskandr/parakeet/commit/0d707557fc869f8ac6e1b4a143e22f29e26e31dc).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.39/benchmarks)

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
| Parakeet (planned) | 0.149 | 0.454 | 0.894 | 0.360 |
| Parakeet (source order) | 0.142 | 0.447 | 0.383 | 0.160 |
| JAX jit (factored) | 0.137 | 0.660 | 0.217 | 0.133 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.120 | 0.396 | 0.644 | 0.130 |
| Parakeet (source order) | 0.908 | 0.197 | 0.495 | 0.113 |
| JAX jit (factored) | 0.101 | 0.075 | 0.195 | 0.037 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.125 | 0.320 | 0.654 | 0.145 |
| Parakeet (source order) | 0.987 | 0.367 | 0.529 | 0.132 |
| JAX jit (factored) | 0.113 | 0.298 | 0.140 | 0.052 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.241 | 0.552 | 1.238 | 0.168 |
| Parakeet (separate projections) | 0.231 | 0.554 | 1.831 | 0.163 |
| JAX jit (factored) | 0.321 | 1.762 | 6.031 | 0.068 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.129 | Not run on this backend | 0.380 | — |
| Parakeet (NVRTC) | 0.126 | Not run on this backend | 0.112 | — |
| JAX jit | 0.160 | 0.201 | 0.102 | 0.012 |
| Parakeet (CPU) | Not run on this backend | 0.245 | — | 0.251 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.455 | 2.044 | 0.933 | 0.552 |
| JAX jit (sorted segment reductions) | 0.475 | 5.189 | 0.313 | 0.199 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.664 | 1.779 | 0.389 | 0.283 |
| JAX jit (rolling hyperplane JVP) | 3.038 | 4.540 | 0.153 | 0.194 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.658 | 1.693 | 0.611 | 0.520 |
| JAX jit (rolling hyperplanes) | 3.230 | 1.640 | 0.154 | 0.143 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.023 | 0.286 | 0.590 | 0.428 |
| Parakeet (Arrow input) | 1.763 | 0.689 | 0.438 | 0.264 |
| pandas Categorical | — | 0.061 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.120 | 0.211 | 0.208 | 0.104 |
| JAX jit (static dictionary) | 0.111 | 0.082 | 0.201 | 0.129 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.230 | 0.542 | 0.432 | 0.305 |
| JAX jit (packed gather) | 0.144 | 0.202 | 0.102 | 0.052 |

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
| Parakeet | 0.484 | 0.878 | 2.526 | 0.326 |
| PyTorch matmul | 0.050 | 42.291 | 0.000 | 0.042 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.493 | 0.598 | 1.783 | 0.597 |
| PyTorch matmul | 0.076 | 9.912 | 0.000 | 0.011 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.497 | 0.828 | 2.458 | 0.241 |
| PyTorch matmul | 0.037 | 1.009 | 0.000 | 0.010 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.508 | 0.534 | 1.628 | 0.438 |
| PyTorch matmul | 0.073 | 0.083 | 0.000 | 0.001 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.747 | 1.243 | 0.006 | 0.360 |
| PyTorch eager | 0.488 | 1.165 | 0.001 | 0.001 |
| torch.compile | 0.592 | 0.444 | 1.534 | 1.812 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.591 | 21.369 | 8.965 | 5.171 |
| PyTorch eager | 6.541 | 12.176 | 0.009 | 0.212 |
| torch.compile | 2.953 | 6.830 | 11.264 | 5.290 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.511 | 0.629 | 3.467 | 0.800 |
| PyTorch eager | 0.080 | 0.101 | 0.102 | 0.027 |
| torch.compile | 0.184 | 0.172 | 6.261 | 14.350 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.622 | 1.213 | 3.455 | 0.609 |
| xarray with CuPy | 0.708 | — | 0.378 | — |
| xarray with NumPy | — | 5.382 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.833 | 1.184 | 0.682 | 0.450 |
| xarray with CuPy | 1.031 | — | 0.156 | — |
| xarray with NumPy | — | 7.787 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.274 | 1.020 | 0.495 | 0.270 |
| CuPy sparse | 0.735 | — | 10.269 | — |
| SciPy sparse | — | 6.261 | — | 0.007 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.288 | 0.476 | 0.559 | 0.321 |
| CuPy | 2.171 | — | 7.160 | — |
| Parakeet (Arrow batch to result) | 2.194 | 1.164 | 0.004 | 0.003 |
| NumPy | — | 0.625 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.591 | 5.719 | 4.042 | 0.742 |
| CuPy | 1.187 | — | 1.227 | — |
| NumPy | — | 3.680 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.616 | 0.366 | 2.273 | 0.853 |
| CuPy | 1.087 | — | 1.938 | — |
| NumPy | — | 3.520 | — | 0.004 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.380 | 0.398 | 0.772 | 0.612 |
| CuPy | 0.647 | — | 1.246 | — |
| NumPy | — | 0.683 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.262 | 0.470 | 1.283 | 0.486 |
| CuPy | 0.398 | — | 0.358 | — |
| NumPy | — | 0.533 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.394 | 0.839 | 1.006 | 0.824 |
| CuPy | 1.102 | — | 0.111 | — |
| NumPy | — | 1.262 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.251 | 0.164 | 1.091 | 0.286 |
| CuPy | 0.157 | — | 0.289 | — |
| NumPy | — | 0.421 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.350 | 0.029 | 0.238 | 0.118 |
| RDKit bulk (CPU) | 0.035 | 0.022 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.595 | 8.039 | 0.013 | 0.009 |
| RDKit parse and bulk (CPU) | 7.615 | 5.095 | 0.008 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.39/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.240 | 0.415 | 0.603 | 0.928 |
| JAX ragged_dot | 0.281 | 2.782 | 3.582 | 0.071 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.227 | 0.216 | 0.248 | 0.155 |
| CuPy | 0.532 | — | 0.673 | — |
| NumPy | — | 1.476 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.210 | 0.211 | 0.221 | 0.121 |
| CuPy | 0.320 | — | 0.204 | — |
| NumPy | — | 0.692 | — | 0.001 |

<!-- end measurements -->
