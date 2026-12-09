# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.573 | 445.546 | 0.970 | 1.515 |
| Parakeet (comprehension) | 29.536 | 461.596 | 0.274 | 0.861 |
| Parakeet (par.* combinators) | 31.493 | 432.675 | 0.732 | 0.818 |
| Parakeet (par.map) | 29.540 | 521.592 | 0.269 | 0.911 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.285 | — | 0.203 | — |
| torch.compile | 17.294 | — | 4.697 | — |
| torch.compile (broadcast) | 73.600 | — | 6.677 | — |
| JAX jit | 130.206 | — | 0.336 | — |
| JAX jit (blocked GEMM) | 24.387 | 733.717 | 1.994 | 1.211 |
| Faiss (IndexFlatL2) | 16.010 | 213.175 | 0.086 | 0.306 |
| PyKeOps | 42.623 | 1,367.472 | 0.155 | 8.064 |
| Numba (parallel) | — | 1,950.282 | — | 3.136 |
| SciPy (cKDTree) | — | 26,592.437 | — | 25.740 |
| scikit-learn (brute) | — | 11,304.893 | — | 11.268 |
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
| Parakeet (NumPy style) · untiled | 8.902 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.420 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.985 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.470 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.224 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.538 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.267 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.554 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.160 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.893 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.446 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.752 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.443 | 2,073.056 | 1.859 | 2.557 |
| Parakeet (par.nn helpers) | 68.331 | 2,042.915 | 0.317 | 2.349 |
| Parakeet (comprehension) | 68.332 | 2,106.774 | 0.969 | 2.659 |
| Parakeet (par.* combinators) | 68.325 | 2,169.916 | 0.326 | 2.344 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.723 | — | 0.087 | — |
| torch.compile | 34.363 | — | 3.488 | — |
| torch.compile (broadcast) | 90.934 | — | 2.953 | — |
| JAX jit | 148.386 | — | 7.566 | — |
| JAX jit (blocked GEMM) | 48.822 | 4,030.454 | 1.269 | 5.216 |
| PyKeOps | 46.445 | 2,870.438 | 0.132 | 9.944 |
| Numba (parallel) | — | 2,771.461 | — | 4.610 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 24.030 | 479.968 | 3.010 | 1.039 |
| Parakeet (par.nn helpers) | 19.935 | 468.672 | 0.263 | 0.962 |
| Parakeet (par.* combinators) | 17.761 | 463.263 | 2.640 | 1.121 |
| CuPy | 122.929 | — | 4.444 | — |
| PyTorch SDPA | 12.502 | 117,973.043 | 0.052 | 125.033 |
| torch.compile | 12.535 | — | 0.101 | — |
| JAX jit | 22.323 | — | 2.998 | — |
| JAX jit (causal SDPA) | 22.261 | 2,229.486 | 0.511 | 2.137 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.400 | 11.171 | 0.403 | 0.591 |
| Parakeet (comprehension) | 13.327 | 11.712 | 0.332 | 0.325 |
| Parakeet (NumPy broadcast) | 13.331 | 11.240 | 0.257 | 0.331 |
| Parakeet (for loop) | 13.336 | 11.086 | 0.294 | 0.323 |
| CuPy | 26.343 | — | 0.762 | — |
| PyTorch (scatter_add) | 26.308 | 95.488 | 0.062 | 0.122 |
| torch.compile | 13.192 | — | 0.878 | — |
| JAX jit | 13.033 | — | 0.150 | — |
| JAX jit (segment sum) | 25.176 | 71.336 | 0.139 | 0.167 |
| Numba (parallel) | — | 12.195 | — | 2.464 |
| Numba (serial) | — | 69.469 | — | 0.418 |
| NumPy | — | 144.128 | — | 0.145 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 110.459 | Not run on this backend | 1.425 | — |
| Parakeet (BFS->DFS, CUDA) | 115.396 | Not run on this backend | 1.159 | — |
| XGBoost (CUDA hist, 1 tree) | 6.503 | — | 0.060 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 26.108 | — | 1.021 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 13.857 | — | 1.207 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 23.107 | — | 0.917 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 12.178 | — | 1.312 |
| scikit-learn (HistGB) | — | 74.609 | — | 0.113 |
| LightGBM (1 tree) | — | 4.918 | — | 0.034 |
| XGBoost (hist, 1 tree) | — | 3.828 | — | 0.017 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 68.237 | Not run on this backend | 0.075 | — |
| Parakeet (BFS->DFS, CUDA) | 73.765 | Not run on this backend | 0.077 | — |
| XGBoost (CUDA hist, 1 tree) | 5.039 | — | 0.006 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.287 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 4.929 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.912 | — | 0.011 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.818 | — | 0.006 |
| scikit-learn (HistGB) | — | 63.856 | — | 0.073 |
| LightGBM (1 tree) | — | 8.823 | — | 0.032 |
| XGBoost (hist, 1 tree) | — | 3.606 | — | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.489 | 1,805.032 | 1.583 | 2.988 |
| Parakeet (par.nn helpers) | 37.513 | 1,958.603 | 0.217 | 2.050 |
| Parakeet (par.* combinators) | 37.393 | 1,738.359 | 0.515 | 1.997 |
| CuPy | 74.860 | — | 0.545 | — |
| PyTorch (cross_entropy) | 21.445 | 1,311.321 | 0.022 | 1.338 |
| torch.compile | 11.612 | — | 1.670 | — |
| JAX jit | 15.417 | — | 4.418 | — |
| JAX jit (blocked logsumexp) | 21.276 | 1,921.766 | 0.702 | 2.075 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.471 | 46.335 | 0.400 | 0.169 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.425 | 60.742 | 7.358 | 8.820 | 6.9e-08 | 9.2e-08 | 139 |
| Parakeet par.nn.Module FP32 | 2.511 | 48.631 | 4.253 | 8.760 | 7.7e-08 | 9e-08 | 108 |
| Parakeet NumPy functional TF32 | 2.157 | Not run on this backend | 6.079 | — | 7.2e-05 | — | 119 |
| Parakeet par.nn.Module TF32 | 2.123 | Not run on this backend | 4.121 | — | 7.3e-05 | — | 108 |
| torch.compile FP32 | 2.484 | 60.988 | 11.236 | 28.875 | 5.9e-08 | 1e-07 | — |
| torch.compile TF32 | 2.618 | — | 4.019 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.686 | — | 7.089 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.560 | 33.419 | 14.760 | 1.234 | 1.2e-07 | 1.4e-07 | — |
| JAX jit TF32 | 2.076 | — | 5.099 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 10.885 | 250.442 | 0.042 | 0.559 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.743 | 734.679 | 7.972 | 19.148 | 1.6e-07 | 1.9e-07 | 214 |
| Parakeet par.nn.Module FP32 | 13.611 | 597.304 | 5.764 | 19.080 | 1.5e-07 | 2e-07 | 195 |
| Parakeet NumPy functional TF32 | 6.398 | Not run on this backend | 5.820 | — | 7.8e-05 (1 outlier leaf) | — | 222 |
| Parakeet par.nn.Module TF32 | 6.670 | Not run on this backend | 4.432 | — | 7.9e-05 (1 outlier leaf) | — | 203 |
| torch.compile FP32 | 8.643 | 285.598 | 8.730 | 15.008 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.206 | — | 6.699 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.221 | — | 7.492 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.896 | 310.283 | 23.760 | 1.543 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.760 | — | 6.886 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.701 | 1,148.114 | 0.066 | 1.880 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 54.164 | 2,654.251 | 8.161 | 30.905 | 1.7e-07 | 1.2e-07 | 301 |
| Parakeet par.nn.Module FP32 | 55.167 | 2,362.354 | 7.952 | 34.842 | 1.6e-07 | 1.2e-07 | 274 |
| Parakeet NumPy functional TF32 | 22.599 | Not run on this backend | 6.062 | — | 8.2e-05 (5 outlier leaves) | — | 313 |
| Parakeet par.nn.Module TF32 | 20.814 | Not run on this backend | 5.408 | — | 8.2e-05 (3 outlier leaves) | — | 286 |
| torch.compile FP32 | 44.614 | 1,002.108 | 11.310 | 17.552 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.171 | — | 9.110 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.808 | — | 8.160 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.705 | 1,223.846 | 25.146 | 2.680 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.608 | — | 7.428 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.088 | 0.433 |
| Parakeet TF32 PTX | 5.985 | 14.897 |
| Parakeet TF32 NVRTC | 6.387 | 10.752 |
| Parakeet TF32 nvcc | 6.454 | 10.782 |
| torch.compile FP32 | 10.177 | 1.513 |
| torch.compile TF32 | 4.213 | 0.545 |
| torch.compile SDPA TF32 | 4.255 | 0.526 |
| JAX jit FP32 | 10.983 | 24.113 |
| JAX jit TF32 | 5.246 | 6.770 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 32.722 | 1,443.134 | 0.500 | 3.209 |
| Parakeet (2D comprehension) | 24.475 | 1,208.333 | 0.275 | 1.472 |
| PyTorch (CUDA eager) | 301.676 | — | 0.345 | — |
| PyTorch (CUDA torch.compile) | 16.232 | — | 78.925 | — |
| JAX (CUDA jit) | 22.794 | — | 4.379 | — |
| Numba (parallel) | — | 1,502.884 | — | 2.337 |
| PyTorch (shifted stencil) | — | 14,504.139 | — | 13.267 |
| JAX (jit shifted stencil) | — | 60,063.393 | — | 63.257 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.399 | 923.893 | 1.929 | 1.901 |
| Parakeet (online parfor, O(N) mem) | 847.613 | 1,323.343 | 1.236 | 1.916 |
| PyTorch (CUDA eager) | 47.520 | — | 0.238 | — |
| PyTorch (CUDA torch.compile) | 16.035 | — | 18.665 | — |
| JAX (CUDA jit) | 12.268 | — | 4.183 | — |
| SciPy (cdist + logsumexp) | — | 26,813.357 | — | 28.178 |
| Numba (parallel online) | — | 1,071.702 | — | 2.946 |
| PyTorch (cdist + logsumexp) | — | 2,197.799 | — | 2.651 |
| JAX (jit + logsumexp) | — | 1,168.904 | — | 1.217 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.908 | 623.294 | 0.235 | 0.794 |
| Parakeet (NumPy vectorized) | 11.405 | 642.398 | 0.476 | 1.092 |
| PyTorch (CUDA eager) | 871.314 | — | 0.872 | — |
| JAX (CUDA jit) | 34.532 | — | 0.170 | — |
| NumPy (vectorized RK4) | — | 62,274.544 | — | 62.126 |
| Numba (parallel) | — | 688.588 | — | 2.449 |
| PyTorch (vectorized RK4) | — | 13,137.919 | — | 15.209 |
| JAX (jit + fori_loop) | — | 7,149.959 | — | 7.526 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 812.437 | 458.450 | 1.366 | 0.886 |
| Parakeet (par.value_and_grad) | 67.224 | 2,218.211 | 0.706 | 2.410 |
| Parakeet (closed-form grad) | 67.106 | 2,152.540 | 0.590 | 2.303 |
| PyTorch (CUDA autograd) | 35.017 | — | 0.113 | — |
| JAX (CUDA jit + value_and_grad) | 31.095 | — | 0.345 | — |
| NumPy (vectorized GD) | — | 1,967.067 | — | 1.873 |
| Numba (parallel) | — | 251.200 | — | 1.815 |
| PyTorch (autograd GD) | — | 5,599.705 | — | 5.490 |
| JAX (jit + value_and_grad) | — | 2,353.843 | — | 2.875 |
| scikit-learn (L-BFGS solver) | — | 521.759 | — | 0.582 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.099 | 18.585 | 0.279 | 0.802 |
| JAX (sorted segment sum) | 6.547 | — | 0.142 | — |
| Parakeet (comprehension) | Not run on this backend | 15.957 | — | 0.305 |
| Parakeet (loop, 1T) | Not run on this backend | 18.484 | — | 0.324 |
| SciPy (scipy.sparse CSR) | — | 97.384 | — | 0.102 |
| Numba (parallel) | — | 10.994 | — | 1.240 |
| PyTorch (sparse CSR mm) | — | 17.164 | — | 0.051 |
| JAX (jit segment_sum) | — | 188.264 | — | 0.440 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.066 | 1.677 | 0.308 | 0.294 |
| JAX (batched anti-diagonals) | 3.703 | — | 0.135 | — |
| Parakeet (loop, 1T) | Not run on this backend | 31.200 | — | 0.282 |
| Numba (parallel) | — | 0.905 | — | 1.141 |
| NumPy (anti-diagonal batched) | — | 3,289.295 | — | 3.227 |
| PyTorch (anti-diagonal batched) | — | 213.164 | — | 0.229 |
| JAX (vmap + lax.scan) | — | 52.537 | — | 0.428 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.461 | 2.672 | 0.343 | 0.310 |
| JAX (jit + lax.scan) | 2.977 | 37.674 | 0.120 | 0.257 |
| NumPy (batched vectorized) | — | 446.420 | — | 0.468 |
| Numba (parallel) | — | 1.665 | — | 1.680 |
| PyTorch (batched vectorized) | — | 87.231 | — | 0.095 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.521 | 4.411 | 0.458 | 2.548 |
| Parakeet (par.map) | 0.358 | Not run on this backend | 0.251 | — |
| Parakeet (comprehension) | 0.480 | 4.527 | 0.250 | 0.204 |
| PyTorch (torch.compile) | 0.127 | — | 2.330 | — |
| PyTorch (eager) | 0.660 | — | 0.050 | — |
| JAX (jit) | 0.330 | — | 0.145 | — |
| Parakeet (par operators) | Not run on this backend | 4.148 | — | 0.234 |
| Parakeet (loop, 1T) | Not run on this backend | 4.241 | — | 0.215 |
| NumPy (broadcast) | — | 192.920 | — | 0.206 |
| Numba (parallel) | — | 2.340 | — | 1.187 |
| Numba (1T) | — | 104.087 | — | 0.389 |
| PyTorch (CPU) | — | 1,206.657 | — | 1.386 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.157 | Not run on this backend | 0.204 | — |
| Parakeet (comprehension) | 0.158 | 3.584 | 0.222 | 0.190 |
| JAX (jit) | 4.203 | — | 0.108 | — |
| Parakeet (par operators) | Not run on this backend | 3.581 | — | 0.196 |
| Parakeet (loop, 1T) | Not run on this backend | 88.872 | — | 0.258 |
| NumPy (vectorized) | — | 1,853.841 | — | 1.708 |
| Numba (parallel) | — | 6.089 | — | 0.456 |
| Numba (1T) | — | 82.337 | — | 0.302 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.380 | Not run on this backend | 0.417 | — |
| Parakeet (NumPy) | 0.381 | 1.233 | 0.398 | 0.237 |
| Parakeet (comprehension) | 0.379 | 1.212 | 0.413 | 0.249 |
| PyTorch (torch.compile) | 0.479 | — | 0.997 | — |
| JAX (jit) | 0.422 | — | 1.636 | — |
| Parakeet (par operators) | Not run on this backend | 1.260 | — | 0.233 |
| Parakeet (loop, 1T) | Not run on this backend | 17.959 | — | 0.317 |
| NumPy (broadcast) | — | 900.596 | — | 0.886 |
| Numba (parallel) | — | 1.952 | — | 0.524 |
| PyTorch (broadcast) | — | 314.782 | — | 0.332 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.483 | 11.537 | 0.332 | 0.376 |
| Parakeet (par.parfor) | 0.454 | Not run on this backend | 0.260 | — |
| Parakeet (comprehension) | 0.641 | 22.870 | 0.365 | 0.389 |
| PyTorch (torch.compile) | 0.278 | — | 2.727 | — |
| JAX (jit) | 2.079 | — | 0.095 | — |
| Parakeet (par operators) | Not run on this backend | 15.498 | — | 0.324 |
| Parakeet (loop, 1T) | Not run on this backend | 22.020 | — | 0.293 |
| NumPy (slicing) | — | 50.337 | — | 0.039 |
| Numba (parallel) | — | 2.777 | — | 0.857 |
| PyTorch (conv2d) | — | 95.439 | — | 0.128 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.381 | Not run on this backend | 0.367 | — |
| JAX (associative_scan) | 0.787 | — | 1.215 | — |
| Parakeet (parallel scan) | Not run on this backend | 13.457 | — | 0.264 |
| Parakeet (SciPy lfilter) | Not run on this backend | 14.474 | — | 0.255 |
| Parakeet (1T) | Not run on this backend | 35.754 | — | 0.215 |
| SciPy (lfilter) | — | 58.690 | — | 0.059 |
| Numba (1T) | — | 23.433 | — | 0.164 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.452 | 17.657 | 0.704 | 0.569 |
| Parakeet (comprehension) | 1.611 | 17.729 | 0.624 | 0.564 |
| PyTorch (torch.compile) | 0.390 | — | 1.679 | — |
| JAX (jit) | 0.844 | — | 0.372 | — |
| Parakeet (loop, 1T) | Not run on this backend | 81.836 | — | 0.432 |
| NumPy (matmul + add.at) | — | 151.740 | — | 0.151 |
| Numba (parallel) | — | 10.667 | — | 2.195 |
| PyTorch (cdist + scatter) | — | 254.439 | — | 0.270 |
| scikit-learn (KMeans, 1 iter) | — | 62.613 | — | 0.125 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.348 | Not run on this backend | 0.425 | — |
| Parakeet (Biotite sequences to score) | 14.651 | 4.775 | 0.581 | 0.520 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.228 | — | 0.359 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.556 | — | 0.554 |
| Parakeet (traceback, 1T) | Not run on this backend | 22.181 | — | 0.507 |
| Biopython (C PairwiseAligner) | — | 13.853 | — | 0.015 |
| Biotite (Cython align_optimal) | — | 27.120 | — | 0.029 |
| parasail (C SIMD) | — | 10.509 | — | 0.011 |
| Numba (parallel) | — | 0.487 | — | 1.187 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.845 | Not run on this backend | 0.698 | — |
| Parakeet (list[str] to result) | 4.164 | 2.182 | 0.521 | 0.321 |
| Parakeet (pandas Arrow strings to result) | 4.046 | 1.716 | 0.296 | 0.334 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.812 | — | 0.753 |
| Parakeet (Myers, 1T) | Not run on this backend | 5.562 | — | 0.275 |
| Parakeet (naive DP, multicore) | Not run on this backend | 7.987 | — | 0.253 |
| edlib (C++ Myers) | — | 7.310 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 5.544 | — | 0.006 |
| Numba (parallel) | — | 0.163 | — | 2.495 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.296 | Not run on this backend | 1.377 | — |
| PyTorch (torch.compile float32) | 0.751 | — | 2.303 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 31.316 | — | 2.241 |
| Parakeet (tiled, 1T) | Not run on this backend | 63.340 | — | 0.470 |
| Parakeet (naive loop, 1T) | Not run on this backend | 63.631 | — | 0.235 |
| RDKit (C++ BulkTanimoto) | — | 325.476 | — | 0.324 |
| Numba (parallel) | — | 1.594 | — | 0.708 |
| SciPy (cdist jaccard) | — | 7,545.252 | — | 7.430 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.770 | Not run on this backend | 3.972 | — |
| Parakeet (comprehension) | 0.810 | Not run on this backend | 3.969 | — |
| Parakeet (Biotite atoms to result) | 1.633 | Not run on this backend | 4.058 | — |
| PyTorch (batched SVD) | 1.594 | 9.803 | 0.666 | 0.158 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.222 | — | 3.148 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.984 | — | 3.195 |
| Parakeet (naive loop, 1T) | Not run on this backend | 14.398 | — | 2.523 |
| NumPy (batched SVD) | — | 32.212 | — | 0.033 |
| Biotite (batched f32) | — | 32.837 | — | 0.038 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.485 | — | 3.893 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.353 | Not run on this backend | 0.245 | — |
| PyTorch (scatter_add) | 0.815 | — | 0.022 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 31.576 | — | 0.415 |
| Parakeet (scatter, 1T) | Not run on this backend | 30.957 | — | 0.282 |
| Parakeet (naive loop, 1T) | Not run on this backend | 26.603 | — | 0.268 |
| NumPy (6× bincount) | — | 88.996 | — | 0.087 |
| Numba (1T) | — | 11.555 | — | 0.358 |
| Numba (parallel) | — | 88.518 | — | 3.588 |
| PyTorch (scatter) | — | 42.637 | — | 0.040 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.118 | 2.377 | 0.528 | 0.508 |
| Parakeet (par.parfor) | 0.112 | 1.248 | 0.321 | 0.347 |
| Parakeet (NumPy) | 0.349 | 8.074 | 1.180 | 2.311 |
| Parakeet (Biotite atoms to result) | 1.585 | Not run on this backend | 4.035 | — |
| PyTorch (torch.compile) | 0.077 | — | 1.442 | — |
| JAX (jit) | 0.290 | — | 0.372 | — |
| Parakeet (loop, 1T) | Not run on this backend | 14.146 | — | 0.372 |
| NumPy (broadcast) | — | 58.203 | — | 0.059 |
| Biotite (dihedral) | — | 56.163 | — | 0.057 |
| Numba (parallel) | — | 0.558 | — | 1.309 |
| PyTorch (vectorized) | — | 21.668 | — | 0.042 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 9.689 | — | 6.572 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.495 | Not run on this backend | 0.392 | — |
| Parakeet (filter_pairs) | 2.967 | Not run on this backend | 0.456 | — |
| Parakeet (Biotite atoms to result) | 5.289 | 4.031 | 0.354 | 0.410 |
| PyTorch (cdist + nonzero) | 0.832 | — | 0.038 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.887 | — | 1.081 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.301 | — | 0.355 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.977 | — | 0.340 |
| Parakeet (loop, 1T) | Not run on this backend | 22.142 | — | 0.350 |
| SciPy (cKDTree.query_pairs) | — | 6.789 | — | 0.008 |
| Biotite (CellList) | — | 11.957 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 1.750 | — | 1.743 |
| SciPy (cdist full matrix) | — | 143.062 | — | 0.159 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 93.870 | 174.865 | 0.638 | 0.822 |
| Parakeet (FASTQ text pairs to result) | 134.547 | 179.150 | 0.627 | 0.640 |
| Parakeet (read comprehension) | Not run on this backend | 189.276 | — | 0.819 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 379.270 | — | 0.904 |
| Numba (parallel rolling) | — | 607.012 | — | 4.628 |
| Biotite (KmerAlphabet) | — | 7,074.179 | — | 10.114 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.888 | Not run on this backend | 0.746 | — |
| Parakeet (list[str] to result) | 8.003 | 5.289 | 0.250 | 0.234 |
| Parakeet (packed, multicore) | Not run on this backend | 1.078 | — | 0.775 |
| Parakeet (packed, 1T) | Not run on this backend | 11.862 | — | 0.652 |
| Numba (same unitig scoring, parallel) | — | 0.458 | — | 0.004 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 14.373 | Not run on this backend | 0.821 | — |
| Parakeet (list[str] to abundance) | 50.565 | 55.646 | 1.034 | 0.978 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 11.876 | — | 1.834 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 143.006 | — | 4.285 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 93.310 | — | 0.840 |
| Numba (parallel EC + EM) | — | 16.081 | — | 4.951 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.612 | 4.358 | 1.876 | 1.355 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.664 | — | 1.953 |
| Parakeet (1T) | Not run on this backend | 30.625 | — | 0.036 |
| Numba (parallel, 32T) | — | 11.473 | — | 13.386 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,872.619 | — | 2.806 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.344 | 1.710 | 0.696 | 0.736 |
| Parakeet (pandas, dense keys) | 1.354 | 2.155 | 0.400 | 1.028 |
| Parakeet (SeriesGroupBy .agg) | 1.350 | 2.112 | 0.267 | 0.561 |
| Parakeet (pandas, dynamic keys) | 8.694 | 16.773 | 0.746 | 1.102 |
| Parakeet (direct pd.DataFrame) | 9.258 | 13.129 | 0.533 | 1.070 |
| pandas (eager) | — | 23.615 | — | 0.030 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 18.768 | 21.886 | 0.910 | 1.458 |
| Parakeet (direct pd.DataFrame) | 19.188 | 38.908 | 0.706 | 1.549 |
| pandas (eager) | — | 50.254 | — | 0.045 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.919 | 22.361 | 0.543 | 1.372 |
| Parakeet (direct pd.DataFrame) | 15.601 | 25.497 | 0.432 | 0.803 |
| pandas (eager) | — | 11.118 | — | 0.018 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.028 | 1.977 | 0.244 | 0.369 |
| Parakeet (direct pd.DataFrame) | 1.632 | 3.100 | 0.173 | 0.281 |
| pandas (eager) | — | 5.451 | — | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.986 | 1.976 | 0.270 | 0.605 |
| Parakeet (direct pd.Series) | 6.163 | 2.274 | 0.185 | 0.300 |
| pandas (eager) | — | 25.030 | — | 0.035 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.359 | 6.772 | 0.507 | 0.575 |
| Parakeet (direct pd.Series) | 10.686 | 7.253 | 0.347 | 0.401 |
| pandas (eager) | — | 44.537 | — | 0.035 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.062 | 1.760 | 0.296 | 0.557 |
| Parakeet (direct pd.Series Arrow) | 1.315 | 2.164 | 0.199 | 0.286 |
| pandas (eager, object str) | — | 17.955 | — | 0.023 |
| pandas (eager, pyarrow str) | — | 19.807 | — | 0.063 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.679 | 12.976 | 0.386 | 0.727 |
| Parakeet (direct pd.Series Float64) | 8.334 | 12.655 | 0.293 | 0.447 |
| pandas (eager) | — | 25.758 | — | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.323 | 2.696 | 0.243 | 0.352 |
| Parakeet (direct pd.DataFrame) | 1.689 | 3.682 | 0.173 | 0.316 |
| pandas (eager) | — | 28.915 | — | 0.029 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.990 | 0.389 | 0.186 | 0.239 |
| Python class + NumPy (eager) | — | 3.402 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.564 | 2.343 | 0.165 | 0.186 |
| Parakeet (Alphabet LUT) | 1.673 | 1.009 | 0.160 | 0.180 |
| Parakeet (loop) | 1.176 | Not run on this backend | 0.165 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.548 | — | 0.227 |
| NumPy (broadcast) | — | 17.130 | — | 0.014 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 14.814 | 2.134 | 1.012 | 1.447 |
| pandas (eager) | — | 0.472 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.996 | 0.983 | 0.213 | 0.281 |
| pandas (eager) | — | 1.519 | — | 0.003 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.402 | 2.254 | 0.241 | 0.341 |
| pandas (eager) | — | 9.270 | — | 0.016 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.049 | 2.381 | 0.267 | 0.479 |
| pandas (eager) | — | 4.382 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.421 | 0.801 |
| Parakeet (comprehension) | 0.476 | 0.453 |
| Parakeet (par.* combinators) | 0.437 | 0.434 |
| Parakeet (par.map) | 0.473 | 0.418 |
| Parakeet (for loop) | 0.445 | 0.448 |
| Numba (parallel) | 0.056 | 1.019 |
| Faiss (IndexFlatL2) | 0.082 | 0.008 |
| SciPy (cKDTree) | 10.456 | 0.013 |
| scikit-learn (brute) | 1.631 | 0.035 |
| PyKeOps | 0.099 | 7.452 |
| PyTorch (cdist) | 236.687 | 0.297 |
| NumPy | 8.152 | 0.013 |
| JAX jit (blocked GEMM) | 0.679 | 0.206 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.097 | 0.369 |
| Parakeet (par.nn helpers) | 1.147 | 0.252 |
| Parakeet (comprehension) | 1.039 | 0.287 |
| Parakeet (par.* combinators) | 1.012 | 0.250 |
| Parakeet (for loop) | 0.963 | 0.267 |
| Numba (parallel) | 0.120 | 1.605 |
| PyKeOps | 0.198 | 6.776 |
| SciPy (cdist) | 2.183 | 0.009 |
| PyTorch (cdist) | 218.027 | 0.229 |
| NumPy | 9.208 | 0.010 |
| JAX jit (blocked GEMM) | 1.127 | 0.095 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.461 | 0.003 |
| Parakeet (comprehension) | 1.316 | 0.002 |
| Parakeet (par.* combinators) | 1.345 | 0.002 |
| Parakeet (par.map) | 1.365 | 0.002 |
| Parakeet (for loop) | 1.255 | 0.002 |
| Numba (parallel) | 2.777 | 0.003 |
| Faiss (IndexFlatL2) | 1.087 | 0.002 |
| SciPy (cKDTree) | 12.247 | 0.013 |
| scikit-learn (brute) | 21.152 | 0.025 |
| PyKeOps | 2.197 | 0.006 |
| PyTorch (cdist) | 226.711 | 0.245 |
| NumPy | 248.798 | 0.295 |
| JAX jit (blocked GEMM) | 5.233 | 0.097 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.064 | 0.005 |
| Parakeet (par.nn helpers) | 4.032 | 0.005 |
| Parakeet (comprehension) | 3.938 | 0.005 |
| Parakeet (par.* combinators) | 4.030 | 0.005 |
| Parakeet (for loop) | 3.937 | 0.005 |
| Numba (parallel) | 4.705 | 0.005 |
| PyKeOps | 4.999 | 0.007 |
| SciPy (cdist) | 86.016 | 0.083 |
| PyTorch (cdist) | 242.875 | 0.266 |
| NumPy | 282.990 | 0.283 |
| JAX jit (blocked GEMM) | 12.125 | 0.125 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.928 | 0.438 |
| Parakeet (par.nn helpers) | 1.787 | 0.434 |
| Parakeet (par.* combinators) | 1.795 | 0.548 |
| PyTorch SDPA | 595.096 | 0.585 |
| NumPy | 8.857 | 0.029 |
| JAX jit (causal SDPA) | 2.730 | 0.102 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.196 | 0.305 |
| Parakeet (par.nn helpers) | 1.268 | 0.314 |
| Parakeet (par.* combinators) | 1.300 | 0.356 |
| PyTorch (cross_entropy) | 0.519 | 0.005 |
| NumPy | 7.965 | 0.009 |
| JAX jit (blocked logsumexp) | 4.028 | 0.165 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.519 | 0.320 |
| Parakeet (comprehension) | 0.550 | 0.523 |
| Parakeet (NumPy broadcast) | 0.623 | 0.292 |
| Parakeet (for loop) | 0.578 | 0.297 |
| Numba (parallel) | 0.162 | 2.049 |
| Numba (serial) | 0.418 | 0.371 |
| PyTorch (scatter_add) | 0.594 | 0.001 |
| NumPy | 0.836 | 0.001 |
| JAX jit (segment sum) | 0.926 | 0.102 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.0 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`39257fbbf825`](https://github.com/iskandr/parakeet/commit/39257fbbf8252c261393c2a15e35ffaa23675a61).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.0/benchmarks)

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
| Parakeet (planned) | 0.125 | 0.528 | 0.655 | 0.720 |
| Parakeet (source order) | 0.124 | 0.498 | 0.269 | 0.191 |
| JAX jit (factored) | 0.190 | 0.810 | 0.157 | 0.131 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.077 | 0.520 | 0.460 | 0.189 |
| Parakeet (source order) | 0.819 | 0.344 | 0.356 | 0.186 |
| JAX jit (factored) | 0.162 | 0.261 | 0.137 | 0.094 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.081 | 0.550 | 0.464 | 0.212 |
| Parakeet (source order) | 0.896 | 0.686 | 0.378 | 0.203 |
| JAX jit (factored) | 0.163 | 0.549 | 0.118 | 0.082 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.200 | 1.031 | 0.894 | 0.208 |
| Parakeet (separate projections) | 0.196 | 1.071 | 1.258 | 0.199 |
| JAX jit (factored) | 0.329 | 3.116 | 3.322 | 0.068 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.080 | Not run on this backend | 0.186 | — |
| Parakeet (NVRTC) | 0.074 | Not run on this backend | 0.076 | — |
| JAX jit | 0.172 | 0.768 | 0.071 | 0.019 |
| Parakeet (CPU) | Not run on this backend | 0.133 | — | 0.248 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.267 | 4.157 | 0.676 | 2.248 |
| JAX jit (sorted segment reductions) | 0.454 | 5.484 | 0.295 | 0.405 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.371 | 2.437 | 0.302 | 0.313 |
| JAX jit (rolling hyperplane JVP) | 3.167 | 8.834 | 0.128 | 0.321 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.462 | 2.254 | 0.498 | 0.757 |
| JAX jit (rolling hyperplanes) | 2.762 | 4.422 | 0.162 | 0.321 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.782 | 1.121 | 0.442 | 0.661 |
| Parakeet (Arrow input) | 4.893 | 7.331 | 0.211 | 0.226 |
| pandas Categorical | — | 0.041 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.074 | 1.777 | 0.179 | 0.169 |
| JAX jit (static dictionary) | 0.152 | 0.242 | 0.070 | 0.097 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.106 | 1.584 | 0.362 | 0.701 |
| JAX jit (packed gather) | 0.150 | 0.968 | 0.086 | 0.131 |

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
| Parakeet | 0.257 | 1.489 | 1.873 | 0.299 |
| PyTorch matmul | 0.026 | 76.346 | 0.158 | 0.075 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.249 | 3.003 | 1.275 | 0.319 |
| PyTorch matmul | 0.029 | 10.975 | 0.001 | 0.012 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.249 | 1.203 | 1.746 | 0.287 |
| PyTorch matmul | 0.022 | 77.985 | 0.123 | 0.075 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.261 | 1.319 | 1.155 | 0.305 |
| PyTorch matmul | 0.029 | 9.510 | 0.001 | 0.010 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.008 | 12.099 | 0.005 | 0.536 |
| PyTorch eager | 0.210 | 12.693 | 0.001 | 0.006 |
| torch.compile | 0.208 | 0.690 | 1.100 | 2.998 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.873 | 125.655 | 7.695 | 12.367 |
| PyTorch eager | 3.305 | 65.445 | 0.004 | 0.112 |
| torch.compile | 1.542 | 23.244 | 3.270 | 5.761 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.297 | 1.706 | 2.015 | 1.067 |
| PyTorch eager | 0.047 | 0.467 | 0.077 | 0.044 |
| torch.compile | 0.055 | 0.314 | 2.586 | 8.987 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.337 | 1.921 | 2.590 | 0.957 |
| xarray with CuPy | 0.366 | — | 0.198 | — |
| xarray with NumPy | — | 5.814 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.831 | 2.664 | 0.516 | 2.118 |
| xarray with CuPy | 0.647 | — | 0.105 | — |
| xarray with NumPy | — | 8.909 | — | 0.049 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.185 | 2.854 | 0.366 | 0.343 |
| CuPy sparse | 0.381 | — | 7.385 | — |
| SciPy sparse | — | 6.667 | — | 0.010 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.321 | 2.102 | 0.403 | 0.381 |
| CuPy | 1.065 | — | 4.895 | — |
| Parakeet (Arrow batch to result) | 1.443 | 2.693 | 0.003 | 0.003 |
| NumPy | — | 0.733 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 10.454 | 18.587 | 3.008 | 1.063 |
| CuPy | 0.614 | — | 0.906 | — |
| NumPy | — | 4.361 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.202 | 0.821 | 1.284 | 1.085 |
| CuPy | 0.503 | — | 1.438 | — |
| NumPy | — | 7.176 | — | 0.006 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.254 | 0.983 | 0.513 | 0.588 |
| CuPy | 0.271 | — | 0.893 | — |
| NumPy | — | 0.801 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.112 | 0.783 | 1.048 | 0.483 |
| CuPy | 0.168 | — | 0.237 | — |
| NumPy | — | 0.527 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.278 | 1.783 | 0.670 | 0.824 |
| CuPy | 0.460 | — | 0.077 | — |
| NumPy | — | 1.483 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.116 | 0.661 | 0.766 | 0.314 |
| CuPy | 0.065 | — | 0.221 | — |
| NumPy | — | 0.466 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.164 | 0.192 | 0.188 | 0.199 |
| RDKit bulk (CPU) | 0.022 | 0.028 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.287 | 10.423 | 0.008 | 0.011 |
| RDKit parse and bulk (CPU) | 4.034 | 6.904 | 0.004 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.128 | 0.830 | 0.482 | 0.695 |
| JAX ragged_dot | 0.274 | 8.740 | 2.293 | 0.152 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.129 | 0.602 | 0.196 | 0.214 |
| CuPy | 0.226 | — | 0.512 | — |
| NumPy | — | 1.692 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.101 | 0.310 | 0.180 | 0.173 |
| CuPy | 0.139 | — | 0.149 | — |
| NumPy | — | 0.962 | — | 0.002 |

<!-- end measurements -->
