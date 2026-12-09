# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.1 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.1) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.649 | 394.083 | 0.979 | 1.243 |
| Parakeet (comprehension) | 29.479 | 398.228 | 0.279 | 0.759 |
| Parakeet (par.* combinators) | 31.407 | 348.569 | 0.716 | 0.725 |
| Parakeet (par.map) | 29.469 | 398.248 | 0.267 | 0.784 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.253 | — | 0.214 | — |
| torch.compile | 17.274 | — | 4.770 | — |
| torch.compile (broadcast) | 73.461 | — | 6.679 | — |
| JAX jit | 130.024 | — | 0.336 | — |
| JAX jit (blocked GEMM) | 24.364 | 710.103 | 1.960 | 1.008 |
| Faiss (IndexFlatL2) | 18.352 | 174.351 | 0.090 | 0.270 |
| PyKeOps | 42.540 | 1,195.309 | 0.159 | 7.561 |
| Numba (parallel) | — | 1,561.117 | — | 2.748 |
| SciPy (cKDTree) | — | 10,708.495 | — | 12.478 |
| scikit-learn (brute) | — | 9,842.883 | — | 9.905 |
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
| Parakeet (NumPy style) · untiled | 7.339 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.396 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.405 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.463 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.176 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.657 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.176 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.534 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.307 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.864 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.544 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.836 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.055 | 1,669.871 | 1.814 | 2.056 |
| Parakeet (par.nn helpers) | 68.032 | 1,673.140 | 0.310 | 1.912 |
| Parakeet (comprehension) | 68.151 | 1,674.090 | 0.951 | 1.949 |
| Parakeet (par.* combinators) | 68.018 | 1,666.620 | 0.310 | 1.896 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.623 | — | 0.088 | — |
| torch.compile | 34.322 | — | 3.451 | — |
| torch.compile (broadcast) | 90.718 | — | 2.926 | — |
| JAX jit | 148.069 | — | 7.491 | — |
| JAX jit (blocked GEMM) | 48.695 | 4,557.363 | 1.237 | 5.322 |
| PyKeOps | 46.345 | 2,252.507 | 0.130 | 8.449 |
| Numba (parallel) | — | 2,276.861 | — | 3.916 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.925 | 383.955 | 2.689 | 0.821 |
| Parakeet (par.nn helpers) | 19.926 | 379.840 | 0.231 | 0.818 |
| Parakeet (par.* combinators) | 15.687 | 402.116 | 2.602 | 0.885 |
| CuPy | 122.782 | — | 4.101 | — |
| PyTorch SDPA | 12.441 | 91,107.184 | 0.057 | 93.435 |
| torch.compile | 12.431 | — | 0.098 | — |
| JAX jit | 22.257 | — | 3.083 | — |
| JAX jit (causal SDPA) | 22.284 | 2,821.024 | 0.499 | 1.954 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.277 | 9.060 | 0.394 | 0.637 |
| Parakeet (comprehension) | 13.325 | 10.212 | 0.333 | 0.297 |
| Parakeet (NumPy broadcast) | 13.330 | 10.387 | 0.254 | 0.297 |
| Parakeet (for loop) | 13.325 | 12.516 | 0.289 | 0.287 |
| CuPy | 26.323 | — | 0.755 | — |
| PyTorch (scatter_add) | 26.324 | 66.049 | 0.062 | 0.067 |
| torch.compile | 13.192 | — | 0.869 | — |
| JAX jit | 13.054 | — | 0.152 | — |
| JAX jit (segment sum) | 25.204 | 60.536 | 0.140 | 0.175 |
| Numba (parallel) | — | 9.628 | — | 2.121 |
| Numba (serial) | — | 39.338 | — | 0.401 |
| NumPy | — | 122.144 | — | 0.123 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 106.348 | Not run on this backend | 1.322 | — |
| Parakeet (BFS->DFS, CUDA) | 111.775 | Not run on this backend | 1.095 | — |
| XGBoost (CUDA hist, 1 tree) | 4.742 | — | 0.063 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 22.507 | — | 0.884 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 12.102 | — | 0.983 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 19.962 | — | 0.816 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 10.775 | — | 1.148 |
| scikit-learn (HistGB) | — | 75.177 | — | 0.115 |
| LightGBM (1 tree) | — | 3.786 | — | 0.037 |
| XGBoost (hist, 1 tree) | — | 2.898 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 65.669 | Not run on this backend | 0.068 | — |
| Parakeet (BFS->DFS, CUDA) | 70.829 | Not run on this backend | 0.073 | — |
| XGBoost (CUDA hist, 1 tree) | 6.323 | — | 0.007 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 8.465 | — | 0.009 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 4.804 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.103 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.990 | — | 0.006 |
| scikit-learn (HistGB) | — | 56.783 | — | 0.074 |
| LightGBM (1 tree) | — | 6.398 | — | 0.026 |
| XGBoost (hist, 1 tree) | — | 2.778 | — | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.477 | 2,058.747 | 1.572 | 2.238 |
| Parakeet (par.nn helpers) | 37.461 | 2,074.790 | 0.217 | 2.245 |
| Parakeet (par.* combinators) | 37.293 | 2,024.068 | 0.518 | 2.282 |
| CuPy | 74.751 | — | 0.544 | — |
| PyTorch (cross_entropy) | 19.329 | 720.680 | 0.022 | 0.936 |
| torch.compile | 11.601 | — | 1.644 | — |
| JAX jit | 15.401 | — | 4.458 | — |
| JAX jit (blocked logsumexp) | 21.348 | 1,807.140 | 0.701 | 1.931 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.408 | 26.227 | 0.416 | 0.160 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.324 | 38.158 | 7.501 | 7.076 | 6.6e-08 | 9.2e-08 | 139 |
| Parakeet par.nn.Module FP32 | 2.431 | 56.198 | 4.144 | 6.853 | 8.1e-08 | 9e-08 | 108 |
| Parakeet NumPy functional TF32 | 1.923 | Not run on this backend | 6.025 | — | 7.3e-05 | — | 119 |
| Parakeet par.nn.Module TF32 | 2.160 | Not run on this backend | 4.103 | — | 7.3e-05 | — | 108 |
| torch.compile FP32 | 2.461 | 31.156 | 11.062 | 22.901 | 6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.474 | — | 3.952 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.560 | — | 6.920 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.822 | 29.383 | 14.581 | 1.183 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.030 | — | 4.879 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.024 | 187.730 | 0.028 | 0.499 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.938 | 437.819 | 7.814 | 14.120 | 2.1e-07 | 1.9e-07 | 222 |
| Parakeet par.nn.Module FP32 | 13.286 | 369.975 | 5.862 | 12.808 | 2e-07 | 2e-07 | 203 |
| Parakeet NumPy functional TF32 | 7.011 | Not run on this backend | 5.677 | — | 7.8e-05 | — | 222 |
| Parakeet par.nn.Module TF32 | 6.121 | Not run on this backend | 4.100 | — | 7.9e-05 (1 outlier leaf) | — | 203 |
| torch.compile FP32 | 10.007 | 129.216 | 8.238 | 10.997 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.900 | — | 6.411 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.025 | — | 6.989 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.306 | 218.013 | 22.547 | 1.183 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.004 | — | 6.514 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.535 | 1,088.505 | 0.054 | 1.386 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 52.422 | 2,000.444 | 7.768 | 25.636 | 1.7e-07 | 1.2e-07 | 325 |
| Parakeet par.nn.Module FP32 | 54.984 | 5,051.590 | 7.344 | 28.798 | 1.7e-07 | 1.2e-07 | 298 |
| Parakeet NumPy functional TF32 | 21.610 | Not run on this backend | 5.946 | — | 8.2e-05 (4 outlier leaves) | — | 319 |
| Parakeet par.nn.Module TF32 | 25.243 | Not run on this backend | 4.933 | — | 8.2e-05 (4 outlier leaves) | — | 292 |
| torch.compile FP32 | 44.004 | 1,264.223 | 10.738 | 20.678 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.032 | — | 8.752 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.849 | — | 7.854 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 43.806 | 1,126.535 | 23.900 | 2.491 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.184 | — | 7.393 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.1/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 10.820 | 0.443 |
| Parakeet TF32 PTX | 7.579 | 14.229 |
| Parakeet TF32 NVRTC | 6.979 | 10.211 |
| Parakeet TF32 nvcc | 6.079 | 10.225 |
| torch.compile FP32 | 9.207 | 1.367 |
| torch.compile TF32 | 3.734 | 0.499 |
| torch.compile SDPA TF32 | 3.875 | 0.461 |
| JAX jit FP32 | 10.434 | 22.117 |
| JAX jit TF32 | 5.682 | 6.431 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 31.672 | 1,191.936 | 0.474 | 2.653 |
| Parakeet (2D comprehension) | 24.516 | 989.989 | 0.271 | 1.192 |
| PyTorch (CUDA eager) | 301.667 | — | 0.347 | — |
| PyTorch (CUDA torch.compile) | 16.235 | — | 77.081 | — |
| JAX (CUDA jit) | 26.120 | — | 4.114 | — |
| Numba (parallel) | — | 993.010 | — | 1.792 |
| PyTorch (shifted stencil) | — | 16,341.721 | — | 14.914 |
| JAX (jit shifted stencil) | — | 3,312.223 | — | 4.022 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.375 | 861.659 | 1.867 | 1.618 |
| Parakeet (online parfor, O(N) mem) | 846.846 | 1,085.194 | 1.229 | 1.611 |
| PyTorch (CUDA eager) | 46.340 | — | 0.229 | — |
| PyTorch (CUDA torch.compile) | 15.969 | — | 18.226 | — |
| JAX (CUDA jit) | 12.405 | — | 4.106 | — |
| SciPy (cdist + logsumexp) | — | 21,372.056 | — | 21.200 |
| Numba (parallel online) | — | 985.554 | — | 3.014 |
| PyTorch (cdist + logsumexp) | — | 3,015.334 | — | 3.142 |
| JAX (jit + logsumexp) | — | 1,189.041 | — | 1.230 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.897 | 600.537 | 0.225 | 0.781 |
| Parakeet (NumPy vectorized) | 12.430 | 623.174 | 0.472 | 1.046 |
| PyTorch (CUDA eager) | 871.158 | — | 0.876 | — |
| JAX (CUDA jit) | 34.535 | — | 0.155 | — |
| NumPy (vectorized RK4) | — | 40,164.927 | — | 39.767 |
| Numba (parallel) | — | 586.239 | — | 1.411 |
| PyTorch (vectorized RK4) | — | 8,972.614 | — | 8.293 |
| JAX (jit + fori_loop) | — | 5,336.784 | — | 5.540 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 812.221 | 839.818 | 1.365 | 1.192 |
| Parakeet (par.value_and_grad) | 67.720 | 2,519.494 | 0.703 | 2.948 |
| Parakeet (closed-form grad) | 67.773 | 2,422.286 | 0.592 | 2.588 |
| PyTorch (CUDA autograd) | 35.007 | — | 0.119 | — |
| JAX (CUDA jit + value_and_grad) | 31.097 | — | 0.414 | — |
| NumPy (vectorized GD) | — | 2,762.106 | — | 2.701 |
| Numba (parallel) | — | 144.919 | — | 1.486 |
| PyTorch (autograd GD) | — | 4,059.824 | — | 4.776 |
| JAX (jit + value_and_grad) | — | 3,787.740 | — | 4.182 |
| scikit-learn (L-BFGS solver) | — | 608.651 | — | 0.572 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.250 | 27.784 | 0.275 | 0.709 |
| JAX (sorted segment sum) | 6.545 | — | 0.145 | — |
| Parakeet (comprehension) | Not run on this backend | 22.802 | — | 0.290 |
| Parakeet (loop, 1T) | Not run on this backend | 25.591 | — | 0.313 |
| SciPy (scipy.sparse CSR) | — | 53.403 | — | 0.062 |
| Numba (parallel) | — | 16.525 | — | 1.093 |
| PyTorch (sparse CSR mm) | — | 19.147 | — | 0.064 |
| JAX (jit segment_sum) | — | 213.168 | — | 0.415 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.021 | 1.741 | 0.304 | 0.248 |
| JAX (batched anti-diagonals) | 3.698 | — | 0.126 | — |
| Parakeet (loop, 1T) | Not run on this backend | 26.690 | — | 0.256 |
| Numba (parallel) | — | 0.863 | — | 0.929 |
| NumPy (anti-diagonal batched) | — | 1,010.392 | — | 1.014 |
| PyTorch (anti-diagonal batched) | — | 175.111 | — | 0.190 |
| JAX (vmap + lax.scan) | — | 51.486 | — | 0.377 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.330 | 2.381 | 0.338 | 0.276 |
| JAX (jit + lax.scan) | 2.938 | 35.878 | 0.113 | 0.232 |
| NumPy (batched vectorized) | — | 381.776 | — | 0.374 |
| Numba (parallel) | — | 1.617 | — | 1.453 |
| PyTorch (batched vectorized) | — | 80.163 | — | 0.082 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.178 | 4.036 | 0.398 | 2.294 |
| Parakeet (par.map) | 0.178 | Not run on this backend | 0.233 | — |
| Parakeet (comprehension) | 0.182 | 4.050 | 0.220 | 0.192 |
| PyTorch (torch.compile) | 0.128 | — | 2.276 | — |
| PyTorch (eager) | 0.662 | — | 0.052 | — |
| JAX (jit) | 0.303 | — | 0.143 | — |
| Parakeet (par operators) | Not run on this backend | 3.784 | — | 0.197 |
| Parakeet (loop, 1T) | Not run on this backend | 3.824 | — | 0.186 |
| NumPy (broadcast) | — | 116.835 | — | 0.142 |
| Numba (parallel) | — | 1.869 | — | 1.075 |
| Numba (1T) | — | 83.747 | — | 0.336 |
| PyTorch (CPU) | — | 988.132 | — | 1.176 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.155 | Not run on this backend | 0.195 | — |
| Parakeet (comprehension) | 0.155 | 3.609 | 0.220 | 0.177 |
| JAX (jit) | 4.314 | — | 0.110 | — |
| Parakeet (par operators) | Not run on this backend | 3.577 | — | 0.187 |
| Parakeet (loop, 1T) | Not run on this backend | 85.189 | — | 0.231 |
| NumPy (vectorized) | — | 1,298.294 | — | 0.957 |
| Numba (parallel) | — | 5.962 | — | 0.624 |
| Numba (1T) | — | 80.927 | — | 0.290 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.381 | Not run on this backend | 0.422 | — |
| Parakeet (NumPy) | 0.382 | 1.242 | 0.393 | 0.223 |
| Parakeet (comprehension) | 0.378 | 1.418 | 0.399 | 0.230 |
| PyTorch (torch.compile) | 0.477 | — | 0.985 | — |
| JAX (jit) | 0.437 | — | 1.688 | — |
| Parakeet (par operators) | Not run on this backend | 1.319 | — | 0.218 |
| Parakeet (loop, 1T) | Not run on this backend | 17.949 | — | 0.295 |
| NumPy (broadcast) | — | 915.116 | — | 0.918 |
| Numba (parallel) | — | 1.776 | — | 0.522 |
| PyTorch (broadcast) | — | 249.537 | — | 0.321 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.481 | 6.398 | 0.315 | 0.335 |
| Parakeet (par.parfor) | 0.462 | Not run on this backend | 0.254 | — |
| Parakeet (comprehension) | 0.639 | 12.722 | 0.360 | 0.333 |
| PyTorch (torch.compile) | 0.277 | — | 2.599 | — |
| JAX (jit) | 2.071 | — | 0.067 | — |
| Parakeet (par operators) | Not run on this backend | 10.590 | — | 0.290 |
| Parakeet (loop, 1T) | Not run on this backend | 16.383 | — | 0.254 |
| NumPy (slicing) | — | 25.779 | — | 0.026 |
| Numba (parallel) | — | 1.892 | — | 0.515 |
| PyTorch (conv2d) | — | 48.921 | — | 0.098 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.428 | Not run on this backend | 0.368 | — |
| JAX (associative_scan) | 0.783 | — | 1.244 | — |
| Parakeet (parallel scan) | Not run on this backend | 11.668 | — | 0.245 |
| Parakeet (SciPy lfilter) | Not run on this backend | 11.152 | — | 0.448 |
| Parakeet (1T) | Not run on this backend | 28.337 | — | 0.194 |
| SciPy (lfilter) | — | 59.788 | — | 0.060 |
| Numba (1T) | — | 21.666 | — | 0.152 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.450 | 15.290 | 0.670 | 0.472 |
| Parakeet (comprehension) | 1.507 | 15.680 | 0.620 | 0.486 |
| PyTorch (torch.compile) | 0.364 | — | 1.639 | — |
| JAX (jit) | 0.805 | — | 0.400 | — |
| Parakeet (loop, 1T) | Not run on this backend | 79.632 | — | 0.377 |
| NumPy (matmul + add.at) | — | 119.062 | — | 0.118 |
| Numba (parallel) | — | 8.578 | — | 2.941 |
| PyTorch (cdist + scatter) | — | 212.266 | — | 0.204 |
| scikit-learn (KMeans, 1 iter) | — | 44.983 | — | 0.095 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.1/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.365 | Not run on this backend | 0.403 | — |
| Parakeet (Biotite sequences to score) | 14.345 | 3.815 | 0.552 | 0.438 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.935 | — | 0.319 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.461 | — | 0.489 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.191 | — | 0.437 |
| Biopython (C PairwiseAligner) | — | 14.382 | — | 0.016 |
| Biotite (Cython align_optimal) | — | 22.666 | — | 0.025 |
| parasail (C SIMD) | — | 12.178 | — | 0.012 |
| Numba (parallel) | — | 0.351 | — | 1.258 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.837 | Not run on this backend | 0.655 | — |
| Parakeet (list[str] to result) | 4.176 | 2.060 | 0.498 | 0.306 |
| Parakeet (pandas Arrow strings to result) | 4.287 | 1.386 | 0.280 | 0.294 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.705 | — | 0.684 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.520 | — | 0.236 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.846 | — | 0.224 |
| edlib (C++ Myers) | — | 6.856 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.729 | — | 0.005 |
| Numba (parallel) | — | 0.137 | — | 2.209 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.294 | Not run on this backend | 1.334 | — |
| PyTorch (torch.compile float32) | 0.745 | — | 2.123 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 24.741 | — | 1.892 |
| Parakeet (tiled, 1T) | Not run on this backend | 53.563 | — | 0.422 |
| Parakeet (naive loop, 1T) | Not run on this backend | 55.618 | — | 0.214 |
| RDKit (C++ BulkTanimoto) | — | 293.041 | — | 0.290 |
| Numba (parallel) | — | 1.784 | — | 0.814 |
| SciPy (cdist jaccard) | — | 7,400.724 | — | 7.401 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.041 | Not run on this backend | 3.775 | — |
| Parakeet (comprehension) | 1.044 | Not run on this backend | 3.848 | — |
| Parakeet (Biotite atoms to result) | 1.618 | Not run on this backend | 3.874 | — |
| PyTorch (batched SVD) | 1.557 | 6.636 | 0.667 | 0.093 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.899 | — | 2.709 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.028 | — | 2.440 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.043 | — | 1.831 |
| NumPy (batched SVD) | — | 25.896 | — | 0.026 |
| Biotite (batched f32) | — | 25.014 | — | 0.026 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.760 | — | 2.585 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.348 | Not run on this backend | 0.232 | — |
| PyTorch (scatter_add) | 0.816 | — | 0.026 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 25.545 | — | 0.296 |
| Parakeet (scatter, 1T) | Not run on this backend | 25.921 | — | 0.212 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.655 | — | 0.202 |
| NumPy (6× bincount) | — | 48.876 | — | 0.054 |
| Numba (1T) | — | 7.915 | — | 0.335 |
| Numba (parallel) | — | 59.023 | — | 3.112 |
| PyTorch (scatter) | — | 27.648 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.115 | 2.273 | 0.519 | 0.385 |
| Parakeet (par.parfor) | 0.118 | 1.115 | 0.315 | 0.272 |
| Parakeet (NumPy) | 0.348 | 6.607 | 1.154 | 1.509 |
| Parakeet (Biotite atoms to result) | 1.540 | Not run on this backend | 3.577 | — |
| PyTorch (torch.compile) | 0.075 | — | 1.349 | — |
| JAX (jit) | 0.271 | — | 0.328 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.688 | — | 0.251 |
| NumPy (broadcast) | — | 35.417 | — | 0.038 |
| Biotite (dihedral) | — | 41.741 | — | 0.044 |
| Numba (parallel) | — | 0.368 | — | 0.896 |
| PyTorch (vectorized) | — | 10.883 | — | 0.013 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.489 | — | 4.335 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.464 | Not run on this backend | 0.381 | — |
| Parakeet (filter_pairs) | 2.839 | Not run on this backend | 0.440 | — |
| Parakeet (Biotite atoms to result) | 5.094 | 3.861 | 0.341 | 0.297 |
| PyTorch (cdist + nonzero) | 0.837 | — | 0.033 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.289 | — | 0.803 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.117 | — | 0.265 |
| Parakeet (par.filter_pairs) | Not run on this backend | 3.056 | — | 0.252 |
| Parakeet (loop, 1T) | Not run on this backend | 17.389 | — | 0.263 |
| SciPy (cKDTree.query_pairs) | — | 5.570 | — | 0.006 |
| Biotite (CellList) | — | 8.098 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 1.381 | — | 1.280 |
| SciPy (cdist full matrix) | — | 108.664 | — | 0.112 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 84.853 | 118.314 | 0.599 | 0.557 |
| Parakeet (FASTQ text pairs to result) | 134.494 | 141.729 | 0.608 | 0.544 |
| Parakeet (read comprehension) | Not run on this backend | 120.969 | — | 0.644 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 235.613 | — | 0.606 |
| Numba (parallel rolling) | — | 502.060 | — | 4.099 |
| Biotite (KmerAlphabet) | — | 6,074.643 | — | 9.251 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.825 | Not run on this backend | 1.077 | — |
| Parakeet (list[str] to result) | 7.606 | 3.666 | 0.233 | 0.197 |
| Parakeet (packed, multicore) | Not run on this backend | 1.085 | — | 0.571 |
| Parakeet (packed, 1T) | Not run on this backend | 9.070 | — | 0.472 |
| Numba (same unitig scoring, parallel) | — | 0.315 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.793 | Not run on this backend | 0.759 | — |
| Parakeet (list[str] to abundance) | 44.268 | 54.900 | 0.962 | 0.825 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.670 | — | 0.716 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 140.579 | — | 0.696 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 78.622 | — | 0.618 |
| Numba (parallel EC + EM) | — | 11.453 | — | 4.404 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.500 | 4.025 | 1.842 | 1.001 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.162 | — | 1.679 |
| Parakeet (1T) | Not run on this backend | 25.505 | — | 0.029 |
| Numba (parallel, 32T) | — | 14.313 | — | 12.410 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,959.659 | — | 1.964 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.348 | 1.834 | 0.674 | 0.661 |
| Parakeet (pandas, dense keys) | 1.378 | 2.105 | 0.396 | 0.885 |
| Parakeet (SeriesGroupBy .agg) | 1.359 | 2.189 | 0.265 | 0.527 |
| Parakeet (pandas, dynamic keys) | 8.898 | 14.080 | 0.739 | 0.994 |
| Parakeet (direct pd.DataFrame) | 9.188 | 14.623 | 0.527 | 1.087 |
| pandas (eager) | — | 22.842 | — | 0.032 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 19.127 | 24.705 | 0.890 | 1.297 |
| Parakeet (direct pd.DataFrame) | 19.339 | 24.817 | 0.711 | 1.362 |
| pandas (eager) | — | 38.778 | — | 0.035 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.960 | 19.398 | 0.538 | 1.003 |
| Parakeet (direct pd.DataFrame) | 15.832 | 21.923 | 0.493 | 0.719 |
| pandas (eager) | — | 8.270 | — | 0.014 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.022 | 1.744 | 0.243 | 0.323 |
| Parakeet (direct pd.DataFrame) | 1.648 | 2.573 | 0.171 | 0.246 |
| pandas (eager) | — | 4.819 | — | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.259 | 1.809 | 0.264 | 0.496 |
| Parakeet (direct pd.Series) | 6.195 | 1.903 | 0.179 | 0.259 |
| pandas (eager) | — | 22.471 | — | 0.034 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.748 | 5.225 | 0.478 | 0.524 |
| Parakeet (direct pd.Series) | 10.889 | 5.427 | 0.341 | 0.353 |
| pandas (eager) | — | 40.096 | — | 0.029 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.081 | 1.723 | 0.297 | 0.505 |
| Parakeet (direct pd.Series Arrow) | 1.326 | 2.206 | 0.190 | 0.264 |
| pandas (eager, object str) | — | 17.217 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 17.741 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.811 | 10.020 | 0.385 | 0.605 |
| Parakeet (direct pd.Series Float64) | 7.693 | 10.456 | 0.287 | 0.370 |
| pandas (eager) | — | 26.970 | — | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.298 | 2.867 | 0.235 | 0.328 |
| Parakeet (direct pd.DataFrame) | 1.663 | 3.595 | 0.169 | 0.289 |
| pandas (eager) | — | 24.120 | — | 0.033 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.982 | 0.308 | 0.182 | 0.210 |
| Python class + NumPy (eager) | — | 1.383 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.605 | 2.376 | 0.157 | 0.162 |
| Parakeet (Alphabet LUT) | 1.655 | 1.053 | 0.159 | 0.166 |
| Parakeet (loop) | 1.186 | Not run on this backend | 0.161 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.519 | — | 0.209 |
| NumPy (broadcast) | — | 15.505 | — | 0.014 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 15.037 | 1.526 | 1.001 | 1.236 |
| pandas (eager) | — | 0.386 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.051 | 0.834 | 0.215 | 0.223 |
| pandas (eager) | — | 0.937 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.393 | 2.022 | 0.241 | 0.278 |
| pandas (eager) | — | 5.814 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.070 | 1.800 | 0.269 | 0.392 |
| pandas (eager) | — | 5.507 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.408 | 0.755 |
| Parakeet (comprehension) | 0.412 | 0.363 |
| Parakeet (par.* combinators) | 0.382 | 0.359 |
| Parakeet (par.map) | 0.426 | 0.357 |
| Parakeet (for loop) | 0.365 | 0.369 |
| Numba (parallel) | 0.053 | 1.089 |
| Faiss (IndexFlatL2) | 0.073 | 0.006 |
| SciPy (cKDTree) | 9.307 | 0.094 |
| scikit-learn (brute) | 1.099 | 0.019 |
| PyKeOps | 0.079 | 6.465 |
| PyTorch (cdist) | 196.421 | 0.236 |
| NumPy | 8.893 | 0.015 |
| JAX jit (blocked GEMM) | 0.699 | 0.209 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.271 | 0.354 |
| Parakeet (par.nn helpers) | 1.053 | 0.241 |
| Parakeet (comprehension) | 1.220 | 0.276 |
| Parakeet (par.* combinators) | 1.156 | 0.241 |
| Parakeet (for loop) | 1.058 | 0.259 |
| Numba (parallel) | 0.114 | 1.640 |
| PyKeOps | 0.193 | 6.252 |
| SciPy (cdist) | 1.252 | 0.009 |
| PyTorch (cdist) | 200.672 | 0.211 |
| NumPy | 9.854 | 0.011 |
| JAX jit (blocked GEMM) | 1.431 | 0.108 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.611 | 0.003 |
| Parakeet (comprehension) | 1.579 | 0.002 |
| Parakeet (par.* combinators) | 1.380 | 0.002 |
| Parakeet (par.map) | 1.635 | 0.002 |
| Parakeet (for loop) | 1.471 | 0.002 |
| Numba (parallel) | 2.733 | 0.004 |
| Faiss (IndexFlatL2) | 0.736 | 0.003 |
| SciPy (cKDTree) | 14.021 | 0.017 |
| scikit-learn (brute) | 17.543 | 0.018 |
| PyKeOps | 2.179 | 0.006 |
| PyTorch (cdist) | 192.755 | 0.218 |
| NumPy | 236.884 | 0.244 |
| JAX jit (blocked GEMM) | 4.954 | 0.086 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.933 | 0.005 |
| Parakeet (par.nn helpers) | 3.945 | 0.005 |
| Parakeet (comprehension) | 3.975 | 0.005 |
| Parakeet (par.* combinators) | 3.947 | 0.005 |
| Parakeet (for loop) | 4.338 | 0.005 |
| Numba (parallel) | 3.985 | 0.005 |
| PyKeOps | 4.159 | 0.008 |
| SciPy (cdist) | 88.501 | 0.081 |
| PyTorch (cdist) | 225.443 | 0.249 |
| NumPy | 297.838 | 0.270 |
| JAX jit (blocked GEMM) | 12.299 | 0.108 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.954 | 0.442 |
| Parakeet (par.nn helpers) | 1.702 | 0.422 |
| Parakeet (par.* combinators) | 1.637 | 0.507 |
| PyTorch SDPA | 512.279 | 0.507 |
| NumPy | 7.271 | 0.027 |
| JAX jit (causal SDPA) | 2.995 | 0.111 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.374 | 0.307 |
| Parakeet (par.nn helpers) | 1.310 | 0.293 |
| Parakeet (par.* combinators) | 1.238 | 0.335 |
| PyTorch (cross_entropy) | 0.509 | 0.006 |
| NumPy | 3.841 | 0.004 |
| JAX jit (blocked logsumexp) | 3.527 | 0.168 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.681 | 0.295 |
| Parakeet (comprehension) | 0.754 | 0.288 |
| Parakeet (NumPy broadcast) | 0.813 | 0.288 |
| Parakeet (for loop) | 0.688 | 0.541 |
| Numba (parallel) | 0.110 | 2.075 |
| Numba (serial) | 0.282 | 0.360 |
| PyTorch (scatter_add) | 0.427 | 0.001 |
| NumPy | 0.682 | 0.001 |
| JAX jit (segment sum) | 0.774 | 0.103 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.1 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`e3d0296081cc`](https://github.com/iskandr/parakeet/commit/e3d0296081ccc442c060d0dcebd26e0fb552e297).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.1/benchmarks)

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
| Parakeet (planned) | 0.128 | 0.562 | 0.648 | 0.508 |
| Parakeet (source order) | 0.123 | 0.469 | 0.262 | 0.159 |
| JAX jit (factored) | 0.161 | 0.906 | 0.155 | 0.117 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.077 | 0.408 | 0.456 | 0.183 |
| Parakeet (source order) | 0.816 | 0.307 | 0.351 | 0.157 |
| JAX jit (factored) | 0.159 | 0.187 | 0.135 | 0.073 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.079 | 0.295 | 0.458 | 0.192 |
| Parakeet (source order) | 0.897 | 0.878 | 0.371 | 0.178 |
| JAX jit (factored) | 0.166 | 0.519 | 0.088 | 0.061 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.207 | 0.910 | 0.896 | 0.194 |
| Parakeet (separate projections) | 0.207 | 0.914 | 1.238 | 0.169 |
| JAX jit (factored) | 0.309 | 2.896 | 3.293 | 0.066 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.078 | Not run on this backend | 0.184 | — |
| Parakeet (NVRTC) | 0.077 | Not run on this backend | 0.077 | — |
| JAX jit | 0.163 | 0.815 | 0.075 | 0.015 |
| Parakeet (CPU) | Not run on this backend | 0.134 | — | 0.217 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.261 | 3.436 | 0.663 | 0.718 |
| JAX jit (sorted segment reductions) | 0.461 | 5.307 | 0.303 | 0.418 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.371 | 1.831 | 0.305 | 0.272 |
| JAX jit (rolling hyperplane JVP) | 3.166 | 7.308 | 0.122 | 0.287 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.459 | 1.504 | 0.505 | 0.591 |
| JAX jit (rolling hyperplanes) | 2.689 | 3.882 | 0.173 | 0.291 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.795 | 1.539 | 0.433 | 0.570 |
| Parakeet (Arrow input) | 4.735 | 7.867 | 0.212 | 0.198 |
| pandas Categorical | — | 0.053 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.075 | 1.889 | 0.175 | 0.160 |
| JAX jit (static dictionary) | 0.181 | 0.442 | 0.071 | 0.093 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.108 | 0.987 | 0.351 | 0.502 |
| JAX jit (packed gather) | 0.218 | 0.901 | 0.088 | 0.096 |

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
| Parakeet | 0.267 | 1.734 | 1.865 | 0.237 |
| PyTorch matmul | 0.026 | 68.207 | 0.166 | 0.068 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.255 | 2.166 | 1.259 | 0.239 |
| PyTorch matmul | 0.029 | 6.885 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.259 | 1.470 | 1.737 | 0.223 |
| PyTorch matmul | 0.022 | 73.299 | 0.130 | 0.070 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.288 | 1.237 | 1.149 | 0.229 |
| PyTorch matmul | 0.029 | 8.162 | 0.001 | 0.008 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.058 | 10.156 | 0.005 | 0.412 |
| PyTorch eager | 0.207 | 15.184 | 0.001 | 0.006 |
| torch.compile | 0.219 | 0.494 | 1.085 | 2.023 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.812 | 73.625 | 7.655 | 8.123 |
| PyTorch eager | 3.288 | 41.520 | 0.004 | 0.045 |
| torch.compile | 1.565 | 15.545 | 3.281 | 4.665 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.285 | 1.444 | 1.989 | 0.821 |
| PyTorch eager | 0.046 | 4.776 | 0.079 | 0.046 |
| torch.compile | 0.057 | 0.251 | 2.518 | 5.898 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.334 | 2.237 | 2.573 | 0.787 |
| xarray with CuPy | 0.380 | — | 0.203 | — |
| xarray with NumPy | — | 4.626 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.756 | 2.301 | 0.514 | 1.915 |
| xarray with CuPy | 0.630 | — | 0.104 | — |
| xarray with NumPy | — | 9.428 | — | 0.017 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.188 | 2.937 | 0.365 | 0.315 |
| CuPy sparse | 0.387 | — | 7.329 | — |
| SciPy sparse | — | 7.117 | — | 0.011 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.308 | 1.626 | 0.399 | 0.353 |
| CuPy | 1.032 | — | 4.818 | — |
| Parakeet (Arrow batch to result) | 1.428 | 2.573 | 0.002 | 0.002 |
| NumPy | — | 0.527 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 9.419 | 16.026 | 2.991 | 0.977 |
| CuPy | 0.636 | — | 0.901 | — |
| NumPy | — | 3.952 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.179 | 0.665 | 1.266 | 0.965 |
| CuPy | 0.517 | — | 1.443 | — |
| NumPy | — | 8.000 | — | 0.007 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.271 | 0.821 | 0.509 | 0.543 |
| CuPy | 0.270 | — | 0.907 | — |
| NumPy | — | 0.711 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.114 | 0.727 | 1.055 | 0.454 |
| CuPy | 0.167 | — | 0.254 | — |
| NumPy | — | 0.479 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.281 | 1.718 | 0.668 | 0.782 |
| CuPy | 0.461 | — | 0.078 | — |
| NumPy | — | 1.254 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.122 | 0.553 | 0.761 | 0.258 |
| CuPy | 0.066 | — | 0.221 | — |
| NumPy | — | 0.428 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.168 | 0.378 | 0.181 | 0.169 |
| RDKit bulk (CPU) | 0.022 | 0.032 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.139 | 8.829 | 0.007 | 0.009 |
| RDKit parse and bulk (CPU) | 3.939 | 5.180 | 0.004 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.1/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.120 | 0.925 | 0.477 | 0.618 |
| JAX ragged_dot | 0.256 | 6.285 | 2.272 | 0.161 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.130 | 0.532 | 0.193 | 0.207 |
| CuPy | 0.236 | — | 0.516 | — |
| NumPy | — | 1.678 | — | 0.004 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.103 | 0.297 | 0.175 | 0.180 |
| CuPy | 0.141 | — | 0.148 | — |
| NumPy | — | 0.946 | — | 0.001 |

<!-- end measurements -->
