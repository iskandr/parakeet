# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.10 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.10) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.901 | 465.331 | 1.137 | 1.152 |
| Parakeet (comprehension) | 29.916 | 487.310 | 0.305 | 0.786 |
| Parakeet (par.* combinators) | 31.674 | 441.602 | 0.790 | 0.765 |
| Parakeet (par.map) | 29.869 | 477.439 | 0.341 | 0.824 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.436 | — | 0.270 | — |
| torch.compile | 17.998 | — | 6.036 | — |
| torch.compile (broadcast) | 75.469 | — | 6.863 | — |
| JAX jit | 130.967 | — | 0.365 | — |
| JAX jit (blocked GEMM) | 24.505 | 835.972 | 2.477 | 0.947 |
| Faiss (IndexFlatL2) | 16.543 | 64.682 | 0.091 | 0.073 |
| PyKeOps | 43.034 | 1,004.113 | 0.164 | 6.098 |
| Numba (parallel) | — | 1,248.396 | — | 2.171 |
| SciPy (cKDTree) | — | 2,503.916 | — | 2.824 |
| scikit-learn (brute) | — | 7,983.714 | — | 7.642 |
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
| Parakeet (NumPy style) · untiled | 8.910 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.494 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.984 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.551 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.337 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.592 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.537 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.607 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.929 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.874 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.957 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.803 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.741 | 1,895.178 | 2.034 | 2.165 |
| Parakeet (par.nn helpers) | 69.204 | 1,922.562 | 0.337 | 2.112 |
| Parakeet (comprehension) | 69.161 | 1,897.534 | 1.076 | 2.089 |
| Parakeet (par.* combinators) | 68.768 | 1,831.767 | 0.330 | 2.046 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.871 | — | 0.089 | — |
| torch.compile | 34.999 | — | 3.903 | — |
| torch.compile (broadcast) | 92.786 | — | 3.285 | — |
| JAX jit | 148.779 | — | 7.363 | — |
| JAX jit (blocked GEMM) | 48.986 | 3,444.556 | 1.467 | 3.970 |
| PyKeOps | 46.904 | 1,900.983 | 0.139 | 6.412 |
| Numba (parallel) | — | 1,898.461 | — | 3.286 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.963 | 297.162 | 2.942 | 0.685 |
| Parakeet (par.nn helpers) | 19.974 | 295.235 | 0.254 | 0.640 |
| Parakeet (par.* combinators) | 14.807 | 300.794 | 2.837 | 0.733 |
| CuPy | 123.110 | — | 5.280 | — |
| PyTorch SDPA | 13.159 | 99,972.529 | 0.065 | 95.945 |
| torch.compile | 13.390 | — | 0.114 | — |
| JAX jit | 22.473 | — | 3.622 | — |
| JAX jit (causal SDPA) | 22.534 | 1,538.837 | 0.535 | 1.703 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 14.323 | 4.224 | 0.488 | 0.262 |
| Parakeet (comprehension) | 13.473 | 4.230 | 0.418 | 0.273 |
| Parakeet (NumPy broadcast) | 13.357 | 3.910 | 0.313 | 0.267 |
| Parakeet (for loop) | 13.383 | 4.387 | 0.320 | 0.254 |
| CuPy | 26.349 | — | 0.924 | — |
| PyTorch (scatter_add) | 26.329 | 50.486 | 0.065 | 0.059 |
| torch.compile | 13.225 | — | 1.007 | — |
| JAX jit | 16.087 | — | 0.175 | — |
| JAX jit (segment sum) | 25.425 | 53.172 | 0.159 | 0.146 |
| Numba (parallel) | — | 8.549 | — | 2.179 |
| Numba (serial) | — | 33.007 | — | 0.308 |
| NumPy | — | 90.821 | — | 0.115 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 110.939 | Not run on this backend | 1.602 | — |
| Parakeet (BFS->DFS, CUDA) | 117.732 | Not run on this backend | 1.246 | — |
| XGBoost (CUDA hist, 1 tree) | 10.965 | — | 0.081 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 12.977 | — | 0.746 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 9.961 | — | 0.868 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 12.688 | — | 0.702 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 8.089 | — | 0.998 |
| scikit-learn (HistGB) | — | 52.725 | — | 0.077 |
| LightGBM (1 tree) | — | 3.453 | — | 0.026 |
| XGBoost (hist, 1 tree) | — | 2.294 | — | 0.012 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 70.067 | Not run on this backend | 0.080 | — |
| Parakeet (BFS->DFS, CUDA) | 75.050 | Not run on this backend | 0.077 | — |
| XGBoost (CUDA hist, 1 tree) | 11.986 | — | 0.037 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 5.198 | — | 0.006 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.326 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 5.559 | — | 0.006 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.766 | — | 0.004 |
| scikit-learn (HistGB) | — | 35.472 | — | 0.058 |
| LightGBM (1 tree) | — | 4.817 | — | 0.020 |
| XGBoost (hist, 1 tree) | — | 2.397 | — | 0.007 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.860 | 1,413.307 | 2.034 | 1.403 |
| Parakeet (par.nn helpers) | 37.876 | 1,581.584 | 0.244 | 1.825 |
| Parakeet (par.* combinators) | 37.719 | 1,477.515 | 0.587 | 1.627 |
| CuPy | 75.127 | — | 0.682 | — |
| PyTorch (cross_entropy) | 21.382 | 809.916 | 0.022 | 0.924 |
| torch.compile | 12.556 | — | 1.898 | — |
| JAX jit | 16.550 | — | 4.909 | — |
| JAX jit (blocked logsumexp) | 21.805 | 1,269.845 | 0.870 | 1.490 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.123 | 29.807 | 0.461 | 0.163 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.325 | 28.738 | 9.438 | 5.760 | 7.7e-08 | 9.9e-08 | 123 |
| Parakeet par.nn.Module FP32 | 2.410 | 27.528 | 4.864 | 5.200 | 7.5e-08 | 9.6e-08 | 98 |
| Parakeet NumPy functional TF32 | 2.273 | Not run on this backend | 7.825 | — | 7.3e-05 | — | 109 |
| Parakeet par.nn.Module TF32 | 1.946 | Not run on this backend | 4.803 | — | 7.3e-05 | — | 98 |
| torch.compile FP32 | 3.053 | 48.793 | 13.380 | 26.610 | 6.7e-08 | 6.4e-08 | — |
| torch.compile TF32 | 3.160 | — | 4.799 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 3.264 | — | 8.222 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.032 | 22.587 | 18.549 | 0.962 | 1.2e-07 | 1e-07 | — |
| JAX jit TF32 | 1.560 | — | 6.164 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 14.532 | 138.945 | 0.088 | 0.403 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 15.224 | 387.751 | 8.777 | 11.950 | 2.1e-07 | 2.2e-07 | 202 |
| Parakeet par.nn.Module FP32 | 13.235 | 365.435 | 6.207 | 8.848 | 2e-07 | 2e-07 | 183 |
| Parakeet NumPy functional TF32 | 6.220 | Not run on this backend | 6.501 | — | 7.8e-05 (1 outlier leaf) | — | 202 |
| Parakeet par.nn.Module TF32 | 6.766 | Not run on this backend | 4.571 | — | 7.8e-05 (1 outlier leaf) | — | 183 |
| torch.compile FP32 | 8.389 | 131.859 | 10.171 | 9.302 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.129 | — | 7.869 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.243 | — | 8.318 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.657 | 190.554 | 28.087 | 0.915 | 1.7e-07 | 1.8e-07 | — |
| JAX jit TF32 | 5.835 | — | 9.115 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.900 | 853.339 | 0.136 | 1.469 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 55.899 | 1,366.374 | 9.027 | 15.752 | 1.8e-07 | 1.6e-07 | 295 |
| Parakeet par.nn.Module FP32 | 53.798 | 1,393.451 | 8.529 | 15.960 | 1.7e-07 | 1.5e-07 | 268 |
| Parakeet NumPy functional TF32 | 23.274 | Not run on this backend | 6.270 | — | 8.1e-05 (5 outlier leaves) | — | 289 |
| Parakeet par.nn.Module TF32 | 23.459 | Not run on this backend | 5.554 | — | 8.2e-05 (4 outlier leaves) | — | 262 |
| torch.compile FP32 | 44.336 | 871.020 | 13.493 | 13.119 | 1.8e-07 | 1e-07 | — |
| torch.compile TF32 | 16.154 | — | 10.938 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.731 | — | 10.877 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.823 | 1,024.177 | 31.177 | 1.947 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.483 | — | 10.366 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.10/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.079 | 0.585 |
| Parakeet TF32 PTX | 6.077 | 17.253 |
| Parakeet TF32 NVRTC | 6.169 | 12.021 |
| Parakeet TF32 nvcc | 6.622 | 11.666 |
| torch.compile FP32 | 8.794 | 1.757 |
| torch.compile TF32 | 4.825 | 0.604 |
| torch.compile SDPA TF32 | 5.308 | 0.553 |
| JAX jit FP32 | 10.936 | 30.826 |
| JAX jit TF32 | 5.181 | 8.809 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.647 | 970.173 | 0.539 | 2.757 |
| Parakeet (2D comprehension) | 24.782 | 870.282 | 0.302 | 1.044 |
| PyTorch (CUDA eager) | 301.522 | — | 0.362 | — |
| PyTorch (CUDA torch.compile) | 19.785 | — | 106.458 | — |
| JAX (CUDA jit) | 29.599 | — | 5.529 | — |
| Numba (parallel) | — | 929.175 | — | 1.643 |
| PyTorch (shifted stencil) | — | 13,460.064 | — | 12.701 |
| JAX (jit shifted stencil) | — | 1,571.545 | — | 2.275 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 28.096 | 903.868 | 2.224 | 1.553 |
| Parakeet (online parfor, O(N) mem) | 855.582 | 1,097.542 | 1.293 | 1.569 |
| PyTorch (CUDA eager) | 46.342 | — | 0.234 | — |
| PyTorch (CUDA torch.compile) | 16.123 | — | 23.259 | — |
| JAX (CUDA jit) | 12.268 | — | 4.258 | — |
| SciPy (cdist + logsumexp) | — | 11,499.833 | — | 10.926 |
| Numba (parallel online) | — | 906.332 | — | 2.542 |
| PyTorch (cdist + logsumexp) | — | 2,353.598 | — | 2.549 |
| JAX (jit + logsumexp) | — | 954.725 | — | 1.151 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.890 | 520.898 | 0.256 | 0.676 |
| Parakeet (NumPy vectorized) | 12.510 | 551.695 | 0.538 | 0.880 |
| PyTorch (CUDA eager) | 871.135 | — | 0.872 | — |
| JAX (CUDA jit) | 34.711 | — | 0.182 | — |
| NumPy (vectorized RK4) | — | 29,356.732 | — | 31.541 |
| Numba (parallel) | — | 522.613 | — | 1.226 |
| PyTorch (vectorized RK4) | — | 7,746.487 | — | 7.233 |
| JAX (jit + fori_loop) | — | 4,258.647 | — | 4.722 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 816.392 | 129.335 | 1.427 | 0.488 |
| Parakeet (par.value_and_grad) | 67.984 | 797.574 | 0.789 | 1.158 |
| Parakeet (closed-form grad) | 68.192 | 736.494 | 0.657 | 0.980 |
| PyTorch (CUDA autograd) | 34.996 | — | 0.127 | — |
| JAX (CUDA jit + value_and_grad) | 31.031 | — | 0.473 | — |
| NumPy (vectorized GD) | — | 650.095 | — | 0.583 |
| Numba (parallel) | — | 101.871 | — | 1.142 |
| PyTorch (autograd GD) | — | 4,953.920 | — | 4.630 |
| JAX (jit + value_and_grad) | — | 2,940.275 | — | 2.932 |
| scikit-learn (L-BFGS solver) | — | 230.944 | — | 0.286 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.234 | 21.906 | 0.327 | 0.727 |
| JAX (sorted segment sum) | 6.620 | — | 0.170 | — |
| Parakeet (comprehension) | Not run on this backend | 17.622 | — | 0.271 |
| Parakeet (loop, 1T) | Not run on this backend | 22.563 | — | 0.325 |
| SciPy (scipy.sparse CSR) | — | 45.935 | — | 0.050 |
| Numba (parallel) | — | 16.072 | — | 0.855 |
| PyTorch (sparse CSR mm) | — | 19.183 | — | 0.050 |
| JAX (jit segment_sum) | — | 148.363 | — | 0.401 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.123 | 1.527 | 0.344 | 0.231 |
| JAX (batched anti-diagonals) | 3.820 | — | 0.141 | — |
| Parakeet (loop, 1T) | Not run on this backend | 30.159 | — | 0.227 |
| Numba (parallel) | — | 0.977 | — | 0.830 |
| NumPy (anti-diagonal batched) | — | 949.197 | — | 0.969 |
| PyTorch (anti-diagonal batched) | — | 154.429 | — | 0.163 |
| JAX (vmap + lax.scan) | — | 42.266 | — | 0.319 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.317 | 2.010 | 0.389 | 0.245 |
| JAX (jit + lax.scan) | 3.006 | 36.464 | 0.142 | 0.206 |
| NumPy (batched vectorized) | — | 349.948 | — | 0.375 |
| Numba (parallel) | — | 1.497 | — | 1.376 |
| PyTorch (batched vectorized) | — | 63.021 | — | 0.054 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.215 | 3.762 | 0.452 | 1.714 |
| Parakeet (par.map) | 0.203 | Not run on this backend | 0.266 | — |
| Parakeet (comprehension) | 0.204 | 3.702 | 0.247 | 0.196 |
| PyTorch (torch.compile) | 0.134 | — | 2.696 | — |
| PyTorch (eager) | 0.663 | — | 0.057 | — |
| JAX (jit) | 0.326 | — | 0.172 | — |
| Parakeet (par operators) | Not run on this backend | 3.359 | — | 0.186 |
| Parakeet (loop, 1T) | Not run on this backend | 3.965 | — | 0.176 |
| NumPy (broadcast) | — | 59.312 | — | 0.089 |
| Numba (parallel) | — | 1.441 | — | 0.759 |
| Numba (1T) | — | 73.107 | — | 0.248 |
| PyTorch (CPU) | — | 898.955 | — | 1.046 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.182 | Not run on this backend | 0.224 | — |
| Parakeet (comprehension) | 0.174 | 3.127 | 0.246 | 0.158 |
| JAX (jit) | 4.191 | — | 0.118 | — |
| Parakeet (par operators) | Not run on this backend | 3.080 | — | 0.179 |
| Parakeet (loop, 1T) | Not run on this backend | 80.410 | — | 0.220 |
| NumPy (vectorized) | — | 847.903 | — | 0.571 |
| Numba (parallel) | — | 5.122 | — | 0.487 |
| Numba (1T) | — | 70.482 | — | 0.227 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.389 | Not run on this backend | 0.450 | — |
| Parakeet (NumPy) | 0.397 | 0.895 | 0.443 | 0.200 |
| Parakeet (comprehension) | 0.393 | 0.921 | 0.440 | 0.192 |
| PyTorch (torch.compile) | 0.483 | — | 1.108 | — |
| JAX (jit) | 0.426 | — | 1.783 | — |
| Parakeet (par operators) | Not run on this backend | 0.972 | — | 0.186 |
| Parakeet (loop, 1T) | Not run on this backend | 15.248 | — | 0.283 |
| NumPy (broadcast) | — | 751.484 | — | 0.761 |
| Numba (parallel) | — | 1.533 | — | 0.422 |
| PyTorch (broadcast) | — | 251.897 | — | 0.284 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.495 | 7.038 | 0.350 | 0.296 |
| Parakeet (par.parfor) | 0.488 | Not run on this backend | 0.283 | — |
| Parakeet (comprehension) | 0.678 | 12.463 | 0.398 | 0.285 |
| PyTorch (torch.compile) | 0.327 | — | 3.574 | — |
| JAX (jit) | 2.081 | — | 0.090 | — |
| Parakeet (par operators) | Not run on this backend | 10.518 | — | 0.239 |
| Parakeet (loop, 1T) | Not run on this backend | 12.793 | — | 0.219 |
| NumPy (slicing) | — | 20.401 | — | 0.023 |
| Numba (parallel) | — | 1.325 | — | 0.360 |
| PyTorch (conv2d) | — | 178.980 | — | 0.195 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.421 | Not run on this backend | 0.404 | — |
| JAX (associative_scan) | 0.808 | — | 1.450 | — |
| Parakeet (parallel scan) | Not run on this backend | 10.640 | — | 0.235 |
| Parakeet (SciPy lfilter) | Not run on this backend | 10.660 | — | 0.338 |
| Parakeet (1T) | Not run on this backend | 26.033 | — | 0.162 |
| SciPy (lfilter) | — | 52.726 | — | 0.053 |
| Numba (1T) | — | 18.960 | — | 0.118 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.472 | 12.183 | 0.836 | 0.435 |
| Parakeet (comprehension) | 1.491 | 11.729 | 0.711 | 0.693 |
| PyTorch (torch.compile) | 0.433 | — | 1.955 | — |
| JAX (jit) | 0.886 | — | 0.454 | — |
| Parakeet (loop, 1T) | Not run on this backend | 115.521 | — | 0.396 |
| NumPy (matmul + add.at) | — | 99.552 | — | 0.109 |
| Numba (parallel) | — | 8.466 | — | 2.368 |
| PyTorch (cdist + scatter) | — | 206.213 | — | 0.230 |
| scikit-learn (KMeans, 1 iter) | — | 44.058 | — | 0.078 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.10/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.279 | Not run on this backend | 0.482 | — |
| Parakeet (Biotite sequences to score) | 16.331 | 2.969 | 0.658 | 0.457 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.649 | — | 0.261 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.996 | — | 0.391 |
| Parakeet (traceback, 1T) | Not run on this backend | 11.923 | — | 0.459 |
| Biopython (C PairwiseAligner) | — | 13.517 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 18.535 | — | 0.021 |
| parasail (C SIMD) | — | 8.981 | — | 0.009 |
| Numba (parallel) | — | 0.304 | — | 1.094 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.897 | Not run on this backend | 0.761 | — |
| Parakeet (list[str] to result) | 4.900 | 1.657 | 0.575 | 0.255 |
| Parakeet (pandas Arrow strings to result) | 4.146 | 1.082 | 0.344 | 0.256 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.501 | — | 0.582 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.141 | — | 0.216 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.202 | — | 0.197 |
| edlib (C++ Myers) | — | 5.473 | — | 0.005 |
| rapidfuzz (C++ SIMD) | — | 4.181 | — | 0.004 |
| Numba (parallel) | — | 0.130 | — | 1.889 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.319 | Not run on this backend | 1.527 | — |
| PyTorch (torch.compile float32) | 0.765 | — | 2.394 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 27.740 | — | 1.899 |
| Parakeet (tiled, 1T) | Not run on this backend | 23.476 | — | 0.470 |
| Parakeet (naive loop, 1T) | Not run on this backend | 15.548 | — | 0.165 |
| RDKit (C++ BulkTanimoto) | — | 233.953 | — | 0.241 |
| Numba (parallel) | — | 0.595 | — | 0.606 |
| SciPy (cdist jaccard) | — | 6,819.251 | — | 6.830 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.838 | Not run on this backend | 4.194 | — |
| Parakeet (comprehension) | 0.865 | Not run on this backend | 4.284 | — |
| Parakeet (Biotite atoms to result) | 1.678 | Not run on this backend | 4.312 | — |
| PyTorch (batched SVD) | 1.808 | 5.694 | 0.742 | 0.017 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.759 | — | 2.652 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.700 | — | 2.154 |
| Parakeet (naive loop, 1T) | Not run on this backend | 9.043 | — | 1.820 |
| NumPy (batched SVD) | — | 20.573 | — | 0.021 |
| Biotite (batched f32) | — | 18.759 | — | 0.019 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.847 | — | 2.599 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.400 | Not run on this backend | 0.276 | — |
| PyTorch (scatter_add) | 0.838 | — | 0.028 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 13.861 | — | 0.241 |
| Parakeet (scatter, 1T) | Not run on this backend | 14.180 | — | 0.167 |
| Parakeet (naive loop, 1T) | Not run on this backend | 16.956 | — | 0.187 |
| NumPy (6× bincount) | — | 24.385 | — | 0.033 |
| Numba (1T) | — | 8.567 | — | 0.209 |
| Numba (parallel) | — | 56.258 | — | 1.895 |
| PyTorch (scatter) | — | 23.403 | — | 0.020 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.154 | 1.884 | 0.588 | 0.303 |
| Parakeet (par.parfor) | 0.149 | 0.879 | 0.354 | 0.209 |
| Parakeet (NumPy) | 0.364 | 5.290 | 1.318 | 1.224 |
| Parakeet (Biotite atoms to result) | 1.544 | Not run on this backend | 4.271 | — |
| PyTorch (torch.compile) | 0.094 | — | 1.653 | — |
| JAX (jit) | 0.236 | — | 0.389 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.268 | — | 0.218 |
| NumPy (broadcast) | — | 22.134 | — | 0.027 |
| Biotite (dihedral) | — | 27.584 | — | 0.028 |
| Numba (parallel) | — | 0.316 | — | 0.745 |
| PyTorch (vectorized) | — | 13.097 | — | 0.016 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.971 | — | 3.500 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.689 | Not run on this backend | 0.424 | — |
| Parakeet (filter_pairs) | 3.094 | Not run on this backend | 0.496 | — |
| Parakeet (Biotite atoms to result) | 5.408 | 2.819 | 0.376 | 0.251 |
| PyTorch (cdist + nonzero) | 0.900 | — | 0.036 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.235 | — | 0.666 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.776 | — | 0.221 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.087 | — | 0.215 |
| Parakeet (loop, 1T) | Not run on this backend | 15.788 | — | 0.222 |
| SciPy (cKDTree.query_pairs) | — | 4.514 | — | 0.005 |
| Biotite (CellList) | — | 5.908 | — | 0.008 |
| Numba (parallel O(N^2)) | — | 1.304 | — | 0.927 |
| SciPy (cdist full matrix) | — | 84.503 | — | 0.086 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 139.631 | 114.711 | 0.729 | 0.458 |
| Parakeet (FASTQ text pairs to result) | 196.432 | 109.803 | 0.704 | 0.444 |
| Parakeet (read comprehension) | Not run on this backend | 111.238 | — | 0.541 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 191.571 | — | 0.469 |
| Numba (parallel rolling) | — | 447.505 | — | 3.304 |
| Biotite (KmerAlphabet) | — | 5,973.213 | — | 8.933 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.778 | Not run on this backend | 0.844 | — |
| Parakeet (list[str] to result) | 7.519 | 3.459 | 0.267 | 0.156 |
| Parakeet (packed, multicore) | Not run on this backend | 0.970 | — | 0.511 |
| Parakeet (packed, 1T) | Not run on this backend | 7.399 | — | 0.427 |
| Numba (same unitig scoring, parallel) | — | 0.318 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 15.848 | Not run on this backend | 0.854 | — |
| Parakeet (list[str] to abundance) | 53.701 | 44.253 | 1.140 | 0.688 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 8.042 | — | 0.585 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 121.280 | — | 0.568 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 63.484 | — | 0.504 |
| Numba (parallel EC + EM) | — | 8.889 | — | 3.900 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 22.140 | 3.475 | 2.200 | 0.842 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 2.499 | — | 1.426 |
| Parakeet (1T) | Not run on this backend | 21.698 | — | 0.026 |
| Numba (parallel, 32T) | — | 10.055 | — | 10.455 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,521.482 | — | 1.534 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.344 | 1.357 | 0.855 | 0.627 |
| Parakeet (pandas, dense keys) | 1.352 | 1.642 | 0.451 | 0.807 |
| Parakeet (SeriesGroupBy .agg) | 1.350 | 1.653 | 0.299 | 0.477 |
| Parakeet (pandas, dynamic keys) | 9.544 | 11.226 | 0.878 | 0.852 |
| Parakeet (direct pd.DataFrame) | 10.252 | 15.770 | 0.600 | 0.827 |
| pandas (eager) | — | 20.012 | — | 0.028 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 55.914 | 68.170 | 1.109 | 1.208 |
| Parakeet (direct pd.DataFrame) | 54.540 | 43.554 | 0.894 | 1.174 |
| pandas (eager) | — | 36.536 | — | 0.032 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 20.217 | 18.849 | 0.693 | 0.923 |
| Parakeet (direct pd.DataFrame) | 22.284 | 19.048 | 0.533 | 0.607 |
| pandas (eager) | — | 6.272 | — | 0.010 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.083 | 1.353 | 0.347 | 0.304 |
| Parakeet (direct pd.DataFrame) | 1.829 | 2.060 | 0.231 | 0.234 |
| pandas (eager) | — | 3.750 | — | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.127 | 1.889 | 0.598 | 0.739 |
| Parakeet (direct pd.Series) | 6.852 | 1.978 | 0.425 | 0.524 |
| pandas (eager) | — | 17.930 | — | 0.029 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.762 | 4.519 | 0.561 | 0.457 |
| Parakeet (direct pd.Series) | 11.935 | 4.722 | 0.384 | 0.301 |
| pandas (eager) | — | 33.867 | — | 0.023 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.129 | 1.607 | 0.331 | 0.378 |
| Parakeet (direct pd.Series Arrow) | 1.286 | 1.833 | 0.219 | 0.233 |
| pandas (eager, object str) | — | 14.736 | — | 0.020 |
| pandas (eager, pyarrow str) | — | 14.880 | — | 0.018 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.673 | 8.683 | 0.423 | 0.519 |
| Parakeet (direct pd.Series Float64) | 11.386 | 9.281 | 0.336 | 0.323 |
| pandas (eager) | — | 22.862 | — | 0.026 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.338 | 2.110 | 0.263 | 0.286 |
| Parakeet (direct pd.DataFrame) | 1.699 | 3.099 | 0.191 | 0.250 |
| pandas (eager) | — | 20.476 | — | 0.028 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.972 | 0.266 | 0.205 | 0.195 |
| Python class + NumPy (eager) | — | 1.089 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.598 | 2.251 | 0.176 | 0.148 |
| Parakeet (Alphabet LUT) | 1.647 | 0.836 | 0.175 | 0.163 |
| Parakeet (loop) | 1.128 | Not run on this backend | 0.184 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.350 | — | 0.177 |
| NumPy (broadcast) | — | 12.581 | — | 0.014 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 17.242 | 1.241 | 1.035 | 1.088 |
| pandas (eager) | — | 0.361 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.033 | 0.731 | 0.239 | 0.208 |
| pandas (eager) | — | 0.740 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.510 | 1.726 | 0.270 | 0.261 |
| pandas (eager) | — | 3.308 | — | 0.008 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.144 | 1.574 | 0.305 | 0.324 |
| pandas (eager) | — | 2.619 | — | 0.005 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.428 | 0.617 |
| Parakeet (comprehension) | 0.380 | 0.299 |
| Parakeet (par.* combinators) | 0.301 | 0.311 |
| Parakeet (par.map) | 0.365 | 0.299 |
| Parakeet (for loop) | 0.353 | 0.299 |
| Numba (parallel) | 0.029 | 0.756 |
| Faiss (IndexFlatL2) | 0.052 | 0.003 |
| SciPy (cKDTree) | 5.624 | 0.007 |
| scikit-learn (brute) | 0.787 | 0.015 |
| PyKeOps | 0.047 | 5.069 |
| PyTorch (cdist) | 172.872 | 0.225 |
| NumPy | 6.435 | 0.011 |
| JAX jit (blocked GEMM) | 1.353 | 0.165 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.914 | 0.313 |
| Parakeet (par.nn helpers) | 0.942 | 0.237 |
| Parakeet (comprehension) | 0.944 | 0.249 |
| Parakeet (par.* combinators) | 0.959 | 0.215 |
| Parakeet (for loop) | 0.828 | 0.227 |
| Numba (parallel) | 0.089 | 1.233 |
| PyKeOps | 0.108 | 4.914 |
| SciPy (cdist) | 0.717 | 0.004 |
| PyTorch (cdist) | 167.098 | 0.187 |
| NumPy | 7.267 | 0.008 |
| JAX jit (blocked GEMM) | 1.001 | 0.079 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.218 | 0.002 |
| Parakeet (comprehension) | 1.190 | 0.002 |
| Parakeet (par.* combinators) | 1.178 | 0.002 |
| Parakeet (par.map) | 1.340 | 0.002 |
| Parakeet (for loop) | 1.160 | 0.002 |
| Numba (parallel) | 2.142 | 0.003 |
| Faiss (IndexFlatL2) | 0.533 | 0.007 |
| SciPy (cKDTree) | 10.603 | 0.013 |
| scikit-learn (brute) | 13.526 | 0.014 |
| PyKeOps | 1.724 | 0.004 |
| PyTorch (cdist) | 179.904 | 0.196 |
| NumPy | 189.852 | 0.191 |
| JAX jit (blocked GEMM) | 6.135 | 0.077 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.086 | 0.005 |
| Parakeet (par.nn helpers) | 3.926 | 0.005 |
| Parakeet (comprehension) | 3.993 | 0.005 |
| Parakeet (par.* combinators) | 3.729 | 0.005 |
| Parakeet (for loop) | 4.073 | 0.005 |
| Numba (parallel) | 3.619 | 0.004 |
| PyKeOps | 3.729 | 0.005 |
| SciPy (cdist) | 60.659 | 0.070 |
| PyTorch (cdist) | 192.090 | 0.208 |
| NumPy | 214.031 | 0.223 |
| JAX jit (blocked GEMM) | 8.364 | 0.086 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.199 | 0.352 |
| Parakeet (par.nn helpers) | 1.170 | 0.336 |
| Parakeet (par.* combinators) | 1.131 | 0.431 |
| PyTorch SDPA | 441.814 | 0.471 |
| NumPy | 5.260 | 0.022 |
| JAX jit (causal SDPA) | 2.143 | 0.094 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.036 | 0.262 |
| Parakeet (par.nn helpers) | 1.032 | 0.249 |
| Parakeet (par.* combinators) | 1.024 | 0.276 |
| PyTorch (cross_entropy) | 0.360 | 0.014 |
| NumPy | 1.972 | 0.003 |
| JAX jit (blocked logsumexp) | 2.542 | 0.113 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.432 | 0.244 |
| Parakeet (comprehension) | 0.403 | 0.236 |
| Parakeet (NumPy broadcast) | 0.411 | 0.233 |
| Parakeet (for loop) | 0.429 | 0.229 |
| Numba (parallel) | 0.133 | 2.215 |
| Numba (serial) | 0.206 | 0.265 |
| PyTorch (scatter_add) | 0.362 | 0.001 |
| NumPy | 0.622 | 0.001 |
| JAX jit (segment sum) | 0.579 | 0.081 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.10 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`904451dcf44d`](https://github.com/iskandr/parakeet/commit/904451dcf44d737c27aed0d9c9019a72ed5f5ec4).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.10/benchmarks)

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
| Parakeet (planned) | 0.140 | 0.326 | 0.726 | 0.437 |
| Parakeet (source order) | 0.150 | 0.353 | 0.295 | 0.144 |
| JAX jit (factored) | 0.168 | 0.455 | 0.186 | 0.087 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.095 | 0.419 | 0.526 | 0.154 |
| Parakeet (source order) | 0.831 | 0.277 | 0.404 | 0.137 |
| JAX jit (factored) | 0.224 | 0.153 | 0.189 | 0.046 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.107 | 0.310 | 0.536 | 0.176 |
| Parakeet (source order) | 0.911 | 0.410 | 0.461 | 0.161 |
| JAX jit (factored) | 0.147 | 0.539 | 0.104 | 0.059 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.217 | 0.581 | 1.071 | 0.160 |
| Parakeet (separate projections) | 0.220 | 0.594 | 1.427 | 0.155 |
| JAX jit (factored) | 0.333 | 2.232 | 4.321 | 0.053 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.099 | Not run on this backend | 0.201 | — |
| Parakeet (NVRTC) | 0.095 | Not run on this backend | 0.085 | — |
| JAX jit | 0.246 | 0.567 | 0.083 | 0.012 |
| Parakeet (CPU) | Not run on this backend | 0.125 | — | 0.214 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.326 | 2.572 | 0.763 | 0.609 |
| JAX jit (sorted segment reductions) | 0.476 | 4.642 | 0.382 | 0.347 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.386 | 2.040 | 0.344 | 0.285 |
| JAX jit (rolling hyperplane JVP) | 3.153 | 4.077 | 0.203 | 0.189 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.475 | 1.968 | 0.555 | 0.657 |
| JAX jit (rolling hyperplanes) | 3.123 | 1.515 | 0.210 | 0.235 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.811 | 1.550 | 0.463 | 0.472 |
| Parakeet (Arrow input) | 4.876 | 6.730 | 0.283 | 0.188 |
| pandas Categorical | — | 0.031 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.093 | 1.687 | 0.200 | 0.153 |
| JAX jit (static dictionary) | 0.143 | 0.304 | 0.079 | 0.083 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.163 | 0.668 | 0.402 | 0.467 |
| JAX jit (packed gather) | 0.139 | 0.632 | 0.102 | 0.084 |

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
| Parakeet | 0.352 | 0.841 | 2.092 | 0.217 |
| PyTorch matmul | 0.033 | 31.530 | 0.174 | 0.032 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.349 | 0.442 | 1.417 | 0.213 |
| PyTorch matmul | 0.051 | 5.773 | 0.001 | 0.006 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.350 | 0.855 | 1.961 | 0.198 |
| PyTorch matmul | 0.026 | 0.079 | 0.133 | 0.007 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.363 | 0.399 | 1.280 | 0.213 |
| PyTorch matmul | 0.055 | 0.052 | 0.001 | 0.004 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.307 | 9.695 | 0.005 | 0.374 |
| PyTorch eager | 0.414 | 10.586 | 0.002 | 0.011 |
| torch.compile | 0.423 | 0.336 | 1.316 | 1.780 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 19.046 | 126.044 | 10.078 | 7.822 |
| PyTorch eager | 4.831 | 33.860 | 0.006 | 0.037 |
| torch.compile | 2.261 | 24.290 | 4.032 | 3.530 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.415 | 1.082 | 2.423 | 0.806 |
| PyTorch eager | 0.054 | 0.256 | 0.088 | 0.024 |
| torch.compile | 0.099 | 0.185 | 3.139 | 4.497 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.402 | 1.994 | 2.861 | 0.706 |
| xarray with CuPy | 0.501 | — | 0.241 | — |
| xarray with NumPy | — | 3.631 | — | 0.006 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.330 | 1.556 | 0.584 | 1.452 |
| xarray with CuPy | 0.760 | — | 0.121 | — |
| xarray with NumPy | — | 7.074 | — | 0.014 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.253 | 2.446 | 0.403 | 0.273 |
| CuPy sparse | 0.501 | — | 8.765 | — |
| SciPy sparse | — | 5.082 | — | 0.009 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.357 | 1.476 | 0.453 | 0.286 |
| CuPy | 1.524 | — | 5.860 | — |
| Parakeet (Arrow batch to result) | 1.687 | 2.380 | 0.004 | 0.002 |
| NumPy | — | 0.384 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 10.616 | 15.631 | 3.482 | 0.779 |
| CuPy | 0.840 | — | 1.087 | — |
| NumPy | — | 3.361 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.635 | 0.685 | 1.468 | 0.910 |
| CuPy | 0.747 | — | 1.729 | — |
| NumPy | — | 7.124 | — | 0.007 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.362 | 1.123 | 0.566 | 0.542 |
| CuPy | 0.407 | — | 1.054 | — |
| NumPy | — | 0.519 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.168 | 0.741 | 1.248 | 0.430 |
| CuPy | 0.243 | — | 0.281 | — |
| NumPy | — | 0.353 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.358 | 1.301 | 0.730 | 0.680 |
| CuPy | 0.700 | — | 0.090 | — |
| NumPy | — | 0.960 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.171 | 0.368 | 0.885 | 0.223 |
| CuPy | 0.108 | — | 0.261 | — |
| NumPy | — | 0.262 | — | 0.000 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.263 | 0.216 | 0.209 | 0.148 |
| RDKit bulk (CPU) | 0.027 | 0.019 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.635 | 6.236 | 0.009 | 0.007 |
| RDKit parse and bulk (CPU) | 5.163 | 3.384 | 0.005 | 0.004 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.10/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.190 | 0.698 | 0.544 | 0.535 |
| JAX ragged_dot | 0.313 | 6.881 | 3.007 | 0.137 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.170 | 0.405 | 0.218 | 0.224 |
| CuPy | 0.382 | — | 0.623 | — |
| NumPy | — | 1.612 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.150 | 0.304 | 0.201 | 0.166 |
| CuPy | 0.209 | — | 0.175 | — |
| NumPy | — | 0.787 | — | 0.001 |

<!-- end measurements -->
