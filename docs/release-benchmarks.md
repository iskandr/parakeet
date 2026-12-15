# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.31 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.31) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.596 | 397.296 | 1.270 | 1.229 |
| Parakeet (comprehension) | 29.663 | 401.303 | 0.344 | 0.785 |
| Parakeet (par.* combinators) | 31.630 | 337.195 | 0.859 | 0.716 |
| Parakeet (par.map) | 29.662 | 400.083 | 0.337 | 0.759 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 41.481 | — | 0.272 | — |
| torch.compile | 19.918 | — | 7.024 | — |
| torch.compile (broadcast) | 80.475 | — | 7.100 | — |
| JAX jit | 130.761 | — | 0.368 | — |
| JAX jit (blocked GEMM) | 24.849 | 630.213 | 2.702 | 0.802 |
| Faiss (IndexFlatL2) | 18.225 | 1,522.346 | 0.117 | 1.220 |
| PyKeOps | 42.690 | 1,217.147 | 0.178 | 7.156 |
| Numba (parallel) | — | 1,554.821 | — | 2.660 |
| SciPy (cKDTree) | — | 6,947.503 | — | 6.753 |
| scikit-learn (brute) | — | 9,634.352 | — | 9.663 |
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
| Parakeet (NumPy style) · untiled | 7.381 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.434 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.394 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.490 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.192 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.573 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.196 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.571 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.221 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.743 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.585 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.675 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.597 | 2,279.801 | 2.090 | 2.678 |
| Parakeet (par.nn helpers) | 68.519 | 2,281.327 | 0.394 | 2.582 |
| Parakeet (comprehension) | 68.457 | 2,281.967 | 1.047 | 2.589 |
| Parakeet (par.* combinators) | 68.512 | 2,274.334 | 0.384 | 2.541 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 87.360 | — | 0.092 | — |
| torch.compile | 37.508 | — | 4.236 | — |
| torch.compile (broadcast) | 99.070 | — | 3.594 | — |
| JAX jit | 150.629 | — | 6.207 | — |
| JAX jit (blocked GEMM) | 49.238 | 3,634.436 | 1.525 | 4.795 |
| PyKeOps | 46.517 | 2,242.047 | 0.154 | 8.193 |
| Numba (parallel) | — | 2,270.176 | — | 3.850 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.011 | 529.403 | 2.953 | 1.168 |
| Parakeet (par.nn helpers) | 20.039 | 501.841 | 0.298 | 1.165 |
| Parakeet (par.* combinators) | 14.550 | 504.998 | 2.943 | 1.289 |
| CuPy | 127.460 | — | 5.495 | — |
| PyTorch SDPA | 14.267 | 90,782.670 | 0.090 | 93.760 |
| torch.compile | 14.281 | — | 0.141 | — |
| JAX jit | 24.584 | — | 3.304 | — |
| JAX jit (causal SDPA) | 24.444 | 1,873.455 | 0.613 | 1.750 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.905 | 11.969 | 0.467 | 0.300 |
| Parakeet (comprehension) | 13.560 | 11.442 | 0.436 | 0.310 |
| Parakeet (NumPy broadcast) | 13.433 | 11.869 | 0.335 | 0.306 |
| Parakeet (for loop) | 13.412 | 11.378 | 0.358 | 0.291 |
| CuPy | 26.377 | — | 0.972 | — |
| PyTorch (scatter_add) | 26.352 | 58.097 | 0.079 | 0.059 |
| torch.compile | 13.248 | — | 1.204 | — |
| JAX jit | 13.316 | — | 0.188 | — |
| JAX jit (segment sum) | 25.602 | 57.477 | 0.175 | 0.141 |
| Numba (parallel) | — | 7.308 | — | 2.328 |
| Numba (serial) | — | 38.578 | — | 0.385 |
| NumPy | — | 101.282 | — | 0.107 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 109.169 | Not run on this backend | 1.503 | — |
| Parakeet (BFS->DFS, CUDA) | 113.145 | Not run on this backend | 1.266 | — |
| XGBoost (CUDA hist, 1 tree) | 7.215 | — | 0.087 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 20.422 | — | 0.919 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 11.852 | — | 1.064 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 20.545 | — | 0.862 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 12.490 | — | 1.146 |
| scikit-learn (HistGB) | — | 78.494 | — | 0.111 |
| LightGBM (1 tree) | — | 5.129 | — | 0.040 |
| XGBoost (hist, 1 tree) | — | 3.143 | — | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 66.716 | Not run on this backend | 0.075 | — |
| Parakeet (BFS->DFS, CUDA) | 71.898 | Not run on this backend | 0.075 | — |
| XGBoost (CUDA hist, 1 tree) | 6.952 | — | 0.010 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 8.784 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 6.542 | — | 0.008 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.444 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 6.548 | — | 0.007 |
| scikit-learn (HistGB) | — | 59.107 | — | 0.081 |
| LightGBM (1 tree) | — | 7.446 | — | 0.027 |
| XGBoost (hist, 1 tree) | — | 3.243 | — | 0.024 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.139 | 2,307.314 | 2.674 | 2.431 |
| Parakeet (par.nn helpers) | 38.006 | 2,325.676 | 0.257 | 2.617 |
| Parakeet (par.* combinators) | 37.897 | 2,377.755 | 0.621 | 2.564 |
| CuPy | 78.967 | — | 0.688 | — |
| PyTorch (cross_entropy) | 20.928 | 770.040 | 0.025 | 0.927 |
| torch.compile | 14.041 | — | 2.142 | — |
| JAX jit | 16.559 | — | 4.530 | — |
| JAX jit (blocked logsumexp) | 23.027 | 1,389.771 | 0.859 | 1.597 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.614 | 21.182 | 0.603 | 0.240 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.316 | 39.727 | 9.679 | 9.164 | 6.2e-08 | 1e-07 | 131 |
| Parakeet par.nn.Module FP32 | 2.396 | 33.029 | 5.354 | 7.804 | 8.1e-08 | 1.1e-07 | 110 |
| Parakeet NumPy functional TF32 | 2.272 | Not run on this backend | 11.561 | — | 7.5e-05 | — | 123 |
| Parakeet par.nn.Module TF32 | 2.336 | Not run on this backend | 7.247 | — | 7.5e-05 | — | 112 |
| torch.compile FP32 | 3.099 | 27.732 | 14.640 | 25.448 | 5.4e-08 | 1e-07 | — |
| torch.compile TF32 | 3.159 | — | 5.880 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 3.766 | — | 9.644 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.796 | 32.314 | 19.003 | 1.262 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.136 | — | 6.082 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 17.315 | 241.780 | 0.035 | 0.574 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.394 | 392.059 | 9.210 | 13.591 | 1.6e-07 | 2.1e-07 | 209 |
| Parakeet par.nn.Module FP32 | 11.822 | 353.920 | 6.761 | 11.702 | 1.6e-07 | 2.1e-07 | 191 |
| Parakeet NumPy functional TF32 | 5.859 | Not run on this backend | 9.309 | — | 7.9e-05 | — | 221 |
| Parakeet par.nn.Module TF32 | 6.411 | Not run on this backend | 7.137 | — | 7.9e-05 | — | 203 |
| torch.compile FP32 | 8.368 | 175.799 | 12.918 | 12.429 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.785 | — | 9.728 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 6.273 | — | 9.789 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.655 | 311.815 | 27.257 | 1.389 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.900 | — | 7.726 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.135 | 1,327.915 | 0.161 | 2.000 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 53.997 | 1,622.356 | 8.704 | 19.416 | 1.9e-07 | 1.2e-07 | 315 |
| Parakeet par.nn.Module FP32 | 53.085 | 1,371.793 | 8.100 | 18.957 | 1.8e-07 | 1.3e-07 | 290 |
| Parakeet NumPy functional TF32 | 19.173 | Not run on this backend | 9.357 | — | 8.1e-05 (4 outlier leaves) | — | 309 |
| Parakeet par.nn.Module TF32 | 20.038 | Not run on this backend | 7.954 | — | 8.2e-05 (5 outlier leaves) | — | 284 |
| torch.compile FP32 | 44.888 | 903.243 | 15.942 | 16.628 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.952 | — | 13.145 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.112 | — | 11.038 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.501 | 1,141.848 | 30.253 | 2.601 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 18.452 | — | 8.689 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.31/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.619 | 0.662 |
| Parakeet TF32 PTX | 6.423 | 15.800 |
| Parakeet TF32 NVRTC | 5.827 | 13.049 |
| Parakeet TF32 nvcc | 6.168 | 13.033 |
| torch.compile FP32 | 8.352 | 2.485 |
| torch.compile TF32 | 5.340 | 0.809 |
| torch.compile SDPA TF32 | 5.380 | 0.786 |
| JAX jit FP32 | 11.074 | 28.125 |
| JAX jit TF32 | 6.463 | 7.601 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.067 | 2,093.338 | 0.617 | 3.556 |
| Parakeet (2D comprehension) | 24.142 | 1,953.094 | 0.343 | 2.161 |
| PyTorch (CUDA eager) | 305.331 | — | 0.369 | — |
| PyTorch (CUDA torch.compile) | 16.504 | — | 107.484 | — |
| JAX (CUDA jit) | 26.347 | — | 6.205 | — |
| Numba (parallel) | — | 999.713 | — | 1.773 |
| PyTorch (shifted stencil) | — | 15,993.535 | — | 14.426 |
| JAX (jit shifted stencil) | — | 2,387.948 | — | 4.767 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.471 | 1,239.431 | 2.784 | 2.062 |
| Parakeet (online parfor, O(N) mem) | 846.798 | 1,770.746 | 1.362 | 2.397 |
| PyTorch (CUDA eager) | 47.185 | — | 0.321 | — |
| PyTorch (CUDA torch.compile) | 16.439 | — | 30.558 | — |
| JAX (CUDA jit) | 11.870 | — | 3.689 | — |
| SciPy (cdist + logsumexp) | — | 21,275.346 | — | 21.358 |
| Numba (parallel online) | — | 982.860 | — | 2.944 |
| PyTorch (cdist + logsumexp) | — | 2,956.872 | — | 2.947 |
| JAX (jit + logsumexp) | — | 903.498 | — | 0.988 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.687 | 600.082 | 0.300 | 0.826 |
| Parakeet (NumPy vectorized) | 10.251 | 640.758 | 0.588 | 1.095 |
| PyTorch (CUDA eager) | 856.148 | — | 0.857 | — |
| JAX (CUDA jit) | 34.762 | — | 0.220 | — |
| NumPy (vectorized RK4) | — | 35,835.547 | — | 46.195 |
| Numba (parallel) | — | 586.642 | — | 1.331 |
| PyTorch (vectorized RK4) | — | 9,082.975 | — | 8.614 |
| JAX (jit + fori_loop) | — | 5,163.874 | — | 5.259 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 814.103 | 447.986 | 1.424 | 0.888 |
| Parakeet (par.value_and_grad) | 67.934 | 2,420.582 | 0.836 | 2.717 |
| Parakeet (closed-form grad) | 67.793 | 2,148.937 | 0.694 | 2.362 |
| PyTorch (CUDA autograd) | 35.456 | — | 0.184 | — |
| JAX (CUDA jit + value_and_grad) | 30.714 | — | 0.454 | — |
| NumPy (vectorized GD) | — | 2,223.114 | — | 2.170 |
| Numba (parallel) | — | 207.362 | — | 1.521 |
| PyTorch (autograd GD) | — | 3,632.103 | — | 3.587 |
| JAX (jit + value_and_grad) | — | 2,419.316 | — | 2.686 |
| scikit-learn (L-BFGS solver) | — | 521.102 | — | 0.365 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.936 | 18.083 | 0.331 | 0.679 |
| JAX (sorted segment sum) | 7.063 | — | 0.179 | — |
| Parakeet (comprehension) | Not run on this backend | 20.184 | — | 0.278 |
| Parakeet (loop, 1T) | Not run on this backend | 20.600 | — | 0.318 |
| SciPy (scipy.sparse CSR) | — | 64.165 | — | 0.070 |
| Numba (parallel) | — | 7.174 | — | 1.028 |
| PyTorch (sparse CSR mm) | — | 14.740 | — | 0.032 |
| JAX (jit segment_sum) | — | 173.197 | — | 0.378 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.103 | 1.604 | 0.370 | 0.261 |
| JAX (batched anti-diagonals) | 4.249 | — | 0.171 | — |
| Parakeet (loop, 1T) | Not run on this backend | 26.775 | — | 0.283 |
| Numba (parallel) | — | 0.850 | — | 0.976 |
| NumPy (anti-diagonal batched) | — | 1,092.163 | — | 1.107 |
| PyTorch (anti-diagonal batched) | — | 169.351 | — | 0.188 |
| JAX (vmap + lax.scan) | — | 62.044 | — | 0.402 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.159 | 3.224 | 0.402 | 0.295 |
| JAX (jit + lax.scan) | 3.174 | 35.778 | 0.152 | 0.225 |
| NumPy (batched vectorized) | — | 395.509 | — | 0.372 |
| Numba (parallel) | — | 3.356 | — | 1.566 |
| PyTorch (batched vectorized) | — | 63.304 | — | 0.103 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.159 | 4.034 | 0.490 | 2.333 |
| Parakeet (par.map) | 0.144 | Not run on this backend | 0.300 | — |
| Parakeet (comprehension) | 0.151 | 4.043 | 0.257 | 0.192 |
| PyTorch (torch.compile) | 0.123 | — | 3.415 | — |
| PyTorch (eager) | 0.617 | — | 0.083 | — |
| JAX (jit) | 0.358 | — | 0.193 | — |
| Parakeet (par operators) | Not run on this backend | 3.770 | — | 0.209 |
| Parakeet (loop, 1T) | Not run on this backend | 3.927 | — | 0.211 |
| NumPy (broadcast) | — | 165.796 | — | 0.170 |
| Numba (parallel) | — | 1.893 | — | 1.112 |
| Numba (1T) | — | 83.951 | — | 0.347 |
| PyTorch (CPU) | — | 1,109.073 | — | 1.310 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.160 | Not run on this backend | 0.248 | — |
| Parakeet (comprehension) | 0.157 | 3.665 | 0.296 | 0.185 |
| JAX (jit) | 3.654 | — | 0.151 | — |
| Parakeet (par operators) | Not run on this backend | 3.588 | — | 0.215 |
| Parakeet (loop, 1T) | Not run on this backend | 85.224 | — | 0.246 |
| NumPy (vectorized) | — | 1,465.060 | — | 1.091 |
| Numba (parallel) | — | 5.936 | — | 0.589 |
| Numba (1T) | — | 80.216 | — | 0.272 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.344 | Not run on this backend | 0.483 | — |
| Parakeet (NumPy) | 0.347 | 1.357 | 0.484 | 0.219 |
| Parakeet (comprehension) | 0.340 | 1.319 | 0.477 | 0.253 |
| PyTorch (torch.compile) | 0.445 | — | 1.301 | — |
| JAX (jit) | 0.500 | — | 1.605 | — |
| Parakeet (par operators) | Not run on this backend | 1.442 | — | 0.240 |
| Parakeet (loop, 1T) | Not run on this backend | 18.623 | — | 0.306 |
| NumPy (broadcast) | — | 934.984 | — | 0.934 |
| Numba (parallel) | — | 1.789 | — | 0.533 |
| PyTorch (broadcast) | — | 303.145 | — | 0.320 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.431 | 7.185 | 0.356 | 0.346 |
| Parakeet (par.parfor) | 0.446 | Not run on this backend | 0.286 | — |
| Parakeet (comprehension) | 0.612 | 13.232 | 0.425 | 0.362 |
| PyTorch (torch.compile) | 0.249 | — | 5.051 | — |
| JAX (jit) | 1.783 | — | 0.117 | — |
| Parakeet (par operators) | Not run on this backend | 12.098 | — | 0.305 |
| Parakeet (loop, 1T) | Not run on this backend | 16.561 | — | 0.278 |
| NumPy (slicing) | — | 25.654 | — | 0.025 |
| Numba (parallel) | — | 2.636 | — | 0.537 |
| PyTorch (conv2d) | — | 43.510 | — | 0.079 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.061 | Not run on this backend | 0.429 | — |
| JAX (associative_scan) | 0.905 | — | 1.744 | — |
| Parakeet (parallel scan) | Not run on this backend | 12.311 | — | 0.591 |
| Parakeet (SciPy lfilter) | Not run on this backend | 12.405 | — | 0.233 |
| Parakeet (1T) | Not run on this backend | 28.755 | — | 0.199 |
| SciPy (lfilter) | — | 220.965 | — | 0.060 |
| Numba (1T) | — | 24.436 | — | 0.148 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.273 | 30.742 | 0.893 | 0.542 |
| Parakeet (comprehension) | 1.250 | 26.916 | 0.691 | 0.572 |
| PyTorch (torch.compile) | 0.498 | — | 2.349 | — |
| JAX (jit) | 1.006 | — | 0.497 | — |
| Parakeet (loop, 1T) | Not run on this backend | 86.561 | — | 0.424 |
| NumPy (matmul + add.at) | — | 125.936 | — | 0.132 |
| Numba (parallel) | — | 10.458 | — | 3.252 |
| PyTorch (cdist + scatter) | — | 291.642 | — | 0.286 |
| scikit-learn (KMeans, 1 iter) | — | 61.641 | — | 0.120 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.31/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.427 | Not run on this backend | 0.523 | — |
| Parakeet (Biotite sequences to score) | 14.845 | 4.397 | 0.799 | 0.515 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.931 | — | 0.351 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.651 | — | 0.556 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.705 | — | 0.733 |
| Biopython (C PairwiseAligner) | — | 14.484 | — | 0.019 |
| Biotite (Cython align_optimal) | — | 23.558 | — | 0.025 |
| parasail (C SIMD) | — | 12.075 | — | 0.012 |
| Numba (parallel) | — | 0.500 | — | 1.381 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.864 | Not run on this backend | 0.799 | — |
| Parakeet (list[str] to result) | 3.842 | 2.457 | 0.574 | 0.343 |
| Parakeet (pandas Arrow strings to result) | 3.745 | 2.241 | 0.363 | 0.336 |
| Parakeet (Myers, multicore) | Not run on this backend | 2.024 | — | 0.832 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.512 | — | 0.280 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.060 | — | 0.262 |
| edlib (C++ Myers) | — | 6.970 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.875 | — | 0.005 |
| Numba (parallel) | — | 0.173 | — | 2.780 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.268 | Not run on this backend | 1.407 | — |
| PyTorch (torch.compile float32) | 0.669 | — | 2.791 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 20.943 | — | 2.544 |
| Parakeet (tiled, 1T) | Not run on this backend | 54.481 | — | 0.494 |
| Parakeet (naive loop, 1T) | Not run on this backend | 55.350 | — | 0.251 |
| RDKit (C++ BulkTanimoto) | — | 295.959 | — | 0.298 |
| Numba (parallel) | — | 1.783 | — | 0.771 |
| SciPy (cdist jaccard) | — | 7,458.112 | — | 7.430 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.776 | Not run on this backend | 4.350 | — |
| Parakeet (comprehension) | 0.786 | Not run on this backend | 4.515 | — |
| Parakeet (Biotite atoms to result) | 1.518 | Not run on this backend | 4.260 | — |
| PyTorch (batched SVD) | 1.599 | 6.831 | 0.730 | 0.046 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.167 | — | 2.838 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.112 | — | 2.874 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.577 | — | 2.264 |
| NumPy (batched SVD) | — | 27.253 | — | 0.027 |
| Biotite (batched f32) | — | 25.428 | — | 0.026 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.385 | — | 3.027 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.354 | Not run on this backend | 0.289 | — |
| PyTorch (scatter_add) | 0.785 | — | 0.029 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 23.281 | — | 0.319 |
| Parakeet (scatter, 1T) | Not run on this backend | 24.146 | — | 0.231 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.492 | — | 0.212 |
| NumPy (6× bincount) | — | 41.692 | — | 0.047 |
| Numba (1T) | — | 8.195 | — | 0.265 |
| Numba (parallel) | — | 50.106 | — | 3.136 |
| PyTorch (scatter) | — | 30.019 | — | 0.030 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.166 | 2.135 | 0.599 | 0.379 |
| Parakeet (par.parfor) | 0.200 | 1.365 | 0.362 | 0.294 |
| Parakeet (NumPy) | 0.315 | 6.367 | 1.411 | 1.775 |
| Parakeet (Biotite atoms to result) | 1.430 | Not run on this backend | 6.030 | — |
| PyTorch (torch.compile) | 0.109 | — | 1.975 | — |
| JAX (jit) | 0.290 | — | 0.491 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.748 | — | 0.275 |
| NumPy (broadcast) | — | 42.781 | — | 0.051 |
| Biotite (dihedral) | — | 46.839 | — | 0.047 |
| Numba (parallel) | — | 5.968 | — | 1.034 |
| PyTorch (vectorized) | — | 10.758 | — | 0.017 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 7.756 | — | 6.510 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.353 | Not run on this backend | 0.423 | — |
| Parakeet (filter_pairs) | 3.393 | Not run on this backend | 0.504 | — |
| Parakeet (Biotite atoms to result) | 4.984 | 4.326 | 0.407 | 0.318 |
| PyTorch (cdist + nonzero) | 0.846 | — | 0.053 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.527 | — | 0.888 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.331 | — | 0.280 |
| Parakeet (par.filter_pairs) | Not run on this backend | 3.274 | — | 0.268 |
| Parakeet (loop, 1T) | Not run on this backend | 17.386 | — | 0.274 |
| SciPy (cKDTree.query_pairs) | — | 5.633 | — | 0.007 |
| Biotite (CellList) | — | 8.415 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 1.369 | — | 1.430 |
| SciPy (cdist full matrix) | — | 109.292 | — | 0.109 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 109.528 | 159.253 | 0.695 | 0.621 |
| Parakeet (FASTQ text pairs to result) | 175.264 | 148.861 | 0.731 | 0.563 |
| Parakeet (read comprehension) | Not run on this backend | 156.775 | — | 0.674 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 613.442 | — | 0.981 |
| Numba (parallel rolling) | — | 503.133 | — | 4.253 |
| Biotite (KmerAlphabet) | — | 7,386.762 | — | 10.846 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 4.780 | Not run on this backend | 0.887 | — |
| Parakeet (list[str] to result) | 6.099 | 3.714 | 0.285 | 0.199 |
| Parakeet (packed, multicore) | Not run on this backend | 1.270 | — | 0.600 |
| Parakeet (packed, 1T) | Not run on this backend | 8.979 | — | 0.521 |
| Numba (same unitig scoring, parallel) | — | 0.314 | — | 0.005 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 14.594 | Not run on this backend | 0.829 | — |
| Parakeet (list[str] to abundance) | 61.702 | 55.720 | 1.369 | 0.915 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 11.903 | — | 0.722 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 147.237 | — | 0.743 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 209.504 | — | 0.733 |
| Numba (parallel EC + EM) | — | 16.538 | — | 5.141 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 17.473 | 5.109 | 2.176 | 1.106 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.864 | — | 1.806 |
| Parakeet (1T) | Not run on this backend | 25.793 | — | 0.030 |
| Numba (parallel, 32T) | — | 18.894 | — | 13.159 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,963.842 | — | 2.079 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.076 | 2.096 | 0.740 | 0.747 |
| Parakeet (pandas, dense keys) | 1.130 | 2.792 | 0.492 | 1.127 |
| Parakeet (SeriesGroupBy .agg) | 1.124 | 2.869 | 0.344 | 0.591 |
| Parakeet (pandas, dynamic keys) | 9.046 | 16.134 | 0.931 | 1.080 |
| Parakeet (direct pd.DataFrame) | 9.776 | 24.844 | 0.626 | 1.155 |
| pandas (eager) | — | 24.906 | — | 0.034 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 56.776 | 62.168 | 1.029 | 1.557 |
| Parakeet (direct pd.DataFrame) | 59.131 | 58.840 | 0.857 | 1.502 |
| pandas (eager) | — | 48.215 | — | 0.038 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 23.277 | 20.721 | 0.788 | 1.346 |
| Parakeet (direct pd.DataFrame) | 26.210 | 26.608 | 0.540 | 0.864 |
| pandas (eager) | — | 10.121 | — | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.039 | 2.042 | 0.361 | 0.388 |
| Parakeet (direct pd.DataFrame) | 1.868 | 3.191 | 0.245 | 0.291 |
| pandas (eager) | — | 6.436 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.907 | 2.423 | 0.605 | 0.983 |
| Parakeet (direct pd.Series) | 7.044 | 2.619 | 0.441 | 0.571 |
| pandas (eager) | — | 26.479 | — | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.010 | 5.525 | 0.544 | 0.630 |
| Parakeet (direct pd.Series) | 12.801 | 5.827 | 0.389 | 0.372 |
| pandas (eager) | — | 44.426 | — | 0.030 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.970 | 2.020 | 0.338 | 0.497 |
| Parakeet (direct pd.Series Arrow) | 1.157 | 2.419 | 0.232 | 0.297 |
| pandas (eager, object str) | — | 18.405 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.056 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.517 | 10.633 | 0.425 | 0.653 |
| Parakeet (direct pd.Series Float64) | 12.306 | 13.741 | 0.472 | 0.366 |
| pandas (eager) | — | 28.430 | — | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.886 | 2.413 | 0.319 | 0.322 |
| Parakeet (direct pd.DataFrame) | 1.673 | 3.124 | 0.231 | 0.270 |
| pandas (eager) | — | 26.276 | — | 0.038 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.795 | 0.410 | 0.209 | 0.230 |
| Python class + NumPy (eager) | — | 2.169 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.349 | 2.553 | 0.187 | 0.175 |
| Parakeet (Alphabet LUT) | 1.373 | 1.249 | 0.176 | 0.181 |
| Parakeet (loop) | 0.947 | Not run on this backend | 0.184 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.533 | — | 0.219 |
| NumPy (broadcast) | — | 15.997 | — | 0.016 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 16.570 | 1.679 | 1.160 | 1.381 |
| pandas (eager) | — | 0.382 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.032 | 1.149 | 0.270 | 0.256 |
| pandas (eager) | — | 0.985 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.289 | 2.466 | 0.283 | 0.343 |
| pandas (eager) | — | 6.269 | — | 0.010 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.887 | 1.777 | 0.318 | 0.459 |
| pandas (eager) | — | 5.612 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.450 | 0.767 |
| Parakeet (comprehension) | 0.430 | 0.367 |
| Parakeet (par.* combinators) | 0.393 | 0.380 |
| Parakeet (par.map) | 0.413 | 0.359 |
| Parakeet (for loop) | 0.384 | 0.390 |
| Numba (parallel) | 0.050 | 1.103 |
| Faiss (IndexFlatL2) | 0.080 | 0.005 |
| SciPy (cKDTree) | 8.625 | 0.011 |
| scikit-learn (brute) | 1.467 | 0.024 |
| PyKeOps | 0.083 | 6.367 |
| PyTorch (cdist) | 226.225 | 0.282 |
| NumPy | 9.639 | 0.021 |
| JAX jit (blocked GEMM) | 0.678 | 0.192 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.280 | 0.391 |
| Parakeet (par.nn helpers) | 1.297 | 0.269 |
| Parakeet (comprehension) | 1.223 | 0.311 |
| Parakeet (par.* combinators) | 1.226 | 0.283 |
| Parakeet (for loop) | 1.133 | 0.292 |
| Numba (parallel) | 0.142 | 1.783 |
| PyKeOps | 0.213 | 6.161 |
| SciPy (cdist) | 1.463 | 0.010 |
| PyTorch (cdist) | 199.208 | 0.225 |
| NumPy | 9.432 | 0.011 |
| JAX jit (blocked GEMM) | 1.363 | 0.095 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.454 | 0.003 |
| Parakeet (comprehension) | 1.391 | 0.002 |
| Parakeet (par.* combinators) | 1.294 | 0.002 |
| Parakeet (par.map) | 1.470 | 0.002 |
| Parakeet (for loop) | 1.381 | 0.002 |
| Numba (parallel) | 2.740 | 0.003 |
| Faiss (IndexFlatL2) | 0.826 | 0.007 |
| SciPy (cKDTree) | 17.108 | 0.020 |
| scikit-learn (brute) | 17.328 | 0.018 |
| PyKeOps | 2.155 | 0.005 |
| PyTorch (cdist) | 221.444 | 0.226 |
| NumPy | 255.892 | 0.268 |
| JAX jit (blocked GEMM) | 5.407 | 0.087 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.982 | 0.006 |
| Parakeet (par.nn helpers) | 4.956 | 0.006 |
| Parakeet (comprehension) | 4.883 | 0.006 |
| Parakeet (par.* combinators) | 4.839 | 0.006 |
| Parakeet (for loop) | 4.110 | 0.005 |
| Numba (parallel) | 3.972 | 0.006 |
| PyKeOps | 4.126 | 0.006 |
| SciPy (cdist) | 91.449 | 0.085 |
| PyTorch (cdist) | 258.244 | 0.300 |
| NumPy | 296.004 | 0.287 |
| JAX jit (blocked GEMM) | 11.648 | 0.115 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.785 | 0.717 |
| Parakeet (par.nn helpers) | 1.706 | 0.690 |
| Parakeet (par.* combinators) | 1.741 | 0.812 |
| PyTorch SDPA | 609.185 | 0.679 |
| NumPy | 6.995 | 0.036 |
| JAX jit (causal SDPA) | 3.219 | 0.102 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.698 | 0.351 |
| Parakeet (par.nn helpers) | 1.638 | 0.331 |
| Parakeet (par.* combinators) | 1.673 | 0.423 |
| PyTorch (cross_entropy) | 0.538 | 0.028 |
| NumPy | 3.613 | 0.007 |
| JAX jit (blocked logsumexp) | 4.723 | 0.187 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.714 | 0.353 |
| Parakeet (comprehension) | 0.618 | 0.342 |
| Parakeet (NumPy broadcast) | 0.640 | 0.333 |
| Parakeet (for loop) | 0.601 | 0.321 |
| Numba (parallel) | 0.107 | 2.514 |
| Numba (serial) | 0.259 | 0.386 |
| PyTorch (scatter_add) | 0.442 | 0.003 |
| NumPy | 2.653 | 0.001 |
| JAX jit (segment sum) | 1.051 | 0.114 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.31 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`2df315314424`](https://github.com/iskandr/parakeet/commit/2df315314424eca21db788b4b6f7185063fdd47a).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.31/benchmarks)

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
| Parakeet (planned) | 0.145 | 0.485 | 0.755 | 0.564 |
| Parakeet (source order) | 0.143 | 0.470 | 0.299 | 0.186 |
| JAX jit (factored) | 0.319 | 0.893 | 0.215 | 0.128 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.089 | 0.525 | 0.498 | 0.203 |
| Parakeet (source order) | 0.696 | 0.400 | 0.385 | 0.186 |
| JAX jit (factored) | 0.284 | 0.277 | 0.172 | 0.085 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.100 | 0.505 | 0.532 | 0.208 |
| Parakeet (source order) | 0.749 | 0.893 | 0.433 | 0.201 |
| JAX jit (factored) | 0.269 | 0.750 | 0.160 | 0.072 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.178 | 1.098 | 0.969 | 0.199 |
| Parakeet (separate projections) | 0.202 | 1.093 | 1.392 | 0.185 |
| JAX jit (factored) | 0.433 | 3.720 | 4.934 | 0.072 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.102 | Not run on this backend | 0.228 | — |
| Parakeet (NVRTC) | 0.115 | Not run on this backend | 0.083 | — |
| JAX jit | 0.301 | 0.726 | 0.085 | 0.017 |
| Parakeet (CPU) | Not run on this backend | 0.363 | — | 0.334 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.361 | 3.617 | 0.843 | 0.814 |
| JAX jit (sorted segment reductions) | 0.594 | 5.575 | 0.471 | 0.462 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.966 | 2.320 | 0.351 | 0.295 |
| JAX jit (rolling hyperplane JVP) | 2.813 | 8.321 | 0.217 | 0.301 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.239 | 1.804 | 0.589 | 0.724 |
| JAX jit (rolling hyperplanes) | 2.948 | 4.396 | 0.265 | 0.309 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.740 | 1.603 | 0.482 | 0.589 |
| Parakeet (Arrow input) | 3.484 | 8.798 | 0.314 | 0.228 |
| pandas Categorical | — | 0.060 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.105 | 2.379 | 0.232 | 0.176 |
| JAX jit (static dictionary) | 0.297 | 0.374 | 0.092 | 0.099 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.162 | 1.072 | 0.442 | 0.566 |
| JAX jit (packed gather) | 0.366 | 1.188 | 0.124 | 0.111 |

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
| Parakeet | 0.467 | 2.226 | 2.038 | 0.288 |
| PyTorch matmul | 0.050 | 67.851 | 0.192 | 0.083 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.472 | 2.401 | 1.258 | 0.278 |
| PyTorch matmul | 0.075 | 6.975 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.395 | 1.522 | 1.886 | 0.239 |
| PyTorch matmul | 0.032 | 72.043 | 0.147 | 0.073 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.402 | 1.341 | 1.239 | 0.259 |
| PyTorch matmul | 0.077 | 8.387 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.516 | 3.561 | 0.005 | 0.474 |
| PyTorch eager | 0.435 | 15.844 | 0.002 | 0.006 |
| torch.compile | 0.555 | 0.555 | 1.534 | 2.505 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.381 | 247.744 | 6.333 | 9.549 |
| PyTorch eager | 5.376 | 61.105 | 0.006 | 0.165 |
| torch.compile | 2.284 | 30.831 | 4.710 | 4.892 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.468 | 1.962 | 2.569 | 0.969 |
| PyTorch eager | 0.072 | 0.319 | 0.099 | 0.030 |
| torch.compile | 0.133 | 0.402 | 3.657 | 6.494 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.500 | 2.153 | 2.832 | 0.824 |
| xarray with CuPy | 0.574 | — | 0.250 | — |
| xarray with NumPy | — | 3.588 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.045 | 1.890 | 0.590 | 1.756 |
| xarray with CuPy | 0.822 | — | 0.116 | — |
| xarray with NumPy | — | 9.172 | — | 0.028 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.200 | 3.337 | 0.421 | 0.314 |
| CuPy sparse | 0.646 | — | 8.511 | — |
| SciPy sparse | — | 6.963 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.310 | 1.750 | 0.459 | 0.376 |
| CuPy | 1.911 | — | 5.445 | — |
| Parakeet (Arrow batch to result) | 1.828 | 2.995 | 0.003 | 0.002 |
| NumPy | — | 0.505 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 15.075 | 16.692 | 3.198 | 1.005 |
| CuPy | 0.972 | — | 1.138 | — |
| NumPy | — | 4.062 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.856 | 0.812 | 1.618 | 1.151 |
| CuPy | 0.822 | — | 1.780 | — |
| NumPy | — | 9.012 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.400 | 1.063 | 0.588 | 0.608 |
| CuPy | 0.473 | — | 1.012 | — |
| NumPy | — | 0.763 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.208 | 0.995 | 1.453 | 0.522 |
| CuPy | 0.282 | — | 0.298 | — |
| NumPy | — | 0.528 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.425 | 1.797 | 0.738 | 0.900 |
| CuPy | 0.948 | — | 0.089 | — |
| NumPy | — | 1.361 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.173 | 0.526 | 0.896 | 0.297 |
| CuPy | 0.140 | — | 0.265 | — |
| NumPy | — | 0.438 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.281 | 0.193 | 0.228 | 0.186 |
| RDKit bulk (CPU) | 0.026 | 0.038 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.290 | 8.726 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 4.809 | 5.468 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.31/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.212 | 0.899 | 0.595 | 0.669 |
| JAX ragged_dot | 0.341 | 5.876 | 3.521 | 0.151 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.196 | 0.414 | 0.248 | 0.214 |
| CuPy | 0.426 | — | 0.623 | — |
| NumPy | — | 2.073 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.159 | 0.213 | 0.213 | 0.172 |
| CuPy | 0.237 | — | 0.180 | — |
| NumPy | — | 0.945 | — | 0.001 |

<!-- end measurements -->
