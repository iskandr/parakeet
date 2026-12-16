# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.32 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.32) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.578 | 474.475 | 1.425 | 1.327 |
| Parakeet (comprehension) | 29.585 | 488.718 | 0.371 | 0.880 |
| Parakeet (par.* combinators) | 31.529 | 441.360 | 0.945 | 0.774 |
| Parakeet (par.map) | 29.643 | 472.329 | 0.359 | 0.904 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.324 | — | 0.295 | — |
| torch.compile | 17.731 | — | 7.398 | — |
| torch.compile (broadcast) | 74.026 | — | 7.077 | — |
| JAX jit | 130.249 | — | 0.410 | — |
| JAX jit (blocked GEMM) | 24.521 | 766.863 | 6.171 | 0.908 |
| Faiss (IndexFlatL2) | 16.254 | 88.859 | 0.120 | 0.098 |
| PyKeOps | 42.663 | 968.273 | 0.212 | 5.744 |
| Numba (parallel) | — | 1,228.587 | — | 2.182 |
| SciPy (cKDTree) | — | 2,591.234 | — | 2.860 |
| scikit-learn (brute) | — | 7,620.243 | — | 7.530 |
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
| Parakeet (NumPy style) · untiled | 7.369 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.466 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.440 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.520 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.162 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.513 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.188 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.550 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.830 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.812 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.403 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.719 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.273 | 2,455.313 | 2.259 | 2.800 |
| Parakeet (par.nn helpers) | 68.277 | 2,451.141 | 0.417 | 2.648 |
| Parakeet (comprehension) | 68.163 | 2,468.484 | 1.161 | 2.673 |
| Parakeet (par.* combinators) | 68.457 | 2,516.508 | 0.416 | 2.679 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.741 | — | 0.092 | — |
| torch.compile | 34.670 | — | 4.678 | — |
| torch.compile (broadcast) | 90.857 | — | 3.880 | — |
| JAX jit | 148.448 | — | 12.963 | — |
| JAX jit (blocked GEMM) | 48.962 | 3,659.769 | 1.604 | 3.463 |
| PyKeOps | 46.489 | 1,905.890 | 0.164 | 6.669 |
| Numba (parallel) | — | 1,941.055 | — | 3.142 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.221 | 476.750 | 3.480 | 1.240 |
| Parakeet (par.nn helpers) | 19.933 | 458.574 | 0.316 | 1.204 |
| Parakeet (par.* combinators) | 15.035 | 442.278 | 3.274 | 1.294 |
| CuPy | 123.012 | — | 6.486 | — |
| PyTorch SDPA | 12.803 | 84,696.502 | 0.081 | 92.491 |
| torch.compile | 12.911 | — | 0.151 | — |
| JAX jit | 22.462 | — | 3.374 | — |
| JAX jit (causal SDPA) | 22.359 | 1,425.138 | 0.644 | 1.475 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.617 | 3.725 | 0.557 | 0.240 |
| Parakeet (comprehension) | 13.412 | 3.823 | 0.525 | 0.240 |
| Parakeet (NumPy broadcast) | 13.397 | 3.891 | 0.345 | 0.239 |
| Parakeet (for loop) | 13.394 | 3.766 | 0.461 | 0.236 |
| CuPy | 26.372 | — | 1.170 | — |
| PyTorch (scatter_add) | 26.365 | 49.787 | 0.087 | 0.060 |
| torch.compile | 13.243 | — | 1.264 | — |
| JAX jit | 16.379 | — | 0.207 | — |
| JAX jit (segment sum) | 25.377 | 49.015 | 1.810 | 0.114 |
| Numba (parallel) | — | 2.990 | — | 1.955 |
| Numba (serial) | — | 32.203 | — | 0.295 |
| NumPy | — | 95.344 | — | 0.094 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 118.395 | Not run on this backend | 1.733 | — |
| Parakeet (BFS->DFS, CUDA) | 123.991 | Not run on this backend | 1.640 | — |
| XGBoost (CUDA hist, 1 tree) | 8.603 | — | 0.157 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 12.920 | — | 0.708 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 9.102 | — | 0.833 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 14.507 | — | 0.683 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 8.716 | — | 0.970 |
| scikit-learn (HistGB) | — | 43.395 | — | 0.071 |
| LightGBM (1 tree) | — | 3.442 | — | 0.029 |
| XGBoost (hist, 1 tree) | — | 2.362 | — | 0.012 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 75.898 | Not run on this backend | 0.092 | — |
| Parakeet (BFS->DFS, CUDA) | 83.131 | Not run on this backend | 0.087 | — |
| XGBoost (CUDA hist, 1 tree) | 8.125 | — | 0.010 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 5.380 | — | 0.006 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.249 | — | 0.005 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 5.490 | — | 0.006 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.221 | — | 0.004 |
| scikit-learn (HistGB) | — | 32.914 | — | 0.049 |
| LightGBM (1 tree) | — | 4.569 | — | 0.021 |
| XGBoost (hist, 1 tree) | — | 2.436 | — | 0.008 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.591 | 1,259.741 | 2.695 | 1.407 |
| Parakeet (par.nn helpers) | 37.608 | 1,275.275 | 0.298 | 1.401 |
| Parakeet (par.* combinators) | 37.469 | 1,263.108 | 0.701 | 1.463 |
| CuPy | 74.826 | — | 0.787 | — |
| PyTorch (cross_entropy) | 21.501 | 630.325 | 0.022 | 0.756 |
| torch.compile | 12.405 | — | 2.460 | — |
| JAX jit | 16.356 | — | 18.070 | — |
| JAX jit (blocked logsumexp) | 21.904 | 1,097.119 | 5.742 | 1.231 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.555 | 20.932 | 0.814 | 0.117 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.278 | 20.151 | 12.517 | 7.176 | 4.9e-08 | 6.6e-08 | 131 |
| Parakeet par.nn.Module FP32 | 2.483 | 23.787 | 6.019 | 5.678 | 4.4e-08 | 7.4e-08 | 110 |
| Parakeet NumPy functional TF32 | 2.351 | Not run on this backend | 13.875 | — | 7.5e-05 | — | 123 |
| Parakeet par.nn.Module TF32 | 2.499 | Not run on this backend | 8.879 | — | 7.5e-05 | — | 112 |
| torch.compile FP32 | 3.753 | 45.080 | 14.566 | 22.229 | 5.5e-08 | 6.4e-08 | — |
| torch.compile TF32 | 3.771 | — | 5.956 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 3.858 | — | 9.517 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 3.200 | 19.752 | 19.578 | 0.858 | 1.2e-07 | 1e-07 | — |
| JAX jit TF32 | 2.495 | — | 6.485 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 18.666 | 155.668 | 0.041 | 0.359 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.147 | 180.359 | 10.243 | 9.626 | 1.6e-07 | 2.1e-07 | 209 |
| Parakeet par.nn.Module FP32 | 13.766 | 169.943 | 7.565 | 8.202 | 1.6e-07 | 2.3e-07 | 191 |
| Parakeet NumPy functional TF32 | 6.814 | Not run on this backend | 10.497 | — | 7.9e-05 | — | 221 |
| Parakeet par.nn.Module TF32 | 6.943 | Not run on this backend | 7.982 | — | 7.9e-05 | — | 203 |
| torch.compile FP32 | 8.422 | 96.503 | 13.016 | 8.389 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 6.467 | — | 9.740 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 6.625 | — | 9.946 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.396 | 168.647 | 34.066 | 0.858 | 1.7e-07 | 1.8e-07 | — |
| JAX jit TF32 | 7.061 | — | 8.632 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.007 | 723.322 | 0.076 | 1.107 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 58.829 | 663.392 | 11.619 | 12.652 | 1.7e-07 | 1.6e-07 | 315 |
| Parakeet par.nn.Module FP32 | 59.387 | 667.203 | 15.082 | 12.138 | 1.9e-07 | 1.6e-07 | 290 |
| Parakeet NumPy functional TF32 | 20.516 | Not run on this backend | 10.060 | — | 8.1e-05 (4 outlier leaves) | — | 309 |
| Parakeet par.nn.Module TF32 | 22.500 | Not run on this backend | 9.095 | — | 8.2e-05 (5 outlier leaves) | — | 284 |
| torch.compile FP32 | 44.123 | 412.250 | 16.558 | 10.826 | 1.8e-07 | 1e-07 | — |
| torch.compile TF32 | 14.637 | — | 13.772 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.604 | — | 12.143 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 47.124 | 661.660 | 34.149 | 1.531 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.536 | — | 9.805 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.32/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.783 | 0.645 |
| Parakeet TF32 PTX | 7.014 | 19.294 |
| Parakeet TF32 NVRTC | 7.512 | 21.080 |
| Parakeet TF32 nvcc | 7.000 | 15.216 |
| torch.compile FP32 | 10.087 | 2.101 |
| torch.compile TF32 | 6.040 | 0.905 |
| torch.compile SDPA TF32 | 6.499 | 0.851 |
| JAX jit FP32 | 11.395 | 33.353 |
| JAX jit TF32 | 7.011 | 8.405 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 32.363 | 1,603.935 | 0.686 | 2.833 |
| Parakeet (2D comprehension) | 24.217 | 1,533.333 | 0.369 | 1.728 |
| PyTorch (CUDA eager) | 301.920 | — | 0.428 | — |
| PyTorch (CUDA torch.compile) | 16.271 | — | 101.760 | — |
| JAX (CUDA jit) | 27.379 | — | 6.200 | — |
| Numba (parallel) | — | 767.448 | — | 1.362 |
| PyTorch (shifted stencil) | — | 11,419.769 | — | 10.998 |
| JAX (jit shifted stencil) | — | 1,358.886 | — | 1.920 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.931 | 1,151.022 | 2.721 | 1.753 |
| Parakeet (online parfor, O(N) mem) | 1,322.759 | 1,676.201 | 1.400 | 2.304 |
| PyTorch (CUDA eager) | 46.526 | — | 0.287 | — |
| PyTorch (CUDA torch.compile) | 16.077 | — | 30.300 | — |
| JAX (CUDA jit) | 12.409 | — | 3.919 | — |
| SciPy (cdist + logsumexp) | — | 9,675.840 | — | 9.736 |
| Numba (parallel online) | — | 842.164 | — | 2.315 |
| PyTorch (cdist + logsumexp) | — | 1,980.356 | — | 2.058 |
| JAX (jit + logsumexp) | — | 683.123 | — | 0.808 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.740 | 515.513 | 0.332 | 0.670 |
| Parakeet (NumPy vectorized) | 10.177 | 535.523 | 0.646 | 0.860 |
| PyTorch (CUDA eager) | 875.204 | — | 0.875 | — |
| JAX (CUDA jit) | 34.738 | — | 0.206 | — |
| NumPy (vectorized RK4) | — | 23,843.330 | — | 23.793 |
| Numba (parallel) | — | 523.626 | — | 1.102 |
| PyTorch (vectorized RK4) | — | 5,852.153 | — | 5.028 |
| JAX (jit + fori_loop) | — | 3,933.987 | — | 3.833 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 818.792 | 124.874 | 1.521 | 0.476 |
| Parakeet (par.value_and_grad) | 67.915 | 713.610 | 0.888 | 0.999 |
| Parakeet (closed-form grad) | 477.870 | 660.028 | 1.285 | 0.907 |
| PyTorch (CUDA autograd) | 35.319 | — | 0.976 | — |
| JAX (CUDA jit + value_and_grad) | 31.277 | — | 1.254 | — |
| NumPy (vectorized GD) | — | 771.006 | — | 0.734 |
| Numba (parallel) | — | 102.416 | — | 1.086 |
| PyTorch (autograd GD) | — | 4,006.682 | — | 3.699 |
| JAX (jit + value_and_grad) | — | 2,314.135 | — | 2.428 |
| scikit-learn (L-BFGS solver) | — | 251.908 | — | 0.194 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.498 | 18.103 | 0.362 | 0.565 |
| JAX (sorted segment sum) | 7.815 | — | 0.191 | — |
| Parakeet (comprehension) | Not run on this backend | 18.436 | — | 0.232 |
| Parakeet (loop, 1T) | Not run on this backend | 17.240 | — | 0.248 |
| SciPy (scipy.sparse CSR) | — | 39.389 | — | 0.041 |
| Numba (parallel) | — | 14.714 | — | 0.781 |
| PyTorch (sparse CSR mm) | — | 17.374 | — | 0.034 |
| JAX (jit segment_sum) | — | 136.344 | — | 0.318 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.444 | 1.601 | 0.418 | 0.214 |
| JAX (batched anti-diagonals) | 4.865 | — | 0.184 | — |
| Parakeet (loop, 1T) | Not run on this backend | 29.478 | — | 0.216 |
| Numba (parallel) | — | 0.960 | — | 0.773 |
| NumPy (anti-diagonal batched) | — | 920.598 | — | 0.920 |
| PyTorch (anti-diagonal batched) | — | 149.093 | — | 0.138 |
| JAX (vmap + lax.scan) | — | 45.259 | — | 0.293 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.171 | 1.879 | 0.457 | 0.234 |
| JAX (jit + lax.scan) | 3.271 | 35.429 | 0.147 | 0.180 |
| NumPy (batched vectorized) | — | 406.707 | — | 0.410 |
| Numba (parallel) | — | 1.039 | — | 1.190 |
| PyTorch (batched vectorized) | — | 56.944 | — | 0.057 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.174 | 3.101 | 0.600 | 1.692 |
| Parakeet (par.map) | 0.170 | Not run on this backend | 0.325 | — |
| Parakeet (comprehension) | 0.172 | 3.106 | 0.298 | 0.157 |
| PyTorch (torch.compile) | 0.147 | — | 3.435 | — |
| PyTorch (eager) | 0.672 | — | 0.100 | — |
| JAX (jit) | 0.455 | — | 0.208 | — |
| Parakeet (par operators) | Not run on this backend | 3.381 | — | 0.167 |
| Parakeet (loop, 1T) | Not run on this backend | 3.445 | — | 0.158 |
| NumPy (broadcast) | — | 64.523 | — | 0.073 |
| Numba (parallel) | — | 1.431 | — | 0.744 |
| Numba (1T) | — | 72.010 | — | 0.241 |
| PyTorch (CPU) | — | 790.927 | — | 0.935 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.168 | Not run on this backend | 0.278 | — |
| Parakeet (comprehension) | 0.181 | 3.045 | 0.304 | 0.147 |
| JAX (jit) | 4.349 | — | 0.163 | — |
| Parakeet (par operators) | Not run on this backend | 3.087 | — | 0.154 |
| Parakeet (loop, 1T) | Not run on this backend | 75.041 | — | 0.204 |
| NumPy (vectorized) | — | 742.370 | — | 0.531 |
| Numba (parallel) | — | 5.151 | — | 0.442 |
| Numba (1T) | — | 69.329 | — | 0.210 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.401 | Not run on this backend | 0.532 | — |
| Parakeet (NumPy) | 0.402 | 0.914 | 0.536 | 0.173 |
| Parakeet (comprehension) | 0.400 | 0.779 | 0.543 | 0.186 |
| PyTorch (torch.compile) | 0.430 | — | 1.446 | — |
| JAX (jit) | 0.546 | — | 1.853 | — |
| Parakeet (par operators) | Not run on this backend | 0.847 | — | 0.178 |
| Parakeet (loop, 1T) | Not run on this backend | 13.328 | — | 0.243 |
| NumPy (broadcast) | — | 716.124 | — | 0.709 |
| Numba (parallel) | — | 1.531 | — | 0.392 |
| PyTorch (broadcast) | — | 220.874 | — | 0.247 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.504 | 6.519 | 0.434 | 0.276 |
| Parakeet (par.parfor) | 0.512 | Not run on this backend | 0.357 | — |
| Parakeet (comprehension) | 0.687 | 12.110 | 0.487 | 0.275 |
| PyTorch (torch.compile) | 0.304 | — | 5.650 | — |
| JAX (jit) | 2.353 | — | 0.127 | — |
| Parakeet (par operators) | Not run on this backend | 10.259 | — | 0.236 |
| Parakeet (loop, 1T) | Not run on this backend | 12.809 | — | 0.211 |
| NumPy (slicing) | — | 19.927 | — | 0.021 |
| Numba (parallel) | — | 1.266 | — | 0.336 |
| PyTorch (conv2d) | — | 160.584 | — | 0.184 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.357 | Not run on this backend | 0.551 | — |
| JAX (associative_scan) | 1.175 | — | 2.236 | — |
| Parakeet (parallel scan) | Not run on this backend | 11.184 | — | 0.302 |
| Parakeet (SciPy lfilter) | Not run on this backend | 11.374 | — | 0.192 |
| Parakeet (1T) | Not run on this backend | 27.030 | — | 0.164 |
| SciPy (lfilter) | — | 53.836 | — | 0.054 |
| Numba (1T) | — | 20.321 | — | 0.113 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.487 | 11.103 | 1.051 | 0.422 |
| Parakeet (comprehension) | 1.531 | 11.826 | 0.835 | 0.407 |
| PyTorch (torch.compile) | 0.472 | — | 2.500 | — |
| JAX (jit) | 0.908 | — | 0.979 | — |
| Parakeet (loop, 1T) | Not run on this backend | 103.850 | — | 0.363 |
| NumPy (matmul + add.at) | — | 107.622 | — | 0.107 |
| Numba (parallel) | — | 7.089 | — | 2.253 |
| PyTorch (cdist + scatter) | — | 184.423 | — | 0.185 |
| scikit-learn (KMeans, 1 iter) | — | 40.056 | — | 0.068 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.32/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.422 | Not run on this backend | 1.577 | — |
| Parakeet (Biotite sequences to score) | 15.509 | 2.728 | 0.857 | 0.357 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.670 | — | 0.252 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.981 | — | 0.384 |
| Parakeet (traceback, 1T) | Not run on this backend | 11.776 | — | 0.452 |
| Biopython (C PairwiseAligner) | — | 13.313 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 18.291 | — | 0.019 |
| parasail (C SIMD) | — | 8.807 | — | 0.009 |
| Numba (parallel) | — | 0.276 | — | 0.997 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.932 | Not run on this backend | 1.019 | — |
| Parakeet (list[str] to result) | 5.457 | 1.501 | 1.092 | 0.242 |
| Parakeet (pandas Arrow strings to result) | 7.473 | 1.268 | 0.702 | 0.237 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.524 | — | 0.549 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.300 | — | 0.204 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.033 | — | 0.189 |
| edlib (C++ Myers) | — | 5.333 | — | 0.005 |
| rapidfuzz (C++ SIMD) | — | 4.031 | — | 0.004 |
| Numba (parallel) | — | 0.119 | — | 1.664 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.314 | Not run on this backend | 1.798 | — |
| PyTorch (torch.compile float32) | 0.777 | — | 3.071 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 18.508 | — | 1.467 |
| Parakeet (tiled, 1T) | Not run on this backend | 21.539 | — | 0.414 |
| Parakeet (naive loop, 1T) | Not run on this backend | 15.897 | — | 0.158 |
| RDKit (C++ BulkTanimoto) | — | 232.148 | — | 0.232 |
| Numba (parallel) | — | 0.631 | — | 0.578 |
| SciPy (cdist jaccard) | — | 6,679.061 | — | 6.770 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.863 | Not run on this backend | 5.071 | — |
| Parakeet (comprehension) | 0.901 | Not run on this backend | 5.232 | — |
| Parakeet (Biotite atoms to result) | 1.729 | Not run on this backend | 5.013 | — |
| PyTorch (batched SVD) | 1.888 | 5.312 | 0.882 | 0.029 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.779 | — | 2.254 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.691 | — | 2.054 |
| Parakeet (naive loop, 1T) | Not run on this backend | 8.059 | — | 1.621 |
| NumPy (batched SVD) | — | 20.040 | — | 0.021 |
| Biotite (batched f32) | — | 18.592 | — | 0.019 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.356 | — | 2.141 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.394 | Not run on this backend | 0.322 | — |
| PyTorch (scatter_add) | 0.913 | — | 0.031 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 14.758 | — | 0.231 |
| Parakeet (scatter, 1T) | Not run on this backend | 14.510 | — | 0.165 |
| Parakeet (naive loop, 1T) | Not run on this backend | 16.066 | — | 0.164 |
| NumPy (6× bincount) | — | 23.114 | — | 0.025 |
| Numba (1T) | — | 5.981 | — | 0.183 |
| Numba (parallel) | — | 51.565 | — | 1.804 |
| PyTorch (scatter) | — | 21.143 | — | 0.018 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.179 | 1.651 | 0.725 | 0.308 |
| Parakeet (par.parfor) | 0.171 | 0.825 | 0.438 | 0.223 |
| Parakeet (NumPy) | 0.372 | 4.233 | 1.895 | 1.182 |
| Parakeet (Biotite atoms to result) | 1.934 | Not run on this backend | 6.585 | — |
| PyTorch (torch.compile) | 0.111 | — | 2.134 | — |
| JAX (jit) | 0.352 | — | 0.524 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.040 | — | 0.211 |
| NumPy (broadcast) | — | 21.605 | — | 0.027 |
| Biotite (dihedral) | — | 26.803 | — | 0.027 |
| Numba (parallel) | — | 0.259 | — | 0.686 |
| PyTorch (vectorized) | — | 10.401 | — | 0.015 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 5.024 | — | 4.011 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.877 | Not run on this backend | 0.507 | — |
| Parakeet (filter_pairs) | 3.633 | Not run on this backend | 0.585 | — |
| Parakeet (Biotite atoms to result) | 6.593 | 2.692 | 0.445 | 0.248 |
| PyTorch (cdist + nonzero) | 0.910 | — | 0.042 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.127 | — | 0.636 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.616 | — | 0.220 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.248 | — | 0.226 |
| Parakeet (loop, 1T) | Not run on this backend | 15.398 | — | 0.211 |
| SciPy (cKDTree.query_pairs) | — | 4.617 | — | 0.005 |
| Biotite (CellList) | — | 5.911 | — | 0.008 |
| Numba (parallel O(N^2)) | — | 1.274 | — | 0.881 |
| SciPy (cdist full matrix) | — | 82.652 | — | 0.088 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 91.653 | 99.893 | 1.831 | 0.438 |
| Parakeet (FASTQ text pairs to result) | 166.269 | 101.041 | 0.811 | 0.448 |
| Parakeet (read comprehension) | Not run on this backend | 100.472 | — | 0.489 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 151.844 | — | 0.469 |
| Numba (parallel rolling) | — | 431.560 | — | 3.171 |
| Biotite (KmerAlphabet) | — | 4,456.819 | — | 7.926 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.992 | Not run on this backend | 1.076 | — |
| Parakeet (list[str] to result) | 7.709 | 3.064 | 0.318 | 0.166 |
| Parakeet (packed, multicore) | Not run on this backend | 0.787 | — | 0.484 |
| Parakeet (packed, 1T) | Not run on this backend | 7.487 | — | 0.396 |
| Numba (same unitig scoring, parallel) | — | 0.256 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 19.149 | Not run on this backend | 1.067 | — |
| Parakeet (list[str] to abundance) | 76.306 | 43.523 | 1.730 | 0.650 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 8.136 | — | 0.566 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 117.321 | — | 0.587 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 63.390 | — | 0.491 |
| Numba (parallel EC + EM) | — | 8.906 | — | 3.574 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 22.227 | 3.787 | 2.568 | 0.798 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 2.789 | — | 1.370 |
| Parakeet (1T) | Not run on this backend | 21.517 | — | 0.026 |
| Numba (parallel, 32T) | — | 9.164 | — | 9.856 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,504.110 | — | 1.485 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.334 | 1.454 | 0.929 | 0.548 |
| Parakeet (pandas, dense keys) | 1.403 | 1.981 | 0.616 | 0.771 |
| Parakeet (SeriesGroupBy .agg) | 1.554 | 2.046 | 0.431 | 0.431 |
| Parakeet (pandas, dynamic keys) | 14.219 | 11.682 | 1.851 | 0.834 |
| Parakeet (direct pd.DataFrame) | 12.455 | 18.911 | 0.765 | 0.835 |
| pandas (eager) | — | 15.665 | — | 0.022 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 57.252 | 50.940 | 1.302 | 1.133 |
| Parakeet (direct pd.DataFrame) | 81.034 | 40.106 | 1.069 | 1.108 |
| pandas (eager) | — | 33.370 | — | 0.033 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 28.227 | 15.753 | 1.030 | 0.896 |
| Parakeet (direct pd.DataFrame) | 34.124 | 18.114 | 1.476 | 0.576 |
| pandas (eager) | — | 6.485 | — | 0.009 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.322 | 1.324 | 0.430 | 0.290 |
| Parakeet (direct pd.DataFrame) | 2.054 | 2.217 | 0.291 | 0.229 |
| pandas (eager) | — | 3.933 | — | 0.005 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.496 | 1.813 | 1.051 | 0.669 |
| Parakeet (direct pd.Series) | 10.909 | 1.996 | 0.606 | 0.442 |
| pandas (eager) | — | 17.567 | — | 0.027 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.828 | 4.427 | 1.000 | 0.436 |
| Parakeet (direct pd.Series) | 14.066 | 4.609 | 0.454 | 0.293 |
| pandas (eager) | — | 32.269 | — | 0.025 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.311 | 1.385 | 0.402 | 0.360 |
| Parakeet (direct pd.Series Arrow) | 1.632 | 1.743 | 0.272 | 0.221 |
| pandas (eager, object str) | — | 14.605 | — | 0.017 |
| pandas (eager, pyarrow str) | — | 15.163 | — | 0.018 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.161 | 8.092 | 0.943 | 0.506 |
| Parakeet (direct pd.Series Float64) | 13.338 | 9.832 | 0.676 | 0.314 |
| pandas (eager) | — | 23.088 | — | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.011 | 1.733 | 1.116 | 0.242 |
| Parakeet (direct pd.DataFrame) | 1.717 | 2.488 | 0.256 | 0.218 |
| pandas (eager) | — | 19.095 | — | 0.028 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.993 | 0.249 | 0.262 | 0.180 |
| Python class + NumPy (eager) | — | 1.052 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.612 | 1.957 | 0.218 | 0.136 |
| Parakeet (Alphabet LUT) | 1.622 | 0.707 | 0.208 | 0.138 |
| Parakeet (loop) | 1.117 | Not run on this backend | 0.220 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.365 | — | 0.160 |
| NumPy (broadcast) | — | 12.133 | — | 0.011 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 18.800 | 1.206 | 1.311 | 0.987 |
| pandas (eager) | — | 0.340 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.098 | 0.599 | 0.305 | 0.186 |
| pandas (eager) | — | 0.688 | — | 0.001 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.597 | 1.353 | 0.332 | 0.238 |
| pandas (eager) | — | 3.139 | — | 0.006 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.018 | 1.443 | 0.380 | 0.305 |
| pandas (eager) | — | 2.521 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.379 | 0.614 |
| Parakeet (comprehension) | 0.389 | 0.287 |
| Parakeet (par.* combinators) | 0.356 | 0.290 |
| Parakeet (par.map) | 0.326 | 0.284 |
| Parakeet (for loop) | 0.357 | 0.292 |
| Numba (parallel) | 0.032 | 0.728 |
| Faiss (IndexFlatL2) | 0.044 | 0.004 |
| SciPy (cKDTree) | 5.388 | 0.007 |
| scikit-learn (brute) | 0.787 | 0.014 |
| PyKeOps | 0.057 | 4.541 |
| PyTorch (cdist) | 146.408 | 0.189 |
| NumPy | 6.604 | 0.010 |
| JAX jit (blocked GEMM) | 1.339 | 0.148 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.030 | 0.296 |
| Parakeet (par.nn helpers) | 1.069 | 0.223 |
| Parakeet (comprehension) | 1.064 | 0.252 |
| Parakeet (par.* combinators) | 1.089 | 0.221 |
| Parakeet (for loop) | 0.810 | 0.230 |
| Numba (parallel) | 0.089 | 1.162 |
| PyKeOps | 0.137 | 4.675 |
| SciPy (cdist) | 0.719 | 0.008 |
| PyTorch (cdist) | 138.045 | 0.148 |
| NumPy | 7.311 | 0.008 |
| JAX jit (blocked GEMM) | 0.923 | 0.076 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.263 | 0.003 |
| Parakeet (comprehension) | 1.239 | 0.002 |
| Parakeet (par.* combinators) | 1.101 | 0.002 |
| Parakeet (par.map) | 1.223 | 0.002 |
| Parakeet (for loop) | 1.128 | 0.001 |
| Numba (parallel) | 2.115 | 0.003 |
| Faiss (IndexFlatL2) | 0.565 | 0.001 |
| SciPy (cKDTree) | 9.829 | 0.012 |
| scikit-learn (brute) | 13.633 | 0.014 |
| PyKeOps | 1.716 | 0.004 |
| PyTorch (cdist) | 158.037 | 0.167 |
| NumPy | 185.277 | 0.183 |
| JAX jit (blocked GEMM) | 5.090 | 0.068 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.075 | 0.006 |
| Parakeet (par.nn helpers) | 5.031 | 0.006 |
| Parakeet (comprehension) | 4.831 | 0.006 |
| Parakeet (par.* combinators) | 4.739 | 0.006 |
| Parakeet (for loop) | 4.823 | 0.005 |
| Numba (parallel) | 3.435 | 0.004 |
| PyKeOps | 3.476 | 0.005 |
| SciPy (cdist) | 54.152 | 0.055 |
| PyTorch (cdist) | 156.840 | 0.196 |
| NumPy | 195.126 | 0.199 |
| JAX jit (blocked GEMM) | 7.906 | 0.078 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.943 | 0.579 |
| Parakeet (par.nn helpers) | 0.928 | 0.584 |
| Parakeet (par.* combinators) | 0.976 | 0.663 |
| PyTorch SDPA | 447.477 | 0.384 |
| NumPy | 5.352 | 0.022 |
| JAX jit (causal SDPA) | 2.330 | 0.087 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.047 | 0.277 |
| Parakeet (par.nn helpers) | 1.046 | 0.281 |
| Parakeet (par.* combinators) | 1.046 | 0.324 |
| PyTorch (cross_entropy) | 0.395 | 0.005 |
| NumPy | 2.116 | 0.003 |
| JAX jit (blocked logsumexp) | 2.709 | 0.100 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.436 | 0.239 |
| Parakeet (comprehension) | 0.432 | 0.228 |
| Parakeet (NumPy broadcast) | 0.419 | 0.230 |
| Parakeet (for loop) | 0.490 | 0.218 |
| Numba (parallel) | 0.090 | 1.836 |
| Numba (serial) | 0.204 | 0.292 |
| PyTorch (scatter_add) | 0.362 | 0.001 |
| NumPy | 0.619 | 0.001 |
| JAX jit (segment sum) | 0.577 | 0.078 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.32 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`ecc330f408d1`](https://github.com/iskandr/parakeet/commit/ecc330f408d16e6e8fb16208477cbe5e4c77f03f).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.32/benchmarks)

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
| Parakeet (planned) | 0.148 | 0.308 | 0.930 | 0.428 |
| Parakeet (source order) | 0.144 | 0.330 | 0.355 | 0.141 |
| JAX jit (factored) | 0.333 | 0.575 | 0.225 | 0.099 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.104 | 0.358 | 0.609 | 0.151 |
| Parakeet (source order) | 0.838 | 0.363 | 0.471 | 0.135 |
| JAX jit (factored) | 0.297 | 0.185 | 0.202 | 0.040 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.110 | 0.427 | 0.600 | 0.167 |
| Parakeet (source order) | 0.918 | 0.652 | 0.499 | 0.155 |
| JAX jit (factored) | 0.313 | 0.455 | 0.169 | 0.054 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.214 | 0.593 | 1.198 | 0.156 |
| Parakeet (separate projections) | 0.213 | 0.602 | 1.682 | 0.149 |
| JAX jit (factored) | 0.414 | 2.397 | 5.088 | 0.049 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.110 | Not run on this backend | 0.254 | — |
| Parakeet (NVRTC) | 0.108 | Not run on this backend | 0.100 | — |
| JAX jit | 0.308 | 0.585 | 0.092 | 0.012 |
| Parakeet (CPU) | Not run on this backend | 0.321 | — | 0.306 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.346 | 2.830 | 0.953 | 0.638 |
| JAX jit (sorted segment reductions) | 0.576 | 4.055 | 0.426 | 0.338 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.486 | 1.689 | 0.408 | 0.273 |
| JAX jit (rolling hyperplane JVP) | 3.290 | 4.419 | 0.213 | 0.181 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.521 | 1.714 | 0.678 | 0.629 |
| JAX jit (rolling hyperplanes) | 3.708 | 1.416 | 0.272 | 0.216 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.808 | 0.862 | 0.582 | 0.446 |
| Parakeet (Arrow input) | 4.558 | 6.184 | 0.339 | 0.164 |
| pandas Categorical | — | 0.032 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.105 | 1.585 | 0.240 | 0.132 |
| JAX jit (static dictionary) | 0.309 | 0.367 | 0.101 | 0.073 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.178 | 0.562 | 0.525 | 0.417 |
| JAX jit (packed gather) | 0.293 | 0.620 | 0.133 | 0.076 |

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
| Parakeet | 0.401 | 0.955 | 2.406 | 0.218 |
| PyTorch matmul | 0.040 | 31.912 | 0.227 | 0.032 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.403 | 0.444 | 1.551 | 0.223 |
| PyTorch matmul | 0.068 | 6.168 | 0.001 | 0.006 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.400 | 0.851 | 2.378 | 0.193 |
| PyTorch matmul | 0.038 | 0.048 | 0.166 | 0.006 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.403 | 0.628 | 1.578 | 0.201 |
| PyTorch matmul | 0.073 | 0.040 | 0.001 | 0.004 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.069 | 1.893 | 0.005 | 0.345 |
| PyTorch eager | 0.475 | 8.847 | 0.001 | 0.004 |
| torch.compile | 0.479 | 0.340 | 1.733 | 1.675 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.643 | 106.836 | 7.697 | 7.818 |
| PyTorch eager | 5.799 | 30.806 | 0.007 | 0.037 |
| torch.compile | 2.582 | 23.626 | 5.051 | 3.374 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.433 | 0.933 | 2.994 | 0.726 |
| PyTorch eager | 0.066 | 0.232 | 0.121 | 0.018 |
| torch.compile | 0.124 | 0.158 | 4.042 | 4.233 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.465 | 2.174 | 3.336 | 0.706 |
| xarray with CuPy | 0.583 | — | 0.292 | — |
| xarray with NumPy | — | 3.083 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.724 | 1.661 | 0.707 | 1.343 |
| xarray with CuPy | 0.814 | — | 0.143 | — |
| xarray with NumPy | — | 8.187 | — | 0.015 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.229 | 2.348 | 0.479 | 0.245 |
| CuPy sparse | 0.587 | — | 10.960 | — |
| SciPy sparse | — | 4.992 | — | 0.008 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.359 | 1.299 | 0.531 | 0.283 |
| CuPy | 1.756 | — | 7.497 | — |
| Parakeet (Arrow batch to result) | 1.805 | 1.904 | 0.003 | 0.002 |
| NumPy | — | 0.369 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 17.600 | 13.673 | 3.905 | 0.761 |
| CuPy | 0.930 | — | 1.330 | — |
| NumPy | — | 3.271 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.055 | 0.626 | 1.974 | 0.845 |
| CuPy | 0.885 | — | 2.185 | — |
| NumPy | — | 6.927 | — | 0.005 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.432 | 0.724 | 0.726 | 0.549 |
| CuPy | 0.515 | — | 1.317 | — |
| NumPy | — | 0.500 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.189 | 0.784 | 1.657 | 0.423 |
| CuPy | 0.316 | — | 0.349 | — |
| NumPy | — | 0.337 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.393 | 1.329 | 0.898 | 0.683 |
| CuPy | 0.902 | — | 0.110 | — |
| NumPy | — | 0.962 | — | 0.001 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.190 | 0.395 | 1.038 | 0.215 |
| CuPy | 0.124 | — | 0.323 | — |
| NumPy | — | 0.261 | — | 0.000 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.264 | 0.203 | 0.257 | 0.145 |
| RDKit bulk (CPU) | 0.031 | 0.018 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.823 | 6.055 | 0.011 | 0.007 |
| RDKit parse and bulk (CPU) | 5.685 | 3.253 | 0.006 | 0.003 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.32/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.193 | 0.653 | 0.670 | 0.521 |
| JAX ragged_dot | 0.385 | 4.388 | 3.802 | 0.118 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.174 | 0.452 | 0.277 | 0.174 |
| CuPy | 0.431 | — | 0.767 | — |
| NumPy | — | 1.308 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.170 | 0.376 | 0.241 | 0.146 |
| CuPy | 0.261 | — | 0.218 | — |
| NumPy | — | 0.779 | — | 0.001 |

<!-- end measurements -->
