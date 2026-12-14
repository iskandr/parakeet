# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.23 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.23) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.483 | 415.202 | 1.021 | 1.314 |
| Parakeet (comprehension) | 29.473 | 397.097 | 0.274 | 0.773 |
| Parakeet (par.* combinators) | 31.383 | 337.383 | 0.711 | 0.721 |
| Parakeet (par.map) | 29.428 | 396.981 | 0.272 | 0.748 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.264 | — | 0.191 | — |
| torch.compile | 17.848 | — | 4.888 | — |
| torch.compile (broadcast) | 73.541 | — | 6.688 | — |
| JAX jit | 130.170 | — | 0.340 | — |
| JAX jit (blocked GEMM) | 28.026 | 686.370 | 2.011 | 0.980 |
| Faiss (IndexFlatL2) | 18.309 | 1,098.260 | 0.086 | 1.222 |
| PyKeOps | 42.576 | 1,208.406 | 0.156 | 7.682 |
| Numba (parallel) | — | 1,554.457 | — | 2.744 |
| SciPy (cKDTree) | — | 8,326.037 | — | 8.174 |
| scikit-learn (brute) | — | 9,682.423 | — | 9.691 |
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
| Parakeet (NumPy style) · untiled | 8.918 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.435 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.880 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.479 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.246 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.650 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.303 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.722 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.195 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.868 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.610 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.713 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.179 | 2,286.130 | 1.870 | 2.726 |
| Parakeet (par.nn helpers) | 68.164 | 2,281.900 | 0.333 | 2.554 |
| Parakeet (comprehension) | 68.163 | 2,283.979 | 0.976 | 2.575 |
| Parakeet (par.* combinators) | 68.172 | 2,286.784 | 0.343 | 2.545 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.646 | — | 0.087 | — |
| torch.compile | 34.364 | — | 3.499 | — |
| torch.compile (broadcast) | 90.876 | — | 2.984 | — |
| JAX jit | 148.274 | — | 7.599 | — |
| JAX jit (blocked GEMM) | 49.069 | 4,195.967 | 1.314 | 4.879 |
| PyKeOps | 46.367 | 2,243.059 | 0.134 | 8.416 |
| Numba (parallel) | — | 2,270.654 | — | 3.984 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.363 | 459.568 | 2.702 | 1.171 |
| Parakeet (par.nn helpers) | 19.900 | 454.721 | 0.243 | 1.163 |
| Parakeet (par.* combinators) | 17.737 | 460.294 | 2.628 | 1.251 |
| CuPy | 122.976 | — | 4.226 | — |
| PyTorch SDPA | 12.487 | 85,289.029 | 0.049 | 94.262 |
| torch.compile | 12.516 | — | 0.103 | — |
| JAX jit | 22.280 | — | 2.979 | — |
| JAX jit (causal SDPA) | 22.301 | 1,753.262 | 0.508 | 1.801 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 14.612 | 9.492 | 0.403 | 0.301 |
| Parakeet (comprehension) | 13.352 | 10.316 | 0.340 | 0.289 |
| Parakeet (NumPy broadcast) | 13.354 | 10.044 | 0.258 | 0.291 |
| Parakeet (for loop) | 13.391 | 12.323 | 0.296 | 0.286 |
| CuPy | 26.369 | — | 0.813 | — |
| PyTorch (scatter_add) | 26.373 | 59.616 | 0.062 | 0.081 |
| torch.compile | 13.217 | — | 0.873 | — |
| JAX jit | 13.018 | — | 0.151 | — |
| JAX jit (segment sum) | 25.225 | 56.223 | 0.140 | 0.159 |
| Numba (parallel) | — | 9.444 | — | 2.432 |
| Numba (serial) | — | 38.916 | — | 0.383 |
| NumPy | — | 107.428 | — | 0.110 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 106.130 | Not run on this backend | 1.317 | — |
| Parakeet (BFS->DFS, CUDA) | 112.755 | Not run on this backend | 1.124 | — |
| XGBoost (CUDA hist, 1 tree) | 4.852 | — | 0.057 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 22.383 | — | 0.908 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 12.143 | — | 1.008 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 23.676 | — | 0.848 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.668 | — | 1.165 |
| scikit-learn (HistGB) | — | 74.664 | — | 0.108 |
| LightGBM (1 tree) | — | 5.075 | — | 0.035 |
| XGBoost (hist, 1 tree) | — | 3.191 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 65.237 | Not run on this backend | 0.068 | — |
| Parakeet (BFS->DFS, CUDA) | 70.363 | Not run on this backend | 0.072 | — |
| XGBoost (CUDA hist, 1 tree) | 6.855 | — | 0.007 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 8.501 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 4.757 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.191 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.729 | — | 0.006 |
| scikit-learn (HistGB) | — | 59.066 | — | 0.078 |
| LightGBM (1 tree) | — | 6.500 | — | 0.025 |
| XGBoost (hist, 1 tree) | — | 2.848 | — | 0.009 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.455 | 2,012.653 | 1.633 | 2.358 |
| Parakeet (par.nn helpers) | 37.457 | 1,963.359 | 0.230 | 2.196 |
| Parakeet (par.* combinators) | 37.331 | 1,987.481 | 0.556 | 2.203 |
| CuPy | 74.881 | — | 0.575 | — |
| PyTorch (cross_entropy) | 21.445 | 700.039 | 0.022 | 0.777 |
| torch.compile | 11.600 | — | 1.676 | — |
| JAX jit | 15.581 | — | 4.426 | — |
| JAX jit (blocked logsumexp) | 21.281 | 1,793.774 | 0.698 | 1.925 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.785 | 38.508 | 0.398 | 0.170 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.176 | 33.617 | 7.125 | 8.424 | 4.9e-08 | 1e-07 | 123 |
| Parakeet par.nn.Module FP32 | 2.195 | 29.925 | 4.353 | 7.816 | 4.4e-08 | 1.1e-07 | 100 |
| Parakeet NumPy functional TF32 | 2.246 | Not run on this backend | 8.952 | — | 7.5e-05 | — | 113 |
| Parakeet par.nn.Module TF32 | 2.174 | Not run on this backend | 6.203 | — | 7.5e-05 | — | 102 |
| torch.compile FP32 | 2.572 | 67.923 | 11.718 | 21.910 | 6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.493 | — | 4.058 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.689 | — | 7.384 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.465 | 31.914 | 15.045 | 1.195 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.011 | — | 5.074 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 12.003 | 220.850 | 0.023 | 0.534 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.234 | 324.843 | 7.699 | 14.675 | 1.6e-07 | 2.1e-07 | 196 |
| Parakeet par.nn.Module FP32 | 13.060 | 245.115 | 5.541 | 13.677 | 1.6e-07 | 2.1e-07 | 177 |
| Parakeet NumPy functional TF32 | 5.940 | Not run on this backend | 8.046 | — | 7.9e-05 | — | 208 |
| Parakeet par.nn.Module TF32 | 5.953 | Not run on this backend | 6.127 | — | 7.9e-05 | — | 189 |
| torch.compile FP32 | 9.891 | 123.909 | 8.464 | 10.950 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.903 | — | 6.420 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.062 | — | 6.913 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.605 | 229.475 | 23.226 | 1.177 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.703 | — | 6.555 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.599 | 948.392 | 0.071 | 1.436 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 53.454 | 1,302.997 | 7.842 | 24.770 | 1.6e-07 | 1.2e-07 | 273 |
| Parakeet par.nn.Module FP32 | 52.903 | 1,236.123 | 7.471 | 24.953 | 1.7e-07 | 1.3e-07 | 246 |
| Parakeet NumPy functional TF32 | 20.217 | Not run on this backend | 8.060 | — | 8.1e-05 (4 outlier leaves) | — | 291 |
| Parakeet par.nn.Module TF32 | 21.069 | Not run on this backend | 7.246 | — | 8.2e-05 (5 outlier leaves) | — | 264 |
| torch.compile FP32 | 44.012 | 745.006 | 10.997 | 15.157 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.175 | — | 9.005 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.738 | — | 8.011 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.336 | 1,019.940 | 24.827 | 2.343 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 17.577 | — | 7.264 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.23/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.007 | 0.420 |
| Parakeet TF32 PTX | 5.863 | 14.157 |
| Parakeet TF32 NVRTC | 5.922 | 11.119 |
| Parakeet TF32 nvcc | 5.674 | 10.996 |
| torch.compile FP32 | 10.009 | 1.412 |
| torch.compile TF32 | 3.839 | 0.518 |
| torch.compile SDPA TF32 | 4.080 | 0.485 |
| JAX jit FP32 | 11.071 | 21.728 |
| JAX jit TF32 | 5.646 | 6.346 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.060 | 2,060.565 | 0.493 | 3.748 |
| Parakeet (2D comprehension) | 24.512 | 2,088.020 | 0.276 | 2.276 |
| PyTorch (CUDA eager) | 301.723 | — | 0.344 | — |
| PyTorch (CUDA torch.compile) | 16.222 | — | 76.948 | — |
| JAX (CUDA jit) | 23.935 | — | 4.271 | — |
| Numba (parallel) | — | 1,099.493 | — | 2.048 |
| PyTorch (shifted stencil) | — | 16,597.323 | — | 15.249 |
| JAX (jit shifted stencil) | — | 1,917.812 | — | 2.775 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.476 | 1,234.355 | 1.974 | 2.066 |
| Parakeet (online parfor, O(N) mem) | 848.166 | 1,718.774 | 1.278 | 2.383 |
| PyTorch (CUDA eager) | 46.167 | — | 0.221 | — |
| PyTorch (CUDA torch.compile) | 15.941 | — | 18.847 | — |
| JAX (CUDA jit) | 12.235 | — | 4.219 | — |
| SciPy (cdist + logsumexp) | — | 20,835.252 | — | 20.818 |
| Numba (parallel online) | — | 983.207 | — | 3.097 |
| PyTorch (cdist + logsumexp) | — | 3,076.113 | — | 3.148 |
| JAX (jit + logsumexp) | — | 1,140.997 | — | 1.385 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.662 | 605.375 | 0.232 | 0.785 |
| Parakeet (NumPy vectorized) | 10.299 | 621.345 | 0.478 | 1.065 |
| PyTorch (CUDA eager) | 870.809 | — | 0.872 | — |
| JAX (CUDA jit) | 34.647 | — | 0.159 | — |
| NumPy (vectorized RK4) | — | 42,234.569 | — | 41.170 |
| Numba (parallel) | — | 591.285 | — | 1.245 |
| PyTorch (vectorized RK4) | — | 9,480.628 | — | 8.864 |
| JAX (jit + fori_loop) | — | 5,893.123 | — | 6.654 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 813.451 | 727.738 | 1.385 | 1.130 |
| Parakeet (par.value_and_grad) | 67.875 | 2,585.546 | 0.711 | 2.828 |
| Parakeet (closed-form grad) | 67.709 | 2,587.718 | 0.592 | 2.939 |
| PyTorch (CUDA autograd) | 35.008 | — | 0.114 | — |
| JAX (CUDA jit + value_and_grad) | 31.116 | — | 0.332 | — |
| NumPy (vectorized GD) | — | 2,917.837 | — | 2.925 |
| Numba (parallel) | — | 232.766 | — | 1.583 |
| PyTorch (autograd GD) | — | 4,666.324 | — | 4.585 |
| JAX (jit + value_and_grad) | — | 3,656.910 | — | 3.419 |
| scikit-learn (L-BFGS solver) | — | 647.981 | — | 0.566 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.203 | 26.509 | 0.282 | 0.711 |
| JAX (sorted segment sum) | 6.585 | — | 0.151 | — |
| Parakeet (comprehension) | Not run on this backend | 21.076 | — | 0.280 |
| Parakeet (loop, 1T) | Not run on this backend | 25.554 | — | 0.309 |
| SciPy (scipy.sparse CSR) | — | 56.278 | — | 0.057 |
| Numba (parallel) | — | 15.715 | — | 1.060 |
| PyTorch (sparse CSR mm) | — | 18.067 | — | 0.034 |
| JAX (jit segment_sum) | — | 197.891 | — | 0.395 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.027 | 1.596 | 0.308 | 0.315 |
| JAX (batched anti-diagonals) | 3.684 | — | 0.126 | — |
| Parakeet (loop, 1T) | Not run on this backend | 26.724 | — | 0.252 |
| Numba (parallel) | — | 0.860 | — | 0.960 |
| NumPy (anti-diagonal batched) | — | 1,016.545 | — | 1.036 |
| PyTorch (anti-diagonal batched) | — | 180.569 | — | 0.212 |
| JAX (vmap + lax.scan) | — | 65.879 | — | 0.389 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.267 | 2.354 | 0.343 | 0.294 |
| JAX (jit + lax.scan) | 3.036 | 36.239 | 0.122 | 0.228 |
| NumPy (batched vectorized) | — | 362.962 | — | 0.382 |
| Numba (parallel) | — | 3.741 | — | 1.492 |
| PyTorch (batched vectorized) | — | 74.948 | — | 0.078 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.184 | 3.718 | 0.397 | 2.256 |
| Parakeet (par.map) | 0.176 | Not run on this backend | 0.231 | — |
| Parakeet (comprehension) | 0.178 | 4.026 | 0.221 | 0.189 |
| PyTorch (torch.compile) | 0.126 | — | 2.227 | — |
| PyTorch (eager) | 0.661 | — | 0.050 | — |
| JAX (jit) | 0.273 | — | 0.147 | — |
| Parakeet (par operators) | Not run on this backend | 3.750 | — | 0.209 |
| Parakeet (loop, 1T) | Not run on this backend | 3.897 | — | 0.201 |
| NumPy (broadcast) | — | 110.558 | — | 0.134 |
| Numba (parallel) | — | 1.960 | — | 1.054 |
| Numba (1T) | — | 83.620 | — | 0.331 |
| PyTorch (CPU) | — | 1,012.240 | — | 1.144 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.171 | Not run on this backend | 0.198 | — |
| Parakeet (comprehension) | 0.156 | 3.515 | 0.242 | 0.188 |
| JAX (jit) | 4.244 | — | 0.128 | — |
| Parakeet (par operators) | Not run on this backend | 3.570 | — | 0.195 |
| Parakeet (loop, 1T) | Not run on this backend | 85.599 | — | 0.239 |
| NumPy (vectorized) | — | 1,368.326 | — | 1.119 |
| Numba (parallel) | — | 5.949 | — | 0.592 |
| Numba (1T) | — | 80.662 | — | 0.287 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.380 | Not run on this backend | 0.412 | — |
| Parakeet (NumPy) | 0.381 | 1.269 | 0.402 | 0.224 |
| Parakeet (comprehension) | 0.380 | 1.221 | 0.423 | 0.232 |
| PyTorch (torch.compile) | 0.403 | — | 0.984 | — |
| JAX (jit) | 0.435 | — | 1.622 | — |
| Parakeet (par operators) | Not run on this backend | 1.277 | — | 0.227 |
| Parakeet (loop, 1T) | Not run on this backend | 17.918 | — | 0.312 |
| NumPy (broadcast) | — | 918.254 | — | 0.929 |
| Numba (parallel) | — | 1.788 | — | 0.511 |
| PyTorch (broadcast) | — | 301.722 | — | 0.336 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.482 | 7.198 | 0.317 | 0.329 |
| Parakeet (par.parfor) | 0.460 | Not run on this backend | 0.258 | — |
| Parakeet (comprehension) | 0.643 | 15.239 | 0.368 | 0.332 |
| PyTorch (torch.compile) | 0.275 | — | 2.680 | — |
| JAX (jit) | 2.109 | — | 0.076 | — |
| Parakeet (par operators) | Not run on this backend | 12.711 | — | 0.290 |
| Parakeet (loop, 1T) | Not run on this backend | 15.643 | — | 0.254 |
| NumPy (slicing) | — | 24.806 | — | 0.027 |
| Numba (parallel) | — | 2.162 | — | 0.499 |
| PyTorch (conv2d) | — | 72.421 | — | 0.087 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.364 | Not run on this backend | 0.372 | — |
| JAX (associative_scan) | 0.811 | — | 1.319 | — |
| Parakeet (parallel scan) | Not run on this backend | 11.167 | — | 0.242 |
| Parakeet (SciPy lfilter) | Not run on this backend | 13.980 | — | 0.389 |
| Parakeet (1T) | Not run on this backend | 30.776 | — | 0.190 |
| SciPy (lfilter) | — | 62.181 | — | 0.060 |
| Numba (1T) | — | 24.154 | — | 0.150 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.520 | 15.419 | 0.758 | 0.502 |
| Parakeet (comprehension) | 1.646 | 20.695 | 0.633 | 0.490 |
| PyTorch (torch.compile) | 0.381 | — | 1.649 | — |
| JAX (jit) | 0.809 | — | 0.367 | — |
| Parakeet (loop, 1T) | Not run on this backend | 96.954 | — | 0.471 |
| NumPy (matmul + add.at) | — | 130.762 | — | 0.138 |
| Numba (parallel) | — | 8.826 | — | 2.985 |
| PyTorch (cdist + scatter) | — | 248.953 | — | 0.280 |
| scikit-learn (KMeans, 1 iter) | — | 51.021 | — | 0.102 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.23/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.352 | Not run on this backend | 0.416 | — |
| Parakeet (Biotite sequences to score) | 14.354 | 3.663 | 0.568 | 0.441 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.890 | — | 0.317 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.492 | — | 0.497 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.307 | — | 0.701 |
| Biopython (C PairwiseAligner) | — | 14.376 | — | 0.016 |
| Biotite (Cython align_optimal) | — | 22.992 | — | 0.024 |
| parasail (C SIMD) | — | 12.527 | — | 0.012 |
| Numba (parallel) | — | 0.353 | — | 1.254 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.890 | Not run on this backend | 0.676 | — |
| Parakeet (list[str] to result) | 4.104 | 2.065 | 0.522 | 0.297 |
| Parakeet (pandas Arrow strings to result) | 4.114 | 1.351 | 0.293 | 0.297 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.814 | — | 0.709 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.530 | — | 0.260 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.829 | — | 0.229 |
| edlib (C++ Myers) | — | 6.858 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.779 | — | 0.005 |
| Numba (parallel) | — | 0.140 | — | 2.378 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.294 | Not run on this backend | 1.365 | — |
| PyTorch (torch.compile float32) | 0.747 | — | 1.907 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 27.407 | — | 1.828 |
| Parakeet (tiled, 1T) | Not run on this backend | 54.762 | — | 0.434 |
| Parakeet (naive loop, 1T) | Not run on this backend | 56.020 | — | 0.236 |
| RDKit (C++ BulkTanimoto) | — | 294.607 | — | 0.332 |
| Numba (parallel) | — | 1.667 | — | 0.781 |
| SciPy (cdist jaccard) | — | 7,456.449 | — | 7.483 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.057 | Not run on this backend | 3.793 | — |
| Parakeet (comprehension) | 1.075 | Not run on this backend | 3.873 | — |
| Parakeet (Biotite atoms to result) | 1.622 | Not run on this backend | 3.668 | — |
| PyTorch (batched SVD) | 1.604 | 7.219 | 0.659 | 0.027 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.236 | — | 2.776 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.996 | — | 2.572 |
| Parakeet (naive loop, 1T) | Not run on this backend | 10.611 | — | 1.988 |
| NumPy (batched SVD) | — | 26.579 | — | 0.028 |
| Biotite (batched f32) | — | 27.208 | — | 0.027 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.045 | — | 2.796 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.352 | Not run on this backend | 0.234 | — |
| PyTorch (scatter_add) | 0.816 | — | 0.023 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 20.421 | — | 0.307 |
| Parakeet (scatter, 1T) | Not run on this backend | 20.201 | — | 0.220 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.257 | — | 0.208 |
| NumPy (6× bincount) | — | 38.212 | — | 0.043 |
| Numba (1T) | — | 9.700 | — | 0.264 |
| Numba (parallel) | — | 53.893 | — | 3.188 |
| PyTorch (scatter) | — | 29.548 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.115 | 2.398 | 0.528 | 0.386 |
| Parakeet (par.parfor) | 0.111 | 1.183 | 0.320 | 0.275 |
| Parakeet (NumPy) | 0.346 | 6.549 | 1.228 | 1.588 |
| Parakeet (Biotite atoms to result) | 1.538 | Not run on this backend | 3.731 | — |
| PyTorch (torch.compile) | 0.074 | — | 1.329 | — |
| JAX (jit) | 0.233 | — | 0.307 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.831 | — | 0.261 |
| NumPy (broadcast) | — | 43.473 | — | 0.047 |
| Biotite (dihedral) | — | 46.996 | — | 0.049 |
| Numba (parallel) | — | 0.376 | — | 0.978 |
| PyTorch (vectorized) | — | 14.432 | — | 0.022 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 7.961 | — | 4.629 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.520 | Not run on this backend | 0.376 | — |
| Parakeet (filter_pairs) | 2.827 | Not run on this backend | 0.445 | — |
| Parakeet (Biotite atoms to result) | 5.062 | 3.841 | 0.340 | 0.306 |
| PyTorch (cdist + nonzero) | 0.837 | — | 0.033 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.548 | — | 0.840 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.312 | — | 0.278 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.571 | — | 0.263 |
| Parakeet (loop, 1T) | Not run on this backend | 17.453 | — | 0.265 |
| SciPy (cKDTree.query_pairs) | — | 5.620 | — | 0.006 |
| Biotite (CellList) | — | 7.846 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 1.384 | — | 1.331 |
| SciPy (cdist full matrix) | — | 108.694 | — | 0.110 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 71.501 | 131.694 | 0.589 | 0.542 |
| Parakeet (FASTQ text pairs to result) | 118.078 | 159.226 | 0.590 | 0.597 |
| Parakeet (read comprehension) | Not run on this backend | 131.334 | — | 0.624 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 245.673 | — | 0.628 |
| Numba (parallel rolling) | — | 501.564 | — | 4.109 |
| Biotite (KmerAlphabet) | — | 5,905.844 | — | 9.488 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.845 | Not run on this backend | 0.739 | — |
| Parakeet (list[str] to result) | 7.504 | 4.526 | 0.244 | 0.192 |
| Parakeet (packed, multicore) | Not run on this backend | 1.080 | — | 0.577 |
| Parakeet (packed, 1T) | Not run on this backend | 9.238 | — | 0.496 |
| Numba (same unitig scoring, parallel) | — | 0.318 | — | 0.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.535 | Not run on this backend | 0.775 | — |
| Parakeet (list[str] to abundance) | 44.170 | 56.620 | 1.003 | 0.815 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.965 | — | 0.712 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 141.902 | — | 0.711 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 73.053 | — | 0.619 |
| Numba (parallel EC + EM) | — | 10.937 | — | 4.547 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.356 | 4.273 | 1.899 | 1.037 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.444 | — | 1.701 |
| Parakeet (1T) | Not run on this backend | 23.598 | — | 0.031 |
| Numba (parallel, 32T) | — | 15.089 | — | 12.385 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,934.104 | — | 1.948 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.352 | 1.737 | 0.761 | 0.687 |
| Parakeet (pandas, dense keys) | 1.362 | 2.009 | 0.407 | 0.965 |
| Parakeet (SeriesGroupBy .agg) | 1.355 | 1.948 | 0.276 | 0.519 |
| Parakeet (pandas, dynamic keys) | 8.785 | 3.092 | 0.754 | 1.018 |
| Parakeet (direct pd.DataFrame) | 9.313 | 14.685 | 0.538 | 1.028 |
| pandas (eager) | — | 23.827 | — | 0.032 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 45.262 | 61.589 | 0.930 | 1.426 |
| Parakeet (direct pd.DataFrame) | 43.310 | 62.112 | 0.795 | 1.354 |
| pandas (eager) | — | 44.151 | — | 0.043 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 16.115 | 19.826 | 0.610 | 1.145 |
| Parakeet (direct pd.DataFrame) | 16.614 | 25.066 | 0.547 | 0.771 |
| pandas (eager) | — | 8.144 | — | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.996 | 1.806 | 0.309 | 0.359 |
| Parakeet (direct pd.DataFrame) | 1.977 | 2.998 | 0.207 | 0.276 |
| pandas (eager) | — | 4.900 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.260 | 2.139 | 0.545 | 0.891 |
| Parakeet (direct pd.Series) | 6.678 | 2.473 | 0.390 | 0.656 |
| pandas (eager) | — | 22.213 | — | 0.034 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.900 | 5.761 | 0.502 | 0.527 |
| Parakeet (direct pd.Series) | 11.029 | 5.874 | 0.353 | 0.357 |
| pandas (eager) | — | 39.805 | — | 0.029 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.073 | 1.959 | 0.302 | 0.446 |
| Parakeet (direct pd.Series Arrow) | 1.319 | 2.261 | 0.199 | 0.280 |
| pandas (eager, object str) | — | 17.314 | — | 0.021 |
| pandas (eager, pyarrow str) | — | 17.697 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.806 | 10.809 | 0.393 | 0.702 |
| Parakeet (direct pd.Series Float64) | 8.454 | 12.392 | 0.294 | 0.358 |
| pandas (eager) | — | 25.689 | — | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.304 | 2.874 | 0.240 | 0.327 |
| Parakeet (direct pd.DataFrame) | 1.710 | 3.875 | 0.175 | 0.295 |
| pandas (eager) | — | 21.739 | — | 0.036 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.044 | 0.420 | 0.191 | 0.222 |
| Python class + NumPy (eager) | — | 1.702 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.602 | 2.401 | 0.161 | 0.173 |
| Parakeet (Alphabet LUT) | 1.659 | 1.131 | 0.153 | 0.172 |
| Parakeet (loop) | 1.142 | Not run on this backend | 0.159 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.649 | — | 0.214 |
| NumPy (broadcast) | — | 6.838 | — | 0.007 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 14.898 | 1.460 | 0.919 | 1.292 |
| pandas (eager) | — | 0.388 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.009 | 0.918 | 0.227 | 0.232 |
| pandas (eager) | — | 0.916 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.450 | 1.925 | 0.256 | 0.296 |
| pandas (eager) | — | 5.229 | — | 0.014 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.023 | 1.643 | 0.276 | 0.400 |
| pandas (eager) | — | 5.518 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.467 | 0.744 |
| Parakeet (comprehension) | 0.461 | 0.358 |
| Parakeet (par.* combinators) | 0.320 | 0.370 |
| Parakeet (par.map) | 0.497 | 0.356 |
| Parakeet (for loop) | 0.377 | 0.359 |
| Numba (parallel) | 0.041 | 1.036 |
| Faiss (IndexFlatL2) | 0.058 | 0.004 |
| SciPy (cKDTree) | 7.479 | 0.009 |
| scikit-learn (brute) | 1.121 | 0.020 |
| PyKeOps | 0.070 | 5.988 |
| PyTorch (cdist) | 197.484 | 0.270 |
| NumPy | 8.837 | 0.020 |
| JAX jit (blocked GEMM) | 0.645 | 0.203 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.301 | 0.370 |
| Parakeet (par.nn helpers) | 1.312 | 0.260 |
| Parakeet (comprehension) | 1.203 | 0.288 |
| Parakeet (par.* combinators) | 1.308 | 0.257 |
| Parakeet (for loop) | 1.084 | 0.270 |
| Numba (parallel) | 0.098 | 1.629 |
| PyKeOps | 0.189 | 6.139 |
| SciPy (cdist) | 1.613 | 0.010 |
| PyTorch (cdist) | 197.836 | 0.239 |
| NumPy | 10.318 | 0.012 |
| JAX jit (blocked GEMM) | 1.025 | 0.101 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.550 | 0.003 |
| Parakeet (comprehension) | 1.466 | 0.002 |
| Parakeet (par.* combinators) | 1.303 | 0.002 |
| Parakeet (par.map) | 1.474 | 0.002 |
| Parakeet (for loop) | 1.302 | 0.002 |
| Numba (parallel) | 2.734 | 0.004 |
| Faiss (IndexFlatL2) | 0.760 | 0.002 |
| SciPy (cKDTree) | 13.158 | 0.016 |
| scikit-learn (brute) | 17.357 | 0.018 |
| PyKeOps | 2.200 | 0.006 |
| PyTorch (cdist) | 188.540 | 0.234 |
| NumPy | 232.846 | 0.234 |
| JAX jit (blocked GEMM) | 4.927 | 0.097 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.154 | 0.006 |
| Parakeet (par.nn helpers) | 4.910 | 0.007 |
| Parakeet (comprehension) | 4.983 | 0.006 |
| Parakeet (par.* combinators) | 4.920 | 0.006 |
| Parakeet (for loop) | 4.239 | 0.005 |
| Numba (parallel) | 3.968 | 0.005 |
| PyKeOps | 4.152 | 0.006 |
| SciPy (cdist) | 89.584 | 0.084 |
| PyTorch (cdist) | 236.334 | 0.241 |
| NumPy | 285.839 | 0.277 |
| JAX jit (blocked GEMM) | 10.877 | 0.124 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.573 | 0.670 |
| Parakeet (par.nn helpers) | 1.438 | 0.668 |
| Parakeet (par.* combinators) | 1.566 | 0.761 |
| PyTorch SDPA | 516.684 | 0.554 |
| NumPy | 5.931 | 0.027 |
| JAX jit (causal SDPA) | 3.067 | 0.109 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.352 | 0.334 |
| Parakeet (par.nn helpers) | 1.381 | 0.332 |
| Parakeet (par.* combinators) | 1.358 | 0.377 |
| PyTorch (cross_entropy) | 0.418 | 0.006 |
| NumPy | 3.699 | 0.004 |
| JAX jit (blocked logsumexp) | 3.275 | 0.168 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.547 | 0.292 |
| Parakeet (comprehension) | 0.538 | 0.290 |
| Parakeet (NumPy broadcast) | 0.551 | 0.291 |
| Parakeet (for loop) | 0.494 | 0.281 |
| Numba (parallel) | 0.155 | 2.374 |
| Numba (serial) | 0.246 | 0.343 |
| PyTorch (scatter_add) | 0.423 | 0.005 |
| NumPy | 0.675 | 0.001 |
| JAX jit (segment sum) | 0.840 | 0.089 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.23 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`ca5cbf4e2860`](https://github.com/iskandr/parakeet/commit/ca5cbf4e28606b8979673faac6997ca2e2bc7170).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.23/benchmarks)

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
| Parakeet (planned) | 0.127 | 0.601 | 0.661 | 0.525 |
| Parakeet (source order) | 0.125 | 0.569 | 0.267 | 0.171 |
| JAX jit (factored) | 0.167 | 0.616 | 0.154 | 0.122 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.082 | 0.579 | 0.460 | 0.184 |
| Parakeet (source order) | 0.818 | 0.439 | 0.354 | 0.165 |
| JAX jit (factored) | 0.170 | 0.260 | 0.183 | 0.077 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.081 | 0.572 | 0.479 | 0.208 |
| Parakeet (source order) | 0.894 | 0.891 | 0.380 | 0.183 |
| JAX jit (factored) | 0.158 | 0.484 | 0.103 | 0.065 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.200 | 0.814 | 0.875 | 0.185 |
| Parakeet (separate projections) | 0.202 | 0.849 | 1.243 | 0.179 |
| JAX jit (factored) | 0.308 | 3.493 | 3.343 | 0.072 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.079 | Not run on this backend | 0.184 | — |
| Parakeet (NVRTC) | 0.077 | Not run on this backend | 0.074 | — |
| JAX jit | 0.174 | 0.979 | 0.072 | 0.015 |
| Parakeet (CPU) | Not run on this backend | 0.371 | — | 0.317 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.264 | 3.882 | 0.709 | 0.770 |
| JAX jit (sorted segment reductions) | 0.475 | 5.585 | 0.308 | 0.433 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.377 | 2.413 | 0.303 | 0.278 |
| JAX jit (rolling hyperplane JVP) | 3.145 | 7.066 | 0.141 | 0.291 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.462 | 2.011 | 0.504 | 0.638 |
| JAX jit (rolling hyperplanes) | 2.819 | 3.521 | 0.171 | 0.319 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.802 | 1.439 | 0.411 | 0.546 |
| Parakeet (Arrow input) | 4.808 | 8.310 | 0.249 | 0.200 |
| pandas Categorical | — | 0.053 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.073 | 2.409 | 0.179 | 0.161 |
| JAX jit (static dictionary) | 0.158 | 0.454 | 0.066 | 0.090 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.117 | 1.051 | 0.360 | 0.532 |
| JAX jit (packed gather) | 0.164 | 0.963 | 0.085 | 0.100 |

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
| Parakeet | 0.262 | 1.523 | 1.858 | 0.250 |
| PyTorch matmul | 0.026 | 71.371 | 0.155 | 0.069 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.258 | 2.147 | 1.280 | 0.244 |
| PyTorch matmul | 0.029 | 6.909 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.272 | 1.310 | 1.736 | 0.233 |
| PyTorch matmul | 0.022 | 74.538 | 0.118 | 0.072 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.259 | 1.256 | 1.151 | 0.250 |
| PyTorch matmul | 0.029 | 8.306 | 0.000 | 0.008 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.839 | 3.350 | 0.005 | 0.421 |
| PyTorch eager | 0.212 | 14.903 | 0.001 | 0.006 |
| torch.compile | 0.212 | 0.627 | 1.076 | 2.268 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.637 | 238.138 | 5.442 | 9.165 |
| PyTorch eager | 3.331 | 79.309 | 0.004 | 0.131 |
| torch.compile | 1.580 | 42.613 | 3.328 | 4.831 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.322 | 1.588 | 2.140 | 0.930 |
| PyTorch eager | 0.045 | 0.383 | 0.074 | 0.054 |
| torch.compile | 0.056 | 0.253 | 2.525 | 5.848 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.350 | 2.543 | 2.659 | 0.912 |
| xarray with CuPy | 0.405 | — | 0.206 | — |
| xarray with NumPy | — | 3.748 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.732 | 2.397 | 0.553 | 1.848 |
| xarray with CuPy | 0.638 | — | 0.109 | — |
| xarray with NumPy | — | 9.184 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.184 | 2.595 | 0.368 | 0.338 |
| CuPy sparse | 0.364 | — | 7.261 | — |
| SciPy sparse | — | 6.882 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.317 | 1.714 | 0.406 | 0.347 |
| CuPy | 1.014 | — | 4.924 | — |
| Parakeet (Arrow batch to result) | 1.446 | 2.822 | 0.002 | 0.003 |
| NumPy | — | 0.480 | — | 0.004 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 9.885 | 19.766 | 2.986 | 0.975 |
| CuPy | 0.615 | — | 0.905 | — |
| NumPy | — | 4.056 | — | 0.007 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.043 | 0.806 | 1.449 | 1.031 |
| CuPy | 0.503 | — | 1.529 | — |
| NumPy | — | 8.040 | — | 0.007 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.288 | 1.033 | 0.502 | 0.569 |
| CuPy | 0.261 | — | 0.910 | — |
| NumPy | — | 0.696 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.118 | 1.054 | 1.075 | 0.462 |
| CuPy | 0.176 | — | 0.250 | — |
| NumPy | — | 0.460 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.286 | 1.709 | 0.687 | 0.788 |
| CuPy | 0.457 | — | 0.079 | — |
| NumPy | — | 1.253 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.119 | 0.608 | 0.773 | 0.255 |
| CuPy | 0.083 | — | 0.229 | — |
| NumPy | — | 0.363 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.218 | 0.214 | 0.213 | 0.168 |
| RDKit bulk (CPU) | 0.022 | 0.027 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.428 | 9.079 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 4.113 | 5.494 | 0.004 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.23/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.129 | 0.781 | 0.497 | 0.603 |
| JAX ragged_dot | 0.283 | 5.894 | 2.527 | 0.167 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.132 | 0.481 | 0.203 | 0.212 |
| CuPy | 0.233 | — | 0.578 | — |
| NumPy | — | 1.601 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.109 | 0.384 | 0.182 | 0.170 |
| CuPy | 0.136 | — | 0.149 | — |
| NumPy | — | 0.951 | — | 0.002 |

<!-- end measurements -->
