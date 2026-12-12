# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.17 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.17) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.623 | 400.536 | 1.293 | 1.268 |
| Parakeet (comprehension) | 29.936 | 417.673 | 0.315 | 0.769 |
| Parakeet (par.* combinators) | 31.500 | 346.067 | 0.866 | 0.928 |
| Parakeet (par.map) | 29.555 | 405.436 | 0.298 | 0.779 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.496 | — | 0.234 | — |
| torch.compile | 18.190 | — | 6.320 | — |
| torch.compile (broadcast) | 75.998 | — | 6.863 | — |
| JAX jit | 130.084 | — | 0.373 | — |
| JAX jit (blocked GEMM) | 24.435 | 649.533 | 2.422 | 0.772 |
| Faiss (IndexFlatL2) | 16.491 | 991.488 | 0.094 | 1.056 |
| PyKeOps | 42.843 | 1,195.545 | 0.193 | 7.444 |
| Numba (parallel) | — | 1,552.504 | — | 2.669 |
| SciPy (cKDTree) | — | 10,347.287 | — | 9.516 |
| scikit-learn (brute) | — | 9,622.715 | — | 9.623 |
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
| Parakeet (NumPy style) · untiled | 7.432 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.516 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.474 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.585 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.264 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.909 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.479 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.887 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.872 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.125 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.766 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.861 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.439 | 2,281.233 | 2.063 | 2.682 |
| Parakeet (par.nn helpers) | 68.421 | 2,286.546 | 0.371 | 2.550 |
| Parakeet (comprehension) | 69.537 | 2,304.240 | 1.121 | 2.559 |
| Parakeet (par.* combinators) | 68.666 | 2,282.678 | 0.394 | 2.528 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.950 | — | 0.089 | — |
| torch.compile | 35.200 | — | 3.895 | — |
| torch.compile (broadcast) | 93.225 | — | 3.711 | — |
| JAX jit | 148.378 | — | 7.925 | — |
| JAX jit (blocked GEMM) | 48.924 | 4,009.852 | 1.531 | 4.619 |
| PyKeOps | 46.555 | 2,236.609 | 0.144 | 8.328 |
| Numba (parallel) | — | 2,258.097 | — | 3.876 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.096 | 455.980 | 3.068 | 1.253 |
| Parakeet (par.nn helpers) | 20.004 | 445.165 | 0.277 | 1.127 |
| Parakeet (par.* combinators) | 15.907 | 451.503 | 2.901 | 1.222 |
| CuPy | 122.889 | — | 5.220 | — |
| PyTorch SDPA | 13.244 | 96,492.357 | 0.074 | 98.844 |
| torch.compile | 13.225 | — | 0.132 | — |
| JAX jit | 22.610 | — | 3.474 | — |
| JAX jit (causal SDPA) | 22.419 | 1,898.309 | 0.538 | 1.988 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.493 | 7.944 | 0.461 | 0.302 |
| Parakeet (comprehension) | 13.423 | 9.208 | 0.384 | 0.298 |
| Parakeet (NumPy broadcast) | 13.396 | 9.063 | 0.288 | 0.289 |
| Parakeet (for loop) | 13.459 | 8.055 | 0.342 | 0.286 |
| CuPy | 26.366 | — | 0.996 | — |
| PyTorch (scatter_add) | 26.347 | 65.088 | 0.066 | 0.068 |
| torch.compile | 13.229 | — | 1.019 | — |
| JAX jit | 16.105 | — | 0.171 | — |
| JAX jit (segment sum) | 25.476 | 57.522 | 0.167 | 0.141 |
| Numba (parallel) | — | 9.360 | — | 2.976 |
| Numba (serial) | — | 40.024 | — | 0.388 |
| NumPy | — | 123.557 | — | 0.122 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 110.844 | Not run on this backend | 1.559 | — |
| Parakeet (BFS->DFS, CUDA) | 117.628 | Not run on this backend | 1.249 | — |
| XGBoost (CUDA hist, 1 tree) | 14.819 | — | 0.189 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 21.117 | — | 0.898 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 10.478 | — | 1.018 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 20.381 | — | 0.847 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 10.702 | — | 1.151 |
| scikit-learn (HistGB) | — | 71.257 | — | 0.131 |
| LightGBM (1 tree) | — | 4.650 | — | 0.035 |
| XGBoost (hist, 1 tree) | — | 3.235 | — | 0.026 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 69.454 | Not run on this backend | 0.077 | — |
| Parakeet (BFS->DFS, CUDA) | 80.635 | Not run on this backend | 0.077 | — |
| XGBoost (CUDA hist, 1 tree) | 38.026 | — | 0.082 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 8.694 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.060 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.153 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.524 | — | 0.006 |
| scikit-learn (HistGB) | — | 58.235 | — | 0.057 |
| LightGBM (1 tree) | — | 5.908 | — | 0.026 |
| XGBoost (hist, 1 tree) | — | 2.819 | — | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.559 | 2,182.194 | 2.162 | 2.612 |
| Parakeet (par.nn helpers) | 37.627 | 2,194.548 | 0.261 | 2.415 |
| Parakeet (par.* combinators) | 37.492 | 2,188.550 | 0.601 | 2.526 |
| CuPy | 74.857 | — | 0.628 | — |
| PyTorch (cross_entropy) | 19.757 | 725.764 | 0.022 | 0.793 |
| torch.compile | 12.888 | — | 1.890 | — |
| JAX jit | 15.384 | — | 4.502 | — |
| JAX jit (blocked logsumexp) | 21.639 | 1,752.496 | 0.862 | 1.873 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.235 | 30.824 | 0.454 | 0.175 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.184 | 47.407 | 8.203 | 8.024 | 4.9e-08 | 1e-07 | 123 |
| Parakeet par.nn.Module FP32 | 2.230 | 43.129 | 4.750 | 7.952 | 4.4e-08 | 1.1e-07 | 100 |
| Parakeet NumPy functional TF32 | 2.118 | Not run on this backend | 10.406 | — | 7.5e-05 | — | 113 |
| Parakeet par.nn.Module TF32 | 1.936 | Not run on this backend | 6.984 | — | 7.5e-05 | — | 102 |
| torch.compile FP32 | 3.283 | 99.918 | 13.347 | 27.911 | 4.2e-08 | 1e-07 | — |
| torch.compile TF32 | 3.188 | — | 4.991 | — | 6.9e-05 | — | — |
| torch.compile SDPA TF32 | 3.319 | — | 8.189 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.441 | 33.806 | 19.645 | 1.268 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.966 | — | 6.450 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 15.510 | 283.565 | 0.035 | 0.689 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.630 | 454.340 | 9.043 | 15.630 | 1.6e-07 | 2.1e-07 | 196 |
| Parakeet par.nn.Module FP32 | 13.092 | 334.452 | 6.367 | 13.990 | 1.5e-07 | 2.1e-07 | 177 |
| Parakeet NumPy functional TF32 | 6.448 | Not run on this backend | 9.682 | — | 7.9e-05 | — | 208 |
| Parakeet par.nn.Module TF32 | 6.459 | Not run on this backend | 6.784 | — | 7.9e-05 | — | 189 |
| torch.compile FP32 | 8.383 | 180.615 | 10.200 | 11.852 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.920 | — | 8.006 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.242 | — | 8.143 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.734 | 253.996 | 31.841 | 1.294 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.225 | — | 8.880 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.742 | 1,055.946 | 0.128 | 2.354 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 55.431 | 1,597.691 | 9.094 | 26.543 | 1.6e-07 | 1.2e-07 | 273 |
| Parakeet par.nn.Module FP32 | 55.901 | 1,371.890 | 8.560 | 26.254 | 1.6e-07 | 1.3e-07 | 246 |
| Parakeet NumPy functional TF32 | 21.741 | Not run on this backend | 9.057 | — | 8.1e-05 (4 outlier leaves) | — | 291 |
| Parakeet par.nn.Module TF32 | 21.922 | Not run on this backend | 8.468 | — | 8.2e-05 (5 outlier leaves) | — | 264 |
| torch.compile FP32 | 44.107 | 935.937 | 13.332 | 15.558 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.611 | — | 10.979 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.806 | — | 9.986 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 43.444 | 1,067.670 | 32.741 | 2.235 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 17.686 | — | 9.127 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.17/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.777 | 0.529 |
| Parakeet TF32 PTX | 6.034 | 16.236 |
| Parakeet TF32 NVRTC | 6.394 | 12.682 |
| Parakeet TF32 nvcc | 6.864 | 14.366 |
| torch.compile FP32 | 10.261 | 1.909 |
| torch.compile TF32 | 7.043 | 0.761 |
| torch.compile SDPA TF32 | 5.283 | 0.576 |
| JAX jit FP32 | 10.679 | 28.648 |
| JAX jit TF32 | 5.367 | 8.912 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 30.033 | 2,057.887 | 0.537 | 3.688 |
| Parakeet (2D comprehension) | 24.493 | 1,954.878 | 0.300 | 2.230 |
| PyTorch (CUDA eager) | 301.834 | — | 0.368 | — |
| PyTorch (CUDA torch.compile) | 19.789 | — | 104.039 | — |
| JAX (CUDA jit) | 28.162 | — | 5.318 | — |
| Numba (parallel) | — | 990.281 | — | 1.835 |
| PyTorch (shifted stencil) | — | 16,360.333 | — | 15.085 |
| JAX (jit shifted stencil) | — | 2,880.728 | — | 3.383 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.036 | 1,248.539 | 2.216 | 2.049 |
| Parakeet (online parfor, O(N) mem) | 847.394 | 1,748.520 | 1.321 | 2.430 |
| PyTorch (CUDA eager) | 46.631 | — | 0.296 | — |
| PyTorch (CUDA torch.compile) | 16.244 | — | 23.371 | — |
| JAX (CUDA jit) | 12.403 | — | 4.731 | — |
| SciPy (cdist + logsumexp) | — | 21,234.509 | — | 21.026 |
| Numba (parallel online) | — | 1,025.254 | — | 3.007 |
| PyTorch (cdist + logsumexp) | — | 2,920.014 | — | 2.984 |
| JAX (jit + logsumexp) | — | 1,169.273 | — | 1.249 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.760 | 600.013 | 0.281 | 0.772 |
| Parakeet (NumPy vectorized) | 11.203 | 620.699 | 0.602 | 1.040 |
| PyTorch (CUDA eager) | 872.709 | — | 0.873 | — |
| JAX (CUDA jit) | 34.581 | — | 0.219 | — |
| NumPy (vectorized RK4) | — | 37,578.681 | — | 37.859 |
| Numba (parallel) | — | 587.951 | — | 1.141 |
| PyTorch (vectorized RK4) | — | 10,898.787 | — | 8.781 |
| JAX (jit + fori_loop) | — | 5,348.731 | — | 5.905 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 813.616 | 565.505 | 1.591 | 0.966 |
| Parakeet (par.value_and_grad) | 68.521 | 2,223.237 | 0.901 | 2.489 |
| Parakeet (closed-form grad) | 68.479 | 2,364.587 | 0.704 | 2.402 |
| PyTorch (CUDA autograd) | 35.161 | — | 0.130 | — |
| JAX (CUDA jit + value_and_grad) | 31.261 | — | 0.392 | — |
| NumPy (vectorized GD) | — | 2,457.821 | — | 2.432 |
| Numba (parallel) | — | 334.625 | — | 1.647 |
| PyTorch (autograd GD) | — | 4,965.330 | — | 4.747 |
| JAX (jit + value_and_grad) | — | 2,607.027 | — | 2.898 |
| scikit-learn (L-BFGS solver) | — | 634.154 | — | 0.652 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.161 | 27.010 | 0.318 | 0.710 |
| JAX (sorted segment sum) | 6.616 | — | 0.189 | — |
| Parakeet (comprehension) | Not run on this backend | 20.412 | — | 0.270 |
| Parakeet (loop, 1T) | Not run on this backend | 24.830 | — | 0.305 |
| SciPy (scipy.sparse CSR) | — | 53.584 | — | 0.065 |
| Numba (parallel) | — | 15.298 | — | 1.067 |
| PyTorch (sparse CSR mm) | — | 19.822 | — | 0.057 |
| JAX (jit segment_sum) | — | 210.020 | — | 0.422 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.183 | 1.696 | 0.341 | 0.275 |
| JAX (batched anti-diagonals) | 3.734 | — | 0.147 | — |
| Parakeet (loop, 1T) | Not run on this backend | 26.789 | — | 0.251 |
| Numba (parallel) | — | 0.853 | — | 0.959 |
| NumPy (anti-diagonal batched) | — | 1,014.889 | — | 0.998 |
| PyTorch (anti-diagonal batched) | — | 169.136 | — | 0.171 |
| JAX (vmap + lax.scan) | — | 54.257 | — | 0.382 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.281 | 2.744 | 0.377 | 0.281 |
| JAX (jit + lax.scan) | 2.982 | 34.443 | 0.130 | 0.226 |
| NumPy (batched vectorized) | — | 355.285 | — | 0.368 |
| Numba (parallel) | — | 1.350 | — | 1.474 |
| PyTorch (batched vectorized) | — | 65.075 | — | 0.066 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.207 | 3.821 | 0.453 | 2.251 |
| Parakeet (par.map) | 0.207 | Not run on this backend | 0.254 | — |
| Parakeet (comprehension) | 0.199 | 4.056 | 0.245 | 0.196 |
| PyTorch (torch.compile) | 0.134 | — | 2.588 | — |
| PyTorch (eager) | 0.659 | — | 0.062 | — |
| JAX (jit) | 0.275 | — | 0.156 | — |
| Parakeet (par operators) | Not run on this backend | 3.814 | — | 0.210 |
| Parakeet (loop, 1T) | Not run on this backend | 3.754 | — | 0.196 |
| NumPy (broadcast) | — | 135.999 | — | 0.163 |
| Numba (parallel) | — | 1.861 | — | 1.127 |
| Numba (1T) | — | 83.301 | — | 0.333 |
| PyTorch (CPU) | — | 998.558 | — | 1.124 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.178 | Not run on this backend | 0.218 | — |
| Parakeet (comprehension) | 0.167 | 3.656 | 0.247 | 0.190 |
| JAX (jit) | 4.172 | — | 0.106 | — |
| Parakeet (par operators) | Not run on this backend | 3.935 | — | 0.192 |
| Parakeet (loop, 1T) | Not run on this backend | 85.365 | — | 0.249 |
| NumPy (vectorized) | — | 1,186.487 | — | 0.971 |
| Numba (parallel) | — | 5.926 | — | 0.608 |
| Numba (1T) | — | 80.136 | — | 0.291 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.388 | Not run on this backend | 0.447 | — |
| Parakeet (NumPy) | 0.392 | 1.269 | 0.429 | 0.216 |
| Parakeet (comprehension) | 0.389 | 1.314 | 0.446 | 0.235 |
| PyTorch (torch.compile) | 0.483 | — | 1.091 | — |
| JAX (jit) | 0.422 | — | 1.768 | — |
| Parakeet (par operators) | Not run on this backend | 1.464 | — | 0.217 |
| Parakeet (loop, 1T) | Not run on this backend | 17.845 | — | 0.289 |
| NumPy (broadcast) | — | 918.374 | — | 0.919 |
| Numba (parallel) | — | 5.995 | — | 0.545 |
| PyTorch (broadcast) | — | 268.079 | — | 0.277 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.490 | 7.534 | 0.350 | 0.345 |
| Parakeet (par.parfor) | 0.481 | Not run on this backend | 0.287 | — |
| Parakeet (comprehension) | 0.668 | 16.334 | 0.402 | 0.368 |
| PyTorch (torch.compile) | 0.286 | — | 3.381 | — |
| JAX (jit) | 2.099 | — | 0.095 | — |
| Parakeet (par operators) | Not run on this backend | 13.787 | — | 0.292 |
| Parakeet (loop, 1T) | Not run on this backend | 16.415 | — | 0.281 |
| NumPy (slicing) | — | 23.458 | — | 0.029 |
| Numba (parallel) | — | 2.376 | — | 0.525 |
| PyTorch (conv2d) | — | 46.780 | — | 0.105 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.450 | Not run on this backend | 0.401 | — |
| JAX (associative_scan) | 0.804 | — | 1.445 | — |
| Parakeet (parallel scan) | Not run on this backend | 12.035 | — | 0.247 |
| Parakeet (SciPy lfilter) | Not run on this backend | 14.251 | — | 0.398 |
| Parakeet (1T) | Not run on this backend | 31.346 | — | 0.200 |
| SciPy (lfilter) | — | 62.138 | — | 0.233 |
| Numba (1T) | — | 24.135 | — | 0.151 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.530 | 16.022 | 0.882 | 0.506 |
| Parakeet (comprehension) | 1.482 | 16.917 | 0.732 | 0.505 |
| PyTorch (torch.compile) | 0.425 | — | 1.950 | — |
| JAX (jit) | 0.862 | — | 0.435 | — |
| Parakeet (loop, 1T) | Not run on this backend | 85.045 | — | 0.389 |
| NumPy (matmul + add.at) | — | 124.738 | — | 0.125 |
| Numba (parallel) | — | 8.874 | — | 3.038 |
| PyTorch (cdist + scatter) | — | 232.515 | — | 0.265 |
| scikit-learn (KMeans, 1 iter) | — | 52.217 | — | 0.108 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.17/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.374 | Not run on this backend | 0.483 | — |
| Parakeet (Biotite sequences to score) | 15.562 | 3.847 | 0.693 | 0.436 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.888 | — | 0.325 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.454 | — | 0.489 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.120 | — | 0.707 |
| Biopython (C PairwiseAligner) | — | 14.354 | — | 0.016 |
| Biotite (Cython align_optimal) | — | 22.617 | — | 0.024 |
| parasail (C SIMD) | — | 12.136 | — | 0.012 |
| Numba (parallel) | — | 0.345 | — | 1.236 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.895 | Not run on this backend | 0.773 | — |
| Parakeet (list[str] to result) | 4.649 | 1.916 | 0.592 | 0.298 |
| Parakeet (pandas Arrow strings to result) | 4.958 | 1.518 | 0.339 | 0.308 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.688 | — | 0.676 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.533 | — | 0.247 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.895 | — | 0.231 |
| edlib (C++ Myers) | — | 6.827 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.737 | — | 0.005 |
| Numba (parallel) | — | 0.137 | — | 2.332 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.312 | Not run on this backend | 1.583 | — |
| PyTorch (torch.compile float32) | 0.765 | — | 2.397 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 17.091 | — | 1.839 |
| Parakeet (tiled, 1T) | Not run on this backend | 50.307 | — | 0.419 |
| Parakeet (naive loop, 1T) | Not run on this backend | 54.934 | — | 0.215 |
| RDKit (C++ BulkTanimoto) | — | 356.497 | — | 0.355 |
| Numba (parallel) | — | 1.938 | — | 0.784 |
| SciPy (cdist jaccard) | — | 7,382.414 | — | 7.399 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.088 | Not run on this backend | 4.163 | — |
| Parakeet (comprehension) | 1.145 | Not run on this backend | 4.197 | — |
| Parakeet (Biotite atoms to result) | 1.673 | Not run on this backend | 3.885 | — |
| PyTorch (batched SVD) | 1.766 | 6.588 | 0.729 | 0.056 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.917 | — | 2.706 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.863 | — | 2.436 |
| Parakeet (naive loop, 1T) | Not run on this backend | 10.832 | — | 1.980 |
| NumPy (batched SVD) | — | 26.084 | — | 0.027 |
| Biotite (batched f32) | — | 25.592 | — | 0.027 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.965 | — | 2.748 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.377 | Not run on this backend | 0.269 | — |
| PyTorch (scatter_add) | 0.832 | — | 0.027 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 22.600 | — | 0.306 |
| Parakeet (scatter, 1T) | Not run on this backend | 20.450 | — | 0.222 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.043 | — | 0.199 |
| NumPy (6× bincount) | — | 38.312 | — | 0.044 |
| Numba (1T) | — | 8.077 | — | 0.261 |
| Numba (parallel) | — | 42.034 | — | 3.114 |
| PyTorch (scatter) | — | 28.559 | — | 0.026 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.162 | 2.170 | 0.585 | 0.373 |
| Parakeet (par.parfor) | 0.148 | 1.134 | 0.357 | 0.271 |
| Parakeet (NumPy) | 0.361 | 5.995 | 1.441 | 1.459 |
| Parakeet (Biotite atoms to result) | 1.536 | Not run on this backend | 4.221 | — |
| PyTorch (torch.compile) | 0.087 | — | 1.615 | — |
| JAX (jit) | 0.244 | — | 0.377 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.723 | — | 0.256 |
| NumPy (broadcast) | — | 37.884 | — | 0.048 |
| Biotite (dihedral) | — | 42.272 | — | 0.043 |
| Numba (parallel) | — | 0.368 | — | 0.917 |
| PyTorch (vectorized) | — | 9.254 | — | 0.011 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.845 | — | 4.209 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.641 | Not run on this backend | 0.416 | — |
| Parakeet (filter_pairs) | 3.579 | Not run on this backend | 0.486 | — |
| Parakeet (Biotite atoms to result) | 5.491 | 3.437 | 0.376 | 0.304 |
| PyTorch (cdist + nonzero) | 0.882 | — | 0.033 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.394 | — | 0.797 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.857 | — | 0.273 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.539 | — | 0.259 |
| Parakeet (loop, 1T) | Not run on this backend | 17.333 | — | 0.260 |
| SciPy (cKDTree.query_pairs) | — | 5.578 | — | 0.006 |
| Biotite (CellList) | — | 7.781 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 1.377 | — | 1.285 |
| SciPy (cdist full matrix) | — | 103.232 | — | 0.106 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 137.607 | 146.892 | 0.687 | 0.567 |
| Parakeet (FASTQ text pairs to result) | 187.105 | 129.336 | 0.707 | 0.541 |
| Parakeet (read comprehension) | Not run on this backend | 150.056 | — | 0.650 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 543.476 | — | 0.917 |
| Numba (parallel rolling) | — | 500.123 | — | 3.978 |
| Biotite (KmerAlphabet) | — | 6,515.862 | — | 9.959 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.742 | Not run on this backend | 1.176 | — |
| Parakeet (list[str] to result) | 7.349 | 3.506 | 0.263 | 0.190 |
| Parakeet (packed, multicore) | Not run on this backend | 1.038 | — | 0.589 |
| Parakeet (packed, 1T) | Not run on this backend | 8.928 | — | 0.472 |
| Numba (same unitig scoring, parallel) | — | 0.283 | — | 0.011 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 14.698 | Not run on this backend | 0.874 | — |
| Parakeet (list[str] to abundance) | 52.758 | 53.071 | 1.130 | 0.810 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.758 | — | 0.704 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 136.713 | — | 0.706 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 71.359 | — | 0.628 |
| Numba (parallel EC + EM) | — | 13.765 | — | 4.889 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.767 | 4.320 | 2.251 | 1.017 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.091 | — | 1.692 |
| Parakeet (1T) | Not run on this backend | 24.038 | — | 0.028 |
| Numba (parallel, 32T) | — | 15.333 | — | 12.244 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,955.198 | — | 1.945 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.297 | 1.694 | 0.811 | 0.675 |
| Parakeet (pandas, dense keys) | 1.326 | 1.971 | 0.456 | 0.981 |
| Parakeet (SeriesGroupBy .agg) | 1.367 | 2.062 | 0.303 | 0.508 |
| Parakeet (pandas, dynamic keys) | 9.685 | 11.321 | 0.835 | 0.987 |
| Parakeet (direct pd.DataFrame) | 11.424 | 14.803 | 0.587 | 1.024 |
| pandas (eager) | — | 22.656 | — | 0.031 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 55.746 | 66.984 | 1.158 | 1.420 |
| Parakeet (direct pd.DataFrame) | 57.868 | 56.682 | 0.888 | 1.424 |
| pandas (eager) | — | 40.108 | — | 0.034 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 23.392 | 20.078 | 0.711 | 1.184 |
| Parakeet (direct pd.DataFrame) | 21.328 | 24.937 | 0.580 | 0.784 |
| pandas (eager) | — | 8.112 | — | 0.016 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.086 | 1.865 | 0.353 | 0.381 |
| Parakeet (direct pd.DataFrame) | 1.704 | 2.878 | 0.237 | 0.274 |
| pandas (eager) | — | 4.827 | — | 0.007 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.301 | 2.359 | 0.556 | 0.896 |
| Parakeet (direct pd.Series) | 6.565 | 2.506 | 0.413 | 0.652 |
| pandas (eager) | — | 21.155 | — | 0.035 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.631 | 5.532 | 0.546 | 0.515 |
| Parakeet (direct pd.Series) | 12.697 | 5.904 | 0.380 | 0.346 |
| pandas (eager) | — | 39.395 | — | 0.033 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.047 | 1.683 | 0.337 | 0.443 |
| Parakeet (direct pd.Series Arrow) | 1.548 | 2.300 | 0.229 | 0.274 |
| pandas (eager, object str) | — | 17.172 | — | 0.025 |
| pandas (eager, pyarrow str) | — | 17.479 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.188 | 10.477 | 0.434 | 0.613 |
| Parakeet (direct pd.Series Float64) | 10.783 | 12.513 | 0.335 | 0.363 |
| pandas (eager) | — | 25.678 | — | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.287 | 2.915 | 0.268 | 0.326 |
| Parakeet (direct pd.DataFrame) | 1.679 | 3.791 | 0.192 | 0.304 |
| pandas (eager) | — | 21.475 | — | 0.032 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.944 | 0.366 | 0.205 | 0.215 |
| Python class + NumPy (eager) | — | 2.094 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.642 | 2.367 | 0.183 | 0.164 |
| Parakeet (Alphabet LUT) | 1.671 | 1.122 | 0.183 | 0.167 |
| Parakeet (loop) | 1.098 | Not run on this backend | 0.184 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.550 | — | 0.209 |
| NumPy (broadcast) | — | 6.688 | — | 0.006 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 16.671 | 1.614 | 1.018 | 1.240 |
| pandas (eager) | — | 0.367 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.985 | 0.824 | 0.241 | 0.231 |
| pandas (eager) | — | 0.917 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.458 | 1.883 | 0.267 | 0.285 |
| pandas (eager) | — | 6.277 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.046 | 1.440 | 0.303 | 0.423 |
| pandas (eager) | — | 5.485 | — | 0.006 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.438 | 0.729 |
| Parakeet (comprehension) | 0.451 | 0.352 |
| Parakeet (par.* combinators) | 0.340 | 0.359 |
| Parakeet (par.map) | 0.409 | 0.350 |
| Parakeet (for loop) | 0.369 | 0.370 |
| Numba (parallel) | 0.042 | 1.029 |
| Faiss (IndexFlatL2) | 0.063 | 0.004 |
| SciPy (cKDTree) | 7.815 | 0.010 |
| scikit-learn (brute) | 1.162 | 0.019 |
| PyKeOps | 0.083 | 6.262 |
| PyTorch (cdist) | 201.146 | 0.240 |
| NumPy | 8.827 | 0.014 |
| JAX jit (blocked GEMM) | 0.541 | 0.183 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.258 | 0.368 |
| Parakeet (par.nn helpers) | 1.274 | 0.260 |
| Parakeet (comprehension) | 1.121 | 0.292 |
| Parakeet (par.* combinators) | 1.214 | 0.256 |
| Parakeet (for loop) | 1.095 | 0.264 |
| Numba (parallel) | 0.100 | 1.641 |
| PyKeOps | 0.177 | 5.897 |
| SciPy (cdist) | 1.434 | 0.011 |
| PyTorch (cdist) | 202.557 | 0.200 |
| NumPy | 9.791 | 0.012 |
| JAX jit (blocked GEMM) | 1.198 | 0.096 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.556 | 0.003 |
| Parakeet (comprehension) | 1.515 | 0.002 |
| Parakeet (par.* combinators) | 1.445 | 0.002 |
| Parakeet (par.map) | 1.591 | 0.002 |
| Parakeet (for loop) | 1.363 | 0.002 |
| Numba (parallel) | 2.813 | 0.004 |
| Faiss (IndexFlatL2) | 1.186 | 0.003 |
| SciPy (cKDTree) | 13.857 | 0.016 |
| scikit-learn (brute) | 17.513 | 0.018 |
| PyKeOps | 2.174 | 0.005 |
| PyTorch (cdist) | 197.223 | 0.242 |
| NumPy | 239.674 | 0.239 |
| JAX jit (blocked GEMM) | 4.885 | 0.080 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.097 | 0.006 |
| Parakeet (par.nn helpers) | 5.093 | 0.006 |
| Parakeet (comprehension) | 4.893 | 0.006 |
| Parakeet (par.* combinators) | 4.829 | 0.006 |
| Parakeet (for loop) | 4.247 | 0.005 |
| Numba (parallel) | 3.996 | 0.005 |
| PyKeOps | 4.351 | 0.006 |
| SciPy (cdist) | 85.871 | 0.081 |
| PyTorch (cdist) | 238.654 | 0.286 |
| NumPy | 287.356 | 0.275 |
| JAX jit (blocked GEMM) | 9.495 | 0.140 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.499 | 0.711 |
| Parakeet (par.nn helpers) | 1.504 | 0.660 |
| Parakeet (par.* combinators) | 1.294 | 0.773 |
| PyTorch SDPA | 563.476 | 1.326 |
| NumPy | 8.133 | 0.022 |
| JAX jit (causal SDPA) | 3.187 | 0.128 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.373 | 0.344 |
| Parakeet (par.nn helpers) | 1.424 | 0.351 |
| Parakeet (par.* combinators) | 1.593 | 0.390 |
| PyTorch (cross_entropy) | 0.464 | 0.018 |
| NumPy | 3.685 | 0.004 |
| JAX jit (blocked logsumexp) | 3.742 | 0.168 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.610 | 0.299 |
| Parakeet (comprehension) | 0.537 | 0.300 |
| Parakeet (NumPy broadcast) | 0.520 | 0.288 |
| Parakeet (for loop) | 0.587 | 0.280 |
| Numba (parallel) | 0.106 | 3.409 |
| Numba (serial) | 0.248 | 0.355 |
| PyTorch (scatter_add) | 0.435 | 0.002 |
| NumPy | 0.670 | 0.002 |
| JAX jit (segment sum) | 1.025 | 0.115 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.17 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`c53ab46459fe`](https://github.com/iskandr/parakeet/commit/c53ab46459fe2e22db49e751bfc76ececc8f7f2b).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.17/benchmarks)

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
| Parakeet (planned) | 0.152 | 0.592 | 0.761 | 0.517 |
| Parakeet (source order) | 0.151 | 0.639 | 0.304 | 0.170 |
| JAX jit (factored) | 0.196 | 0.684 | 0.181 | 0.114 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.092 | 0.404 | 0.503 | 0.177 |
| Parakeet (source order) | 0.829 | 0.324 | 0.394 | 0.156 |
| JAX jit (factored) | 0.132 | 0.189 | 0.157 | 0.070 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.096 | 0.336 | 0.507 | 0.191 |
| Parakeet (source order) | 0.907 | 0.806 | 0.433 | 0.176 |
| JAX jit (factored) | 0.141 | 0.475 | 0.158 | 0.064 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.207 | 0.983 | 1.018 | 0.182 |
| Parakeet (separate projections) | 0.207 | 0.921 | 1.441 | 0.184 |
| JAX jit (factored) | 0.306 | 3.317 | 4.419 | 0.073 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.100 | Not run on this backend | 0.209 | — |
| Parakeet (NVRTC) | 0.098 | Not run on this backend | 0.089 | — |
| JAX jit | 0.181 | 1.011 | 0.082 | 0.017 |
| Parakeet (CPU) | Not run on this backend | 0.389 | — | 0.304 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.311 | 3.342 | 0.794 | 0.795 |
| JAX jit (sorted segment reductions) | 0.490 | 5.161 | 0.484 | 0.418 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.383 | 2.501 | 0.349 | 0.280 |
| JAX jit (rolling hyperplane JVP) | 3.196 | 6.909 | 0.178 | 0.299 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.482 | 1.671 | 0.605 | 0.599 |
| JAX jit (rolling hyperplanes) | 3.085 | 3.684 | 0.214 | 0.331 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.874 | 1.494 | 0.479 | 0.543 |
| Parakeet (Arrow input) | 4.982 | 7.588 | 0.289 | 0.208 |
| pandas Categorical | — | 0.052 | — | 0.003 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.095 | 2.256 | 0.214 | 0.157 |
| JAX jit (static dictionary) | 0.157 | 0.426 | 0.077 | 0.098 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.151 | 0.932 | 0.416 | 0.505 |
| JAX jit (packed gather) | 0.219 | 0.683 | 0.097 | 0.102 |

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
| Parakeet | 0.350 | 1.624 | 2.122 | 0.243 |
| PyTorch matmul | 0.034 | 70.654 | 0.181 | 0.072 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.356 | 2.295 | 1.417 | 0.248 |
| PyTorch matmul | 0.056 | 6.972 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.361 | 1.596 | 1.949 | 0.232 |
| PyTorch matmul | 0.025 | 74.637 | 0.132 | 0.074 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.371 | 1.324 | 1.297 | 0.228 |
| PyTorch matmul | 0.054 | 9.094 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.977 | 3.152 | 0.005 | 0.426 |
| PyTorch eager | 0.412 | 14.533 | 0.001 | 0.005 |
| torch.compile | 0.407 | 0.522 | 1.307 | 2.144 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.199 | 236.427 | 6.355 | 9.123 |
| PyTorch eager | 5.135 | 52.870 | 0.006 | 0.157 |
| torch.compile | 2.217 | 31.919 | 4.081 | 4.721 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.410 | 1.597 | 2.494 | 0.979 |
| PyTorch eager | 0.053 | 4.036 | 0.087 | 0.091 |
| torch.compile | 0.098 | 0.263 | 3.195 | 5.395 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.445 | 2.089 | 2.932 | 0.809 |
| xarray with CuPy | 0.535 | — | 0.247 | — |
| xarray with NumPy | — | 3.883 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.141 | 1.955 | 0.590 | 1.722 |
| xarray with CuPy | 0.761 | — | 0.123 | — |
| xarray with NumPy | — | 9.331 | — | 0.028 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.246 | 2.912 | 0.468 | 0.325 |
| CuPy sparse | 0.509 | — | 9.034 | — |
| SciPy sparse | — | 7.035 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.348 | 1.882 | 0.459 | 0.357 |
| CuPy | 1.464 | — | 5.983 | — |
| Parakeet (Arrow batch to result) | 1.734 | 2.854 | 0.003 | 0.003 |
| NumPy | — | 0.513 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 10.932 | 16.720 | 3.462 | 0.981 |
| CuPy | 0.859 | — | 1.108 | — |
| NumPy | — | 3.643 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.480 | 0.763 | 1.601 | 1.007 |
| CuPy | 0.763 | — | 1.841 | — |
| NumPy | — | 7.721 | — | 0.006 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.355 | 1.214 | 0.567 | 0.554 |
| CuPy | 0.402 | — | 1.106 | — |
| NumPy | — | 0.700 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.158 | 0.823 | 1.265 | 0.459 |
| CuPy | 0.252 | — | 0.295 | — |
| NumPy | — | 0.476 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.391 | 1.770 | 0.773 | 0.766 |
| CuPy | 0.703 | — | 0.097 | — |
| NumPy | — | 1.269 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.158 | 0.561 | 0.870 | 0.258 |
| CuPy | 0.104 | — | 0.259 | — |
| NumPy | — | 0.361 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.237 | 0.194 | 0.203 | 0.162 |
| RDKit bulk (CPU) | 0.026 | 0.030 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.494 | 8.707 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 5.009 | 5.376 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.17/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.182 | 0.878 | 0.564 | 0.581 |
| JAX ragged_dot | 0.276 | 5.531 | 3.069 | 0.157 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.162 | 0.513 | 0.220 | 0.211 |
| CuPy | 0.352 | — | 0.626 | — |
| NumPy | — | 1.624 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.150 | 0.341 | 0.199 | 0.171 |
| CuPy | 0.209 | — | 0.175 | — |
| NumPy | — | 0.942 | — | 0.001 |

<!-- end measurements -->
