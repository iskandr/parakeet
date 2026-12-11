# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.13 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.13) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.611 | 552.181 | 1.043 | 2.190 |
| Parakeet (comprehension) | 29.586 | 549.929 | 0.289 | 1.054 |
| Parakeet (par.* combinators) | 31.459 | 463.549 | 0.744 | 0.884 |
| Parakeet (par.map) | 29.546 | 566.964 | 0.284 | 1.080 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.335 | — | 0.193 | — |
| torch.compile | 17.344 | — | 4.714 | — |
| torch.compile (broadcast) | 73.582 | — | 6.685 | — |
| JAX jit | 130.304 | — | 0.332 | — |
| JAX jit (blocked GEMM) | 24.694 | 894.914 | 1.912 | 1.018 |
| Faiss (IndexFlatL2) | 17.099 | 1,629.373 | 0.092 | 1.876 |
| PyKeOps | 42.605 | 1,221.533 | 0.155 | 7.712 |
| Numba (parallel) | — | 1,756.797 | — | 3.684 |
| SciPy (cKDTree) | — | 2,640.182 | — | 2.950 |
| scikit-learn (brute) | — | 10,229.533 | — | 10.251 |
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
| Parakeet (NumPy style) · untiled | 7.366 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.419 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.397 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.470 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.221 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.537 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.177 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.557 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.055 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.964 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.473 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.746 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.292 | 1,763.769 | 1.903 | 2.163 |
| Parakeet (par.nn helpers) | 68.249 | 1,776.569 | 0.312 | 2.014 |
| Parakeet (comprehension) | 68.508 | 1,759.694 | 0.976 | 2.062 |
| Parakeet (par.* combinators) | 68.230 | 1,768.115 | 0.310 | 2.008 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.737 | — | 0.087 | — |
| torch.compile | 34.395 | — | 3.427 | — |
| torch.compile (broadcast) | 90.870 | — | 2.934 | — |
| JAX jit | 148.493 | — | 7.886 | — |
| JAX jit (blocked GEMM) | 49.017 | 5,651.531 | 1.284 | 5.971 |
| PyKeOps | 46.438 | 2,385.912 | 0.132 | 8.991 |
| Numba (parallel) | — | 2,359.605 | — | 4.337 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.944 | 439.049 | 2.715 | 1.111 |
| Parakeet (par.nn helpers) | 19.896 | 439.770 | 0.233 | 1.164 |
| Parakeet (par.* combinators) | 15.010 | 429.829 | 2.626 | 1.295 |
| CuPy | 122.924 | — | 4.352 | — |
| PyTorch SDPA | 12.481 | 116,666.156 | 0.052 | 108.931 |
| torch.compile | 12.469 | — | 0.096 | — |
| JAX jit | 22.355 | — | 3.155 | — |
| JAX jit (causal SDPA) | 22.423 | 2,168.808 | 0.520 | 2.149 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.634 | 24.967 | 0.401 | 0.319 |
| Parakeet (comprehension) | 13.343 | 27.397 | 0.341 | 0.327 |
| Parakeet (NumPy broadcast) | 13.339 | 29.364 | 0.279 | 0.325 |
| Parakeet (for loop) | 13.332 | 30.797 | 0.289 | 0.327 |
| CuPy | 26.339 | — | 0.828 | — |
| PyTorch (scatter_add) | 26.312 | 68.601 | 0.061 | 0.072 |
| torch.compile | 13.191 | — | 0.846 | — |
| JAX jit | 13.312 | — | 0.158 | — |
| JAX jit (segment sum) | 25.530 | 71.583 | 0.147 | 0.185 |
| Numba (parallel) | — | 17.786 | — | 2.748 |
| Numba (serial) | — | 49.055 | — | 0.411 |
| NumPy | — | 142.082 | — | 0.124 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 107.017 | Not run on this backend | 1.357 | — |
| Parakeet (BFS->DFS, CUDA) | 112.320 | Not run on this backend | 1.127 | — |
| XGBoost (CUDA hist, 1 tree) | 7.188 | — | 0.061 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 24.749 | — | 0.956 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 12.751 | — | 1.078 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 23.298 | — | 0.906 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.599 | — | 1.224 |
| scikit-learn (HistGB) | — | 73.412 | — | 0.106 |
| LightGBM (1 tree) | — | 4.115 | — | 0.033 |
| XGBoost (hist, 1 tree) | — | 2.902 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 65.832 | Not run on this backend | 0.069 | — |
| Parakeet (BFS->DFS, CUDA) | 70.712 | Not run on this backend | 0.073 | — |
| XGBoost (CUDA hist, 1 tree) | 4.687 | — | 0.006 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.345 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 6.054 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.384 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.644 | — | 0.006 |
| scikit-learn (HistGB) | — | 54.760 | — | 0.069 |
| LightGBM (1 tree) | — | 6.063 | — | 0.027 |
| XGBoost (hist, 1 tree) | — | 2.979 | — | 0.086 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.524 | 2,476.037 | 1.590 | 2.906 |
| Parakeet (par.nn helpers) | 37.527 | 2,377.377 | 0.220 | 2.717 |
| Parakeet (par.* combinators) | 37.361 | 2,453.000 | 0.524 | 2.699 |
| CuPy | 74.851 | — | 0.557 | — |
| PyTorch (cross_entropy) | 19.338 | 903.508 | 0.022 | 1.037 |
| torch.compile | 11.667 | — | 1.636 | — |
| JAX jit | 15.695 | — | 4.604 | — |
| JAX jit (blocked logsumexp) | 21.832 | 2,342.846 | 0.755 | 2.363 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.564 | 34.338 | 0.411 | 0.136 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.009 | 41.356 | 6.610 | 8.096 | 7e-08 | 1.3e-07 | 123 |
| Parakeet par.nn.Module FP32 | 2.116 | 35.072 | 4.459 | 7.797 | 5.6e-08 | 1.1e-07 | 100 |
| Parakeet NumPy functional TF32 | 1.971 | Not run on this backend | 7.226 | — | 7.5e-05 | — | 111 |
| Parakeet par.nn.Module TF32 | 2.333 | Not run on this backend | 4.983 | — | 7.4e-05 | — | 100 |
| torch.compile FP32 | 2.557 | 57.381 | 11.522 | 24.698 | 6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.555 | — | 4.059 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.688 | — | 7.194 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.563 | 30.196 | 14.678 | 1.306 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.068 | — | 5.071 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.157 | 245.065 | 0.023 | 0.530 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.277 | 447.462 | 7.195 | 15.625 | 2e-07 | 1.7e-07 | 204 |
| Parakeet par.nn.Module FP32 | 12.461 | 328.881 | 5.672 | 14.193 | 2.1e-07 | 2e-07 | 185 |
| Parakeet NumPy functional TF32 | 6.226 | Not run on this backend | 5.622 | — | 7.8e-05 | — | 204 |
| Parakeet par.nn.Module TF32 | 5.830 | Not run on this backend | 4.094 | — | 7.8e-05 | — | 185 |
| torch.compile FP32 | 8.315 | 149.569 | 8.394 | 12.121 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.017 | — | 6.498 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.102 | — | 7.212 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.328 | 237.123 | 24.515 | 1.161 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.709 | — | 6.816 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.362 | 1,225.861 | 0.065 | 1.633 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 51.612 | 1,637.933 | 8.509 | 25.630 | 1.9e-07 | 1.1e-07 | 297 |
| Parakeet par.nn.Module FP32 | 50.607 | 1,479.652 | 7.588 | 24.526 | 1.7e-07 | 1.1e-07 | 270 |
| Parakeet NumPy functional TF32 | 19.526 | Not run on this backend | 5.809 | — | 8.1e-05 (4 outlier leaves) | — | 291 |
| Parakeet par.nn.Module TF32 | 23.589 | Not run on this backend | 5.155 | — | 8.2e-05 (5 outlier leaves) | — | 264 |
| torch.compile FP32 | 44.302 | 864.289 | 11.386 | 16.821 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.183 | — | 9.056 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.396 | — | 8.099 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.130 | 1,097.819 | 25.335 | 2.523 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 17.654 | — | 7.942 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.13/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.020 | 0.458 |
| Parakeet TF32 PTX | 5.614 | 14.573 |
| Parakeet TF32 NVRTC | 6.148 | 11.407 |
| Parakeet TF32 nvcc | 5.813 | 11.112 |
| torch.compile FP32 | 10.070 | 1.451 |
| torch.compile TF32 | 3.811 | 0.499 |
| torch.compile SDPA TF32 | 3.856 | 0.465 |
| JAX jit FP32 | 10.821 | 22.511 |
| JAX jit TF32 | 5.098 | 6.543 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.490 | 1,340.009 | 0.495 | 2.996 |
| Parakeet (2D comprehension) | 24.769 | 1,117.054 | 0.276 | 1.323 |
| PyTorch (CUDA eager) | 301.840 | — | 0.347 | — |
| PyTorch (CUDA torch.compile) | 16.241 | — | 77.533 | — |
| JAX (CUDA jit) | 25.600 | — | 4.219 | — |
| Numba (parallel) | — | 1,156.938 | — | 1.899 |
| PyTorch (shifted stencil) | — | 15,610.475 | — | 15.621 |
| JAX (jit shifted stencil) | — | 2,967.886 | — | 3.582 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 28.980 | 1,077.062 | 1.954 | 1.927 |
| Parakeet (online parfor, O(N) mem) | 848.409 | 1,174.454 | 1.256 | 2.144 |
| PyTorch (CUDA eager) | 46.531 | — | 0.222 | — |
| PyTorch (CUDA torch.compile) | 15.994 | — | 19.201 | — |
| JAX (CUDA jit) | 12.415 | — | 4.255 | — |
| SciPy (cdist + logsumexp) | — | 23,977.051 | — | 25.036 |
| Numba (parallel online) | — | 1,057.612 | — | 2.947 |
| PyTorch (cdist + logsumexp) | — | 2,899.200 | — | 2.884 |
| JAX (jit + logsumexp) | — | 1,652.943 | — | 1.493 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.916 | 636.936 | 0.236 | 0.822 |
| Parakeet (NumPy vectorized) | 11.987 | 664.455 | 0.487 | 1.144 |
| PyTorch (CUDA eager) | 870.939 | — | 0.878 | — |
| JAX (CUDA jit) | 34.650 | — | 0.159 | — |
| NumPy (vectorized RK4) | — | 31,043.829 | — | 29.570 |
| Numba (parallel) | — | 676.485 | — | 1.296 |
| PyTorch (vectorized RK4) | — | 10,916.003 | — | 11.494 |
| JAX (jit + fori_loop) | — | 5,349.929 | — | 5.741 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 813.149 | 964.088 | 1.377 | 1.491 |
| Parakeet (par.value_and_grad) | 67.812 | 3,258.359 | 0.738 | 3.686 |
| Parakeet (closed-form grad) | 67.700 | 2,583.636 | 0.605 | 3.337 |
| PyTorch (CUDA autograd) | 35.076 | — | 0.121 | — |
| JAX (CUDA jit + value_and_grad) | 31.332 | — | 0.333 | — |
| NumPy (vectorized GD) | — | 2,670.099 | — | 2.575 |
| Numba (parallel) | — | 127.952 | — | 1.513 |
| PyTorch (autograd GD) | — | 6,665.162 | — | 7.192 |
| JAX (jit + value_and_grad) | — | 3,854.050 | — | 3.095 |
| scikit-learn (L-BFGS solver) | — | 517.115 | — | 0.592 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.213 | 27.818 | 0.302 | 0.758 |
| JAX (sorted segment sum) | 6.571 | — | 0.153 | — |
| Parakeet (comprehension) | Not run on this backend | 19.048 | — | 0.311 |
| Parakeet (loop, 1T) | Not run on this backend | 21.441 | — | 0.351 |
| SciPy (scipy.sparse CSR) | — | 54.066 | — | 0.055 |
| Numba (parallel) | — | 22.481 | — | 1.163 |
| PyTorch (sparse CSR mm) | — | 22.212 | — | 0.070 |
| JAX (jit segment_sum) | — | 194.807 | — | 0.430 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.073 | 1.543 | 0.311 | 0.275 |
| JAX (batched anti-diagonals) | 3.751 | — | 0.137 | — |
| Parakeet (loop, 1T) | Not run on this backend | 29.089 | — | 0.272 |
| Numba (parallel) | — | 0.941 | — | 1.248 |
| NumPy (anti-diagonal batched) | — | 1,049.162 | — | 1.049 |
| PyTorch (anti-diagonal batched) | — | 184.130 | — | 0.176 |
| JAX (vmap + lax.scan) | — | 57.913 | — | 0.384 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.330 | 2.260 | 0.345 | 0.299 |
| JAX (jit + lax.scan) | 3.606 | 31.035 | 0.127 | 0.243 |
| NumPy (batched vectorized) | — | 398.640 | — | 0.401 |
| Numba (parallel) | — | 6.009 | — | 1.751 |
| PyTorch (batched vectorized) | — | 55.189 | — | 0.091 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.171 | 4.079 | 0.394 | 1.756 |
| Parakeet (par.map) | 0.168 | Not run on this backend | 0.230 | — |
| Parakeet (comprehension) | 0.184 | 3.911 | 0.221 | 0.214 |
| PyTorch (torch.compile) | 0.126 | — | 2.215 | — |
| PyTorch (eager) | 0.660 | — | 0.053 | — |
| JAX (jit) | 0.265 | — | 0.144 | — |
| Parakeet (par operators) | Not run on this backend | 3.793 | — | 0.223 |
| Parakeet (loop, 1T) | Not run on this backend | 3.760 | — | 0.201 |
| NumPy (broadcast) | — | 108.640 | — | 0.127 |
| Numba (parallel) | — | 1.953 | — | 0.939 |
| Numba (1T) | — | 87.837 | — | 0.333 |
| PyTorch (CPU) | — | 1,134.023 | — | 1.205 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.157 | Not run on this backend | 0.197 | — |
| Parakeet (comprehension) | 0.160 | 3.578 | 0.219 | 0.195 |
| JAX (jit) | 4.211 | — | 0.104 | — |
| Parakeet (par operators) | Not run on this backend | 3.656 | — | 0.200 |
| Parakeet (loop, 1T) | Not run on this backend | 92.132 | — | 0.261 |
| NumPy (vectorized) | — | 1,078.819 | — | 0.779 |
| Numba (parallel) | — | 6.197 | — | 0.610 |
| Numba (1T) | — | 84.580 | — | 0.277 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.378 | Not run on this backend | 0.422 | — |
| Parakeet (NumPy) | 0.381 | 1.061 | 0.392 | 0.220 |
| Parakeet (comprehension) | 0.379 | 1.125 | 0.425 | 0.234 |
| PyTorch (torch.compile) | 0.476 | — | 0.993 | — |
| JAX (jit) | 0.394 | — | 1.680 | — |
| Parakeet (par operators) | Not run on this backend | 1.094 | — | 0.218 |
| Parakeet (loop, 1T) | Not run on this backend | 18.630 | — | 0.294 |
| NumPy (broadcast) | — | 959.731 | — | 0.964 |
| Numba (parallel) | — | 1.827 | — | 0.513 |
| PyTorch (broadcast) | — | 307.664 | — | 0.312 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.481 | 8.370 | 0.340 | 0.350 |
| Parakeet (par.parfor) | 0.454 | Not run on this backend | 0.257 | — |
| Parakeet (comprehension) | 0.641 | 16.407 | 0.361 | 0.354 |
| PyTorch (torch.compile) | 0.277 | — | 2.662 | — |
| JAX (jit) | 2.085 | — | 0.059 | — |
| Parakeet (par operators) | Not run on this backend | 11.798 | — | 0.299 |
| Parakeet (loop, 1T) | Not run on this backend | 17.316 | — | 0.277 |
| NumPy (slicing) | — | 22.971 | — | 0.027 |
| Numba (parallel) | — | 2.020 | — | 0.500 |
| PyTorch (conv2d) | — | 43.500 | — | 0.065 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.380 | Not run on this backend | 0.368 | — |
| JAX (associative_scan) | 0.774 | — | 1.371 | — |
| Parakeet (parallel scan) | Not run on this backend | 14.736 | — | 0.255 |
| Parakeet (SciPy lfilter) | Not run on this backend | 17.564 | — | 0.351 |
| Parakeet (1T) | Not run on this backend | 33.284 | — | 0.199 |
| SciPy (lfilter) | — | 66.475 | — | 0.066 |
| Numba (1T) | — | 26.422 | — | 0.155 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.468 | 12.324 | 0.716 | 0.507 |
| Parakeet (comprehension) | 1.456 | 12.232 | 0.641 | 0.499 |
| PyTorch (torch.compile) | 0.367 | — | 1.633 | — |
| JAX (jit) | 0.800 | — | 0.402 | — |
| Parakeet (loop, 1T) | Not run on this backend | 84.740 | — | 0.389 |
| NumPy (matmul + add.at) | — | 125.777 | — | 0.124 |
| Numba (parallel) | — | 9.063 | — | 3.033 |
| PyTorch (cdist + scatter) | — | 231.111 | — | 0.243 |
| scikit-learn (KMeans, 1 iter) | — | 46.971 | — | 0.087 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.13/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.360 | Not run on this backend | 0.423 | — |
| Parakeet (Biotite sequences to score) | 15.006 | 4.201 | 0.592 | 0.512 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.844 | — | 0.333 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.183 | — | 0.518 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.798 | — | 0.570 |
| Biopython (C PairwiseAligner) | — | 15.037 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 23.792 | — | 0.026 |
| parasail (C SIMD) | — | 12.811 | — | 0.013 |
| Numba (parallel) | — | 5.977 | — | 1.296 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.843 | Not run on this backend | 0.671 | — |
| Parakeet (list[str] to result) | 4.134 | 1.761 | 0.529 | 0.307 |
| Parakeet (pandas Arrow strings to result) | 4.036 | 1.281 | 0.307 | 0.313 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.635 | — | 0.725 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.755 | — | 0.266 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.084 | — | 0.245 |
| edlib (C++ Myers) | — | 7.194 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.030 | — | 0.005 |
| Numba (parallel) | — | 0.155 | — | 2.332 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.294 | Not run on this backend | 1.370 | — |
| PyTorch (torch.compile float32) | 0.745 | — | 1.974 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 30.452 | — | 2.088 |
| Parakeet (tiled, 1T) | Not run on this backend | 57.743 | — | 0.495 |
| Parakeet (naive loop, 1T) | Not run on this backend | 57.860 | — | 0.225 |
| RDKit (C++ BulkTanimoto) | — | 306.252 | — | 0.303 |
| Numba (parallel) | — | 1.979 | — | 0.781 |
| SciPy (cdist jaccard) | — | 7,823.387 | — | 7.688 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.076 | Not run on this backend | 3.860 | — |
| Parakeet (comprehension) | 1.081 | Not run on this backend | 3.943 | — |
| Parakeet (Biotite atoms to result) | 1.637 | Not run on this backend | 3.939 | — |
| PyTorch (batched SVD) | 1.592 | 7.400 | 0.691 | 0.070 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.881 | — | 2.885 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.139 | — | 2.744 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.574 | — | 2.479 |
| NumPy (batched SVD) | — | 27.211 | — | 0.028 |
| Biotite (batched f32) | — | 29.409 | — | 0.031 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.752 | — | 3.144 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.351 | Not run on this backend | 0.240 | — |
| PyTorch (scatter_add) | 0.808 | — | 0.024 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 25.715 | — | 0.314 |
| Parakeet (scatter, 1T) | Not run on this backend | 25.212 | — | 0.227 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.428 | — | 0.226 |
| NumPy (6× bincount) | — | 33.864 | — | 0.038 |
| Numba (1T) | — | 7.936 | — | 0.299 |
| Numba (parallel) | — | 81.125 | — | 3.302 |
| PyTorch (scatter) | — | 29.383 | — | 0.026 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.117 | 2.134 | 0.546 | 0.417 |
| Parakeet (par.parfor) | 0.109 | 1.089 | 0.345 | 0.291 |
| Parakeet (NumPy) | 0.349 | 6.890 | 1.211 | 1.565 |
| Parakeet (Biotite atoms to result) | 1.536 | Not run on this backend | 3.995 | — |
| PyTorch (torch.compile) | 0.074 | — | 1.364 | — |
| JAX (jit) | 0.264 | — | 0.351 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.406 | — | 0.280 |
| NumPy (broadcast) | — | 34.408 | — | 0.040 |
| Biotite (dihedral) | — | 43.332 | — | 0.043 |
| Numba (parallel) | — | 0.395 | — | 0.971 |
| PyTorch (vectorized) | — | 14.940 | — | 0.018 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 8.348 | — | 4.125 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.443 | Not run on this backend | 0.382 | — |
| Parakeet (filter_pairs) | 2.817 | Not run on this backend | 0.451 | — |
| Parakeet (Biotite atoms to result) | 5.067 | 3.840 | 0.343 | 0.349 |
| PyTorch (cdist + nonzero) | 0.828 | — | 0.032 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.490 | — | 0.914 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.065 | — | 0.300 |
| Parakeet (par.filter_pairs) | Not run on this backend | 3.004 | — | 0.288 |
| Parakeet (loop, 1T) | Not run on this backend | 21.358 | — | 0.335 |
| SciPy (cKDTree.query_pairs) | — | 6.795 | — | 0.007 |
| Biotite (CellList) | — | 8.957 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.540 | — | 1.421 |
| SciPy (cdist full matrix) | — | 120.831 | — | 0.123 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 84.797 | 173.892 | 0.618 | 0.635 |
| Parakeet (FASTQ text pairs to result) | 132.727 | 184.091 | 0.609 | 0.613 |
| Parakeet (read comprehension) | Not run on this backend | 175.675 | — | 0.715 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 283.643 | — | 0.677 |
| Numba (parallel rolling) | — | 540.146 | — | 4.593 |
| Biotite (KmerAlphabet) | — | 5,198.388 | — | 9.859 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.807 | Not run on this backend | 0.746 | — |
| Parakeet (list[str] to result) | 7.502 | 3.793 | 0.238 | 0.213 |
| Parakeet (packed, multicore) | Not run on this backend | 0.987 | — | 0.637 |
| Parakeet (packed, 1T) | Not run on this backend | 9.445 | — | 0.534 |
| Numba (same unitig scoring, parallel) | — | 0.311 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 12.215 | Not run on this backend | 0.761 | — |
| Parakeet (list[str] to abundance) | 43.055 | 56.573 | 0.969 | 0.914 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 8.829 | — | 0.755 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 126.258 | — | 0.723 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 75.859 | — | 0.710 |
| Numba (parallel EC + EM) | — | 11.976 | — | 4.896 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.213 | 3.958 | 1.909 | 1.175 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.021 | — | 1.924 |
| Parakeet (1T) | Not run on this backend | 24.449 | — | 0.032 |
| Numba (parallel, 32T) | — | 12.167 | — | 12.608 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,102.355 | — | 2.157 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.341 | 1.600 | 0.709 | 0.721 |
| Parakeet (pandas, dense keys) | 1.333 | 1.994 | 0.403 | 1.004 |
| Parakeet (SeriesGroupBy .agg) | 1.348 | 2.079 | 0.274 | 0.560 |
| Parakeet (pandas, dynamic keys) | 8.811 | 13.029 | 0.748 | 1.069 |
| Parakeet (direct pd.DataFrame) | 9.120 | 19.640 | 0.541 | 1.098 |
| pandas (eager) | — | 25.415 | — | 0.037 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 44.982 | 61.569 | 0.933 | 1.568 |
| Parakeet (direct pd.DataFrame) | 43.757 | 71.613 | 0.785 | 1.460 |
| pandas (eager) | — | 44.287 | — | 0.040 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.792 | 21.053 | 0.644 | 1.258 |
| Parakeet (direct pd.DataFrame) | 16.372 | 24.517 | 0.474 | 0.816 |
| pandas (eager) | — | 8.271 | — | 0.014 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.000 | 1.537 | 0.312 | 0.397 |
| Parakeet (direct pd.DataFrame) | 1.660 | 2.599 | 0.217 | 0.289 |
| pandas (eager) | — | 4.857 | — | 0.008 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.172 | 2.048 | 0.539 | 0.883 |
| Parakeet (direct pd.Series) | 6.383 | 2.518 | 0.374 | 0.637 |
| pandas (eager) | — | 21.066 | — | 0.036 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.631 | 5.789 | 0.524 | 0.539 |
| Parakeet (direct pd.Series) | 10.450 | 6.009 | 0.346 | 0.377 |
| pandas (eager) | — | 41.498 | — | 0.030 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.277 | 1.869 | 0.317 | 0.523 |
| Parakeet (direct pd.Series Arrow) | 1.331 | 2.217 | 0.201 | 0.291 |
| pandas (eager, object str) | — | 19.061 | — | 0.024 |
| pandas (eager, pyarrow str) | — | 18.487 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.478 | 11.435 | 0.401 | 0.671 |
| Parakeet (direct pd.Series Float64) | 8.954 | 13.744 | 0.300 | 0.382 |
| pandas (eager) | — | 26.827 | — | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.285 | 2.530 | 0.243 | 0.366 |
| Parakeet (direct pd.DataFrame) | 1.685 | 3.408 | 0.175 | 0.317 |
| pandas (eager) | — | 21.428 | — | 0.031 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.987 | 0.335 | 0.183 | 0.233 |
| Python class + NumPy (eager) | — | 1.548 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.607 | 2.260 | 0.164 | 0.191 |
| Parakeet (Alphabet LUT) | 1.698 | 0.952 | 0.160 | 0.178 |
| Parakeet (loop) | 1.165 | Not run on this backend | 0.164 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.503 | — | 0.216 |
| NumPy (broadcast) | — | 5.666 | — | 0.006 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 14.842 | 1.830 | 0.902 | 1.359 |
| pandas (eager) | — | 0.453 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.030 | 0.962 | 0.225 | 0.266 |
| pandas (eager) | — | 0.945 | — | 0.003 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.468 | 1.836 | 0.257 | 0.322 |
| pandas (eager) | — | 4.858 | — | 0.017 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.062 | 1.599 | 0.280 | 0.412 |
| pandas (eager) | — | 5.738 | — | 0.009 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.397 | 0.895 |
| Parakeet (comprehension) | 0.354 | 0.416 |
| Parakeet (par.* combinators) | 0.349 | 0.425 |
| Parakeet (par.map) | 0.448 | 0.467 |
| Parakeet (for loop) | 0.313 | 0.431 |
| Numba (parallel) | 0.045 | 1.096 |
| Faiss (IndexFlatL2) | 0.061 | 0.004 |
| SciPy (cKDTree) | 7.791 | 0.009 |
| scikit-learn (brute) | 1.298 | 0.021 |
| PyKeOps | 0.096 | 6.332 |
| PyTorch (cdist) | 211.354 | 0.286 |
| NumPy | 9.259 | 0.022 |
| JAX jit (blocked GEMM) | 0.571 | 0.207 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.940 | 0.364 |
| Parakeet (par.nn helpers) | 0.994 | 0.253 |
| Parakeet (comprehension) | 0.971 | 0.288 |
| Parakeet (par.* combinators) | 1.001 | 0.251 |
| Parakeet (for loop) | 0.908 | 0.277 |
| Numba (parallel) | 5.997 | 1.843 |
| PyKeOps | 0.240 | 6.661 |
| SciPy (cdist) | 1.448 | 0.009 |
| PyTorch (cdist) | 221.130 | 0.198 |
| NumPy | 10.099 | 0.012 |
| JAX jit (blocked GEMM) | 1.134 | 0.104 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.428 | 0.003 |
| Parakeet (comprehension) | 1.547 | 0.002 |
| Parakeet (par.* combinators) | 1.232 | 0.002 |
| Parakeet (par.map) | 1.341 | 0.002 |
| Parakeet (for loop) | 1.221 | 0.002 |
| Numba (parallel) | 2.871 | 0.003 |
| Faiss (IndexFlatL2) | 0.946 | 0.002 |
| SciPy (cKDTree) | 15.563 | 0.017 |
| scikit-learn (brute) | 19.280 | 0.024 |
| PyKeOps | 2.276 | 0.005 |
| PyTorch (cdist) | 228.613 | 0.259 |
| NumPy | 266.304 | 0.257 |
| JAX jit (blocked GEMM) | 4.382 | 0.089 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.076 | 0.005 |
| Parakeet (par.nn helpers) | 4.458 | 0.007 |
| Parakeet (comprehension) | 4.163 | 0.006 |
| Parakeet (par.* combinators) | 3.922 | 0.006 |
| Parakeet (for loop) | 4.424 | 0.005 |
| Numba (parallel) | 4.098 | 0.005 |
| PyKeOps | 4.431 | 0.011 |
| SciPy (cdist) | 84.423 | 0.079 |
| PyTorch (cdist) | 239.630 | 0.289 |
| NumPy | 296.261 | 0.293 |
| JAX jit (blocked GEMM) | 12.297 | 0.124 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.290 | 0.726 |
| Parakeet (par.nn helpers) | 1.363 | 0.709 |
| Parakeet (par.* combinators) | 1.604 | 0.875 |
| PyTorch SDPA | 574.113 | 0.668 |
| NumPy | 7.222 | 0.028 |
| JAX jit (causal SDPA) | 3.007 | 0.103 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.785 | 0.316 |
| Parakeet (par.nn helpers) | 1.507 | 0.325 |
| Parakeet (par.* combinators) | 2.787 | 0.441 |
| PyTorch (cross_entropy) | 1.751 | 0.032 |
| NumPy | 4.399 | 0.014 |
| JAX jit (blocked logsumexp) | 3.848 | 0.178 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.519 | 0.318 |
| Parakeet (comprehension) | 0.558 | 0.309 |
| Parakeet (NumPy broadcast) | 0.555 | 0.302 |
| Parakeet (for loop) | 0.516 | 0.290 |
| Numba (parallel) | 0.136 | 3.064 |
| Numba (serial) | 0.326 | 0.380 |
| PyTorch (scatter_add) | 0.575 | 0.002 |
| NumPy | 0.702 | 0.001 |
| JAX jit (segment sum) | 0.819 | 0.098 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.13 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`543d5d6d4b2b`](https://github.com/iskandr/parakeet/commit/543d5d6d4b2b5fc8702a4ccc5fb391a468298212).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.13/benchmarks)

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
| Parakeet (planned) | 0.131 | 0.596 | 0.669 | 0.587 |
| Parakeet (source order) | 0.124 | 0.491 | 0.271 | 0.211 |
| JAX jit (factored) | 0.178 | 0.901 | 0.171 | 0.117 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.076 | 0.531 | 0.463 | 0.221 |
| Parakeet (source order) | 0.821 | 0.444 | 0.358 | 0.179 |
| JAX jit (factored) | 0.157 | 0.198 | 0.131 | 0.110 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.081 | 0.598 | 0.464 | 0.255 |
| Parakeet (source order) | 0.895 | 0.790 | 0.388 | 0.223 |
| JAX jit (factored) | 0.161 | 0.557 | 0.105 | 0.072 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.207 | 1.862 | 0.899 | 0.226 |
| Parakeet (separate projections) | 0.211 | 1.261 | 1.260 | 0.262 |
| JAX jit (factored) | 0.304 | 2.912 | 3.447 | 0.078 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.077 | Not run on this backend | 0.186 | — |
| Parakeet (NVRTC) | 0.078 | Not run on this backend | 0.074 | — |
| JAX jit | 0.170 | 0.788 | 0.073 | 0.018 |
| Parakeet (CPU) | Not run on this backend | 0.287 | — | 0.350 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.277 | 3.598 | 0.705 | 0.749 |
| JAX jit (sorted segment reductions) | 0.480 | 5.851 | 0.316 | 0.467 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.376 | 2.059 | 0.307 | 0.287 |
| JAX jit (rolling hyperplane JVP) | 3.187 | 7.503 | 0.154 | 0.319 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.467 | 1.623 | 0.522 | 0.635 |
| JAX jit (rolling hyperplanes) | 2.781 | 3.781 | 0.186 | 0.321 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.875 | 1.568 | 0.423 | 0.636 |
| Parakeet (Arrow input) | 4.838 | 8.338 | 0.263 | 0.243 |
| pandas Categorical | — | 0.073 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.080 | 2.225 | 0.182 | 0.178 |
| JAX jit (static dictionary) | 0.161 | 0.345 | 0.073 | 0.129 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.109 | 0.873 | 0.376 | 0.604 |
| JAX jit (packed gather) | 0.192 | 0.662 | 0.093 | 0.123 |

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
| Parakeet | 0.260 | 1.947 | 1.908 | 0.278 |
| PyTorch matmul | 0.026 | 76.243 | 0.179 | 0.078 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.270 | 3.028 | 1.293 | 0.290 |
| PyTorch matmul | 0.030 | 8.109 | 0.001 | 0.009 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.275 | 1.544 | 1.758 | 0.271 |
| PyTorch matmul | 0.022 | 74.955 | 0.127 | 0.076 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.279 | 1.299 | 1.158 | 0.285 |
| PyTorch matmul | 0.029 | 8.622 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.039 | 10.464 | 0.006 | 0.449 |
| PyTorch eager | 0.228 | 12.051 | 0.001 | 0.006 |
| torch.compile | 0.211 | 0.551 | 1.161 | 2.388 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.516 | 223.096 | 9.143 | 11.492 |
| PyTorch eager | 3.597 | 40.221 | 0.004 | 0.172 |
| torch.compile | 1.584 | 15.884 | 3.328 | 5.295 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.304 | 1.615 | 2.186 | 0.897 |
| PyTorch eager | 0.047 | 0.413 | 0.084 | 0.048 |
| torch.compile | 0.058 | 0.326 | 2.676 | 5.438 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.334 | 2.304 | 2.655 | 0.841 |
| xarray with CuPy | 0.389 | — | 0.213 | — |
| xarray with NumPy | — | 3.439 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.701 | 2.263 | 0.526 | 1.826 |
| xarray with CuPy | 0.633 | — | 0.107 | — |
| xarray with NumPy | — | 9.986 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.187 | 2.836 | 0.370 | 0.348 |
| CuPy sparse | 0.389 | — | 7.552 | — |
| SciPy sparse | — | 7.441 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.320 | 1.877 | 0.409 | 0.393 |
| CuPy | 1.042 | — | 5.057 | — |
| Parakeet (Arrow batch to result) | 1.481 | 2.592 | 0.002 | 0.003 |
| NumPy | — | 0.560 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 11.602 | 18.027 | 3.048 | 1.093 |
| CuPy | 0.643 | — | 0.930 | — |
| NumPy | — | 3.820 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.167 | 0.727 | 1.330 | 1.242 |
| CuPy | 0.535 | — | 1.509 | — |
| NumPy | — | 9.740 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.273 | 1.222 | 0.521 | 0.600 |
| CuPy | 0.274 | — | 0.924 | — |
| NumPy | — | 0.891 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.117 | 0.935 | 1.086 | 0.529 |
| CuPy | 0.173 | — | 0.244 | — |
| NumPy | — | 0.483 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.292 | 1.676 | 0.671 | 0.813 |
| CuPy | 0.467 | — | 0.076 | — |
| NumPy | — | 1.389 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.118 | 0.566 | 0.771 | 0.281 |
| CuPy | 0.067 | — | 0.229 | — |
| NumPy | — | 0.367 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.166 | 0.177 | 0.190 | 0.181 |
| RDKit bulk (CPU) | 0.022 | 0.036 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.319 | 9.592 | 0.008 | 0.011 |
| RDKit parse and bulk (CPU) | 4.077 | 5.843 | 0.004 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.13/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.127 | 0.711 | 0.500 | 0.641 |
| JAX ragged_dot | 0.307 | 5.667 | 2.554 | 0.153 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.129 | 0.627 | 0.200 | 0.220 |
| CuPy | 0.229 | — | 0.519 | — |
| NumPy | — | 1.675 | — | 0.004 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.108 | 0.319 | 0.184 | 0.184 |
| CuPy | 0.147 | — | 0.154 | — |
| NumPy | — | 1.004 | — | 0.001 |

<!-- end measurements -->
