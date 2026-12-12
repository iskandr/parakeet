# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.15 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.15) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.686 | 519.850 | 0.988 | 1.728 |
| Parakeet (comprehension) | 29.665 | 479.088 | 0.286 | 1.032 |
| Parakeet (par.* combinators) | 31.561 | 380.690 | 0.744 | 0.843 |
| Parakeet (par.map) | 29.677 | 457.693 | 0.281 | 0.880 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.296 | — | 0.210 | — |
| torch.compile | 17.326 | — | 4.809 | — |
| torch.compile (broadcast) | 73.676 | — | 6.716 | — |
| JAX jit | 130.716 | — | 0.329 | — |
| JAX jit (blocked GEMM) | 26.051 | 602.441 | 2.073 | 0.823 |
| Faiss (IndexFlatL2) | 18.307 | 1,296.278 | 0.093 | 1.414 |
| PyKeOps | 42.885 | 1,285.500 | 0.163 | 8.432 |
| Numba (parallel) | — | 1,696.264 | — | 3.015 |
| SciPy (cKDTree) | — | 3,177.489 | — | 3.960 |
| scikit-learn (brute) | — | 11,248.107 | — | 11.155 |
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
| Parakeet (NumPy style) · untiled | 8.968 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.440 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.951 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.508 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.274 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.746 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.278 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.629 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.002 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.057 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.764 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.969 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.584 | 2,519.140 | 1.922 | 2.928 |
| Parakeet (par.nn helpers) | 68.527 | 2,494.029 | 0.346 | 2.830 |
| Parakeet (comprehension) | 68.609 | 2,564.644 | 1.018 | 2.834 |
| Parakeet (par.* combinators) | 68.250 | 2,565.641 | 0.334 | 2.768 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.659 | — | 0.088 | — |
| torch.compile | 34.386 | — | 3.483 | — |
| torch.compile (broadcast) | 91.461 | — | 3.057 | — |
| JAX jit | 148.915 | — | 7.720 | — |
| JAX jit (blocked GEMM) | 49.126 | 3,894.462 | 1.317 | 5.237 |
| PyKeOps | 46.715 | 2,506.194 | 0.139 | 8.894 |
| Numba (parallel) | — | 2,423.405 | — | 4.309 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.536 | 559.052 | 2.790 | 1.338 |
| Parakeet (par.nn helpers) | 19.965 | 577.007 | 0.241 | 1.374 |
| Parakeet (par.* combinators) | 15.253 | 595.292 | 2.733 | 1.477 |
| CuPy | 123.062 | — | 4.338 | — |
| PyTorch SDPA | 12.540 | 96,759.774 | 0.058 | 103.969 |
| torch.compile | 12.522 | — | 0.111 | — |
| JAX jit | 22.437 | — | 3.305 | — |
| JAX jit (causal SDPA) | 22.469 | 2,007.697 | 0.509 | 2.145 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.676 | 15.544 | 0.414 | 0.310 |
| Parakeet (comprehension) | 13.346 | 19.523 | 0.355 | 0.308 |
| Parakeet (NumPy broadcast) | 13.345 | 22.400 | 0.269 | 0.312 |
| Parakeet (for loop) | 13.344 | 24.718 | 0.302 | 0.310 |
| CuPy | 26.328 | — | 0.792 | — |
| PyTorch (scatter_add) | 26.315 | 71.705 | 0.067 | 0.087 |
| torch.compile | 13.191 | — | 0.915 | — |
| JAX jit | 13.157 | — | 0.157 | — |
| JAX jit (segment sum) | 25.281 | 59.831 | 0.146 | 0.151 |
| Numba (parallel) | — | 15.639 | — | 2.533 |
| Numba (serial) | — | 45.422 | — | 0.397 |
| NumPy | — | 129.024 | — | 0.129 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 107.880 | Not run on this backend | 1.401 | — |
| Parakeet (BFS->DFS, CUDA) | 113.092 | Not run on this backend | 1.112 | — |
| XGBoost (CUDA hist, 1 tree) | 4.945 | — | 0.061 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 21.921 | — | 0.841 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 10.987 | — | 0.990 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 21.461 | — | 0.783 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 10.623 | — | 1.037 |
| scikit-learn (HistGB) | — | 62.588 | — | 0.082 |
| LightGBM (1 tree) | — | 4.722 | — | 0.034 |
| XGBoost (hist, 1 tree) | — | 3.293 | — | 0.014 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 66.218 | Not run on this backend | 0.069 | — |
| Parakeet (BFS->DFS, CUDA) | 72.560 | Not run on this backend | 0.074 | — |
| XGBoost (CUDA hist, 1 tree) | 6.741 | — | 0.008 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.008 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 4.750 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.013 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.636 | — | 0.005 |
| scikit-learn (HistGB) | — | 52.372 | — | 0.064 |
| LightGBM (1 tree) | — | 6.512 | — | 0.027 |
| XGBoost (hist, 1 tree) | — | 2.880 | — | 0.044 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.514 | 2,950.767 | 1.685 | 3.115 |
| Parakeet (par.nn helpers) | 37.576 | 2,727.247 | 0.244 | 3.000 |
| Parakeet (par.* combinators) | 37.466 | 2,842.691 | 0.548 | 3.128 |
| CuPy | 74.980 | — | 0.597 | — |
| PyTorch (cross_entropy) | 20.372 | 791.427 | 0.022 | 0.981 |
| torch.compile | 11.665 | — | 1.697 | — |
| JAX jit | 15.678 | — | 4.531 | — |
| JAX jit (blocked logsumexp) | 21.664 | 1,713.102 | 0.728 | 1.958 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.364 | 23.901 | 0.423 | 0.139 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.223 | 30.197 | 7.601 | 7.915 | 4.9e-08 | 1e-07 | 123 |
| Parakeet par.nn.Module FP32 | 2.151 | 28.045 | 4.364 | 7.912 | 4.4e-08 | 1.1e-07 | 100 |
| Parakeet NumPy functional TF32 | 1.821 | Not run on this backend | 8.858 | — | 7.5e-05 | — | 113 |
| Parakeet par.nn.Module TF32 | 1.854 | Not run on this backend | 6.296 | — | 7.5e-05 | — | 102 |
| torch.compile FP32 | 2.512 | 55.181 | 11.715 | 22.148 | 5.9e-08 | 1e-07 | — |
| torch.compile TF32 | 2.589 | — | 4.166 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.600 | — | 7.497 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.765 | 27.664 | 14.832 | 1.222 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.078 | — | 5.212 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.267 | 180.483 | 0.023 | 0.474 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.677 | 388.901 | 8.399 | 14.685 | 2.1e-07 | 2.1e-07 | 204 |
| Parakeet par.nn.Module FP32 | 13.193 | 298.920 | 5.890 | 13.384 | 2.1e-07 | 2.1e-07 | 185 |
| Parakeet NumPy functional TF32 | 5.981 | Not run on this backend | 8.014 | — | 7.9e-05 | — | 208 |
| Parakeet par.nn.Module TF32 | 6.253 | Not run on this backend | 6.133 | — | 7.9e-05 | — | 189 |
| torch.compile FP32 | 10.292 | 131.280 | 8.645 | 11.587 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.991 | — | 6.700 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.116 | — | 7.310 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.162 | 244.385 | 24.151 | 1.158 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.167 | — | 6.883 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.141 | 961.913 | 0.066 | 1.381 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 56.485 | 1,544.254 | 8.096 | 24.520 | 1.8e-07 | 1.2e-07 | 297 |
| Parakeet par.nn.Module FP32 | 56.144 | 1,254.261 | 8.042 | 23.535 | 1.7e-07 | 1.3e-07 | 270 |
| Parakeet NumPy functional TF32 | 23.321 | Not run on this backend | 8.877 | — | 8.1e-05 (4 outlier leaves) | — | 297 |
| Parakeet par.nn.Module TF32 | 22.717 | Not run on this backend | 7.567 | — | 8.2e-05 (5 outlier leaves) | — | 270 |
| torch.compile FP32 | 44.667 | 685.583 | 11.004 | 15.053 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.614 | — | 9.292 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.842 | — | 8.333 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.270 | 981.650 | 25.596 | 2.163 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 18.521 | — | 7.919 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.15/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.039 | 0.477 |
| Parakeet TF32 PTX | 5.993 | 15.331 |
| Parakeet TF32 NVRTC | 6.317 | 11.557 |
| Parakeet TF32 nvcc | 5.876 | 11.526 |
| torch.compile FP32 | 10.234 | 1.494 |
| torch.compile TF32 | 3.833 | 0.516 |
| torch.compile SDPA TF32 | 3.817 | 0.477 |
| JAX jit FP32 | 12.225 | 22.885 |
| JAX jit TF32 | 7.036 | 6.816 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 30.169 | 2,102.590 | 0.523 | 3.747 |
| Parakeet (2D comprehension) | 24.973 | 2,036.962 | 0.293 | 2.271 |
| PyTorch (CUDA eager) | 301.926 | — | 0.351 | — |
| PyTorch (CUDA torch.compile) | 16.314 | — | 77.889 | — |
| JAX (CUDA jit) | 21.580 | — | 4.351 | — |
| Numba (parallel) | — | 1,032.383 | — | 1.843 |
| PyTorch (shifted stencil) | — | 16,674.447 | — | 15.614 |
| JAX (jit shifted stencil) | — | 2,222.952 | — | 3.006 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 30.375 | 1,230.976 | 2.005 | 2.071 |
| Parakeet (online parfor, O(N) mem) | 852.232 | 1,739.181 | 1.302 | 2.413 |
| PyTorch (CUDA eager) | 46.888 | — | 0.240 | — |
| PyTorch (CUDA torch.compile) | 16.106 | — | 19.370 | — |
| JAX (CUDA jit) | 12.550 | — | 4.183 | — |
| SciPy (cdist + logsumexp) | — | 21,407.883 | — | 20.548 |
| Numba (parallel online) | — | 1,026.824 | — | 2.857 |
| PyTorch (cdist + logsumexp) | — | 2,768.418 | — | 2.822 |
| JAX (jit + logsumexp) | — | 1,839.085 | — | 1.544 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.710 | 622.322 | 0.234 | 0.807 |
| Parakeet (NumPy vectorized) | 10.075 | 652.618 | 0.473 | 1.073 |
| PyTorch (CUDA eager) | 873.161 | — | 0.874 | — |
| JAX (CUDA jit) | 34.806 | — | 0.164 | — |
| NumPy (vectorized RK4) | — | 26,939.282 | — | 27.881 |
| Numba (parallel) | — | 611.107 | — | 1.165 |
| PyTorch (vectorized RK4) | — | 10,291.962 | — | 8.507 |
| JAX (jit + fori_loop) | — | 5,043.593 | — | 5.023 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 813.857 | 895.477 | 1.430 | 1.330 |
| Parakeet (par.value_and_grad) | 67.806 | 2,990.681 | 0.736 | 3.389 |
| Parakeet (closed-form grad) | 67.958 | 2,975.968 | 0.620 | 3.243 |
| PyTorch (CUDA autograd) | 35.319 | — | 0.121 | — |
| JAX (CUDA jit + value_and_grad) | 31.385 | — | 0.337 | — |
| NumPy (vectorized GD) | — | 2,558.921 | — | 2.532 |
| Numba (parallel) | — | 121.975 | — | 1.541 |
| PyTorch (autograd GD) | — | 7,271.117 | — | 7.796 |
| JAX (jit + value_and_grad) | — | 4,925.201 | — | 4.107 |
| scikit-learn (L-BFGS solver) | — | 667.549 | — | 0.597 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.162 | 18.246 | 0.291 | 0.723 |
| JAX (sorted segment sum) | 6.753 | — | 0.174 | — |
| Parakeet (comprehension) | Not run on this backend | 16.500 | — | 0.281 |
| Parakeet (loop, 1T) | Not run on this backend | 17.492 | — | 0.314 |
| SciPy (scipy.sparse CSR) | — | 54.355 | — | 0.054 |
| Numba (parallel) | — | 16.288 | — | 1.068 |
| PyTorch (sparse CSR mm) | — | 22.913 | — | 0.040 |
| JAX (jit segment_sum) | — | 156.927 | — | 0.401 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.136 | 1.601 | 0.322 | 0.268 |
| JAX (batched anti-diagonals) | 3.889 | — | 0.134 | — |
| Parakeet (loop, 1T) | Not run on this backend | 27.968 | — | 0.263 |
| Numba (parallel) | — | 0.988 | — | 1.035 |
| NumPy (anti-diagonal batched) | — | 1,019.281 | — | 1.062 |
| PyTorch (anti-diagonal batched) | — | 166.491 | — | 0.162 |
| JAX (vmap + lax.scan) | — | 56.377 | — | 0.376 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.461 | 2.597 | 0.355 | 0.285 |
| JAX (jit + lax.scan) | 3.104 | 35.415 | 0.124 | 0.247 |
| NumPy (batched vectorized) | — | 371.019 | — | 0.386 |
| Numba (parallel) | — | 2.251 | — | 1.637 |
| PyTorch (batched vectorized) | — | 95.012 | — | 0.081 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.179 | 3.591 | 0.437 | 1.776 |
| Parakeet (par.map) | 0.178 | Not run on this backend | 0.239 | — |
| Parakeet (comprehension) | 0.179 | 3.757 | 0.233 | 0.187 |
| PyTorch (torch.compile) | 0.125 | — | 2.236 | — |
| PyTorch (eager) | 0.662 | — | 0.059 | — |
| JAX (jit) | 0.278 | — | 0.148 | — |
| Parakeet (par operators) | Not run on this backend | 3.549 | — | 0.205 |
| Parakeet (loop, 1T) | Not run on this backend | 3.635 | — | 0.204 |
| NumPy (broadcast) | — | 97.512 | — | 0.134 |
| Numba (parallel) | — | 1.907 | — | 0.825 |
| Numba (1T) | — | 86.728 | — | 0.319 |
| PyTorch (CPU) | — | 994.060 | — | 1.026 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.154 | Not run on this backend | 0.210 | — |
| Parakeet (comprehension) | 0.159 | 3.486 | 0.224 | 0.174 |
| JAX (jit) | 4.263 | — | 0.108 | — |
| Parakeet (par operators) | Not run on this backend | 3.525 | — | 0.174 |
| Parakeet (loop, 1T) | Not run on this backend | 78.640 | — | 0.236 |
| NumPy (vectorized) | — | 873.544 | — | 0.608 |
| Numba (parallel) | — | 6.176 | — | 0.551 |
| Numba (1T) | — | 80.273 | — | 0.269 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.379 | Not run on this backend | 0.412 | — |
| Parakeet (NumPy) | 0.384 | 1.100 | 0.400 | 0.197 |
| Parakeet (comprehension) | 0.383 | 1.174 | 0.403 | 0.213 |
| PyTorch (torch.compile) | 0.404 | — | 0.975 | — |
| JAX (jit) | 0.389 | — | 1.613 | — |
| Parakeet (par operators) | Not run on this backend | 1.148 | — | 0.208 |
| Parakeet (loop, 1T) | Not run on this backend | 16.755 | — | 0.268 |
| NumPy (broadcast) | — | 840.406 | — | 0.851 |
| Numba (parallel) | — | 1.820 | — | 0.462 |
| PyTorch (broadcast) | — | 300.336 | — | 0.255 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.487 | 9.105 | 0.312 | 0.313 |
| Parakeet (par.parfor) | 0.458 | Not run on this backend | 0.259 | — |
| Parakeet (comprehension) | 0.644 | 16.285 | 0.370 | 0.336 |
| PyTorch (torch.compile) | 0.280 | — | 2.693 | — |
| JAX (jit) | 2.157 | — | 0.071 | — |
| Parakeet (par operators) | Not run on this backend | 11.546 | — | 0.282 |
| Parakeet (loop, 1T) | Not run on this backend | 14.318 | — | 0.256 |
| NumPy (slicing) | — | 20.977 | — | 0.022 |
| Numba (parallel) | — | 1.850 | — | 0.433 |
| PyTorch (conv2d) | — | 41.914 | — | 0.071 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.471 | Not run on this backend | 0.374 | — |
| JAX (associative_scan) | 0.820 | — | 1.342 | — |
| Parakeet (parallel scan) | Not run on this backend | 12.105 | — | 0.245 |
| Parakeet (SciPy lfilter) | Not run on this backend | 11.215 | — | 0.318 |
| Parakeet (1T) | Not run on this backend | 26.096 | — | 0.186 |
| SciPy (lfilter) | — | 54.128 | — | 0.062 |
| Numba (1T) | — | 19.949 | — | 0.128 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.495 | 12.456 | 0.749 | 0.493 |
| Parakeet (comprehension) | 1.490 | 12.426 | 0.638 | 0.450 |
| PyTorch (torch.compile) | 0.364 | — | 1.671 | — |
| JAX (jit) | 0.805 | — | 0.373 | — |
| Parakeet (loop, 1T) | Not run on this backend | 73.176 | — | 0.350 |
| NumPy (matmul + add.at) | — | 116.987 | — | 0.124 |
| Numba (parallel) | — | 9.043 | — | 2.685 |
| PyTorch (cdist + scatter) | — | 228.335 | — | 0.218 |
| scikit-learn (KMeans, 1 iter) | — | 50.159 | — | 0.087 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.15/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.395 | Not run on this backend | 0.434 | — |
| Parakeet (Biotite sequences to score) | 15.863 | 4.253 | 0.586 | 0.430 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.859 | — | 0.304 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.216 | — | 0.465 |
| Parakeet (traceback, 1T) | Not run on this backend | 14.871 | — | 0.575 |
| Biopython (C PairwiseAligner) | — | 13.544 | — | 0.015 |
| Biotite (Cython align_optimal) | — | 20.825 | — | 0.024 |
| parasail (C SIMD) | — | 11.394 | — | 0.012 |
| Numba (parallel) | — | 0.350 | — | 1.093 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.852 | Not run on this backend | 0.701 | — |
| Parakeet (list[str] to result) | 4.093 | 1.818 | 0.546 | 0.274 |
| Parakeet (pandas Arrow strings to result) | 3.812 | 1.206 | 0.301 | 0.299 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.648 | — | 0.641 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.146 | — | 0.234 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.515 | — | 0.214 |
| edlib (C++ Myers) | — | 7.200 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 4.812 | — | 0.005 |
| Numba (parallel) | — | 0.143 | — | 2.076 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.295 | Not run on this backend | 1.367 | — |
| PyTorch (torch.compile float32) | 0.747 | — | 1.997 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 26.773 | — | 1.719 |
| Parakeet (tiled, 1T) | Not run on this backend | 49.729 | — | 0.407 |
| Parakeet (naive loop, 1T) | Not run on this backend | 52.263 | — | 0.203 |
| RDKit (C++ BulkTanimoto) | — | 267.370 | — | 0.265 |
| Numba (parallel) | — | 1.786 | — | 0.693 |
| SciPy (cdist jaccard) | — | 6,727.288 | — | 6.739 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.770 | Not run on this backend | 3.950 | — |
| Parakeet (comprehension) | 0.809 | Not run on this backend | 4.000 | — |
| Parakeet (Biotite atoms to result) | 1.627 | Not run on this backend | 3.834 | — |
| PyTorch (batched SVD) | 1.558 | 7.091 | 0.655 | 0.020 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.901 | — | 2.400 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.886 | — | 2.274 |
| Parakeet (naive loop, 1T) | Not run on this backend | 10.300 | — | 1.914 |
| NumPy (batched SVD) | — | 24.021 | — | 0.026 |
| Biotite (batched f32) | — | 22.811 | — | 0.024 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.760 | — | 2.491 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.353 | Not run on this backend | 0.240 | — |
| PyTorch (scatter_add) | 0.818 | — | 0.028 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 22.610 | — | 0.283 |
| Parakeet (scatter, 1T) | Not run on this backend | 21.373 | — | 0.222 |
| Parakeet (naive loop, 1T) | Not run on this backend | 17.027 | — | 0.190 |
| NumPy (6× bincount) | — | 28.994 | — | 0.034 |
| Numba (1T) | — | 6.234 | — | 0.230 |
| Numba (parallel) | — | 66.763 | — | 2.817 |
| PyTorch (scatter) | — | 25.998 | — | 0.025 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.121 | 1.841 | 0.524 | 0.355 |
| Parakeet (par.parfor) | 0.113 | 1.032 | 0.319 | 0.242 |
| Parakeet (NumPy) | 0.347 | 5.298 | 1.205 | 1.323 |
| Parakeet (Biotite atoms to result) | 1.542 | Not run on this backend | 4.046 | — |
| PyTorch (torch.compile) | 0.075 | — | 1.389 | — |
| JAX (jit) | 0.249 | — | 0.351 | — |
| Parakeet (loop, 1T) | Not run on this backend | 9.745 | — | 0.242 |
| NumPy (broadcast) | — | 28.893 | — | 0.035 |
| Biotite (dihedral) | — | 37.117 | — | 0.037 |
| Numba (parallel) | — | 0.374 | — | 0.813 |
| PyTorch (vectorized) | — | 9.492 | — | 0.013 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 5.667 | — | 3.488 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.459 | Not run on this backend | 0.390 | — |
| Parakeet (filter_pairs) | 2.854 | Not run on this backend | 0.444 | — |
| Parakeet (Biotite atoms to result) | 5.173 | 3.456 | 0.343 | 0.281 |
| PyTorch (cdist + nonzero) | 0.832 | — | 0.035 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.208 | — | 0.758 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.529 | — | 0.252 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.340 | — | 0.238 |
| Parakeet (loop, 1T) | Not run on this backend | 17.176 | — | 0.251 |
| SciPy (cKDTree.query_pairs) | — | 5.126 | — | 0.008 |
| Biotite (CellList) | — | 6.920 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 1.410 | — | 1.129 |
| SciPy (cdist full matrix) | — | 102.555 | — | 0.114 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 101.697 | 155.021 | 0.643 | 0.527 |
| Parakeet (FASTQ text pairs to result) | 146.531 | 204.876 | 0.666 | 0.522 |
| Parakeet (read comprehension) | Not run on this backend | 159.337 | — | 0.651 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 203.987 | — | 0.619 |
| Numba (parallel rolling) | — | 464.089 | — | 3.525 |
| Biotite (KmerAlphabet) | — | 4,114.618 | — | 7.306 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.939 | Not run on this backend | 1.387 | — |
| Parakeet (list[str] to result) | 8.635 | 2.982 | 0.254 | 0.180 |
| Parakeet (packed, multicore) | Not run on this backend | 1.033 | — | 0.553 |
| Parakeet (packed, 1T) | Not run on this backend | 8.475 | — | 0.458 |
| Numba (same unitig scoring, parallel) | — | 0.299 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 14.039 | Not run on this backend | 0.812 | — |
| Parakeet (list[str] to abundance) | 52.522 | 51.635 | 1.030 | 0.798 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 8.954 | — | 0.651 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 123.902 | — | 0.656 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 63.238 | — | 0.576 |
| Numba (parallel EC + EM) | — | 10.477 | — | 4.231 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 19.619 | 3.867 | 1.951 | 0.933 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.125 | — | 1.616 |
| Parakeet (1T) | Not run on this backend | 21.441 | — | 0.030 |
| Numba (parallel, 32T) | — | 10.434 | — | 10.776 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,785.272 | — | 1.852 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.339 | 1.510 | 0.729 | 0.628 |
| Parakeet (pandas, dense keys) | 1.361 | 1.781 | 0.405 | 0.858 |
| Parakeet (SeriesGroupBy .agg) | 1.369 | 1.796 | 0.272 | 0.477 |
| Parakeet (pandas, dynamic keys) | 8.892 | 11.674 | 0.790 | 0.918 |
| Parakeet (direct pd.DataFrame) | 10.330 | 15.144 | 0.559 | 0.944 |
| pandas (eager) | — | 21.655 | — | 0.032 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 48.082 | 68.716 | 0.981 | 1.311 |
| Parakeet (direct pd.DataFrame) | 48.245 | 61.812 | 0.839 | 1.268 |
| pandas (eager) | — | 34.149 | — | 0.039 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 17.802 | 18.805 | 0.615 | 1.050 |
| Parakeet (direct pd.DataFrame) | 21.517 | 22.651 | 0.484 | 0.732 |
| pandas (eager) | — | 7.993 | — | 0.011 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.061 | 1.533 | 0.324 | 0.329 |
| Parakeet (direct pd.DataFrame) | 1.692 | 2.539 | 0.209 | 0.258 |
| pandas (eager) | — | 4.775 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.570 | 1.982 | 0.526 | 0.784 |
| Parakeet (direct pd.Series) | 6.921 | 2.283 | 0.397 | 0.555 |
| pandas (eager) | — | 18.322 | — | 0.029 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.791 | 5.283 | 0.529 | 0.479 |
| Parakeet (direct pd.Series) | 11.229 | 5.632 | 0.355 | 0.329 |
| pandas (eager) | — | 34.444 | — | 0.034 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.109 | 1.436 | 0.311 | 0.429 |
| Parakeet (direct pd.Series Arrow) | 1.348 | 1.899 | 0.209 | 0.248 |
| pandas (eager, object str) | — | 15.600 | — | 0.020 |
| pandas (eager, pyarrow str) | — | 15.825 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.663 | 9.489 | 0.408 | 0.567 |
| Parakeet (direct pd.Series Float64) | 8.727 | 11.269 | 0.310 | 0.340 |
| pandas (eager) | — | 23.395 | — | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.287 | 2.405 | 0.253 | 0.310 |
| Parakeet (direct pd.DataFrame) | 1.718 | 3.199 | 0.186 | 0.278 |
| pandas (eager) | — | 18.306 | — | 0.031 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.992 | 0.275 | 0.193 | 0.194 |
| Python class + NumPy (eager) | — | 1.142 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.644 | 2.162 | 0.171 | 0.155 |
| Parakeet (Alphabet LUT) | 1.670 | 0.963 | 0.164 | 0.165 |
| Parakeet (loop) | 1.187 | Not run on this backend | 0.172 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.481 | — | 0.191 |
| NumPy (broadcast) | — | 5.106 | — | 0.006 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 14.539 | 1.447 | 0.919 | 1.128 |
| pandas (eager) | — | 0.384 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.006 | 0.841 | 0.222 | 0.214 |
| pandas (eager) | — | 0.896 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.510 | 1.679 | 0.244 | 0.267 |
| pandas (eager) | — | 3.800 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.994 | 1.376 | 0.273 | 0.379 |
| pandas (eager) | — | 4.910 | — | 0.006 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.397 | 0.670 |
| Parakeet (comprehension) | 0.375 | 0.332 |
| Parakeet (par.* combinators) | 0.332 | 0.337 |
| Parakeet (par.map) | 0.347 | 0.320 |
| Parakeet (for loop) | 0.385 | 0.337 |
| Numba (parallel) | 0.040 | 0.962 |
| Faiss (IndexFlatL2) | 0.054 | 0.005 |
| SciPy (cKDTree) | 7.781 | 0.009 |
| scikit-learn (brute) | 0.978 | 0.017 |
| PyKeOps | 0.083 | 5.346 |
| PyTorch (cdist) | 191.196 | 0.225 |
| NumPy | 9.157 | 0.020 |
| JAX jit (blocked GEMM) | 0.565 | 0.197 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.054 | 0.368 |
| Parakeet (par.nn helpers) | 1.087 | 0.238 |
| Parakeet (comprehension) | 1.013 | 0.267 |
| Parakeet (par.* combinators) | 1.026 | 0.239 |
| Parakeet (for loop) | 0.898 | 0.248 |
| Numba (parallel) | 0.102 | 1.521 |
| PyKeOps | 0.198 | 5.272 |
| SciPy (cdist) | 1.300 | 0.008 |
| PyTorch (cdist) | 195.095 | 0.209 |
| NumPy | 9.857 | 0.011 |
| JAX jit (blocked GEMM) | 1.246 | 0.096 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.323 | 0.003 |
| Parakeet (comprehension) | 1.249 | 0.002 |
| Parakeet (par.* combinators) | 1.108 | 0.002 |
| Parakeet (par.map) | 1.234 | 0.002 |
| Parakeet (for loop) | 1.091 | 0.002 |
| Numba (parallel) | 2.773 | 0.003 |
| Faiss (IndexFlatL2) | 0.757 | 0.004 |
| SciPy (cKDTree) | 12.011 | 0.014 |
| scikit-learn (brute) | 17.936 | 0.018 |
| PyKeOps | 2.146 | 0.005 |
| PyTorch (cdist) | 188.549 | 0.200 |
| NumPy | 218.440 | 0.244 |
| JAX jit (blocked GEMM) | 4.246 | 0.083 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.829 | 0.006 |
| Parakeet (par.nn helpers) | 4.842 | 0.006 |
| Parakeet (comprehension) | 4.709 | 0.006 |
| Parakeet (par.* combinators) | 4.782 | 0.006 |
| Parakeet (for loop) | 3.986 | 0.005 |
| Numba (parallel) | 4.060 | 0.005 |
| PyKeOps | 4.293 | 0.006 |
| SciPy (cdist) | 79.992 | 0.080 |
| PyTorch (cdist) | 213.727 | 0.235 |
| NumPy | 270.941 | 0.281 |
| JAX jit (blocked GEMM) | 10.297 | 0.098 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.211 | 0.676 |
| Parakeet (par.nn helpers) | 1.275 | 0.635 |
| Parakeet (par.* combinators) | 1.310 | 0.705 |
| PyTorch SDPA | 507.385 | 0.578 |
| NumPy | 7.275 | 0.026 |
| JAX jit (causal SDPA) | 2.774 | 0.093 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.259 | 0.334 |
| Parakeet (par.nn helpers) | 1.268 | 0.334 |
| Parakeet (par.* combinators) | 1.262 | 0.378 |
| PyTorch (cross_entropy) | 0.387 | 0.005 |
| NumPy | 3.686 | 0.004 |
| JAX jit (blocked logsumexp) | 3.215 | 0.126 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.454 | 0.298 |
| Parakeet (comprehension) | 0.485 | 0.296 |
| Parakeet (NumPy broadcast) | 0.449 | 0.283 |
| Parakeet (for loop) | 0.491 | 0.265 |
| Numba (parallel) | 0.086 | 2.097 |
| Numba (serial) | 0.226 | 0.316 |
| PyTorch (scatter_add) | 0.393 | 0.001 |
| NumPy | 0.696 | 0.001 |
| JAX jit (segment sum) | 0.676 | 0.091 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.15 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`a0aea5bbc239`](https://github.com/iskandr/parakeet/commit/a0aea5bbc2396d73da11ff7ae19b3fd641ab0fc5).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.15/benchmarks)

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
| Parakeet (planned) | 0.130 | 0.501 | 0.690 | 0.515 |
| Parakeet (source order) | 0.129 | 0.433 | 0.273 | 0.152 |
| JAX jit (factored) | 0.203 | 0.622 | 0.168 | 0.103 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.081 | 0.418 | 0.469 | 0.173 |
| Parakeet (source order) | 0.823 | 0.376 | 0.360 | 0.145 |
| JAX jit (factored) | 0.167 | 0.104 | 0.176 | 0.069 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.081 | 0.325 | 0.476 | 0.178 |
| Parakeet (source order) | 0.906 | 0.627 | 0.391 | 0.158 |
| JAX jit (factored) | 0.204 | 0.518 | 0.116 | 0.064 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.210 | 0.784 | 0.905 | 0.189 |
| Parakeet (separate projections) | 0.209 | 0.749 | 1.267 | 0.180 |
| JAX jit (factored) | 0.350 | 2.545 | 3.054 | 0.068 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.080 | Not run on this backend | 0.190 | — |
| Parakeet (NVRTC) | 0.084 | Not run on this backend | 0.077 | — |
| JAX jit | 0.181 | 0.554 | 0.074 | 0.016 |
| Parakeet (CPU) | Not run on this backend | 0.360 | — | 0.308 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.274 | 3.134 | 0.739 | 0.682 |
| JAX jit (sorted segment reductions) | 0.489 | 5.211 | 0.331 | 0.423 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.378 | 1.849 | 0.313 | 0.260 |
| JAX jit (rolling hyperplane JVP) | 3.368 | 7.560 | 0.135 | 0.287 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.476 | 1.662 | 0.572 | 0.599 |
| JAX jit (rolling hyperplanes) | 2.997 | 3.539 | 0.178 | 0.296 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.818 | 1.541 | 0.431 | 0.495 |
| Parakeet (Arrow input) | 4.685 | 7.340 | 0.274 | 0.187 |
| pandas Categorical | — | 0.044 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.073 | 1.821 | 0.184 | 0.154 |
| JAX jit (static dictionary) | 0.187 | 0.358 | 0.073 | 0.086 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.108 | 0.879 | 0.382 | 0.469 |
| JAX jit (packed gather) | 0.168 | 1.004 | 0.093 | 0.095 |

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
| Parakeet | 0.261 | 1.361 | 1.919 | 0.233 |
| PyTorch matmul | 0.026 | 75.449 | 0.169 | 0.071 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.262 | 1.907 | 1.297 | 0.236 |
| PyTorch matmul | 0.028 | 7.190 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.258 | 0.979 | 1.791 | 0.224 |
| PyTorch matmul | 0.023 | 77.212 | 0.134 | 0.077 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.275 | 0.841 | 1.179 | 0.222 |
| PyTorch matmul | 0.029 | 8.516 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.972 | 2.723 | 0.005 | 0.395 |
| PyTorch eager | 0.218 | 10.269 | 0.001 | 0.004 |
| torch.compile | 0.215 | 0.467 | 1.245 | 1.882 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.534 | 170.021 | 5.712 | 8.578 |
| PyTorch eager | 3.367 | 48.328 | 0.004 | 0.049 |
| torch.compile | 1.589 | 27.066 | 3.329 | 4.332 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.298 | 1.693 | 2.262 | 0.834 |
| PyTorch eager | 0.048 | 0.313 | 0.089 | 0.017 |
| torch.compile | 0.056 | 0.220 | 2.712 | 4.488 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.349 | 2.216 | 2.632 | 0.758 |
| xarray with CuPy | 0.396 | — | 0.216 | — |
| xarray with NumPy | — | 3.021 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.785 | 2.303 | 0.535 | 1.612 |
| xarray with CuPy | 0.636 | — | 0.111 | — |
| xarray with NumPy | — | 8.226 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.195 | 2.560 | 0.381 | 0.299 |
| CuPy sparse | 0.376 | — | 7.580 | — |
| SciPy sparse | — | 7.124 | — | 0.011 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.325 | 1.307 | 0.426 | 0.325 |
| CuPy | 1.022 | — | 5.240 | — |
| Parakeet (Arrow batch to result) | 1.478 | 2.138 | 0.003 | 0.002 |
| NumPy | — | 0.547 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.326 | 14.363 | 3.210 | 0.880 |
| CuPy | 0.664 | — | 0.999 | — |
| NumPy | — | 3.754 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.302 | 0.633 | 1.499 | 0.934 |
| CuPy | 0.515 | — | 1.538 | — |
| NumPy | — | 7.539 | — | 0.007 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.283 | 0.867 | 0.508 | 0.505 |
| CuPy | 0.262 | — | 0.923 | — |
| NumPy | — | 0.730 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.118 | 0.864 | 1.068 | 0.417 |
| CuPy | 0.168 | — | 0.250 | — |
| NumPy | — | 0.483 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.292 | 1.466 | 0.685 | 0.701 |
| CuPy | 0.458 | — | 0.081 | — |
| NumPy | — | 1.152 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.112 | 0.421 | 0.778 | 0.237 |
| CuPy | 0.065 | — | 0.230 | — |
| NumPy | — | 0.358 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.181 | 0.177 | 0.194 | 0.155 |
| RDKit bulk (CPU) | 0.021 | 0.023 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.227 | 8.104 | 0.008 | 0.009 |
| RDKit parse and bulk (CPU) | 3.949 | 4.930 | 0.004 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.15/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.121 | 0.656 | 0.542 | 0.580 |
| JAX ragged_dot | 0.299 | 5.415 | 2.594 | 0.154 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.130 | 0.410 | 0.212 | 0.204 |
| CuPy | 0.233 | — | 0.576 | — |
| NumPy | — | 1.494 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.102 | 0.253 | 0.194 | 0.159 |
| CuPy | 0.148 | — | 0.164 | — |
| NumPy | — | 0.973 | — | 0.002 |

<!-- end measurements -->
