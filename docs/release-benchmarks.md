# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.29 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.29) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.588 | 436.509 | 0.983 | 1.343 |
| Parakeet (comprehension) | 29.532 | 456.892 | 0.276 | 0.847 |
| Parakeet (par.* combinators) | 31.463 | 365.385 | 0.718 | 0.758 |
| Parakeet (par.map) | 29.549 | 459.535 | 0.266 | 0.907 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.345 | — | 0.219 | — |
| torch.compile | 17.293 | — | 5.041 | — |
| torch.compile (broadcast) | 73.649 | — | 6.705 | — |
| JAX jit | 130.247 | — | 0.340 | — |
| JAX jit (blocked GEMM) | 24.682 | 783.947 | 2.058 | 1.143 |
| Faiss (IndexFlatL2) | 17.830 | 1,809.770 | 0.086 | 1.760 |
| PyKeOps | 42.625 | 1,357.430 | 0.158 | 9.192 |
| Numba (parallel) | — | 1,695.770 | — | 3.154 |
| SciPy (cKDTree) | — | 3,326.847 | — | 4.350 |
| scikit-learn (brute) | — | 11,358.400 | — | 11.475 |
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
| Parakeet (NumPy style) · untiled | 7.364 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.417 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.427 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.472 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.188 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.587 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.218 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.565 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.571 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.787 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.034 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.773 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.201 | 2,854.139 | 1.854 | 3.326 |
| Parakeet (par.nn helpers) | 68.260 | 2,646.028 | 0.329 | 3.037 |
| Parakeet (comprehension) | 68.240 | 2,637.562 | 0.997 | 3.125 |
| Parakeet (par.* combinators) | 68.232 | 2,648.981 | 0.332 | 2.977 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.725 | — | 0.087 | — |
| torch.compile | 34.358 | — | 3.464 | — |
| torch.compile (broadcast) | 90.919 | — | 3.001 | — |
| JAX jit | 148.549 | — | 7.851 | — |
| JAX jit (blocked GEMM) | 48.944 | 5,023.738 | 1.322 | 7.122 |
| PyKeOps | 46.419 | 3,553.374 | 0.136 | 10.370 |
| Numba (parallel) | — | 2,519.658 | — | 4.627 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 21.395 | 633.266 | 2.764 | 1.550 |
| Parakeet (par.nn helpers) | 19.911 | 648.046 | 0.256 | 1.548 |
| Parakeet (par.* combinators) | 15.025 | 627.122 | 2.701 | 1.737 |
| CuPy | 122.910 | — | 4.346 | — |
| PyTorch SDPA | 12.464 | 119,064.140 | 0.067 | 131.199 |
| torch.compile | 12.512 | — | 0.103 | — |
| JAX jit | 22.303 | — | 3.087 | — |
| JAX jit (causal SDPA) | 22.317 | 2,124.617 | 0.514 | 2.108 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.340 | 17.223 | 0.402 | 0.337 |
| Parakeet (comprehension) | 13.336 | 21.286 | 0.344 | 0.380 |
| Parakeet (NumPy broadcast) | 13.341 | 22.648 | 0.261 | 0.340 |
| Parakeet (for loop) | 13.382 | 22.691 | 0.294 | 0.313 |
| CuPy | 26.349 | — | 0.809 | — |
| PyTorch (scatter_add) | 26.326 | 64.981 | 0.059 | 0.064 |
| torch.compile | 13.202 | — | 0.875 | — |
| JAX jit | 13.169 | — | 0.159 | — |
| JAX jit (segment sum) | 25.437 | 66.339 | 0.145 | 0.158 |
| Numba (parallel) | — | 9.552 | — | 2.719 |
| Numba (serial) | — | 41.668 | — | 0.420 |
| NumPy | — | 122.658 | — | 0.111 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 106.844 | Not run on this backend | 1.325 | — |
| Parakeet (BFS->DFS, CUDA) | 112.374 | Not run on this backend | 1.123 | — |
| XGBoost (CUDA hist, 1 tree) | 5.629 | — | 0.064 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 23.040 | — | 0.949 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 12.370 | — | 1.092 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 23.032 | — | 0.926 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 12.240 | — | 1.253 |
| scikit-learn (HistGB) | — | 71.099 | — | 0.104 |
| LightGBM (1 tree) | — | 5.439 | — | 0.039 |
| XGBoost (hist, 1 tree) | — | 3.378 | — | 0.017 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 65.933 | Not run on this backend | 0.069 | — |
| Parakeet (BFS->DFS, CUDA) | 71.087 | Not run on this backend | 0.073 | — |
| XGBoost (CUDA hist, 1 tree) | 6.837 | — | 0.006 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.199 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.722 | — | 0.008 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.762 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 6.215 | — | 0.006 |
| scikit-learn (HistGB) | — | 58.383 | — | 0.071 |
| LightGBM (1 tree) | — | 7.221 | — | 0.029 |
| XGBoost (hist, 1 tree) | — | 3.338 | — | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.549 | 2,584.957 | 1.760 | 3.001 |
| Parakeet (par.nn helpers) | 37.538 | 2,637.602 | 0.233 | 2.821 |
| Parakeet (par.* combinators) | 37.372 | 2,723.849 | 0.540 | 3.045 |
| CuPy | 74.879 | — | 0.543 | — |
| PyTorch (cross_entropy) | 19.358 | 934.062 | 0.022 | 1.012 |
| torch.compile | 11.734 | — | 1.661 | — |
| JAX jit | 14.362 | — | 4.267 | — |
| JAX jit (blocked logsumexp) | 21.406 | 2,112.330 | 0.721 | 2.554 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.627 | 31.254 | 0.420 | 0.163 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.289 | 36.759 | 7.008 | 9.523 | 4.9e-08 | 1e-07 | 131 |
| Parakeet par.nn.Module FP32 | 2.264 | 31.335 | 4.576 | 7.623 | 4.4e-08 | 1.1e-07 | 110 |
| Parakeet NumPy functional TF32 | 2.482 | Not run on this backend | 9.172 | — | 7.5e-05 | — | 123 |
| Parakeet par.nn.Module TF32 | 2.261 | Not run on this backend | 6.308 | — | 7.5e-05 | — | 112 |
| torch.compile FP32 | 2.437 | 60.614 | 11.359 | 23.921 | 6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.447 | — | 3.917 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.533 | — | 7.091 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.759 | 32.475 | 14.813 | 1.292 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.310 | — | 4.993 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.056 | 252.761 | 0.027 | 0.520 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.106 | 387.553 | 7.307 | 12.759 | 1.6e-07 | 2.1e-07 | 209 |
| Parakeet par.nn.Module FP32 | 13.440 | 353.890 | 5.253 | 11.168 | 1.5e-07 | 2.1e-07 | 191 |
| Parakeet NumPy functional TF32 | 6.681 | Not run on this backend | 7.765 | — | 7.9e-05 | — | 221 |
| Parakeet par.nn.Module TF32 | 6.401 | Not run on this backend | 5.937 | — | 7.9e-05 | — | 203 |
| torch.compile FP32 | 8.379 | 236.726 | 8.245 | 13.083 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.943 | — | 6.479 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.081 | — | 7.143 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.180 | 276.291 | 25.598 | 1.344 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.050 | — | 6.709 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.710 | 1,097.908 | 0.064 | 1.663 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 57.406 | 1,752.097 | 7.101 | 18.088 | 1.8e-07 | 1.2e-07 | 285 |
| Parakeet par.nn.Module FP32 | 52.490 | 1,463.647 | 7.001 | 17.736 | 1.8e-07 | 1.3e-07 | 260 |
| Parakeet NumPy functional TF32 | 20.164 | Not run on this backend | 7.887 | — | 8.1e-05 (4 outlier leaves) | — | 309 |
| Parakeet par.nn.Module TF32 | 20.058 | Not run on this backend | 6.575 | — | 8.2e-05 (5 outlier leaves) | — | 284 |
| torch.compile FP32 | 44.083 | 774.214 | 11.040 | 18.085 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.185 | — | 8.981 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.754 | — | 7.909 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.633 | 1,190.652 | 24.141 | 2.524 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 17.140 | — | 7.261 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.29/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.093 | 0.444 |
| Parakeet TF32 PTX | 6.441 | 12.885 |
| Parakeet TF32 NVRTC | 6.960 | 10.455 |
| Parakeet TF32 nvcc | 6.780 | 10.536 |
| torch.compile FP32 | 10.123 | 1.926 |
| torch.compile TF32 | 3.901 | 0.521 |
| torch.compile SDPA TF32 | 3.981 | 0.520 |
| JAX jit FP32 | 11.291 | 21.518 |
| JAX jit TF32 | 5.872 | 6.448 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.346 | 2,253.381 | 0.498 | 3.860 |
| Parakeet (2D comprehension) | 24.671 | 2,104.694 | 0.275 | 2.438 |
| PyTorch (CUDA eager) | 301.674 | — | 0.344 | — |
| PyTorch (CUDA torch.compile) | 20.078 | — | 76.923 | — |
| JAX (CUDA jit) | 29.494 | — | 4.295 | — |
| Numba (parallel) | — | 1,164.751 | — | 2.074 |
| PyTorch (shifted stencil) | — | 17,058.575 | — | 16.880 |
| JAX (jit shifted stencil) | — | 2,372.627 | — | 3.312 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.342 | 1,330.794 | 2.214 | 2.219 |
| Parakeet (online parfor, O(N) mem) | 851.444 | 1,825.608 | 1.286 | 2.542 |
| PyTorch (CUDA eager) | 46.425 | — | 0.222 | — |
| PyTorch (CUDA torch.compile) | 16.365 | — | 18.619 | — |
| JAX (CUDA jit) | 12.383 | — | 4.224 | — |
| SciPy (cdist + logsumexp) | — | 24,179.884 | — | 24.057 |
| Numba (parallel online) | — | 1,115.547 | — | 3.203 |
| PyTorch (cdist + logsumexp) | — | 2,724.645 | — | 2.967 |
| JAX (jit + logsumexp) | — | 1,833.034 | — | 1.636 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.915 | 654.358 | 0.235 | 0.841 |
| Parakeet (NumPy vectorized) | 12.975 | 670.379 | 0.488 | 1.129 |
| PyTorch (CUDA eager) | 869.439 | — | 0.879 | — |
| JAX (CUDA jit) | 34.636 | — | 0.175 | — |
| NumPy (vectorized RK4) | — | 33,988.041 | — | 48.396 |
| Numba (parallel) | — | 627.092 | — | 1.408 |
| PyTorch (vectorized RK4) | — | 11,072.515 | — | 9.859 |
| JAX (jit + fori_loop) | — | 5,273.831 | — | 5.168 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 818.305 | 982.732 | 1.374 | 1.356 |
| Parakeet (par.value_and_grad) | 67.595 | 2,808.038 | 0.720 | 3.176 |
| Parakeet (closed-form grad) | 67.624 | 2,861.046 | 0.599 | 2.816 |
| PyTorch (CUDA autograd) | 35.025 | — | 0.147 | — |
| JAX (CUDA jit + value_and_grad) | 31.168 | — | 0.339 | — |
| NumPy (vectorized GD) | — | 2,411.290 | — | 2.520 |
| Numba (parallel) | — | 121.609 | — | 1.542 |
| PyTorch (autograd GD) | — | 6,539.523 | — | 6.283 |
| JAX (jit + value_and_grad) | — | 5,103.525 | — | 4.969 |
| scikit-learn (L-BFGS solver) | — | 651.254 | — | 0.636 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.321 | 21.606 | 0.277 | 0.725 |
| JAX (sorted segment sum) | 6.544 | — | 0.154 | — |
| Parakeet (comprehension) | Not run on this backend | 19.896 | — | 0.307 |
| Parakeet (loop, 1T) | Not run on this backend | 19.684 | — | 0.382 |
| SciPy (scipy.sparse CSR) | — | 55.143 | — | 0.061 |
| Numba (parallel) | — | 19.273 | — | 1.165 |
| PyTorch (sparse CSR mm) | — | 23.694 | — | 0.037 |
| JAX (jit segment_sum) | — | 162.340 | — | 0.435 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.097 | 1.630 | 0.307 | 0.301 |
| JAX (batched anti-diagonals) | 3.750 | — | 0.123 | — |
| Parakeet (loop, 1T) | Not run on this backend | 29.669 | — | 0.294 |
| Numba (parallel) | — | 0.932 | — | 1.193 |
| NumPy (anti-diagonal batched) | — | 1,053.724 | — | 1.056 |
| PyTorch (anti-diagonal batched) | — | 179.627 | — | 0.172 |
| JAX (vmap + lax.scan) | — | 57.975 | — | 0.410 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.615 | 2.777 | 0.343 | 0.316 |
| JAX (jit + lax.scan) | 3.642 | 35.550 | 0.119 | 0.260 |
| NumPy (batched vectorized) | — | 385.883 | — | 0.409 |
| Numba (parallel) | — | 1.882 | — | 1.810 |
| PyTorch (batched vectorized) | — | 60.425 | — | 0.095 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.436 | 3.802 | 0.408 | 1.892 |
| Parakeet (par.map) | 0.367 | Not run on this backend | 0.237 | — |
| Parakeet (comprehension) | 0.306 | 3.941 | 0.219 | 0.207 |
| PyTorch (torch.compile) | 0.126 | — | 2.311 | — |
| PyTorch (eager) | 0.661 | — | 0.061 | — |
| JAX (jit) | 0.319 | — | 0.144 | — |
| Parakeet (par operators) | Not run on this backend | 3.957 | — | 0.225 |
| Parakeet (loop, 1T) | Not run on this backend | 4.075 | — | 0.227 |
| NumPy (broadcast) | — | 123.321 | — | 0.160 |
| Numba (parallel) | — | 2.016 | — | 1.010 |
| Numba (1T) | — | 89.311 | — | 0.345 |
| PyTorch (CPU) | — | 1,239.979 | — | 1.313 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.154 | Not run on this backend | 0.192 | — |
| Parakeet (comprehension) | 0.156 | 3.614 | 0.224 | 0.203 |
| JAX (jit) | 4.267 | — | 0.092 | — |
| Parakeet (par operators) | Not run on this backend | 3.734 | — | 0.213 |
| Parakeet (loop, 1T) | Not run on this backend | 90.588 | — | 0.255 |
| NumPy (vectorized) | — | 1,077.746 | — | 0.813 |
| Numba (parallel) | — | 6.305 | — | 0.630 |
| Numba (1T) | — | 84.854 | — | 0.282 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.380 | Not run on this backend | 0.419 | — |
| Parakeet (NumPy) | 0.383 | 1.216 | 0.400 | 0.235 |
| Parakeet (comprehension) | 0.381 | 1.160 | 0.405 | 0.246 |
| PyTorch (torch.compile) | 0.437 | — | 0.986 | — |
| JAX (jit) | 0.428 | — | 1.557 | — |
| Parakeet (par operators) | Not run on this backend | 1.198 | — | 0.241 |
| Parakeet (loop, 1T) | Not run on this backend | 18.891 | — | 0.320 |
| NumPy (broadcast) | — | 972.447 | — | 0.993 |
| Numba (parallel) | — | 1.838 | — | 0.516 |
| PyTorch (broadcast) | — | 361.854 | — | 0.318 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.485 | 9.915 | 0.315 | 0.356 |
| Parakeet (par.parfor) | 0.458 | Not run on this backend | 0.254 | — |
| Parakeet (comprehension) | 0.644 | 18.342 | 0.362 | 0.358 |
| PyTorch (torch.compile) | 0.281 | — | 2.720 | — |
| JAX (jit) | 2.134 | — | 0.063 | — |
| Parakeet (par operators) | Not run on this backend | 12.868 | — | 0.297 |
| Parakeet (loop, 1T) | Not run on this backend | 17.096 | — | 0.277 |
| NumPy (slicing) | — | 24.508 | — | 0.028 |
| Numba (parallel) | — | 2.205 | — | 0.497 |
| PyTorch (conv2d) | — | 45.696 | — | 0.069 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.322 | Not run on this backend | 0.382 | — |
| JAX (associative_scan) | 0.818 | — | 1.258 | — |
| Parakeet (parallel scan) | Not run on this backend | 18.172 | — | 0.394 |
| Parakeet (SciPy lfilter) | Not run on this backend | 17.866 | — | 0.254 |
| Parakeet (1T) | Not run on this backend | 32.999 | — | 0.223 |
| SciPy (lfilter) | — | 65.966 | — | 0.065 |
| Numba (1T) | — | 26.283 | — | 0.157 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.501 | 15.077 | 0.736 | 0.553 |
| Parakeet (comprehension) | 1.457 | 14.353 | 0.627 | 0.540 |
| PyTorch (torch.compile) | 0.365 | — | 1.692 | — |
| JAX (jit) | 0.850 | — | 0.457 | — |
| Parakeet (loop, 1T) | Not run on this backend | 78.850 | — | 0.408 |
| NumPy (matmul + add.at) | — | 135.848 | — | 0.150 |
| Numba (parallel) | — | 9.156 | — | 3.267 |
| PyTorch (cdist + scatter) | — | 269.422 | — | 0.255 |
| scikit-learn (KMeans, 1 iter) | — | 59.934 | — | 0.089 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.29/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.366 | Not run on this backend | 0.411 | — |
| Parakeet (Biotite sequences to score) | 13.897 | 4.445 | 0.555 | 0.583 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.956 | — | 0.347 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.475 | — | 0.554 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.016 | — | 0.622 |
| Biopython (C PairwiseAligner) | — | 15.548 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 24.497 | — | 0.026 |
| parasail (C SIMD) | — | 13.286 | — | 0.014 |
| Numba (parallel) | — | 0.431 | — | 1.343 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.115 | Not run on this backend | 0.686 | — |
| Parakeet (list[str] to result) | 3.930 | 2.022 | 0.507 | 0.372 |
| Parakeet (pandas Arrow strings to result) | 3.801 | 1.470 | 0.289 | 0.356 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.707 | — | 0.751 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.919 | — | 0.299 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.542 | — | 0.274 |
| edlib (C++ Myers) | — | 7.191 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 4.913 | — | 0.005 |
| Numba (parallel) | — | 0.194 | — | 2.524 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.297 | Not run on this backend | 1.363 | — |
| PyTorch (torch.compile float32) | 0.749 | — | 1.882 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 49.622 | — | 2.257 |
| Parakeet (tiled, 1T) | Not run on this backend | 60.913 | — | 0.481 |
| Parakeet (naive loop, 1T) | Not run on this backend | 60.061 | — | 0.268 |
| RDKit (C++ BulkTanimoto) | — | 384.644 | — | 0.382 |
| Numba (parallel) | — | 1.749 | — | 0.821 |
| SciPy (cdist jaccard) | — | 7,926.222 | — | 7.943 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.771 | Not run on this backend | 3.782 | — |
| Parakeet (comprehension) | 0.814 | Not run on this backend | 3.864 | — |
| Parakeet (Biotite atoms to result) | 1.637 | Not run on this backend | 3.670 | — |
| PyTorch (batched SVD) | 1.578 | 8.272 | 0.674 | 0.026 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.157 | — | 3.125 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.941 | — | 2.838 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.518 | — | 2.355 |
| NumPy (batched SVD) | — | 28.800 | — | 0.029 |
| Biotite (batched f32) | — | 27.352 | — | 0.030 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.123 | — | 3.052 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.347 | Not run on this backend | 0.239 | — |
| PyTorch (scatter_add) | 0.818 | — | 0.032 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 23.518 | — | 0.328 |
| Parakeet (scatter, 1T) | Not run on this backend | 21.454 | — | 0.236 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.567 | — | 0.222 |
| NumPy (6× bincount) | — | 33.851 | — | 0.036 |
| Numba (1T) | — | 7.578 | — | 0.265 |
| Numba (parallel) | — | 98.818 | — | 3.339 |
| PyTorch (scatter) | — | 35.418 | — | 0.029 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.113 | 2.043 | 0.540 | 0.423 |
| Parakeet (par.parfor) | 0.111 | 1.107 | 0.323 | 0.301 |
| Parakeet (NumPy) | 0.347 | 8.041 | 1.259 | 1.618 |
| Parakeet (Biotite atoms to result) | 1.555 | Not run on this backend | 4.557 | — |
| PyTorch (torch.compile) | 0.075 | — | 1.326 | — |
| JAX (jit) | 0.275 | — | 0.334 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.307 | — | 0.280 |
| NumPy (broadcast) | — | 34.617 | — | 0.043 |
| Biotite (dihedral) | — | 45.037 | — | 0.045 |
| Numba (parallel) | — | 0.397 | — | 1.004 |
| PyTorch (vectorized) | — | 14.676 | — | 0.017 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 8.134 | — | 5.747 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.441 | Not run on this backend | 0.377 | — |
| Parakeet (filter_pairs) | 2.820 | Not run on this backend | 0.441 | — |
| Parakeet (Biotite atoms to result) | 5.076 | 4.457 | 0.338 | 0.346 |
| PyTorch (cdist + nonzero) | 0.833 | — | 0.039 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.572 | — | 0.872 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.159 | — | 0.298 |
| Parakeet (par.filter_pairs) | Not run on this backend | 3.519 | — | 0.300 |
| Parakeet (loop, 1T) | Not run on this backend | 18.608 | — | 0.301 |
| SciPy (cKDTree.query_pairs) | — | 5.912 | — | 0.006 |
| Biotite (CellList) | — | 7.975 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.478 | — | 1.342 |
| SciPy (cdist full matrix) | — | 118.667 | — | 0.122 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 85.340 | 176.278 | 0.607 | 0.684 |
| Parakeet (FASTQ text pairs to result) | 130.627 | 197.683 | 0.618 | 0.632 |
| Parakeet (read comprehension) | Not run on this backend | 192.943 | — | 0.794 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 270.546 | — | 0.682 |
| Numba (parallel rolling) | — | 532.346 | — | 4.223 |
| Biotite (KmerAlphabet) | — | 6,143.248 | — | 10.665 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.819 | Not run on this backend | 0.735 | — |
| Parakeet (list[str] to result) | 7.406 | 4.509 | 0.236 | 0.215 |
| Parakeet (packed, multicore) | Not run on this backend | 1.094 | — | 0.701 |
| Parakeet (packed, 1T) | Not run on this backend | 9.619 | — | 0.583 |
| Numba (same unitig scoring, parallel) | — | 0.387 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 12.127 | Not run on this backend | 0.776 | — |
| Parakeet (list[str] to abundance) | 43.819 | 56.926 | 0.976 | 0.901 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 11.905 | — | 0.834 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 148.738 | — | 0.775 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 75.526 | — | 0.691 |
| Numba (parallel EC + EM) | — | 12.632 | — | 5.218 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 22.234 | 4.433 | 1.901 | 1.103 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.720 | — | 2.190 |
| Parakeet (1T) | Not run on this backend | 25.289 | — | 0.031 |
| Numba (parallel, 32T) | — | 12.882 | — | 13.385 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,089.983 | — | 2.074 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.347 | 1.669 | 0.689 | 0.759 |
| Parakeet (pandas, dense keys) | 1.392 | 2.850 | 0.443 | 1.108 |
| Parakeet (SeriesGroupBy .agg) | 1.365 | 2.693 | 0.299 | 0.588 |
| Parakeet (pandas, dynamic keys) | 9.008 | 17.901 | 0.767 | 1.142 |
| Parakeet (direct pd.DataFrame) | 9.271 | 28.198 | 0.549 | 1.151 |
| pandas (eager) | — | 25.613 | — | 0.041 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 42.342 | 73.945 | 0.900 | 1.538 |
| Parakeet (direct pd.DataFrame) | 43.353 | 88.164 | 0.775 | 1.477 |
| pandas (eager) | — | 46.059 | — | 0.046 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.808 | 22.582 | 0.706 | 1.281 |
| Parakeet (direct pd.DataFrame) | 17.563 | 24.719 | 0.472 | 0.851 |
| pandas (eager) | — | 8.120 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.024 | 1.836 | 0.309 | 0.396 |
| Parakeet (direct pd.DataFrame) | 1.650 | 3.325 | 0.198 | 0.311 |
| pandas (eager) | — | 4.853 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.002 | 2.284 | 0.502 | 0.985 |
| Parakeet (direct pd.Series) | 7.358 | 2.669 | 0.377 | 0.634 |
| pandas (eager) | — | 22.564 | — | 0.039 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.613 | 5.656 | 0.500 | 0.612 |
| Parakeet (direct pd.Series) | 11.007 | 5.983 | 0.341 | 0.393 |
| pandas (eager) | — | 44.063 | — | 0.040 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.094 | 1.944 | 0.294 | 0.504 |
| Parakeet (direct pd.Series Arrow) | 1.334 | 2.400 | 0.197 | 0.305 |
| pandas (eager, object str) | — | 18.653 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.352 | — | 0.025 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.893 | 10.140 | 0.384 | 0.686 |
| Parakeet (direct pd.Series Float64) | 7.791 | 12.638 | 0.371 | 0.393 |
| pandas (eager) | — | 26.786 | — | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.065 | 2.299 | 0.251 | 0.308 |
| Parakeet (direct pd.DataFrame) | 1.768 | 3.211 | 0.180 | 0.278 |
| pandas (eager) | — | 25.633 | — | 0.034 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.991 | 0.332 | 0.180 | 0.230 |
| Python class + NumPy (eager) | — | 1.454 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.637 | 2.285 | 0.161 | 0.188 |
| Parakeet (Alphabet LUT) | 1.669 | 0.976 | 0.155 | 0.183 |
| Parakeet (loop) | 1.147 | Not run on this backend | 0.159 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.568 | — | 0.228 |
| NumPy (broadcast) | — | 14.460 | — | 0.015 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 14.466 | 1.906 | 0.910 | 1.382 |
| pandas (eager) | — | 0.412 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.998 | 0.959 | 0.210 | 0.292 |
| pandas (eager) | — | 0.933 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.426 | 2.619 | 0.239 | 0.371 |
| pandas (eager) | — | 4.888 | — | 0.009 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.091 | 1.775 | 0.266 | 0.452 |
| pandas (eager) | — | 5.860 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.403 | 0.840 |
| Parakeet (comprehension) | 0.404 | 0.392 |
| Parakeet (par.* combinators) | 0.368 | 0.419 |
| Parakeet (par.map) | 0.427 | 0.388 |
| Parakeet (for loop) | 0.412 | 0.413 |
| Numba (parallel) | 0.067 | 1.157 |
| Faiss (IndexFlatL2) | 0.090 | 0.007 |
| SciPy (cKDTree) | 9.392 | 0.011 |
| scikit-learn (brute) | 1.623 | 0.019 |
| PyKeOps | 0.087 | 6.851 |
| PyTorch (cdist) | 228.419 | 0.346 |
| NumPy | 9.294 | 0.026 |
| JAX jit (blocked GEMM) | 0.595 | 0.251 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.197 | 0.439 |
| Parakeet (par.nn helpers) | 1.168 | 0.316 |
| Parakeet (comprehension) | 1.146 | 0.341 |
| Parakeet (par.* combinators) | 1.162 | 0.311 |
| Parakeet (for loop) | 0.930 | 0.309 |
| Numba (parallel) | 0.142 | 1.974 |
| PyKeOps | 0.233 | 6.771 |
| SciPy (cdist) | 1.878 | 0.010 |
| PyTorch (cdist) | 238.069 | 0.262 |
| NumPy | 10.412 | 0.013 |
| JAX jit (blocked GEMM) | 1.262 | 0.108 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.494 | 0.003 |
| Parakeet (comprehension) | 1.401 | 0.002 |
| Parakeet (par.* combinators) | 1.256 | 0.002 |
| Parakeet (par.map) | 1.394 | 0.002 |
| Parakeet (for loop) | 1.295 | 0.002 |
| Numba (parallel) | 2.869 | 0.004 |
| Faiss (IndexFlatL2) | 1.121 | 0.006 |
| SciPy (cKDTree) | 13.914 | 0.017 |
| scikit-learn (brute) | 18.055 | 0.019 |
| PyKeOps | 2.399 | 0.006 |
| PyTorch (cdist) | 259.460 | 0.241 |
| NumPy | 256.973 | 0.264 |
| JAX jit (blocked GEMM) | 5.312 | 0.094 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.991 | 0.007 |
| Parakeet (par.nn helpers) | 5.146 | 0.006 |
| Parakeet (comprehension) | 4.985 | 0.006 |
| Parakeet (par.* combinators) | 4.973 | 0.006 |
| Parakeet (for loop) | 4.503 | 0.005 |
| Numba (parallel) | 4.094 | 0.005 |
| PyKeOps | 4.361 | 0.007 |
| SciPy (cdist) | 86.352 | 0.081 |
| PyTorch (cdist) | 273.901 | 0.300 |
| NumPy | 296.769 | 0.319 |
| JAX jit (blocked GEMM) | 13.001 | 0.135 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.617 | 0.738 |
| Parakeet (par.nn helpers) | 1.584 | 0.708 |
| Parakeet (par.* combinators) | 1.555 | 0.870 |
| PyTorch SDPA | 633.284 | 0.628 |
| NumPy | 8.027 | 0.025 |
| JAX jit (causal SDPA) | 3.534 | 0.113 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.834 | 0.391 |
| Parakeet (par.nn helpers) | 1.794 | 0.395 |
| Parakeet (par.* combinators) | 1.744 | 0.428 |
| PyTorch (cross_entropy) | 0.657 | 0.005 |
| NumPy | 4.314 | 0.005 |
| JAX jit (blocked logsumexp) | 4.161 | 0.157 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 1.024 | 0.342 |
| Parakeet (comprehension) | 0.888 | 0.340 |
| Parakeet (NumPy broadcast) | 1.062 | 0.327 |
| Parakeet (for loop) | 0.938 | 0.320 |
| Numba (parallel) | 0.148 | 2.685 |
| Numba (serial) | 0.268 | 0.391 |
| PyTorch (scatter_add) | 0.498 | 0.001 |
| NumPy | 0.729 | 0.001 |
| JAX jit (segment sum) | 0.925 | 0.109 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.29 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`70b680967857`](https://github.com/iskandr/parakeet/commit/70b6809678579ecb8f484df8e610652020e3cf1e).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.29/benchmarks)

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
| Parakeet (planned) | 0.128 | 0.564 | 0.665 | 0.606 |
| Parakeet (source order) | 0.127 | 0.523 | 0.263 | 0.195 |
| JAX jit (factored) | 0.161 | 0.748 | 0.155 | 0.119 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.077 | 0.516 | 0.462 | 0.201 |
| Parakeet (source order) | 0.819 | 0.331 | 0.354 | 0.177 |
| JAX jit (factored) | 0.159 | 0.210 | 0.168 | 0.093 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.085 | 0.444 | 0.464 | 0.210 |
| Parakeet (source order) | 0.903 | 0.783 | 0.374 | 0.190 |
| JAX jit (factored) | 0.163 | 0.460 | 0.116 | 0.070 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.203 | 1.154 | 0.903 | 0.254 |
| Parakeet (separate projections) | 0.202 | 1.153 | 1.248 | 0.195 |
| JAX jit (factored) | 0.304 | 3.135 | 3.351 | 0.091 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.078 | Not run on this backend | 0.208 | — |
| Parakeet (NVRTC) | 0.078 | Not run on this backend | 0.075 | — |
| JAX jit | 0.165 | 0.867 | 0.075 | 0.017 |
| Parakeet (CPU) | Not run on this backend | 0.298 | — | 0.338 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.268 | 3.697 | 0.710 | 0.861 |
| JAX jit (sorted segment reductions) | 0.459 | 5.749 | 0.298 | 0.460 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.379 | 1.966 | 0.304 | 0.314 |
| JAX jit (rolling hyperplane JVP) | 3.165 | 7.903 | 0.146 | 0.304 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.467 | 1.675 | 0.504 | 0.699 |
| JAX jit (rolling hyperplanes) | 2.804 | 3.840 | 0.160 | 0.368 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.822 | 1.677 | 0.410 | 0.641 |
| Parakeet (Arrow input) | 4.835 | 10.106 | 0.248 | 0.246 |
| pandas Categorical | — | 0.100 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.074 | 2.480 | 0.179 | 0.186 |
| JAX jit (static dictionary) | 0.157 | 0.457 | 0.067 | 0.108 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.118 | 0.811 | 0.363 | 0.540 |
| JAX jit (packed gather) | 0.157 | 0.887 | 0.085 | 0.108 |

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
| Parakeet | 0.292 | 1.973 | 1.951 | 0.277 |
| PyTorch matmul | 0.026 | 73.850 | 0.166 | 0.072 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.270 | 3.307 | 1.307 | 0.281 |
| PyTorch matmul | 0.030 | 8.057 | 0.001 | 0.009 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.273 | 1.309 | 1.812 | 0.247 |
| PyTorch matmul | 0.022 | 71.961 | 0.125 | 0.076 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.268 | 1.444 | 1.160 | 0.263 |
| PyTorch matmul | 0.029 | 8.579 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.870 | 3.232 | 0.005 | 0.475 |
| PyTorch eager | 0.230 | 12.921 | 0.001 | 0.005 |
| torch.compile | 0.245 | 0.476 | 1.152 | 2.259 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.673 | 218.596 | 5.801 | 10.812 |
| PyTorch eager | 3.690 | 47.034 | 0.005 | 0.085 |
| torch.compile | 1.683 | 22.748 | 3.356 | 5.211 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.313 | 1.413 | 2.317 | 0.954 |
| PyTorch eager | 0.048 | 7.888 | 0.083 | 0.045 |
| torch.compile | 0.062 | 0.292 | 2.933 | 6.607 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.341 | 2.046 | 2.705 | 0.967 |
| xarray with CuPy | 0.408 | — | 0.228 | — |
| xarray with NumPy | — | 3.475 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.844 | 2.164 | 0.529 | 1.845 |
| xarray with CuPy | 1.214 | — | 0.105 | — |
| xarray with NumPy | — | 9.691 | — | 0.031 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.189 | 3.063 | 0.375 | 0.380 |
| CuPy sparse | 0.369 | — | 7.572 | — |
| SciPy sparse | — | 7.998 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.317 | 1.937 | 0.414 | 0.381 |
| CuPy | 1.038 | — | 5.004 | — |
| Parakeet (Arrow batch to result) | 1.434 | 3.291 | 0.002 | 0.003 |
| NumPy | — | 0.556 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.050 | 17.662 | 3.091 | 1.016 |
| CuPy | 0.634 | — | 0.930 | — |
| NumPy | — | 3.989 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.086 | 0.797 | 1.482 | 1.119 |
| CuPy | 0.505 | — | 1.501 | — |
| NumPy | — | 10.090 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.281 | 1.191 | 0.541 | 0.608 |
| CuPy | 0.270 | — | 0.918 | — |
| NumPy | — | 0.754 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.117 | 0.768 | 1.128 | 0.503 |
| CuPy | 0.181 | — | 0.243 | — |
| NumPy | — | 0.493 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.291 | 1.923 | 0.691 | 0.836 |
| CuPy | 0.489 | — | 0.078 | — |
| NumPy | — | 1.325 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.118 | 0.535 | 0.789 | 0.287 |
| CuPy | 0.067 | — | 0.224 | — |
| NumPy | — | 0.402 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.179 | 0.196 | 0.188 | 0.181 |
| RDKit bulk (CPU) | 0.022 | 0.032 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.372 | 9.127 | 0.008 | 0.010 |
| RDKit parse and bulk (CPU) | 4.103 | 5.744 | 0.004 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.29/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.123 | 0.796 | 0.502 | 0.662 |
| JAX ragged_dot | 0.314 | 5.223 | 2.552 | 0.192 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.132 | 0.375 | 0.201 | 0.221 |
| CuPy | 0.247 | — | 0.530 | — |
| NumPy | — | 1.942 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.099 | 0.303 | 0.188 | 0.189 |
| CuPy | 0.138 | — | 0.161 | — |
| NumPy | — | 0.992 | — | 0.002 |

<!-- end measurements -->
